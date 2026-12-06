"""Deterministic final-answer and isolated stdio graders with explicit failures."""
import ast
import hashlib
import re
import time

from .python_sandbox import run_python


def sandbox_diagnostics(result):
    """Keep bounded private failure evidence without changing reward/status."""
    stderr = result.get('stderr', '')
    evidence = {key: result[key] for key in ('status', 'returncode', 'wall_seconds', 'reason') if key in result}
    evidence.update(stderr_sha256=hashlib.sha256(stderr.encode(errors='replace')).hexdigest(),
                    stderr_excerpt=stderr[:1024], stderr_excerpt_truncated=len(stderr) > 1024)
    return evidence


def integer_answer(response):
    if not isinstance(response,str) or len(response.encode())>1<<20:
        return None
    lines=[line.strip() for line in response.splitlines() if line.strip()]
    if not lines:return None
    value=lines[-1]
    match=re.fullmatch(r'(?:Answer\s*:\s*)?\$?([+-]?\d{1,12})\$?\.?',value,re.I)
    if not match:
        match=re.fullmatch(r'\$?\\boxed\{([+-]?\d{1,12})\}\$?\.?',value)
    return int(match[1]) if match else None


def grade_integer(response,ground_truth,*,terminated=True):
    if not isinstance(ground_truth,str) or not re.fullmatch(r'[+-]?\d{1,12}',ground_truth.strip()):
        raise ValueError('unsupported integer ground truth')
    prediction=integer_answer(response) if terminated else None
    return {'status':'CORRECT' if prediction==int(ground_truth) else 'INCORRECT_OR_FORMAT',
            'reward':float(prediction==int(ground_truth)),'prediction':prediction,
            'grader':'strict_integer_final_v1'}


def validate_stdio_tests(tests):
    if not isinstance(tests,list) or len(tests)<3 or len(tests)>256:
        raise ValueError('require3..256 actual code tests, not examples/counts')
    if any(not isinstance(t,dict) or not isinstance(t.get('input'),str) or
           not isinstance(t.get('output'),str) for t in tests):
        raise ValueError('nontext stdio test')
    if len({t['input'] for t in tests})!=len(tests):
        raise ValueError('duplicate test inputs')
    if len({tuple(t['output'].split()) for t in tests})<2:
        raise ValueError('constant-output test suite requires review')
    if any(len(t['input'].encode())>4<<20 or len(t['output'].encode())>256<<10 for t in tests):
        raise ValueError('test input/output exceeds sandbox budget')


def grade_stdio(source,tests,*,wall_seconds=3,total_wall_seconds=120):
    validate_stdio_tests(tests)
    if not 1<=wall_seconds<=15 or not 1<=total_wall_seconds<=3600:
        raise ValueError('invalid grader time budget')
    start=time.monotonic();passed=0
    for i,test in enumerate(tests):
        if time.monotonic()-start>=total_wall_seconds:
            return {'status':'INFRA_BUDGET_EXHAUSTED','reward':None,'passed':passed,'total':len(tests)}
        result=run_python(source,test['input'],wall_seconds=wall_seconds)
        if result['status']=='INFRA_ERROR':
            return {'status':'INFRA_ERROR','reward':None,'passed':passed,'total':len(tests),'case':i,
                    'sandbox_diagnostics':sandbox_diagnostics(result)}
        if result['status']!='OK':
            return {'status':'INCORRECT_'+result['status'],'reward':0.,'passed':passed,'total':len(tests),'case':i,
                    'sandbox_diagnostics':sandbox_diagnostics(result)}
        if result['stdout'].split()!=test['output'].split():
            return {'status':'INCORRECT_OUTPUT','reward':0.,'passed':passed,'total':len(tests),'case':i}
        passed+=1
    return {'status':'ALL_DECLARED_TESTS_PASS','reward':1.,'passed':passed,'total':len(tests),
            'grader':'isolated_python_stdio_whitespace_v1'}


def literal_call_cases(assertions):
    if not isinstance(assertions,list) or not 3<=len(assertions)<=256:
        raise ValueError('require3..256 literal call assertions')
    cases=[]
    for assertion in assertions:
        tree=ast.parse(assertion)
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.Assert):raise ValueError('unsupported assertion')
        comparison=tree.body[0].test
        if (not isinstance(comparison,ast.Compare) or len(comparison.ops)!=1 or
            not isinstance(comparison.ops[0],ast.Eq) or not isinstance(comparison.left,ast.Call) or
            not isinstance(comparison.left.func,ast.Name)):raise ValueError('unsupported literal call assertion')
        call=comparison.left
        if any(k.arg is None for k in call.keywords):raise ValueError('unpacked call arguments unsupported')
        try:
            cases.append({'function':call.func.id,'args':[ast.literal_eval(a) for a in call.args],
                'kwargs':{k.arg:ast.literal_eval(k.value) for k in call.keywords},
                'expected':ast.literal_eval(comparison.comparators[0])})
        except (ValueError,TypeError,SyntaxError):raise ValueError('nonliteral call or answer') from None
    if len({repr((x['function'],x['args'],x['kwargs'])) for x in cases})!=len(cases):
        raise ValueError('duplicate callable test inputs')
    return cases


def grade_literal_calls(source,cases,*,setup='',wall_seconds=3):
    if not isinstance(cases,list) or not 3<=len(cases)<=256:raise ValueError('invalid callable test roster')
    for i,case in enumerate(cases):
        # Expected answers stay in this parent, outside the sandbox. There is no
        # appended hidden assert that a submitted sys.exit(0) could bypass.
        if not re.fullmatch(r'[A-Za-z_]\w*',case['function']):raise ValueError('invalid function identifier')
        payload=setup+'\n'+source
        harness=("import os\n_yf_write=os.write\n_yf_repr=repr\n_yf_scope={}\n"+
            f"exec(compile({payload!r},'<candidate>','exec'),_yf_scope)\n"+
            f"_yf_result=_yf_scope[{case['function']!r}](*{case['args']!r},**{case['kwargs']!r})\n"+
            "_yf_write(1,('\\nYF_RETURN:'+_yf_repr(_yf_result)+'\\n').encode())\n")
        result=run_python(harness,wall_seconds=wall_seconds)
        if result['status']=='INFRA_ERROR':return {'status':'INFRA_ERROR','reward':None,'case':i,'sandbox_diagnostics':sandbox_diagnostics(result)}
        if result['status']!='OK':return {'status':'INCORRECT_'+result['status'],'reward':0.,'case':i,'sandbox_diagnostics':sandbox_diagnostics(result)}
        try:
            final=result['stdout'].splitlines()[-1]
            if not final.startswith('YF_RETURN:'):raise ValueError('no result')
            value=ast.literal_eval(final[len('YF_RETURN:'):])
            if value!=case['expected']:raise ValueError('incorrect result')
        except (ValueError,SyntaxError,IndexError,RecursionError,TypeError):
            return {'status':'INCORRECT_OUTPUT','reward':0.,'case':i}
    return {'status':'ALL_DECLARED_TESTS_PASS','reward':1.,'passed':len(cases),'total':len(cases),
            'grader':'isolated_python_literal_calls_v1'}

"""Deterministic final-answer and isolated stdio graders with explicit failures."""
import ast
import hashlib
import math
import re
import time

from .python_sandbox import run_python


LITERAL_CALL_GRADER_V1 = "isolated_python_literal_calls_v1"
LITERAL_CALL_GRADER_V2 = "isolated_python_literal_calls_v2"


def _finite_literal_tree(root, *, max_nodes=10000, max_depth=64):
    """Bounded exact-builtin literal validation for AST-parsed values."""
    stack = [(root, 1)]
    nodes = 0
    while stack:
        value, depth = stack.pop()
        nodes += 1
        if nodes > max_nodes or depth > max_depth:
            return False
        value_type = type(value)
        if (value_type is type(None) or value_type is bool or value_type is int
                or value_type is str or value_type is bytes):
            continue
        if value_type is float:
            if not math.isfinite(value):
                return False
            continue
        if value_type is complex:
            if not math.isfinite(value.real) or not math.isfinite(value.imag):
                return False
            continue
        if value_type is list or value_type is tuple or value_type is set:
            if len(value) > max_nodes - nodes:
                return False
            stack.extend((item, depth + 1) for item in value)
            continue
        if value_type is dict:
            if len(value) * 2 > max_nodes - nodes:
                return False
            for key, item in value.items():
                stack.append((key, depth + 1))
                stack.append((item, depth + 1))
            continue
        return False
    return True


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
    if not terminated:
        return {'status':'BUDGET_EXHAUSTED','reward':0.0,'prediction':None,
                'grader':'strict_integer_final_v2'}
    prediction=integer_answer(response)
    return {'status':'CORRECT' if prediction==int(ground_truth) else 'INCORRECT_OR_FORMAT',
            'reward':float(prediction==int(ground_truth)),'prediction':prediction,
            'grader':'strict_integer_final_v2'}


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
    wall_seconds=_time_budget(wall_seconds,'wall_seconds',maximum=15)
    total_wall_seconds=_time_budget(total_wall_seconds,'total_wall_seconds',maximum=3600)
    deadline=time.monotonic()+total_wall_seconds;passed=0
    for i,test in enumerate(tests):
        remaining=deadline-time.monotonic()
        if remaining<=0:
            return {'status':'INFRA_BUDGET_EXHAUSTED','reward':None,'passed':passed,'total':len(tests),
                    'reason':'total deadline elapsed before the next sandbox case'}
        result=run_python(source,test['input'],wall_seconds=min(wall_seconds,remaining))
        if time.monotonic()>=deadline:
            return {'status':'INFRA_BUDGET_EXHAUSTED','reward':None,'passed':passed,'total':len(tests),
                    'reason':'sandbox returned at or after the total deadline'}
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
        keyword_names=[k.arg for k in call.keywords]
        if any(name is None for name in keyword_names):raise ValueError('unpacked call arguments unsupported')
        if len(set(keyword_names)) != len(keyword_names):
            raise ValueError('duplicate call keyword unsupported')
        try:
            args=[ast.literal_eval(a) for a in call.args]
            kwargs={k.arg:ast.literal_eval(k.value) for k in call.keywords}
            expected=ast.literal_eval(comparison.comparators[0])
        except (ValueError,TypeError,SyntaxError):raise ValueError('nonliteral call or answer') from None
        if (not _finite_literal_tree(args) or not _finite_literal_tree(kwargs)
                or not _finite_literal_tree(expected)):
            raise ValueError('nonfinite or overbudget literal argument/answer unsupported')
        cases.append({'function':call.func.id,'args':args,'kwargs':kwargs,'expected':expected})
    if len({repr((x['function'],x['args'],x['kwargs'])) for x in cases})!=len(cases):
        raise ValueError('duplicate callable test inputs')
    return cases


def _time_budget(value, name, *, maximum):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 1 <= value <= maximum):
        raise ValueError(f'invalid {name}; expected a finite number in [1, {maximum}]')
    return float(value)


def grade_literal_calls(source,cases,*,setup='',wall_seconds=3,total_wall_seconds=120):
    """Fail closed until a trusted candidate-completion channel is available."""
    if not isinstance(cases,list) or not 3<=len(cases)<=256:
        raise ValueError('invalid callable test roster')
    for case in cases:
        if (type(case) is not dict or set(case) != {'function','args','kwargs','expected'}
                or type(case['function']) is not str or type(case['args']) is not list
                or type(case['kwargs']) is not dict or any(type(k) is not str for k in case['kwargs'])):
            raise ValueError('malformed callable case')
        if (not _finite_literal_tree(case['args']) or not _finite_literal_tree(case['kwargs'])
                or not _finite_literal_tree(case['expected'])):
            raise ValueError('nonfinite or overbudget callable case unsupported')
        if not re.fullmatch(r'[A-Za-z_]\w*', case['function']):
            raise ValueError('invalid function identifier')
    _time_budget(wall_seconds,'wall_seconds',maximum=15)
    _time_budget(total_wall_seconds,'total_wall_seconds',maximum=3600)
    return {'status':'GRADER_BLOCKED','reward':None,'passed':0,'total':len(cases),
            'grader':LITERAL_CALL_GRADER_V2,
            'reason':'literal-call grading is disabled: trusted candidate completion channel unavailable'}

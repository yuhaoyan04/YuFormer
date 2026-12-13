import math

import pytest
import yuformer_rl.verifiers as verifiers
from yuformer_rl.verifiers import grade_integer, grade_stdio, integer_answer, validate_stdio_tests, literal_call_cases, grade_literal_calls


def test_integer_format_is_not_last_number_or_eval():
    for response in ['reasoning 90\nAnswer: $34$', 'Answer: +0034', '$\\boxed{34}$', '34']:
        assert grade_integer(response,'34')['reward']==1
    for response in ['I considered 34 but cannot solve it','Answer: 34 or 35','Answer: 34\nActually no.',
                     '__import__("os").system("true")','Answer: NaN','Answer: 3.4e1']:
        assert integer_answer(response) is None
        assert grade_integer(response,'34')['reward']==0
    cutoff=grade_integer('Answer: 34','34',terminated=False)
    assert cutoff['status']=='BUDGET_EXHAUSTED' and cutoff['reward']==0
    assert cutoff['grader']=='strict_integer_final_v2'
    malformed=grade_integer('Answer: 34 or 35','34',terminated=True)
    assert malformed['status']=='INCORRECT_OR_FORMAT' and malformed['reward']==0
    with pytest.raises(ValueError):grade_integer('34','NaN')


def test_stdio_reward_checks_all_cases_and_cannot_be_spoofed_by_exit_or_json():
    tests=[{'input':f'{a} {b}\n','output':str(a+b)} for a,b in [(2,3),(4,6),(20,19)]]
    assert grade_stdio('a,b=map(int,input().split());print(a+b)',tests)['reward']==1
    assert grade_stdio("print('5')",tests)['reward']==0
    assert grade_stdio('import sys;sys.exit(0)',tests)['reward']==0
    assert grade_stdio("print('{\"reward\":1,\"passed\":3}')",tests)['reward']==0


def test_test_suite_policy_rejects_count_example_only_and_constant_output():
    for tests in [32,[],[{'input':'1','output':'1'}],
                  [{'input':str(i),'output':'yes'} for i in range(3)],
                  [{'input':'1','output':str(i)} for i in range(3)]]:
        with pytest.raises(ValueError):validate_stdio_tests(tests)


def test_callable_grader_blocks_gold_wrong_and_early_exit_without_sandbox(monkeypatch):
    cases=literal_call_cases(['assert add(2,3)==5','assert add(3,9)==12','assert add(-2,9)==7'])
    marker_source="""import os

def add(a,b):
    os.write(1,b'YF_RETURN:5'+bytes([10]))
    os._exit(0)
"""
    monkeypatch.setattr(verifiers,'run_python',lambda *a,**k:pytest.fail('literal candidate must not run'))
    for source in ('def add(a,b): return a+b','def add(a,b): return 5',marker_source):
        result=grade_literal_calls(source,cases)
        assert result['status']=='GRADER_BLOCKED' and result['reward'] is None
    with pytest.raises(ValueError):literal_call_cases(['assert f(x)==42']*3)


def test_callable_identifier_preflight_is_preserved_without_execution(monkeypatch):
    case={'function':'bad-name','args':[1],'kwargs':{},'expected':2}
    monkeypatch.setattr(verifiers,'run_python',lambda *a,**k:pytest.fail('must reject before sandbox'))
    with pytest.raises(ValueError,match='invalid function identifier'):
        grade_literal_calls('unused',[case,case,case])

def _same_answer_cases():
    return literal_call_cases(['assert add(2,3)==5','assert add(1,4)==5','assert add(-1,6)==5'])


def test_callable_grader_returns_blocked_before_deadline_or_sandbox(monkeypatch):
    monkeypatch.setattr(verifiers,'run_python',lambda *a,**k:pytest.fail('must not start candidate'))
    result=grade_literal_calls('def add(a,b): return a+b',_same_answer_cases())
    assert result['status']=='GRADER_BLOCKED' and result['reward'] is None
    assert result['passed']==0 and result['total']==3

def test_stdio_budget_also_clips_each_sandbox_and_keeps_exhaustion_unscored(monkeypatch):
    tests=[{'input':str(i),'output':str(i+5)} for i in range(3)]
    clock=iter([0.,0.,1.5,1.5,3.5,3.5,4.]);timeouts=[]
    monkeypatch.setattr(verifiers.time,'monotonic',lambda:next(clock))
    def fake_run(source,stdin,*,wall_seconds,**kwargs):
        timeouts.append(wall_seconds)
        return {'status':'OK','stdout':str(int(stdin)+5)}
    monkeypatch.setattr(verifiers,'run_python',fake_run)
    result=grade_stdio('candidate source',tests,wall_seconds=3,total_wall_seconds=4)
    assert timeouts==[3.,2.5,.5]
    assert result['status']=='INFRA_BUDGET_EXHAUSTED' and result['reward'] is None
    assert result['passed']==2


def test_callable_sandbox_failure_cases_are_not_reached_while_blocked(monkeypatch):
    monkeypatch.setattr(verifiers,'run_python',lambda *a,**k:pytest.fail('must not start candidate'))
    result=grade_literal_calls('def add(a,b): return a+b',_same_answer_cases())
    assert result['status']=='GRADER_BLOCKED' and result['reward'] is None


@pytest.mark.parametrize('field,value',[
    ('wall_seconds',math.nan),('wall_seconds',math.inf),('wall_seconds',True),
    ('total_wall_seconds',math.nan),('total_wall_seconds',math.inf),('total_wall_seconds',False),
])
def test_callable_rejects_nonfinite_and_boolean_time_budgets(field,value,monkeypatch):
    monkeypatch.setattr(verifiers,'run_python',lambda *args,**kwargs:pytest.fail('must reject before sandbox'))
    with pytest.raises(ValueError,match='wall_seconds|total_wall_seconds'):
        grade_literal_calls('def add(a,b): return a+b',_same_answer_cases(),**{field:value})

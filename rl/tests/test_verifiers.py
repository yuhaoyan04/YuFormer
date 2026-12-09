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


def test_callable_expected_answers_remain_outside_candidate_process():
    cases=literal_call_cases(['assert add(2,3)==5','assert add(3,9)==12','assert add(-2,9)==7'])
    assert grade_literal_calls('def add(a,b): return a+b',cases)['reward']==1
    assert grade_literal_calls('def add(a,b): return 5',cases)['reward']==0
    assert grade_literal_calls('import sys;sys.exit(0)',cases)['reward']==0
    with pytest.raises(ValueError):literal_call_cases(['assert f(x)==42']*3)


def _same_answer_cases():
    return literal_call_cases(['assert add(2,3)==5','assert add(1,4)==5','assert add(-1,6)==5'])


def test_callable_budget_clips_each_case_and_passes_positive_subsecond_remainder(monkeypatch):
    cases=_same_answer_cases()
    # The first two mocked cases consume 3.5s total; the third receives the
    # remaining positive 0.5s. Its completion at the deadline is infra, not 0.
    clock=iter([0.,0.,1.5,1.5,3.5,3.5,4.])
    timeouts=[]
    monkeypatch.setattr(verifiers.time,'monotonic',lambda:next(clock))
    monkeypatch.setattr(verifiers,'run_python',lambda *args,**kwargs:(timeouts.append(kwargs['wall_seconds']) or
        {'status':'OK','stdout':'YF_RETURN:5\n'}))
    result=grade_literal_calls('def add(a,b): return a+b',cases,wall_seconds=3,total_wall_seconds=4)
    assert timeouts==[3.,2.5,.5]
    assert result['status']=='INFRA_BUDGET_EXHAUSTED' and result['reward'] is None
    assert result['passed']==2 and 'at or after' in result['reason']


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


def test_callable_exact_deadline_completion_is_infrastructure_not_zero_reward(monkeypatch):
    cases=_same_answer_cases();clock=iter([0.,0.,2.])
    monkeypatch.setattr(verifiers.time,'monotonic',lambda:next(clock))
    monkeypatch.setattr(verifiers,'run_python',lambda *args,**kwargs:{'status':'RUNTIME_ERROR','returncode':1,
        'wall_seconds':2.,'reason':'candidate error','stderr':''})
    result=grade_literal_calls('bad candidate',cases,total_wall_seconds=2)
    assert result['status']=='INFRA_BUDGET_EXHAUSTED' and result['reward'] is None
    assert result['passed']==0


def test_callable_sandbox_infrastructure_failure_remains_unscored(monkeypatch):
    cases=_same_answer_cases();clock=iter([0.,0.,.5])
    monkeypatch.setattr(verifiers.time,'monotonic',lambda:next(clock))
    monkeypatch.setattr(verifiers,'run_python',lambda *args,**kwargs:{'status':'INFRA_ERROR','reason':'setup unavailable',
        'stderr':'','wall_seconds':.5})
    result=grade_literal_calls('def add(a,b): return a+b',cases)
    assert result['status']=='INFRA_ERROR' and result['reward'] is None


@pytest.mark.parametrize('field,value',[
    ('wall_seconds',math.nan),('wall_seconds',math.inf),('wall_seconds',True),
    ('total_wall_seconds',math.nan),('total_wall_seconds',math.inf),('total_wall_seconds',False),
])
def test_callable_rejects_nonfinite_and_boolean_time_budgets(field,value,monkeypatch):
    monkeypatch.setattr(verifiers,'run_python',lambda *args,**kwargs:pytest.fail('must reject before sandbox'))
    with pytest.raises(ValueError,match='wall_seconds|total_wall_seconds'):
        grade_literal_calls('def add(a,b): return a+b',_same_answer_cases(),**{field:value})

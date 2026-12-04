import pytest
from yuformer_rl.verifiers import grade_integer, grade_stdio, integer_answer, validate_stdio_tests, literal_call_cases, grade_literal_calls


def test_integer_format_is_not_last_number_or_eval():
    for response in ['reasoning 90\nAnswer: $34$', 'Answer: +0034', '$\\boxed{34}$', '34']:
        assert grade_integer(response,'34')['reward']==1
    for response in ['I considered 34 but cannot solve it','Answer: 34 or 35','Answer: 34\nActually no.',
                     '__import__("os").system("true")','Answer: NaN','Answer: 3.4e1']:
        assert integer_answer(response) is None
        assert grade_integer(response,'34')['reward']==0
    assert grade_integer('Answer: 34','34',terminated=False)['reward']==0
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

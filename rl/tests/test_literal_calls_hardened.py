"""Literal-call preflight and fail-closed regression drafts; NOT RUN."""
import pytest
import yuformer_rl.verifiers as verifiers
from yuformer_rl.verifiers import grade_literal_calls, literal_call_cases


def cases(expressions):
    return literal_call_cases(expressions)


def test_candidate_sources_are_blocked_before_any_sandbox_call(monkeypatch):
    roster=cases(["assert f(0)==5", "assert f(1)==6", "assert f(2)==7"])
    marker_source="""import os

def f(x):
    os.write(1,(b'YF_RETURN:'+str(x+5).encode()+bytes([10])))
    os._exit(0)
"""
    monkeypatch.setattr(verifiers,'run_python',lambda *a,**k:pytest.fail('candidate must not execute'))
    for source in ('def f(x): return x+5','def f(x): return -1',marker_source):
        result=grade_literal_calls(source,roster)
        assert result['status']=='GRADER_BLOCKED' and result['reward'] is None
        assert result['passed']==0


def test_parser_keeps_finite_tree_and_syntactic_preflight():
    bad=[
        ["assert f(0)==1e999", "assert f(1)==1", "assert f(2)==2"],
        ["assert f(1e999)==1", "assert f(1)==1", "assert f(2)==2"],
        ["assert f(float('nan'))==1", "assert f(1)==1", "assert f(2)==2"],
        ["assert f(x=1,x=2)==3", "assert f(x=2)==2", "assert f(x=3)==3"],
        ["assert f(x)==3", "assert f(2)==2", "assert f(3)==3"],
    ]
    for expressions in bad:
        with pytest.raises(ValueError):
            cases(expressions)


def test_direct_case_shape_finite_and_time_budget_preflight_remain(monkeypatch):
    monkeypatch.setattr(verifiers,'run_python',lambda *a,**k:pytest.fail('must not start candidate'))
    malformed={'function':'f'}
    with pytest.raises(ValueError,match='malformed callable case'):
        grade_literal_calls('unused',[malformed]*3)
    nonfinite={'function':'f','args':[float('inf')],'kwargs':{},'expected':1}
    with pytest.raises(ValueError,match='nonfinite or overbudget'):
        grade_literal_calls('unused',[nonfinite]*3)
    valid={'function':'f','args':[0],'kwargs':{},'expected':1}
    with pytest.raises(ValueError,match='wall_seconds'):
        grade_literal_calls('unused',[valid]*3,wall_seconds=float('inf'))

import pytest
from yuformer_rl.verifiers import grade_literal_calls

@pytest.mark.parametrize("field,value",[("args",[float("inf")]),("kwargs",{"x":float("nan")}),
                                         ("expected",float("inf")),("expected",complex(1,float("inf")))])
def test_direct_external_cases_cannot_bypass_finite_literal_preflight(field,value):
    case={"function":"f","args":[0],"kwargs":{},"expected":1};case[field]=value
    with pytest.raises(ValueError,match="nonfinite or overbudget callable case"):
        grade_literal_calls("def f(x=0): return 1",[case,case,case])

def test_direct_malformed_case_is_refused_before_sandbox_start(monkeypatch):
    import yuformer_rl.verifiers as module
    monkeypatch.setattr(module,"run_python",lambda *a,**k: (_ for _ in ()).throw(AssertionError("sandbox must not start")))
    with pytest.raises(ValueError,match="malformed callable case"):
        grade_literal_calls("unused",[{"function":"f"}]*3)

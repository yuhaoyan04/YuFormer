import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def preparer():
    path=ROOT/"rl/scripts/prepare_code_rewards.py"
    spec=importlib.util.spec_from_file_location("synthetic_code_preparer_current",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def asset():return {"source_id":"mbpp_train","repo":"synthetic/mbpp","revision":"a"*40,
                    "file":"train.jsonl","license":"apache-2.0","actual_sha256":"b"*64}

def row(code):return {"text":"Implement f: add five to the supplied integer.","code":code,
                      "test_list":["assert f(0)==5","assert f(1)==6","assert f(2)==7"],"id":"synthetic-only"}

def test_valid_callable_gold_is_review_only_while_v2_identity_is_preserved():
    record,bundle=preparer().calibrate((asset(),0,row("def f(x): return x+5")))
    assert record["metadata"]["quality"]["decision"]=="review"
    assert record["metadata"]["reward_contract"]["grader"]=="isolated_python_literal_calls_v2"
    assert bundle["kind"]=="isolated_python_literal_calls_v2"
    calibration=record["metadata"]["reward_contract"]["calibration"]
    assert calibration["status"]=="REVIEW_UNSUPPORTED_OR_FAILED_CALIBRATION"
    trial=calibration["gold_trials"][0]
    assert trial["status"]=="GRADER_BLOCKED" and trial["reward"] is None
    assert any("function-code RL capability remains OPEN" in reason
               for reason in record["metadata"]["quality"]["reasons"])
    assert all(message["role"]!="assistant" for message in record["messages"])

def test_callable_gold_is_not_executed_or_labeled_wrong():
    code="""class Forged:\n def __repr__(self): return '5'\ndef f(x): return Forged()"""
    record,bundle=preparer().calibrate((asset(),1,row(code)))
    assert record["metadata"]["quality"]["decision"]=="review"
    trial=record["metadata"]["reward_contract"]["calibration"]["gold_trials"][0]
    assert trial["status"]=="GRADER_BLOCKED" and trial["reward"] is None
    assert bundle["kind"]=="isolated_python_literal_calls_v2"

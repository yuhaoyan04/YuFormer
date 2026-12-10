import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from yuformer_sft.data_contract import audit_jsonl, validate_record


def _record(sample_id="a", split="train"):
    return {
        "sample_id": sample_id,
        "source": "fixture",
        "source_revision": "a" * 40,
        "license": "Apache-2.0",
        "split": split,
        "messages": [
            {"role": "user", "content": "What is 1+1?"},
            {"role": "assistant", "content": "2"},
        ],
    }


def test_valid_record_and_tool_roundtrip():
    record = _record()
    record["messages"] = [
        {"role": "user", "content": "weather"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call-1", "function": {"name": "weather", "arguments": {}}}],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
    ]
    assert validate_record(record) == []


def test_rejects_unpinned_source_and_unanswered_tool():
    record = _record()
    record["source_revision"] = "main"
    record["messages"][-1] = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call-1", "function": {"name": "x"}}],
    }
    errors = validate_record(record)
    assert any("source_revision" in error for error in errors)
    assert any("unanswered tool calls" in error for error in errors)


def test_non_object_messages_are_reported_without_crashing():
    record = _record()
    record["messages"] = ["bad", {"role": "assistant", "content": "answer"}]
    errors = validate_record(record)
    assert any("must be an object" in error for error in errors)
    assert any("first non-system message" in error for error in errors)


def test_tool_responses_must_be_contiguous_and_arguments_structured():
    record = _record()
    record["messages"] = [
        {"role": "user", "content": "run"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-1", "function": {"name": "x", "arguments": 42}}
            ],
        },
        {"role": "assistant", "content": "too early"},
    ]
    errors = validate_record(record)
    assert any("arguments" in error for error in errors)
    assert any("before pending tool calls" in error for error in errors)


def test_string_tool_arguments_must_encode_a_json_object():
    record = _record()
    record["messages"] = [
        {"role": "user", "content": "run"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-1", "function": {"name": "x", "arguments": "[1, 2]"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "done"},
        {"role": "assistant", "content": "done"},
    ]
    errors = validate_record(record)
    assert any("must encode a JSON object" in error for error in errors)
    record["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{"x": 1}'
    assert validate_record(record) == []


def _tool_record(arguments):
    record = _record()
    record["messages"] = [
        {"role": "user", "content": "run"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-1", "function": {"name": "x", "arguments": arguments}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "done"},
        {"role": "assistant", "content": "done"},
    ]
    return record


def test_string_tool_arguments_reject_duplicate_keys_at_any_depth():
    for arguments in (
        '{"x": 1, "x": 2}',
        '{"outer": {"x": 1, "x": 2}}',
    ):
        errors = validate_record(_tool_record(arguments))
        assert any("duplicate JSON object key" in error for error in errors)


def test_string_tool_arguments_reject_nonfinite_and_overflow_numbers():
    for arguments in (
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '{"x": 1e999}',
        '{"x": -1e999}',
    ):
        errors = validate_record(_tool_record(arguments))
        assert any("non-finite JSON number" in error for error in errors)
    assert validate_record(_tool_record('{"x": 1e30}')) == []


def test_dict_tool_arguments_reject_nonfinite_values():
    assert any("non-finite" in error or "valid JSON object" in error
               for error in validate_record(_tool_record({"nested": [float("inf")]})))


def test_tool_calls_accept_only_missing_null_or_list():
    # Missing, [] and None all mean no calls in the current renderer. Preserve
    # those forms while rejecting other falsy non-list values.
    for value in (None, []):
        record = _record()
        record["messages"][0]["tool_calls"] = value
        record["messages"][1]["tool_calls"] = value
        assert validate_record(record) == []
    assert validate_record(_record()) == []

    for value in ("", False, 0, {}):
        record = _record()
        record["messages"][0]["tool_calls"] = value
        errors = validate_record(record)
        assert any("tool_calls must be a list or null" in error for error in errors)


def test_audit_hash_does_not_collapse_falsy_wrong_typed_tool_calls(tmp_path):
    malformed = _record("malformed", "train")
    malformed["messages"][0]["tool_calls"] = False
    valid = _record("valid", "test")
    path = tmp_path / "falsy-tool-calls.jsonl"
    path.write_text(
        json.dumps(malformed) + "\n" + json.dumps(valid) + "\n", encoding="utf-8"
    )
    result = audit_jsonl(path)
    assert result["status"] == "FAIL"
    assert any("tool_calls must be a list or null" in error
               for row in result["errors"] if isinstance(row, dict)
               for error in row.get("errors", []))
    assert not result["cross_split_duplicates"]


def test_audit_rejects_duplicate_ids_and_cross_split_dialogues(tmp_path):
    path = tmp_path / "sft.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in (_record("same", "train"), _record("same", "test")))
        + "\n"
    )
    result = audit_jsonl(path)
    assert result["status"] == "FAIL"
    assert result["cross_split_duplicates"]

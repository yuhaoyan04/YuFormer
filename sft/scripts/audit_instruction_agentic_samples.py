#!/usr/bin/env python3
"""Bounded, content-free audit of a small JSONL sample for instruction/tool coverage.

This reports observable schema and metadata signals only. It does not score answer
quality, scientific truth, tool execution correctness, contamination, or trainability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REVISION_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")
INSTRUCTION_PATTERNS = {
    "format": re.compile(r"\b(json|xml|markdown|format|table|bullet|csv)\b", re.I),
    "length": re.compile(r"\b(\d+\s*(words?|sentences?|items?)|at least|no more than|under \d+)\b", re.I),
    "lexical": re.compile(r"\b(keyword|include the word|must contain|do not use|avoid the word)\b", re.I),
    "ordering": re.compile(r"\b(first|before|after|in the order|step by step)\b", re.I),
}
TASK_LABELS = {"instruction", "math", "science", "code", "reasoning", "agentic", "tool_use"}
VERIFIER_FIELDS = {"verifier", "verifier_result", "correctness", "correctness_math_verify", "tests", "test_cases", "unit_tests", "reference_answer", "gold_answer"}


def _arguments_ok(value: Any) -> bool:
    if isinstance(value, dict):
        return True
    if not isinstance(value, str):
        return False
    try:
        return isinstance(json.loads(value), dict)
    except (json.JSONDecodeError, TypeError):
        return False


def inspect_record(record: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "has_messages": False,
        "canonical_messages_shape_valid": False,
        "message_shape_errors": [],
        "tool_calls": 0,
        "tool_results": 0,
        "complete_tool_cycles": False,
        "multi_call_tool_trace": False,
        "tool_errors": [],
        "instruction_markers": [],
        "task_labels": [],
        "has_verifier_evidence_field": False,
        "source_license_present": False,
        "source_revision_sha_present": False,
    }
    if not isinstance(record, dict):
        result["tool_errors"].append("record_not_object")
        return result
    result["source_license_present"] = bool(
        isinstance(record.get("license"), str) and record["license"].strip()
    )
    result["source_revision_sha_present"] = bool(
        isinstance(record.get("source_revision"), str)
        and REVISION_RE.fullmatch(record["source_revision"])
    )

    task_values: list[Any] = [record.get("task"), record.get("task_type"), record.get("category")]
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        task_values.extend((metadata.get("task"), metadata.get("task_type"), metadata.get("category")))
    result["task_labels"] = sorted(
        {str(x).strip().lower() for x in task_values if isinstance(x, str) and str(x).strip()}
        & TASK_LABELS
    )
    result["has_verifier_evidence_field"] = any(
        key in record and record[key] not in (None, "", [], {}) for key in VERIFIER_FIELDS
    ) or (isinstance(metadata, dict) and any(
        key in metadata and metadata[key] not in (None, "", [], {}) for key in VERIFIER_FIELDS
    ))

    messages = record.get("messages")
    if not isinstance(messages, list):
        result["message_shape_errors"].append("messages_array_missing")
        return result
    result["has_messages"] = True
    if not messages:
        result["message_shape_errors"].append("messages_array_empty")
    pending: set[str] = set()
    seen: set[str] = set()
    prior_role: str | None = None
    user_text = "\n".join(
        str(m.get("content") or "") for m in messages
        if isinstance(m, dict) and m.get("role") == "user"
    )
    for name, pattern in INSTRUCTION_PATTERNS.items():
        if pattern.search(user_text):
            result["instruction_markers"].append(name)
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            result["tool_errors"].append("message_not_object")
            result["message_shape_errors"].append("message_not_object")
            continue
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            result["message_shape_errors"].append("message_role_invalid")
        # Match data_contract.validate_record: omitted content defaults to the
        # empty string, which permits assistant messages carrying tool_calls.
        if not isinstance(message.get("content", ""), str):
            result["message_shape_errors"].append("message_content_not_string")
        if role == "system" and index != 0:
            result["message_shape_errors"].append("system_not_first_message")
        if message.get("reasoning_content") is not None and not isinstance(message.get("reasoning_content"), str):
            result["message_shape_errors"].append("reasoning_content_not_string")
        if pending and role != "tool":
            result["tool_errors"].append("unanswered_call_interrupted")
        calls = message.get("tool_calls", [])
        if not isinstance(calls, list):
            result["tool_errors"].append("tool_calls_not_array")
            result["message_shape_errors"].append("tool_calls_not_array")
            calls = []
        if calls and role != "assistant":
            result["tool_errors"].append("call_on_non_assistant")
            result["message_shape_errors"].append("call_on_non_assistant")
        for call in calls:
            result["tool_calls"] += 1
            if not isinstance(call, dict):
                result["tool_errors"].append("call_not_object")
                result["message_shape_errors"].append("call_not_object")
                continue
            call_id = call.get("id")
            function = call.get("function")
            if not isinstance(call_id, str) or not call_id:
                result["tool_errors"].append("call_id_missing")
                result["message_shape_errors"].append("call_id_missing")
            elif call_id in seen:
                result["tool_errors"].append("call_id_reused")
                result["message_shape_errors"].append("call_id_reused")
            else:
                seen.add(call_id)
                pending.add(call_id)
            if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"].strip():
                result["tool_errors"].append("function_name_missing")
                result["message_shape_errors"].append("function_name_missing")
            elif not _arguments_ok(function.get("arguments", {})):
                result["tool_errors"].append("arguments_not_json_object")
                result["message_shape_errors"].append("arguments_not_json_object")
        if role == "tool":
            result["tool_results"] += 1
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                result["tool_errors"].append("result_unknown_or_duplicate_call_id")
                if not isinstance(call_id, str) or not call_id:
                    result["message_shape_errors"].append("tool_call_id_missing")
                else:
                    result["message_shape_errors"].append("tool_call_id_unmatched")
            else:
                pending.remove(call_id)
            if prior_role not in {"assistant", "tool"}:
                result["tool_errors"].append("result_without_adjacent_call_turn")
        prior_role = role if isinstance(role, str) else None
    if pending:
        result["tool_errors"].append("unanswered_calls_at_end")
    if result["tool_calls"] and prior_role != "assistant":
        result["tool_errors"].append("tool_trace_missing_final_assistant_turn")
    result["tool_errors"] = sorted(set(result["tool_errors"]))
    result["message_shape_errors"] = sorted(set(result["message_shape_errors"]))
    result["instruction_markers"].sort()
    last_message = messages[-1] if messages and isinstance(messages[-1], dict) else {}
    first_non_system = messages[1] if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system" and len(messages) > 1 else (messages[0] if messages else {})
    if not isinstance(first_non_system, dict) or first_non_system.get("role") != "user":
        result["message_shape_errors"].append("first_non_system_message_not_user")
    if messages and last_message.get("role") != "assistant":
        result["message_shape_errors"].append("last_message_not_assistant")
    result["message_shape_errors"] = sorted(set(result["message_shape_errors"]))
    result["canonical_messages_shape_valid"] = not result["message_shape_errors"]
    final_assistant_answer = (
        last_message.get("role") == "assistant"
        and bool(str(last_message.get("content") or "").strip() or str(last_message.get("reasoning_content") or "").strip())
        and not bool(last_message.get("tool_calls"))
    )
    result["complete_tool_cycles"] = (
        result["canonical_messages_shape_valid"] and result["tool_calls"] > 0 and not result["tool_errors"]
        and result["tool_calls"] == result["tool_results"] and final_assistant_answer
    )
    result["multi_call_tool_trace"] = result["complete_tool_cycles"] and result["tool_calls"] >= 2
    return result


def audit_sample(path: Path, *, max_records: int, max_bytes: int) -> dict[str, Any]:
    if type(max_records) is not int or max_records < 1 or max_records > 1000:
        raise ValueError("max_records must be between 1 and 1000")
    if type(max_bytes) is not int or max_bytes < 1 or max_bytes > 10 * 1024 * 1024:
        raise ValueError("max_bytes must be between 1 and 10485760")
    rows = malformed = bytes_read = 0
    sample_digest = hashlib.sha256()
    counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    shape_errors: Counter[str] = Counter()
    instruction_counts: Counter[str] = Counter()
    label_records = verifier_records = license_records = revision_records = 0
    byte_cap_reached = record_cap_reached = False
    with path.open("rb") as handle:
        while True:
            if rows >= max_records:
                record_cap_reached = True
                break
            # readline(size) prevents a malformed single huge line from making
            # the sample limit meaningless. One extra byte detects truncation.
            remaining_plus_probe = max_bytes - bytes_read + 1
            raw = handle.readline(remaining_plus_probe)
            if not raw:
                break
            if len(raw) > max_bytes - bytes_read:
                byte_cap_reached = True
                break
            bytes_read += len(raw)
            sample_digest.update(raw)
            if not raw.strip():
                continue
            rows += 1
            try:
                record = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError):
                malformed += 1
                counts["malformed_json"] += 1
                continue
            observed = inspect_record(record)
            counts["canonical_messages_shape_valid"] += int(observed["canonical_messages_shape_valid"])
            counts["records_with_tool_calls"] += int(observed["tool_calls"] > 0)
            counts["complete_tool_cycle_records"] += int(observed["complete_tool_cycles"])
            counts["multi_call_tool_records"] += int(observed["multi_call_tool_trace"])
            counts["tool_calls"] += observed["tool_calls"]
            counts["tool_results"] += observed["tool_results"]
            label_records += bool(observed["task_labels"])
            verifier_records += observed["has_verifier_evidence_field"]
            license_records += observed["source_license_present"]
            revision_records += observed["source_revision_sha_present"]
            for label in observed["task_labels"]:
                task_counts[label] += 1
            for marker in observed["instruction_markers"]:
                instruction_counts[marker] += 1
            for error in observed["tool_errors"]:
                errors[error] += 1
            for error in observed["message_shape_errors"]:
                shape_errors[error] += 1
    return {
        "status": "SAMPLE_AUDIT_ONLY",
        "input_name": path.name,
        "sampled_nonblank_records": rows,
        "malformed_json_records": malformed,
        "sampled_bytes": bytes_read,
        "sampled_prefix_sha256": sample_digest.hexdigest(),
        "sampled_prefix_sha256_is_full_file_sha": False,
        "limits": {"max_records": max_records, "max_bytes": max_bytes},
        "byte_cap_reached": byte_cap_reached,
        "record_cap_reached": record_cap_reached,
        "coverage": dict(sorted(counts.items())),
        "task_label_record_counts": dict(sorted(task_counts.items())),
        "instruction_marker_record_counts": dict(sorted(instruction_counts.items())),
        "tool_schema_issue_record_counts": dict(sorted(errors.items())),
        "message_shape_issue_record_counts": dict(sorted(shape_errors.items())),
        "metadata_presence": {
            "records_with_any_task_label": label_records,
            "records_with_verifier_evidence_field": verifier_records,
            "records_with_license": license_records,
            "records_with_sha_revision": revision_records,
        },
        "not_assessed": ["answer_truth", "verifier_validity", "tool_execution_semantics", "benchmark_contamination", "license_applicability", "trainability"],
        "content_emitted": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-records", type=int, default=100)
    parser.add_argument("--max-bytes", type=int, default=1024 * 1024)
    args = parser.parse_args(argv)
    try:
        result = audit_sample(args.input, max_records=args.max_records, max_bytes=args.max_bytes)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "sampled_nonblank_records": result["sampled_nonblank_records"], "sampled_bytes": result["sampled_bytes"], "content_emitted": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

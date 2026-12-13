from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
MAIN = Path.cwd().resolve()
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(MAIN / "tools"))
from review_evidence_adapter import (  # noqa: E402
    EVIDENCE_SCHEMA, VIEW_SCHEMA, EvidenceError, adapt_evidence,
)
from semantic_blind_renderer import RendererError  # noqa: E402


def view(messages, blind_id="synthetic-reviewer-view-1"):
    return {"schema": VIEW_SCHEMA, "blind_id": blind_id, "messages": messages}


def evidence(mi, role, path, quote, occurrence=1):
    return {"schema": EVIDENCE_SCHEMA, "message_index": mi, "role": role,
            "field_path": path, "raw_quote": quote, "occurrence": occurrence}


def synthetic_helper_context(v):
    # Test-only fixture using the existing renderer to build its valid packet
    # envelope. The sample digest and packet are synthetic, not source evidence.
    from semantic_blind_renderer import (
        PROJECTION_SCHEMA, blind_case,
    )
    from semantic_blind_review_contract import packet_file_sha256
    projection = {
        "schema": PROJECTION_SCHEMA,
        "status": "PRIVATE_SOURCE_BOUND_PROJECTION_NOT_REVIEWED_NOT_RELEASE",
        "release_authorized": False,
        "training_release": "NOT_ISSUED",
        "sample_id_sha256": "a" * 64,
        "scope": "8k/train",
        "messages": v["messages"],
    }
    packet, _ = blind_case(1, projection)
    return {
        "blind_id": v["blind_id"],
        "case_packet": packet,
        "expected_case_number": 1,
        "expected_case_packet_file_sha256": packet_file_sha256(packet),
        "expected_projection_sha256": packet["projection_sha256"],
        "expected_messages_sha256": packet["messages_sha256"],
    }


def test_existing_public_quote_validator_adapter_and_view_only_status():
    messages = [
        {"role": "user", "content": "Calculate A+B."},
        {"role": "assistant", "reasoning_content": "Check A+B", "content": "A+B"},
    ]
    v = view(messages)
    ev = evidence(1, "assistant", "/messages/1/reasoning_content", "A+B")
    standalone = adapt_evidence(v, ev)
    assert standalone["status"] == "VIEW_ONLY_NOT_SOURCE_BOUND"
    assert standalone["start_codepoint"] == 6
    assert standalone["semantic_assessment"] == "NOT_PERFORMED"
    assert standalone["formal_release"] is False

    bound_to_supplied = adapt_evidence(v, ev, helper_context=synthetic_helper_context(v))
    assert bound_to_supplied["status"] == "SUPPLIED_PACKET_HASHES_MATCH_QUOTE_NOT_AUTHENTICATED"
    assert bound_to_supplied["start_codepoint"] == standalone["start_codepoint"]
    assert bound_to_supplied["substring_sha256"] == hashlib.sha256(b"A+B").hexdigest()


def test_content_and_reasoning_are_distinct_fields_and_literals_are_exact():
    v = view([{"role": "assistant", "content": "Use x+y", "reasoning_content": "Use X+Y"}])
    correct_reasoning = adapt_evidence(v, evidence(0, "assistant", "/messages/0/reasoning_content", "X+Y"))
    assert correct_reasoning["start_codepoint"] == 4
    with pytest.raises(EvidenceError):
        adapt_evidence(v, evidence(0, "assistant", "/messages/0/content", "X+Y"))
    with pytest.raises(EvidenceError):
        adapt_evidence(v, evidence(0, "assistant", "/messages/0/content", "x-y"))
    with pytest.raises(EvidenceError):
        adapt_evidence(v, evidence(0, "assistant", "/messages/0/content", "X+Y"))


def test_nested_tool_pointer_escape_and_overlapping_occurrence_are_exact():
    v = view([{"role": "assistant", "tool_calls": [{
        "function": {"arguments": {"a/b": "aaaa"}}
    }]}])
    ev = evidence(0, "assistant", "/messages/0/tool_calls/0/function/arguments/a~1b", "aa", 2)
    result = adapt_evidence(v, ev)
    assert result["message_relative_field_path"] == "/tool_calls/0/function/arguments/a~1b"
    assert result["occurrence_zero_based"] == 1
    assert (result["start_codepoint"], result["end_codepoint"]) == (1, 3)
    with pytest.raises(EvidenceError):
        adapt_evidence(v, evidence(0, "assistant", ev["field_path"], "aa", 4))


def test_unicode_offsets_are_codepoints_not_utf8_bytes():
    v = view([{"role": "assistant", "content": "A🙂éZ"}])
    result = adapt_evidence(v, evidence(0, "assistant", "/messages/0/content", "🙂é"))
    assert (result["start_codepoint"], result["end_codepoint"]) == (1, 3)
    assert result["end_codepoint"] != len("A🙂é".encode("utf-8"))


@pytest.mark.parametrize("ev", [
    evidence(True, "assistant", "/messages/0/content", "x"),
    evidence(0, "user", "/messages/0/content", "x"),
    evidence(0, "assistant", "/messages/00/content", "x"),
    evidence(0, "assistant", "/messages/0/../content", "x"),
    evidence(0, "assistant", "/messages/0/content~2", "x"),
    evidence(0, "assistant", "/messages/2/content", "x"),
    evidence(0, "assistant", "/messages/0/content", "x", True),
    evidence(0, "assistant", "/messages/0/content", "x", 0),
])
def test_invalid_pointer_role_index_or_occurrence_fails_closed(ev):
    with pytest.raises(EvidenceError):
        adapt_evidence(view([{"role": "assistant", "content": "x"}]), ev)


def test_unknown_view_or_evidence_fields_and_wrong_helper_pins_rejected():
    v = view([{"role": "assistant", "content": "literal"}])
    bad_view = dict(v, source_id="must-not-be-smuggled")
    with pytest.raises(EvidenceError):
        adapt_evidence(bad_view, evidence(0, "assistant", "/messages/0/content", "literal"))
    bad_evidence = dict(evidence(0, "assistant", "/messages/0/content", "literal"), confidence=1.0)
    with pytest.raises(EvidenceError):
        adapt_evidence(v, bad_evidence)
    context = synthetic_helper_context(v)
    context["expected_messages_sha256"] = "0" * 64
    with pytest.raises(RendererError):
        adapt_evidence(v, evidence(0, "assistant", "/messages/0/content", "literal"),
                       helper_context=context)


def test_markup_or_grammar_rewrite_is_not_a_literal_quote():
    v = view([{"role":"assistant", "content":"CPU **two** cores; it performs jointly."}])
    for quote in ("CPU two cores", "it performs well."):
        with pytest.raises(EvidenceError):
            adapt_evidence(v, evidence(0,"assistant","/messages/0/content",quote))

@pytest.mark.parametrize("which", ["view", "evidence"])
def test_unsupported_schema_is_refused(which):
    v=view([{"role":"assistant","content":"literal"}])
    e=evidence(0,"assistant","/messages/0/content","literal")
    (v if which=="view" else e)["schema"]="UNSUPPORTED_SCHEMA"
    with pytest.raises(EvidenceError): adapt_evidence(v,e)

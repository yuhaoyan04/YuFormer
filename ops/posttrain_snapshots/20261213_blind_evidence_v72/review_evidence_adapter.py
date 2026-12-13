"""Literal quote locator for custom blind views; no semantic adjudication.

The custom view is not a semantic76 projection or case packet. Source-bound
helper validation is optional and only checks the exact packet/hash pins that a
caller supplies; this module does not authenticate who supplied those pins.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

VIEW_SCHEMA = "reviewer_custom_view_v1"
EVIDENCE_SCHEMA = "reviewer_custom_evidence_v1"
OUTPUT_SCHEMA = "review_evidence_locator_v1"
MAX_MESSAGES = 4096
MAX_NODES = 100000
MAX_DEPTH = 64
MAX_QUOTE_CHARS = 1 << 16
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
INDEX_RE = re.compile(r"0|[1-9][0-9]*\Z")


class EvidenceError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _need(ok: bool, code: str) -> None:
    if not ok:
        raise EvidenceError(code)


def _validate_json_tree(value) -> None:
    stack = [(value, 1)]
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        _need(depth <= MAX_DEPTH and count <= MAX_NODES, "JSON_TREE_LIMIT")
        if node is None or type(node) in (str, bool, int):
            continue
        if type(node) is float:
            _need(math.isfinite(node), "JSON_NONFINITE")
        elif type(node) is list:
            stack.extend((child, depth + 1) for child in node)
        elif type(node) is dict:
            _need(all(type(key) is str for key in node), "JSON_KEY_TYPE")
            stack.extend((child, depth + 1) for child in node.values())
        else:
            raise EvidenceError("JSON_VALUE_TYPE")


def _canonical(value) -> bytes:
    _validate_json_tree(value)
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8", "strict")
    except (TypeError, ValueError, UnicodeError):
        raise EvidenceError("CANONICAL_JSON_INVALID") from None


def _view(view):
    _need(type(view) is dict and set(view) == {"schema", "blind_id", "messages"},
          "VIEW_SHAPE")
    _need(view["schema"] == VIEW_SCHEMA, "VIEW_SCHEMA")
    _need(type(view["blind_id"]) is str and 0 < len(view["blind_id"]) <= 256
          and "\x00" not in view["blind_id"], "BLIND_ID")
    messages = view["messages"]
    _need(type(messages) is list and 0 < len(messages) <= MAX_MESSAGES, "MESSAGES_SHAPE")
    for message in messages:
        _need(type(message) is dict and type(message.get("role")) is str
              and message["role"] != "", "MESSAGE_ROLE")
    _canonical(messages)
    return messages


def _decode_pointer_token(token: str) -> str:
    _need(re.search(r"~(?![01])", token) is None, "POINTER_ESCAPE")
    decoded = token.replace("~1", "/").replace("~0", "~")
    _need(decoded not in (".", ".."), "POINTER_TRAVERSAL")
    return decoded


def _split_absolute_field_path(field_path, message_index):
    _need(type(field_path) is str and field_path.startswith("/"), "FIELD_PATH")
    raw_tokens = field_path[1:].split("/")
    _need(len(raw_tokens) >= 3, "FIELD_PATH")
    tokens = [_decode_pointer_token(token) for token in raw_tokens]
    _need(tokens[0] == "messages", "FIELD_PATH_ROOT")
    _need(INDEX_RE.fullmatch(raw_tokens[1]) is not None, "FIELD_PATH_INDEX")
    _need(type(message_index) is int and int(raw_tokens[1]) == message_index,
          "FIELD_PATH_MESSAGE_MISMATCH")
    relative = "/" + "/".join(raw_tokens[2:])
    return relative


def _resolve(root, pointer):
    # JSON Pointer relative to a message object. The public renderer helper is
    # also called when supplied a real adapter context; this local resolution
    # enables the explicitly view-only mode without inventing a packet.
    _need(type(pointer) is str and pointer.startswith("/"), "FIELD_PATH")
    value = root
    for raw_token in pointer[1:].split("/"):
        token = _decode_pointer_token(raw_token)
        if type(value) is dict:
            _need(token in value, "POINTER_MISSING")
            value = value[token]
        elif type(value) is list:
            _need(INDEX_RE.fullmatch(raw_token) is not None, "POINTER_ARRAY_INDEX")
            index = int(raw_token)
            _need(index < len(value), "POINTER_ARRAY_INDEX")
            value = value[index]
        else:
            raise EvidenceError("POINTER_TYPE")
    _need(type(value) is str, "QUOTE_FIELD_NOT_TEXT")
    return value


def _quote_occurrence(text, quote, occurrence_1based):
    _need(type(quote) is str and 0 < len(quote) <= MAX_QUOTE_CHARS, "QUOTE_TEXT")
    _need(type(occurrence_1based) is int and occurrence_1based >= 1, "OCCURRENCE")
    positions = []
    at = 0
    while True:
        at = text.find(quote, at)
        if at < 0:
            break
        positions.append(at)
        at += 1  # Count overlapping literal occurrences.
    _need(occurrence_1based <= len(positions), "QUOTE_NOT_FOUND")
    return positions[occurrence_1based - 1]


def _public_quote_api():
    # Lazy imports so the view-only adapter remains decoupled from the original
    # semantic76 packet format. No import is performed by source-only review.
    from semantic_blind_renderer import validate_quote
    from semantic_blind_review_contract import packet_file_sha256
    return validate_quote, packet_file_sha256


def _helper_context(view, context):
    required = {
        "blind_id", "case_packet", "expected_case_number",
        "expected_case_packet_file_sha256", "expected_projection_sha256",
        "expected_messages_sha256",
    }
    _need(type(context) is dict and set(context) == required, "HELPER_CONTEXT_SHAPE")
    _need(context["blind_id"] == view["blind_id"], "HELPER_BLIND_ID_MISMATCH")
    _need(type(context["expected_case_number"]) is int
          and context["expected_case_number"] >= 1, "HELPER_CASE_NUMBER")
    for field in ("expected_case_packet_file_sha256", "expected_projection_sha256",
                  "expected_messages_sha256"):
        _need(type(context[field]) is str and SHA256_RE.fullmatch(context[field]) is not None,
              "HELPER_HASH_SHAPE")
    packet = context["case_packet"]
    _need(type(packet) is dict and packet.get("messages") == view["messages"],
          "HELPER_MESSAGES_MISMATCH")
    validate_quote, packet_file_sha256 = _public_quote_api()
    _need(packet_file_sha256(packet) == context["expected_case_packet_file_sha256"],
          "HELPER_PACKET_FILE_HASH")
    return validate_quote


def adapt_evidence(view, evidence, *, helper_context=None):
    """Validate literal evidence and return a locator, never a semantic verdict.

    evidence.field_path is absolute from the custom view root, e.g.
    `/messages/2/reasoning_content` or a nested tool-argument path. Its
    `occurrence` is 1-based; the existing renderer helper takes zero-based
    occurrences relative to one message.
    """
    messages = _view(view)
    _need(type(evidence) is dict and set(evidence) == {
        "schema", "message_index", "role", "field_path", "raw_quote", "occurrence"
    }, "EVIDENCE_SHAPE")
    _need(evidence["schema"] == EVIDENCE_SCHEMA, "EVIDENCE_SCHEMA")
    mi = evidence["message_index"]
    _need(type(mi) is int and 0 <= mi < len(messages), "MESSAGE_INDEX")
    _need(type(evidence["role"]) is str and evidence["role"] == messages[mi]["role"],
          "ROLE_MISMATCH")
    relative_path = _split_absolute_field_path(evidence["field_path"], mi)
    field_text = _resolve(messages[mi], relative_path)
    quote = evidence["raw_quote"]
    occurrence_1based = evidence["occurrence"]
    start = _quote_occurrence(field_text, quote, occurrence_1based)
    end = start + len(quote)
    digest = hashlib.sha256(quote.encode("utf-8", "strict")).hexdigest()

    if helper_context is None:
        helper_result = None
        binding_status = "VIEW_ONLY_NOT_SOURCE_BOUND"
    else:
        validate_quote = _helper_context(view, helper_context)
        packet = helper_context["case_packet"]
        helper_result = validate_quote(
            packet,
            expected_projection_sha256=helper_context["expected_projection_sha256"],
            expected_messages_sha256=helper_context["expected_messages_sha256"],
            expected_case_number=helper_context["expected_case_number"],
            message_index=mi,
            field_path=relative_path,
            raw_quote=quote,
            occurrence=occurrence_1based - 1,
        )
        _need(helper_result["role"] == evidence["role"]
              and helper_result["start_codepoint"] == start
              and helper_result["end_codepoint"] == end
              and helper_result["substring_sha256"] == digest,
              "HELPER_LOCATOR_DISAGREEMENT")
        # Matching caller-supplied pins validate bytes/fields, not the trustworthiness
        # of the packet issuer. No identity or authority is inferred here.
        binding_status = "SUPPLIED_PACKET_HASHES_MATCH_QUOTE_NOT_AUTHENTICATED"

    return {
        "schema": OUTPUT_SCHEMA,
        "status": binding_status,
        "blind_id": view["blind_id"],
        "message_index": mi,
        "role": evidence["role"],
        "field_path": evidence["field_path"],
        "message_relative_field_path": relative_path,
        "raw_quote": quote,
        "occurrence_1based": occurrence_1based,
        "occurrence_zero_based": occurrence_1based - 1,
        "start_codepoint": start,
        "end_codepoint": end,
        "substring_sha256": digest,
        "semantic_assessment": "NOT_PERFORMED",
        "root_adjudication": "NOT_ISSUED",
        "formal_release": False,
    }

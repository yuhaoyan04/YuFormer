"""Complete-message review binding for versioned blind renderer packets.

Checks hashes/schema/evidence spans only. It cannot adjudicate semantic truth or release.
"""
from __future__ import annotations
import hashlib, json, math, re

PACKET_SCHEMA = "semantic76_blind_review_case_v1"
PACKET_STATUS = "BLIND_PRIVATE_REVIEW_PACKET_NOT_ADJUDICATED"
REVIEW_SCHEMA = "private_semantic_blind_packet_review_v3"
REVIEW_ORIGIN = "LLM_ASSISTED_CANDIDATE_REVIEW"
TASK_MODES = {"factual_answer", "fiction_continuation", "illustrative_edit", "code_generation", "math_reasoning", "tool_use", "mixed_or_unspecified"}
AXES = {"FINAL", "REASONING", "INSTRUCTION", "DOMAIN_BOUNDARY", "FACTUAL_GROUNDING"}
ASSESSMENTS = {"pass", "issue", "uncertain", "not_applicable"}
LABELS = {"candidate_correct", "candidate_incorrect", "unverifiable", "review"}
_SHA = re.compile(r"[0-9a-f]{64}\Z")
MAX_BYTES = 4 * 1024 * 1024
MAX_DEPTH = 64
MAX_NODES = 100000
MAX_MESSAGES = 256
MAX_SPANS_PER_AXIS = 32

class ContractError(ValueError):
    """Stable error code; contains no message content."""
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)

def _need(ok, code):
    if not ok:
        raise ContractError(code)

def canonical_json(value) -> bytes:
    try:
        out = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8", "strict")
    except (TypeError, ValueError, UnicodeError):
        raise ContractError("CANONICAL_JSON_INVALID") from None
    _need(len(out) <= MAX_BYTES, "CANONICAL_BYTES_LIMIT")
    return out

def canonical_object_sha256(value) -> str:
    """SHA-256 of canonical JSON object bytes, with NO trailing LF."""
    return hashlib.sha256(canonical_json(value)).hexdigest()

def raw_file_sha256(raw: bytes) -> str:
    """SHA-256 of exact file bytes; deliberately separate from object hashing."""
    _need(type(raw) is bytes, "FILE_BYTES_TYPE")
    return hashlib.sha256(raw).hexdigest()

def packet_file_sha256(packet: dict) -> str:
    """Hash canonical renderer packet bytes, which are canonical JSON plus one LF."""
    return hashlib.sha256(canonical_json(packet) + b"\n").hexdigest()

def _validate_json_tree(value):
    stack = [(value, 1)]
    count = 0
    while stack:
        item, depth = stack.pop()
        count += 1
        _need(depth <= MAX_DEPTH and count <= MAX_NODES, "JSON_TREE_LIMIT")
        if item is None or type(item) in (str, bool, int):
            continue
        if type(item) is float:
            _need(math.isfinite(item), "JSON_NONFINITE")
        elif type(item) is list:
            stack.extend((child, depth + 1) for child in item)
        elif type(item) is dict:
            _need(all(type(key) is str for key in item), "JSON_KEY_TYPE")
            stack.extend((child, depth + 1) for child in item.values())
        else:
            raise ContractError("JSON_VALUE_TYPE")

def _sha(value):
    return type(value) is str and _SHA.fullmatch(value) is not None

def _message_sha(messages):
    _need(type(messages) is list and 0 < len(messages) <= MAX_MESSAGES, "PACKET_MESSAGES")
    _validate_json_tree(messages)
    for message in messages:
        _need(type(message) is dict and type(message.get("role")) is str and bool(message["role"]), "PACKET_MESSAGE_ROLE")
    return hashlib.sha256(canonical_json(messages)).hexdigest()

def _validate_packet(packet, *, expected_case_number,
                     expected_case_packet_file_sha256,
                     expected_projection_sha256,
                     expected_messages_sha256):
    _need(type(packet) is dict, "PACKET_TYPE")
    _need(packet.get("schema") == PACKET_SCHEMA and packet.get("status") == PACKET_STATUS, "PACKET_SCHEMA_STATUS")
    _need(type(expected_case_number) is int and expected_case_number >= 1
          and type(packet.get("case_number")) is int
          and packet["case_number"] == expected_case_number, "PACKET_CASE_BINDING")
    for value, code in ((expected_case_packet_file_sha256, "EXPECTED_CASE_SHA"),
                        (expected_projection_sha256, "EXPECTED_PROJECTION_SHA"),
                        (expected_messages_sha256, "EXPECTED_MESSAGES_SHA")):
        _need(_sha(value), code)
    _need(packet.get("projection_sha256") == expected_projection_sha256, "PACKET_PROJECTION_EXTERNAL_BINDING")
    _need(packet.get("messages_sha256") == expected_messages_sha256, "PACKET_MESSAGES_EXTERNAL_BINDING")
    computed_messages = _message_sha(packet.get("messages"))
    _need(computed_messages == packet["messages_sha256"] == expected_messages_sha256,
          "PACKET_MESSAGES_RECOMPUTE_MISMATCH")
    computed_packet_file = packet_file_sha256(packet)
    _need(computed_packet_file == expected_case_packet_file_sha256,
          "PACKET_FILE_RECOMPUTE_MISMATCH")
    return {"case_number": expected_case_number,
            "case_packet_file_sha256": computed_packet_file,
            "projection_sha256": expected_projection_sha256,
            "messages_sha256": computed_messages}

def _pointer_value(root, pointer):
    _need(type(pointer) is str and pointer.startswith("/"), "SPAN_POINTER")
    value = root
    for token in pointer[1:].split("/"):
        _need(re.search(r"~(?![01])", token) is None, "SPAN_POINTER_ESCAPE")
        token = token.replace("~1", "/").replace("~0", "~")
        if type(value) is dict:
            _need(token in value, "SPAN_POINTER_MISSING")
            value = value[token]
        elif type(value) is list:
            _need(re.fullmatch(r"0|[1-9][0-9]*", token) is not None, "SPAN_ARRAY_INDEX")
            index = int(token)
            _need(index < len(value), "SPAN_ARRAY_INDEX")
            value = value[index]
        else:
            raise ContractError("SPAN_POINTER_TYPE")
    _need(type(value) is str, "SPAN_LEAF_NOT_TEXT")
    return value

def _validate_span(span, messages):
    required = {"message_index", "role", "field_path", "start_codepoint", "end_codepoint", "substring_sha256"}
    _need(type(span) is dict and set(span) == required, "SPAN_SHAPE")
    mi = span["message_index"]
    _need(type(mi) is int and 0 <= mi < len(messages), "SPAN_MESSAGE_INDEX")
    message = messages[mi]
    _need(span["role"] == message["role"], "SPAN_ROLE")
    start, end = span["start_codepoint"], span["end_codepoint"]
    _need(type(start) is int and type(end) is int and 0 <= start < end, "SPAN_RANGE")
    text = _pointer_value(message, span["field_path"])
    _need(end <= len(text), "SPAN_OUT_OF_RANGE")
    digest = hashlib.sha256(text[start:end].encode("utf-8", "strict")).hexdigest()
    _need(_sha(span["substring_sha256"]) and span["substring_sha256"] == digest, "SPAN_HASH")

def validate_review(review, packet, *, expected_case_number,
                    expected_case_packet_file_sha256,
                    expected_projection_sha256,
                    expected_messages_sha256):
    """Bind a review to the current renderer packet and all independent external pins."""
    binding = _validate_packet(packet,
        expected_case_number=expected_case_number,
        expected_case_packet_file_sha256=expected_case_packet_file_sha256,
        expected_projection_sha256=expected_projection_sha256,
        expected_messages_sha256=expected_messages_sha256)
    required = {"schema", "case_number", "case_packet_file_sha256", "projection_sha256", "messages_sha256",
                "task_mode", "label", "axes", "assessment_origin", "root_adjudication", "formal_release"}
    _need(type(review) is dict and set(review) == required, "REVIEW_SHAPE")
    _need(review["schema"] == REVIEW_SCHEMA, "REVIEW_SCHEMA")
    _need(type(review["case_number"]) is int and review["case_number"] == binding["case_number"]
          and review["case_packet_file_sha256"] == binding["case_packet_file_sha256"]
          and review["projection_sha256"] == binding["projection_sha256"]
          and review["messages_sha256"] == binding["messages_sha256"], "REVIEW_EXTERNAL_BINDING")
    _need(type(review["task_mode"]) is str and review["task_mode"] in TASK_MODES, "REVIEW_TASK_MODE")
    _need(type(review["label"]) is str and review["label"] in LABELS, "REVIEW_LABEL")
    _need(review["assessment_origin"] == REVIEW_ORIGIN, "REVIEW_ORIGIN")
    _need(review["root_adjudication"] == "NOT_ISSUED" and review["formal_release"] is False,
          "REVIEW_SELF_RELEASE_FORBIDDEN")
    axes = review["axes"]
    _need(type(axes) is dict and set(axes) == AXES, "REVIEW_AXES")
    states = []
    for axis in sorted(AXES):
        item = axes[axis]
        _need(type(item) is dict and set(item) == {"assessment", "evidence_spans"}, "AXIS_SHAPE")
        assessment, spans = item["assessment"], item["evidence_spans"]
        _need(type(assessment) is str and assessment in ASSESSMENTS
              and type(spans) is list and len(spans) <= MAX_SPANS_PER_AXIS, "AXIS_VALUE")
        if assessment == "issue":
            _need(bool(spans), "ISSUE_REQUIRES_EVIDENCE")
        if assessment == "not_applicable":
            _need(not spans, "NOT_APPLICABLE_HAS_EVIDENCE")
        for span in spans:
            _validate_span(span, packet["messages"])
        states.append(assessment)
    if review["label"] == "candidate_correct":
        _need("pass" in states and not ({"issue", "uncertain"} & set(states)), "CORRECT_AXIS_CONSISTENCY")
    elif review["label"] == "candidate_incorrect":
        _need("issue" in states, "INCORRECT_REQUIRES_ISSUE")
    else:
        _need("uncertain" in states, "UNCERTAINTY_LABEL_REQUIRED")
    return {"status": "STRUCTURAL_BINDING_VALID_SEMANTIC_TRUTH_UNVERIFIED",
            **binding, "root_adjudication": "NOT_ISSUED", "formal_release": False}

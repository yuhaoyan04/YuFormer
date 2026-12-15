"""Build lossless, role-aware, UTF-8-bounded views for private semantic review.

This module consumes an already-authorized in-memory record. It performs no
filesystem access, imports no project packages, and executes no record content.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping

FIELDS = ("content", "reasoning_content", "tool_calls", "tool_call_id")
MAX_CHUNK_BYTES = 4096


def _chunks(text: str, limit: int) -> list[dict]:
    """Split by Unicode code point without truncation or invalid UTF-8 slices."""
    parts: list[dict] = []
    current: list[str] = []
    current_bytes = 0
    start = 0
    for char in text:
        width = len(char.encode("utf-8"))
        if width > limit:
            raise ValueError("chunk_limit_smaller_than_utf8_codepoint")
        if current and current_bytes + width > limit:
            value = "".join(current)
            parts.append({"chunk_index": len(parts), "byte_start": start,
                          "byte_end": start + current_bytes, "text": value})
            start += current_bytes
            current = []
            current_bytes = 0
        current.append(char)
        current_bytes += width
    if current:
        value = "".join(current)
        parts.append({"chunk_index": len(parts), "byte_start": start,
                      "byte_end": start + current_bytes, "text": value})
    return parts


def _field_value(message: Mapping, field: str) -> tuple[str, str, bytes]:
    present = field in message
    value = message.get(field)
    if not present:
        return "missing", "", b""
    if value is None:
        return "null", "", b""
    if field == "tool_calls":
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("tool_calls_not_finite_json") from exc
        return "json", text, text.encode("utf-8")
    if not isinstance(value, str):
        raise ValueError("message_text_field_not_string_or_null")
    kind = "empty_string" if value == "" else "string"
    return kind, value, value.encode("utf-8")


def build_role_aware_view(record: Mapping, *, max_chunk_bytes: int = MAX_CHUNK_BYTES) -> dict:
    """Return every message field with explicit role/index and byte coverage."""
    if type(max_chunk_bytes) is not int or not 4 <= max_chunk_bytes <= MAX_CHUNK_BYTES:
        raise ValueError("max_chunk_bytes_out_of_range")
    if not isinstance(record, Mapping):
        raise ValueError("record_must_be_mapping")
    messages = record.get("messages")
    if not isinstance(messages, list):
        raise ValueError("messages_must_be_list")

    views: list[dict] = []
    roles: Counter[str] = Counter()
    field_counts: Counter[str] = Counter()
    payload_bytes = 0
    for message_index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError("message_must_be_mapping")
        role = message.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("message_role_missing_or_invalid")
        roles[role] += 1
        for field in FIELDS:
            kind, text, raw = _field_value(message, field)
            chunks = _chunks(text, max_chunk_bytes)
            digest = hashlib.sha256(raw).hexdigest()
            views.append({
                "message_index": message_index,
                "role": role,
                "field": field,
                "present": field in message,
                "value_kind": kind,
                "total_utf8_bytes": len(raw),
                "sha256": digest,
                "chunk_count": len(chunks),
                "chunks": chunks,
            })
            field_counts[field] += 1
            payload_bytes += len(raw)

    return {
        "schema": "yuformer.role-aware-review-view.v1",
        "chunk_bytes_limit": max_chunk_bytes,
        "message_count": len(messages),
        "field_envelope_count": len(views),
        "role_counts": dict(sorted(roles.items())),
        "field_counts": dict(sorted(field_counts.items())),
        "payload_utf8_bytes": payload_bytes,
        "fields": views,
    }


def validate_role_aware_view(record: Mapping, view: Mapping) -> dict:
    """Fail closed unless the supplied view exactly covers the source record."""
    if not isinstance(view, Mapping):
        raise ValueError("view_must_be_mapping")
    limit = view.get("chunk_bytes_limit")
    expected = build_role_aware_view(record, max_chunk_bytes=limit)
    if dict(view) != expected:
        raise ValueError("review_view_missing_duplicate_reordered_or_changed_content")
    return {
        "valid": True,
        "message_count": expected["message_count"],
        "field_envelope_count": expected["field_envelope_count"],
        "chunk_count": sum(item["chunk_count"] for item in expected["fields"]),
        "payload_utf8_bytes": expected["payload_utf8_bytes"],
    }

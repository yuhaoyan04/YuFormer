"""Pure in-memory packetization for already parsed semantic projections.

No filesystem, terminal, IPC, model, or private-input access occurs here.
Packets are canonical UTF-8 JSON bytes. Consumers must verify the complete
manifest and reconstruct before treating a displayed packet set as complete.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

PROJECTION_SCHEMA = "semantic_projection_v1"
PACKET_SCHEMA = "semantic_review_display_packet_v1"
MANIFEST_SCHEMA = "semantic_review_display_manifest_v1"

DEFAULT_PACKET_BYTES = 4096
MAX_PACKET_BYTES = 8192
MIN_PACKET_BYTES = 128
MAX_MESSAGES = 256
MAX_MESSAGE_CODEPOINTS = 1_000_000
MAX_TOTAL_PROJECTION_BYTES = 4 * 1024 * 1024
MAX_CANONICAL_PROJECTION_BYTES = MAX_TOTAL_PROJECTION_BYTES + 64 * 1024
MAX_ROLE_CODEPOINTS = 128
MAX_FILENAME_CODEPOINTS = 256
MAX_ID_CODEPOINTS = 512
MAX_PACKETS = 8192
MAX_MANIFEST_BYTES = 4 *  1024 * 1024
MAX_TOTAL_WIRE_BYTES = 8 * 1024 * 1024


class PacketError(ValueError):
    """Stable data-only packetization failure code."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _exact_int(value: Any) -> bool:
    return type(value) is int


def _canonical_bytes(value: Any, *, limit: int = MAX_TOTAL_WIRE_BYTES) -> bytes:
    try:
        raw = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8", errors="strict")
    except (TypeError, ValueError, UnicodeError):
        raise PacketError("CANONICAL_JSON_INVALID") from None
    if len(raw) > limit:
        raise PacketError("CANONICAL_BYTES_LIMIT")
    return raw


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_sha(value: dict[str, Any], digest_field: str) -> str:
    body = dict(value)
    body.pop(digest_field, None)
    return _sha256(_canonical_bytes(body))


def projection_digest(projection: dict[str, Any]) -> str:
    """Return the contract-compatible canonical digest for an input object."""
    _identity, digest, _content_bytes, _projection_bytes = _validate_projection(projection)
    return digest


def _validate_text(value: Any, code: str, max_codepoints: int, *, nonempty: bool = True) -> int:
    if not isinstance(value, str) or (nonempty and not value) or len(value) > max_codepoints or "\x00" in value:
        raise PacketError(code)
    try:
        return len(value.encode("utf-8", errors="strict"))
    except UnicodeError:
        raise PacketError("UNICODE_INVALID") from None


def _validate_projection(projection: Any) -> tuple[dict[str, Any], str, int, int]:
    required = {
        "schema", "file_index", "filename", "sample_id", "scope", "source_id",
        "stratum_id", "messages",
    }
    if not isinstance(projection, dict) or set(projection) != required:
        raise PacketError("PROJECTION_SHAPE")
    if projection["schema"] != PROJECTION_SCHEMA:
        raise PacketError("PROJECTION_SCHEMA")
    if not _exact_int(projection["file_index"]) or projection["file_index"] < 0:
        raise PacketError("FILE_INDEX_INVALID")
    _validate_text(projection["filename"], "FILENAME_INVALID", MAX_FILENAME_CODEPOINTS)
    for key in ("sample_id", "scope", "source_id", "stratum_id"):
        _validate_text(projection[key], "IDENTITY_INVALID", MAX_ID_CODEPOINTS)
    messages = projection["messages"]
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise PacketError("MESSAGES_INVALID")
    content_bytes_total = 0
    for message in messages:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise PacketError("MESSAGE_SHAPE")
        _validate_text(message["role"], "ROLE_INVALID", MAX_ROLE_CODEPOINTS)
        if not isinstance(message["content"], str) or len(message["content"]) > MAX_MESSAGE_CODEPOINTS:
            raise PacketError("CONTENT_INVALID")
        try:
            content_bytes_total += len(message["content"].encode("utf-8", errors="strict"))
        except UnicodeError:
            raise PacketError("UNICODE_INVALID") from None
        if content_bytes_total > MAX_TOTAL_PROJECTION_BYTES:
            raise PacketError("PROJECTION_CONTENT_LIMIT")
    projection_bytes = _canonical_bytes(projection, limit=MAX_CANONICAL_PROJECTION_BYTES)
    projection_sha = _sha256(projection_bytes)
    identity = {
        key: projection[key]
        for key in ("file_index", "filename", "sample_id", "scope", "source_id", "stratum_id")
    }
    return identity, projection_sha, content_bytes_total, len(projection_bytes)


def _escaped_char_bytes(char: str) -> int:
    """Byte length of one character inside an ensure_ascii=False JSON string."""
    code = ord(char)
    if char in {'"', "\\"}:
        return 2
    if code < 0x20:
        return 2 if char in "\b\t\n\f\r" else 6
    try:
        return len(char.encode("utf-8", errors="strict"))
    except UnicodeError:
        raise PacketError("UNICODE_INVALID") from None


def _empty_packet_template(
    identity: dict[str, Any], role: str, *, message_index: int,
    packet_cap: int,
) -> tuple[dict[str, Any], int]:
    packet = {
        "schema": PACKET_SCHEMA,
        "projection_sha256": "0" * 64,
        "manifest_sha256": "0" * 64,
        "identity": identity,
        "packet_index": MAX_PACKETS,
        "packet_count": MAX_PACKETS,
        "message_index": MAX_MESSAGES - 1,
        "role": role,
        "start_codepoint": MAX_MESSAGE_CODEPOINTS,
        "end_codepoint": MAX_MESSAGE_CODEPOINTS,
        "chunk_sha256": "0" * 64,
        "content": "",
        "packet_sha256": "0" * 64,
    }
    # Keep the actual message index in the sizing template only when it uses
    # more digits; the conservative maximum above already dominates it.
    base_bytes = len(_canonical_bytes(packet, limit=packet_cap))
    if base_bytes > packet_cap:
        raise PacketError("PACKET_METADATA_EXCEEDS_CAP")
    return packet, packet_cap - base_bytes


def packetize_projection(
    projection: dict[str, Any], *, packet_byte_cap: int = DEFAULT_PACKET_BYTES,
) -> dict[str, Any]:
    """Return canonical manifest/packet bytes for a parsed projection.

    Packet spans use Python Unicode code-point offsets. Empty content is
    represented in the manifest with an empty span list; it is never trimmed.
    """
    if not _exact_int(packet_byte_cap) or not MIN_PACKET_BYTES <= packet_byte_cap <= MAX_PACKET_BYTES:
        raise PacketError("PACKET_CAP_INVALID")
    identity, projection_sha, content_bytes_total, projection_bytes = _validate_projection(projection)
    packet_specs: list[dict[str, Any]] = []
    message_rows: list[dict[str, Any]] = []
    for message_index, message in enumerate(projection["messages"]):
        text = message["content"]
        role = message["role"]
        ranges: list[dict[str, Any]] = []
        if text:
            start = 0
            while start < len(text):
                _template, text_budget = _empty_packet_template(
                    identity, role, message_index=message_index, packet_cap=packet_byte_cap,
                )
                used = 0
                end = start
                while end < len(text):
                    char_bytes = _escaped_char_bytes(text[end])
                    if used + char_bytes > text_budget:
                        break
                    used += char_bytes
                    end += 1
                if end == start:
                    raise PacketError("CODEPOINT_DOES_NOT_FIT_PACKET")
                chunk = text[start:end]
                chunk_sha = _sha256(chunk.encode("utf-8", errors="strict"))
                packet_index = len(packet_specs)
                if packet_index >= MAX_PACKETS:
                    raise PacketError("PACKET_COUNT_LIMIT")
                packet_specs.append({
                    "packet_index": packet_index,
                    "message_index": message_index,
                    "role": role,
                    "start_codepoint": start,
                    "end_codepoint": end,
                    "chunk_sha256": chunk_sha,
                    "content": chunk,
                })
                ranges.append({
                    "packet_index": packet_index,
                    "start_codepoint": start,
                    "end_codepoint": end,
                    "chunk_sha256": chunk_sha,
                })
                start = end
        content = text.encode("utf-8", errors="strict")
        message_rows.append({
            "message_index": message_index,
            "role": role,
            "codepoint_length": len(text),
            "utf8_bytes": len(content),
            "content_sha256": _sha256(content),
            "ranges": ranges,
        })
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "projection_sha256": projection_sha,
        "identity": identity,
        "projection_bytes": projection_bytes,
        "projection_content_utf8_bytes": content_bytes_total,
        "packet_byte_cap": packet_byte_cap,
        "message_count": len(message_rows),
        "packet_count": len(packet_specs),
        "messages": message_rows,
        "manifest_sha256": "0" * 64,
    }
    manifest["manifest_sha256"] = _canonical_sha(manifest, "manifest_sha256")
    manifest_bytes = _canonical_bytes(manifest, limit=MAX_MANIFEST_BYTES)
    total_wire_bytes = len(manifest_bytes)
    if total_wire_bytes > MAX_TOTAL_WIRE_BYTES:
        raise PacketError("TOTAL_WIRE_BYTES_LIMIT")
    final_packets: list[bytes] = []
    count = len(packet_specs)
    for spec in packet_specs:
        packet = {
            "schema": PACKET_SCHEMA,
            "projection_sha256": projection_sha,
            "manifest_sha256": manifest["manifest_sha256"],
            "identity": identity,
            "packet_index": spec["packet_index"],
            "packet_count": count,
            "message_index": spec["message_index"],
            "role": spec["role"],
            "start_codepoint": spec["start_codepoint"],
            "end_codepoint": spec["end_codepoint"],
            "chunk_sha256": spec["chunk_sha256"],
            "content": spec["content"],
            "packet_sha256": "0" * 64,
        }
        packet["packet_sha256"] = _canonical_sha(packet, "packet_sha256")
        encoded = _canonical_bytes(packet, limit=packet_byte_cap)
        if len(encoded) > packet_byte_cap:
            raise PacketError("PACKET_SERIALIZED_CAP_EXCEEDED")
        next_total_wire_bytes = total_wire_bytes + len(encoded)
        if next_total_wire_bytes > MAX_TOTAL_WIRE_BYTES:
            raise PacketError("TOTAL_WIRE_BYTES_LIMIT")
        total_wire_bytes = next_total_wire_bytes
        final_packets.append(encoded)
    # Retain the aggregate invariant as a final guard even though each packet
    # is rejected before it can enter the returned packet collection.
    total_wire_bytes = len(manifest_bytes) + sum(map(len, final_packets))
    if total_wire_bytes > MAX_TOTAL_WIRE_BYTES:
        raise PacketError("TOTAL_WIRE_BYTES_LIMIT")
    return {
        "manifest": manifest,
        "manifest_bytes": manifest_bytes,
        "packets": tuple(final_packets),
    }


def _strict_load_canonical(raw: bytes, *, limit: int, code: str) -> dict[str, Any]:
    if not isinstance(raw, bytes) or not raw or len(raw) > limit:
        raise PacketError(code + "_SIZE")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise PacketError("JSON_DUPLICATE_KEY")
            result[key] = value
        return result

    def bad_constant(_raw: str) -> None:
        raise PacketError("JSON_NONFINITE")

    try:
        value = json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=pairs, parse_constant=bad_constant)
    except PacketError:
        raise
    except (UnicodeError, json.JSONDecodeError, ValueError):
        raise PacketError("JSON_INVALID") from None
    if not isinstance(value, dict) or _canonical_bytes(value, limit=limit) != raw:
        raise PacketError("JSON_NOT_CANONICAL")
    return value


def _validate_identity(identity: Any) -> None:
    keys = {"file_index", "filename", "sample_id", "scope", "source_id", "stratum_id"}
    if not isinstance(identity, dict) or set(identity) != keys:
        raise PacketError("IDENTITY_SHAPE")
    if not _exact_int(identity["file_index"]) or identity["file_index"] < 0:
        raise PacketError("IDENTITY_FILE_INDEX")
    _validate_text(identity["filename"], "IDENTITY_FILENAME", MAX_FILENAME_CODEPOINTS)
    for key in ("sample_id", "scope", "source_id", "stratum_id"):
        _validate_text(identity[key], "IDENTITY_VALUE", MAX_ID_CODEPOINTS)


def reconstruct_projection(
    manifest_bytes: bytes,
    packet_bytes: Iterable[bytes],
    *,
    expected_projection_sha256: str,
    packet_byte_cap: int | None = None,
) -> dict[str, Any]:
    """Verify an ordered complete packet set and reconstruct the projection."""
    if (not isinstance(expected_projection_sha256, str)
            or len(expected_projection_sha256) != 64
            or any(char not in "0123456789abcdef" for char in expected_projection_sha256)):
        raise PacketError("EXPECTED_PROJECTION_SHA_INVALID")
    manifest = _strict_load_canonical(manifest_bytes, limit=MAX_MANIFEST_BYTES, code="MANIFEST")
    expected_fields = {
        "schema", "projection_sha256", "identity", "projection_bytes",
        "projection_content_utf8_bytes", "packet_byte_cap", "message_count",
        "packet_count", "messages", "manifest_sha256",
    }
    if set(manifest) != expected_fields or manifest["schema"] != MANIFEST_SCHEMA:
        raise PacketError("MANIFEST_SHAPE")
    _validate_identity(manifest["identity"])
    if manifest["manifest_sha256"] != _canonical_sha(manifest, "manifest_sha256"):
        raise PacketError("MANIFEST_SHA_MISMATCH")
    if not isinstance(manifest["projection_sha256"], str) or len(manifest["projection_sha256"]) != 64:
        raise PacketError("MANIFEST_PROJECTION_SHA_SHAPE")
    if manifest["projection_sha256"] != expected_projection_sha256:
        raise PacketError("EXPECTED_PROJECTION_SHA_MISMATCH")
    cap = manifest["packet_byte_cap"]
    if not _exact_int(cap) or not MIN_PACKET_BYTES <= cap <= MAX_PACKET_BYTES:
        raise PacketError("MANIFEST_PACKET_CAP")
    if packet_byte_cap is not None and (not _exact_int(packet_byte_cap) or packet_byte_cap != cap):
        raise PacketError("CALLER_PACKET_CAP_MISMATCH")
    if not _exact_int(manifest["message_count"]) or not 1 <= manifest["message_count"] <= MAX_MESSAGES:
        raise PacketError("MANIFEST_MESSAGE_COUNT")
    if not _exact_int(manifest["packet_count"]) or not 0 <= manifest["packet_count"] <= MAX_PACKETS:
        raise PacketError("MANIFEST_PACKET_COUNT")
    if not _exact_int(manifest["projection_bytes"]) or not 0 <= manifest["projection_bytes"] <= MAX_CANONICAL_PROJECTION_BYTES:
        raise PacketError("MANIFEST_PROJECTION_BYTES")
    if not _exact_int(manifest["projection_content_utf8_bytes"]) or not 0 <= manifest["projection_content_utf8_bytes"] <= MAX_TOTAL_PROJECTION_BYTES:
        raise PacketError("MANIFEST_CONTENT_BYTES")
    rows = manifest["messages"]
    if not isinstance(rows, list) or len(rows) != manifest["message_count"]:
        raise PacketError("MANIFEST_MESSAGES")
    expected_range_by_index: dict[int, tuple[int, dict[str, Any]]] = {}
    expected_index = 0
    declared_utf8_total = 0
    for message_index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {
            "message_index", "role", "codepoint_length", "utf8_bytes", "content_sha256", "ranges"
        }:
            raise PacketError("MESSAGE_MANIFEST_SHAPE")
        if row["message_index"] != message_index or not _exact_int(row["message_index"]):
            raise PacketError("MESSAGE_INDEX_ORDER")
        _validate_text(row["role"], "MESSAGE_ROLE", MAX_ROLE_CODEPOINTS)
        cp_len = row["codepoint_length"]
        utf8_len = row["utf8_bytes"]
        if not _exact_int(cp_len) or not 0 <= cp_len <= MAX_MESSAGE_CODEPOINTS:
            raise PacketError("MESSAGE_CODEPOINT_LENGTH")
        if not _exact_int(utf8_len) or not 0 <= utf8_len <= MAX_TOTAL_PROJECTION_BYTES:
            raise PacketError("MESSAGE_UTF8_LENGTH")
        if not isinstance(row["content_sha256"], str) or len(row["content_sha256"]) != 64:
            raise PacketError("MESSAGE_SHA_SHAPE")
        ranges = row["ranges"]
        if not isinstance(ranges, list) or len(ranges) > MAX_PACKETS:
            raise PacketError("MESSAGE_RANGES_SHAPE")
        cursor = 0
        if cp_len == 0 and ranges:
            raise PacketError("EMPTY_MESSAGE_HAS_RANGES")
        if cp_len > 0 and not ranges:
            raise PacketError("NONEMPTY_MESSAGE_MISSING_RANGES")
        for span in ranges:
            if not isinstance(span, dict) or set(span) != {
                "packet_index", "start_codepoint", "end_codepoint", "chunk_sha256"
            }:
                raise PacketError("RANGE_SHAPE")
            pi, start, end = span["packet_index"], span["start_codepoint"], span["end_codepoint"]
            if not _exact_int(pi) or pi != expected_index or pi in expected_range_by_index:
                raise PacketError("RANGE_PACKET_ORDER")
            if not _exact_int(start) or not _exact_int(end) or start != cursor or end <= start or end > cp_len:
                raise PacketError("RANGE_GAP_OVERLAP_OR_BOUNDS")
            if not isinstance(span["chunk_sha256"], str) or len(span["chunk_sha256"]) != 64:
                raise PacketError("RANGE_SHA_SHAPE")
            expected_range_by_index[pi] = (message_index, span)
            cursor = end
            expected_index += 1
        if cursor != cp_len:
            raise PacketError("MESSAGE_RANGE_INCOMPLETE")
        declared_utf8_total += utf8_len
        if declared_utf8_total > MAX_TOTAL_PROJECTION_BYTES:
            raise PacketError("MANIFEST_CONTENT_BYTES_LIMIT")
    if expected_index != manifest["packet_count"]:
        raise PacketError("MANIFEST_PACKET_RANGE_COUNT")
    if declared_utf8_total != manifest["projection_content_utf8_bytes"]:
        raise PacketError("MANIFEST_CONTENT_TOTAL_MISMATCH")

    packet_iter = iter(packet_bytes)
    packet_text: list[list[str]] = [[] for _ in rows]
    total_wire = len(manifest_bytes)
    actual_count = 0
    for actual_index in range(manifest["packet_count"]):
        try:
            raw = next(packet_iter)
        except StopIteration:
            raise PacketError("PACKET_MISSING") from None
        if not isinstance(raw, bytes) or not raw or len(raw) > cap:
            raise PacketError("PACKET_SIZE")
        total_wire += len(raw)
        if total_wire > MAX_TOTAL_WIRE_BYTES:
            raise PacketError("TOTAL_WIRE_BYTES_LIMIT")
        packet = _strict_load_canonical(raw, limit=cap, code="PACKET")
        fields = {
            "schema", "projection_sha256", "manifest_sha256", "identity", "packet_index",
            "packet_count", "message_index", "role", "start_codepoint", "end_codepoint",
            "chunk_sha256", "content", "packet_sha256",
        }
        if set(packet) != fields or packet["schema"] != PACKET_SCHEMA:
            raise PacketError("PACKET_SHAPE")
        if packet["packet_sha256"] != _canonical_sha(packet, "packet_sha256"):
            raise PacketError("PACKET_SHA_MISMATCH")
        if not _exact_int(packet["packet_index"]) or not _exact_int(packet["packet_count"]):
            raise PacketError("PACKET_INDEX_TYPE")
        if not _exact_int(packet["message_index"]):
            raise PacketError("PACKET_MESSAGE_INDEX_TYPE")
        if not _exact_int(packet["start_codepoint"]) or not _exact_int(packet["end_codepoint"]):
            raise PacketError("PACKET_RANGE_TYPE")
        if packet["projection_sha256"] != manifest["projection_sha256"] or packet["manifest_sha256"] != manifest["manifest_sha256"]:
            raise PacketError("PACKET_DIGEST_BINDING_MISMATCH")
        _validate_identity(packet["identity"])
        if packet["identity"] != manifest["identity"]:
            raise PacketError("PACKET_IDENTITY_MISMATCH")
        if packet["packet_index"] != actual_index or packet["packet_count"] != manifest["packet_count"]:
            raise PacketError("PACKET_ORDER_OR_COUNT")
        expected_message_index, span = expected_range_by_index[actual_index]
        row = rows[expected_message_index]
        if packet["message_index"] != expected_message_index or packet["role"] != row["role"]:
            raise PacketError("PACKET_MESSAGE_BINDING")
        if packet["start_codepoint"] != span["start_codepoint"] or packet["end_codepoint"] != span["end_codepoint"]:
            raise PacketError("PACKET_RANGE_BINDING")
        if packet["chunk_sha256"] != span["chunk_sha256"]:
            raise PacketError("PACKET_CHUNK_SHA_BINDING")
        text = packet["content"]
        if not isinstance(text, str):
            raise PacketError("PACKET_CONTENT_TYPE")
        try:
            text.encode("utf-8", errors="strict")
        except UnicodeError:
            raise PacketError("UNICODE_INVALID") from None
        if len(text) != span["end_codepoint"] - span["start_codepoint"]:
            raise PacketError("PACKET_CONTENT_RANGE_LENGTH")
        if _sha256(text.encode("utf-8")) != span["chunk_sha256"]:
            raise PacketError("PACKET_CONTENT_SHA_MISMATCH")
        packet_text[expected_message_index].append(text)
        actual_count += 1
    try:
        next(packet_iter)
    except StopIteration:
        pass
    else:
        raise PacketError("PACKET_EXTRA_OR_DUPLICATE")
    if actual_count != manifest["packet_count"]:
        raise PacketError("PACKET_COUNT_MISMATCH")

    messages: list[dict[str, str]] = []
    reconstructed_bytes = 0
    for row, chunks in zip(rows, packet_text):
        text = "".join(chunks)
        encoded = text.encode("utf-8", errors="strict")
        if len(text) != row["codepoint_length"] or len(encoded) != row["utf8_bytes"]:
            raise PacketError("RECONSTRUCTED_MESSAGE_LENGTH")
        if _sha256(encoded) != row["content_sha256"]:
            raise PacketError("RECONSTRUCTED_MESSAGE_SHA")
        reconstructed_bytes += len(encoded)
        messages.append({"role": row["role"], "content": text})
    if reconstructed_bytes != manifest["projection_content_utf8_bytes"]:
        raise PacketError("RECONSTRUCTED_TOTAL_BYTES")
    projection = {"schema": PROJECTION_SCHEMA, **manifest["identity"], "messages": messages}
    projection_bytes = _canonical_bytes(projection, limit=MAX_CANONICAL_PROJECTION_BYTES)
    if len(projection_bytes) != manifest["projection_bytes"]:
        raise PacketError("RECONSTRUCTED_PROJECTION_LENGTH")
    if _sha256(projection_bytes) != manifest["projection_sha256"]:
        raise PacketError("RECONSTRUCTED_PROJECTION_SHA")
    if _sha256(projection_bytes) != expected_projection_sha256:
        raise PacketError("EXPECTED_PROJECTION_RECONSTRUCTION_MISMATCH")
    return projection

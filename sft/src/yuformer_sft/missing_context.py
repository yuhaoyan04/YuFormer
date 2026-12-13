"""Bounded, conservative missing-context review signals for text SFT."""
from __future__ import annotations
import re

# Only inspect direct message attributes, never arbitrary nested source metadata
# or JSON Schema objects. Values and field names are never copied to reason codes.
_CONTEXT_FIELDS = frozenset({
    "image", "images", "image_url", "audio", "audio_url", "video", "video_url",
    "attachment", "attachments", "media", "file", "files", "document", "documents",
})
MAX_MESSAGES = 4096
MAX_TEXT_BYTES = 256 * 1024
_EN_REF = re.compile(r"\b(?:see|use|read|inspect|refer\s+to|look\s+at)\s+(?:the\s+)?(?:attached|following)\s+(?:image|figure|diagram|file|document|spreadsheet|table|audio|recording)\b", re.I)
_ZH_REF = re.compile(r"(?:见附件|见附图|见图|如下图所示|参见附件|见文档|见表格|附件中)")


def _nonempty(value):
    # Source rows are JSON-compatible. Do not invoke arbitrary truthiness.
    if value is None or value is False or value == "" or value == [] or value == {}:
        return False
    return True


def inspect_source(raw, rows):
    """Return generic review codes before message projection; never drop."""
    if not isinstance(rows, list):
        return []
    reasons = set()
    if len(rows) > MAX_MESSAGES:
        return ["message_context_inspection_over_limit"]
    if isinstance(raw, dict) and any(_nonempty(raw.get(key)) for key in
            ("image", "images", "image_url", "audio", "audio_url", "video", "video_url", "attachment", "attachments", "document", "documents", "media")):
        reasons.add("message_has_nontext_context")
    total = 0
    for row in rows:
        if not isinstance(row, dict):
            continue  # the canonical adapter rejects malformed turns itself
        if any(key in row and _nonempty(row[key]) for key in _CONTEXT_FIELDS):
            reasons.add("message_has_nontext_context")
        text = row.get("content", row.get("value"))
        if isinstance(text, str):
            if len(text) > MAX_TEXT_BYTES:
                reasons.add("message_context_text_over_limit")
                break
            total += len(text.encode("utf-8"))
            if total > MAX_TEXT_BYTES:
                reasons.add("message_context_text_over_limit")
                break
            if _EN_REF.search(text) or _ZH_REF.search(text):
                reasons.add("explicit_external_context_reference")
    # Single-turn adapters may keep prompt text outside a message array.
    if isinstance(raw, dict):
        for key in ("instruction", "input", "description", "problem", "prompt", "question"):
            text = raw.get(key)
            if isinstance(text, str):
                if len(text) > MAX_TEXT_BYTES:
                    reasons.add("message_context_text_over_limit")
                    break
                total += len(text.encode("utf-8"))
                if total > MAX_TEXT_BYTES:
                    reasons.add("message_context_text_over_limit")
                    break
                if _EN_REF.search(text) or _ZH_REF.search(text):
                    reasons.add("explicit_external_context_reference")
    return sorted(reasons)


def has_structured_tool_calls(messages):
    if not isinstance(messages, list) or len(messages) > MAX_MESSAGES:
        return False
    return any(isinstance(m, dict) and isinstance(m.get("tool_calls"), list)
               and bool(m["tool_calls"]) for m in messages)


def inspect_message_fields(messages):
    """Inspect direct structured modalities only at the text-only pack boundary."""
    if not isinstance(messages, list) or len(messages) > MAX_MESSAGES:
        return ["message_context_inspection_over_limit"]
    if any(isinstance(row, dict) and any(
            key in row and _nonempty(row[key]) for key in _CONTEXT_FIELDS)
            for row in messages):
        return ["message_has_nontext_context"]
    return []

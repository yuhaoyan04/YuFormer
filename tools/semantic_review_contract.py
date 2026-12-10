"""Fail-closed in-memory binding checks for private semantic-review records.

This module performs structural provenance checks only. It does not verify the
truth of semantic claims, adjudicate answers, read files, or authorize release.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable

SCHEMA = "private_semantic_review_binding_v1"
PROJECTION_SCHEMA = "semantic_projection_v1"
LABELS = {"candidate_correct", "candidate_incorrect", "unverifiable", "review"}
CLAIM_ASSESSMENTS = {"supports_candidate", "contradicts_candidate", "ambiguous"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
MAX_BATCH_ROWS = 64
MAX_BATCH_PROJECTION_BYTES = 16 * 1024 * 1024
MAX_FILE_REGISTRY_ROWS = 256
MAX_MESSAGES_PER_PROJECTION = 256
MAX_MESSAGE_CODEPOINTS = 1_000_000
MAX_TOTAL_PROJECTION_BYTES = 4 * 1024 * 1024
MAX_STRUCTURAL_FINDINGS = 128
MAX_SEMANTIC_CLAIMS = 64
MAX_SPANS_PER_CLAIM = 32


class BindingError(ValueError):
    """Stable contract failure; code contains no source content."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _exact_int(value: Any) -> bool:
    return type(value) is int


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _canonical_bytes(value: Any) -> bytes:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8", errors="strict")
        if len(encoded) > MAX_TOTAL_PROJECTION_BYTES + 64 * 1024:
            raise BindingError("CANONICAL_OBJECT_TOO_LARGE")
        return encoded
    except BindingError:
        raise
    except (TypeError, ValueError, UnicodeError):
        raise BindingError("CANONICAL_JSON_INVALID") from None


def projection_sha256(projection: dict[str, Any]) -> str:
    """Hash the complete projection body, excluding only its digest field."""
    if not isinstance(projection, dict):
        raise BindingError("PROJECTION_NOT_OBJECT")
    body = dict(projection)
    body.pop("projection_sha256", None)
    return hashlib.sha256(_canonical_bytes(body)).hexdigest()


def _file_registry(files: Iterable[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    names: set[str] = set()
    for count, item in enumerate(files):
        if count >= MAX_FILE_REGISTRY_ROWS:
            raise BindingError("FILE_REGISTRY_TOO_LARGE")
        if not isinstance(item, dict) or set(item) != {"file_index", "filename", "allowed_scopes"}:
            raise BindingError("FILE_REGISTRY_SHAPE")
        index = item["file_index"]
        filename = item["filename"]
        scopes = item["allowed_scopes"]
        if not _exact_int(index) or index < 0:
            raise BindingError("FILE_INDEX_INVALID")
        if not isinstance(filename, str) or not filename or "\x00" in filename:
            raise BindingError("FILENAME_INVALID")
        if not isinstance(scopes, list) or not scopes or any(not isinstance(s, str) or not s for s in scopes):
            raise BindingError("FILE_SCOPE_LIST_INVALID")
        if len(set(scopes)) != len(scopes):
            raise BindingError("FILE_SCOPE_DUPLICATE")
        if index in result or filename in names:
            raise BindingError("FILE_REGISTRY_DUPLICATE")
        result[index] = {"filename": filename, "allowed_scopes": frozenset(scopes)}
        names.add(filename)
    if not result:
        raise BindingError("FILE_REGISTRY_EMPTY")
    return result


def _validate_projection(projection: Any, files: dict[int, dict[str, Any]], expected_scope: str) -> tuple[tuple[int, str], str, int]:
    required = {
        "schema", "file_index", "filename", "sample_id", "scope", "source_id",
        "stratum_id", "messages",
    }
    if not isinstance(projection, dict) or set(projection) != required:
        raise BindingError("PROJECTION_SHAPE")
    if projection["schema"] != PROJECTION_SCHEMA:
        raise BindingError("PROJECTION_SCHEMA")
    index = projection["file_index"]
    if not _exact_int(index) or index not in files:
        raise BindingError("PROJECTION_FILE_INDEX_UNKNOWN")
    file_entry = files[index]
    if projection["filename"] != file_entry["filename"]:
        raise BindingError("PROJECTION_FILENAME_MISMATCH")
    for field in ("sample_id", "source_id", "stratum_id"):
        value = projection[field]
        if not isinstance(value, str) or not value or len(value) > 512 or "\x00" in value:
            raise BindingError("PROJECTION_ID_INVALID")
    scope = projection["scope"]
    if not isinstance(scope, str) or scope != expected_scope or scope not in file_entry["allowed_scopes"]:
        raise BindingError("PROJECTION_SCOPE_MISMATCH")
    messages = projection["messages"]
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES_PER_PROJECTION:
        raise BindingError("PROJECTION_MESSAGES_INVALID")
    total_content_bytes = 0
    for message in messages:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise BindingError("PROJECTION_MESSAGE_SHAPE")
        if not isinstance(message["role"], str) or not message["role"]:
            raise BindingError("PROJECTION_MESSAGE_ROLE_INVALID")
        if not isinstance(message["content"], str):
            raise BindingError("PROJECTION_MESSAGE_CONTENT_INVALID")
        if len(message["content"]) > MAX_MESSAGE_CODEPOINTS:
            raise BindingError("PROJECTION_MESSAGE_TOO_LARGE")
        try:
            total_content_bytes += len(message["content"].encode("utf-8", errors="strict"))
        except UnicodeError:
            raise BindingError("PROJECTION_MESSAGE_UNICODE_INVALID") from None
    if total_content_bytes > MAX_TOTAL_PROJECTION_BYTES:
        raise BindingError("PROJECTION_TOTAL_CONTENT_TOO_LARGE")
    canonical = _canonical_bytes(projection)
    return (index, projection["sample_id"]), hashlib.sha256(canonical).hexdigest(), len(canonical)


def _validate_span(span: Any, projection: dict[str, Any]) -> None:
    fields = {"message_index", "role", "start_codepoint", "end_codepoint", "substring_sha256"}
    if not isinstance(span, dict) or set(span) != fields:
        raise BindingError("EVIDENCE_SPAN_SHAPE")
    message_index = span["message_index"]
    start = span["start_codepoint"]
    end = span["end_codepoint"]
    if not _exact_int(message_index) or message_index < 0 or message_index >= len(projection["messages"]):
        raise BindingError("EVIDENCE_MESSAGE_INDEX_INVALID")
    message = projection["messages"][message_index]
    if span["role"] != message["role"]:
        raise BindingError("EVIDENCE_ROLE_MISMATCH")
    if not _exact_int(start) or not _exact_int(end) or start < 0 or end <= start:
        raise BindingError("EVIDENCE_SPAN_RANGE_INVALID")
    text = message["content"]
    if end > len(text):
        raise BindingError("EVIDENCE_SPAN_OUT_OF_RANGE")
    substring = text[start:end]
    if not substring:
        raise BindingError("EVIDENCE_SPAN_EMPTY")
    digest = hashlib.sha256(substring.encode("utf-8", errors="strict")).hexdigest()
    if not _is_sha(span["substring_sha256"]) or digest != span["substring_sha256"]:
        raise BindingError("EVIDENCE_SPAN_SHA_MISMATCH")


def _validate_review(review: Any, projection: dict[str, Any], expected_identity: tuple[int, str], expected_projection_sha: str) -> None:
    required = {
        "schema", "file_index", "filename", "projection_sha256", "sample_id", "scope",
        "source_id", "stratum_id", "label", "structural_findings", "semantic_claims",
        "assessment_origin", "root_adjudication", "formal_release",
    }
    if not isinstance(review, dict) or set(review) != required:
        raise BindingError("REVIEW_SHAPE")
    if review["schema"] != SCHEMA:
        raise BindingError("REVIEW_SCHEMA")
    if not _exact_int(review["file_index"]):
        raise BindingError("REVIEW_FILE_INDEX_INVALID")
    expected_fields = {
        "file_index": projection["file_index"],
        "filename": projection["filename"],
        "projection_sha256": expected_projection_sha,
        "sample_id": projection["sample_id"],
        "scope": projection["scope"],
        "source_id": projection["source_id"],
        "stratum_id": projection["stratum_id"],
    }
    if any(review.get(key) != value for key, value in expected_fields.items()):
        raise BindingError("REVIEW_PROJECTION_BINDING_MISMATCH")
    if (review["file_index"], review["sample_id"]) != expected_identity:
        raise BindingError("REVIEW_IDENTITY_MISMATCH")
    if not isinstance(review["label"], str) or review["label"] not in LABELS:
        raise BindingError("REVIEW_LABEL_INVALID")
    if review["assessment_origin"] != "LLM_ASSISTED_CANDIDATE_REVIEW":
        raise BindingError("REVIEW_ORIGIN_INVALID")
    if review["root_adjudication"] != "NOT_ISSUED" or review["formal_release"] is not False:
        raise BindingError("REVIEW_CANNOT_SELF_ADJUDICATE_OR_RELEASE")

    findings = review["structural_findings"]
    if not isinstance(findings, list) or len(findings) > MAX_STRUCTURAL_FINDINGS:
        raise BindingError("STRUCTURAL_FINDINGS_INVALID")
    for finding in findings:
        if not isinstance(finding, dict) or set(finding) != {"code", "message_indices"}:
            raise BindingError("STRUCTURAL_FINDING_SHAPE")
        if not isinstance(finding["code"], str) or CODE_RE.fullmatch(finding["code"]) is None:
            raise BindingError("STRUCTURAL_FINDING_CODE_INVALID")
        indices = finding["message_indices"]
        if not isinstance(indices, list) or any(
            not _exact_int(i) or i < 0 or i >= len(projection["messages"]) for i in indices
        ):
            raise BindingError("STRUCTURAL_FINDING_LOCATION_INVALID")
        if len(indices) != len(set(indices)):
            raise BindingError("STRUCTURAL_FINDING_LOCATION_DUPLICATE")

    claims = review["semantic_claims"]
    if not isinstance(claims, list) or len(claims) > MAX_SEMANTIC_CLAIMS:
        raise BindingError("SEMANTIC_CLAIMS_INVALID")
    if review["label"] in {"candidate_correct", "candidate_incorrect"} and not claims:
        raise BindingError("CANDIDATE_LABEL_REQUIRES_EVIDENCED_CLAIM")
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"code", "assessment", "evidence_spans"}:
            raise BindingError("SEMANTIC_CLAIM_SHAPE")
        if not isinstance(claim["code"], str) or CODE_RE.fullmatch(claim["code"]) is None:
            raise BindingError("SEMANTIC_CLAIM_CODE_INVALID")
        if not isinstance(claim["assessment"], str) or claim["assessment"] not in CLAIM_ASSESSMENTS:
            raise BindingError("SEMANTIC_CLAIM_ASSESSMENT_INVALID")
        spans = claim["evidence_spans"]
        if not isinstance(spans, list) or not spans or len(spans) > MAX_SPANS_PER_CLAIM:
            raise BindingError("SEMANTIC_CLAIM_REQUIRES_EVIDENCE_SPAN")
        for span in spans:
            _validate_span(span, projection)
    if review["label"] == "candidate_correct" and not any(
        claim["assessment"] == "supports_candidate" for claim in claims
    ):
        raise BindingError("CORRECT_LABEL_LACKS_SUPPORTING_CLAIM")
    if review["label"] == "candidate_incorrect" and not any(
        claim["assessment"] == "contradicts_candidate" for claim in claims
    ):
        raise BindingError("INCORRECT_LABEL_LACKS_CONTRADICTING_CLAIM")


def validate_batch(
    *,
    file_registry: Iterable[dict[str, Any]],
    expected_scope: str,
    projections: Iterable[dict[str, Any]],
    reviews: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Validate a one-to-one review/projection bundle; any defect rejects all."""
    if not isinstance(expected_scope, str) or not expected_scope:
        raise BindingError("EXPECTED_SCOPE_INVALID")
    files = _file_registry(file_registry)
    projection_items = _collect_bounded(projections, MAX_BATCH_ROWS, "PROJECTIONS_TOO_MANY")
    review_items = _collect_bounded(reviews, MAX_BATCH_ROWS, "REVIEWS_TOO_MANY")
    if not projection_items or len(projection_items) > MAX_BATCH_ROWS or len(projection_items) != len(review_items):
        raise BindingError("BATCH_CARDINALITY_MISMATCH")

    projection_by_key: dict[tuple[int, str], tuple[dict[str, Any], str]] = {}
    seen_sample_ids: set[str] = set()
    aggregate_projection_bytes = 0
    for projection in projection_items:
        key, digest, encoded_bytes = _validate_projection(projection, files, expected_scope)
        aggregate_projection_bytes += encoded_bytes
        if aggregate_projection_bytes > MAX_BATCH_PROJECTION_BYTES:
            raise BindingError("BATCH_PROJECTION_BYTES_TOO_LARGE")
        if key in projection_by_key or key[1] in seen_sample_ids:
            raise BindingError("DUPLICATE_SAMPLE_ID")
        projection_by_key[key] = (projection, digest)
        seen_sample_ids.add(key[1])

    seen_review_keys: set[tuple[int, str]] = set()
    label_counts = {label: 0 for label in sorted(LABELS)}
    for review in review_items:
        if not isinstance(review, dict):
            raise BindingError("REVIEW_NOT_OBJECT")
        review_index = review.get("file_index")
        review_sample_id = review.get("sample_id")
        if not _exact_int(review_index) or not isinstance(review_sample_id, str):
            raise BindingError("REVIEW_IDENTITY_INVALID")
        key = (review_index, review_sample_id)
        if key in seen_review_keys:
            raise BindingError("DUPLICATE_REVIEW_ID")
        if key not in projection_by_key:
            raise BindingError("REVIEW_WITHOUT_PROJECTION")
        projection, digest = projection_by_key[key]
        _validate_review(review, projection, key, digest)
        seen_review_keys.add(key)
        label_counts[review["label"]] += 1

    if seen_review_keys != set(projection_by_key):
        raise BindingError("MISSING_REVIEW")
    scopes = {p["scope"] for p in projection_items}
    if scopes != {expected_scope}:
        raise BindingError("MIXED_SCOPE")
    return {
        "schema": "semantic_review_binding_aggregate_v1",
        "status": "STRUCTURAL_BINDING_VALID_SEMANTIC_TRUTH_UNVERIFIED",
        "scope": expected_scope,
        "record_count": len(projection_items),
        "label_counts": label_counts,
        "root_adjudication": "NOT_ISSUED",
        "formal_release": False,
    }


def _collect_bounded(items: Iterable[Any], limit: int, code: str) -> list[Any]:
    collected = []
    for item in items:
        if len(collected) >= limit:
            raise BindingError(code)
        collected.append(item)
    return collected

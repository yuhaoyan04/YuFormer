"""Offline, write-once candidate-review binder. Does not judge semantic truth."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import resource
import stat
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

TICKET_SCHEMA = "offline_semantic_review_ticket_v1"
PROPOSAL_SCHEMA = "offline_semantic_review_proposals_v1"
BUNDLE_SCHEMA = "offline_semantic_review_bundle_v1"
CONTRACT_PATH = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/tools/semantic_review_contract.py")
CONTRACT_SHA256 = "e5edea1f0a51ed06dddb35953fa3d804e124656a0f3cacc6262fbfeebd065006"
MAX_TICKET_BYTES = 256 * 1024
MAX_PROPOSAL_BYTES = 1024 * 1024
MAX_PROJECTION_BYTES = 2 * 1024 * 1024
MAX_TOTAL_PROJECTION_BYTES = 4 * 1024 * 1024
MAX_PROJECTIONS = 64
MAX_QUOTE_CODEPOINTS = 16_384
OUTPUT_PARENT_ROOT = Path("/opt/yuformer-build/private-semantic-reviews")


class ControllerError(Exception):
    def __init__(self, code: str, phase: str):
        self.code = code
        self.phase = phase
        super().__init__(code)


class ReviewRequired(ControllerError):
    pass


class PublicationError(ControllerError):
    def __init__(self, code: str, phase: str, publication_state: str):
        self.publication_state = publication_state
        super().__init__(code, phase)


def _pairs_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ControllerError("JSON_DUPLICATE_KEY", "json_parse")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ControllerError("JSON_NONFINITE", "json_parse")


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ControllerError("JSON_NONFINITE", "json_parse")
    return value


def _strict_json(raw: bytes, phase: str) -> Any:
    try:
        return json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_pairs_no_duplicates,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except ControllerError:
        raise
    except (UnicodeError, json.JSONDecodeError, ValueError):
        raise ControllerError("JSON_INVALID", phase) from None


def _is_sha(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


def _exact_int(value: Any) -> bool:
    return type(value) is int


def _safe_abs_path(value: Any, code: str, phase: str) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ControllerError(code, phase)
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ControllerError(code, phase)
    return path


def _reject_symlink_ancestors(path: Path, *, include_final: bool = True) -> None:
    parts = path.parts if include_final else path.parts[:-1]
    current = Path(path.anchor)
    for part in parts[1:]:
        current = current / part
        try:
            item = current.lstat()
        except FileNotFoundError:
            raise ControllerError("PATH_COMPONENT_MISSING", "path_validation") from None
        if stat.S_ISLNK(item.st_mode):
            raise ControllerError("PATH_COMPONENT_SYMLINK", "path_validation")


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _stat_tuple(st: os.stat_result) -> tuple[int, ...]:
    return (
        int(st.st_dev), int(st.st_ino), int(st.st_size), int(stat.S_IMODE(st.st_mode)),
        int(st.st_nlink), int(st.st_mtime_ns), int(st.st_ctime_ns), int(stat.S_ISREG(st.st_mode)),
    )


def _read_exact_once(
    path: Path, expected_bytes: int, limit: int, phase: str,
    *, returned_counter: dict[str, int] | None = None, returned_counter_key: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    if not _exact_int(expected_bytes) or expected_bytes < 0 or expected_bytes > limit:
        raise ControllerError("INPUT_SIZE_LIMIT", phase)
    try:
        before = path.lstat()
    except OSError as exc:
        raise ControllerError("INPUT_STAT_FAILED", phase) from exc
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ControllerError("INPUT_NOT_PRIVATE_REGULAR_FILE", phase)
    if before.st_size != expected_bytes:
        raise ControllerError("INPUT_SIZE_MISMATCH", phase)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise ControllerError("INPUT_OPEN_FAILED", phase) from exc
    try:
        try:
            opened = os.fstat(fd)
        except OSError:
            raise ControllerError("INPUT_OPEN_STAT_FAILED", phase) from None
        if _stat_tuple(opened) != _stat_tuple(before):
            raise ControllerError("INPUT_FD_PATH_MISMATCH", phase)
        chunks: list[bytes] = []
        remaining = expected_bytes
        digest = hashlib.sha256()
        while remaining:
            try:
                block = os.read(fd, min(64 * 1024, remaining))
            except OSError:
                raise ControllerError("INPUT_READ_FAILED", phase) from None
            if not block:
                raise ControllerError("INPUT_EARLY_EOF", phase)
            if returned_counter is not None and returned_counter_key is not None:
                returned_counter[returned_counter_key] = returned_counter.get(returned_counter_key, 0) + len(block)
            chunks.append(block)
            digest.update(block)
            remaining -= len(block)
        try:
            after_fd = os.fstat(fd)
            after_path = path.lstat()
        except OSError:
            raise ControllerError("INPUT_POSTREAD_STAT_FAILED", phase) from None
        if _stat_tuple(after_fd) != _stat_tuple(opened) or _stat_tuple(after_path) != _stat_tuple(before):
            raise ControllerError("INPUT_CHANGED_DURING_READ", phase)
        read_bytes = sum(len(chunk) for chunk in chunks)
        return b"".join(chunks), {
            "bytes": read_bytes,
            "sha256": digest.hexdigest(),
            "identity_before": list(_stat_tuple(before)),
            "identity_after": list(_stat_tuple(after_fd)),
        }
    finally:
        os.close(fd)


def _validate_stratum_binding(binding: Any) -> None:
    if not isinstance(binding, dict):
        raise ControllerError("STRATUM_PROVENANCE_MISSING", "ticket_validation")
    mode = binding.get("mode")
    if binding.get("approval_status") != "ROOT_APPROVED":
        raise ControllerError("STRATUM_PROVENANCE_NOT_APPROVED", "ticket_validation")
    if not _is_sha(binding.get("evidence_sha256")):
        raise ControllerError("STRATUM_PROVENANCE_EVIDENCE_INVALID", "ticket_validation")
    path = binding.get("producer_field_path")
    if not isinstance(path, list) or not path or any(not isinstance(p, (str, int)) or isinstance(p, bool) for p in path):
        raise ControllerError("STRATUM_PROVENANCE_PATH_INVALID", "ticket_validation")
    if mode == "producer_field":
        if set(binding) != {"mode", "approval_status", "evidence_sha256", "producer_field_path"}:
            raise ControllerError("STRATUM_PROVENANCE_SHAPE", "ticket_validation")
    elif mode == "root_approved_derivation":
        if set(binding) != {"mode", "approval_status", "evidence_sha256", "producer_field_path", "approval_id", "derivation_id"}:
            raise ControllerError("STRATUM_PROVENANCE_SHAPE", "ticket_validation")
        if any(not isinstance(binding[k], str) or not binding[k] for k in ("approval_id", "derivation_id")):
            raise ControllerError("STRATUM_DERIVATION_APPROVAL_INVALID", "ticket_validation")
    else:
        raise ControllerError("STRATUM_PROVENANCE_MODE_INVALID", "ticket_validation")


def validate_ticket(ticket: Any, *, expected_ticket_sha256: str, ticket_sha256: str) -> dict[str, Any]:
    required = {
        "schema", "ticket_id", "projection_root", "proposal_path", "proposal_bytes",
        "proposal_sha256", "output_bundle", "projections", "contract_sha256",
    }
    if not isinstance(ticket, dict) or set(ticket) != required:
        raise ControllerError("TICKET_SHAPE", "ticket_validation")
    if ticket["schema"] != TICKET_SCHEMA or not isinstance(ticket["ticket_id"], str) or not ticket["ticket_id"]:
        raise ControllerError("TICKET_IDENTITY_INVALID", "ticket_validation")
    if not _is_sha(expected_ticket_sha256) or ticket_sha256 != expected_ticket_sha256:
        raise ControllerError("TICKET_SHA_MISMATCH", "ticket_validation")
    if ticket["contract_sha256"] != CONTRACT_SHA256:
        raise ControllerError("CONTRACT_PIN_MISMATCH", "ticket_validation")
    root = _safe_abs_path(ticket["projection_root"], "PROJECTION_ROOT_INVALID", "ticket_validation")
    proposal = _safe_abs_path(ticket["proposal_path"], "PROPOSAL_PATH_INVALID", "ticket_validation")
    output = _safe_abs_path(ticket["output_bundle"], "OUTPUT_PATH_INVALID", "ticket_validation")
    _reject_symlink_ancestors(root)
    _reject_symlink_ancestors(proposal, include_final=False)
    _reject_symlink_ancestors(output, include_final=False)
    if not _is_within(proposal, OUTPUT_PARENT_ROOT) or not _is_within(output, OUTPUT_PARENT_ROOT) or output == OUTPUT_PARENT_ROOT:
        raise ControllerError("PRIVATE_OUTPUT_ROOT_REQUIRED", "ticket_validation")
    if output.exists() or output.is_symlink():
        raise ControllerError("OUTPUT_ALREADY_EXISTS", "ticket_validation")
    if not _exact_int(ticket["proposal_bytes"]) or not (1 <= ticket["proposal_bytes"] <= MAX_PROPOSAL_BYTES):
        raise ControllerError("PROPOSAL_BYTES_INVALID", "ticket_validation")
    if not _is_sha(ticket["proposal_sha256"]):
        raise ControllerError("PROPOSAL_SHA_INVALID", "ticket_validation")
    entries = ticket["projections"]
    if not isinstance(entries, list) or not entries or len(entries) > MAX_PROJECTIONS:
        raise ControllerError("PROJECTION_LIST_INVALID", "ticket_validation")
    seen_indices: set[int] = set()
    seen_names: set[str] = set()
    total_expected = 0
    for entry in entries:
        fields = {"file_index", "filename", "path", "expected_bytes", "expected_file_sha256", "expected_projection_sha256", "identity", "stratum_binding"}
        if not isinstance(entry, dict) or set(entry) != fields:
            raise ControllerError("PROJECTION_TICKET_ENTRY_SHAPE", "ticket_validation")
        if not _exact_int(entry["file_index"]) or entry["file_index"] < 0 or entry["file_index"] in seen_indices:
            raise ControllerError("PROJECTION_INDEX_INVALID", "ticket_validation")
        if not isinstance(entry["filename"], str) or not entry["filename"] or Path(entry["filename"]).name != entry["filename"] or entry["filename"] in seen_names:
            raise ControllerError("PROJECTION_FILENAME_INVALID", "ticket_validation")
        path = _safe_abs_path(entry["path"], "PROJECTION_PATH_INVALID", "ticket_validation")
        _reject_symlink_ancestors(path, include_final=False)
        # `filename` is the canonical/logical projection field. `path.name`
        # is the physical snapshot name and is independently pinned by the
        # ticket path, byte count, raw file SHA, and FD/path identity checks.
        # Do not require those two names to be equal.
        if not _is_within(path, root):
            raise ControllerError("PROJECTION_PATH_OUTSIDE_ROOT", "ticket_validation")
        if not _exact_int(entry["expected_bytes"]) or not (1 <= entry["expected_bytes"] <= MAX_PROJECTION_BYTES):
            raise ControllerError("PROJECTION_BYTES_INVALID", "ticket_validation")
        if not _is_sha(entry["expected_file_sha256"]) or not _is_sha(entry["expected_projection_sha256"]):
            raise ControllerError("PROJECTION_SHA_INVALID", "ticket_validation")
        identity = entry["identity"]
        if not isinstance(identity, dict) or set(identity) != {"sample_id", "scope", "source_id", "stratum_id"}:
            raise ControllerError("PROJECTION_IDENTITY_SHAPE", "ticket_validation")
        if any(not isinstance(identity[k], str) or not identity[k] or len(identity[k]) > 512 for k in identity):
            raise ControllerError("PROJECTION_IDENTITY_INVALID", "ticket_validation")
        _validate_stratum_binding(entry["stratum_binding"])
        total_expected += entry["expected_bytes"]
        if total_expected > MAX_TOTAL_PROJECTION_BYTES:
            raise ControllerError("PROJECTION_TOTAL_BUDGET_EXCEEDED", "ticket_validation")
        seen_indices.add(entry["file_index"])
        seen_names.add(entry["filename"])
    return {"projection_root": root, "proposal_path": proposal, "output_bundle": output, "projection_entries": entries, "expected_projection_bytes": total_expected}


def load_contract(module_path: Path = CONTRACT_PATH) -> ModuleType:
    code, _stat = _read_exact_once(module_path, module_path.stat().st_size, 256 * 1024, "contract_read")
    if hashlib.sha256(code).hexdigest() != CONTRACT_SHA256:
        raise ControllerError("CONTRACT_SOURCE_SHA_MISMATCH", "contract_read")
    module_name = "semantic_review_contract_offline_candidate"
    module = ModuleType(module_name)
    module.__file__ = str(module_path)
    exec(compile(code, str(module_path), "exec"), module.__dict__)
    return module


def _resolve_unique_quote(projection: dict[str, Any], spec: Any) -> dict[str, Any]:
    if not isinstance(spec, dict) or set(spec) != {"message_index", "role", "quote"}:
        raise ControllerError("EVIDENCE_QUOTE_SHAPE", "evidence_binding")
    mi = spec["message_index"]
    role = spec["role"]
    quote = spec["quote"]
    if not _exact_int(mi) or mi < 0 or mi >= len(projection["messages"]):
        raise ControllerError("EVIDENCE_MESSAGE_INDEX_INVALID", "evidence_binding")
    if not isinstance(role, str) or not role or not isinstance(quote, str) or not quote or len(quote) > MAX_QUOTE_CODEPOINTS:
        raise ControllerError("EVIDENCE_QUOTE_INVALID", "evidence_binding")
    try:
        quote.encode("utf-8", errors="strict")
    except UnicodeError:
        raise ControllerError("EVIDENCE_QUOTE_UNICODE_INVALID", "evidence_binding") from None
    message = projection["messages"][mi]
    if message["role"] != role:
        raise ControllerError("EVIDENCE_ROLE_MISMATCH", "evidence_binding")
    text = message["content"]
    hits: list[int] = []
    cursor = 0
    while True:
        found = text.find(quote, cursor)
        if found < 0:
            break
        hits.append(found)
        cursor = found + 1
    if not hits:
        raise ReviewRequired("REVIEW_REQUIRED_QUOTE_NOT_FOUND", "evidence_binding")
    if len(hits) != 1:
        raise ReviewRequired("REVIEW_REQUIRED_QUOTE_AMBIGUOUS", "evidence_binding")
    start = hits[0]
    end = start + len(quote)
    return {
        "message_index": mi,
        "role": role,
        "start_codepoint": start,
        "end_codepoint": end,
        "substring_sha256": hashlib.sha256(text[start:end].encode("utf-8", errors="strict")).hexdigest(),
    }


def _make_review(
    projection: dict[str, Any], proposal: Any, *, expected_projection_sha256: str, contract: ModuleType,
) -> dict[str, Any]:
    required = {
        "schema", "file_index", "filename", "projection_sha256", "sample_id", "scope",
        "source_id", "stratum_id", "label", "structural_findings", "semantic_claims",
    }
    if not isinstance(proposal, dict) or set(proposal) != required:
        raise ControllerError("PROPOSAL_ROW_SHAPE", "proposal_binding")
    if projection.get("schema") != contract.PROJECTION_SCHEMA:
        raise ControllerError("PROJECTION_SCHEMA_MISMATCH", "projection_validation")
    for key in ("file_index", "filename", "sample_id", "scope", "source_id", "stratum_id"):
        if proposal[key] != projection[key]:
            raise ControllerError("PROPOSAL_PROJECTION_BINDING_MISMATCH", "proposal_binding")
    if proposal["projection_sha256"] != expected_projection_sha256:
        raise ControllerError("PROPOSAL_SHA_MISMATCH", "proposal_binding")
    claims = proposal["semantic_claims"]
    if not isinstance(claims, list):
        raise ControllerError("PROPOSAL_CLAIMS_INVALID", "proposal_binding")
    bound_claims = []
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"code", "assessment", "evidence_quotes"}:
            raise ControllerError("PROPOSAL_CLAIM_SHAPE", "proposal_binding")
        quotes = claim["evidence_quotes"]
        if not isinstance(quotes, list) or not quotes:
            raise ControllerError("PROPOSAL_CLAIM_QUOTES_REQUIRED", "proposal_binding")
        bound_claims.append({
            "code": claim["code"],
            "assessment": claim["assessment"],
            "evidence_spans": [_resolve_unique_quote(projection, item) for item in quotes],
        })
    return {
        "schema": contract.SCHEMA,
        "file_index": projection["file_index"],
        "filename": projection["filename"],
        "projection_sha256": expected_projection_sha256,
        "sample_id": projection["sample_id"],
        "scope": projection["scope"],
        "source_id": projection["source_id"],
        "stratum_id": projection["stratum_id"],
        "label": proposal["label"],
        "structural_findings": proposal["structural_findings"],
        "semantic_claims": bound_claims,
        "assessment_origin": "LLM_ASSISTED_CANDIDATE_REVIEW",
        "root_adjudication": "NOT_ISSUED",
        "formal_release": False,
    }


def prepare_review_bundle(
    *, ticket: dict[str, Any], ticket_sha256: str, expected_ticket_sha256: str,
    proposal_value: Any, projection_values: list[dict[str, Any]], contract: ModuleType,
) -> tuple[dict[str, Any], dict[str, Any]]:
    checked_ticket = validate_ticket(ticket, expected_ticket_sha256=expected_ticket_sha256, ticket_sha256=ticket_sha256)
    if not isinstance(proposal_value, dict) or set(proposal_value) != {"schema", "ticket_id", "reviews"}:
        raise ControllerError("PROPOSAL_FILE_SHAPE", "proposal_validation")
    if proposal_value["schema"] != PROPOSAL_SCHEMA or proposal_value["ticket_id"] != ticket["ticket_id"]:
        raise ControllerError("PROPOSAL_TICKET_BINDING_MISMATCH", "proposal_validation")
    proposals = proposal_value["reviews"]
    entries = checked_ticket["projection_entries"]
    if not isinstance(proposals, list) or len(proposals) != len(entries) or len(projection_values) != len(entries):
        raise ControllerError("BATCH_CARDINALITY_MISMATCH", "projection_validation")
    by_index: dict[int, dict[str, Any]] = {}
    for projection in projection_values:
        if not isinstance(projection, dict) or type(projection.get("file_index")) is not int:
            raise ControllerError("PROJECTION_VALUE_INVALID", "projection_validation")
        if projection["file_index"] in by_index:
            raise ControllerError("PROJECTION_DUPLICATE_INDEX", "projection_validation")
        by_index[projection["file_index"]] = projection
    proposal_by_index: dict[int, Any] = {}
    for proposal in proposals:
        if not isinstance(proposal, dict) or type(proposal.get("file_index")) is not int:
            raise ControllerError("PROPOSAL_INDEX_INVALID", "proposal_validation")
        if proposal["file_index"] in proposal_by_index:
            raise ControllerError("PROPOSAL_DUPLICATE_INDEX", "proposal_validation")
        proposal_by_index[proposal["file_index"]] = proposal
    expected_indices = {entry["file_index"] for entry in entries}
    if set(by_index) != expected_indices or set(proposal_by_index) != expected_indices:
        raise ControllerError("BATCH_INDEX_SET_MISMATCH", "projection_validation")
    sample_ids = [by_index[index].get("sample_id") for index in expected_indices]
    if len(sample_ids) != len(set(sample_ids)):
        raise ControllerError("BATCH_SAMPLE_ID_DUPLICATE", "projection_validation")
    bound_projections: list[dict[str, Any]] = []
    bound_reviews: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    for entry in entries:
        index = entry["file_index"]
        projection = by_index[index]
        if set(projection) != {"schema", "file_index", "filename", "sample_id", "scope", "source_id", "stratum_id", "messages"}:
            raise ControllerError("PROJECTION_SHAPE", "projection_validation")
        if projection.get("schema") != contract.PROJECTION_SCHEMA:
            raise ControllerError("PROJECTION_SCHEMA_MISMATCH", "projection_validation")
        digest = contract.projection_sha256(projection)
        if digest != entry["expected_projection_sha256"]:
            raise ControllerError("PROJECTION_CANONICAL_SHA_MISMATCH", "projection_validation")
        expected_identity = entry["identity"]
        if any(projection.get(key) != expected_identity[key] for key in expected_identity):
            raise ControllerError("PROJECTION_IDENTITY_MISMATCH", "projection_validation")
        if projection.get("filename") != entry["filename"] or projection.get("file_index") != index:
            raise ControllerError("PROJECTION_FILE_BINDING_MISMATCH", "projection_validation")
        if proposal_by_index[index].get("projection_sha256") != digest:
            raise ControllerError("PROPOSAL_SHA_MISMATCH", "proposal_binding")
        if proposal_by_index[index].get("schema") != PROPOSAL_SCHEMA:
            raise ControllerError("PROPOSAL_SCHEMA_MISMATCH", "proposal_binding")
        review = _make_review(
            projection,
            proposal_by_index[index],
            expected_projection_sha256=digest,
            contract=contract,
        )
        bound_projections.append(dict(projection))
        bound_reviews.append(review)
        provenance.append({
            "file_index": index,
            "filename": entry["filename"],
            "projection_file_sha256": entry["expected_file_sha256"],
            "projection_sha256": digest,
            "stratum_provenance": entry["stratum_binding"],
        })
    files = [
        {"file_index": entry["file_index"], "filename": entry["filename"], "allowed_scopes": [entry["identity"]["scope"]]}
        for entry in entries
    ]
    group_indices: dict[str, list[int]] = {}
    for projection in bound_projections:
        group_indices.setdefault(projection["scope"], []).append(projection["file_index"])
    aggregates = []
    for scope, indices in sorted(group_indices.items()):
        lookup_p = {p["file_index"]: p for p in bound_projections}
        lookup_r = {r["file_index"]: r for r in bound_reviews}
        aggregates.append(contract.validate_batch(
            file_registry=files,
            expected_scope=scope,
            projections=[lookup_p[i] for i in indices],
            reviews=[lookup_r[i] for i in indices],
        ))
    bundle = {
        "schema": BUNDLE_SCHEMA,
        "status": "CANDIDATE_REVIEWS_BOUND_SEMANTIC_TRUTH_UNVERIFIED",
        "ticket_id": ticket["ticket_id"],
        "ticket_sha256": ticket_sha256,
        "contract_sha256": CONTRACT_SHA256,
        "projection_bindings": provenance,
        "contract_aggregates": aggregates,
        "root_adjudication": "NOT_ISSUED",
        "formal_release": False,
    }
    return bundle, {str(r["file_index"]): r for r in bound_reviews}


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise ControllerError("OUTPUT_SHORT_WRITE", "bundle_write")
        view = view[written:]
    os.fsync(fd)


def _write_once(path: Path, payload: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        _write_all(fd, payload)
    finally:
        os.close(fd)


def publish_bundle_once(final_path: Path, bundle: dict[str, Any], reviews: dict[str, dict[str, Any]]) -> str:
    parent = final_path.parent
    if not _is_within(final_path, OUTPUT_PARENT_ROOT) or final_path == OUTPUT_PARENT_ROOT:
        raise ControllerError("PRIVATE_OUTPUT_ROOT_REQUIRED", "bundle_publish")
    _reject_symlink_ancestors(parent)
    if not parent.is_dir() or parent.is_symlink():
        raise ControllerError("OUTPUT_PARENT_INVALID", "bundle_publish")
    if final_path.exists() or final_path.is_symlink():
        raise ControllerError("OUTPUT_ALREADY_EXISTS", "bundle_publish")
    stage = parent / f".{final_path.name}.partial-{os.getpid()}"
    if stage.exists() or stage.is_symlink():
        raise ControllerError("STAGING_ALREADY_EXISTS", "bundle_publish")
    stage.mkdir(mode=0o700)
    renamed = False
    durability_confirmed = False
    try:
        for key, review in sorted(reviews.items(), key=lambda item: int(item[0])):
            _write_once(stage / f"review-{key}.json", (json.dumps(review, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        _write_once(stage / "bundle.json", (json.dumps(bundle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        stage_fd = os.open(stage, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(stage_fd)
        finally:
            os.close(stage_fd)
        lock_path = parent / f".{final_path.name}.publication.lock"
        lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            lock_st = os.fstat(lock_fd)
            lock_path_st = lock_path.lstat()
            if not stat.S_ISREG(lock_st.st_mode) or lock_st.st_nlink != 1 or _stat_tuple(lock_st) != _stat_tuple(lock_path_st):
                raise ControllerError("PUBLICATION_LOCK_INVALID", "bundle_publish")
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if final_path.exists() or final_path.is_symlink():
                raise ControllerError("OUTPUT_ALREADY_EXISTS", "bundle_publish")
            os.rename(stage, final_path)
            renamed = True
            try:
                parent_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            except OSError:
                raise PublicationError("PARENT_DIRECTORY_OPEN_FAILED", "bundle_publish", "PUBLISHED_DURABILITY_UNKNOWN") from None
            try:
                try:
                    os.fsync(parent_fd)
                except OSError:
                    raise PublicationError("PARENT_DIRECTORY_FSYNC_FAILED", "bundle_publish", "PUBLISHED_DURABILITY_UNKNOWN") from None
                durability_confirmed = True
            finally:
                os.close(parent_fd)
            return "rename_under_cooperative_flock"
        finally:
            os.close(lock_fd)
    except BaseException as exc:
        # Preserve the private stage as failure evidence; never present it as a bundle.
        if renamed and isinstance(exc, PublicationError):
            raise
        if renamed:
            state = "PUBLISHED_DURABLE" if durability_confirmed else "PUBLISHED_DURABILITY_UNKNOWN"
            raise PublicationError("POST_RENAME_PUBLICATION_ERROR", "bundle_publish", state) from None
        raise


def _write_failure(failure_path: Path | None, phase: str, exc: BaseException, counters: dict[str, int]) -> None:
    if failure_path is None or failure_path.exists() or failure_path.is_symlink():
        return
    code = exc.code if isinstance(exc, ControllerError) else "UNEXPECTED_FAILURE"
    safe_key_error_fields = {
        "projection_sha256", "schema", "file_index", "filename", "sample_id", "scope",
        "source_id", "stratum_id", "messages", "role", "content", "label",
        "semantic_claims", "evidence_quotes", "evidence_spans", "code", "assessment",
        "ticket_id", "projections", "identity", "stratum_binding", "proposal_path",
        "expected_sha256", "expected_bytes",
    }
    key_error_key = None
    if isinstance(exc, KeyError) and len(exc.args) == 1 and isinstance(exc.args[0], str) and exc.args[0] in safe_key_error_fields:
        key_error_key = exc.args[0]
    cause_types: list[str] = []
    cause = exc.__cause__
    while cause is not None and len(cause_types) < 4:
        cause_types.append(type(cause).__name__)
        cause = cause.__cause__
    publication_state = getattr(exc, "publication_state", "NOT_PUBLISHED")
    visible = publication_state in {"PUBLISHED_DURABILITY_UNKNOWN", "PUBLISHED_DURABLE"}
    failure_status = "PUBLICATION_VISIBLE_DURABILITY_UNKNOWN" if publication_state == "PUBLISHED_DURABILITY_UNKNOWN" else ("PUBLISHED_WITH_POSTCOMMIT_ERROR" if publication_state == "PUBLISHED_DURABLE" else "FAILED_NO_BUNDLE")
    payload = {
        "schema": "offline_semantic_review_failure_v1",
        "status": failure_status,
        "phase": phase,
        "error_type": type(exc).__name__,
        "failure_code": code,
        "key_error_key": key_error_key,
        "cause_types": cause_types,
        "counters": counters,
        "publication_state": publication_state,
        "final_path_may_be_visible": visible,
        "durability_confirmed": publication_state == "PUBLISHED_DURABLE",
        "quote_or_projection_content_included": False,
        "root_adjudication": "NOT_ISSUED",
        "formal_release": False,
    }
    try:
        _write_once(failure_path, (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    except BaseException:
        return


def apply_guard() -> None:
    desired = 128 * 1024 * 1024
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY and hard < desired:
        raise ControllerError("AS_HARD_LIMIT_BELOW_CONTRACT", "resource_guard")
    new_hard = desired if hard == resource.RLIM_INFINITY or hard > desired else hard
    new_soft = desired if soft == resource.RLIM_INFINITY or soft > desired else soft
    if new_soft > new_hard:
        new_soft = new_hard
    resource.setrlimit(resource.RLIMIT_AS, (new_soft, new_hard))
    os.nice(15)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ControllerError("CUDA_NOT_HIDDEN", "resource_guard")


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticket", required=True)
    parser.add_argument("--expected-ticket-sha256", required=True)
    parser.add_argument("--failure-path", required=True)
    args = parser.parse_args(argv)
    counters = {
        "ticket_bytes": 0, "proposal_bytes": 0, "projection_bytes": 0, "projections_loaded": 0,
        "ticket_bytes_returned": 0, "proposal_bytes_returned": 0, "projection_bytes_returned": 0,
    }
    phase = "resource_guard"
    output_path: Path | None = None
    failure_path: Path | None = None
    try:
        failure_path = _safe_abs_path(args.failure_path, "FAILURE_PATH_INVALID", "failure_path_validation")
        _reject_symlink_ancestors(failure_path, include_final=False)
        if not _is_within(failure_path, OUTPUT_PARENT_ROOT) or failure_path.exists() or failure_path.is_symlink():
            raise ControllerError("FAILURE_PATH_NOT_FRESH_PRIVATE", "failure_path_validation")
        apply_guard()
        phase = "ticket_read"
        ticket_path = _safe_abs_path(args.ticket, "TICKET_PATH_INVALID", phase)
        _reject_symlink_ancestors(ticket_path)
        try:
            ticket_bytes_expected = ticket_path.stat().st_size
        except OSError:
            raise ControllerError("TICKET_STAT_FAILED", phase) from None
        if ticket_bytes_expected > MAX_TICKET_BYTES:
            raise ControllerError("TICKET_SIZE_LIMIT", phase)
        ticket_raw, ticket_meta = _read_exact_once(ticket_path, ticket_bytes_expected, MAX_TICKET_BYTES, phase,
            returned_counter=counters, returned_counter_key="ticket_bytes_returned")
        counters["ticket_bytes"] = ticket_meta["bytes"]
        ticket_sha = ticket_meta["sha256"]
        ticket = _strict_json(ticket_raw, phase)
        phase = "ticket_validation"
        preliminary = validate_ticket(ticket, expected_ticket_sha256=args.expected_ticket_sha256, ticket_sha256=ticket_sha)
        output_path = preliminary["output_bundle"]
        if output_path == failure_path:
            failure_path = None
            raise ControllerError("FAILURE_OUTPUT_PATH_ALIAS", "ticket_validation")
        phase = "proposal_read"
        proposal_bytes_expected = ticket["proposal_bytes"]
        proposal_raw, proposal_meta = _read_exact_once(preliminary["proposal_path"], proposal_bytes_expected, MAX_PROPOSAL_BYTES, phase,
            returned_counter=counters, returned_counter_key="proposal_bytes_returned")
        if proposal_meta["sha256"] != ticket["proposal_sha256"]:
            raise ControllerError("PROPOSAL_SHA_MISMATCH", phase)
        counters["proposal_bytes"] = proposal_meta["bytes"]
        proposal = _strict_json(proposal_raw, phase)
        phase = "contract_read"
        contract = load_contract()
        phase = "projection_read"
        projection_values = []
        for entry in ticket["projections"]:
            raw, meta = _read_exact_once(Path(entry["path"]), entry["expected_bytes"], MAX_PROJECTION_BYTES, phase,
                returned_counter=counters, returned_counter_key="projection_bytes_returned")
            if meta["sha256"] != entry["expected_file_sha256"]:
                raise ControllerError("PROJECTION_FILE_SHA_MISMATCH", phase)
            counters["projection_bytes"] += meta["bytes"]
            counters["projections_loaded"] += 1
            if counters["projection_bytes"] > MAX_TOTAL_PROJECTION_BYTES:
                raise ControllerError("PROJECTION_TOTAL_BUDGET_EXCEEDED", phase)
            projection_values.append(_strict_json(raw, phase))
        phase = "binding_validation"
        bundle, reviews = prepare_review_bundle(
            ticket=ticket,
            ticket_sha256=ticket_sha,
            expected_ticket_sha256=args.expected_ticket_sha256,
            proposal_value=proposal,
            projection_values=projection_values,
            contract=contract,
        )
        phase = "bundle_publish"
        method = publish_bundle_once(output_path, bundle, reviews)
        print(json.dumps({"status": "CANDIDATE_BUNDLE_PUBLISHED", "method": method, "publication_state": "PUBLISHED_DURABLE", "final_path_may_be_visible": True, "durability_confirmed": True, "projection_count": len(reviews), "projection_bytes": counters["projection_bytes"], "root_adjudication": "NOT_ISSUED", "formal_release": False}, sort_keys=True))
        return 0
    except BaseException as exc:
        _write_failure(failure_path, phase, exc, counters)
        publication_state = getattr(exc, "publication_state", "NOT_PUBLISHED")
        status = "PUBLICATION_VISIBLE_DURABILITY_UNKNOWN" if publication_state == "PUBLISHED_DURABILITY_UNKNOWN" else ("PUBLISHED_WITH_POSTCOMMIT_ERROR" if publication_state == "PUBLISHED_DURABLE" else "FAILED_NO_BUNDLE")
        print(json.dumps({"status": status, "phase": phase, "error_type": type(exc).__name__, "failure_code": exc.code if isinstance(exc, ControllerError) else "UNEXPECTED_FAILURE", "counters": counters, "publication_state": publication_state, "final_path_may_be_visible": publication_state != "NOT_PUBLISHED", "durability_confirmed": publication_state == "PUBLISHED_DURABLE", "root_adjudication": "NOT_ISSUED", "formal_release": False}, sort_keys=True))
        if isinstance(exc, KeyboardInterrupt):
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(run_cli())

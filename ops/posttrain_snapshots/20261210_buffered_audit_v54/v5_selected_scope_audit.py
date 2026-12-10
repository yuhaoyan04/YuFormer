#!/usr/bin/env python3
"""Read-only, review-only identity/quality audit for six existing V5 SFT scopes.

This worker never tokenizes, rewrites candidate rows, reads packed arrays, or
authorizes training. It streams curated JSONL and pack_records once, emits
bounded aggregate evidence plus a private pointer-only review queue, and uses
a new local hash-only SQLite index for cross-split exact-family checks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import heapq
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import time
import unicodedata
from typing import Any, Iterator

HEX64 = re.compile(r"^[0-9a-f]{64}$")
SFT_USES = {"sft", "sft_math", "sft_code", "sft_bilingual"}
SPLITS = {"train": 1, "validation": 2, "test": 4}
MAX_STATUS_BYTES = 2 << 20
MAX_MANIFEST_BYTES = 1 << 20
MAX_LINE_BYTES = 8 << 20
MAX_SOURCE_BYTES = 15_000_000_000
MAX_ROSTER_BYTES = 128 << 20
MAX_SQLITE_BYTES = 512 << 20
MAX_QUEUE_BYTES = 64 << 20
MAX_RIGHTS_INVENTORY_BYTES = 2 << 20
MAX_PROGRESS_BYTES = 1 << 20
MAX_SUMMARY_BYTES = 16 << 20
MAX_TOTAL_OUTPUT_BYTES = 2 << 30
PROGRESS_EVERY = 256 << 20
LINE_READ_BUFFER_BYTES = 64 << 10
MAX_SOURCE_FILES = 96
MAX_REASONS = 128
KNOWN_REASON_CODES = {
    "ambiguous_legacy_reasoning_format_requires_review",
    "residual_legacy_reasoning_marker_requires_review",
    "possible_secret_material_quarantine", "email_requires_privacy_context_review",
    "reference_roster_is_never_training_data", "unreservable_task_body",
    "task_reservation_unresolved", "rl_task_body_reserved_sft_answer_quarantine",
    "additional_benchmark_overlap_quarantine", "missing_final_assistant_answer",
    "upstream_teacher_identity_claim_requires_review", "local_final_integer_mismatch",
    "python_fence_syntax_requires_review", "code_reward_not_locally_calibrated",
    "math_reward_contract_not_supported", "too_short_prompt", "empty_answer",
    "invalid_text_or_replacement_character", "raw_control_token_injection",
}


class AuditError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _reject_constant(_value: str):
    raise AuditError("E_JSON_NONFINITE")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise AuditError("E_JSON_NONFINITE")
    return parsed


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise AuditError("E_JSON_DUPLICATE_KEY")
        out[key] = value
    return out


def strict_json(raw: bytes, *, cap: int) -> Any:
    if len(raw) > cap:
        raise AuditError("E_JSON_BYTE_CAP")
    try:
        text = raw.decode("utf-8", "strict")
        return json.loads(text, object_pairs_hook=_unique_pairs,
                          parse_constant=_reject_constant, parse_float=_finite_float)
    except AuditError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise AuditError("E_JSON_INVALID") from None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and HEX64.fullmatch(value) is not None


def _identity(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
            stat.S_IMODE(st.st_mode), st.st_nlink)


def _open_stable(path: Path):
    if not hasattr(os, "O_NOFOLLOW"):
        raise AuditError("E_NOFOLLOW_UNAVAILABLE")
    before_path = path.lstat()
    if not stat.S_ISREG(before_path.st_mode) or stat.S_ISLNK(before_path.st_mode):
        raise AuditError("E_INPUT_NOT_REGULAR")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    try:
        before_fd = os.fstat(fd)
        if not stat.S_ISREG(before_fd.st_mode) or _identity(before_fd) != _identity(before_path):
            raise AuditError("E_INPUT_IDENTITY_BEFORE")
        handle = os.fdopen(fd, "rb", buffering=0)
        return handle, before_fd
    except BaseException:
        os.close(fd)
        raise


def _verify_stable(path: Path, handle, before: os.stat_result) -> None:
    after_fd = os.fstat(handle.fileno())
    after_path = path.lstat()
    if (not stat.S_ISREG(after_path.st_mode) or stat.S_ISLNK(after_path.st_mode)
            or _identity(after_fd) != _identity(before)
            or _identity(after_path) != _identity(before)):
        raise AuditError("E_INPUT_IDENTITY_AFTER")


def _read_bounded(path: Path, *, cap: int, expected_sha: str | None = None) -> tuple[bytes, str]:
    handle, before = _open_stable(path)
    digest = hashlib.sha256()
    chunks = []
    total = 0
    try:
        while True:
            block = handle.read(min(1 << 20, cap + 1 - total))
            if not block:
                break
            total += len(block)
            if total > cap:
                raise AuditError("E_METADATA_BYTE_CAP")
            digest.update(block)
            chunks.append(block)
        _verify_stable(path, handle, before)
    finally:
        handle.close()
    value = digest.hexdigest()
    if expected_sha is not None and value != expected_sha:
        raise AuditError("E_METADATA_SHA_MISMATCH")
    return b"".join(chunks), value


def _output_writer(path: Path, cap: int):
    if path.exists() or path.is_symlink() or path.with_name(path.name + ".partial").exists():
        raise AuditError("E_OUTPUT_EXISTS")
    if not hasattr(os, "O_NOFOLLOW"):
        raise AuditError("E_NOFOLLOW_UNAVAILABLE")
    fd = os.open(path.with_name(path.name + ".partial"),
                 os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    handle = os.fdopen(fd, "wb", buffering=0)
    return _BoundedWriter(handle, path.with_name(path.name + ".partial"), cap)


class _BoundedWriter:
    def __init__(self, handle, path: Path, cap: int):
        self.handle, self.path, self.cap = handle, path, cap
        self.bytes = 0
        self.digest = hashlib.sha256()

    def write(self, raw: bytes) -> None:
        if not isinstance(raw, bytes) or self.bytes + len(raw) > self.cap:
            raise AuditError("E_OUTPUT_BYTE_CAP")
        view = memoryview(raw)
        offset = 0
        while offset < len(view):
            n = self.handle.write(view[offset:])
            if not n:
                raise AuditError("E_OUTPUT_SHORT_WRITE")
            self.digest.update(view[offset:offset + n])
            self.bytes += n
            offset += n

    def close_durable(self) -> None:
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()


class ProgressJournal:
    """Durable numeric phases/checkpoints; never records record text or identifiers."""
    def __init__(self, writer: _BoundedWriter, counters: dict[str, int]):
        self.writer, self.counters = writer, counters
        self.next_checkpoint = PROGRESS_EVERY
        self.phase = "INITIALIZED"

    def emit(self, phase: str, scope_ordinal: int = 0) -> None:
        self.phase = phase
        row = {"phase": phase, "scope_ordinal": scope_ordinal,
               "source_bytes_read": self.counters["source_bytes"],
               "source_rows_read": self.counters["source_rows"],
               "roster_bytes_read": self.counters["roster_bytes"],
               "roster_lines_read": self.counters["roster_rows"]}
        self.writer.write(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        self.writer.handle.flush()
        os.fsync(self.writer.handle.fileno())

    def checkpoint(self) -> None:
        total = self.counters["source_bytes"] + self.counters["roster_bytes"]
        if total >= self.next_checkpoint:
            self.emit("READ_CHECKPOINT")
            self.next_checkpoint = (total // PROGRESS_EVERY + 1) * PROGRESS_EVERY


def _publish(writer: _BoundedWriter, destination: Path, publisher) -> dict[str, Any]:
    writer.close_durable()
    method = publisher(writer.path, destination)
    return {"path": str(destination), "bytes": writer.bytes,
            "sha256": writer.digest.hexdigest(), "method": method,
            "write_once": True}


def _safe_scope(scope: dict[str, Any]) -> tuple[str, str, str]:
    if not isinstance(scope, dict):
        raise AuditError("E_SCOPE_SHAPE")
    stage, split = scope.get("stage"), scope.get("split")
    if stage not in ("8k", "32k") or split not in SPLITS:
        raise AuditError("E_SCOPE_VALUE")
    key = f"sft/{stage}/{split}/"
    return stage, split, key


def _recomputed_prompt_group(messages: list[dict[str, Any]]) -> str:
    # Match governance.adapt: normalized_prompt keeps system/user messages,
    # then prompt_group_id hashes only the first normalized user content.
    first_user = next((m["content"] for m in messages if m.get("role") == "user"), None)
    if not isinstance(first_user, str):
        raise AuditError("E_PROMPT_GROUP_NO_USER")
    normalized = " ".join(unicodedata.normalize("NFKC", first_user).split())
    raw = json.dumps(normalized, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode()
    return _sha(raw)


def _load_task_body_function(plan: dict[str, Any]):
    entry = plan.get("repo_source_pins", {}).get("question_reservation")
    if not isinstance(entry, dict):
        raise AuditError("E_TASK_BODY_SOURCE_PIN")
    path = Path(plan["repo_root"]) / entry.get("path", "")
    raw, _ = _read_bounded(path, cap=1 << 20, expected_sha=entry.get("sha256"))
    spec = importlib.util.spec_from_file_location("v5_audit_pinned_question_reservation", path)
    if spec is None or spec.loader is None:
        raise AuditError("E_TASK_BODY_IMPORT")
    module = importlib.util.module_from_spec(spec)
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)
    except Exception:
        raise AuditError("E_TASK_BODY_IMPORT") from None
    fn = getattr(module, "task_body", None)
    normalize = getattr(module, "normalized_question", None)
    if not callable(fn) or not callable(normalize):
        raise AuditError("E_TASK_BODY_API")
    return fn, normalize


def _load_validate_record(plan: dict[str, Any]):
    entry = plan.get("repo_source_pins", {}).get("data_contract")
    if not isinstance(entry, dict):
        raise AuditError("E_DATA_CONTRACT_SOURCE_PIN")
    path = Path(plan["repo_root"]) / entry.get("path", "")
    raw, _ = _read_bounded(path, cap=1 << 20, expected_sha=entry.get("sha256"))
    spec = importlib.util.spec_from_file_location("v5_audit_pinned_data_contract", path)
    if spec is None or spec.loader is None:
        raise AuditError("E_DATA_CONTRACT_IMPORT")
    module = importlib.util.module_from_spec(spec)
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)
    except Exception:
        raise AuditError("E_DATA_CONTRACT_IMPORT") from None
    fn = getattr(module, "validate_record", None)
    if not callable(fn):
        raise AuditError("E_DATA_CONTRACT_API")
    return fn


def _preflight_prior_identity(plan: dict[str, Any], scopes: list[dict[str, Any]]) -> None:
    prior = plan.get("prior_identity_verification")
    if not isinstance(prior, dict):
        raise AuditError("E_PRIOR_IDENTITY_BINDING")
    raw, _ = _read_bounded(Path(prior.get("path", "")), cap=64 << 10,
                           expected_sha=prior.get("sha256"))
    proof = strict_json(raw, cap=64 << 10)
    if (proof.get("status") != "PASS_ROOT_VERIFIED_CANDIDATE_IDENTITY_NOT_TRAINING_RELEASE"
            or proof.get("formal_training_release") is not False
            or proof.get("quality_or_rights_gate_pass") is not False
            or proof.get("source_artifacts_verified") != plan.get("prior_source_artifacts_verified")
            or proof.get("SFT_scopes_verified") != 6
            or proof.get("scope_receipts_verified") != 9
            or proof.get("no_descendants") is not True
            or proof.get("actual_outer_controller_child_returncodes") != [0, 0, 0]):
        raise AuditError("E_PRIOR_IDENTITY_STATUS")
    expected = {(s["stage"], s["split"]): s for s in scopes}
    actual = {}
    for row in proof.get("scopes", []):
        scope = row.get("scope") if isinstance(row, dict) else None
        if isinstance(scope, dict) and scope.get("branch") == "sft":
            actual[(scope.get("stage"), scope.get("split"))] = row
    if set(actual) != set(expected):
        raise AuditError("E_PRIOR_IDENTITY_SCOPES")
    for key, scope in expected.items():
        row = actual[key]
        if (row.get("record_count") != scope.get("record_count")
                or row.get("pack_roster_sha256") != scope.get("pack_records_sha256")):
            raise AuditError("E_PRIOR_IDENTITY_ROSTER_BINDING")
    io = proof.get("io")
    if (not isinstance(io, dict) or io.get("source_passes") != 1
            or io.get("pack_roster_passes") != 1
            or io.get("packed_array_bytes_read") != 0
            or io.get("sqlite_bytes_read") != 0
            or io.get("source_bytes_read") != plan.get("prior_total_source_bytes")
            or io.get("pack_roster_bytes_read") != plan.get("prior_total_roster_bytes")
            or io.get("record_rows_read") != plan.get("prior_total_source_rows")):
        raise AuditError("E_PRIOR_IDENTITY_IO_SCOPE")
    if (proof.get("packed_array_content_SHA_freshly_verified") is not False
            or proof.get("sample_id_uniqueness_freshly_verified") is not False
            or proof.get("formal_training_release") is not False):
        raise AuditError("E_PRIOR_IDENTITY_SCOPE_OVERCLAIM")


def _preflight_source_files(plan: dict[str, Any], status: dict[str, Any]) -> None:
    outputs = status.get("outputs")
    if not isinstance(outputs, dict):
        raise AuditError("E_CURATION_OUTPUTS")
    base = Path(plan["curation_status_path"]).parent
    selected = [(relative, entry) for relative, entry in outputs.items()
                if isinstance(relative, str) and relative.startswith("sft/")]
    if len(selected) != plan.get("expected_sft_source_files"):
        raise AuditError("E_SOURCE_FILE_COUNT")
    total = total_rows = 0
    for relative, entry in selected:
        p = Path(relative)
        if p.is_absolute() or ".." in p.parts or len(p.parts) != 5:
            raise AuditError("E_SOURCE_RELATIVE_PATH")
        if (not isinstance(entry, dict) or type(entry.get("bytes")) is not int
                or entry["bytes"] < 0 or type(entry.get("rows")) is not int
                or entry["rows"] < 0 or not _is_sha(entry.get("sha256"))):
            raise AuditError("E_SOURCE_MANIFEST_ENTRY")
        path = base / p
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode) or st.st_size != entry["bytes"]:
            raise AuditError("E_SOURCE_STAT_MISMATCH")
        total += entry["bytes"]
        total_rows += entry["rows"]
        if total > MAX_SOURCE_BYTES:
            raise AuditError("E_INPUT_BUDGET")
    if total != plan.get("expected_sft_source_bytes"):
        raise AuditError("E_SOURCE_TOTAL_BYTES")
    if total_rows != plan.get("expected_sft_source_rows"):
        raise AuditError("E_SOURCE_TOTAL_ROWS")


def _preflight_code_pins(plan: dict[str, Any]) -> None:
    pins = plan.get("repo_source_pins")
    if not isinstance(pins, dict) or set(pins) != {
            "release_gate", "question_reservation", "curation", "curated_reader",
            "offline_dataset", "publication", "data_contract", "materializer",
            "packing", "governance"}:
        raise AuditError("E_REPO_SOURCE_PINS")
    for entry in pins.values():
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise AuditError("E_REPO_SOURCE_PIN_SHAPE")
        _read_bounded(Path(plan["repo_root"]) / entry["path"], cap=1 << 20,
                      expected_sha=entry.get("sha256"))


def _preflight_limits(plan: dict[str, Any]) -> None:
    limits = plan.get("resource_limits")
    expected = {
        "address_space_bytes": 512 << 20,
        "tree_rss_bytes": 512 << 20,
        "source_bytes_cap": MAX_SOURCE_BYTES,
        "pack_roster_bytes_cap": MAX_ROSTER_BYTES,
        "line_bytes_cap": MAX_LINE_BYTES,
        "sqlite_file_cap_bytes": MAX_SQLITE_BYTES,
        "review_queue_cap_bytes": MAX_QUEUE_BYTES,
        "rights_inventory_cap_bytes": MAX_RIGHTS_INVENTORY_BYTES,
        "progress_cap_bytes": MAX_PROGRESS_BYTES,
        "aggregate_cap_bytes": MAX_SUMMARY_BYTES,
        "output_total_cap_bytes": MAX_TOTAL_OUTPUT_BYTES,
        "max_source_files": MAX_SOURCE_FILES,
        "max_family_keys": 4_000_000,
    }
    if not isinstance(limits, dict):
        raise AuditError("E_RESOURCE_LIMITS")
    for key, value in expected.items():
        if type(limits.get(key)) is not int or limits[key] != value:
            raise AuditError("E_RESOURCE_LIMITS")
    if (limits.get("raw_headroom_min_bytes") != 17 * (1 << 30)
            or limits.get("effective_headroom_min_bytes") != 32 * (1 << 30)
            or limits.get("nice") != 15 or limits.get("cuda_hidden") is not True
            or limits.get("omp_threads") != 1):
        raise AuditError("E_RESOURCE_ADMISSION")


def _preflight_pack_manifests(scopes: list[dict[str, Any]], *,
                             curation_status_sha256: str,
                             tokenizer_sha256: str) -> None:
    if len(scopes) != 6 or {(x.get("stage"), x.get("split")) for x in scopes} != {
            (s, p) for s in ("8k", "32k") for p in ("train", "validation", "test")}:
        raise AuditError("E_SIX_SCOPE_PLAN_REQUIRED")
    for scope in scopes:
        raw, _ = _read_bounded(Path(scope["manifest_path"]), cap=MAX_MANIFEST_BYTES,
                               expected_sha=scope.get("manifest_sha256"))
        manifest = strict_json(raw, cap=MAX_MANIFEST_BYTES)
        identity = manifest.get("input_identity")
        entry = manifest.get("audit_files", {}).get("pack_records.jsonl")
        if (manifest.get("status") != "PACKED_CANDIDATE_NOT_TRAINING_RELEASE"
                or manifest.get("split") != scope.get("split")
                or not isinstance(identity, dict)
                or identity.get("stage") != scope.get("stage")
                or identity.get("split") != scope.get("split")
                or identity.get("curation_status_sha256") != curation_status_sha256
                or manifest.get("tokenizer_sha256") != tokenizer_sha256
                or not isinstance(entry, dict)
                or entry.get("sha256") != scope.get("pack_records_sha256")
                or entry.get("bytes") != scope.get("pack_records_bytes")
                or manifest.get("counts", {}).get("records") != scope.get("record_count")):
            raise AuditError("E_PACK_MANIFEST_PREFLIGHT")
        record_path = Path(scope["manifest_path"]).parent / entry.get("path", "pack_records.jsonl")
        st = record_path.lstat()
        if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode) or st.st_size != entry["bytes"]:
            raise AuditError("E_PACK_ROSTER_STAT")


def _validate_row(row: Any, *, expected_source: str, split: str) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise AuditError("E_ROW_OBJECT")
    sample_id = row.get("sample_id")
    meta = row.get("metadata")
    if not _is_sha(sample_id) or not isinstance(meta, dict):
        raise AuditError("E_ROW_ID_OR_METADATA")
    if (row.get("schema_version") != "yuformer-posttrain-v2"
            or row.get("split") != split
            or meta.get("source_id") != expected_source):
        raise AuditError("E_ROW_SCOPE_BINDING")
    use = meta.get("use")
    if not isinstance(use, str) or use not in SFT_USES:
        raise AuditError("E_ROW_TRAINING_USE")
    quality = meta.get("quality")
    cur = meta.get("curation")
    if not isinstance(quality, dict) or not isinstance(cur, dict):
        raise AuditError("E_ROW_QUALITY_OR_CURATION")
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise AuditError("E_ROW_MESSAGES")
    for message in messages:
        if (not isinstance(message, dict) or message.get("role") not in
                ("system", "user", "assistant", "tool")
                or not isinstance(message.get("content"), str)):
            raise AuditError("E_ROW_MESSAGE_SHAPE")
    license_name = row.get("license")
    source_asset = meta.get("source_asset_sha256")
    if (not isinstance(row.get("source"), str) or len(row["source"]) > 512
            or not isinstance(row.get("source_revision"), str) or len(row["source_revision"]) > 256
            or not isinstance(meta.get("source_id"), str) or len(meta["source_id"]) > 128):
        raise AuditError("E_ROW_SOURCE_PROVENANCE")
    if not isinstance(license_name, str) or not license_name.strip() or len(license_name) > 256:
        raise AuditError("E_ROW_LICENSE_ANNOTATION")
    if not _is_sha(source_asset):
        raise AuditError("E_ROW_SOURCE_ASSET_DIGEST")
    if quality.get("decision") not in ("candidate", "review", "drop"):
        raise AuditError("E_ROW_DECISION")
    reasons = quality.get("reasons")
    if (not isinstance(reasons, list) or len(reasons) > MAX_REASONS
            or any(not isinstance(x, str) or len(x) > 128 for x in reasons)):
        raise AuditError("E_ROW_REASONS")
    source_file = meta.get("source_file")
    source_row = meta.get("source_row")
    lineage_matches = False
    if isinstance(source_file, str) and len(source_file) <= 512 and type(source_row) is int and source_row >= 0:
        stable_id_bytes = json.dumps([row["source"], row["source_revision"], source_file, source_row],
            ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        lineage_matches = _sha(stable_id_bytes) == sample_id
    return {"sample_id": sample_id, "metadata": meta, "messages": messages,
            "license": license_name, "source": row["source"],
            "source_revision": row["source_revision"], "quality": quality,
            "curation": cur, "source_asset_sha256": source_asset, "use": use,
            "source_lineage_matches": lineage_matches}


def _tool_cycle_summary(messages: list[dict[str, Any]]) -> dict[str, int]:
    calls, observations = Counter(), Counter()
    malformed_calls = malformed_observations = 0
    for message in messages:
        if message["role"] == "assistant" and "tool_calls" in message:
            value = message["tool_calls"]
            if not isinstance(value, list):
                malformed_calls += 1
                continue
            for call in value:
                if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]:
                    malformed_calls += 1
                else:
                    calls[call["id"]] += 1
        if message["role"] == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                malformed_observations += 1
            else:
                observations[call_id] += 1
    return {"calls": sum(calls.values()), "tool_observations": sum(observations.values()),
            "duplicate_call_ids": sum(v > 1 for v in calls.values()),
            "duplicate_observation_ids": sum(v > 1 for v in observations.values()),
            "unanswered_call_ids": len(set(calls) - set(observations)),
            "orphan_observation_ids": len(set(observations) - set(calls)),
            "malformed_call_entries": malformed_calls,
            "malformed_observation_ids": malformed_observations}


def _iter_file(path: Path, entry: dict[str, Any], *, counters: dict[str, int],
               artifact_kind: str, progress: ProgressJournal | None = None) -> Iterator[tuple[int, bytes, dict[str, Any]]]:
    expected_bytes, expected_rows, expected_sha = entry.get("bytes"), entry.get("rows"), entry.get("sha256")
    if (type(expected_bytes) is not int or expected_bytes < 0 or type(expected_rows) is not int
            or expected_rows < 0 or not _is_sha(expected_sha)):
        raise AuditError("E_SOURCE_MANIFEST_ENTRY")
    raw_handle, before = _open_stable(path)
    try:
        handle = io.BufferedReader(raw_handle, buffer_size=LINE_READ_BUFFER_BYTES)
    except BaseException:
        raw_handle.close()
        raise
    digest = hashlib.sha256()
    rows = 0
    offset = 0
    try:
        while True:
            raw = handle.readline(MAX_LINE_BYTES + 1)
            if not raw:
                break
            if len(raw) > MAX_LINE_BYTES:
                raise AuditError("E_LINE_BYTE_CAP")
            offset_now = offset
            offset += len(raw)
            counters[artifact_kind + "_bytes"] += len(raw)
            if counters[artifact_kind + "_bytes"] > (MAX_SOURCE_BYTES if artifact_kind == "source" else MAX_ROSTER_BYTES):
                raise AuditError("E_INPUT_BUDGET")
            if progress is not None:
                progress.checkpoint()
            digest.update(raw)
            row = strict_json(raw, cap=MAX_LINE_BYTES)
            rows += 1
            yield offset_now, raw, row
        _verify_stable(path, handle, before)
    finally:
        handle.close()
    if offset != expected_bytes or rows != expected_rows or digest.hexdigest() != expected_sha:
        raise AuditError("E_ARTIFACT_IDENTITY_MISMATCH")
    counters[artifact_kind + "_rows"] += rows


def _source_stream(base: Path, status: dict[str, Any], prefix: str,
                   counters: dict[str, int], progress: ProgressJournal) -> Iterator[tuple[str, int, bytes, dict[str, Any]]]:
    outputs = status.get("outputs")
    if not isinstance(outputs, dict):
        raise AuditError("E_CURATION_OUTPUTS")
    selected = []
    for relative, entry in outputs.items():
        if isinstance(relative, str) and relative.startswith(prefix):
            p = Path(relative)
            if p.is_absolute() or ".." in p.parts or len(p.parts) != 5:
                raise AuditError("E_SOURCE_RELATIVE_PATH")
            selected.append((relative, entry))
    if not selected or len(selected) > MAX_SOURCE_FILES:
        raise AuditError("E_SOURCE_FILE_COUNT")
    iterators = []
    heap = []
    for index, (relative, entry) in enumerate(sorted(selected)):
        source_id = Path(relative).parts[3]
        iterator = _iter_file(base / relative, entry, counters=counters,
                              artifact_kind="source", progress=progress)
        iterators.append((relative, source_id, iterator))
        try:
            offset, raw, row = next(iterator)
        except StopIteration:
            continue
        meta = row.get("metadata") if isinstance(row, dict) else None
        key = meta.get("curation", {}).get("shuffle_key") if isinstance(meta, dict) else None
        if not _is_sha(key):
            raise AuditError("E_SHUFFLE_KEY")
        heapq.heappush(heap, (key, index, offset, raw, row))
    previous = None
    while heap:
        key, index, offset, raw, row = heapq.heappop(heap)
        if previous is not None and key <= previous:
            raise AuditError("E_GLOBAL_SHUFFLE_ORDER")
        previous = key
        relative, source_id, iterator = iterators[index]
        yield relative, offset, raw, row
        try:
            next_offset, next_raw, next_row = next(iterator)
        except StopIteration:
            continue
        meta = next_row.get("metadata") if isinstance(next_row, dict) else None
        next_key = meta.get("curation", {}).get("shuffle_key") if isinstance(meta, dict) else None
        if not _is_sha(next_key):
            raise AuditError("E_SHUFFLE_KEY")
        heapq.heappush(heap, (next_key, index, next_offset, next_raw, next_row))


def _pack_ids(path: Path, entry: dict[str, Any], manifest: dict[str, Any],
              counters: dict[str, int], progress: ProgressJournal) -> Iterator[str]:
    pack_index = 0
    real_packs = manifest.get("counts", {}).get("real_packs")
    padding_packs = manifest.get("counts", {}).get("padding_packs")
    num_packs = manifest.get("num_packs")
    if (type(real_packs) is not int or type(padding_packs) is not int
            or type(num_packs) is not int
            or real_packs < 0 or padding_packs < 0
            or num_packs != real_packs + padding_packs):
        raise AuditError("E_PACK_COUNTS")
    roster_entry = dict(entry)
    roster_entry["rows"] = real_packs + padding_packs
    for _, _, row in _iter_file(path, roster_entry, counters=counters,
                                artifact_kind="roster", progress=progress):
        if (not isinstance(row, dict) or type(row.get("pack")) is not int
                or row["pack"] != pack_index or type(row.get("padding_only")) is not bool
                or row["padding_only"] != (pack_index >= real_packs)):
            raise AuditError("E_PACK_ROSTER_SHAPE")
        ids = row.get("sample_ids")
        if not isinstance(ids, list):
            raise AuditError("E_PACK_IDS")
        if row["padding_only"] and ids:
            raise AuditError("E_PADDING_HAS_IDS")
        if not row["padding_only"] and not ids:
            raise AuditError("E_REAL_PACK_EMPTY")
        for sample_id in ids:
            if not _is_sha(sample_id):
                raise AuditError("E_PACK_ID_SHAPE")
            yield sample_id
        pack_index += 1
    if pack_index != real_packs + padding_packs:
        raise AuditError("E_PACK_COUNT_MISMATCH")


def _ensure_index(db_path: Path, cap: int) -> sqlite3.Connection:
    if type(cap) is not int or cap <= 0:
        raise AuditError("E_INDEX_CAP_VALUE")
    if db_path.exists() or db_path.is_symlink():
        raise AuditError("E_INDEX_EXISTS")
    db = sqlite3.connect(str(db_path))
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("PRAGMA cache_size=-8192")
    db.execute(f"PRAGMA max_page_count={cap // 4096}")
    db.execute("CREATE TABLE family(axis TEXT NOT NULL, digest BLOB NOT NULL, split_mask INTEGER NOT NULL, first_scope TEXT NOT NULL, first_relative TEXT NOT NULL, first_ordinal INTEGER NOT NULL, first_offset INTEGER NOT NULL, first_length INTEGER NOT NULL, rows INTEGER NOT NULL, collision_queued INTEGER NOT NULL, PRIMARY KEY(axis,digest)) WITHOUT ROWID")
    return db


def _queue(queue: _BoundedWriter, *, scope: str, code: str, relative: str,
           ordinal: int, offset: int, length: int, sample_id: str,
           line_sha256: str, axis: str | None = None) -> None:
    event = {"scope": scope, "code": code, "source_relative": relative,
             "ordinal_1based": ordinal, "byte_offset": offset,
             "line_bytes": length, "sample_id_sha256": _sha(sample_id.encode()),
             "line_sha256": line_sha256}
    if axis is not None:
        event["family_axis"] = axis
    queue.write(json.dumps(event, sort_keys=True, separators=(",", ":")).encode() + b"\n")


def _queue_hash_only(queue: _BoundedWriter, *, scope: str, code: str, relative: str,
                     ordinal: int, offset: int, length: int, family_hash: str,
                     axis: str) -> None:
    event = {"scope": scope, "code": code, "source_relative": relative,
             "ordinal_1based": ordinal, "byte_offset": offset,
             "line_bytes": length, "family_hash": family_hash,
             "family_axis": axis}
    queue.write(json.dumps(event, sort_keys=True, separators=(",", ":")).encode() + b"\n")


def audit_scope(*, plan: dict[str, Any], scope: dict[str, Any], status: dict[str, Any],
                curation_root: Path, manifest_path: Path, manifest_sha: str,
                output_root: Path, queue: _BoundedWriter, db: sqlite3.Connection,
                rights_inventory: _BoundedWriter, counters: dict[str, int], publisher,
                task_body, normalize_question, progress: ProgressJournal,
                validate_record, scope_number: int) -> dict[str, Any]:
    stage, split, prefix = _safe_scope(scope)
    manifest_bytes, actual_manifest_sha = _read_bounded(manifest_path, cap=MAX_MANIFEST_BYTES,
                                                         expected_sha=manifest_sha)
    manifest = strict_json(manifest_bytes, cap=MAX_MANIFEST_BYTES)
    if manifest.get("status") != "PACKED_CANDIDATE_NOT_TRAINING_RELEASE":
        raise AuditError("E_PACK_NOT_CANDIDATE")
    ident = manifest.get("input_identity")
    if not isinstance(ident, dict) or ident.get("stage") != stage or ident.get("split") != split:
        raise AuditError("E_PACK_SCOPE_BINDING")
    if manifest.get("tokenizer_sha256") != status.get("tokenizer_sha256"):
        raise AuditError("E_TOKENIZER_IDENTITY_MISMATCH")
    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        raise AuditError("E_PACK_COUNTS")
    audit_files = manifest.get("audit_files")
    entry = audit_files.get("pack_records.jsonl") if isinstance(audit_files, dict) else None
    if not isinstance(entry, dict):
        raise AuditError("E_PACK_ROSTER_ENTRY")
    if (entry.get("bytes") != scope.get("pack_records_bytes")
            or entry.get("sha256") != scope.get("pack_records_sha256")
            or counts.get("records") != scope.get("record_count")):
        raise AuditError("E_PACK_SCOPE_COUNTS")
    output_entries = status.get("outputs", {})
    source_entries = sorted((path, value) for path, value in output_entries.items()
                            if isinstance(path, str) and path.startswith(prefix))
    source_entry_canonical = [{"path": path, "bytes": item.get("bytes"),
                               "rows": item.get("rows"), "sha256": item.get("sha256")}
                              for path, item in source_entries]
    source_roster_digest = _sha(json.dumps(source_entry_canonical, sort_keys=True,
        separators=(",", ":")).encode())
    roster = manifest_path.parent / entry.get("path", "pack_records.jsonl")
    progress.emit("SCOPE_STARTED", scope_number)
    source_rows = _source_stream(curation_root, status, prefix, counters, progress)
    ids = _pack_ids(roster, entry, manifest, counters, progress)
    aggregates = Counter()
    reason_counts = Counter()
    license_rows = Counter()
    source_assets = set()
    training_uses = set()
    scope_ordinal = 0
    source_count = 0
    metadata_target_tokens = 0
    metadata_serialized_tokens = 0
    target_token_rows = serialized_token_rows = 0
    for relative, offset, raw, row in source_rows:
        scope_ordinal += 1
        source_id_expected = Path(relative).parts[3]
        parsed = _validate_row(row, expected_source=source_id_expected, split=split)
        schema_reasons = validate_record(row)
        try:
            expected_id = next(ids)
        except StopIteration:
            raise AuditError("E_PACK_ROSTER_SHORT") from None
        if parsed["sample_id"] != expected_id:
            raise AuditError("E_PACK_ROSTER_ORDER_MISMATCH")
        source_count += 1
        meta, quality, cur = parsed["metadata"], parsed["quality"], parsed["curation"]
        aggregates["records"] += 1
        aggregates[f"decision_{quality['decision']}"] += 1
        aggregates["source_sample_id_derivation_matches"] += parsed["source_lineage_matches"]
        aggregates["source_sample_id_derivation_mismatches"] += not parsed["source_lineage_matches"]
        if not parsed["source_lineage_matches"] or not _is_sha(cur.get("source_record_sha256")):
            _queue(queue, scope=f"{stage}/{split}", code="SOURCE_PROVENANCE_OR_ID_MISMATCH",
                   relative=relative, ordinal=scope_ordinal, offset=offset,
                   length=len(raw), sample_id=parsed["sample_id"], line_sha256=_sha(raw))
        targets = meta.get("assistant_target_tokens")
        tokens = meta.get("token_count")
        if type(targets) is int and targets >= 0:
            metadata_target_tokens += targets
            target_token_rows += 1
        else:
            aggregates["assistant_target_token_metadata_missing"] += 1
        if type(tokens) is int and tokens >= 0:
            metadata_serialized_tokens += tokens
            serialized_token_rows += 1
        else:
            aggregates["serialized_token_metadata_missing"] += 1
        if schema_reasons:
            aggregates["canonical_schema_invalid_rows"] += 1
            _queue(queue, scope=f"{stage}/{split}", code="CANONICAL_SCHEMA_REVIEW",
                   relative=relative, ordinal=scope_ordinal, offset=offset,
                   length=len(raw), sample_id=parsed["sample_id"], line_sha256=_sha(raw))
        if quality["decision"] != "candidate" or quality.get("reasons"):
            aggregates["rows_with_quality_flags"] += 1
            _queue(queue, scope=f"{stage}/{split}", code="QUALITY_FLAG",
                   relative=relative, ordinal=scope_ordinal, offset=offset,
                   length=len(raw), sample_id=parsed["sample_id"], line_sha256=_sha(raw))
        for reason in quality.get("reasons", []):
            reason_counts[reason if reason in KNOWN_REASON_CODES else "UNKNOWN_REASON"] += 1
        assistants = [m for m in parsed["messages"] if m.get("role") == "assistant"]
        tool_shape = _tool_cycle_summary(parsed["messages"])
        aggregates["assistant_turns"] += len(assistants)
        aggregates["assistant_turns_with_content"] += sum(bool(m["content"].strip()) for m in assistants)
        aggregates["records_without_assistant"] += not bool(assistants)
        final_assistant_has_content = bool(assistants and assistants[-1]["content"].strip())
        aggregates["records_without_final_assistant_content"] += not final_assistant_has_content
        aggregates["records_final_assistant_tool_call_only"] += bool(
            assistants and not assistants[-1]["content"].strip()
            and isinstance(assistants[-1].get("tool_calls"), list)
            and assistants[-1]["tool_calls"])
        aggregates["multi_assistant_turn_records"] += len(assistants) > 1
        if not final_assistant_has_content:
            _queue(queue, scope=f"{stage}/{split}", code="FINAL_ASSISTANT_EMPTY_OR_TOOL_CALL_ENDING_REVIEW",
                   relative=relative, ordinal=scope_ordinal, offset=offset,
                   length=len(raw), sample_id=parsed["sample_id"], line_sha256=_sha(raw))
        for field, value in tool_shape.items():
            aggregates["tool_" + field] += value
        if any(tool_shape[k] for k in ("duplicate_call_ids", "duplicate_observation_ids",
                "unanswered_call_ids", "orphan_observation_ids", "malformed_call_entries",
                "malformed_observation_ids")):
            _queue(queue, scope=f"{stage}/{split}", code="TOOL_CYCLE_STRUCTURE_REVIEW",
                   relative=relative, ordinal=scope_ordinal, offset=offset,
                   length=len(raw), sample_id=parsed["sample_id"], line_sha256=_sha(raw))
        upstream = meta.get("upstream_metadata")
        aggregates["upstream_metadata_present"] += isinstance(upstream, dict)
        aggregates["upstream_metadata_missing_or_wrong_type"] += not isinstance(upstream, dict)
        teacher_keys = {"teacher", "teacher_id", "teacher_model", "model_name",
                        "source_model", "generator", "generator_model"}
        aggregates["upstream_teacher_identity_key_present"] += bool(
            isinstance(upstream, dict) and teacher_keys.intersection(upstream))
        aggregates["task_math_rows"] += meta.get("task") == "math"
        aggregates["task_code_rows"] += meta.get("task") == "code"
        language = meta.get("language")
        aggregates["language_zh_rows"] += language == "zh"
        aggregates["language_en_or_other_rows"] += language == "en_or_other"
        aggregates["language_unknown_rows"] += language not in ("zh", "en_or_other")
        aggregates["answer_verification_not_locally_verified"] += quality.get("answer_verification") == "NOT_LOCALLY_VERIFIED"
        aggregates["answer_verification_final_integer_only"] += quality.get("answer_verification") == "FINAL_INTEGER_MATCH_ONLY"
        aggregates["math_upstream_answer_present"] += bool(
            isinstance(upstream, dict) and isinstance(upstream.get("answer"), str))
        aggregates["math_upstream_verifier_flag_present"] += bool(
            isinstance(upstream, dict) and ("correctness_math_verify" in upstream
                or "selected_correctness_math_verify" in upstream))
        reward_contract = meta.get("reward_contract")
        aggregates["code_reward_contract_present"] += isinstance(reward_contract, dict)
        aggregates["code_gold_present"] += bool(
            isinstance(reward_contract, dict) and reward_contract.get("ground_truth") is not None)
        aggregates["code_test_suite_present"] += bool(
            isinstance(reward_contract, dict) and reward_contract.get("tests") is not None)
        reservation = cur.get("reservation")
        if isinstance(reservation, dict):
            status_value = reservation.get("status")
            aggregates["reservation_no_match"] += status_value == "NO_MATCH_UNDER_DECLARED_POLICY"
            aggregates["reservation_other_or_unknown"] += status_value != "NO_MATCH_UNDER_DECLARED_POLICY"
            if status_value != "NO_MATCH_UNDER_DECLARED_POLICY":
                _queue(queue, scope=f"{stage}/{split}", code="RESERVATION_MATCH_OR_UNKNOWN",
                       relative=relative, ordinal=scope_ordinal, offset=offset,
                       length=len(raw), sample_id=parsed["sample_id"], line_sha256=_sha(raw))
        else:
            aggregates["reservation_missing"] += 1
        benchmark = cur.get("additional_benchmark_scan")
        if isinstance(benchmark, dict):
            aggregates["benchmark_no_match_under_policy"] += benchmark.get("status") == "NO_MATCH_UNDER_DECLARED_POLICY"
            aggregates["benchmark_match_or_unknown"] += benchmark.get("status") != "NO_MATCH_UNDER_DECLARED_POLICY"
            if benchmark.get("status") != "NO_MATCH_UNDER_DECLARED_POLICY":
                _queue(queue, scope=f"{stage}/{split}", code="BENCHMARK_MATCH_OR_UNKNOWN",
                       relative=relative, ordinal=scope_ordinal, offset=offset,
                       length=len(raw), sample_id=parsed["sample_id"], line_sha256=_sha(raw))
        else:
            aggregates["benchmark_scan_missing"] += 1
        aggregates["license_annotated_rows"] += bool(parsed["license"].strip())
        license_key = (source_id_expected, parsed["source"], parsed["source_revision"],
                       parsed["license"], parsed["source_asset_sha256"], parsed["use"])
        license_rows[license_key] += 1
        source_assets.add(parsed["source_asset_sha256"])
        training_uses.add(parsed["use"])
        if len(license_rows) > 1024 or len(source_assets) > 4096 or len(training_uses) > 8:
            raise AuditError("E_LICENSE_COHORT_CARDINALITY")
        prompt_group = meta.get("prompt_group_id")
        recomputed_prompt = _recomputed_prompt_group(parsed["messages"])
        aggregates["prompt_group_hash_matches"] += prompt_group == recomputed_prompt
        aggregates["prompt_group_hash_mismatches"] += prompt_group != recomputed_prompt
        if prompt_group != recomputed_prompt:
            _queue(queue, scope=f"{stage}/{split}", code="PROMPT_GROUP_HASH_MISMATCH",
                   relative=relative, ordinal=scope_ordinal, offset=offset,
                   length=len(raw), sample_id=parsed["sample_id"], line_sha256=_sha(raw))
        recomputed_question = None
        try:
            question_body = task_body(row)
            recomputed_question = _sha(normalize_question(question_body).encode())
            stored_question = cur.get("canonical_question_sha256")
            aggregates["canonical_question_hash_matches"] += stored_question == recomputed_question
            aggregates["canonical_question_hash_mismatches"] += stored_question != recomputed_question
            if stored_question != recomputed_question:
                _queue(queue, scope=f"{stage}/{split}", code="CANONICAL_QUESTION_HASH_MISMATCH",
                       relative=relative, ordinal=scope_ordinal, offset=offset,
                       length=len(raw), sample_id=parsed["sample_id"], line_sha256=_sha(raw))
        except (KeyError, ValueError, StopIteration, TypeError):
            aggregates["canonical_question_uncomputable"] += 1
            _queue(queue, scope=f"{stage}/{split}", code="CANONICAL_QUESTION_UNCOMPUTABLE",
                   relative=relative, ordinal=scope_ordinal, offset=offset,
                   length=len(raw), sample_id=parsed["sample_id"], line_sha256=_sha(raw))
        for axis, value in (("prompt", recomputed_prompt),
                            ("question", recomputed_question)):
            if not _is_sha(value):
                aggregates[f"{axis}_family_hash_missing"] += 1
                continue
            current_mask = SPLITS[split]
            line_sha = _sha(raw)
            id_sha = _sha(parsed["sample_id"].encode())
            digest_blob = bytes.fromhex(value)
            row_cursor = db.execute("SELECT split_mask,first_scope,first_relative,first_ordinal,first_offset,first_length,rows,collision_queued FROM family WHERE axis=? AND digest=?", (axis, digest_blob)).fetchone()
            if row_cursor is None:
                counters["family_keys_indexed"] += 1
                if counters["family_keys_indexed"] > plan["resource_limits"]["max_family_keys"]:
                    raise AuditError("E_FAMILY_ROW_CAP")
                db.execute("INSERT INTO family VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (axis, digest_blob, current_mask, f"{stage}/{split}", relative,
                     scope_ordinal, offset, len(raw), 1, 0))
            else:
                (old_mask, first_scope, first_relative, first_ord, first_off,
                 first_len, old_rows, collision_queued) = row_cursor
                new_mask = old_mask | current_mask
                is_cross = bool(old_mask & (old_mask - 1)) or not (old_mask & current_mask)
                if not (old_mask & current_mask):
                    aggregates[f"{axis}_cross_split_collision_rows"] += 1
                else:
                    aggregates[f"{axis}_same_split_duplicate_rows"] += 1
                if is_cross and not collision_queued:
                    _queue_hash_only(queue, scope=first_scope, code="CROSS_SPLIT_FAMILY_FIRST",
                        relative=first_relative, ordinal=first_ord, offset=first_off,
                        length=first_len, family_hash=value, axis=axis)
                    _queue(queue, scope=f"{stage}/{split}", code="CROSS_SPLIT_FAMILY_CURRENT",
                           relative=relative, ordinal=scope_ordinal, offset=offset,
                           length=len(raw), sample_id=parsed["sample_id"], line_sha256=line_sha, axis=axis)
                elif is_cross:
                    _queue(queue, scope=f"{stage}/{split}", code="CROSS_SPLIT_FAMILY_MEMBER",
                           relative=relative, ordinal=scope_ordinal, offset=offset,
                           length=len(raw), sample_id=parsed["sample_id"], line_sha256=line_sha, axis=axis)
                db.execute("UPDATE family SET split_mask=?,rows=?,collision_queued=? WHERE axis=? AND digest=?",
                    (new_mask, old_rows + 1, int(collision_queued or is_cross), axis, digest_blob))
        if source_count % 10000 == 0:
            db.commit()
    try:
        next(ids)
    except StopIteration:
        pass
    else:
        raise AuditError("E_PACK_ROSTER_EXTRA")
    if source_count != scope.get("record_count"):
        raise AuditError("E_SCOPE_RECORD_COUNT")
    manifest_target_tokens = counts.get("assistant_targets")
    manifest_real_tokens = counts.get("real_tokens")
    target_tokens_match = (target_token_rows == source_count
        and type(manifest_target_tokens) is int
        and metadata_target_tokens == manifest_target_tokens)
    serialized_tokens_match = (serialized_token_rows == source_count
        and type(manifest_real_tokens) is int
        and metadata_serialized_tokens == manifest_real_tokens)
    db.commit()
    if db.execute("PRAGMA page_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0] > MAX_SQLITE_BYTES:
        raise AuditError("E_INDEX_BYTE_CAP")
    aggregates["distinct_source_license_use_tuples"] = len(license_rows)
    aggregates["distinct_source_asset_sha256s"] = len(source_assets)
    aggregates["distinct_training_uses"] = len(training_uses)
    manifest_assets = manifest.get("source_asset_sha256s")
    manifest_uses = manifest.get("training_uses")
    manifest_asset_binding = (manifest.get("source_asset_sha256s_complete") is True
        and isinstance(manifest_assets, list) and manifest_assets == sorted(source_assets))
    manifest_use_binding = isinstance(manifest_uses, list) and manifest_uses == sorted(training_uses)
    for source_id, source, revision, license_name, asset_sha, use in sorted(license_rows):
        rights_inventory.write(json.dumps({"scope": f"{stage}/{split}", "source_id": source_id,
            "source": source, "source_revision": revision, "license_annotation": license_name,
            "source_asset_sha256": asset_sha, "training_use": use,
            "rows_in_selected_scope": license_rows[(source_id, source, revision, license_name, asset_sha, use)]},
            sort_keys=True, separators=(",", ":")).encode() + b"\n")
    progress.emit("SCOPE_COMPLETE", scope_number)
    return {"scope": {"stage": stage, "split": split},
            "expected_manifest_sha256": manifest_sha,
            "actual_manifest_sha256": actual_manifest_sha,
            "release_gate_input_identity_sha256": _sha(json.dumps(ident, ensure_ascii=False,
                sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")),
            "pack_records_sha256": entry["sha256"],
            "pack_time_identity": {
                "curation_status_sha256": ident.get("curation_status_sha256"),
                "tokenizer_sha256": manifest.get("tokenizer_sha256"),
                "materializer_sha256": ident.get("materializer_sha256"),
                "reader_sha256": ident.get("reader_sha256"),
                "packing_implementation_sha256": ident.get("packing_implementation_sha256"),
                "release_blocker_registry_sha256": ident.get("release_blocker_registry_sha256"),
            },
            "record_count": source_count,
            "source_metadata_assistant_target_tokens": metadata_target_tokens,
            "pack_manifest_assistant_targets": manifest_target_tokens,
            "assistant_target_token_metadata_rows": target_token_rows,
            "assistant_target_tokens_match_manifest": target_tokens_match,
            "source_metadata_serialized_tokens": metadata_serialized_tokens,
            "pack_manifest_real_tokens": manifest_real_tokens,
            "serialized_token_metadata_rows": serialized_token_rows,
            "serialized_tokens_match_manifest": serialized_tokens_match,
            "source_artifact_count": len(source_entries),
            "source_artifact_roster_sha256": source_roster_digest,
            "source_asset_sha256s_complete": True,
            "source_asset_sha256s": sorted(source_assets),
            "training_uses": sorted(training_uses),
            "manifest_source_asset_binding": manifest_asset_binding,
            "manifest_training_use_binding": manifest_use_binding,
            "aggregates": dict(sorted(aggregates.items())),
            "reason_counts": dict(sorted(reason_counts.items())),
            "source_license_use_tuples_sha256": _sha(json.dumps(sorted(license_rows),
                ensure_ascii=False, separators=(",", ":")).encode())}


def _publisher(plan: dict[str, Any]):
    repo_root = Path(plan["repo_root"])
    sys.path.insert(0, str(repo_root / "sft" / "src"))
    from yuformer_sft.publication import publish_partial_once
    return publish_partial_once


def _hash_new_output(path: Path, cap: int) -> dict[str, Any]:
    """Hash only a newly published local artifact; inputs are never reused here."""
    handle, before = _open_stable(path)
    digest = hashlib.sha256()
    total = 0
    try:
        while True:
            block = handle.read(min(1 << 20, cap + 1 - total))
            if not block:
                break
            total += len(block)
            if total > cap:
                raise AuditError("E_INDEX_BYTE_CAP")
            digest.update(block)
        _verify_stable(path, handle, before)
    finally:
        handle.close()
    return {"path": str(path), "bytes": total, "sha256": digest.hexdigest(),
            "identity_phase": "PUBLISHED_FINAL"}


def run_audit(plan: dict[str, Any], *, execute: bool = False,
              publisher=None) -> dict[str, Any]:
    if plan.get("execution_authorized") is not True or execute is not True:
        raise AuditError("E_EXECUTION_NOT_AUTHORIZED")
    if plan.get("release_authorized") is not False:
        raise AuditError("E_RELEASE_MUST_REMAIN_CLOSED")
    expected = plan.get("curation_status_sha256")
    if not _is_sha(expected):
        raise AuditError("E_PLAN_CURATION_SHA")
    worker_path = Path(plan.get("worker_path", ""))
    _read_bounded(worker_path, cap=1 << 20, expected_sha=plan.get("worker_sha256"))
    _preflight_limits(plan)
    _preflight_code_pins(plan)
    curation_path = Path(plan["curation_status_path"])
    raw_status, _ = _read_bounded(curation_path, cap=MAX_STATUS_BYTES, expected_sha=expected)
    status = strict_json(raw_status, cap=MAX_STATUS_BYTES)
    if status.get("status") != "CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE":
        raise AuditError("E_CURATION_STATUS")
    status_pins = status.get("source_pins")
    if not isinstance(status_pins, dict):
        raise AuditError("E_CURATION_SOURCE_PINS")
    for key in ("curation", "question_reservation"):
        pin = plan["repo_source_pins"][key]
        if status_pins.get(pin["path"]) != pin["sha256"]:
            raise AuditError("E_CURATION_IMPLEMENTATION_BINDING")
    scopes = plan.get("scopes")
    if not isinstance(scopes, list):
        raise AuditError("E_SIX_SCOPE_PLAN_REQUIRED")
    _preflight_prior_identity(plan, scopes)
    _preflight_source_files(plan, status)
    _preflight_pack_manifests(scopes, curation_status_sha256=expected,
                              tokenizer_sha256=status.get("tokenizer_sha256"))
    task_body, normalize_question = _load_task_body_function(plan)
    validate_record = _load_validate_record(plan)
    candidate_root = Path(plan.get("candidate_root", "")).resolve(strict=True)
    output_root = Path(plan["output_dir"])
    if (output_root == candidate_root
            or not output_root.resolve(strict=False).is_relative_to(candidate_root)):
        raise AuditError("E_OUTPUT_OUTSIDE_CANDIDATE_ROOT")
    if output_root.exists() or output_root.is_symlink():
        raise AuditError("E_OUTPUT_ROOT_EXISTS")
    output_root.mkdir(parents=True, mode=0o700)
    output_root.chmod(0o700)
    publish = publisher or _publisher(plan)
    counters = {"source_bytes": 0, "source_rows": 0, "roster_bytes": 0,
                "roster_rows": 0, "family_keys_indexed": 0}
    queue = _output_writer(output_root / "private_review_queue.jsonl", MAX_QUEUE_BYTES)
    rights_inventory = _output_writer(output_root / "source_use_rights_inventory.jsonl",
                                      MAX_RIGHTS_INVENTORY_BYTES)
    progress_writer = _output_writer(output_root / "audit_progress.jsonl", MAX_PROGRESS_BYTES)
    progress = ProgressJournal(progress_writer, counters)
    index_partial = output_root / "family_hash_index.sqlite.partial"
    db = _ensure_index(index_partial, MAX_SQLITE_BYTES)
    summaries = []
    started = time.monotonic()
    try:
        progress.emit("PREFLIGHT_COMPLETE")
        for scope_ordinal, scope in enumerate(scopes, start=1):
            manifest_path = Path(scope["manifest_path"])
            summaries.append(audit_scope(plan=plan, scope=scope, status=status,
                curation_root=curation_path.parent, manifest_path=manifest_path,
                manifest_sha=scope["manifest_sha256"], output_root=output_root,
                queue=queue, rights_inventory=rights_inventory, db=db,
                counters=counters, publisher=publish, task_body=task_body,
                normalize_question=normalize_question, validate_record=validate_record,
                progress=progress,
                scope_number=scope_ordinal))
        db.commit()
        quick = db.execute("PRAGMA quick_check").fetchone()
        if not quick or quick[0] != "ok":
            raise AuditError("E_INDEX_QUICK_CHECK")
        db.close()
        index_path = output_root / "family_hash_index.sqlite"
        index_method = publish(index_partial, index_path)
        index_art = _hash_new_output(index_path, MAX_SQLITE_BYTES)
        index_art["method"] = index_method
        queue_art = _publish(queue, output_root / "private_review_queue.jsonl", publish)
        rights_art = _publish(rights_inventory,
                              output_root / "source_use_rights_inventory.jsonl", publish)
        progress.emit("CORE_ARTIFACTS_PUBLISHED")
        progress_art = _publish(progress_writer,
                                output_root / "audit_progress.jsonl", publish)
        aggregate = {
            "schema_version": "yuformer-v5-selected-scope-audit-v1",
            "status": "DRAFT_REVIEW_ONLY_NOT_RELEASE",
            "execution_authorized": True,
            "release_authorized": False,
            "source_status_sha256": expected,
            "plan_sha256": plan.get("_loaded_plan_sha256"),
            "method_source_pins": {key: dict(plan["repo_source_pins"][key])
                                    for key in sorted(plan["repo_source_pins"])},
            "prompt_group_method": {
                "source_path": plan["repo_source_pins"]["governance"]["path"],
                "source_sha256": plan["repo_source_pins"]["governance"]["sha256"],
                "formula": "stable_hash(NFKC+whitespace-normalized first user content)",
                "historical_governance_source_pin_present_in_curation_status": False,
                "historical_governance_source_sha256": None,
            },
            "source_bytes_read": counters["source_bytes"],
            "source_rows_read": counters["source_rows"],
            "pack_roster_bytes_read": counters["roster_bytes"],
            "pack_roster_lines_read": counters["roster_rows"],
            "scopes": summaries,
            "cross_split_index": {"path": str(index_path), "bytes": index_art["bytes"],
                                  "sha256": index_art["sha256"], "new_local_hash_only_index": True},
            "private_review_queue": queue_art,
            "private_source_use_rights_inventory": rights_art,
            "progress": progress_art,
            "gates": {name: "OPEN_NOT_ISSUED" for name in
                      ("review", "quarantine", "teacher", "history_supervision",
                       "split_contamination", "use_rights")},
            "limitations": [
                "No content, tool execution, verifier execution, or label arrays were read or emitted.",
                "Math integer comparison and Python syntax checks are not semantic answer verification.",
                "Prompt-group recomputation follows the separately pinned current governance implementation; curation status does not directly bind governance.py, so this does not prove historical producer-version identity.",
                "Teacher truth, loss-mask policy, source-specific license terms, and allowed-use decisions remain unresolved.",
                "Curation benchmark/reservation fields are independently structurally checked here, not proof of semantic cleanliness.",
                "Cross-split family hash matches are exact signals; no fuzzy semantic contamination claim is made.",
                "This output does not update manifests, blocker registry, release receipts, or training eligibility.",
            ],
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        aggregate_bytes = json.dumps(aggregate, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        if len(aggregate_bytes) > MAX_SUMMARY_BYTES:
            raise AuditError("E_AGGREGATE_BYTE_CAP")
        aggregate_part = _output_writer(output_root / "audit_aggregate.json", MAX_SUMMARY_BYTES)
        aggregate_part.write(aggregate_bytes)
        aggregate_art = _publish(aggregate_part, output_root / "audit_aggregate.json", publish)
        receipt = {"schema_version": "yuformer-v5-selected-scope-audit-receipt-v1",
                   "status": "DRAFT_REVIEW_ONLY_NOT_RELEASE", "plan_id": plan.get("plan_id"),
                   "worker_sha256": plan.get("worker_sha256"),
                   "aggregate": aggregate_art,
                   "rights_inventory": rights_art,
                   "progress": progress_art,
                   "output_bytes": (index_art["bytes"] + queue_art["bytes"]
                                    + rights_art["bytes"] + progress_art["bytes"]
                                    + aggregate_art["bytes"]),
                   "formal_training_release": False, "gates_issued": False}
        receipt_bytes = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        receipt_part = _output_writer(output_root / "audit_receipt.json", MAX_SUMMARY_BYTES)
        receipt_part.write(receipt_bytes)
        receipt_art = _publish(receipt_part, output_root / "audit_receipt.json", publish)
        return {"status": receipt["status"], "receipt": receipt_art,
                "aggregate": aggregate_art, "release": False}
    except BaseException:
        if not db is None:
            try:
                db.close()
            except BaseException:
                pass
        try:
            queue.close_durable()
        except BaseException:
            pass
        try:
            rights_inventory.close_durable()
        except BaseException:
            pass
        try:
            progress_writer.close_durable()
        except BaseException:
            pass
        raise


def load_plan(path: Path) -> dict[str, Any]:
    raw, digest = _read_bounded(path, cap=MAX_STATUS_BYTES)
    plan = strict_json(raw, cap=MAX_STATUS_BYTES)
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise AuditError("E_PLAN_SCHEMA")
    plan["_loaded_plan_sha256"] = digest
    return plan


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--execute", action="store_true",
                        help="must be explicit and paired with an authorized one-time plan")
    args = parser.parse_args(argv)
    try:
        plan = load_plan(args.plan)
        result = run_audit(plan, execute=args.execute)
    except AuditError as exc:
        print(json.dumps({"status": "FAIL", "error_code": exc.code}, sort_keys=True), file=sys.stderr)
        return 1
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error_type": type(exc).__name__}, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

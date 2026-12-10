#!/usr/bin/env python3
"""Bounded full-pack accounting audit; not a quality or training release gate."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import sys
from typing import Any

import numpy as np

MAX_MANIFEST_BYTES = 1 << 20
MAX_PLAN_BYTES = 1 << 20
MAX_EVIDENCE_BYTES = 2 << 20
MAX_JSONL_LINE_BYTES = 8 << 20
CHUNK_BYTES = 1 << 20
PACK_BATCH = 16
MAX_AUX_ARRAY_BYTES = 64 << 20
MAX_INPUT_BYTES = 24_400_000_000
MAX_ID_INDEX_BYTES = 512 << 20
MAX_RECEIPT_BYTES = 1 << 20
MAX_FAILURE_DIAGNOSTIC_BYTES = 64 << 10
MAX_FAILURE_FILE_RECEIPTS = 128
SAFE_FAILURE_KEYS = frozenset({"assistant_targets", "real_tokens", "real_packs",
    "padding_packs", "records", "files", "audit_files", "offsets", "boundaries",
    "tokens", "targets", "path", "bytes", "sha256", "pack_records.jsonl",
    "overlength.jsonl", "assistant_target_mix_windows.jsonl"})
MAX_TOTAL_OUTPUT_BYTES = 2 << 30
IGNORE_INDEX = -100
HEX = frozenset("0123456789abcdef")
EXPECTED_SCOPES = ("8k/train", "8k/validation", "8k/test",
                   "32k/train", "32k/validation", "32k/test")


class AuditFailure(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def require(condition: bool, code: str) -> None:
    if not condition:
        raise AuditFailure(code)


def _strict_json(raw: bytes, cap: int) -> Any:
    require(len(raw) <= cap, "E_JSON_BYTES")
    try:
        text = raw.decode("utf-8", "strict")
        return json.loads(text, object_pairs_hook=_unique_pairs,
                          parse_constant=lambda _x: (_ for _ in ()).throw(AuditFailure("E_JSON_NONFINITE")),
                          parse_float=_finite_float)
    except AuditFailure:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise AuditFailure("E_JSON_INVALID") from None


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise AuditFailure("E_JSON_DUPLICATE_KEY")
        out[key] = value
    return out


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise AuditFailure("E_JSON_NONFINITE")
    return value


def _identity(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
            stat.S_IMODE(st.st_mode), st.st_nlink)


def _safe_open(path: Path, expected_bytes: int):
    before_path = path.lstat()
    require(stat.S_ISREG(before_path.st_mode) and not stat.S_ISLNK(before_path.st_mode), "E_NOT_REGULAR")
    require(before_path.st_nlink == 1, "E_HARDLINK_INPUT")
    require(before_path.st_size == expected_bytes, "E_INPUT_STAT_BYTES")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    try:
        before_fd = os.fstat(fd)
        require(stat.S_ISREG(before_fd.st_mode) and _identity(before_fd) == _identity(before_path), "E_INPUT_OPEN_IDENTITY")
        return os.fdopen(fd, "rb", buffering=0), before_fd
    except BaseException:
        os.close(fd)
        raise


def _verify_after(path: Path, handle, before: os.stat_result) -> dict[str, Any]:
    after_fd = os.fstat(handle.fileno())
    after_path = path.lstat()
    require(stat.S_ISREG(after_path.st_mode) and not stat.S_ISLNK(after_path.st_mode), "E_INPUT_REPLACED")
    require(_identity(after_fd) == _identity(before) == _identity(after_path), "E_INPUT_CHANGED_DURING_READ")
    return {"device": before.st_dev, "inode": before.st_ino, "bytes": before.st_size,
            "mode": stat.S_IMODE(before.st_mode), "nlink": before.st_nlink,
            "mtime_ns": before.st_mtime_ns, "ctime_ns": before.st_ctime_ns}


class ReadBudget:
    def __init__(self, cap: int):
        self.cap = cap
        self.bytes = 0
        self.files: list[dict[str, Any]] = []

    def add(self, n: int) -> None:
        require(type(n) is int and n >= 0, "E_READ_COUNTER")
        self.bytes += n
        require(self.bytes <= self.cap, "E_TOTAL_INPUT_BUDGET")


def _read_small(path: Path, expected_bytes: int, expected_sha: str,
                cap: int, budget: ReadBudget | None = None):
    require(type(expected_bytes) is int and 0 <= expected_bytes <= cap, "E_SMALL_FILE_CAP")
    require(type(expected_sha) is str and len(expected_sha) == 64
            and all(c in HEX for c in expected_sha), "E_SMALL_SHA_SHAPE")
    require(expected_bytes <= cap, "E_SMALL_FILE_CAP")
    handle, before = _safe_open(path, expected_bytes)
    digest = hashlib.sha256()
    blocks = []
    total = 0
    try:
        while total < expected_bytes:
            block = handle.read(min(CHUNK_BYTES, expected_bytes - total))
            require(bool(block), "E_EARLY_EOF")
            total += len(block)
            digest.update(block)
            blocks.append(block)
            if budget is not None:
                budget.add(len(block))
        require(handle.read(1) == b"", "E_TRAILING_BYTES")
        identity = _verify_after(path, handle, before)
    finally:
        handle.close()
    sha = digest.hexdigest()
    require(total == expected_bytes and sha == expected_sha, "E_FILE_SHA")
    return b"".join(blocks), {"path": str(path), "bytes": total, "sha256": sha,
                              "stat_before_after": identity}


def _read_aux_array(path: Path, entry: dict[str, Any], budget: ReadBudget):
    expected_bytes, expected_sha = entry.get("bytes"), entry.get("sha256")
    require(type(expected_bytes) is int and 0 <= expected_bytes <= MAX_AUX_ARRAY_BYTES, "E_AUX_ARRAY_CAP")
    require(type(expected_sha) is str and len(expected_sha) == 64 and all(c in HEX for c in expected_sha), "E_AUX_SHA_SHAPE")
    handle, before = _safe_open(path, expected_bytes)
    digest = hashlib.sha256()
    data = bytearray()
    total = 0
    try:
        while total < expected_bytes:
            block = handle.read(min(CHUNK_BYTES, expected_bytes - total))
            require(bool(block), "E_EARLY_EOF")
            total += len(block)
            budget.add(len(block))
            digest.update(block)
            data.extend(block)
        identity = _verify_after(path, handle, before)
    finally:
        handle.close()
    sha = digest.hexdigest()
    require(total == expected_bytes and sha == expected_sha, "E_FILE_SHA")
    budget.files.append({"path": str(path), "bytes": total, "sha256": sha,
                         "stat_before_after": identity, "passes": 1})
    return bytes(data)


def _read_jsonl(path: Path, entry: dict[str, Any], budget: ReadBudget, on_row,
                *, label: str):
    expected_bytes, expected_sha = entry.get("bytes"), entry.get("sha256")
    require(type(expected_bytes) is int and expected_bytes >= 0, "E_JSONL_EXPECTED_BYTES")
    require(type(expected_sha) is str and len(expected_sha) == 64 and all(c in HEX for c in expected_sha), "E_JSONL_SHA_SHAPE")
    handle, before = _safe_open(path, expected_bytes)
    try:
        reader = io.BufferedReader(handle, buffer_size=CHUNK_BYTES)
    except BaseException:
        handle.close()
        raise
    digest = hashlib.sha256()
    total = rows = 0
    try:
        while True:
            raw = reader.readline(MAX_JSONL_LINE_BYTES + 1)
            if not raw:
                break
            require(len(raw) <= MAX_JSONL_LINE_BYTES, "E_JSONL_LINE_CAP")
            total += len(raw)
            require(total <= expected_bytes, "E_JSONL_BYTE_CAP")
            budget.add(len(raw))
            digest.update(raw)
            value = _strict_json(raw, MAX_JSONL_LINE_BYTES)
            rows += 1
            on_row(value, rows)
        identity = _verify_after(path, reader, before)
    finally:
        reader.close()
    sha = digest.hexdigest()
    require(total == expected_bytes and sha == expected_sha, "E_JSONL_IDENTITY")
    budget.files.append({"path": str(path), "bytes": total, "sha256": sha,
                         "rows": rows, "stat_before_after": identity,
                         "passes": 1, "kind": label})
    return rows


_AUX_FILENAMES = frozenset({"pack_records.jsonl", "overlength.jsonl",
    "sample_ids.sqlite", "assistant_target_mix_windows.jsonl"})


def _normalize_aux_entries(manifest: dict[str, Any], *, require_complete: bool = True) -> dict[str, Any]:
    """Return a shallow manifest copy with canonical in-memory aux paths.

    The packed manifest schema records auxiliary files by basename in the
    audit_files map; unlike array files, these entries normally contain only
    bytes and sha256. An optional path is accepted solely when it repeats the
    exact canonical basename. The source manifest bytes are never rewritten.
    """
    require(type(manifest) is dict, "E_AUDIT_FILE_SET")
    audits = manifest.get("audit_files")
    require(type(audits) is dict, "E_AUDIT_FILE_SET")
    require((set(audits) == _AUX_FILENAMES if require_complete
             else set(audits) <= _AUX_FILENAMES), "E_AUDIT_FILE_SET")
    normalized: dict[str, Any] = {}
    for filename, entry in audits.items():
        require(type(entry) is dict and set(entry) in (
            {"bytes", "sha256"}, {"bytes", "sha256", "path"}), "E_AUDIT_ENTRY_SHAPE")
        require(type(entry.get("bytes")) is int and entry["bytes"] >= 0
                and type(entry.get("sha256")) is str and len(entry["sha256"]) == 64
                and all(c in HEX for c in entry["sha256"]), "E_AUDIT_ENTRY_SHAPE")
        if "path" in entry:
            require(type(entry["path"]) is str and entry["path"] == filename,
                    "E_AUDIT_PATH_NOT_CANONICAL")
        normalized[filename] = {"path": filename, "bytes": entry["bytes"],
                                "sha256": entry["sha256"]}
    result = dict(manifest)
    result["audit_files"] = normalized
    return result


def _manifest_scope(manifest: dict[str, Any], expected: dict[str, Any]) -> None:
    require(manifest.get("schema_version") == "yuformer-sft-packs-v1", "E_MANIFEST_SCHEMA")
    require(manifest.get("status") == "PACKED_CANDIDATE_NOT_TRAINING_RELEASE", "E_PACK_NOT_CANDIDATE")
    require(manifest.get("shift") == "reader_once_S_plus_1", "E_PACK_SHIFT")
    require(manifest.get("split") == expected["split"], "E_PACK_SPLIT")
    require(type(manifest.get("seq_len")) is int and manifest["seq_len"] in (8192, 32768), "E_SEQ_LEN")
    require(manifest.get("stored_width") == manifest["seq_len"] + 1, "E_PACK_WIDTH")
    require(type(manifest.get("num_packs")) is int and manifest["num_packs"] > 0, "E_PACK_COUNT")
    require(type(manifest.get("max_token_id")) is int and 0 < manifest["max_token_id"] <= 0xFFFFFFFF,
            "E_MAX_TOKEN_ID_SHAPE")
    require(type(manifest.get("padding_id")) is int and 0 <= manifest["padding_id"] <= manifest["max_token_id"],
            "E_PADDING_ID_SHAPE")
    require(manifest.get("tokenizer_sha256") == expected["tokenizer_sha256"], "E_TOKENIZER_SHA")
    require(manifest.get("counts", {}).get("records") == expected["record_count"], "E_RECORD_COUNT_EXPECTED")
    require(manifest.get("counts", {}).get("overlength_records") == 0, "E_OVERLENGTH_NONZERO")
    files = manifest.get("files")
    require(type(files) is dict and set(files) == {"tokens", "targets", "offsets", "boundaries"}, "E_ARRAY_FILE_SET")
    for entry in files.values():
        require(type(entry) is dict and type(entry.get("path")) is str
                and type(entry.get("bytes")) is int and entry["bytes"] >= 0
                and type(entry.get("sha256")) is str and len(entry["sha256"]) == 64
                and all(c in HEX for c in entry["sha256"]), "E_ARRAY_ENTRY_SHAPE")
    require(files["tokens"].get("path") == "tokens.u32" and files["targets"].get("path") == "targets.i32", "E_ARRAY_NAMES")
    require(files["offsets"].get("path") == "offsets.u64" and files["boundaries"].get("path") == "boundaries.u32", "E_ARRAY_NAMES")
    manifest["audit_files"] = _normalize_aux_entries(manifest)["audit_files"]
    counts = manifest.get("counts")
    require(type(counts) is dict and set(counts) == {"records", "real_packs", "padding_packs",
            "real_tokens", "assistant_targets", "overlength_records"}
            and all(type(v) is int and v >= 0 for v in counts.values()), "E_MANIFEST_COUNTS")
    require(manifest["num_packs"] == counts["real_packs"] + counts["padding_packs"], "E_PACK_COUNT_PARTITION")
    require(files["tokens"]["bytes"] == manifest["num_packs"] * manifest["stored_width"] * 4, "E_TOKENS_GEOMETRY")
    require(files["targets"]["bytes"] == files["tokens"]["bytes"], "E_TARGETS_GEOMETRY")
    require(files["offsets"]["bytes"] == (manifest["num_packs"] + 1) * 8, "E_OFFSETS_GEOMETRY")
    require(files["boundaries"]["bytes"] % 4 == 0, "E_BOUNDARIES_GEOMETRY")


def _bind_manifest_inventory(manifest: dict[str, Any], inv: dict[str, Any]) -> None:
    manifest = _normalize_aux_entries(manifest)
    require(type(inv) is dict and type(inv.get("scope")) is str, "E_INVENTORY_ROW")
    expected_arrays = {row.get("kind"): row for row in inv.get("binary_files", [])}
    require(set(expected_arrays) == {"tokens", "targets", "offsets", "boundaries"},
            "E_INVENTORY_ARRAY_SET")
    expected_aux = {row.get("kind"): row for row in inv.get("audit_files", [])}
    require(set(expected_aux) == {"pack_records.jsonl", "overlength.jsonl",
            "assistant_target_mix_windows.jsonl"}, "E_INVENTORY_AUDIT_SET")
    for kind, entry in manifest["files"].items():
        recorded = expected_arrays[kind]
        require(entry["path"] == Path(recorded["path"]).name
                and entry["bytes"] == recorded["bytes"]
                and entry["sha256"] == recorded["sha256"]
                and recorded.get("read_passes") == 1, "E_INVENTORY_ARRAY_BINDING")
    for filename, entry in manifest["audit_files"].items():
        if filename == "sample_ids.sqlite":
            excluded = inv.get("excluded_existing_sample_ids_sqlite")
            require(type(excluded) is dict and entry["bytes"] == excluded["bytes"]
                    and entry["sha256"] == excluded["sha256"], "E_OLD_SQLITE_EXCLUSION_BINDING")
            continue
        recorded = expected_aux[filename]
        require(entry["path"] == filename and entry["bytes"] == recorded["bytes"]
                and entry["sha256"] == recorded["sha256"], "E_INVENTORY_AUDIT_BINDING")
    require(inv.get("scope_counts") == manifest["counts"], "E_INVENTORY_COUNT_BINDING")
    require(inv.get("num_packs") == manifest["num_packs"]
            and inv.get("seq_len") == manifest["seq_len"]
            and inv.get("stored_width") == manifest["stored_width"]
            and inv.get("max_token_id") == manifest["max_token_id"]
            and inv.get("padding_id") == manifest["padding_id"], "E_INVENTORY_GEOMETRY_BINDING")


def _add_scope_report_binding(prior_aggregate: dict[str, Any], scope: str,
                              manifest_sha: str, pack_sha: str,
                              record_count: int) -> None:
    matches = [row for row in prior_aggregate.get("scopes", [])
               if row.get("scope") == {"stage": scope.split("/")[0], "split": scope.split("/")[1]}]
    require(len(matches) == 1, "E_PRIOR_AUDIT_SCOPE")
    row = matches[0]
    require(row.get("actual_manifest_sha256") == manifest_sha
            and row.get("expected_manifest_sha256") == manifest_sha, "E_PRIOR_MANIFEST_BINDING")
    require(row.get("pack_records_sha256") == pack_sha and row.get("record_count") == record_count,
            "E_PRIOR_ROSTER_BINDING")
    require(row.get("assistant_target_tokens_match_manifest") is True
            and row.get("serialized_tokens_match_manifest") is True, "E_PRIOR_TOKEN_METADATA")
    require(row.get("manifest_source_asset_binding") is False
            and row.get("manifest_training_use_binding") is False, "E_PRIOR_OPEN_BINDINGS")


def _validate_token_chunk(tokens: np.ndarray, targets: np.ndarray, manifest: dict[str, Any],
                          boundaries: np.ndarray, offsets: np.ndarray,
                          first_pack: int, counts: Counter,
                          pack_record_counts: list[int] | None = None) -> int:
    width = manifest["stored_width"]
    require(tokens.ndim == 2 and targets.shape == tokens.shape and tokens.shape[1] == width, "E_CHUNK_SHAPE")
    valid = targets != IGNORE_INDEX
    max_seen = int(tokens.max()) if tokens.size else 0
    require(max_seen <= manifest["max_token_id"], "E_TOKEN_VOCAB")
    require(not np.any((targets < 0) & (targets != IGNORE_INDEX)), "E_TARGET_SENTINEL")
    if np.any(valid):
        require(not np.any(targets[valid] != tokens[valid]), "E_TARGET_TOKEN_MISMATCH")
        require(not np.any(targets[valid] > manifest["max_token_id"]), "E_TARGET_VOCAB")
    counts["assistant_targets"] += int(np.count_nonzero(valid[:, 1:]))
    for local in range(tokens.shape[0]):
        pack_index = first_pack + local
        start = int(offsets[pack_index])
        stop = int(offsets[pack_index + 1])
        bounds = boundaries[start:stop]
        require(len(bounds) >= 2 and int(bounds[0]) == 0 and int(bounds[-1]) == width,
                "E_BOUNDARY_ENDPOINT")
        require(np.all(bounds[1:] > bounds[:-1]), "E_BOUNDARY_ORDER")
        row_targets = targets[local]
        row_tokens = tokens[local]
        require(not np.any(row_targets[bounds[:-1]] != IGNORE_INDEX), "E_CROSS_SEGMENT_TARGET")
        positions = np.flatnonzero(valid[local])
        if len(positions):
            end = int(positions[-1]) + 1
            require(int(row_tokens[end - 1]) == manifest["padding_id"], "E_REAL_PACK_TERMINAL_EOS")
            require(not np.any(row_tokens[end:] != manifest["padding_id"]), "E_REAL_PACK_PADDING")
            require(not np.any(row_targets[end:] != IGNORE_INDEX), "E_TARGET_IN_PADDING")
            require(bool(np.any(bounds == end)), "E_REAL_END_BOUNDARY")
            counts["real_tokens"] += end
            counts["real_packs"] += 1
            record_count = len(bounds) - 1 - int(end < width)
            counts["records"] += record_count
            if pack_record_counts is not None:
                pack_record_counts.append(record_count)
        else:
            require(not np.any(row_tokens != manifest["padding_id"]), "E_PADDING_TOKEN_ID")
            require(len(bounds) == 2 and int(bounds[0]) == 0 and int(bounds[1]) == width,
                    "E_PADDING_GEOMETRY")
            counts["padding_packs"] += 1
            if pack_record_counts is not None:
                pack_record_counts.append(0)
    return max_seen


def _audit_arrays(scope: str, directory: Path, manifest: dict[str, Any],
                  budget: ReadBudget) -> dict[str, Any]:
    width, packs = manifest["stored_width"], manifest["num_packs"]
    files = manifest["files"]
    offsets_raw = _read_aux_array(directory / files["offsets"]["path"], files["offsets"], budget)
    boundaries_raw = _read_aux_array(directory / files["boundaries"]["path"], files["boundaries"], budget)
    offsets = np.frombuffer(offsets_raw, dtype="<u8")
    boundaries = np.frombuffer(boundaries_raw, dtype="<u4")
    require(len(offsets) == packs + 1 and int(offsets[0]) == 0
            and int(offsets[-1]) == len(boundaries), "E_OFFSET_ENDPOINT")
    require(not np.any(offsets[1:] <= offsets[:-1]), "E_OFFSET_ORDER")
    counts = Counter()
    maximum = 0
    pack_record_counts: list[int] = []
    paths = {}
    token_entry, target_entry = files["tokens"], files["targets"]
    tokens_path, targets_path = directory / token_entry["path"], directory / target_entry["path"]
    tokens_handle = targets_handle = None
    try:
        token_raw_handle, tokens_before = _safe_open(tokens_path, token_entry["bytes"])
        try:
            tokens_handle = io.BufferedReader(token_raw_handle, buffer_size=CHUNK_BYTES)
        except BaseException:
            token_raw_handle.close()
            raise
        target_raw_handle, targets_before = _safe_open(targets_path, target_entry["bytes"])
        try:
            targets_handle = io.BufferedReader(target_raw_handle, buffer_size=CHUNK_BYTES)
        except BaseException:
            target_raw_handle.close()
            raise
        tokens_digest, targets_digest = hashlib.sha256(), hashlib.sha256()
        positions_left = packs * width
        for first_pack in range(0, packs, PACK_BATCH):
            batch = min(PACK_BATCH, packs - first_pack)
            block_bytes = batch * width * 4
            token_raw = tokens_handle.read(block_bytes)
            target_raw = targets_handle.read(block_bytes)
            require(len(token_raw) == block_bytes and len(target_raw) == block_bytes,
                    "E_ARRAY_EARLY_EOF")
            budget.add(len(token_raw) + len(target_raw))
            tokens_digest.update(token_raw)
            targets_digest.update(target_raw)
            tokens = np.frombuffer(token_raw, dtype="<u4").reshape(batch, width)
            targets = np.frombuffer(target_raw, dtype="<i4").reshape(batch, width)
            maximum = max(maximum, _validate_token_chunk(tokens, targets, manifest,
                boundaries, offsets, first_pack, counts, pack_record_counts))
            positions_left -= batch * width
        require(positions_left == 0, "E_ARRAY_POSITION_COUNT")
        require(tokens_handle.read(1) == b"" and targets_handle.read(1) == b"",
                "E_ARRAY_TRAILING_BYTES")
        tokens_identity = _verify_after(tokens_path, tokens_handle, tokens_before)
        targets_identity = _verify_after(targets_path, targets_handle, targets_before)
    finally:
        if targets_handle is not None:
            targets_handle.close()
        if tokens_handle is not None:
            tokens_handle.close()
    tokens_digest_sha = tokens_digest.hexdigest()
    targets_digest_sha = targets_digest.hexdigest()
    require(tokens_digest_sha == token_entry["sha256"], "E_TOKENS_SHA")
    require(targets_digest_sha == target_entry["sha256"], "E_TARGETS_SHA")
    require(maximum == manifest["max_token_id"], "E_MAX_TOKEN_ID")
    for key, identity, digest in (("tokens", tokens_identity, tokens_digest_sha),
                                  ("targets", targets_identity, targets_digest_sha)):
        paths[key] = {"path": str(directory / files[key]["path"]), "bytes": files[key]["bytes"],
                      "sha256": digest, "stat_before_after": identity, "passes": 1}
        budget.files.append(paths[key])
    count_keys = ("assistant_targets", "real_tokens", "real_packs", "padding_packs", "records")
    normalized_counts = {key: counts.get(key, 0) for key in count_keys}
    require(all(type(value) is int and value >= 0 for value in normalized_counts.values()),
            "E_PACKED_COUNT_EXPORT")
    return {"counts": normalized_counts, "max_token_id_observed": maximum,
            "binary_files": paths,
            "per_pack_record_counts": pack_record_counts,
            "offsets_bytes": files["offsets"]["bytes"],
            "boundaries_bytes": files["boundaries"]["bytes"],
            "offset_and_boundary_passes": 1}


def _audit_roster(scope_index: int, scope: str, directory: Path,
                  manifest: dict[str, Any], budget: ReadBudget,
                  db: sqlite3.Connection,
                  per_pack_record_counts: list[int] | None = None) -> dict[str, Any]:
    manifest = _normalize_aux_entries(manifest, require_complete=False)
    entry = manifest["audit_files"]["pack_records.jsonl"]
    counts = manifest["counts"]
    real_packs = counts["real_packs"]
    seen_rows = 0
    seen_ids = 0
    def on_row(row, ordinal):
        nonlocal seen_rows, seen_ids
        require(type(row) is dict and set(row) == {"pack", "sample_ids", "padding_only"}, "E_ROSTER_ROW_SHAPE")
        require(type(row["pack"]) is int and row["pack"] == ordinal - 1, "E_ROSTER_PACK_ORDER")
        require(type(row["padding_only"]) is bool and row["padding_only"] == (ordinal - 1 >= real_packs), "E_ROSTER_PADDING_FLAG")
        ids = row["sample_ids"]
        require(type(ids) is list, "E_ROSTER_IDS_SHAPE")
        if per_pack_record_counts is not None:
            require(len(per_pack_record_counts) == manifest["num_packs"]
                    and len(ids) == per_pack_record_counts[ordinal - 1], "E_ROSTER_PER_PACK_COUNT")
        require(bool(ids) == (not row["padding_only"]), "E_ROSTER_PADDING_MEMBERSHIP")
        for identity in ids:
            require(type(identity) is str and len(identity) == 64 and all(c in HEX for c in identity), "E_ROSTER_ID_SHAPE")
            raw_id = bytes.fromhex(identity)
            try:
                db.execute("INSERT INTO ids(scope,id) VALUES(?,?)", (scope_index, raw_id))
            except sqlite3.IntegrityError:
                raise AuditFailure("E_DUPLICATE_ID_WITHIN_SCOPE") from None
            seen_ids += 1
            if seen_ids % 10000 == 0:
                db.commit()
                _check_db_cap(db)
        seen_rows += 1
    rows = _read_jsonl(directory / "pack_records.jsonl", entry, budget, on_row,
                       label="pack_records")
    require(rows == manifest["num_packs"] and seen_rows == manifest["num_packs"], "E_ROSTER_PACK_COUNT")
    require(seen_ids == counts["records"], "E_ROSTER_RECORD_COUNT")
    require(seen_ids == manifest["counts"]["records"], "E_ROSTER_LABEL_COUNT")
    db.commit()
    _check_db_cap(db)
    return {"pack_records_bytes": entry["bytes"], "pack_records_sha256": entry["sha256"],
            "pack_rows": rows, "sample_ids": seen_ids,
            "scope_uniqueness": "checked_with_fresh_private_index"}


def _check_db_cap(db: sqlite3.Connection) -> int:
    page_size = db.execute("PRAGMA page_size").fetchone()[0]
    page_count = db.execute("PRAGMA page_count").fetchone()[0]
    size = page_size * page_count
    require(size <= MAX_ID_INDEX_BYTES, "E_ID_INDEX_CAP")
    return size


def _audit_mixture(scope: str, directory: Path, manifest: dict[str, Any],
                   budget: ReadBudget, observed_counts: dict[str, int]) -> dict[str, Any]:
    manifest = _normalize_aux_entries(manifest, require_complete=False)
    entry = manifest["audit_files"]["assistant_target_mix_windows.jsonl"]
    window_size = manifest["source_mix_window_assistant_targets"]
    sums: Counter = Counter()
    window_count = 0
    previous_partial = False
    def on_row(row, ordinal):
        nonlocal window_count, previous_partial
        require(type(row) is dict and set(row) == {"window", "assistant_targets", "source_targets", "partial"}, "E_MIX_ROW_SHAPE")
        require(type(row["window"]) is int and row["window"] == ordinal - 1, "E_MIX_WINDOW_ORDER")
        n, source_targets = row["assistant_targets"], row["source_targets"]
        require(type(n) is int and n > 0 and type(source_targets) is dict, "E_MIX_COUNT_SHAPE")
        require(all(type(k) is str and type(v) is int and v > 0 for k, v in source_targets.items()), "E_MIX_SOURCE_COUNTS")
        require(sum(source_targets.values()) == n, "E_MIX_WINDOW_SUM")
        require(type(row["partial"]) is bool and row["partial"] == (n < window_size), "E_MIX_PARTIAL_FLAG")
        require(not previous_partial, "E_MIX_AFTER_PARTIAL")
        previous_partial = row["partial"]
        sums.update(source_targets)
        window_count += 1
    rows = _read_jsonl(directory / "assistant_target_mix_windows.jsonl", entry,
                       budget, on_row, label="assistant_target_mix_windows")
    require(rows == manifest["source_mix_windows"] == window_count, "E_MIX_WINDOW_COUNT")
    require(dict(sums) == manifest["source_assistant_targets"], "E_MIX_MANIFEST_TOTALS")
    require(sum(sums.values()) == observed_counts["assistant_targets"], "E_MIX_LABEL_TOTALS")
    require(sum(manifest["source_serialized_tokens"].values()) == observed_counts["real_tokens"], "E_MIX_SERIALIZED_TOTALS")
    return {"window_count": rows, "source_assistant_targets": dict(sums),
            "note": "Arithmetic is checked against labels and manifest; source attribution originates in packer metadata and is not independently mapped to per-token labels."}


def _load_publisher(plan: dict[str, Any]):
    path = Path(plan["publication_helper_path"])
    raw, evidence = _read_small(path, plan["publication_helper_bytes"],
                                plan["publication_helper_sha256"], 1 << 20)
    spec = importlib.util.spec_from_file_location("v5_stream_pack_publication", path)
    require(spec is not None and spec.loader is not None, "E_PUBLISHER_IMPORT_SPEC")
    module = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    publish = getattr(module, "publish_partial_once", None)
    require(callable(publish), "E_PUBLISHER_API")
    return publish, evidence


def _verify_code_pins(plan: dict[str, Any]) -> dict[str, Any]:
    worker = Path(plan["worker_source_path"])
    tests = Path(plan["test_source_path"])
    require(Path(__file__).resolve() == worker.resolve(strict=True), "E_WORKER_PATH_PIN")
    _, worker_evidence = _read_small(worker, plan["worker_source_bytes"],
        plan["worker_source_sha256"], MAX_PLAN_BYTES)
    _, test_evidence = _read_small(tests, plan["test_source_bytes"],
        plan["test_source_sha256"], MAX_PLAN_BYTES)
    return {"worker": worker_evidence, "tests": test_evidence}


def _publish_receipt(output_root: Path, receipt: dict[str, Any], publisher,
                     existing_output_bytes: int):
    destination = output_root / "pack_audit_receipt.json"
    partial = output_root / "pack_audit_receipt.json.partial"
    require(not destination.exists() and not destination.is_symlink()
            and not partial.exists() and not partial.is_symlink(), "E_RECEIPT_EXISTS")
    raw = json.dumps(receipt, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    require(len(raw) <= MAX_RECEIPT_BYTES, "E_RECEIPT_CAP")
    require(type(existing_output_bytes) is int and existing_output_bytes >= 0
            and existing_output_bytes + len(raw) <= MAX_TOTAL_OUTPUT_BYTES, "E_TOTAL_OUTPUT_CAP")
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    handle = os.fdopen(fd, "wb", buffering=0)
    try:
        view = memoryview(raw)
        pos = 0
        while pos < len(view):
            n = handle.write(view[pos:])
            require(type(n) is int and n > 0, "E_RECEIPT_SHORT_WRITE")
            pos += n
        handle.flush()
        os.fsync(handle.fileno())
    finally:
        handle.close()
    method = publisher(partial, destination)
    return {"path": str(destination), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(), "publication_method": method}


def _bounded_failure_progress(exc: BaseException, phase: str, scope: str | None,
                              artifact: str | None, budget: ReadBudget,
                              completed_scope_count: int = 0,
                              completed_scope_records: int = 0,
                              current_scope_ordinal: int | None = None,
                              current_scope_expected_records: int | None = None) -> dict[str, Any]:
    """Keep failure evidence useful without copying sample data or exception paths."""
    code = "E_UNEXPECTED"
    safe_message = "unexpected failure"
    error_key = None
    error_number = None
    if isinstance(exc, AuditFailure):
        code = exc.code
        safe_message = exc.code
    elif isinstance(exc, KeyError):
        code = "E_KEYERROR"
        candidate = exc.args[0] if len(exc.args) == 1 else None
        if type(candidate) is str and candidate in SAFE_FAILURE_KEYS:
            error_key = candidate
            safe_message = "missing key: " + candidate
        else:
            safe_message = "missing key"
    elif isinstance(exc, OSError):
        code = "E_OSERROR"
        error_number = exc.errno if type(exc.errno) is int else None
        safe_message = "operating-system failure"
    return {
        "schema_version": "yuformer-v5-pack-audit-failure-progress-v1",
        "status": "FAIL_DIAGNOSTIC_NOT_RELEASE",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "failure_code": code,
        "exception_type": type(exc).__name__,
        "error_key": error_key,
        "errno": error_number,
        "safe_message": safe_message,
        "phase": phase[:80],
        "scope": scope if scope in EXPECTED_SCOPES else None,
        "scope_ordinal_1based": current_scope_ordinal,
        "completed_scope_count": completed_scope_count,
        "completed_scope_records": completed_scope_records,
        "current_scope_expected_records": current_scope_expected_records,
        "current_scope_rows_observed": "UNKNOWN_INTRA_SCOPE",
        "artifact": artifact if artifact and len(artifact) <= 80 else None,
        "logical_input_bytes_read_at_failure": budget.bytes,
        "completed_input_file_count": len(budget.files),
        "completed_input_file_receipts": budget.files[:MAX_FAILURE_FILE_RECEIPTS],
        "file_receipts_truncated": len(budget.files) > MAX_FAILURE_FILE_RECEIPTS,
        "raw_sample_data_included": False,
        "sample_ids_included": False,
        "training_release_authorized": False,
    }


def _write_failure_progress_once(output_root: Path, failure: dict[str, Any],
                                 publisher, existing_output_bytes: int) -> dict[str, Any]:
    destination = output_root / "pack_audit_failure_progress.json"
    partial = output_root / "pack_audit_failure_progress.json.partial"
    require(not destination.exists() and not destination.is_symlink()
            and not partial.exists() and not partial.is_symlink(), "E_FAILURE_PROGRESS_EXISTS")
    raw = json.dumps(failure, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    require(len(raw) <= MAX_FAILURE_DIAGNOSTIC_BYTES, "E_FAILURE_PROGRESS_CAP")
    require(existing_output_bytes + len(raw) <= MAX_TOTAL_OUTPUT_BYTES, "E_TOTAL_OUTPUT_CAP")
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    handle = os.fdopen(fd, "wb", buffering=0)
    try:
        view = memoryview(raw)
        pos = 0
        while pos < len(view):
            n = handle.write(view[pos:])
            require(type(n) is int and n > 0, "E_FAILURE_PROGRESS_SHORT_WRITE")
            pos += n
        handle.flush()
        os.fsync(handle.fileno())
    finally:
        handle.close()
    method = publisher(partial, destination)
    return {"path": str(destination), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(), "publication_method": method}


def _stat_output_bytes(output_root: Path) -> int:
    total = 0
    for path in output_root.iterdir():
        st = path.lstat()
        if stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode):
            total += st.st_size
        else:
            require(stat.S_ISDIR(st.st_mode), "E_OUTPUT_SPECIAL")
    return total


def run(plan: dict[str, Any], *, execute: bool = False, publisher=None):
    require(plan.get("execution_authorized") is True and execute is True, "E_EXECUTION_NOT_AUTHORIZED")
    require(plan.get("release_authorized") is False, "E_RELEASE_MUST_REMAIN_CLOSED")
    require(plan.get("gpu_allowed") is False and plan.get("old_sqlite_content_reads") == 0, "E_IO_SCOPE")
    require(type(plan.get("max_total_input_bytes")) is int
            and 0 < plan["max_total_input_bytes"] <= MAX_INPUT_BYTES, "E_PLAN_INPUT_CAP")
    require(type(plan.get("max_id_index_bytes")) is int
            and plan["max_id_index_bytes"] == MAX_ID_INDEX_BYTES, "E_PLAN_INDEX_CAP")
    require(type(plan.get("max_total_output_bytes")) is int
            and plan["max_total_output_bytes"] == MAX_TOTAL_OUTPUT_BYTES, "E_PLAN_OUTPUT_CAP")
    require(type(plan.get("expected_records")) is int
            and 0 < plan["expected_records"] <= 1_608_542
            and type(plan.get("expected_packs")) is int
            and 0 < plan["expected_packs"] <= 283_664, "E_PLAN_EXPECTED_TOTALS")
    require(type(plan.get("expected_input_bytes_excluding_old_sqlite")) is int
            and plan["expected_input_bytes_excluding_old_sqlite"] <= plan["max_total_input_bytes"],
            "E_PLAN_INPUT_EXPECTED_BYTES")
    require(type(plan.get("scopes")) is list and len(plan["scopes"]) == 6,
            "E_PLAN_SCOPE_SHAPE")
    require(tuple(s.get("scope") for s in plan["scopes"] if type(s) is dict) == EXPECTED_SCOPES,
            "E_PLAN_SCOPE_SET")
    require(len({s.get("scope") for s in plan["scopes"] if type(s) is dict}) == 6,
            "E_PLAN_SCOPE_UNIQUENESS")
    code_pins = _verify_code_pins(plan)
    budget = ReadBudget(plan["max_total_input_bytes"])
    inventory_raw, inventory_evidence = _read_small(Path(plan["input_inventory_path"]),
        plan["input_inventory_bytes"], plan["input_inventory_sha256"], MAX_PLAN_BYTES, budget)
    inventory = _strict_json(inventory_raw, MAX_PLAN_BYTES)
    require(len(inventory) == len(plan["scopes"]) == 6, "E_SCOPE_COUNT")
    require([x.get("scope") for x in inventory] == [x.get("scope") for x in plan["scopes"]],
            "E_INVENTORY_SCOPE_ORDER")
    require(sum(s["record_count"] for s in plan["scopes"]) == plan["expected_records"],
            "E_PLAN_RECORD_PARTITION")
    prior_raw, prior_evidence = _read_small(Path(plan["prior_audit_path"]),
        plan["prior_audit_bytes"], plan["prior_audit_sha256"], MAX_EVIDENCE_BYTES, budget)
    prior = _strict_json(prior_raw, MAX_EVIDENCE_BYTES)
    require(prior.get("status") == "DRAFT_REVIEW_ONLY_NOT_RELEASE"
            and prior.get("release_authorized") is False, "E_PRIOR_AUDIT_STATUS")
    require(type(prior.get("gates")) is dict and set(prior["gates"]) == {
            "history_supervision", "quarantine", "review", "split_contamination", "teacher", "use_rights"}
            and all(value == "OPEN_NOT_ISSUED" for value in prior["gates"].values()),
            "E_PRIOR_GATE_SCOPE")
    require(prior.get("source_status_sha256") == plan["curation_status_sha256"], "E_PRIOR_CURATION_BINDING")
    rights_raw, rights_evidence = _read_small(Path(plan["rights_inventory_path"]),
        plan["rights_inventory_bytes"], plan["rights_inventory_sha256"], MAX_EVIDENCE_BYTES, budget)
    expected_scope_rows = {scope["scope"]: scope["record_count"] for scope in plan["scopes"]}
    rights = _strict_jsonl_aggregate(rights_raw, plan["rights_inventory_rows"], expected_scope_rows)
    require(rights["sum_rows"] == plan["expected_records"], "E_RIGHTS_ROW_TOTAL")
    require(rights_evidence["sha256"] == prior.get("private_source_use_rights_inventory", {}).get("sha256"),
            "E_RIGHTS_PRIOR_BINDING")
    manifests = []
    for spec, inv in zip(plan["scopes"], inventory):
        require(spec["scope"] == inv["scope"], "E_INVENTORY_SCOPE_ORDER")
        raw, evidence = _read_small(Path(spec["manifest_path"]), spec["manifest_bytes"],
            spec["manifest_sha256"], MAX_MANIFEST_BYTES, budget)
        manifest = _strict_json(raw, MAX_MANIFEST_BYTES)
        _manifest_scope(manifest, spec)
        _bind_manifest_inventory(manifest, inv)
        require(evidence["sha256"] == inv["manifest"]["sha256"], "E_INVENTORY_MANIFEST")
        _add_scope_report_binding(prior, spec["scope"], spec["manifest_sha256"],
            manifest["audit_files"]["pack_records.jsonl"]["sha256"], manifest["counts"]["records"])
        manifests.append((manifest, evidence))
    require(sum(item[0]["counts"]["records"] for item in manifests) == plan["expected_records"]
            and sum(item[0]["num_packs"] for item in manifests) == plan["expected_packs"],
            "E_MANIFEST_TOTAL_PARTITION")
    output_root = Path(plan["output_dir"])
    candidate_root = Path(plan["candidate_root"]).resolve(strict=True)
    require(output_root.is_absolute() and output_root != candidate_root
            and output_root.resolve(strict=False).is_relative_to(candidate_root), "E_OUTPUT_PATH")
    require(not output_root.exists() and not output_root.is_symlink(), "E_OUTPUT_EXISTS")
    output_root.mkdir(parents=True, mode=0o700)
    publisher_evidence = None
    if publisher is None:
        publisher, publisher_evidence = _load_publisher(plan)
    db_path = output_root / "sample_ids.audit.sqlite.partial"
    require(not db_path.exists() and not db_path.is_symlink(), "E_INDEX_EXISTS")
    db = None
    phase = "sqlite_open"
    current_scope = None
    current_artifact = "sample_ids.audit.sqlite.partial"
    current_scope_ordinal = None
    current_scope_expected_records = None
    scope_results = []
    try:
        db = sqlite3.connect(str(db_path))
        phase = "sqlite_setup"
        db.execute("PRAGMA page_size=4096")
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-4096")
        db.execute(f"PRAGMA max_page_count={MAX_ID_INDEX_BYTES // 4096}")
        db.execute("CREATE TABLE ids(scope INTEGER NOT NULL,id BLOB NOT NULL,PRIMARY KEY(scope,id)) WITHOUT ROWID")
        for idx, (spec, inv, manifest_item) in enumerate(zip(plan["scopes"], inventory, manifests)):
            scope = spec["scope"]
            current_scope = scope
            current_scope_ordinal = idx + 1
            current_scope_expected_records = spec["record_count"]
            directory = Path(spec["directory"])
            manifest, manifest_evidence = manifest_item
            phase = "overlength_file"
            current_artifact = "overlength.jsonl"
            over_entry = manifest["audit_files"]["overlength.jsonl"]
            over_raw, over_evidence = _read_small(directory / over_entry["path"],
                over_entry["bytes"], over_entry["sha256"], MAX_JSONL_LINE_BYTES, budget)
            require(over_raw == b"" and manifest["counts"]["overlength_records"] == 0,
                    "E_OVERLENGTH_FILE_NONEMPTY")
            phase = "packed_arrays"
            current_artifact = "tokens/targets/offsets/boundaries"
            arrays = _audit_arrays(scope, directory, manifest, budget)
            counts = arrays["counts"]
            for key in ("assistant_targets", "real_tokens", "real_packs", "padding_packs", "records"):
                require(counts[key] == manifest["counts"][key], "E_PACKED_COUNT_MISMATCH_" + key.upper())
            phase = "pack_records_roster"
            current_artifact = "pack_records.jsonl"
            roster = _audit_roster(idx, scope, directory, manifest, budget, db,
                                   arrays["per_pack_record_counts"])
            require(roster["sample_ids"] == counts["records"], "E_ROSTER_LABEL_COUNT")
            phase = "source_mix_windows"
            current_artifact = "assistant_target_mix_windows.jsonl"
            mix = _audit_mixture(scope, directory, manifest, budget, counts)
            require(counts["records"] == spec["record_count"], "E_SOURCE_AUDIT_RECORD_COUNT")
            scope_results.append({"scope": scope, "manifest_sha256": spec["manifest_sha256"],
                "manifest_evidence": manifest_evidence,
                "overlength_evidence": over_evidence,
                "counts": dict(counts), "num_packs": manifest["num_packs"],
                "array_hashes_verified": True, "pack_records": roster,
                "mix_accounting": mix, "manifest_source_asset_binding": False,
                "manifest_training_use_binding": False})
        db.commit()
        phase = "sqlite_quick_check"
        current_artifact = "sample_ids.audit.sqlite.partial"
        quick = db.execute("PRAGMA quick_check").fetchone()
        require(quick and quick[0] == "ok", "E_ID_INDEX_QUICK_CHECK")
        index_bytes = _check_db_cap(db)
    except BaseException as original:
        cleanup_error = None
        if db is not None:
            try:
                db.close()
            except BaseException as close_exc:
                cleanup_error = type(close_exc).__name__
            db = None
        failure = _bounded_failure_progress(original, phase, current_scope,
            current_artifact, budget, completed_scope_count=len(scope_results),
            completed_scope_records=sum(row["counts"]["records"] for row in scope_results),
            current_scope_ordinal=current_scope_ordinal,
            current_scope_expected_records=current_scope_expected_records)
        if cleanup_error is not None:
            failure["sqlite_cleanup_exception_type"] = cleanup_error
        try:
            _write_failure_progress_once(output_root, failure, publisher,
                                         _stat_output_bytes(output_root))
        except BaseException as diagnostic_exc:
            # Keep the original audit failure. Report only a bounded type/code,
            # never an exception string that could contain source content.
            diagnostic_code = diagnostic_exc.code if isinstance(diagnostic_exc, AuditFailure) else type(diagnostic_exc).__name__
            print(json.dumps({"status": "FAIL_DIAGNOSTIC_WRITE_FAILED",
                "diagnostic_error": str(diagnostic_code)[:80],
                "original_error_type": type(original).__name__}, sort_keys=True), file=sys.stderr)
        raise
    finally:
        if db is not None:
            db.close()
    with db_path.open("rb", buffering=0) as index_handle:
        os.fsync(index_handle.fileno())
    index_dest = output_root / "sample_ids.audit.sqlite"
    index_method = publisher(db_path, index_dest)
    index_hash_budget = ReadBudget(MAX_ID_INDEX_BYTES)
    index_entry = _hash_published(index_dest, MAX_ID_INDEX_BYTES, index_hash_budget)
    require(index_entry["bytes"] == index_bytes, "E_INDEX_PUBLISHED_SIZE")
    index_entry["publication_method"] = index_method
    total_counts = Counter()
    for result in scope_results:
        total_counts.update(result["counts"])
    require(total_counts["records"] == plan["expected_records"], "E_TOTAL_RECORDS")
    require(sum(row["num_packs"] for row in scope_results) == plan["expected_packs"], "E_TOTAL_PACKS")
    require(budget.bytes <= plan["max_total_input_bytes"], "E_TOTAL_INPUT_BUDGET")
    require(budget.bytes == plan["expected_input_bytes_excluding_old_sqlite"],
            "E_TOTAL_INPUT_EXPECTED_BYTES")
    receipt = {"schema_version": "yuformer-v5-streaming-pack-audit-v1",
        "status": "PASS_FULL_PACK_ACCOUNTING_NOT_TRAINING_RELEASE",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": plan.get("_loaded_plan_sha256"),
        "input_inventory": inventory_evidence, "prior_audit": prior_evidence,
        "rights_inventory": rights_evidence,
        "source_pins": code_pins,
        "publication_helper": publisher_evidence,
        "scopes": scope_results, "totals": dict(total_counts),
        "logical_input_bytes_read": budget.bytes, "input_file_receipts": budget.files,
        "new_id_only_index": {"path": str(index_dest), "bytes": index_bytes,
            "sha256_read_after_publish": index_entry["sha256"],
            "sha256_pass_bytes": index_entry["bytes"],
            "logical_index_hash_read_bytes": index_hash_budget.bytes,
            "quick_check": "ok", "old_sqlite_content_reads": 0,
            "sample_ids.sqlite_opened": False},
        "claims": {"packed_labels_and_segment_geometry_checked": True,
            "full_binary_sha256_verified": True, "pack_record_ids_unique_within_each_scope": True,
            "manifest_source_asset_binding": False, "manifest_training_use_binding": False,
            "semantic_answer_correctness_verified": False,
            "license_rights_cleared": False, "training_release_authorized": False},
        "limitations": [
            "No old sample_ids.sqlite was opened; uniqueness is checked with the new local ID-only index.",
            "The packer-authored mixture windows are checked arithmetically against manifest and actual label totals; their source attribution is not independently mapped to token positions.",
            "Mechanical label, EOS, padding, and boundary checks do not establish teacher truth or answer semantics.",
            "The selected-scope audit and pack audit leave the six release gates open; this receipt is not a training release."],
        "formal_training_release": False, "release_gates_issued": False}
    receipt_art = _publish_receipt(output_root, receipt, publisher, index_entry["bytes"])
    return {"status": receipt["status"], "receipt": receipt_art,
            "release": False, "scope_count": len(scope_results)}


def _strict_jsonl_aggregate(raw: bytes, expected_rows: int,
                            expected_scope_rows: dict[str, int]):
    require(type(expected_rows) is int and expected_rows >= 0, "E_RIGHTS_EXPECTED_ROWS")
    rows = 0
    by_scope = Counter()
    for line in raw.splitlines(keepends=True):
        require(len(line) <= MAX_JSONL_LINE_BYTES, "E_RIGHTS_LINE_CAP")
        row = _strict_json(line, MAX_JSONL_LINE_BYTES)
        require(type(row) is dict and set(row) == {"license_annotation", "rows_in_selected_scope",
                "scope", "source", "source_asset_sha256", "source_id", "source_revision", "training_use"}
                and type(row.get("scope")) is str
                and type(row.get("rows_in_selected_scope")) is int
                and row["rows_in_selected_scope"] >= 0, "E_RIGHTS_SCHEMA")
        require(all(type(row[k]) is str for k in (
                    "license_annotation", "source", "source_id", "source_revision", "training_use"))
                and bool(row["source_id"]) and bool(row["training_use"])
                and type(row["source_asset_sha256"]) is str
                and len(row["source_asset_sha256"]) == 64
                and all(c in HEX for c in row["source_asset_sha256"]), "E_RIGHTS_ROW_VALUES")
        rows += 1
        by_scope[row["scope"]] += row["rows_in_selected_scope"]
    require(rows == expected_rows, "E_RIGHTS_INVENTORY_ROWS")
    require(dict(by_scope) == expected_scope_rows, "E_RIGHTS_SCOPE_TOTALS")
    return {"rows": rows, "sum_rows": sum(by_scope.values()), "scope_rows": dict(by_scope)}


def _hash_published(path: Path, cap: int, budget: ReadBudget):
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode) and st.st_nlink == 1, "E_PUBLISHED_INDEX_TYPE")
    require(st.st_size <= cap, "E_PUBLISHED_INDEX_CAP")
    handle, before = _safe_open(path, st.st_size)
    digest = hashlib.sha256()
    total = 0
    try:
        while True:
            block = handle.read(CHUNK_BYTES)
            if not block:
                break
            total += len(block)
            require(total <= cap, "E_PUBLISHED_INDEX_CAP")
            digest.update(block)
            budget.add(len(block))
        identity = _verify_after(path, handle, before)
    finally:
        handle.close()
    return {"bytes": total, "sha256": digest.hexdigest(), "stat_before_after": identity}


def load_plan(path: Path):
    before_path = path.lstat()
    require(stat.S_ISREG(before_path.st_mode) and not stat.S_ISLNK(before_path.st_mode)
            and before_path.st_nlink == 1 and before_path.st_size <= MAX_PLAN_BYTES,
            "E_PLAN_FILE_IDENTITY")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    try:
        before_fd = os.fstat(fd)
        require(_identity(before_fd) == _identity(before_path), "E_PLAN_OPEN_IDENTITY")
        with os.fdopen(fd, "rb", buffering=0) as handle:
            raw = handle.read(MAX_PLAN_BYTES + 1)
            after_fd = os.fstat(handle.fileno())
        after_path = path.lstat()
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    require(len(raw) <= MAX_PLAN_BYTES and _identity(after_fd) == _identity(before_fd)
            == _identity(after_path), "E_PLAN_CHANGED")
    plan = _strict_json(raw, MAX_PLAN_BYTES)
    require(type(plan) is dict and plan.get("schema_version") == 1, "E_PLAN_SCHEMA")
    plan["_loaded_plan_sha256"] = hashlib.sha256(raw).hexdigest()
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run(load_plan(args.plan), execute=args.execute)
    except AuditFailure as exc:
        print(json.dumps({"status": "FAIL", "error_code": exc.code}, sort_keys=True), file=sys.stderr)
        return 1
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error_type": type(exc).__name__}, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

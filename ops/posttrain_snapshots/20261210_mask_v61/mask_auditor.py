"""Selected-row SFT render/token/packed-mask audit (review only).

This reads a ticketed source line and one packed sample by pread. It never
constructs PackedDataset (which hashes/maps complete arrays) and it does not
claim semantic answer correctness or full-population coverage.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import stat
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


MAX_JSON_BYTES = 1 << 20
MAX_SOURCE_LINE_BYTES = 8 << 20
MAX_PACK_RECORD_LINE_BYTES = 1 << 20
MAX_PACK_RECORD_FILE_BYTES = 2 << 30
MAX_OTHER_ASSET_BYTES = 1 << 40
MAX_RENDER_CHARS = 1 << 20
MAX_PACK_WIDTH = 32769
MAX_SEGMENTS_PER_PACK = 16385
MAX_SELECTED_ROWS = 24
MAX_TOKENIZER_BYTES = 256 << 20
HASH_CHUNK_BYTES = 1 << 20
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_STAT_KEYS = ("device", "inode", "bytes", "mode", "nlink", "mtime_ns", "ctime_ns")
_PRODUCTION_SOURCE_PATHS = frozenset({
    "sft/src/yuformer_sft/__init__.py",
    "sft/src/yuformer_sft/packing.py",
    "sft/src/yuformer_sft/data_contract.py",
    "sft/src/yuformer_sft/offline_dataset.py",
    "sft/src/yuformer_sft/training.py",
    "sft/src/yuformer_sft/packed_attention.py",
    "sft/backends/torchtitan/yuformer_sft_ext/data.py",
    "sft/backends/torchtitan/yuformer_sft_ext/model.py",
    "sft/backends/torchtitan/yuformer_sft_ext/runtime.py",
    "sft/scripts/materialize_curated_packs.py",
})
_ARRAYS = {
    "tokens": ("tokens.u32", "<I"),
    "targets": ("targets.i32", "<i"),
    "boundaries": ("boundaries.u32", "<I"),
    "offsets": ("offsets.u64", "<Q"),
}


class AuditFailure(RuntimeError):
    """Stable, content-free audit failure."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass
class PinnedFD:
    fd: int
    path: Path
    identity: dict[str, int]
    closed: bool = False


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise AuditFailure("E_JSON_DUPLICATE_KEY")
        out[key] = value
    return out


def _reject_constant(_value: str) -> None:
    raise AuditFailure("E_JSON_NONFINITE")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise AuditFailure("E_JSON_NONFINITE")
    return parsed


def strict_json(raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8", errors="strict")
        return json.loads(text, object_pairs_hook=_strict_object,
                          parse_constant=_reject_constant, parse_float=_finite_float)
    except AuditFailure:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError):
        raise AuditFailure("E_JSON_INVALID") from None


def _is_int(value: Any) -> bool:
    return type(value) is int


def _sha(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _stat_identity(st: os.stat_result) -> dict[str, int]:
    return {
        "device": int(st.st_dev), "inode": int(st.st_ino),
        "bytes": int(st.st_size), "mode": int(stat.S_IMODE(st.st_mode)),
        "nlink": int(st.st_nlink), "mtime_ns": int(st.st_mtime_ns),
        "ctime_ns": int(st.st_ctime_ns),
    }


def _expected_identity(value: Any) -> dict[str, int]:
    if not isinstance(value, dict) or set(value) != set(_STAT_KEYS):
        raise AuditFailure("E_PIN_STAT_SHAPE")
    if any(not _is_int(value.get(key)) or value[key] < 0 for key in _STAT_KEYS):
        raise AuditFailure("E_PIN_STAT_TYPE")
    return {key: value[key] for key in _STAT_KEYS}


def _pin_shape(pin: Any, *, max_bytes: int) -> tuple[Path, int, str, dict[str, int]]:
    if not isinstance(pin, dict):
        raise AuditFailure("E_FILE_PIN_SHAPE")
    path_text, size, digest = pin.get("path"), pin.get("bytes"), pin.get("sha256")
    if not isinstance(path_text, str) or not Path(path_text).is_absolute():
        raise AuditFailure("E_FILE_PIN_PATH")
    if not _is_int(size) or size < 0 or size > max_bytes or not _sha(digest):
        raise AuditFailure("E_FILE_PIN_LIMIT_OR_SHA")
    identity = _expected_identity(pin.get("stat"))
    if identity["bytes"] != size:
        raise AuditFailure("E_FILE_PIN_SIZE_BINDING")
    return Path(path_text), size, digest, identity


def _open_pinned(pin: Any, *, max_bytes: int) -> PinnedFD:
    path, size, _digest, expected = _pin_shape(pin, max_bytes=max_bytes)
    try:
        before = path.stat(follow_symlinks=False)
    except OSError:
        raise AuditFailure("E_FILE_STAT_BEFORE") from None
    if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode):
        raise AuditFailure("E_FILE_NOT_REGULAR")
    if _stat_identity(before) != expected or before.st_size != size:
        raise AuditFailure("E_FILE_STAT_PIN_MISMATCH")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
        opened = os.fstat(fd)
    except OSError:
        try:
            os.close(fd)
        except (OSError, UnboundLocalError):
            pass
        raise AuditFailure("E_FILE_OPEN") from None
    if not stat.S_ISREG(opened.st_mode) or _stat_identity(opened) != expected:
        os.close(fd)
        raise AuditFailure("E_FILE_FD_STAT_MISMATCH")
    return PinnedFD(fd, path, expected)


def _check_pinned_stable(item: PinnedFD) -> None:
    try:
        fd_st = os.fstat(item.fd)
        path_st = item.path.stat(follow_symlinks=False)
    except OSError:
        raise AuditFailure("E_FILE_STAT_AFTER") from None
    if (not stat.S_ISREG(fd_st.st_mode) or stat.S_ISLNK(path_st.st_mode)
            or _stat_identity(fd_st) != item.identity
            or _stat_identity(path_st) != item.identity):
        raise AuditFailure("E_FILE_STAT_CHANGED")


def _pread_exact(item: PinnedFD, offset: int, length: int, *, cap: int) -> bytes:
    if (not _is_int(offset) or not _is_int(length) or offset < 0 or length < 0
            or length > cap or offset > item.identity["bytes"]
            or length > item.identity["bytes"] - offset):
        raise AuditFailure("E_PREAD_BOUNDS")
    chunks: list[bytes] = []
    cursor = offset
    remain = length
    while remain:
        try:
            block = os.pread(item.fd, min(remain, 1 << 20), cursor)
        except OSError:
            raise AuditFailure("E_PREAD_IO") from None
        if not block:
            raise AuditFailure("E_PREAD_SHORT")
        chunks.append(block)
        cursor += len(block)
        remain -= len(block)
    return b"".join(chunks)


def _close_pinned(item: PinnedFD) -> None:
    if item.closed:
        return
    try:
        _check_pinned_stable(item)
    finally:
        os.close(item.fd)
        item.closed = True


def _read_small_pinned(pin: Any, *, cap: int) -> tuple[bytes, PinnedFD]:
    item = _open_pinned(pin, max_bytes=cap)
    try:
        _path, size, digest, _identity = _pin_shape(pin, max_bytes=cap)
        raw = _pread_exact(item, 0, size, cap=cap)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise AuditFailure("E_SMALL_FILE_SHA")
        _check_pinned_stable(item)
        return raw, item
    except BaseException:
        try:
            _close_pinned(item)
        except BaseException:
            pass
        raise


def _read_cli_small(path: Path, *, cap: int) -> bytes:
    """Bound plan/selector reads before allocation and reject symlink leaves."""
    try:
        before = path.stat(follow_symlinks=False)
    except OSError:
        raise AuditFailure("E_CONTROL_FILE_STAT") from None
    if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode) or before.st_size > cap:
        raise AuditFailure("E_CONTROL_FILE_LIMIT")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        raise AuditFailure("E_CONTROL_FILE_OPEN") from None
    try:
        opened = os.fstat(fd)
        if _stat_identity(opened) != _stat_identity(before):
            raise AuditFailure("E_CONTROL_FILE_CHANGED")
        chunks: list[bytes] = []
        remain = cap + 1
        while remain:
            block = os.read(fd, min(remain, HASH_CHUNK_BYTES))
            if not block:
                break
            chunks.append(block)
            remain -= len(block)
        data = b"".join(chunks)
        after = os.fstat(fd)
        if _stat_identity(after) != _stat_identity(before) or len(data) > cap:
            raise AuditFailure("E_CONTROL_FILE_CHANGED_OR_LARGE")
        return data
    finally:
        os.close(fd)


def _decode_u32(raw: bytes) -> list[int]:
    if len(raw) % 4:
        raise AuditFailure("E_ARRAY_GEOMETRY")
    return [v[0] for v in struct.iter_unpack("<I", raw)]


def _decode_i32(raw: bytes) -> list[int]:
    if len(raw) % 4:
        raise AuditFailure("E_ARRAY_GEOMETRY")
    return [v[0] for v in struct.iter_unpack("<i", raw)]


def _decode_u64(raw: bytes) -> list[int]:
    if len(raw) % 8:
        raise AuditFailure("E_ARRAY_GEOMETRY")
    return [v[0] for v in struct.iter_unpack("<Q", raw)]


def _hash_ints(values: list[int], fmt: str) -> str:
    hasher = hashlib.sha256()
    for value in values:
        hasher.update(struct.pack(fmt, value))
    return hasher.hexdigest()


def _checked_record(record: Any, api: dict[str, Any], *, split: str) -> None:
    errors = api["validate_record"](record)
    if errors:
        raise AuditFailure("E_SOURCE_RECORD_CONTRACT")
    if record.get("split") != split:
        raise AuditFailure("E_SOURCE_SPLIT_MISMATCH")
    meta = record.get("metadata")
    allowed = {"sft", "sft_math", "sft_code", "sft_bilingual"}
    review_fields = {"candidate_status", "training_release_status", "diagnostic_packing_status",
                     "review_status", "review_registry"}
    if (not isinstance(meta, dict) or meta.get("use") not in allowed
            or not isinstance(meta.get("quality"), dict)
            or meta["quality"].get("decision") != "candidate"
            or meta.get("canonical_task_reference_only") is True
            or review_fields.intersection(meta)):
        raise AuditFailure("E_PACK_CANDIDATE_CONTRACT")


def _validate_manifest(manifest: Any, api: dict[str, Any], tokenizer_binding: Any) -> tuple[int, int, int, dict[str, Any]]:
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "yuformer-sft-packs-v1":
        raise AuditFailure("E_MANIFEST_SCHEMA")
    if manifest.get("status") != "PACKED_CANDIDATE_NOT_TRAINING_RELEASE":
        raise AuditFailure("E_MANIFEST_NOT_REVIEW_CANDIDATE")
    if (manifest.get("shift") != "reader_once_S_plus_1"
            or not _is_int(manifest.get("padding_id")) or manifest.get("padding_id") != 0):
        raise AuditFailure("E_MANIFEST_SHIFT_OR_PADDING")
    seq_len, width, num_packs = manifest.get("seq_len"), manifest.get("stored_width"), manifest.get("num_packs")
    if (not _is_int(seq_len) or not _is_int(width) or not _is_int(num_packs)
            or seq_len < 2 or width != seq_len + 1 or width > MAX_PACK_WIDTH or num_packs < 1):
        raise AuditFailure("E_MANIFEST_GEOMETRY")
    if manifest.get("chat_contract_sha256") != api["chat_contract_sha256"]():
        raise AuditFailure("E_CHAT_CONTRACT_MISMATCH")
    token_sha = manifest.get("tokenizer_sha256")
    if not _sha(token_sha) or not isinstance(tokenizer_binding, dict) or tokenizer_binding.get("sha256") != token_sha:
        raise AuditFailure("E_TOKENIZER_IDENTITY_MISMATCH")
    if (not _is_int(tokenizer_binding.get("bytes")) or tokenizer_binding["bytes"] < 0
            or tokenizer_binding["bytes"] > MAX_TOKENIZER_BYTES):
        raise AuditFailure("E_TOKENIZER_ATTESTATION")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(_ARRAYS):
        raise AuditFailure("E_MANIFEST_ARRAYS")
    expected = {
        "tokens": num_packs * width * 4,
        "targets": num_packs * width * 4,
        "offsets": (num_packs + 1) * 8,
    }
    for key, size in expected.items():
        entry = files.get(key)
        if not isinstance(entry, dict) or entry.get("bytes") != size or not _sha(entry.get("sha256")):
            raise AuditFailure("E_MANIFEST_ARRAY_GEOMETRY")
    be = files.get("boundaries")
    if (not isinstance(be, dict) or not _is_int(be.get("bytes")) or be["bytes"] < 8
            or be["bytes"] % 4 or not _sha(be.get("sha256"))):
        raise AuditFailure("E_MANIFEST_BOUNDARY_GEOMETRY")
    audit_files = manifest.get("audit_files")
    pr = audit_files.get("pack_records.jsonl") if isinstance(audit_files, dict) else None
    if not isinstance(pr, dict) or not _is_int(pr.get("bytes")) or not _sha(pr.get("sha256")):
        raise AuditFailure("E_MANIFEST_PACK_RECORDS")
    return seq_len, width, num_packs, {"files": files, "pack_records": pr}


def _check_scoped_array_pin(pin: Any, manifest_entry: dict[str, Any], expected_name: str,
                            scope_dir: Path, open_pinned: Callable[..., PinnedFD]) -> PinnedFD:
    path, size, digest, _identity = _pin_shape(pin, max_bytes=MAX_OTHER_ASSET_BYTES)
    if (path.parent != scope_dir or path.name != expected_name
            or manifest_entry.get("path") != expected_name
            or size != manifest_entry.get("bytes") or digest != manifest_entry.get("sha256")):
        raise AuditFailure("E_ARRAY_PIN_MANIFEST_BINDING")
    return open_pinned(pin, max_bytes=MAX_OTHER_ASSET_BYTES)


def _preflight_stat_only(pin: Any, *, max_bytes: int) -> tuple[Path, int, str]:
    path, size, digest, expected = _pin_shape(pin, max_bytes=max_bytes)
    try:
        st = path.stat(follow_symlinks=False)
    except OSError:
        raise AuditFailure("E_PREFLIGHT_STAT") from None
    if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode) or _stat_identity(st) != expected:
        raise AuditFailure("E_PREFLIGHT_IDENTITY")
    return path, size, digest


def preflight_bundle(selection: dict[str, Any], plan: dict[str, Any], production_api: dict[str, Any]) -> None:
    """Validate all small pins/locators and stat identities before tokenizer/payload reads."""
    if (not isinstance(selection, dict) or selection.get("schema") != "yuformer-sft-mask-audit-bundle-v1"
            or selection.get("production_source_pins") != plan.get("production_source_pins")
            or selection.get("manifest_sha256") != plan.get("manifest_sha256")
            or selection.get("manifest_path") != plan.get("manifest_path")):
        raise AuditFailure("E_PREFLIGHT_BUNDLE_BINDING")
    selectors = selection.get("selectors")
    if not isinstance(selectors, list) or not 1 <= len(selectors) <= MAX_SELECTED_ROWS:
        raise AuditFailure("E_PREFLIGHT_BUNDLE_COUNT")
    token_pin = selection.get("tokenizer_file")
    if (not isinstance(token_pin, dict) or token_pin.get("path") != plan.get("tokenizer_path")
            or token_pin.get("sha256") != plan.get("tokenizer_sha256")
            or token_pin.get("bytes") != plan.get("tokenizer_bytes")):
        raise AuditFailure("E_PREFLIGHT_TOKENIZER_BINDING")
    token_path, token_bytes, token_sha, _token_identity = _pin_shape(token_pin, max_bytes=MAX_TOKENIZER_BYTES)
    del token_path
    if token_bytes != plan.get("tokenizer_bytes") or token_sha != plan.get("tokenizer_sha256"):
        raise AuditFailure("E_PREFLIGHT_TOKENIZER_SCOPE")

    allowed_sources = plan.get("allowed_source_artifacts")
    if not isinstance(allowed_sources, list) or not allowed_sources:
        raise AuditFailure("E_PLAN_SOURCE_SCOPE")
    for item in allowed_sources:
        if (not isinstance(item, dict) or not isinstance(item.get("path"), str)
                or not Path(item["path"]).is_absolute() or not _is_int(item.get("bytes"))
                or item["bytes"] < 0 or not _sha(item.get("sha256"))):
            raise AuditFailure("E_PLAN_SOURCE_SCOPE")

    manifest_pin = selection.get("manifest_file")
    if not isinstance(manifest_pin, dict) or manifest_pin.get("path") != plan.get("manifest_path"):
        raise AuditFailure("E_PREFLIGHT_MANIFEST_PATH")
    manifest_path, _manifest_size, manifest_sha = _preflight_stat_only(manifest_pin, max_bytes=MAX_JSON_BYTES)
    if manifest_sha != plan.get("manifest_sha256") or manifest_sha != selection.get("manifest_sha256"):
        raise AuditFailure("E_PREFLIGHT_MANIFEST_SHA")
    manifest_raw, manifest_fd = _read_small_pinned(manifest_pin, cap=MAX_JSON_BYTES)
    try:
        manifest = strict_json(manifest_raw)
        _validate_manifest(manifest, production_api, {"sha256": token_sha, "bytes": token_bytes})
    finally:
        _close_pinned(manifest_fd)
    scope_dir = manifest_path.parent
    pr_entry = manifest["audit_files"]["pack_records.jsonl"]
    expected_manifest_pin = (manifest_pin["path"], manifest_pin["bytes"], manifest_pin["sha256"])

    for selector in selectors:
        if (not isinstance(selector, dict) or selector.get("schema") != "yuformer-sft-mask-audit-selection-v1"
                or selector.get("production_source_pins") != plan["production_source_pins"]
                or selector.get("manifest_sha256") != manifest_sha):
            raise AuditFailure("E_PREFLIGHT_SELECTOR_BINDING")
        local_manifest = selector.get("manifest_file")
        if (not isinstance(local_manifest, dict)
                or (local_manifest.get("path"), local_manifest.get("bytes"), local_manifest.get("sha256"))
                != expected_manifest_pin
                or local_manifest.get("stat") != manifest_pin.get("stat")):
            raise AuditFailure("E_PREFLIGHT_SELECTOR_MANIFEST")

        source_pin = selector.get("source_line")
        source_path, source_size, source_sha = _preflight_stat_only(source_pin, max_bytes=MAX_OTHER_ASSET_BYTES)
        if not any((source_pin.get("path"), source_pin.get("bytes"), source_pin.get("sha256"))
                   == (allowed.get("path"), allowed.get("bytes"), allowed.get("sha256"))
                   for allowed in allowed_sources):
            raise AuditFailure("E_PREFLIGHT_SOURCE_SCOPE")
        source_offset, source_length = source_pin.get("offset"), source_pin.get("length")
        if (not _is_int(source_pin.get("ordinal")) or source_pin["ordinal"] < 1
                or not _is_int(source_offset) or not _is_int(source_length)
                or source_length < 1 or source_length > MAX_SOURCE_LINE_BYTES
                or source_offset > source_size or source_length > source_size - source_offset
                or not _sha(source_pin.get("line_sha256"))
                or not isinstance(source_pin.get("sample_id"), str)
                or not _sha(selector.get("sample_id_sha256"))
                or hashlib.sha256(source_pin["sample_id"].encode("utf-8")).hexdigest()
                != selector["sample_id_sha256"]):
            raise AuditFailure("E_PREFLIGHT_SOURCE_LOCATOR")
        del source_path, source_sha

        pack_pin = selector.get("pack_record_line")
        pack_path, pack_size, pack_sha = _preflight_stat_only(pack_pin, max_bytes=MAX_PACK_RECORD_FILE_BYTES)
        pack_offset, pack_length = pack_pin.get("offset"), pack_pin.get("length")
        if (pack_path.parent != scope_dir or pack_path.name != "pack_records.jsonl"
                or pack_size != pr_entry["bytes"] or pack_sha != pr_entry["sha256"]
                or not _is_int(pack_pin.get("ordinal")) or pack_pin["ordinal"] < 1
                or not _is_int(pack_offset) or not _is_int(pack_length) or pack_length < 1
                or pack_length > MAX_PACK_RECORD_LINE_BYTES or pack_offset > pack_size
                or pack_length > pack_size - pack_offset or not _sha(pack_pin.get("line_sha256"))):
            raise AuditFailure("E_PREFLIGHT_PACK_RECORD_LOCATOR")
        pack_index, sample_index = selector.get("pack_index"), selector.get("sample_index")
        if (not _is_int(pack_index) or not 0 <= pack_index < manifest["num_packs"]
                or not _is_int(sample_index) or not 0 <= sample_index < MAX_SEGMENTS_PER_PACK):
            raise AuditFailure("E_PREFLIGHT_PACK_INDEX")

        array_pins = selector.get("array_files")
        if not isinstance(array_pins, dict) or set(array_pins) != set(_ARRAYS):
            raise AuditFailure("E_PREFLIGHT_ARRAY_SET")
        for key, (filename, _fmt) in _ARRAYS.items():
            array_path, array_size, array_sha = _preflight_stat_only(
                array_pins[key], max_bytes=MAX_OTHER_ASSET_BYTES)
            entry = manifest["files"][key]
            if (array_path.parent != scope_dir or array_path.name != filename
                    or entry.get("path") != filename or array_size != entry.get("bytes")
                    or array_sha != entry.get("sha256")):
                raise AuditFailure("E_PREFLIGHT_ARRAY_BINDING")


def preflight_output(path_text: Any, selection: dict[str, Any]) -> None:
    if not isinstance(path_text, str) or not Path(path_text).is_absolute():
        raise AuditFailure("E_OUTPUT_PATH")
    path = Path(path_text)
    if path.exists() or path.is_symlink() or not path.parent.is_dir() or path.parent.is_symlink():
        raise AuditFailure("E_OUTPUT_PATH_EXISTS_OR_PARENT")
    protected_parents = {Path(selection["manifest_path"]).parent}
    protected_parents.add(Path(selection["tokenizer_file"]["path"]).parent)
    for selector in selection["selectors"]:
        protected_parents.add(Path(selector["source_line"]["path"]).parent)
    if any(parent == path.parent or parent in path.parents for parent in protected_parents):
        raise AuditFailure("E_OUTPUT_DATA_ALIAS")


def audit_selected(spec: dict[str, Any], *, tokenizer: Any, tokenizer_binding: dict[str, Any],
                   production_api: dict[str, Any]) -> dict[str, Any]:
    opened: list[PinnedFD] = []

    def open_pinned(pin: Any, *, max_bytes: int) -> PinnedFD:
        item = _open_pinned(pin, max_bytes=max_bytes)
        opened.append(item)
        return item

    def read_small_pinned(pin: Any, *, cap: int) -> tuple[bytes, PinnedFD]:
        item = open_pinned(pin, max_bytes=cap)
        _path, size, digest, _identity = _pin_shape(pin, max_bytes=cap)
        raw = _pread_exact(item, 0, size, cap=cap)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise AuditFailure("E_SMALL_FILE_SHA")
        return raw, item

    failed = False
    try:
        return _audit_selected_impl(spec, tokenizer=tokenizer, tokenizer_binding=tokenizer_binding,
                                    production_api=production_api, open_pinned=open_pinned,
                                    read_small_pinned=read_small_pinned)
    except BaseException:
        failed = True
        raise
    finally:
        first_cleanup_error = None
        for item in reversed(opened):
            if item.closed:
                continue
            try:
                _close_pinned(item)
            except BaseException as exc:
                if first_cleanup_error is None:
                    first_cleanup_error = exc
        if first_cleanup_error is not None and not failed:
            if isinstance(first_cleanup_error, AuditFailure):
                raise first_cleanup_error
            raise AuditFailure("E_FILE_CLEANUP") from None


def _audit_selected_impl(spec: dict[str, Any], *, tokenizer: Any, tokenizer_binding: dict[str, Any],
                         production_api: dict[str, Any], open_pinned: Callable[..., PinnedFD],
                         read_small_pinned: Callable[..., tuple[bytes, PinnedFD]]) -> dict[str, Any]:
    """Audit one source row and one packed segment; return private metadata only."""
    if not isinstance(spec, dict) or spec.get("schema") != "yuformer-sft-mask-audit-selection-v1":
        raise AuditFailure("E_SELECTION_SCHEMA")
    source_pins = production_api.get("source_pins")
    if (not isinstance(source_pins, dict)
            or spec.get("production_source_pins") != source_pins
            or "sft/src/yuformer_sft/packed_attention.py" not in source_pins):
        raise AuditFailure("E_SELECTION_PRODUCTION_PINS")
    manifest_raw, manifest_fd = read_small_pinned(spec.get("manifest_file"), cap=MAX_JSON_BYTES)
    if spec.get("manifest_sha256") != spec.get("manifest_file", {}).get("sha256"):
        raise AuditFailure("E_SELECTION_MANIFEST_BINDING")
    manifest = strict_json(manifest_raw)
    _seq_len, width, num_packs, manifest_meta = _validate_manifest(manifest, production_api, tokenizer_binding)
    manifest_path = manifest_fd.path
    scope_dir = manifest_path.parent

    source_pin = spec.get("source_line")
    source_fd = open_pinned(source_pin, max_bytes=MAX_OTHER_ASSET_BYTES)
    source_size, source_offset, source_length = source_fd.identity["bytes"], source_pin.get("offset"), source_pin.get("length")
    if (not _is_int(source_offset) or not _is_int(source_length) or source_length < 1
            or source_length > MAX_SOURCE_LINE_BYTES or source_offset > source_size
            or source_length > source_size - source_offset):
        raise AuditFailure("E_SOURCE_LOCATOR_BOUNDS")
    source_raw = _pread_exact(source_fd, source_offset, source_length, cap=MAX_SOURCE_LINE_BYTES)
    if hashlib.sha256(source_raw).hexdigest() != source_pin.get("line_sha256"):
        raise AuditFailure("E_SOURCE_LINE_SHA")
    if not source_raw.endswith(b"\n"):
        raise AuditFailure("E_SOURCE_LINE_TERMINATOR")
    record = strict_json(source_raw[:-1])
    if not isinstance(record, dict):
        raise AuditFailure("E_SOURCE_RECORD_SHAPE")
    sample_id = record.get("sample_id")
    if not isinstance(sample_id, str) or sample_id != source_pin.get("sample_id"):
        raise AuditFailure("E_SOURCE_SAMPLE_ID_BINDING")
    if hashlib.sha256(sample_id.encode("utf-8")).hexdigest() != spec.get("sample_id_sha256"):
        raise AuditFailure("E_SELECTION_SAMPLE_ID_BINDING")
    _checked_record(record, production_api, split=manifest.get("split"))

    pack_pin = spec.get("pack_record_line")
    pack_fd = open_pinned(pack_pin, max_bytes=MAX_PACK_RECORD_FILE_BYTES)
    pr_entry = manifest_meta["pack_records"]
    pack_records_path = pack_fd.path
    if (pack_records_path.parent != scope_dir or pack_records_path.name != "pack_records.jsonl"
            or pack_fd.identity["bytes"] != pr_entry["bytes"]
            or _pin_shape(pack_pin, max_bytes=MAX_PACK_RECORD_FILE_BYTES)[2] != pr_entry["sha256"]):
        raise AuditFailure("E_PACK_RECORD_FILE_BINDING")
    pack_offset, pack_length = pack_pin.get("offset"), pack_pin.get("length")
    if (not _is_int(pack_offset) or not _is_int(pack_length) or pack_length < 1
            or pack_length > MAX_PACK_RECORD_LINE_BYTES or pack_offset > pack_fd.identity["bytes"]
            or pack_length > pack_fd.identity["bytes"] - pack_offset):
        raise AuditFailure("E_PACK_RECORD_LOCATOR_BOUNDS")
    pack_raw = _pread_exact(pack_fd, pack_offset, pack_length, cap=MAX_PACK_RECORD_LINE_BYTES)
    if hashlib.sha256(pack_raw).hexdigest() != pack_pin.get("line_sha256") or not pack_raw.endswith(b"\n"):
        raise AuditFailure("E_PACK_RECORD_LINE_IDENTITY")
    pack_record = strict_json(pack_raw[:-1])
    if (not isinstance(pack_record, dict) or pack_record.get("padding_only") is not False
            or not isinstance(pack_record.get("sample_ids"), list)):
        raise AuditFailure("E_PACK_RECORD_SHAPE")
    pack_index, sample_index = spec.get("pack_index"), spec.get("sample_index")
    sample_ids = pack_record["sample_ids"]
    if (not _is_int(pack_index) or not 0 <= pack_index < num_packs
            or not _is_int(sample_index) or sample_index < 0 or sample_index >= len(sample_ids)
            or not _is_int(pack_record.get("pack")) or pack_record.get("pack") != pack_index
            or sample_ids[sample_index] != sample_id):
        raise AuditFailure("E_PACK_LOCATOR_SAMPLE_BINDING")
    if (not _is_int(source_pin.get("ordinal")) or source_pin["ordinal"] < 1
            or not _is_int(pack_pin.get("ordinal")) or pack_pin["ordinal"] < 1):
        raise AuditFailure("E_LOCATOR_ORDINAL")

    arrays_pin = spec.get("array_files")
    if not isinstance(arrays_pin, dict) or set(arrays_pin) != set(_ARRAYS):
        raise AuditFailure("E_ARRAY_PIN_SET")
    open_arrays: dict[str, PinnedFD] = {}
    try:
        for key, (filename, _fmt) in _ARRAYS.items():
            open_arrays[key] = _check_scoped_array_pin(arrays_pin[key], manifest_meta["files"][key], filename,
                                                       scope_dir, open_pinned)
        # Offsets are the only index bytes read; no global offsets/boundaries scan.
        offsets = _decode_u64(_pread_exact(open_arrays["offsets"], pack_index * 8, 16, cap=16))
        boundary_total = manifest_meta["files"]["boundaries"]["bytes"] // 4
        boundary_start, boundary_end = offsets
        if (boundary_start >= boundary_end or boundary_end > boundary_total
                or boundary_end - boundary_start > MAX_SEGMENTS_PER_PACK):
            raise AuditFailure("E_PACK_BOUNDARY_INDEX")
        boundary_count = boundary_end - boundary_start
        bounds_raw = _pread_exact(open_arrays["boundaries"], boundary_start * 4,
                                  boundary_count * 4, cap=MAX_SEGMENTS_PER_PACK * 4)
        bounds = _decode_u32(bounds_raw)
        if (len(bounds) != len(sample_ids) + 1 and len(bounds) != len(sample_ids) + 2):
            raise AuditFailure("E_PACK_BOUNDARY_SAMPLE_COUNT")
        if bounds[0] != 0 or bounds[-1] != width or any(a >= b for a, b in zip(bounds, bounds[1:])):
            raise AuditFailure("E_PACK_BOUNDARY_GEOMETRY")
        if len(bounds) == len(sample_ids) + 2:
            if pack_record.get("padding_only") is not False or sample_ids == []:
                raise AuditFailure("E_PADDING_SEGMENT_SHAPE")
            if bounds[-2] == width:
                raise AuditFailure("E_PADDING_SEGMENT_EMPTY")
        elif bounds[-1] != width:
            raise AuditFailure("E_PACK_BOUNDARY_FINAL")
        start, end = bounds[sample_index], bounds[sample_index + 1]
        if end - start < 1 or end - start > width:
            raise AuditFailure("E_SELECTED_SEGMENT_LENGTH")
        tokens = _decode_u32(_pread_exact(open_arrays["tokens"], pack_index * width * 4,
                                          width * 4, cap=MAX_PACK_WIDTH * 4))
        targets = _decode_i32(_pread_exact(open_arrays["targets"], pack_index * width * 4,
                                           width * 4, cap=MAX_PACK_WIDTH * 4))
        if len(tokens) != width or len(targets) != width:
            raise AuditFailure("E_SELECTED_PACK_ARRAY_LENGTH")
        if len(bounds) == len(sample_ids) + 2:
            pad_start = bounds[-2]
            if any(token != 0 for token in tokens[pad_start:]) or any(target != -100 for target in targets[pad_start:]):
                raise AuditFailure("E_RIGHT_PADDING_CONTENT")

        rendered = production_api["render_chat"](record["messages"])
        if not isinstance(rendered, str) or len(rendered) > MAX_RENDER_CHARS:
            raise AuditFailure("E_RENDER_BUDGET")
        encoded = production_api["encode_chat"](record["messages"], tokenizer)
        if len(encoded.input_ids) != len(encoded.labels) or len(encoded.input_ids) > width:
            raise AuditFailure("E_ENCODED_LENGTH_OR_ALIGNMENT")
        if tokens[start:end] != encoded.input_ids or targets[start:end] != encoded.labels:
            raise AuditFailure("E_PACKED_SEGMENT_MISMATCH")

        # Reproduce the exact PackedDataset.item shift/mask for this selected pack.
        segment_ids = [0] * width
        position_ids = [0] * width
        for segment, (left, right) in enumerate(zip(bounds, bounds[1:])):
            for position in range(left, right):
                segment_ids[position] = segment
                position_ids[position] = position - left
        reader_input = tokens[:-1]
        reader_labels = targets[1:]
        for i in range(width - 1):
            if segment_ids[i] != segment_ids[i + 1]:
                reader_labels[i] = -100
        model_end = min(end, width - 1)
        chosen_input = reader_input[start:model_end]
        chosen_segments = segment_ids[start:model_end]
        chosen_positions = position_ids[start:model_end]
        expected_positions = list(range(len(chosen_positions)))
        if chosen_input != encoded.input_ids[:len(chosen_input)]:
            raise AuditFailure("E_READER_INPUT_SHIFT")
        if chosen_segments != [sample_index] * len(chosen_segments) or chosen_positions != expected_positions:
            raise AuditFailure("E_READER_SEGMENT_OR_POSITION")
        expected_shifted = encoded.labels[1:1 + len(chosen_input)]
        if end < width and len(chosen_input) and model_end == end:
            # All selected token inputs are present before the next segment,
            # but the final input predicts the next segment's first token.
            # That cross-segment prediction is masked by PackedDataset.item.
            expected_shifted = encoded.labels[1:] + [-100]
        if reader_labels[start:model_end] != expected_shifted:
            raise AuditFailure("E_READER_SHIFTED_TARGET_MASK")
        if start > 0 and reader_labels[start - 1] != -100:
            raise AuditFailure("E_PREVIOUS_SEGMENT_TARGET_LEAK")
        if end < width and reader_labels[end - 1] != -100:
            raise AuditFailure("E_NEXT_SEGMENT_TARGET_LEAK")

        result = {
            "schema": "yuformer-sft-mask-fidelity-result-v1",
            "status": "MATCH_SELECTED_ROW_ONLY",
            "training_release": "NOT_ISSUED",
            "release": False,
            "coverage": "one selector locator; no population-wide claim",
            "semantic_answer_correctness_evaluated": False,
            "teacher_truth_evaluated": False,
            "source_line_sha256": source_pin["line_sha256"],
            "source_artifact_sha256": source_pin["sha256"],
            "sample_id_sha256": spec["sample_id_sha256"],
            "manifest_sha256": spec["manifest_file"]["sha256"],
            "pack_index": pack_index,
            "sample_index": sample_index,
            "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            "encoded_input_ids_sha256": _hash_ints(encoded.input_ids, "<I"),
            "encoded_labels_sha256": _hash_ints(encoded.labels, "<i"),
            "packed_segment_ids_sha256": _hash_ints(tokens[start:end], "<I"),
            "packed_segment_labels_sha256": _hash_ints(targets[start:end], "<i"),
            "model_input_tokens_in_segment": len(chosen_input),
            "supervised_shifted_targets_in_segment": sum(value != -100 for value in reader_labels[start:model_end]),
            "position_reset_checked": True,
            "cross_segment_shift_mask_checked": True,
            "attention_contract_source_sha256": source_pins["sft/src/yuformer_sft/packed_attention.py"]["sha256"],
            "full_array_sha256_recomputed": False,
        }
        return result
    finally:
        # The outer audit_selected wrapper owns and closes every pinned FD.
        pass


def load_production_api(repo_root: Path, expected_pins: dict[str, Any]) -> dict[str, Any]:
    """Verify pinned source bytes before importing the small production APIs."""
    if not repo_root.is_absolute() or not isinstance(expected_pins, dict):
        raise AuditFailure("E_PRODUCTION_PIN_INPUT")
    if set(expected_pins) != _PRODUCTION_SOURCE_PATHS:
        raise AuditFailure("E_PRODUCTION_PIN_SET")
    total_source_bytes = 0
    for rel, pin in expected_pins.items():
        if (not isinstance(pin, dict) or not _is_int(pin.get("bytes"))
                or pin["bytes"] < 0 or pin["bytes"] > 128 << 10 or not _sha(pin.get("sha256"))):
            raise AuditFailure("E_PRODUCTION_PIN_SHAPE")
        total_source_bytes += pin["bytes"]
        if total_source_bytes > 65536:
            raise AuditFailure("E_PRODUCTION_PIN_TOTAL_BYTES")
        path = repo_root / rel
        try:
            st = path.stat(follow_symlinks=False)
        except OSError:
            raise AuditFailure("E_PRODUCTION_SOURCE_STAT") from None
        if (not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)
                or st.st_size != pin.get("bytes")):
            raise AuditFailure("E_PRODUCTION_SOURCE_IDENTITY")
        digest = hashlib.sha256()
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(path, flags)
        except OSError:
            raise AuditFailure("E_PRODUCTION_SOURCE_OPEN") from None
        try:
            before = os.fstat(fd)
            if _stat_identity(before) != _stat_identity(st):
                raise AuditFailure("E_PRODUCTION_SOURCE_CHANGED")
            cursor = 0
            while cursor < before.st_size:
                block = os.pread(fd, min(HASH_CHUNK_BYTES, before.st_size - cursor), cursor)
                if not block:
                    raise AuditFailure("E_PRODUCTION_SOURCE_SHORT")
                digest.update(block)
                cursor += len(block)
            after = os.fstat(fd)
        finally:
            os.close(fd)
        if (_stat_identity(before) != _stat_identity(after)
                or digest.hexdigest() != pin.get("sha256")):
            raise AuditFailure("E_PRODUCTION_SOURCE_SHA")
    source_root = repo_root / "sft" / "src"
    sys.path.insert(0, str(source_root))
    try:
        packing = importlib.import_module("yuformer_sft.packing")
        contract = importlib.import_module("yuformer_sft.data_contract")
    except Exception:
        raise AuditFailure("E_PRODUCTION_IMPORT") from None
    return {
        "render_chat": packing.render_chat,
        "encode_chat": packing.encode_chat,
        "validate_tokenizer_contract": packing.validate_tokenizer_contract,
        "chat_contract_sha256": packing.chat_contract_sha256,
        "validate_record": contract.validate_record,
        "source_pins": expected_pins,
    }


def load_tokenizer_asset(pin: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Hash one authorized tokenizer path, then load the production tokenizer.

    This deliberately costs a bounded hash pass plus the tokenizer library's
    own file read. The caller's plan must budget both passes.
    """
    item = _open_pinned(pin, max_bytes=MAX_TOKENIZER_BYTES)
    _, size, expected_sha, identity = _pin_shape(pin, max_bytes=MAX_TOKENIZER_BYTES)
    digest = hashlib.sha256()
    cursor = 0
    try:
        while cursor < size:
            amount = min(HASH_CHUNK_BYTES, size - cursor)
            block = os.pread(item.fd, amount, cursor)
            if not block:
                raise AuditFailure("E_TOKENIZER_SHORT_READ")
            digest.update(block)
            cursor += len(block)
        if digest.hexdigest() != expected_sha:
            raise AuditFailure("E_TOKENIZER_SHA")
        _check_pinned_stable(item)
        try:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(item.path))
        except Exception:
            raise AuditFailure("E_TOKENIZER_LOAD") from None
        _check_pinned_stable(item)
        return tokenizer, {"sha256": expected_sha, "bytes": size, "stat": identity}
    finally:
        os.close(item.fd)


def write_receipt_once(path: Path, result: dict[str, Any]) -> None:
    """Create a private result once; no replacement or append is permitted."""
    if not path.is_absolute() or not path.parent.is_dir() or path.exists() or path.is_symlink():
        raise AuditFailure("E_RECEIPT_PATH_EXISTS_OR_INVALID")
    data = (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    if len(data) > MAX_JSON_BYTES:
        raise AuditFailure("E_RECEIPT_SIZE")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError:
        raise AuditFailure("E_RECEIPT_CREATE") from None
    try:
        view = memoryview(data)
        while view:
            count = os.write(fd, view)
            if count <= 0:
                raise AuditFailure("E_RECEIPT_WRITE")
            view = view[count:]
        os.fsync(fd)
    finally:
        os.close(fd)
    dir_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        plan_raw = _read_cli_small(args.plan, cap=MAX_JSON_BYTES)
        if len(plan_raw) > MAX_JSON_BYTES or hashlib.sha256(plan_raw).hexdigest() != args.expected_plan_sha256:
            raise AuditFailure("E_PLAN_IDENTITY")
        plan = strict_json(plan_raw)
        if (not isinstance(plan, dict) or plan.get("schema") != "yuformer-sft-mask-fidelity-plan-v1"
                or plan.get("execution_authorized") is not True or not args.execute):
            raise AuditFailure("E_EXECUTION_NOT_AUTHORIZED")
        production_api = load_production_api(args.repo_root, plan["production_source_pins"])
        selection_raw = _read_cli_small(args.selection, cap=MAX_JSON_BYTES)
        if len(selection_raw) > MAX_JSON_BYTES:
            raise AuditFailure("E_SELECTION_SIZE")
        if hashlib.sha256(selection_raw).hexdigest() != plan.get("selection_sha256"):
            raise AuditFailure("E_SELECTION_IDENTITY")
        selection = strict_json(selection_raw)
        if not isinstance(selection, dict) or selection.get("schema") != "yuformer-sft-mask-audit-bundle-v1":
            raise AuditFailure("E_SELECTION_SCHEMA")
        if selection.get("production_source_pins") != plan["production_source_pins"]:
            raise AuditFailure("E_SELECTION_PRODUCTION_PINS")
        if selection.get("manifest_sha256") != plan.get("manifest_sha256"):
            raise AuditFailure("E_SELECTION_MANIFEST_BINDING")
        if selection.get("manifest_path") != plan.get("manifest_path"):
            raise AuditFailure("E_SELECTION_MANIFEST_PATH")
        allowed_sources = plan.get("allowed_source_artifacts")
        if not isinstance(allowed_sources, list) or not allowed_sources:
            raise AuditFailure("E_PLAN_SOURCE_SCOPE")
        selectors = selection.get("selectors")
        if not isinstance(selectors, list) or not 1 <= len(selectors) <= MAX_SELECTED_ROWS:
            raise AuditFailure("E_SELECTION_BUNDLE_SIZE")
        if str(args.output.absolute()) != plan.get("output_path"):
            raise AuditFailure("E_OUTPUT_PATH_BINDING")
        token_pin = selection.get("tokenizer_file")
        if (not isinstance(token_pin, dict) or token_pin.get("path") != plan.get("tokenizer_path")
                or token_pin.get("sha256") != plan.get("tokenizer_sha256")
                or token_pin.get("bytes") != plan.get("tokenizer_bytes")):
            raise AuditFailure("E_SELECTION_TOKENIZER_SCOPE")
        preflight_bundle(selection, plan, production_api)
        preflight_output(plan.get("output_path"), selection)
        tokenizer, binding = load_tokenizer_asset(selection["tokenizer_file"])
        # The bundle manifest identity was verified above against the plan and
        # preflighted before tokenizer loading. Use that verified value as the
        # baseline for every selector, including the first one.
        manifest_hash = plan.get("manifest_sha256")
        if not _sha(manifest_hash):
            raise AuditFailure("E_SELECTION_MANIFEST_BINDING")
        results = []
        first_selector = True
        for selector in selectors:
            if not isinstance(selector, dict):
                raise AuditFailure("E_SELECTION_BUNDLE_ENTRY")
            if selector.get("production_source_pins") != selection["production_source_pins"]:
                raise AuditFailure("E_SELECTION_PRODUCTION_PINS")
            source_line = selector.get("source_line")
            if not isinstance(source_line, dict) or not any(
                    isinstance(item, dict)
                    and (source_line.get("path"), source_line.get("bytes"), source_line.get("sha256"))
                    == (item.get("path"), item.get("bytes"), item.get("sha256"))
                    for item in allowed_sources):
                raise AuditFailure("E_SELECTION_SOURCE_SCOPE")
            selector_manifest = selector.get("manifest_file")
            if not isinstance(selector_manifest, dict) or not _sha(selector_manifest.get("sha256")):
                raise AuditFailure("E_SELECTION_MANIFEST_PIN")
            if selector_manifest.get("path") != plan.get("manifest_path"):
                raise AuditFailure("E_SELECTION_MANIFEST_PATH")
            if first_selector:
                if selector_manifest["sha256"] != manifest_hash:
                    raise AuditFailure("E_SELECTION_MANIFEST_PATH")
                first_selector = False
            elif selector_manifest["sha256"] != manifest_hash:
                raise AuditFailure("E_SELECTION_CROSS_MANIFEST_BUNDLE")
            results.append(audit_selected(selector, tokenizer=tokenizer, tokenizer_binding=binding,
                                          production_api=production_api))
        result = {
            "schema": "yuformer-sft-mask-fidelity-bundle-result-v1",
            "status": "MATCH_SELECTED_ROWS_ONLY",
            "training_release": "NOT_ISSUED", "release": False,
            "semantic_answer_correctness_evaluated": False,
            "population_coverage": False,
            "selected_rows": len(results),
            "manifest_sha256": manifest_hash,
            "plan_sha256": args.expected_plan_sha256,
            "results": results,
        }
        write_receipt_once(args.output, result)
        return 0
    except AuditFailure as exc:
        print(json.dumps({"status": "FAIL", "failure_code": exc.code,
                          "training_release": "NOT_ISSUED", "release": False}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

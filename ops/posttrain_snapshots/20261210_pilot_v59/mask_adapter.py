"""Selector-to-mask-auditor adapter, source-only candidate.

The adapter binds a selector locator to the exact selected canonical source
row and packed roster row, then emits the V3 mask-audit bundle format. It does
not evaluate answer correctness, teacher truth, rights, or release eligibility.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from typing import Any


SCHEMA = "yuformer-sft-mask-pilot-adapter-result-v1"
SELECTOR_SCHEMA = "yuformer-sft-pilot-selector-receipt-v1"
V3_SELECTION_SCHEMA = "yuformer-sft-mask-audit-selection-v1"
V3_BUNDLE_SCHEMA = "yuformer-sft-mask-audit-bundle-v1"
MAX_SELECTOR_BYTES = 1 << 20
MAX_MANIFEST_BYTES = 1 << 20
MAX_SOURCE_LINE_BYTES = 8 << 20
MAX_PACK_LINE_BYTES = 1 << 20
MAX_PACK_RECORD_FILE_BYTES = 2 << 30
MAX_TOKENIZER_BYTES = 256 << 20
MAX_SELECTED_ROWS = 24
MAX_SCOPE_SELECTOR_ROWS = 256
MAX_SOURCE_READ_BYTES = MAX_SELECTED_ROWS * MAX_SOURCE_LINE_BYTES
MAX_ROSTER_READ_BYTES = MAX_SELECTED_ROWS * MAX_PACK_LINE_BYTES
MAX_TOTAL_LOGICAL_READ_BYTES = 1536 << 20
MAX_V3_SELECTION_BYTES = 1 << 20
MAX_PRIVATE_RECEIPT_BYTES = 4 << 20
HEX64 = re.compile(r"^[0-9a-f]{64}$")
STAT_KEYS = ("device", "inode", "bytes", "mode", "nlink", "mtime_ns", "ctime_ns")
ARRAY_FILES = {"tokens": "tokens.u32", "targets": "targets.i32",
               "boundaries": "boundaries.u32", "offsets": "offsets.u64"}


class AdapterFailure(RuntimeError):
    """Stable content-free adapter failure."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _fail(condition: bool, code: str) -> None:
    if not condition:
        raise AdapterFailure(code)


def _int(value: Any, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _sha(value: Any) -> bool:
    return isinstance(value, str) and HEX64.fullmatch(value) is not None


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AdapterFailure("E_JSON_DUPLICATE_KEY")
        result[key] = value
    return result


def _constant(_value: str) -> None:
    raise AdapterFailure("E_JSON_NONFINITE")


def _float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise AdapterFailure("E_JSON_NONFINITE")
    return parsed


def strict_json(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=_pairs,
                          parse_constant=_constant, parse_float=_float)
    except AdapterFailure:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError):
        raise AdapterFailure("E_JSON_INVALID") from None


def _identity(st: os.stat_result) -> dict[str, int]:
    return {"device": int(st.st_dev), "inode": int(st.st_ino), "bytes": int(st.st_size),
            "mode": int(stat.S_IMODE(st.st_mode)), "nlink": int(st.st_nlink),
            "mtime_ns": int(st.st_mtime_ns), "ctime_ns": int(st.st_ctime_ns)}


def _pin_stat(pin: Any, cap: int) -> tuple[Path, int, str, dict[str, int]]:
    _fail(type(pin) is dict and set(pin) == {"path", "bytes", "sha256", "stat"},
          "E_PIN_SHAPE")
    path_text, size, sha, expected = pin["path"], pin["bytes"], pin["sha256"], pin["stat"]
    _fail(type(path_text) is str and Path(path_text).is_absolute(), "E_PIN_PATH")
    _fail(_int(size) and size <= cap and _sha(sha), "E_PIN_LIMIT")
    _fail(type(expected) is dict and set(expected) == set(STAT_KEYS), "E_PIN_STAT_SHAPE")
    _fail(all(_int(expected.get(key)) for key in STAT_KEYS), "E_PIN_STAT_VALUE")
    _fail(expected["bytes"] == size and expected["nlink"] == 1, "E_PIN_STAT_BINDING")
    return Path(path_text), size, sha, expected


def _path_components_no_symlink(path: Path, root: Path) -> None:
    root = root.resolve(strict=True)
    path = path.absolute()
    _fail(path == root or root in path.parents, "E_PATH_ROOT_ESCAPE")
    relative = path.relative_to(root)
    cursor = root
    for component in relative.parts:
        cursor = cursor / component
        st = cursor.lstat()
        _fail(not stat.S_ISLNK(st.st_mode), "E_PATH_SYMLINK")


def _no_symlink_ancestors(path: Path) -> None:
    cursor = Path(path.anchor)
    for component in path.parts[1:]:
        cursor = cursor / component
        st = cursor.lstat()
        _fail(not stat.S_ISLNK(st.st_mode), "E_PATH_SYMLINK")


def _open_stable(pin: dict[str, Any], cap: int, *, root: Path | None = None) -> tuple[int, Path, dict[str, int]]:
    path, size, _sha_value, expected = _pin_stat(pin, cap)
    try:
        before = path.lstat()
    except OSError:
        raise AdapterFailure("E_STAT_BEFORE") from None
    _fail(stat.S_ISREG(before.st_mode) and not stat.S_ISLNK(before.st_mode), "E_NOT_REGULAR")
    _fail(_identity(before) == expected and before.st_size == size, "E_STAT_PIN")
    try:
        _no_symlink_ancestors(path)
    except AdapterFailure:
        raise
    except OSError:
        raise AdapterFailure("E_PATH_COMPONENT") from None
    if root is not None:
        try:
            _path_components_no_symlink(path, root)
        except AdapterFailure:
            raise
        except OSError:
            raise AdapterFailure("E_PATH_COMPONENT") from None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = -1
    try:
        fd = os.open(path, flags)
        opened = os.fstat(fd)
        _fail(stat.S_ISREG(opened.st_mode) and _identity(opened) == expected,
              "E_FD_STAT_PIN")
        return fd, path, expected
    except AdapterFailure:
        if fd >= 0:
            os.close(fd)
        raise
    except OSError:
        if fd >= 0:
            os.close(fd)
        raise AdapterFailure("E_OPEN_FAILED") from None
    except BaseException:
        if fd >= 0:
            os.close(fd)
        raise


def _check_stable(fd: int, path: Path, expected: dict[str, int]) -> None:
    try:
        fd_st = os.fstat(fd)
        path_st = path.lstat()
    except OSError:
        raise AdapterFailure("E_STAT_AFTER") from None
    _fail(stat.S_ISREG(fd_st.st_mode) and not stat.S_ISLNK(path_st.st_mode)
          and _identity(fd_st) == expected and _identity(path_st) == expected,
          "E_STAT_CHANGED")


def _pread(fd: int, offset: int, length: int, total_bytes: int, cap: int) -> bytes:
    _fail(_int(offset) and _int(length, 1) and length <= cap
          and offset <= total_bytes and length <= total_bytes - offset, "E_RANGE_BOUNDS")
    parts: list[bytes] = []
    cursor, remaining = offset, length
    while remaining:
        try:
            part = os.pread(fd, min(remaining, 1 << 20), cursor)
        except OSError:
            raise AdapterFailure("E_PREAD_IO") from None
        _fail(bool(part), "E_PREAD_SHORT")
        parts.append(part)
        cursor += len(part)
        remaining -= len(part)
    return b"".join(parts)


def _read_small(pin: dict[str, Any], cap: int) -> tuple[bytes, dict[str, Any]]:
    path, size, expected_sha, expected_identity = _pin_stat(pin, cap)
    fd, opened_path, identity = _open_stable(pin, cap)
    try:
        raw = _pread(fd, 0, size, size, cap) if size else b""
        _fail(hashlib.sha256(raw).hexdigest() == expected_sha, "E_SMALL_SHA")
        _check_stable(fd, opened_path, identity)
        return raw, {"path": str(path), "bytes": size, "sha256": expected_sha,
                     "stat": identity}
    finally:
        os.close(fd)


def _source_path(source_root: Path, relative: Any, stage: str, split: str,
                 source_id_sha256: str) -> tuple[Path, str]:
    _fail(type(relative) is str and "\\" not in relative, "E_SOURCE_RELATIVE")
    posix = PurePosixPath(relative)
    parts = posix.parts
    _fail(not posix.is_absolute() and len(parts) == 5 and parts[0] == "sft"
          and parts[1] == stage and parts[2] == split and ".." not in parts
          and str(posix) == relative and _sha(source_id_sha256)
          and hashlib.sha256(parts[3].encode("utf-8")).hexdigest() == source_id_sha256,
          "E_SOURCE_RELATIVE_BINDING")
    try:
        _fail(not stat.S_ISLNK(source_root.lstat().st_mode), "E_SOURCE_ROOT_SYMLINK")
        root = source_root.resolve(strict=True)
    except AdapterFailure:
        raise
    except (OSError, RuntimeError):
        raise AdapterFailure("E_SOURCE_ROOT_PATH") from None
    return root.joinpath(*parts), parts[3]


def _make_stat_pin(path: Path, size: int, sha: str, cap: int,
                   *, root: Path | None = None) -> tuple[dict[str, Any], int]:
    _fail(_sha(sha) and _int(size) and size <= cap, "E_STAT_PIN_BOUNDS")
    fd = -1
    try:
        try:
            expected_identity = _identity(path.lstat())
        except OSError:
            raise AdapterFailure("E_STAT_BEFORE") from None
        fd, opened_path, identity = _open_stable({"path": str(path), "bytes": size,
                         "sha256": sha, "stat": expected_identity}, cap, root=root)
        return {"path": str(path), "bytes": size, "sha256": sha, "stat": identity}, fd
    except AdapterFailure:
        raise


def _record_source_binding(record: Any, *, expected_selector_sample_id: str,
                           expected_source_id_sha: str, source_id_segment: str,
                           stage: str, split: str) -> dict[str, str]:
    _fail(type(record) is dict, "E_SOURCE_RECORD_TYPE")
    sample_id = record.get("sample_id")
    metadata = record.get("metadata")
    _fail(type(sample_id) is str and sample_id and "\x00" not in sample_id,
          "E_SAMPLE_ID_TYPE")
    # Selector sample_id_sha256 is the canonical 64-hex sample_id itself:
    # producer stores bytes.fromhex(sample_id) and serializes .hex(). V3 uses
    # sha256(sample_id UTF-8) for its independent bundle key. Preserve both.
    _fail(sample_id == expected_selector_sample_id and _sha(sample_id),
          "E_SELECTOR_SAMPLE_ID_BINDING")
    source_id = metadata.get("source_id")
    upstream_asset_sha = metadata.get("source_asset_sha256")
    use = metadata.get("use")
    _fail(type(source_id) is str and source_id and "\x00" not in source_id,
          "E_SOURCE_ID_TYPE")
    source_id_sha = hashlib.sha256(source_id.encode("utf-8")).hexdigest()
    _fail(source_id_sha == expected_source_id_sha and source_id == source_id_segment,
          "E_SOURCE_ID_BINDING")
    _fail(_sha(upstream_asset_sha), "E_ROW_ASSET_IDENTITY_MISSING")
    _fail(type(use) is str and use in {"sft", "sft_math", "sft_code", "sft_bilingual"},
          "E_SELECTED_ROW_NOT_SFT_USE")
    _fail(record.get("split") == split, "E_ROW_SPLIT_BINDING")
    _fail(type(record.get("source")) is str and record["source"], "E_ROW_SOURCE_FIELD")
    _fail(type(record.get("source_revision")) is str and record["source_revision"],
          "E_ROW_REVISION_FIELD")
    _fail(type(record.get("license")) is str and record["license"], "E_ROW_LICENSE_FIELD")
    _fail(stage in {"8k", "32k"}, "E_STAGE_UNSUPPORTED")
    return {"selector_sample_id": expected_selector_sample_id,
            "v3_sample_id_sha256": hashlib.sha256(sample_id.encode("utf-8")).hexdigest(),
            "source_id_sha256_from_row": source_id_sha,
            "upstream_asset_sha256_from_row": upstream_asset_sha,
            "row_use": use, "row_split": split}


def _selected_scope(selector: dict[str, Any], scope_key: str) -> list[dict[str, Any]]:
    _fail(type(selector) is dict
          and selector.get("schema") == SELECTOR_SCHEMA
          and selector.get("status") == "PILOT_SELECTION_AND_LOCATORS_ONLY_NOT_RELEASE"
          and selector.get("release_authorized") is False
          and selector.get("formal_training_release") is False
          and selector.get("release_gates") == "NOT_EVALUATED"
          and selector.get("source_payloads_read") is False
          and selector.get("pack_contents_read") is False
          and selector.get("tokenizer_or_database_read") is False,
          "E_SELECTOR_STATUS")
    scopes = selector.get("scopes")
    _fail(type(scopes) is list and len(scopes) > 0, "E_SELECTOR_SCOPES")
    matches = [item for item in scopes if type(item) is dict and item.get("scope") == scope_key]
    _fail(len(matches) == 1, "E_SELECTOR_SCOPE_BINDING")
    selected = matches[0].get("selected")
    _fail(type(selected) is list and 1 <= len(selected) <= MAX_SCOPE_SELECTOR_ROWS,
          "E_SELECTED_COUNT")
    total_selected = selector.get("total_selected")
    _fail(_int(total_selected) and total_selected == sum(
        len(x.get("selected", [])) if type(x) is dict and type(x.get("selected")) is list else -1
        for x in scopes), "E_SELECTOR_TOTAL")
    _fail(_int(selector.get("total_selected_cap"), 1) and total_selected <= selector["total_selected_cap"],
          "E_SELECTOR_TOTAL_CAP")
    return selected


def _predeclared_subset(selected: list[dict[str, Any]], requested: Any) -> list[dict[str, Any]]:
    """Select an exact bounded subset without editing selector rows or locators."""
    _fail(type(requested) is list and 1 <= len(requested) <= MAX_SELECTED_ROWS,
          "E_PREDECLARED_SUBSET_COUNT")
    _fail(all(_sha(value) for value in requested), "E_PREDECLARED_SUBSET_ID")
    _fail(len(set(requested)) == len(requested), "E_PREDECLARED_SUBSET_DUPLICATE")
    by_id: dict[str, dict[str, Any]] = {}
    for row in selected:
        _fail(type(row) is dict and _sha(row.get("sample_id_sha256")),
              "E_SELECTOR_ROW_SHAPE")
        sample_id = row["sample_id_sha256"]
        _fail(sample_id not in by_id, "E_SELECTOR_DUPLICATE_SAMPLE")
        by_id[sample_id] = row
    _fail(all(sample_id in by_id for sample_id in requested),
          "E_PREDECLARED_ID_NOT_IN_SCOPE")
    # Preserve the immutable selector's order and the exact original row objects.
    requested_set = set(requested)
    result = [row for row in selected if row["sample_id_sha256"] in requested_set]
    _fail(len(result) == len(requested), "E_PREDECLARED_SCOPE_CARDINALITY")
    return result


def prepare_bundle(*, selector_output_pin: dict[str, Any], selector_output_sha256: str,
                   expected_selector_plan_sha256: str,
                   expected_producer_receipt_sha256: str,
                   scope_key: str, selected_sample_ids: list[str], source_root: Path,
                   manifest_file_pin: dict[str, Any], tokenizer_file_pin: dict[str, Any],
                   production_source_pins: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate one pinned selector scope into the frozen V3 bundle format.

    Reads the selector output and small pack manifest in full. For each selected
    row it preads exactly one source JSONL line and one pack-record line to bind
    the locator to row-level metadata. V3 subsequently preads those same ranges
    again; the plan budgets both reads. The canonical source file's full SHA is
    inherited from the selector's verified catalog and is never claimed as
    recomputed here. Each selected range SHA is computed from the actual bytes.
    """
    _fail(_sha(selector_output_sha256) and _sha(expected_selector_plan_sha256)
          and _sha(expected_producer_receipt_sha256), "E_SELECTOR_EVIDENCE_PIN")
    _fail(selector_output_pin.get("sha256") == selector_output_sha256,
          "E_SELECTOR_OUTPUT_EXPECTED_SHA")
    selector_raw, selector_pin = _read_small(selector_output_pin, MAX_SELECTOR_BYTES)
    selector = strict_json(selector_raw)
    _fail(type(selector) is dict and selector.get("plan_sha256") == expected_selector_plan_sha256
          and selector.get("producer_receipt_sha256") == expected_producer_receipt_sha256,
          "E_SELECTOR_LINEAGE")
    stage, split = scope_key.split("/", 1) if "/" in scope_key else ("", "")
    _fail(stage in {"8k", "32k"} and split in {"train", "validation", "test"},
          "E_SCOPE_KEY")
    scope_selected = _selected_scope(selector, scope_key)
    selected = _predeclared_subset(scope_selected, selected_sample_ids)
    _fail(type(production_source_pins) is dict and production_source_pins,
          "E_PRODUCTION_SOURCE_PINS")

    manifest_raw, manifest_pin = _read_small(manifest_file_pin, MAX_MANIFEST_BYTES)
    manifest = strict_json(manifest_raw)
    _fail(type(manifest) is dict and manifest.get("split") == split,
          "E_MANIFEST_SCOPE")
    manifest_sha = manifest_pin["sha256"]
    current_token_sha = tokenizer_file_pin.get("sha256")
    _fail(_sha(current_token_sha) and current_token_sha == manifest.get("tokenizer_sha256"),
          "E_CURRENT_TOKENIZER_DIFFERS_FROM_PACK")
    _fail(_int(tokenizer_file_pin.get("bytes"), 1)
          and tokenizer_file_pin["bytes"] <= MAX_TOKENIZER_BYTES,
          "E_TOKENIZER_LIMIT")
    token_path, token_bytes, token_sha, token_identity = _pin_stat(
        tokenizer_file_pin, MAX_TOKENIZER_BYTES)
    _check_path_identity(token_path, token_identity)

    files = manifest.get("files")
    audit_files = manifest.get("audit_files")
    _fail(type(files) is dict and set(files) == set(ARRAY_FILES)
          and type(audit_files) is dict and type(audit_files.get("pack_records.jsonl")) is dict,
          "E_MANIFEST_PACK_FILES")
    pack_info = audit_files["pack_records.jsonl"]
    pack_path = manifest_file_pin["path"]
    pack_path = Path(pack_path).parent / "pack_records.jsonl"
    pack_sha = pack_info.get("sha256")
    pack_bytes = pack_info.get("bytes")
    pack_pin, pack_fd = _make_stat_pin(pack_path, pack_bytes, pack_sha, MAX_PACK_RECORD_FILE_BYTES)
    try:
        _fail(len(selected) <= MAX_SELECTED_ROWS, "E_SELECTED_COUNT")
        selectors: list[dict[str, Any]] = []
        private_bindings: list[dict[str, Any]] = []
        seen_selector_sample_ids: set[str] = set()
        unique_sources: dict[str, dict[str, Any]] = {}
        source_bytes_read = 0
        roster_bytes_read = 0
        source_root_input = Path(source_root).absolute()
        try:
            source_root_lstat = source_root_input.lstat()
        except OSError:
            raise AdapterFailure("E_SOURCE_ROOT_STAT") from None
        _fail(stat.S_ISDIR(source_root_lstat.st_mode) and not stat.S_ISLNK(source_root_lstat.st_mode),
              "E_SOURCE_ROOT_SYMLINK")
        source_root = source_root_input.resolve(strict=True)
        for selected_row in selected:
            _fail(type(selected_row) is dict and _sha(selected_row.get("sample_id_sha256")),
                  "E_SELECTED_ROW_SHAPE")
            selector_sample_id = selected_row["sample_id_sha256"]
            _fail(selector_sample_id not in seen_selector_sample_ids, "E_SELECTED_DUPLICATE_SAMPLE")
            seen_selector_sample_ids.add(selector_sample_id)
            locator = selected_row.get("locator")
            _fail(type(locator) is dict, "E_LOCATOR_SHAPE")
            relative_parts = locator.get("source_relative", "").split("/")
            _fail(_int(locator.get("source_file_id"), 1)
                  and _int(locator.get("scope_ordinal_1based"), 1)
                  and len(relative_parts) == 5
                  and locator.get("stratum_id") == "source:" + relative_parts[3] + "|" + scope_key,
                  "E_LOCATOR_SCOPE_IDENTITY")
            source_path, source_id_segment = _source_path(
                source_root, locator.get("source_relative"), stage, split,
                locator.get("source_id_sha256"))
            source_size = locator.get("source_file_bytes")
            source_sha_inherited = locator.get("source_file_sha256")
            _fail(_int(source_size, 1) and _sha(source_sha_inherited), "E_SOURCE_FILE_INHERITED_ID")
            source_offset = locator.get("source_byte_offset")
            source_length = locator.get("source_line_bytes")
            _fail(_int(source_offset) and _int(source_length, 1)
                  and source_length <= MAX_SOURCE_LINE_BYTES
                  and source_offset <= source_size and source_length <= source_size - source_offset,
                  "E_SOURCE_RANGE_BOUNDS")
            source_file_pin, source_fd = _make_stat_pin(
                source_path, source_size, source_sha_inherited, 1 << 40, root=source_root)
            try:
                source_raw = _pread(source_fd, source_offset, source_length,
                                    source_file_pin["bytes"], MAX_SOURCE_LINE_BYTES)
                source_line_sha = hashlib.sha256(source_raw).hexdigest()
                _fail(source_raw.endswith(b"\n"), "E_SOURCE_LINE_TERMINATOR")
                source_record = strict_json(source_raw[:-1])
                row_binding = _record_source_binding(
                    source_record, expected_selector_sample_id=selector_sample_id,
                    expected_source_id_sha=locator["source_id_sha256"],
                    source_id_segment=source_id_segment, stage=stage, split=split)
                _check_stable(source_fd, source_path, source_file_pin["stat"])
            finally:
                os.close(source_fd)
            source_bytes_read += source_length
            _fail(source_bytes_read <= MAX_SOURCE_READ_BYTES, "E_SOURCE_TOTAL_CAP")
            source_pin = {**source_file_pin, "offset": source_offset, "length": source_length,
                          "line_sha256": source_line_sha, "sample_id": source_record["sample_id"],
                          "ordinal": locator.get("scope_ordinal_1based")}

            pack_offset, pack_length = locator.get("roster_line_byte_offset"), locator.get("roster_line_bytes")
            _fail(_int(pack_offset) and _int(pack_length, 1) and pack_length <= MAX_PACK_LINE_BYTES
                  and pack_offset <= pack_bytes and pack_length <= pack_bytes - pack_offset,
                  "E_ROSTER_RANGE_BOUNDS")
            pack_raw = _pread(pack_fd, pack_offset, pack_length, pack_bytes, MAX_PACK_LINE_BYTES)
            pack_line_sha = hashlib.sha256(pack_raw).hexdigest()
            _fail(pack_raw.endswith(b"\n"), "E_ROSTER_LINE_TERMINATOR")
            pack_record = strict_json(pack_raw[:-1])
            pack_index = locator.get("pack_index_0based")
            sample_index = locator.get("sample_index_0based")
            _fail(type(pack_record) is dict and pack_record.get("padding_only") is False
                  and type(pack_record.get("sample_ids")) is list
                  and _int(pack_index) and _int(sample_index)
                  and pack_record.get("pack") == pack_index
                  and sample_index < len(pack_record["sample_ids"])
                  and pack_record["sample_ids"][sample_index] == source_record["sample_id"],
                  "E_ROSTER_SAMPLE_BINDING")
            roster_bytes_read += pack_length
            _fail(roster_bytes_read <= MAX_ROSTER_READ_BYTES, "E_ROSTER_TOTAL_CAP")
            roster_pin = {**pack_pin, "offset": pack_offset, "length": pack_length,
                          "line_sha256": pack_line_sha,
                          "ordinal": pack_index + 1}

            array_pins: dict[str, Any] = {}
            for key, filename in ARRAY_FILES.items():
                entry = files[key]
                _fail(type(entry) is dict and entry.get("path") == filename
                      and _int(entry.get("bytes")) and _sha(entry.get("sha256")),
                      "E_ARRAY_MANIFEST_ENTRY")
                array_path = Path(manifest_file_pin["path"]).parent / filename
                array_pins[key], array_fd = _make_stat_pin(
                    array_path, entry["bytes"], entry["sha256"], 1 << 40)
                os.close(array_fd)
            selector_spec = {
                "schema": V3_SELECTION_SCHEMA,
                "manifest_file": manifest_pin,
                "manifest_sha256": manifest_sha,
                "source_line": source_pin,
                "pack_record_line": roster_pin,
                "array_files": array_pins,
                "production_source_pins": production_source_pins,
                "sample_id_sha256": row_binding["v3_sample_id_sha256"],
                "pack_index": pack_index,
                "sample_index": sample_index,
            }
            selectors.append(selector_spec)
            unique_sources[source_path.as_posix()] = source_file_pin
            private_bindings.append({
                "selector_sample_id": selector_sample_id,
                "v3_sample_id_sha256": row_binding["v3_sample_id_sha256"],
                "source_file_sha256_inherited_from_selector": source_sha_inherited,
                "selected_source_line_sha256_computed": source_line_sha,
                "selected_source_line_bytes": source_length,
                "source_ordinal_inherited_from_selector": locator["scope_ordinal_1based"],
                "source_id_sha256_verified_from_selected_row": row_binding["source_id_sha256_from_row"],
                "upstream_asset_sha256_from_selected_row": row_binding["upstream_asset_sha256_from_row"],
                "row_use_verified": row_binding["row_use"],
                "row_split_verified": row_binding["row_split"],
                "pack_record_file_sha256_inherited_from_manifest": pack_sha,
                "selected_pack_record_line_sha256_computed": pack_line_sha,
                "pack_index": pack_index,
                "sample_index": sample_index,
            })
        _check_stable(pack_fd, pack_path, pack_pin["stat"])
    finally:
        os.close(pack_fd)

    _check_stable(token_fd := _open_for_stability(token_path, token_bytes, token_sha, token_identity),
                  token_path, token_identity)
    os.close(token_fd)

    bundle = {
        "schema": V3_BUNDLE_SCHEMA,
        "manifest_path": manifest_pin["path"],
        "manifest_sha256": manifest_sha,
        "manifest_file": manifest_pin,
        "production_source_pins": production_source_pins,
        "tokenizer_file": {"path": str(token_path), "bytes": token_bytes,
                            "sha256": token_sha, "stat": token_identity},
        "selectors": selectors,
    }
    source_pass_bytes = source_bytes_read * 2
    roster_pass_bytes = roster_bytes_read * 2
    tokenizer_reads = 2 * token_bytes
    declared_upper_bound = (selector_pin["bytes"] + (len(selectors) + 2) * manifest_pin["bytes"]
                            + source_pass_bytes + roster_pass_bytes + tokenizer_reads
                            + len(selectors) * 512_000 + 65_536)
    _fail(declared_upper_bound <= MAX_TOTAL_LOGICAL_READ_BYTES, "E_TOTAL_LOGICAL_READ_CAP")
    bundle_bytes = (json.dumps(bundle, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    _fail(len(bundle_bytes) <= MAX_V3_SELECTION_BYTES, "E_V3_SELECTION_OUTPUT_CAP")
    private_receipt = {
        "schema": SCHEMA,
        "status": "PREPARED_FOR_MASK_AUDIT_NOT_EXECUTED",
        "adapter_selected_payload_read": True,
        "selector_stage_had_source_payload_read": False,
        "release": False,
        "training_release": "NOT_ISSUED",
        "teacher_truth_evaluated": False,
        "semantic_answer_correctness_evaluated": False,
        "population_coverage": False,
        "selector_output_sha256": selector_pin["sha256"],
        "selector_plan_sha256": expected_selector_plan_sha256,
        "producer_receipt_sha256": expected_producer_receipt_sha256,
        "predeclared_scope_key": scope_key,
        "predeclared_selected_sample_ids": [row["sample_id_sha256"] for row in selected],
        "predeclared_selection_policy": "caller-supplied exact subset; validated against immutable selector rows before source/roster pread; selector ordering and locator fields retained",
        "source_file_sha256_semantics": "inherited selector-catalog full-file SHA; not recomputed by selected-range reads",
        "source_ordinal_semantics": "inherited selector scope ordinal; line count is not recomputed by bounded pread",
        "sample_id_semantics": "selector sample_id_sha256 is the original 64-hex sample_id; V3 sample_id_sha256 is SHA-256 of that text, recomputed separately",
        "selected_range_sha_semantics": "computed from exact bounded pread bytes, including newline",
        "current_tokenizer_pin_sha256": token_sha,
        "historical_manifest_tokenizer_sha256": manifest.get("tokenizer_sha256"),
        "declared_tokenizer_pin_matches_manifest": token_sha == manifest.get("tokenizer_sha256"),
        "tokenizer_file_sha_recomputed_by_adapter": False,
        "tokenizer_file_sha_recomputed_by_v3_before_load": True,
        "counts": {"selected_rows": len(selectors), "source_range_bytes_first_pass": source_bytes_read,
                   "roster_range_bytes_first_pass": roster_bytes_read,
                   "source_and_roster_second_pass_by_v3_bytes": source_pass_bytes + roster_pass_bytes},
        "logical_read_upper_bound_bytes": declared_upper_bound,
        "v3_plan_template": {
            "schema": "yuformer-sft-mask-fidelity-plan-v1",
            "execution_authorized": False,
            "output_path": None,
            "candidate_worker_path": "worker.py",
            "candidate_worker_sha256": "b7464b9df8db1f737e1c9563214cf6b04f219ea1c8a1ac04dfa8b5f1f2a13be8",
            "candidate_tests_path": "test_mask_fidelity.py",
            "candidate_tests_sha256": "16b7f9a8b0d0bc2314210147b0404c410c2b9aec78271f1a49b9f6943ac664be",
            "selection_sha256": hashlib.sha256(bundle_bytes).hexdigest(),
            "manifest_path": manifest_pin["path"],
            "manifest_sha256": manifest_sha,
            "tokenizer_path": str(token_path),
            "tokenizer_sha256": token_sha,
            "tokenizer_bytes": token_bytes,
            "allowed_source_artifacts": [
                {"path": source["path"], "bytes": source["bytes"], "sha256": source["sha256"]}
                for source in sorted(unique_sources.values(), key=lambda item: item["path"])
            ],
            "production_source_pins": production_source_pins,
        },
        "limits": {"selected_rows_max": MAX_SELECTED_ROWS,
                   "source_line_bytes_max": MAX_SOURCE_LINE_BYTES,
                   "pack_record_line_bytes_max": MAX_PACK_LINE_BYTES,
                   "source_total_first_pass_bytes_max": MAX_SOURCE_READ_BYTES,
                   "roster_total_first_pass_bytes_max": MAX_ROSTER_READ_BYTES,
                   "total_logical_read_bytes_max": MAX_TOTAL_LOGICAL_READ_BYTES},
        "private_selected_bindings": private_bindings,
        "v3_bundle": bundle,
    }
    receipt_bytes = (json.dumps(private_receipt, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    _fail(len(receipt_bytes) <= MAX_PRIVATE_RECEIPT_BYTES, "E_PRIVATE_RECEIPT_CAP")
    return bundle, private_receipt


def _check_path_identity(path: Path, expected: dict[str, int]) -> None:
    try:
        st = path.lstat()
    except OSError:
        raise AdapterFailure("E_STAT_PATH") from None
    _fail(stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode)
          and _identity(st) == expected, "E_STAT_PATH_PIN")


def _open_for_stability(path: Path, size: int, sha: str,
                        expected: dict[str, int]) -> int:
    fd = -1
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_CLOEXEC", 0))
        _fail(stat.S_ISREG(os.fstat(fd).st_mode)
              and _identity(os.fstat(fd)) == expected, "E_FD_STAT_PIN")
        return fd
    except BaseException:
        if fd >= 0:
            os.close(fd)
        raise

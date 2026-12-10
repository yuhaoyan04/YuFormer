"""One-pass, hash-only semantic sampling-frame producer candidate.

Prepare-only: no source payload is decoded. The existing prompt-family index is read
once through SQLite; six packed identity rosters supply true sample IDs by scope ordinal.
This module never reads packed arrays or issues release approval.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import shutil
from typing import Any, Iterator

SCHEMA = "yuformer-sft-hash-frame-producer-plan-v2"
RECEIPT_SCHEMA = "yuformer-sft-hash-frame-producer-receipt-v3"
FRAME_SCHEMA = "yuformer-sft-semantic-frame-row-v1"
POINTER_SCHEMA = "yuformer-sft-semantic-pointer-row-v3"
SOURCE_FILE_CATALOG_SCHEMA = "yuformer-sft-source-file-pointer-catalog-v1"
SCOPE_KEYS = tuple((stage, split) for stage in ("8k", "32k")
                   for split in ("train", "validation", "test"))
SPLIT_MASK = {"train": 1, "validation": 2, "test": 4}
SHA = re.compile(r"^[0-9a-f]{64}$")
HEX_ID = SHA
MAX_PLAN_BYTES = 1 << 20
MAX_SMALL_INPUT_BYTES = 16 << 20
MAX_BINDER_RECEIPT_BYTES = 4 << 20
MAX_SCOPE_BINDINGS_BYTES = 2 << 20
MAX_REGISTRY_BYTES = 4 << 20
MAX_RIGHTS_INVENTORY_BYTES = 1 << 20
MAX_CURATION_OUTPUTS = 128 << 20
MAX_ROSTER_BYTES = 128 << 20
MAX_JSONL_LINE_BYTES = 8 << 20
MAX_INDEX_BYTES = 512 << 20
MAX_PROMPT_ROWS = 5_000_000
MAX_SCRATCH_BYTES = 512 << 20
SCRATCH_JOURNAL_RESERVE_BYTES = 64 << 20
MAX_SQLITE_CACHE_BYTES = 32 << 20
MAX_OUTPUT_TOTAL_BYTES = 2 << 30
MAX_OUTPUT_FILE_BYTES = 1 << 30
MAX_POINTER_SHARD_BYTES = 64 << 20


class FrameBuildError(ValueError):
    pass


def _need(ok: bool, code: str) -> None:
    if not ok:
        raise FrameBuildError(code)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _valid_sha(value: Any) -> bool:
    return type(value) is str and SHA.fullmatch(value) is not None


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise FrameBuildError("E_DUPLICATE_JSON_KEY")
        out[key] = value
    return out


def _reject_constant(value):
    raise FrameBuildError("E_NONFINITE_JSON")


def _loads(raw: bytes, code: str):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs,
                          parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FrameBuildError(code) from exc


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _ident(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mode, st.st_nlink,
            st.st_mtime_ns, st.st_ctime_ns)


def _read_pinned(path: str | Path, expected_sha: str, cap: int, code: str) -> tuple[bytes, tuple[int, ...]]:
    _need(_valid_sha(expected_sha), "E_EXPECTED_SHA")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_CLOEXEC", 0))
    try:
        before = os.fstat(fd)
        _need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1
              and before.st_size <= cap, code + "_PRE")
        chunks, total, digest = [], 0, hashlib.sha256()
        while True:
            block = os.read(fd, min(1 << 20, cap + 1 - total))
            if not block:
                break
            total += len(block)
            _need(total <= cap, code + "_GROW")
            digest.update(block)
            chunks.append(block)
        after = os.fstat(fd)
        _need(_ident(before) == _ident(after) and total == before.st_size, code + "_CHANGED")
        _need(digest.hexdigest() == expected_sha, code + "_SHA")
        return b"".join(chunks), _ident(after)
    finally:
        os.close(fd)


def _load_json(path: str, digest: str, cap: int, code: str) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, identity = _read_pinned(path, digest, cap, code)
    value = _loads(raw, code + "_JSON")
    _need(type(value) is dict, code + "_SHAPE")
    return value, {"path": path, "bytes": len(raw), "sha256": digest,
                   "stat_identity": list(identity)}


def _check_plan(plan: Any) -> None:
    need = {"schema", "status", "curation_status", "binder_receipt", "scope_bindings",
            "source_policy_registry", "source_use_rights_inventory", "index_audit_receipt",
            "audit_outer_receipt", "family_index", "scopes",
            "scratch_bytes_cap", "output_total_bytes_cap", "output_dir", "resource_admission"}
    _need(type(plan) is dict and set(plan) == need, "E_PLAN_SCHEMA")
    _need(plan["schema"] == SCHEMA and plan["status"] == "PREPARED_HASH_FRAME_ONLY",
          "E_PLAN_STATUS")
    for key, cap in (("curation_status", MAX_SMALL_INPUT_BYTES),
                     ("binder_receipt", MAX_BINDER_RECEIPT_BYTES),
                     ("scope_bindings", MAX_SCOPE_BINDINGS_BYTES),
                     ("source_policy_registry", MAX_REGISTRY_BYTES),
                     ("source_use_rights_inventory", MAX_RIGHTS_INVENTORY_BYTES),
                     ("index_audit_receipt", MAX_SMALL_INPUT_BYTES),
                     ("audit_outer_receipt", MAX_SMALL_INPUT_BYTES),
                     ("family_index", MAX_INDEX_BYTES)):
        value = plan[key]
        _need(type(value) is dict and set(value) == {"path", "bytes", "sha256"}, "E_INPUT_SPEC_" + key)
        _need(type(value["path"]) is str and value["path"], "E_INPUT_PATH_" + key)
        _need(type(value["bytes"]) is int and 0 <= value["bytes"] <= cap, "E_INPUT_BYTES_" + key)
        _need(_valid_sha(value["sha256"]), "E_INPUT_SHA_" + key)
    _need(plan["family_index"]["bytes"] <= MAX_INDEX_BYTES, "E_INDEX_BYTES_CAP")
    _need(type(plan["scratch_bytes_cap"]) is int and 1 <= plan["scratch_bytes_cap"] <= MAX_SCRATCH_BYTES,
          "E_SCRATCH_CAP")
    _need(type(plan["output_total_bytes_cap"]) is int
          and 1 <= plan["output_total_bytes_cap"] <= MAX_OUTPUT_TOTAL_BYTES,
          "E_OUTPUT_CAP")
    _need(type(plan["output_dir"]) is str and plan["output_dir"], "E_OUTPUT_DIR")
    _need(plan["resource_admission"] == {
        "raw_headroom_min_bytes": 17 << 30,
        "effective_headroom_min_bytes": 32 << 30,
        "address_space_limit_bytes": 512 << 20,
        "owned_tree_rss_limit_bytes": 512 << 20,
        "scratch_file_limit_bytes": MAX_SCRATCH_BYTES,
        "sqlite_cache_bytes": MAX_SQLITE_CACHE_BYTES,
        "minimum_free_bytes": 3 << 30}, "E_RESOURCE_ADMISSION")
    scopes = plan["scopes"]
    _need(type(scopes) is list and len(scopes) == len(SCOPE_KEYS), "E_SCOPES_SHAPE")
    _need(all(type(x) is dict for x in scopes)
          and [(x.get("stage"), x.get("split")) for x in scopes] == list(SCOPE_KEYS),
          "E_SCOPES_ORDER")
    for scope in scopes:
        _need(type(scope) is dict and set(scope) == {
            "stage", "split", "record_count", "manifest", "roster", "source_files"},
            "E_SCOPE_SCHEMA")
        _need(type(scope["record_count"]) is int and 0 < scope["record_count"] <= MAX_PROMPT_ROWS,
              "E_SCOPE_COUNT")
        for name in ("manifest", "roster"):
            spec = scope[name]
            _need(type(spec) is dict and set(spec) == {"path", "bytes", "sha256"},
                  "E_SCOPE_INPUT_" + name)
            cap = MAX_SMALL_INPUT_BYTES if name == "manifest" else MAX_ROSTER_BYTES
            _need(type(spec["path"]) is str and spec["path"] and type(spec["bytes"]) is int
                  and 0 <= spec["bytes"] <= cap and _valid_sha(spec["sha256"]),
                  "E_SCOPE_INPUT_FIELDS_" + name)
        files = scope["source_files"]
        _need(type(files) is list and files and all(type(x) is dict for x in files),
              "E_SCOPE_SOURCE_FILES")
        _need(all(type(x.get("relative_path")) is str for x in files)
              and files == sorted(files, key=lambda x: x["relative_path"]), "E_SOURCE_FILE_ORDER")
        rows_total = 0
        previous = None
        for item in files:
            _need(type(item) is dict and set(item) == {
                "relative_path", "source_id", "rows", "bytes", "sha256"}, "E_SOURCE_FILE_SCHEMA")
            rel, source_id = item["relative_path"], item["source_id"]
            rel_parts = Path(rel).parts if type(rel) is str else ()
            _need(type(rel) is str and rel.startswith("sft/") and len(rel_parts) == 5
                  and rel_parts[1] == scope["stage"] and rel_parts[2] == scope["split"]
                  and ".." not in rel_parts and not Path(rel).is_absolute(), "E_SOURCE_RELATIVE_SCOPE")
            _need(type(source_id) is str and source_id and Path(rel).parts[3] == source_id,
                  "E_SOURCE_ID_PATH")
            _need(previous is None or previous < rel, "E_SOURCE_FILE_DUPLICATE")
            previous = rel
            _need(type(item["rows"]) is int and item["rows"] > 0
                  and type(item["bytes"]) is int and item["bytes"] > 0
                  and _valid_sha(item["sha256"]), "E_SOURCE_FILE_IDENTITY")
            rows_total += item["rows"]
        _need(rows_total == scope["record_count"], "E_SOURCE_SCOPE_COUNT")


def _load_scope_bindings(raw: bytes) -> dict[tuple[str, str], dict[str, Any]]:
    # The pinned binder receipt binds the complete JSONL artifact by path,
    # length and SHA256 before this parser runs. Its actual schema is one direct
    # binder payload per line; there is no second per-line wrapper/plan digest.
    out, rl_seen = {}, set()
    expected_fields = {
        "candidate_pack_input_identity_sha256", "candidate_pack_manifest_path",
        "candidate_pack_manifest_sha256", "candidate_pack_manifest_stat_after",
        "candidate_pack_manifest_stat_before", "missing_source_asset_sha256_rows",
        "packed_binary_contents_hashed", "packed_binary_files",
        "packed_record_roster_bytes", "packed_record_roster_matches_source_order",
        "packed_record_roster_path", "packed_record_roster_sha256",
        "packed_record_roster_stat_after", "packed_record_roster_stat_before",
        "record_count", "release_authorized", "release_gates", "scope",
        "source_asset_sha256s", "source_asset_sha256s_complete",
        "source_cohort_count", "source_order_roster_sha256", "sqlite_index_opened",
        "status", "training_uses",
    }
    for line_no, line in enumerate(raw.splitlines(), 1):
        _need(0 < len(line) <= MAX_JSONL_LINE_BYTES, "E_SCOPE_BINDING_LINE")
        row = _loads(line, f"E_SCOPE_BINDING_JSON_{line_no}")
        _need(type(row) is dict and set(row) == expected_fields,
              "E_SCOPE_BINDING_ROW_SCHEMA")
        _need(row.get("status") == "BOUND_CANDIDATE_SOURCE_ROSTER_NOT_RELEASE"
              and row.get("release_gates") == "NOT_EVALUATED"
              and row.get("release_authorized") is False
              and row.get("packed_binary_contents_hashed") is False
              and row.get("sqlite_index_opened") is False,
              "E_SCOPE_BINDING_PAYLOAD_STATUS")
        scope = row.get("scope")
        _need(type(scope) is dict, "E_SCOPE_BINDING_IDENTITY")
        stage, split = scope.get("stage"), scope.get("split")
        _need(type(stage) is str and type(split) is str, "E_SCOPE_BINDING_KEY")
        key = (stage, split)
        branch = scope.get("branch")
        if branch == "rl":
            _need(key == ("initial8k", split) and split in {"train", "validation", "test"}
                  and key not in rl_seen, "E_SCOPE_BINDING_RL_KEY")
            rl_seen.add(key)
        else:
            _need(branch == "sft" and key in SCOPE_KEYS and key not in out,
                  "E_SCOPE_BINDING_KEY")
        _need(type(row.get("record_count")) is int and row["record_count"] >= 0,
              "E_SCOPE_BINDING_COUNT")
        _need(type(row.get("source_cohort_count")) is int
              and row["source_cohort_count"] >= 0
              and type(row.get("training_uses")) is list
              and all(type(x) is str and x for x in row["training_uses"]),
              "E_SCOPE_BINDING_SOURCE_METADATA")
        _need(row.get("source_asset_sha256s_complete") is True
              and row.get("missing_source_asset_sha256_rows") == 0,
              "E_SCOPE_SOURCE_ASSET_INCOMPLETE")
        assets = row.get("source_asset_sha256s")
        _need(type(assets) is list and all(type(x) is str for x in assets)
              and assets == sorted(set(assets))
              and all(_valid_sha(x) for x in assets), "E_SCOPE_ASSET_LIST")
        _need(_valid_sha(row.get("source_order_roster_sha256")),
              "E_SCOPE_SOURCE_ORDER_SHA")
        if branch == "sft":
            _need(type(row.get("candidate_pack_input_identity_sha256")) is str
                  and _valid_sha(row["candidate_pack_input_identity_sha256"])
                  and type(row.get("candidate_pack_manifest_path")) is str
                  and bool(row["candidate_pack_manifest_path"])
                  and _valid_sha(row.get("candidate_pack_manifest_sha256"))
                  and type(row.get("candidate_pack_manifest_stat_before")) is dict
                  and row["candidate_pack_manifest_stat_before"]
                      == row.get("candidate_pack_manifest_stat_after")
                  and type(row.get("packed_record_roster_path")) is str
                  and bool(row["packed_record_roster_path"])
                  and type(row.get("packed_record_roster_bytes")) is int
                  and row["packed_record_roster_bytes"] > 0
                  and row.get("packed_record_roster_matches_source_order") is True
                  and _valid_sha(row.get("packed_record_roster_sha256"))
                  and type(row.get("packed_record_roster_stat_before")) is dict
                  and row["packed_record_roster_stat_before"]
                      == row.get("packed_record_roster_stat_after")
                  and type(row.get("packed_binary_files")) is list,
                  "E_SCOPE_BINDING_SFT_PACK_METADATA")
            out[key] = row
        else:
            _need(row.get("candidate_pack_input_identity_sha256") is None
                  and row.get("candidate_pack_manifest_path") is None
                  and row.get("candidate_pack_manifest_sha256") is None
                  and row.get("candidate_pack_manifest_stat_before") is None
                  and row.get("candidate_pack_manifest_stat_after") is None
                  and row.get("packed_record_roster_path") is None
                  and row.get("packed_record_roster_bytes") is None
                  and row.get("packed_record_roster_matches_source_order") is None
                  and row.get("packed_record_roster_sha256") is None
                  and row.get("packed_record_roster_stat_before") is None
                  and row.get("packed_record_roster_stat_after") is None
                  and row.get("packed_binary_files") == [],
                  "E_SCOPE_BINDING_RL_PACK_METADATA")
    _need(set(out) == set(SCOPE_KEYS)
          and rl_seen == {("initial8k", x) for x in ("train", "validation", "test")},
          "E_SCOPE_BINDING_COVERAGE")
    return out


def _load_registry(value: dict[str, Any]) -> dict[str, dict[str, Any]]:
    _need(value.get("schema") == "yuformer-sft-source-policy-registry-v2"
          and value.get("status") == "SOURCE_ID_STRATA_TEACHER_UNKNOWN_NOT_RELEASE", "E_REGISTRY_STATUS")
    rows = value.get("sources")
    _need(type(rows) is list and rows, "E_REGISTRY_ROWS")
    result = {}
    for row in rows:
        _need(type(row) is dict and set(row) == {
            "source_id", "source_id_sha256", "by_scope"}, "E_REGISTRY_ROW")
        source_id = row["source_id"]
        _need(type(source_id) is str and source_id and source_id not in result
              and _sha(source_id.encode("utf-8")) == row["source_id_sha256"], "E_REGISTRY_SOURCE_ID")
        by_scope = row["by_scope"]
        _need(type(by_scope) is dict and set(by_scope) == {f"{s}/{p}" for s, p in SCOPE_KEYS},
              "E_REGISTRY_SCOPE_MAP")
        for key, scope_value in by_scope.items():
            _need(type(scope_value) is dict and set(scope_value) == {"stratum_id", "teacher_status"}
                  and scope_value["stratum_id"] == f"source:{source_id}|{key}"
                  and scope_value["teacher_status"] == "unknown", "E_REGISTRY_SCOPE_VALUE")
        result[source_id] = row
    return result


def _load_rights_inventory(raw: bytes) -> dict[tuple[str, str], dict[str, Any]]:
    """Read declared source-use metadata; it is not independent license or teacher proof."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for line_no, line in enumerate(raw.splitlines(), 1):
        _need(0 < len(line) <= MAX_JSONL_LINE_BYTES, "E_RIGHTS_LINE_CAP")
        row = _loads(line, f"E_RIGHTS_JSON_{line_no}")
        _need(type(row) is dict and set(row) == {
            "license_annotation", "rows_in_selected_scope", "scope", "source",
            "source_asset_sha256", "source_id", "source_revision", "training_use"},
            "E_RIGHTS_ROW_SCHEMA")
        scope, source_id = row["scope"], row["source_id"]
        _need(type(scope) is str and scope in {f"{s}/{p}" for s, p in SCOPE_KEYS}
              and type(source_id) is str and source_id
              and _valid_sha(row["source_asset_sha256"])
              and type(row["source_revision"]) is str and row["source_revision"]
              and type(row["source"]) is str and row["source"]
              and type(row["training_use"]) is str and row["training_use"]
              and type(row["license_annotation"]) is str and row["license_annotation"]
              and type(row["rows_in_selected_scope"]) is int
              and row["rows_in_selected_scope"] >= 0, "E_RIGHTS_ROW_VALUE")
        key = (scope, source_id)
        entry = out.setdefault(key, {"assets": set(), "uses": set(), "licenses": set(),
                                     "sources": set(), "revisions": set(), "rows": set(),
                                     "asset_rows": {}})
        asset = row["source_asset_sha256"]
        signature = (asset, row["training_use"], row["license_annotation"],
                     row["source"], row["source_revision"], row["rows_in_selected_scope"])
        _need(signature not in entry["rows"], "E_RIGHTS_DUPLICATE_TUPLE")
        entry["rows"].add(signature)
        entry["assets"].add(asset)
        entry["uses"].add(row["training_use"])
        entry["licenses"].add(row["license_annotation"])
        entry["sources"].add(row["source"])
        entry["revisions"].add(row["source_revision"])
        prior_rows = entry["asset_rows"].setdefault(asset, row["rows_in_selected_scope"])
        _need(prior_rows == row["rows_in_selected_scope"], "E_RIGHTS_ASSET_ROW_COUNT_CONFLICT")
    _need(out, "E_RIGHTS_EMPTY")
    return out


def _read_roster(path: str, expected_bytes: int, expected_sha: str,
                 manifest: dict[str, Any], scope: dict[str, Any],
                 counters: dict[str, int], expected_order_sha: str) -> Iterator[dict[str, Any]]:
    audit_files = manifest.get("audit_files")
    _need(type(audit_files) is dict, "E_ROSTER_MANIFEST_AUDIT_FILES")
    entry = audit_files.get("pack_records.jsonl")
    _need(type(entry) is dict and entry.get("bytes") == expected_bytes
          and entry.get("sha256") == expected_sha
          and type(entry.get("path", "pack_records.jsonl")) is str,
          "E_ROSTER_MANIFEST_BINDING")
    resolved = (Path(scope["manifest"]["path"]).parent / entry.get("path", "pack_records.jsonl"))
    _need(resolved == Path(path), "E_ROSTER_MANIFEST_PATH")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_CLOEXEC", 0))
    try:
        before = os.fstat(fd)
        _need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1
              and before.st_size == expected_bytes <= MAX_ROSTER_BYTES, "E_ROSTER_STAT_PRE")
        stream = os.fdopen(os.dup(fd), "rb", closefd=True)
        digest, order_digest = hashlib.sha256(), hashlib.sha256()
        total, pack_number, sample_count = 0, 0, 0
        try:
            while True:
                raw = stream.readline(MAX_JSONL_LINE_BYTES + 1)
                if not raw:
                    break
                _need(len(raw) <= MAX_JSONL_LINE_BYTES, "E_ROSTER_LINE_CAP")
                line_offset = total
                total += len(raw)
                _need(total <= expected_bytes, "E_ROSTER_READ_CAP")
                digest.update(raw)
                row = _loads(raw[:-1] if raw.endswith(b"\n") else raw, "E_ROSTER_JSON")
                _need(type(row) is dict and type(row.get("pack")) is int
                      and row["pack"] == pack_number and type(row.get("padding_only")) is bool
                      and type(row.get("sample_ids")) is list, "E_ROSTER_ROW")
                padding = pack_number >= manifest["counts"]["real_packs"]
                _need(row["padding_only"] is padding and row["padding_only"] == (not row["sample_ids"]),
                      "E_ROSTER_PADDING")
                for sample_index, sample_id in enumerate(row["sample_ids"]):
                    _need(type(sample_id) is str and HEX_ID.fullmatch(sample_id) is not None,
                          "E_ROSTER_SAMPLE_ID")
                    order_digest.update(sample_id.encode("utf-8") + b"\n")
                    sample_count += 1
                    yield {"sample_id": sample_id, "pack_index_0based": pack_number,
                           "sample_index_0based": sample_index,
                           "roster_line_byte_offset": line_offset,
                           "roster_line_bytes": len(raw)}
                pack_number += 1
        finally:
            stream.close()
        after = os.fstat(fd)
        _need(_ident(before) == _ident(after) and total == expected_bytes
              and digest.hexdigest() == expected_sha, "E_ROSTER_IDENTITY")
        _need(pack_number == manifest["num_packs"] and sample_count == scope["record_count"],
              "E_ROSTER_COUNTS")
        _need(order_digest.hexdigest() == expected_order_sha, "E_ROSTER_SOURCE_ORDER_BINDING")
        counters["roster_bytes_read"] += total
        counters["roster_lines_read"] += pack_number
    finally:
        os.close(fd)


def _scope_id(stage: str, split: str) -> str:
    return f"{stage}/{split}"


def _validate_curation_scope(status: dict[str, Any], scope: dict[str, Any]) -> None:
    outputs = status.get("outputs")
    _need(type(outputs) is dict, "E_CURATION_OUTPUTS")
    for src in scope["source_files"]:
        entry = outputs.get(src["relative_path"])
        _need(type(entry) is dict and entry.get("sha256") == src["sha256"]
              and entry.get("bytes") == src["bytes"] and entry.get("rows") == src["rows"],
              "E_CURATION_SOURCE_ENTRY")


def _setup_scratch(path: Path, cap: int) -> sqlite3.Connection:
    _need(not path.exists() and not path.is_symlink(), "E_SCRATCH_EXISTS")
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA page_size=4096")
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA temp_store=FILE")
        db.execute(f"PRAGMA cache_size=-{MAX_SQLITE_CACHE_BYTES // 1024}")
        database_cap = cap - SCRATCH_JOURNAL_RESERVE_BYTES
        _need(database_cap > 0, "E_SCRATCH_CAP_TOO_SMALL")
        db.execute(f"PRAGMA max_page_count={database_cap // 4096}")
        db.execute("CREATE TABLE policy_catalog(policy_id INTEGER PRIMARY KEY, scope_id INTEGER NOT NULL, source_id_sha256 TEXT NOT NULL, stratum_id TEXT NOT NULL, teacher_status TEXT NOT NULL, candidate_asset_set_sha256 TEXT NOT NULL, UNIQUE(scope_id,source_id_sha256))")
        db.execute("CREATE TABLE file_catalog(file_id INTEGER PRIMARY KEY, scope_id INTEGER NOT NULL, relative TEXT NOT NULL, source_file_sha256 TEXT NOT NULL, source_file_bytes INTEGER NOT NULL, policy_id INTEGER NOT NULL, UNIQUE(scope_id,relative))")
        db.execute("CREATE TABLE index_rows(scope_id INTEGER NOT NULL, ordinal INTEGER NOT NULL, file_id INTEGER NOT NULL, offset INTEGER NOT NULL, length INTEGER NOT NULL, prompt_digest BLOB NOT NULL, PRIMARY KEY(scope_id,ordinal)) WITHOUT ROWID")
        db.execute("CREATE TABLE sample_rows(scope_id INTEGER NOT NULL, sample_id BLOB NOT NULL, file_id INTEGER NOT NULL, pack_index_0based INTEGER NOT NULL, sample_index_0based INTEGER NOT NULL, roster_line_byte_offset INTEGER NOT NULL, roster_line_bytes INTEGER NOT NULL, ordinal INTEGER NOT NULL, offset INTEGER NOT NULL, length INTEGER NOT NULL, prompt_digest BLOB NOT NULL, PRIMARY KEY(scope_id,sample_id)) WITHOUT ROWID")
        return db
    except BaseException:
        db.close()
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(str(path) + suffix)
            if candidate.exists():
                candidate.unlink()
        raise


def _check_scratch_bytes(path: Path, cap: int) -> None:
    total = 0
    for candidate in (path, Path(str(path) + "-journal"), Path(str(path) + "-wal"),
                      Path(str(path) + "-shm")):
        if candidate.exists():
            st = candidate.lstat()
            _need(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "E_SCRATCH_FILE_TYPE")
            total += st.st_size
    _need(total <= cap, "E_SCRATCH_TOTAL_CAP")


def _write_outputs(db: sqlite3.Connection, outdir: Path, plan: dict[str, Any],
                   inputs: dict[str, Any], counters: dict[str, int]) -> list[dict[str, Any]]:
    outdir.mkdir(mode=0o700, parents=False)
    outdir.chmod(0o700)
    results, total_output = [], 0
    registry = _load_registry(inputs["source_policy_registry"][0])
    rights_by_scope_source = inputs["source_use_rights_inventory"][0]
    scope_numeric = {_scope_id(stage, split): index
                     for index, (stage, split) in enumerate(SCOPE_KEYS)}
    for stage, split in SCOPE_KEYS:
        key = _scope_id(stage, split)
        frame_path = outdir / f"{stage}_{split}_sampling_frame.jsonl"
        candidate_path = outdir / f"{stage}_{split}_source_asset_candidates.jsonl"
        source_file_catalog_path = outdir / f"{stage}_{split}_source_file_catalog.jsonl"
        candidate_rows = []
        for source_id, registry_entry in sorted(registry.items()):
            rights_entry = rights_by_scope_source.get((key, source_id))
            if rights_entry is None:
                continue
            assets = sorted(rights_entry["assets"])
            assets_raw = _canonical(assets)
            policy = registry_entry["by_scope"][key]
            candidate_rows.append({
                "schema": "yuformer-sft-scope-source-asset-candidate-v1",
                "scope": key,
                "source_id_sha256": registry_entry["source_id_sha256"],
                "stratum_id": policy["stratum_id"],
                "teacher_status": "unknown",
                "candidate_asset_sha256s": assets,
                "candidate_asset_set_sha256": _sha(assets_raw),
                "asset_binding_status": "GROUP_CANDIDATES_NOT_ROW_ATTRIBUTION",
                "source_card_sha256s": []})
        candidate_raw = b"".join(_canonical(row) + b"\n" for row in candidate_rows)
        _need(len(candidate_raw) <= MAX_SMALL_INPUT_BYTES, "E_CANDIDATE_CATALOG_CAP")
        _need(total_output + len(candidate_raw) <= plan["output_total_bytes_cap"],
              "E_OUTPUT_TOTAL_CAP")
        with candidate_path.open("xb") as candidate_stream:
            candidate_stream.write(candidate_raw)
            candidate_stream.flush()
            os.fsync(candidate_stream.fileno())
        candidate_digest = hashlib.sha256(candidate_raw).hexdigest()
        candidate_bytes = len(candidate_raw)
        total_output += candidate_bytes

        source_file_rows = []
        file_cursor = db.execute(
            "SELECT f.file_id,p.source_id_sha256,f.relative,f.source_file_sha256,"
            "f.source_file_bytes,p.stratum_id,p.teacher_status,p.candidate_asset_set_sha256 "
            "FROM file_catalog f JOIN policy_catalog p ON f.policy_id=p.policy_id "
            "WHERE f.scope_id=? ORDER BY f.file_id", (scope_numeric[key],))
        for (file_id, source_id_sha, relative, source_file_sha, source_file_bytes,
             stratum, teacher_status, candidate_asset_set_sha) in file_cursor:
            source_file_rows.append({
                "schema": SOURCE_FILE_CATALOG_SCHEMA,
                "scope": key,
                "source_file_id": file_id,
                "source_id_sha256": source_id_sha,
                "source_relative": relative,
                "source_file_sha256": source_file_sha,
                "source_file_bytes": source_file_bytes,
                "stratum_id": stratum,
                "teacher_status": teacher_status,
                "source_asset_sha256": None,
                "asset_binding_status": "UNRESOLVED_UNTIL_SELECTED_PAYLOAD_READ",
                "source_card_sha256s": [],
                "scope_source_candidate_asset_set_sha256": candidate_asset_set_sha})
        expected_source_file_rows = next(
            len(scope_spec["source_files"]) for scope_spec in plan["scopes"]
            if (scope_spec["stage"], scope_spec["split"]) == (stage, split))
        _need(len(source_file_rows) == expected_source_file_rows,
              "E_SOURCE_FILE_CATALOG_ROWS")
        _need(candidate_rows, "E_CANDIDATE_CATALOG_EMPTY")
        source_file_catalog_raw = b"".join(
            _canonical(row) + b"\n" for row in source_file_rows)
        _need(len(source_file_catalog_raw) <= MAX_SMALL_INPUT_BYTES,
              "E_SOURCE_FILE_CATALOG_CAP")
        _need(total_output + len(source_file_catalog_raw) <= plan["output_total_bytes_cap"],
              "E_OUTPUT_TOTAL_CAP")
        with source_file_catalog_path.open("xb") as source_file_stream:
            source_file_stream.write(source_file_catalog_raw)
            source_file_stream.flush()
            os.fsync(source_file_stream.fileno())
        source_file_catalog_digest = hashlib.sha256(source_file_catalog_raw).hexdigest()
        source_file_catalog_bytes = len(source_file_catalog_raw)
        total_output += source_file_catalog_bytes
        roster_spec = next(x["roster"] for x in plan["scopes"]
                           if (x["stage"], x["split"]) == (stage, split))
        frame_digest, pointer_digest = hashlib.sha256(), hashlib.sha256()
        frame_bytes = pointer_bytes = 0
        pointer_shards = []
        pointer_stream = None
        pointer_shard_digest = None
        pointer_shard_bytes = pointer_shard_rows = 0
        pointer_shard_min_id = pointer_shard_max_id = None
        pointer_first_id = pointer_last_id = None

        def close_pointer_shard() -> None:
            nonlocal pointer_stream, pointer_shard_digest, pointer_shard_bytes
            nonlocal pointer_shard_rows, pointer_shard_min_id, pointer_shard_max_id
            if pointer_stream is None:
                return
            pointer_stream.flush()
            os.fsync(pointer_stream.fileno())
            pointer_stream.close()
            pointer_shards.append({
                "path": pointer_stream.name,
                "bytes": pointer_shard_bytes,
                "sha256": pointer_shard_digest.hexdigest(),
                "rows": pointer_shard_rows,
                "min_sample_id_sha256": pointer_shard_min_id,
                "max_sample_id_sha256": pointer_shard_max_id})
            pointer_stream = None
            pointer_shard_digest = None
            pointer_shard_bytes = pointer_shard_rows = 0
            pointer_shard_min_id = pointer_shard_max_id = None

        def open_pointer_shard() -> None:
            nonlocal pointer_stream, pointer_shard_digest
            shard_index = len(pointer_shards)
            path = outdir / f"{stage}_{split}_pointer_ledger_{shard_index:05d}.jsonl"
            pointer_stream = path.open("xb")
            pointer_shard_digest = hashlib.sha256()

        try:
            frame_stream = frame_path.open("xb")
        except BaseException:
            if frame_path.exists():
                frame_path.unlink()
            raise
        try:
            cursor = db.execute("SELECT s.sample_id,f.file_id,p.stratum_id,p.teacher_status,s.pack_index_0based,s.sample_index_0based,s.roster_line_byte_offset,s.roster_line_bytes,s.ordinal,s.offset,s.length,s.prompt_digest FROM sample_rows s JOIN file_catalog f ON s.file_id=f.file_id JOIN policy_catalog p ON f.policy_id=p.policy_id WHERE s.scope_id=? ORDER BY s.sample_id", (scope_numeric[key],))
            seen = 0
            for (sample_id_raw, source_file_id, stratum, teacher_status, pack_index_0based,
                 sample_index_0based, roster_line_byte_offset, roster_line_bytes,
                 ordinal, offset, length, prompt_digest) in cursor:
                sample_id = bytes(sample_id_raw).hex()
                _need(sample_id is not None and stratum is not None and teacher_status is not None,
                      "E_SCOPE_JOIN_INCOMPLETE")
                frame = {"schema": FRAME_SCHEMA, "sample_id_sha256": sample_id,
                         "stratum_id": stratum, "teacher_status": teacher_status}
                pointer = {"schema": POINTER_SCHEMA, "scope": key,
                           "sample_id_sha256": sample_id,
                           "source_file_id": source_file_id,
                           "scope_ordinal_1based": ordinal,
                           "source_byte_offset": offset, "source_line_bytes": length,
                           "pack_index_0based": pack_index_0based,
                           "sample_index_0based": sample_index_0based,
                           "roster_line_byte_offset": roster_line_byte_offset,
                           "roster_line_bytes": roster_line_bytes,
                           "prompt_digest_sha256": bytes(prompt_digest).hex()}
                fraw, praw = _canonical(frame) + b"\n", _canonical(pointer) + b"\n"
                _need(total_output + frame_bytes + pointer_bytes + len(fraw) + len(praw)
                      <= plan["output_total_bytes_cap"], "E_OUTPUT_TOTAL_CAP")
                _need(len(praw) <= MAX_POINTER_SHARD_BYTES, "E_POINTER_ROW_EXCEEDS_SHARD_CAP")
                _need(pointer_last_id is None or pointer_last_id < sample_id,
                      "E_POINTER_SAMPLE_ID_ORDER")
                if pointer_stream is None or pointer_shard_bytes + len(praw) > MAX_POINTER_SHARD_BYTES:
                    close_pointer_shard()
                    open_pointer_shard()
                frame_stream.write(fraw)
                pointer_stream.write(praw)
                frame_digest.update(fraw)
                pointer_digest.update(praw)
                frame_bytes += len(fraw)
                pointer_bytes += len(praw)
                pointer_shard_digest.update(praw)
                pointer_shard_bytes += len(praw)
                pointer_shard_rows += 1
                pointer_shard_min_id = pointer_shard_min_id or sample_id
                pointer_shard_max_id = sample_id
                pointer_first_id = pointer_first_id or sample_id
                pointer_last_id = sample_id
                seen += 1
                _need(frame_bytes <= MAX_OUTPUT_FILE_BYTES,
                      "E_OUTPUT_FILE_CAP")
            frame_stream.flush(); os.fsync(frame_stream.fileno())
            close_pointer_shard()
            _need(pointer_shards and sum(item["rows"] for item in pointer_shards) == seen
                  and sum(item["bytes"] for item in pointer_shards) == pointer_bytes
                  and all(item["bytes"] <= MAX_POINTER_SHARD_BYTES
                          and item["rows"] > 0
                          and _valid_sha(item["sha256"])
                          for item in pointer_shards), "E_POINTER_SHARD_ACCOUNTING")
            _need(pointer_shards[0]["min_sample_id_sha256"] == pointer_first_id
                  and pointer_shards[-1]["max_sample_id_sha256"] == pointer_last_id,
                  "E_POINTER_SCOPE_ID_RANGE")
        finally:
            frame_stream.close()
            if pointer_stream is not None:
                pointer_stream.close()
        total_output += frame_bytes + pointer_bytes
        _need(total_output <= plan["output_total_bytes_cap"], "E_OUTPUT_TOTAL_CAP")
        _need(seen == next(x["record_count"] for x in plan["scopes"]
                           if (x["stage"], x["split"]) == (stage, split)), "E_OUTPUT_SCOPE_COUNT")
        results.append({"stage": stage, "split": split,
                        "pack_roster_path": roster_spec["path"],
                        "pack_roster_bytes": roster_spec["bytes"],
                        "pack_roster_sha256": roster_spec["sha256"],
                        "source_asset_candidate_catalog_path": str(candidate_path),
                        "source_asset_candidate_catalog_bytes": candidate_bytes,
                        "source_asset_candidate_catalog_sha256": candidate_digest,
                        "source_asset_candidate_rows": len(candidate_rows),
                        "source_file_catalog_path": str(source_file_catalog_path),
                        "source_file_catalog_bytes": source_file_catalog_bytes,
                        "source_file_catalog_sha256": source_file_catalog_digest,
                        "source_file_catalog_rows": len(source_file_rows),
                        "frame_path": str(frame_path), "frame_bytes": frame_bytes,
                        "frame_sha256": frame_digest.hexdigest(),
                        "pointer_ledger_shards": pointer_shards,
                        "pointer_ledger_bytes": pointer_bytes,
                        "pointer_ledger_sha256": pointer_digest.hexdigest(),
                        "pointer_ledger_rows": seen,
                        "pointer_ledger_shard_count": len(pointer_shards),
                        "pointer_ledger_roll_sha256": pointer_digest.hexdigest(),
                        "pointer_ledger_min_sample_id_sha256": pointer_shards[0]["min_sample_id_sha256"],
                        "pointer_ledger_max_sample_id_sha256": pointer_shards[-1]["max_sample_id_sha256"],
                        "rows": seen, "status": "PRODUCED_HASH_FRAME_NOT_LABELS"})
    return results


def produce_hash_frame(plan_path: str | Path, *, expected_plan_sha256: str) -> dict[str, Any]:
    """Produce six hash-only frames from a pinned index/roster plan; never reads source lines."""
    plan_raw, _ = _read_pinned(plan_path, expected_plan_sha256, MAX_PLAN_BYTES, "E_PLAN")
    _need(_canonical(_loads(plan_raw, "E_PLAN_JSON")) == plan_raw, "E_PLAN_CANONICAL")
    plan = _loads(plan_raw, "E_PLAN_JSON")
    _check_plan(plan)
    inputs = {}
    for name, cap, code in (
        ("curation_status", MAX_SMALL_INPUT_BYTES, "E_CURATION"),
        ("binder_receipt", MAX_BINDER_RECEIPT_BYTES, "E_BINDER_RECEIPT"),
        ("source_policy_registry", MAX_REGISTRY_BYTES, "E_SOURCE_REGISTRY"),
        ("index_audit_receipt", MAX_SMALL_INPUT_BYTES, "E_INDEX_AUDIT_RECEIPT"),
        ("audit_outer_receipt", MAX_SMALL_INPUT_BYTES, "E_AUDIT_OUTER_RECEIPT"),
    ):
        value, identity = _load_json(plan[name]["path"], plan[name]["sha256"], cap, code)
        _need(identity["bytes"] == plan[name]["bytes"]
              and len(_canonical(value)) <= cap, code + "_CANONICAL_CAP")
        inputs[name] = (value, identity)
    rights_raw, rights_identity = _read_pinned(
        plan["source_use_rights_inventory"]["path"],
        plan["source_use_rights_inventory"]["sha256"],
        MAX_RIGHTS_INVENTORY_BYTES, "E_SOURCE_USE_RIGHTS")
    _need(len(rights_raw) == plan["source_use_rights_inventory"]["bytes"],
          "E_SOURCE_USE_RIGHTS_BYTES")
    rights_by_scope_source = _load_rights_inventory(rights_raw)
    inputs["source_use_rights_inventory"] = (rights_by_scope_source, {
        "path": plan["source_use_rights_inventory"]["path"],
        "bytes": len(rights_raw), "sha256": plan["source_use_rights_inventory"]["sha256"],
        "stat_identity": list(rights_identity)})
    status = inputs["curation_status"][0]
    _need(type(status.get("outputs")) is dict, "E_CURATION_OUTPUTS")
    binder = inputs["binder_receipt"][0]
    _need(binder.get("schema_version") == 1
          and binder.get("status") == "BOUND_CANDIDATE_SOURCE_ROSTER_NOT_RELEASE",
          "E_BINDER_RECEIPT_STATUS")
    curation_ref = binder.get("curation_status")
    _need(type(curation_ref) is dict
          and curation_ref.get("path") == plan["curation_status"]["path"]
          and curation_ref.get("sha256") == plan["curation_status"]["sha256"]
          and curation_ref.get("bytes") == plan["curation_status"]["bytes"],
          "E_BINDER_CURATION_BINDING")
    binding_art = binder.get("scope_roster_bindings")
    _need(type(binding_art) is dict and binding_art.get("sha256") == plan["scope_bindings"]["sha256"]
          and binding_art.get("bytes") == plan["scope_bindings"]["bytes"]
          and binding_art.get("path") == plan["scope_bindings"]["path"], "E_BINDER_SCOPE_ARTIFACT")
    index_receipt = inputs["index_audit_receipt"][0]
    audit_outer = inputs["audit_outer_receipt"][0]
    index_artifact = index_receipt.get("cross_split_index")
    _need(index_receipt.get("schema_version") == "yuformer-v5-selected-scope-audit-v1"
          and index_receipt.get("status") == "DRAFT_REVIEW_ONLY_NOT_RELEASE"
          and index_receipt.get("release_authorized") is False
          and index_receipt.get("source_status_sha256") == plan["curation_status"]["sha256"]
          and type(index_artifact) is dict
          and index_artifact.get("path") == plan["family_index"]["path"]
          and index_artifact.get("bytes") == plan["family_index"]["bytes"]
          and index_artifact.get("sha256") == plan["family_index"]["sha256"],
          "E_INDEX_AUDIT_RECEIPT_BINDING")
    outer_aggregate = audit_outer.get("aggregate")
    outer_rights = audit_outer.get("rights_inventory")
    _need(audit_outer.get("schema_version") == "yuformer-v5-selected-scope-audit-receipt-v1"
          and audit_outer.get("status") == "DRAFT_REVIEW_ONLY_NOT_RELEASE"
          and audit_outer.get("formal_training_release") is False
          and audit_outer.get("gates_issued") is False
          and type(outer_aggregate) is dict
          and outer_aggregate.get("path") == plan["index_audit_receipt"]["path"]
          and outer_aggregate.get("bytes") == plan["index_audit_receipt"]["bytes"]
          and outer_aggregate.get("sha256") == plan["index_audit_receipt"]["sha256"]
          and type(outer_rights) is dict
          and outer_rights.get("path") == plan["source_use_rights_inventory"]["path"]
          and outer_rights.get("bytes") == plan["source_use_rights_inventory"]["bytes"]
          and outer_rights.get("sha256") == plan["source_use_rights_inventory"]["sha256"],
          "E_AUDIT_OUTER_BINDING")
    bindings_raw, binding_stat = _read_pinned(plan["scope_bindings"]["path"],
        plan["scope_bindings"]["sha256"], MAX_SCOPE_BINDINGS_BYTES, "E_SCOPE_BINDINGS")
    _need(len(bindings_raw) == plan["scope_bindings"]["bytes"], "E_SCOPE_BINDINGS_BYTES")
    binding_rows = _load_scope_bindings(bindings_raw)
    registry = _load_registry(inputs["source_policy_registry"][0])
    all_source_ids = set()
    rights_by_scope_source = inputs["source_use_rights_inventory"][0]
    for scope in plan["scopes"]:
        key = (scope["stage"], scope["split"])
        scope_key = _scope_id(*key)
        binding = binding_rows[key]
        _need(binding["record_count"] == scope["record_count"], "E_SCOPE_BINDING_COUNT_MISMATCH")
        _need(_valid_sha(binding.get("source_order_roster_sha256")),
              "E_SCOPE_SOURCE_ORDER_SHA")
        _need(binding.get("packed_record_roster_sha256") == scope["roster"]["sha256"],
              "E_SCOPE_ROSTER_SHA_MISMATCH")
        _need(binding.get("packed_record_roster_path") == scope["roster"]["path"],
              "E_SCOPE_ROSTER_PATH_MISMATCH")
        _need(binding.get("candidate_pack_manifest_sha256") == scope["manifest"]["sha256"],
              "E_SCOPE_MANIFEST_SHA_MISMATCH")
        _need(binding.get("candidate_pack_manifest_path") == scope["manifest"]["path"],
              "E_SCOPE_MANIFEST_PATH_MISMATCH")
        _validate_curation_scope(status, scope)
        source_ids = {x["source_id"] for x in scope["source_files"]}
        all_source_ids.update(source_ids)
        _need(source_ids <= set(registry), "E_SOURCE_REGISTRY_MISSING_SOURCE")
        scope_assets = set(binding["source_asset_sha256s"])
        rights_ids = {source_id for (rights_scope, source_id) in rights_by_scope_source
                      if rights_scope == scope_key}
        _need(source_ids == rights_ids, "E_RIGHTS_SCOPE_SOURCE_ID_COVERAGE")
        observed_scope_assets = set()
        for source_id in source_ids:
            entry = registry[source_id]
            policy = entry["by_scope"][scope_key]
            _need(policy["stratum_id"] == f"source:{source_id}|{scope_key}"
                  and policy["teacher_status"] == "unknown", "E_SOURCE_POLICY_SCOPE")
            rights_entry = rights_by_scope_source[(scope_key, source_id)]
            candidate_assets = rights_entry["assets"]
            _need(candidate_assets and candidate_assets <= scope_assets,
                  "E_RIGHTS_ASSETS_NOT_IN_SCOPE_BINDING")
            source_file_rows = sum(file_row["rows"] for file_row in scope["source_files"]
                                   if file_row["source_id"] == source_id)
            _need(sum(rights_entry["asset_rows"].values()) == source_file_rows,
                  "E_RIGHTS_SOURCE_ROW_COUNT_MISMATCH")
            observed_scope_assets.update(candidate_assets)
        _need(observed_scope_assets == scope_assets, "E_RIGHTS_SCOPE_ASSET_COVERAGE")
    _need(all_source_ids == set(registry), "E_SOURCE_REGISTRY_EXTRA_OR_MISSING")
    index_spec = plan["family_index"]
    _need(index_spec["bytes"] <= MAX_INDEX_BYTES, "E_INDEX_CAP")
    index_before_stat = Path(index_spec["path"]).lstat()
    _need(stat.S_ISREG(index_before_stat.st_mode) and index_before_stat.st_nlink == 1
          and index_before_stat.st_size == index_spec["bytes"], "E_INDEX_STAT_PRE")
    index_scope = {_scope_id(x["stage"], x["split"]): x for x in plan["scopes"]}
    scope_numeric = {_scope_id(stage, split): index
                     for index, (stage, split) in enumerate(SCOPE_KEYS)}
    catalog, policy_ids = {}, {}
    file_rows, policy_rows = [], []
    next_file_id = next_policy_id = 1
    for scope in plan["scopes"]:
        scope_key = _scope_id(scope["stage"], scope["split"])
        scope_num = scope_numeric[scope_key]
        for file_info in scope["source_files"]:
            source_id = file_info["source_id"]
            policy_key = (scope_key, source_id)
            policy_id = policy_ids.get(policy_key)
            if policy_id is None:
                policy_id = next_policy_id
                next_policy_id += 1
                policy_ids[policy_key] = policy_id
                policy = registry[source_id]["by_scope"][scope_key]
                rights_entry = rights_by_scope_source[policy_key]
                candidate_asset_set_sha = _sha(_canonical(sorted(rights_entry["assets"])))
                policy_rows.append((policy_id, scope_num,
                    registry[source_id]["source_id_sha256"], policy["stratum_id"],
                    policy["teacher_status"], candidate_asset_set_sha))
            file_id = next_file_id
            next_file_id += 1
            file_rows.append((file_id, scope_num, file_info["relative_path"],
                              file_info["sha256"], file_info["bytes"], policy_id))
            catalog[(scope_key, file_info["relative_path"])] = (
                scope, file_info, file_id, policy_id)
    counters = {"index_prompt_rows": 0, "roster_bytes_read": 0, "roster_lines_read": 0}
    index_projection = hashlib.sha256()
    output_dir = Path(plan["output_dir"])
    _need(not output_dir.exists() and not output_dir.is_symlink(), "E_OUTPUT_EXISTS")
    scratch_root = output_dir.parent / (output_dir.name + ".private-work")
    _need(not scratch_root.exists() and not scratch_root.is_symlink(), "E_SCRATCH_ROOT_EXISTS")
    scratch_root.mkdir(mode=0o700, parents=False)
    scratch_root.chmod(0o700)
    scratch_path = scratch_root / "join.sqlite"
    db = None
    try:
        db = _setup_scratch(scratch_path, plan["scratch_bytes_cap"])
        db.executemany("INSERT INTO policy_catalog VALUES(?,?,?,?,?,?)", policy_rows)
        db.executemany("INSERT INTO file_catalog VALUES(?,?,?,?,?,?)", file_rows)
        db.commit()
        _check_scratch_bytes(scratch_path, plan["scratch_bytes_cap"])
        uri = Path(index_spec["path"]).resolve().as_uri() + "?mode=ro"
        index = sqlite3.connect(uri, uri=True)
        try:
            index.execute("PRAGMA query_only=ON")
            index.execute(f"PRAGMA cache_size=-{MAX_SQLITE_CACHE_BYTES // 1024}")
            index.execute("PRAGMA mmap_size=0")
            cursor = index.execute("SELECT digest,split_mask,first_scope,first_relative,first_ordinal,first_offset,first_length,rows,collision_queued FROM family WHERE axis='prompt' ORDER BY digest")
            counts = {_scope_id(s, p): 0 for s, p in SCOPE_KEYS}
            for digest, split_mask, first_scope, relative, ordinal, offset, length, row_count, collision in cursor:
                counters["index_prompt_rows"] += 1
                _need(type(digest) is bytes and len(digest) == 32, "E_INDEX_PROMPT_DIGEST")
                _need(type(first_scope) is str and first_scope in index_scope and type(ordinal) is int
                      and 1 <= ordinal <= index_scope[first_scope]["record_count"], "E_INDEX_SCOPE_ORDINAL")
                scope = index_scope[first_scope]
                _need(type(split_mask) is int and split_mask == SPLIT_MASK[scope["split"]],
                      "E_INDEX_SPLIT_MASK")
                _need(type(row_count) is int and row_count == 1
                      and type(collision) is int and collision == 0,
                      "E_PROMPT_DUPLICATE_OR_COLLISION")
                _need(type(relative) is str and (first_scope, relative) in catalog,
                      "E_INDEX_SOURCE_POINTER_PATH")
                mapped_scope, file_info, file_id, policy_id = catalog[(first_scope, relative)]
                _need(mapped_scope is scope, "E_INDEX_POINTER_SCOPE")
                _need(type(offset) is int and offset >= 0 and type(length) is int
                      and 0 < length <= MAX_JSONL_LINE_BYTES
                      and offset + length <= file_info["bytes"], "E_INDEX_POINTER_RANGE")
                index_projection.update(_canonical({
                    "prompt_digest_sha256": digest.hex(), "split_mask": split_mask,
                    "first_scope": first_scope, "first_relative": relative,
                    "first_ordinal": ordinal, "first_offset": offset,
                    "first_length": length, "rows": row_count,
                    "collision_queued": collision}) + b"\n")
                db.execute("INSERT INTO index_rows VALUES(?,?,?,?,?,?)",
                    (scope_numeric[first_scope], ordinal, file_id, offset, length, digest))
                counts[first_scope] += 1
                if counters["index_prompt_rows"] % 1_000 == 0:
                    db.commit()
                    _check_scratch_bytes(scratch_path, plan["scratch_bytes_cap"])
            db.commit()
            _check_scratch_bytes(scratch_path, plan["scratch_bytes_cap"])
            _need(counters["index_prompt_rows"] == sum(x["record_count"] for x in plan["scopes"]),
                  "E_INDEX_PROMPT_COUNT")
            _need(counts == {k: v["record_count"] for k, v in index_scope.items()},
                  "E_INDEX_SCOPE_ROW_COUNTS")
        finally:
            index.close()
        after_index_stat = Path(index_spec["path"]).lstat()
        _need(_ident(index_before_stat) == _ident(after_index_stat), "E_INDEX_STAT_CHANGED")
        for scope in plan["scopes"]:
            stage, split = scope["stage"], scope["split"]
            key = _scope_id(stage, split)
            manifest_value, manifest_identity = _load_json(
                scope["manifest"]["path"], scope["manifest"]["sha256"],
                MAX_SMALL_INPUT_BYTES, "E_PACK_MANIFEST")
            counts_obj = manifest_value.get("counts")
            _need(type(counts_obj) is dict
                  and type(counts_obj.get("records")) is int
                  and type(counts_obj.get("real_packs")) is int
                  and type(counts_obj.get("padding_packs")) is int
                  and counts_obj["records"] == scope["record_count"]
                  and counts_obj["real_packs"] >= 1 and counts_obj["padding_packs"] >= 0
                  and type(manifest_value.get("num_packs")) is int
                  and manifest_value["num_packs"] == counts_obj["real_packs"] + counts_obj["padding_packs"],
                  "E_PACK_MANIFEST_COUNTS")
            input_identity = manifest_value.get("input_identity")
            _need(type(input_identity) is dict
                  and manifest_value.get("status") == "PACKED_CANDIDATE_NOT_TRAINING_RELEASE"
                  and input_identity.get("stage") == stage
                  and input_identity.get("split") == split
                  and input_identity.get("curation_status_sha256") == plan["curation_status"]["sha256"],
                  "E_PACK_MANIFEST_SCOPE")
            roster_iter = _read_roster(scope["roster"]["path"], scope["roster"]["bytes"],
                                       scope["roster"]["sha256"], manifest_value, scope, counters,
                                       binding_rows[(stage, split)]["source_order_roster_sha256"])
            ordinal = 0
            for roster_item in roster_iter:
                sample_id = roster_item["sample_id"]
                ordinal += 1
                item = db.execute("SELECT file_id,offset,length,prompt_digest FROM index_rows WHERE scope_id=? AND ordinal=?",
                                  (scope_numeric[key], ordinal)).fetchone()
                _need(item is not None, "E_ROSTER_TO_INDEX_ORDINAL_JOIN")
                file_id, offset, length, prompt_digest = item
                try:
                    db.execute("INSERT INTO sample_rows VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                        (scope_numeric[key], bytes.fromhex(sample_id), file_id,
                         roster_item["pack_index_0based"],
                         roster_item["sample_index_0based"],
                         roster_item["roster_line_byte_offset"], roster_item["roster_line_bytes"],
                         ordinal, offset, length, prompt_digest))
                except sqlite3.IntegrityError as exc:
                    raise FrameBuildError("E_DUPLICATE_SAMPLE_ID_IN_SCOPE") from exc
                db.execute("DELETE FROM index_rows WHERE scope_id=? AND ordinal=?",
                           (scope_numeric[key], ordinal))
                if ordinal % 1_000 == 0:
                    db.commit()
                    _check_scratch_bytes(scratch_path, plan["scratch_bytes_cap"])
            _need(ordinal == scope["record_count"], "E_ROSTER_SCOPE_COUNT")
            db.commit()
            _check_scratch_bytes(scratch_path, plan["scratch_bytes_cap"])
        _need(db.execute("SELECT count(*) FROM index_rows").fetchone()[0] == 0,
              "E_UNJOINED_INDEX_ROWS")
        for stage, split in SCOPE_KEYS:
            key = _scope_id(stage, split)
            observed = db.execute("SELECT count(*) FROM sample_rows WHERE scope_id=?",
                                  (scope_numeric[key],)).fetchone()[0]
            _need(observed == index_scope[key]["record_count"], "E_SCOPE_JOINED_COUNT")
        db.commit()
        results = _write_outputs(db, output_dir, plan, inputs, counters)
    finally:
        if db is not None:
            db.close()
        if scratch_root.exists():
            shutil.rmtree(scratch_root)
    index_sha_provenance = {
        "path": index_spec["path"], "bytes": index_spec["bytes"],
        "sha256_from_prior_audit_receipt": index_spec["sha256"],
        "current_file_sha256_recomputed": False,
        "scanned_prompt_projection_sha256": index_projection.hexdigest(),
        "identity_check": "pre/post lstat plus read-only SQLite projection; physical SHA trusted from pinned prior audit receipt",
    }
    result = {"schema": RECEIPT_SCHEMA, "status": "PRODUCED_HASH_FRAME_NOT_LABELS",
              "plan_sha256": expected_plan_sha256,
              "release_authorized": False, "formal_training_release": False,
              "curation_status": inputs["curation_status"][1],
              "binder_receipt": inputs["binder_receipt"][1],
              "audit_outer_receipt": inputs["audit_outer_receipt"][1],
              "scope_bindings": {"path": plan["scope_bindings"]["path"],
                                 "sha256": plan["scope_bindings"]["sha256"],
                                 "bytes": plan["scope_bindings"]["bytes"],
                                 "stat_identity": list(binding_stat)},
              "source_policy_registry": inputs["source_policy_registry"][1],
              "source_use_rights_inventory": inputs["source_use_rights_inventory"][1],
              "family_index": index_sha_provenance,
              "scopes": results, "counts": counters,
              "asset_attribution": "ROW_LEVEL_UNRESOLVED; pointer source_file_id joins the per-scope source-file catalog; candidate asset set is not row attribution",
              "teacher_status_policy": "unknown for every emitted sample; no source-card hash supplied",
              "limits": {"scratch_bytes_cap": plan["scratch_bytes_cap"],
                         "output_total_bytes_cap": plan["output_total_bytes_cap"],
                         "index_max_bytes": MAX_INDEX_BYTES, "sqlite_cache_bytes": MAX_SQLITE_CACHE_BYTES,
                         "roster_total_bytes_cap": 6 * MAX_ROSTER_BYTES},
              "scope": "metadata/pointers only; no source line or packed array contents read",
              "release_gates": "NOT_EVALUATED", "release_eligible": False}
    result_raw = _canonical(result) + b"\n"
    output_bytes = sum(row["frame_bytes"] + row["pointer_ledger_bytes"]
                       + row["source_asset_candidate_catalog_bytes"]
                       + row["source_file_catalog_bytes"] for row in results)
    _need(len(result_raw) <= MAX_SMALL_INPUT_BYTES
          and output_bytes + len(result_raw) <= plan["output_total_bytes_cap"],
          "E_RECEIPT_OUTPUT_CAP")
    receipt_path = output_dir / "producer_receipt.json"
    with receipt_path.open("xb") as receipt_stream:
        receipt_stream.write(result_raw)
        receipt_stream.flush()
        os.fsync(receipt_stream.fileno())
    result["receipt_path"] = str(receipt_path)
    result["receipt_bytes"] = len(result_raw)
    result["receipt_sha256"] = _sha(result_raw)
    return result

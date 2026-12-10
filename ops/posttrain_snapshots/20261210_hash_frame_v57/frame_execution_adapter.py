#!/usr/bin/env python3
"""Prepare-only bounded adapter for the V7 hash-frame producer.

The controller consumes a root-created control plan and, for execution only, a
separate root-authorized ticket. The child runs the pinned producer once. The
controller never opens the family index or reads rosters, source records,
packed arrays, frame files, or pointer-shard contents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import stat
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from typing import Any

if not __debug__:
    raise RuntimeError("E_OPTIMIZED_ADAPTER_REFUSED")

BUILD = Path("/opt/yuformer-build")
CANDIDATE = BUILD / "sft_hash_frame_execution_adapter_v9"
ATTEMPTS = CANDIDATE / "attempts"
SELF = CANDIDATE / "frame_execution_adapter.py"
PRODUCER = BUILD / "sft_hash_frame_producer_v7_bound_plain/hash_frame_producer.py"
PRODUCER_SHA256 = "172d59ab49d0f8a38997f04b71a0c9408795e382d80b02fb1a9c4b893ce27159"
PRODUCER_TEST = BUILD / "sft_hash_frame_producer_v7_bound_plain/test_hash_frame_producer.py"
PRODUCER_TEST_SHA256 = "306b39d54c2624afc289c36a39dfaa19eaad62355770d661ccd613a8f8f285f0"
PRODUCER_MANIFEST = BUILD / "sft_hash_frame_producer_v7_bound_plain/manifest.json"
PRODUCER_MANIFEST_SHA256 = "8b5e189de27794c1c34840332ea7b8dd8e7a032d411cca2993721eb9ac52120d"
OBSERVER = BUILD / "qualify_postintegration_rl_cpu_20261209_v46_1.py"
OBSERVER_SHA256 = "67b19c61f3b7d4e30b9610c0e2f3eebacaa31a2effee083c84cc9fe5dcb88fa4"
GUARD = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/sft/scripts/orchestrate_posttrain_cpu_pipeline.py")
GUARD_SHA256 = "a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499"
GUARD_CONFIG = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/sft/configs/posttrain_cpu_pipeline_v2.json")
GUARD_CONFIG_SHA256 = "93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232"
SCOPE_KEYS = tuple((stage, split) for stage in ("8k", "32k")
                   for split in ("train", "validation", "test"))
EXPECTED_INDEX_BYTES = 408_838_144
EXPECTED_ROSTER_TOTAL_BYTES = 125_107_652
MAX_CONTROL_BYTES = 1 << 20
MAX_WORKER_PLAN_BYTES = 1 << 20
MAX_SMALL_RECEIPT_BYTES = 1 << 20
MAX_METADATA_BYTES = 16 << 20
MAX_METADATA_TOTAL_BYTES = 4 << 20
MAX_ROSTER_BYTES = 128 << 20
MAX_INDEX_BYTES = 512 << 20
MAX_SCRATCH_BYTES = 512 << 20
SCRATCH_JOURNAL_RESERVE_BYTES = 64 << 20
SQLITE_CACHE_BYTES = 32 << 20
MAX_OUTPUT_BYTES = 2 << 30
MAX_FRAME_BYTES = 1 << 30
MAX_POINTER_SHARD_BYTES = 64 << 20
MAX_TREE_RSS_BYTES = 512 << 20
MAX_PARENT_AS_BYTES = 128 << 20
MAX_WORKER_AS_BYTES = 512 << 20
MIN_RAW_HEADROOM_BYTES = 17 << 30
MIN_EFFECTIVE_HEADROOM_BYTES = 32 << 30
MIN_FREE_BYTES = 3 << 30
NICE_MINIMUM = 15
TIMEOUT_SECONDS = 7200
EXPECTED_SCOPES = ("8k/train", "8k/validation", "8k/test",
                   "32k/train", "32k/validation", "32k/test")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
SCOPE_FILE_RE = re.compile(r"^(8k|32k)_(train|validation|test)_")

PREPARED = "PREPARED_NOT_AUTHORIZED"
AUTHORIZED = "ROOT_AUTHORIZED_ONE_PASS_HASH_FRAME_NOT_RELEASE"
TICKET_STATUS = "ROOT_TICKET_ONE_PASS_HASH_FRAME_NOT_RELEASE"


class AdapterFailure(RuntimeError):
    pass


def _producer_failure_code(producer_module: Any, exc: BaseException) -> str:
    if isinstance(exc, producer_module.FrameBuildError):
        candidate = exc.args[0] if len(exc.args) == 1 else None
        if type(candidate) is str and re.fullmatch(r"E_[A-Z0-9_]+", candidate):
            return candidate
    return "E_PRODUCER_FRAME_ERROR"


def _need(condition: bool, code: str) -> None:
    if not condition:
        raise AdapterFailure(code)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AdapterFailure("E_DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _parse_float(value: str) -> float:
    result = float(value)
    _need(result == result and abs(result) != float("inf"), "E_NONFINITE_JSON")
    return result


def _reject_constant(_: str):
    raise AdapterFailure("E_NONFINITE_JSON")


def _loads(raw: bytes, code: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_pairs,
                          parse_float=_parse_float, parse_constant=_reject_constant)
    except AdapterFailure:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise AdapterFailure(code) from exc


def _valid_sha(value: Any) -> bool:
    return type(value) is str and SHA_RE.fullmatch(value) is not None


def _identity_from_stat(st: os.stat_result) -> list[int]:
    return [st.st_dev, st.st_ino, st.st_size, st.st_mode, st.st_nlink,
            st.st_mtime_ns, st.st_ctime_ns]


def _path_identity(path: Path) -> list[int]:
    st = path.lstat()
    _need(stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode), "E_INPUT_NOT_REGULAR")
    _need(st.st_nlink == 1, "E_INPUT_NLINK")
    return _identity_from_stat(st)


def _read_bounded(path: Path, expected_sha: str | None, cap: int,
                  code: str) -> tuple[bytes, str, list[int]]:
    path = Path(path)
    before = _path_identity(path)
    _need(before[2] <= cap, code + "_SIZE_CAP")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_CLOEXEC", 0))
    try:
        opened = os.fstat(fd)
        _need(_identity_from_stat(opened) == before, code + "_OPEN_IDENTITY")
        chunks, digest, total = [], hashlib.sha256(), 0
        while total < before[2]:
            part = os.read(fd, min(1 << 20, before[2] - total))
            _need(part, code + "_EARLY_EOF")
            total += len(part)
            _need(total <= cap, code + "_GROW_CAP")
            digest.update(part)
            chunks.append(part)
        _need(not os.read(fd, 1), code + "_GROW_AFTER_SIZE")
        after_fd = _identity_from_stat(os.fstat(fd))
    finally:
        os.close(fd)
    after_path = _path_identity(path)
    _need(before == after_fd == after_path and total == before[2], code + "_CHANGED")
    actual_sha = digest.hexdigest()
    _need(expected_sha is None or actual_sha == expected_sha, code + "_SHA")
    return b"".join(chunks), actual_sha, before


def _load_json(path: Path, expected_sha: str, cap: int, code: str) -> tuple[dict, bytes, list[int]]:
    raw, digest, identity = _read_bounded(path, expected_sha, cap, code)
    value = _loads(raw, code + "_JSON")
    _need(type(value) is dict, code + "_OBJECT")
    return value, raw, identity


def _write_once(path: Path, raw: bytes, cap: int, code: str) -> str:
    _need(len(raw) <= cap, code + "_CAP")
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return hashlib.sha256(raw).hexdigest()


def _failure(exc: BaseException) -> dict[str, str]:
    if isinstance(exc, AdapterFailure):
        candidate = exc.args[0] if len(exc.args) == 1 else None
        code = candidate if type(candidate) is str and re.fullmatch(r"E_[A-Z0-9_]+", candidate) else "E_ADAPTER_FAILURE"
    else:
        code = "E_ADAPTER_EXCEPTION"
    return {"exception_type": type(exc).__name__, "failure_code": code}


def _check_worker_plan(plan: Any, plan_bytes: bytes) -> None:
    required = {"schema", "status", "curation_status", "binder_receipt", "scope_bindings",
                "source_policy_registry", "source_use_rights_inventory", "index_audit_receipt",
                "audit_outer_receipt", "family_index", "scopes", "scratch_bytes_cap",
                "output_total_bytes_cap", "output_dir", "resource_admission"}
    _need(type(plan) is dict and set(plan) == required, "E_WORKER_PLAN_FIELDS")
    _need(plan.get("schema") == "yuformer-sft-hash-frame-producer-plan-v2"
          and plan.get("status") == "PREPARED_HASH_FRAME_ONLY"
          and _canonical(plan) == plan_bytes, "E_WORKER_PLAN_CANONICAL")
    _need(type(plan.get("family_index")) is dict
          and plan["family_index"].get("bytes") == EXPECTED_INDEX_BYTES
          and _valid_sha(plan["family_index"].get("sha256")), "E_INDEX_EXPECTED_IDENTITY")
    input_caps = {"curation_status": 16 << 20, "binder_receipt": 4 << 20,
                  "scope_bindings": 2 << 20, "source_policy_registry": 4 << 20,
                  "source_use_rights_inventory": 1 << 20,
                  "index_audit_receipt": 16 << 20, "audit_outer_receipt": 16 << 20,
                  "family_index": MAX_INDEX_BYTES}
    for name, cap in input_caps.items():
        spec = plan.get(name)
        _need(type(spec) is dict and set(spec) == {"path", "bytes", "sha256"}
              and type(spec.get("path")) is str and Path(spec["path"]).is_absolute()
              and type(spec.get("bytes")) is int and 0 <= spec["bytes"] <= cap
              and _valid_sha(spec.get("sha256")), "E_WORKER_INPUT_SPEC")
    _need(type(plan["output_dir"]) is str and Path(plan["output_dir"]).is_absolute(),
          "E_WORKER_OUTPUT_PATH")
    _need(type(plan.get("scopes")) is list
          and [(x.get("stage"), x.get("split")) for x in plan["scopes"]] ==
          [tuple(key.split("/")) for key in EXPECTED_SCOPES], "E_WORKER_SCOPE_ORDER")
    _need(type(plan.get("scratch_bytes_cap")) is int
          and 64 << 20 < plan["scratch_bytes_cap"] <= MAX_SCRATCH_BYTES,
          "E_SCRATCH_CAP")
    # Reserve up to 1 MiB for the adapter receipt outside the producer's own
    # cap, keeping the combined output directory within the same 2 GiB limit.
    _need(type(plan.get("output_total_bytes_cap")) is int
          and 0 < plan["output_total_bytes_cap"] <= MAX_OUTPUT_BYTES - MAX_SMALL_RECEIPT_BYTES,
          "E_OUTPUT_TOTAL_CAP")
    _need(plan.get("resource_admission") == {
        "raw_headroom_min_bytes": MIN_RAW_HEADROOM_BYTES,
        "effective_headroom_min_bytes": MIN_EFFECTIVE_HEADROOM_BYTES,
        "address_space_limit_bytes": MAX_WORKER_AS_BYTES,
        "owned_tree_rss_limit_bytes": MAX_TREE_RSS_BYTES,
        "scratch_file_limit_bytes": MAX_SCRATCH_BYTES,
        "sqlite_cache_bytes": SQLITE_CACHE_BYTES,
        "minimum_free_bytes": MIN_FREE_BYTES}, "E_WORKER_RESOURCE_CONTRACT")
    total_roster_bytes = 0
    for scope in plan["scopes"]:
        _need(type(scope) is dict and set(scope) == {
            "stage", "split", "record_count", "manifest", "roster", "source_files"}
            and type(scope.get("record_count")) is int and scope["record_count"] > 0,
            "E_WORKER_SCOPE_COUNT")
        for name, cap in (("manifest", MAX_METADATA_BYTES), ("roster", MAX_ROSTER_BYTES)):
            spec = scope.get(name)
            _need(type(spec) is dict and set(spec) == {"path", "bytes", "sha256"}
                  and type(spec.get("path")) is str and Path(spec["path"]).is_absolute()
                  and type(spec.get("bytes")) is int and 0 < spec["bytes"] <= cap
                  and _valid_sha(spec.get("sha256")), "E_WORKER_SCOPE_INPUT")
        roster = scope.get("roster")
        _need(type(roster) is dict and type(roster.get("bytes")) is int
              and 0 < roster["bytes"] <= MAX_ROSTER_BYTES
              and _valid_sha(roster.get("sha256")), "E_ROSTER_SPEC")
        total_roster_bytes += roster["bytes"]
        source_files = scope.get("source_files")
        _need(type(source_files) is list and source_files
              and all(type(item) is dict and set(item) == {
                  "relative_path", "source_id", "rows", "bytes", "sha256"}
                  and type(item.get("relative_path")) is str
                  and type(item.get("source_id")) is str
                  and type(item.get("rows")) is int and item["rows"] > 0
                  and type(item.get("bytes")) is int and item["bytes"] > 0
                  and _valid_sha(item.get("sha256")) for item in source_files),
              "E_WORKER_SOURCE_FILES")
    _need(total_roster_bytes == EXPECTED_ROSTER_TOTAL_BYTES, "E_ROSTER_TOTAL_BYTES")
    metadata_total = sum(plan[name]["bytes"] for name in (
        "curation_status", "binder_receipt", "scope_bindings", "source_policy_registry",
        "source_use_rights_inventory", "index_audit_receipt", "audit_outer_receipt"))
    metadata_total += sum(scope["manifest"]["bytes"] for scope in plan["scopes"])
    _need(metadata_total <= MAX_METADATA_TOTAL_BYTES, "E_METADATA_TOTAL_CAP")


def _check_outer_metadata(worker_plan: dict, worker_plan_sha: str) -> dict[str, list[int]]:
    """Read only pinned metadata and stat the index/rosters; never stat source records."""
    identities = {}
    specs = {}
    for name in ("curation_status", "binder_receipt", "source_policy_registry",
                 "index_audit_receipt", "audit_outer_receipt"):
        spec = worker_plan[name]
        _need(type(spec) is dict and type(spec.get("path")) is str
              and Path(spec["path"]).is_absolute() and type(spec.get("bytes")) is int
              and _valid_sha(spec.get("sha256")), "E_METADATA_SPEC")
        cap = {"curation_status": 16 << 20, "binder_receipt": 4 << 20,
               "source_policy_registry": 4 << 20, "index_audit_receipt": 16 << 20,
               "audit_outer_receipt": 16 << 20}[name]
        value, raw, ident = _load_json(Path(spec["path"]), spec["sha256"],
            cap, "E_META_" + name.upper())
        _need(len(raw) == spec["bytes"], "E_METADATA_BYTES")
        identities[spec["path"]] = ident
        specs[name] = value
    for name, cap in (("scope_bindings", 2 << 20),
                      ("source_use_rights_inventory", 1 << 20)):
        spec = worker_plan[name]
        _need(type(spec) is dict and type(spec.get("path")) is str
              and Path(spec["path"]).is_absolute() and type(spec.get("bytes")) is int
              and _valid_sha(spec.get("sha256")), "E_METADATA_SPEC")
        raw, digest, ident = _read_bounded(Path(spec["path"]), spec["sha256"],
                                           cap, "E_META_" + name.upper())
        _need(len(raw) == spec["bytes"], "E_METADATA_BYTES")
        identities[spec["path"]] = ident
        if name == "scope_bindings":
            # The pinned worker parses and validates direct binder payload rows.
            # This adapter binds their exact bytes/stat without duplicating the
            # producer's row schema parser.
            _need(len(raw.splitlines()) >= 9, "E_SCOPE_BINDINGS_ROWS_MINIMUM")
        else:
            rows = []
            for line_number, line in enumerate(raw.splitlines(), 1):
                _need(0 < len(line) <= MAX_METADATA_BYTES, "E_RIGHTS_LINE_CAP")
                row = _loads(line, f"E_RIGHTS_LINE_{line_number}")
                _need(type(row) is dict and set(row) == {
                    "license_annotation", "rows_in_selected_scope", "scope", "source",
                    "source_asset_sha256", "source_id", "source_revision", "training_use"},
                    "E_RIGHTS_ROW_SCHEMA")
                rows.append(row)
            _need(rows, "E_RIGHTS_EMPTY")
            specs[name] = rows
    curation = specs["curation_status"]
    binder = specs["binder_receipt"]
    aggregate = specs["index_audit_receipt"]
    outer = specs["audit_outer_receipt"]
    rights = specs["source_use_rights_inventory"]
    _need(binder.get("status") == "BOUND_CANDIDATE_SOURCE_ROSTER_NOT_RELEASE"
          and binder.get("schema_version") == 1, "E_BINDER_STATUS")
    _need(binder.get("curation_status", {}).get("sha256") == worker_plan["curation_status"]["sha256"]
          and binder.get("curation_status", {}).get("path") == worker_plan["curation_status"]["path"],
          "E_BINDER_CURATION_BINDING")
    binding_ref = binder.get("scope_roster_bindings", {})
    _need(binding_ref.get("path") == worker_plan["scope_bindings"]["path"]
          and binding_ref.get("bytes") == worker_plan["scope_bindings"]["bytes"]
          and binding_ref.get("sha256") == worker_plan["scope_bindings"]["sha256"],
          "E_BINDER_SCOPE_BINDING")
    _need(aggregate.get("schema_version") == "yuformer-v5-selected-scope-audit-v1"
          and aggregate.get("status") == "DRAFT_REVIEW_ONLY_NOT_RELEASE"
          and aggregate.get("release_authorized") is False
          and aggregate.get("source_status_sha256") == worker_plan["curation_status"]["sha256"],
          "E_INDEX_AGGREGATE_STATUS")
    cross = aggregate.get("cross_split_index")
    _need(type(cross) is dict and cross.get("path") == worker_plan["family_index"]["path"]
          and cross.get("bytes") == EXPECTED_INDEX_BYTES
          and cross.get("sha256") == worker_plan["family_index"]["sha256"],
          "E_INDEX_AGGREGATE_BINDING")
    _need(outer.get("schema_version") == "yuformer-v5-selected-scope-audit-receipt-v1"
          and outer.get("status") == "DRAFT_REVIEW_ONLY_NOT_RELEASE"
          and outer.get("formal_training_release") is False
          and outer.get("gates_issued") is False, "E_OUTER_RECEIPT_STATUS")
    aggregate_ref = outer.get("aggregate", {})
    rights_ref = outer.get("rights_inventory", {})
    _need(aggregate_ref.get("path") == worker_plan["index_audit_receipt"]["path"]
          and aggregate_ref.get("bytes") == worker_plan["index_audit_receipt"]["bytes"]
          and aggregate_ref.get("sha256") == worker_plan["index_audit_receipt"]["sha256"]
          and rights_ref.get("path") == worker_plan["source_use_rights_inventory"]["path"]
          and rights_ref.get("bytes") == worker_plan["source_use_rights_inventory"]["bytes"]
          and rights_ref.get("sha256") == worker_plan["source_use_rights_inventory"]["sha256"],
          "E_OUTER_RECEIPT_BINDING")
    _need(type(rights) is list and rights, "E_RIGHTS_PREFLIGHT_SCHEMA")
    _need(type(curation.get("outputs")) is dict, "E_CURATION_OUTPUTS")
    for scope in worker_plan["scopes"]:
        manifest = scope["manifest"]
        value, raw, ident = _load_json(Path(manifest["path"]), manifest["sha256"],
                                      MAX_METADATA_BYTES, "E_PACK_MANIFEST")
        _need(len(raw) == manifest["bytes"]
              and value.get("status") == "PACKED_CANDIDATE_NOT_TRAINING_RELEASE"
              and value.get("input_identity", {}).get("stage") == scope["stage"]
              and value.get("input_identity", {}).get("split") == scope["split"]
              and value.get("input_identity", {}).get("curation_status_sha256") ==
                  worker_plan["curation_status"]["sha256"], "E_PACK_MANIFEST_BINDING")
        identities[manifest["path"]] = ident
        for source_file in scope["source_files"]:
            relative = source_file["relative_path"]
            entry = curation["outputs"].get(relative)
            _need(type(entry) is dict and entry.get("bytes") == source_file["bytes"]
                  and entry.get("rows") == source_file["rows"]
                  and entry.get("sha256") == source_file["sha256"], "E_CURATED_FILE_BINDING")
    index_path = Path(worker_plan["family_index"]["path"])
    index_id = _path_identity(index_path)
    _need(index_id[2] == EXPECTED_INDEX_BYTES, "E_INDEX_STAT_SIZE")
    identities[str(index_path)] = index_id
    roster_total = 0
    for scope in worker_plan["scopes"]:
        path = Path(scope["roster"]["path"])
        identity = _path_identity(path)
        _need(identity[2] == scope["roster"]["bytes"], "E_ROSTER_STAT_SIZE")
        identities[str(path)] = identity
        roster_total += identity[2]
    _need(roster_total == EXPECTED_ROSTER_TOTAL_BYTES, "E_ROSTER_STAT_TOTAL")
    return identities


def _load_pinned_module(path: Path, expected_sha: str, name: str):
    raw, digest, _ = _read_bounded(path, expected_sha, 2 << 20, "E_MODULE")
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module, digest


def _receipt_output_list(core_receipt: dict, worker_plan: dict, output_dir: Path) -> tuple[dict, int]:
    _need(core_receipt.get("schema") == "yuformer-sft-hash-frame-producer-receipt-v3"
          and core_receipt.get("status") == "PRODUCED_HASH_FRAME_NOT_LABELS"
          and core_receipt.get("plan_sha256") == worker_plan["_sha256"]
          and core_receipt.get("release_authorized") is False
          and core_receipt.get("formal_training_release") is False
          and core_receipt.get("release_gates") == "NOT_EVALUATED"
          and core_receipt.get("release_eligible") is False, "E_PRODUCER_RECEIPT_STATUS")
    _need(core_receipt.get("asset_attribution") ==
          "ROW_LEVEL_UNRESOLVED; pointer source_file_id joins the per-scope source-file catalog; candidate asset set is not row attribution"
          and core_receipt.get("teacher_status_policy") ==
          "unknown for every emitted sample; no source-card hash supplied", "E_OPEN_ATTRIBUTION")
    family = core_receipt.get("family_index", {})
    _need(family.get("path") == worker_plan["family_index"]["path"]
          and family.get("bytes") == EXPECTED_INDEX_BYTES
          and family.get("sha256_from_prior_audit_receipt") == worker_plan["family_index"]["sha256"]
          and family.get("current_file_sha256_recomputed") is False
          and _valid_sha(family.get("scanned_prompt_projection_sha256")), "E_FAMILY_INDEX_PROVENANCE")
    rows_by_scope = {f"{s['stage']}/{s['split']}": s for s in worker_plan["scopes"]}
    receipt_scopes = core_receipt.get("scopes")
    _need(type(receipt_scopes) is list and len(receipt_scopes) == len(EXPECTED_SCOPES),
          "E_OUTPUT_SCOPE_COUNT")
    expected_names = {"producer_receipt.json", "adapter_receipt.json"}
    total_file_bytes = 0
    for item, scope_key in zip(receipt_scopes, EXPECTED_SCOPES):
        plan_scope = rows_by_scope[scope_key]
        stage, split = scope_key.split("/")
        prefix = f"{stage}_{split}"
        _need(item.get("stage") == stage and item.get("split") == split
              and item.get("rows") == plan_scope["record_count"]
              and item.get("status") == "PRODUCED_HASH_FRAME_NOT_LABELS", "E_OUTPUT_SCOPE_BINDING")
        _need(item.get("pack_roster_path") == plan_scope["roster"]["path"]
              and item.get("pack_roster_bytes") == plan_scope["roster"]["bytes"]
              and item.get("pack_roster_sha256") == plan_scope["roster"]["sha256"],
              "E_OUTPUT_ROSTER_BINDING")
        source_ids = {row["source_id"] for row in plan_scope["source_files"]}
        _need(item.get("source_file_catalog_rows") == len(plan_scope["source_files"])
              and _valid_sha(item.get("source_file_catalog_sha256"))
              and type(item.get("source_file_catalog_bytes")) is int
              and 0 < item["source_file_catalog_bytes"] <= MAX_METADATA_BYTES,
              "E_SOURCE_FILE_CATALOG_RECEIPT")
        _need(item.get("source_asset_candidate_rows") == len(source_ids)
              and _valid_sha(item.get("source_asset_candidate_catalog_sha256"))
              and type(item.get("source_asset_candidate_catalog_bytes")) is int
              and 0 < item["source_asset_candidate_catalog_bytes"] <= MAX_METADATA_BYTES,
              "E_CANDIDATE_CATALOG_RECEIPT")
        frame_bytes = item.get("frame_bytes")
        _need(type(frame_bytes) is int and 0 < frame_bytes <= MAX_FRAME_BYTES
              and _valid_sha(item.get("frame_sha256")), "E_FRAME_RECEIPT")
        paths = [("source_file_catalog_path", f"{prefix}_source_file_catalog.jsonl",
                  item["source_file_catalog_bytes"], item["source_file_catalog_sha256"]),
                 ("source_asset_candidate_catalog_path", f"{prefix}_source_asset_candidates.jsonl",
                  item["source_asset_candidate_catalog_bytes"], item["source_asset_candidate_catalog_sha256"]),
                 ("frame_path", f"{prefix}_sampling_frame.jsonl", frame_bytes, item["frame_sha256"])]
        for field, expected_name, size, digest in paths:
            path = Path(item.get(field, ""))
            _need(path.parent == output_dir and path.name == expected_name
                  and _valid_sha(digest), "E_OUTPUT_PATH_BINDING")
            expected_names.add(expected_name)
            total_file_bytes += size
        shards = item.get("pointer_ledger_shards")
        _need(type(shards) is list and len(shards) > 0
              and item.get("pointer_ledger_shard_count") == len(shards)
              and item.get("pointer_ledger_rows") == plan_scope["record_count"]
              and item.get("pointer_ledger_rows") == item.get("rows")
              and _valid_sha(item.get("pointer_ledger_sha256"))
              and item.get("pointer_ledger_roll_sha256") == item.get("pointer_ledger_sha256"),
              "E_POINTER_SCOPE_RECEIPT")
        previous_max = None
        shard_bytes = shard_rows = 0
        for shard_index, shard in enumerate(shards):
            expected_name = f"{prefix}_pointer_ledger_{shard_index:05d}.jsonl"
            path = Path(shard.get("path", ""))
            _need(path.parent == output_dir and path.name == expected_name
                  and type(shard.get("bytes")) is int
                  and 0 < shard["bytes"] <= MAX_POINTER_SHARD_BYTES
                  and type(shard.get("rows")) is int and shard["rows"] > 0
                  and _valid_sha(shard.get("sha256"))
                  and _valid_sha(shard.get("min_sample_id_sha256"))
                  and _valid_sha(shard.get("max_sample_id_sha256"))
                  and shard["min_sample_id_sha256"] <= shard["max_sample_id_sha256"],
                  "E_POINTER_SHARD_RECEIPT")
            _need(previous_max is None or previous_max < shard["min_sample_id_sha256"],
                  "E_POINTER_SHARD_ORDER_CLAIM")
            previous_max = shard["max_sample_id_sha256"]
            expected_names.add(expected_name)
            shard_bytes += shard["bytes"]
            shard_rows += shard["rows"]
            total_file_bytes += shard["bytes"]
        _need(shard_rows == item["pointer_ledger_rows"]
              and shard_bytes == item.get("pointer_ledger_bytes")
              and _valid_sha(item.get("pointer_ledger_min_sample_id_sha256"))
              and _valid_sha(item.get("pointer_ledger_max_sample_id_sha256"))
              and item["pointer_ledger_min_sample_id_sha256"] == shards[0]["min_sample_id_sha256"]
              and item["pointer_ledger_max_sample_id_sha256"] == shards[-1]["max_sample_id_sha256"],
              "E_POINTER_SHARD_TOTALS")
    _need(total_file_bytes <= MAX_OUTPUT_BYTES, "E_OUTPUT_BYTES_CAP")
    return {"expected_names": expected_names, "total_file_bytes_claimed": total_file_bytes}, total_file_bytes


def validate_worker_outputs(worker_plan: dict, worker_plan_sha: str,
                            control_plan_sha: str, output_dir: Path,
                            producer_sha: str, adapter_sha: str) -> dict[str, Any]:
    """Read two small receipts and stat output files; never reread frame/shard bytes."""
    adapter_path = output_dir / "adapter_receipt.json"
    adapter_raw, adapter_digest, adapter_identity = _read_bounded(
        adapter_path, None, MAX_SMALL_RECEIPT_BYTES, "E_ADAPTER_RECEIPT")
    adapter = _loads(adapter_raw, "E_ADAPTER_RECEIPT_JSON")
    expected_adapter_fields = {"schema", "status", "worker_plan_sha256",
        "control_plan_sha256", "producer_source_sha256", "adapter_source_sha256",
        "producer_receipt", "scope_count", "row_count_total",
        "total_output_bytes_claimed", "release_authorized", "formal_training_release",
        "content_readback", "physical_index_sha_recomputed", "note"}
    _need(type(adapter) is dict and set(adapter) == expected_adapter_fields
          and _canonical(adapter) + b"\n" == adapter_raw
          and adapter.get("schema") == "yuformer-sft-hash-frame-adapter-receipt-v1"
          and adapter.get("status") == "PASS_HASH_FRAME_OUTPUT_ACCOUNTING_NOT_RELEASE"
          and adapter.get("worker_plan_sha256") == worker_plan_sha
          and adapter.get("control_plan_sha256") == control_plan_sha
          and adapter.get("producer_source_sha256") == producer_sha
          and adapter.get("adapter_source_sha256") == adapter_sha
          and adapter.get("release_authorized") is False
          and adapter.get("formal_training_release") is False
          and adapter.get("content_readback") is False
          and adapter.get("physical_index_sha_recomputed") is False
          and adapter.get("note") == "producer returned streaming digests; this adapter does not reread frame or pointer-shard contents",
          "E_ADAPTER_RECEIPT_BINDING")
    producer_spec = adapter.get("producer_receipt")
    _need(type(producer_spec) is dict
          and set(producer_spec) == {"path", "bytes", "sha256"}
          and producer_spec.get("path") == "producer_receipt.json"
          and type(producer_spec.get("bytes")) is int
          and producer_spec["bytes"] > 0
          and 0 < producer_spec["bytes"] <= MAX_SMALL_RECEIPT_BYTES
          and _valid_sha(producer_spec.get("sha256")), "E_PRODUCER_RECEIPT_REF")
    producer_path = output_dir / "producer_receipt.json"
    producer_raw, producer_digest, producer_identity = _read_bounded(
        producer_path, producer_spec["sha256"], MAX_SMALL_RECEIPT_BYTES, "E_PRODUCER_RECEIPT")
    _need(len(producer_raw) == producer_spec["bytes"], "E_PRODUCER_RECEIPT_BYTES")
    producer_receipt = _loads(producer_raw, "E_PRODUCER_RECEIPT_JSON")
    _need(_canonical(producer_receipt) + b"\n" == producer_raw, "E_PRODUCER_RECEIPT_CANONICAL")
    output_meta, claimed_bytes = _receipt_output_list(producer_receipt,
        {**worker_plan, "_sha256": worker_plan_sha}, output_dir)
    producer_scopes = producer_receipt["scopes"]
    _need(type(adapter.get("scope_count")) is int
          and adapter.get("scope_count") == len(producer_scopes),
          "E_ADAPTER_SCOPE_COUNT_SUMMARY")
    _need(type(adapter.get("row_count_total")) is int
          and adapter.get("row_count_total") == sum(scope["rows"] for scope in producer_scopes),
          "E_ADAPTER_ROW_COUNT_SUMMARY")
    _need(type(adapter.get("total_output_bytes_claimed")) is int
          and adapter.get("total_output_bytes_claimed") == claimed_bytes,
          "E_ADAPTER_OUTPUT_BYTES_SUMMARY")
    output_dir_stat = output_dir.lstat()
    _need(stat.S_ISDIR(output_dir_stat.st_mode) and not stat.S_ISLNK(output_dir_stat.st_mode),
          "E_OUTPUT_DIRECTORY_TYPE")
    output_dir_identity = _identity_from_stat(output_dir_stat)
    expected_names = output_meta["expected_names"]
    expected_names.add("producer_receipt.json")
    expected_names.add("adapter_receipt.json")
    actual_names = set()
    total_stat_bytes = 0
    for entry in os.scandir(output_dir):
        name = entry.name
        _need(name not in actual_names, "E_OUTPUT_DUPLICATE_NAME")
        actual_names.add(name)
        st = entry.stat(follow_symlinks=False)
        _need(stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode)
              and st.st_nlink == 1, "E_OUTPUT_FILE_TYPE")
        total_stat_bytes += st.st_size
    _need(actual_names == expected_names, "E_OUTPUT_DIRECTORY_CONTENTS")
    _need(total_stat_bytes <= MAX_OUTPUT_BYTES,
          "E_OUTPUT_STAT_TOTAL_CAP")
    # Compare only sizes and file identities after child exit. The worker's
    # streaming SHA claims remain pinned-code claims, not a second content pass.
    output_identities = {}
    for scope_result in producer_receipt["scopes"]:
        file_specs = [(scope_result["frame_path"], scope_result["frame_bytes"]),
                      (scope_result["source_file_catalog_path"], scope_result["source_file_catalog_bytes"]),
                      (scope_result["source_asset_candidate_catalog_path"],
                       scope_result["source_asset_candidate_catalog_bytes"])]
        file_specs.extend((shard["path"], shard["bytes"])
                          for shard in scope_result["pointer_ledger_shards"])
        for path_raw, expected_bytes in file_specs:
            path = Path(path_raw)
            identity = _path_identity(path)
            _need(path.parent == output_dir and identity[2] == expected_bytes,
                  "E_OUTPUT_STAT_SIZE")
            output_identities[str(path)] = identity
    output_identities[str(producer_path)] = producer_identity
    output_identities[str(adapter_path)] = adapter_identity
    _need(_path_identity(producer_path) == producer_identity
          and _path_identity(adapter_path) == adapter_identity, "E_SMALL_RECEIPT_STAT")
    _need(_stat_identity_map(output_identities) == output_identities
          and _identity_from_stat(output_dir.lstat()) == output_dir_identity,
          "E_OUTPUT_POSTFLIGHT_CHANGED")
    return {"adapter_receipt_sha256": adapter_digest,
            "producer_receipt_sha256": producer_digest,
            "scopes": len(EXPECTED_SCOPES),
            "rows": sum(x["record_count"] for x in worker_plan["scopes"]),
            "output_file_count": len(actual_names),
            "output_bytes_claimed": claimed_bytes,
            "output_bytes_stat_total": total_stat_bytes,
            "content_readback": False,
            "claims_independent_content_rehash": False}


def _ticket_validate(ticket: dict, ticket_sha: str, control: dict,
                     worker_plan_sha: str, control_path: Path,
                     control_sha: str) -> None:
    required = {"schema", "status", "execution_authorized", "release_authorized",
        "formal_training_release", "gpu_allowed", "ticket_id", "control_plan_path",
        "control_plan_sha256", "worker_plan_path", "worker_plan_sha256", "adapter_path",
        "adapter_sha256", "producer_path", "producer_sha256", "attempt_directory",
        "output_directory", "limits", "input_identity_summary_sha256"}
    _need(type(ticket) is dict and set(ticket) == required, "E_TICKET_FIELDS")
    _need(ticket.get("schema") == "yuformer-sft-hash-frame-root-ticket-v1"
          and ticket.get("status") == TICKET_STATUS
          and ticket.get("execution_authorized") is True
          and ticket.get("release_authorized") is False
          and ticket.get("formal_training_release") is False
          and ticket.get("gpu_allowed") is False, "E_TICKET_STATUS")
    _need(ticket.get("ticket_id") and type(ticket.get("ticket_id")) is str
          and ticket.get("worker_plan_path") == control["worker_plan_path"]
          and ticket.get("worker_plan_sha256") == worker_plan_sha
          and ticket.get("adapter_path") == str(SELF)
          and ticket.get("adapter_sha256") == control["adapter_sha256"]
          and ticket.get("control_plan_path") == str(control_path)
          and ticket.get("control_plan_sha256") == control_sha
          and ticket.get("producer_path") == str(PRODUCER)
          and ticket.get("producer_sha256") == PRODUCER_SHA256
          and ticket.get("attempt_directory") == control["attempt_directory"]
          and ticket.get("output_directory") == control["output_directory"],
          "E_TICKET_BINDING")
    _need(ticket.get("limits") == control["limits"], "E_TICKET_LIMITS")
    _need(ticket.get("input_identity_summary_sha256") == control["input_identity_summary_sha256"],
          "E_TICKET_INPUT_SUMMARY")
    _need(_valid_sha(ticket_sha), "E_TICKET_SHA")


def _check_control(control: dict, control_raw: bytes, *, execute: bool,
                   worker: bool = False) -> None:
    required = {"schema", "status", "execution_authorized", "formal_training_release",
        "gpu_allowed", "adapter_path", "adapter_sha256", "producer_path", "producer_sha256",
        "producer_test_path", "producer_test_sha256", "producer_manifest_path",
        "producer_manifest_sha256", "worker_plan_path", "worker_plan_sha256",
        "python_executable", "attempt_directory", "output_directory", "ticket_path",
        "limits", "input_identity_summary_sha256"}
    _need(type(control) is dict and set(control) == required, "E_CONTROL_FIELDS")
    expected_status = AUTHORIZED if execute else PREPARED
    _need(control.get("schema") == "yuformer-sft-hash-frame-execution-control-v1"
          and control.get("status") == expected_status
          and control.get("execution_authorized") is execute
          and control.get("formal_training_release") is False
          and control.get("gpu_allowed") is False
          and _canonical(control) + b"\n" == control_raw, "E_CONTROL_STATUS")
    _need(CANDIDATE.is_dir() and not CANDIDATE.is_symlink()
          and ATTEMPTS.parent == CANDIDATE, "E_CANDIDATE_ROOT")
    _, self_sha, _ = _read_bounded(SELF, None, 2 << 20, "E_ADAPTER_SELF")
    _need(control.get("adapter_path") == str(SELF)
          and control.get("adapter_sha256") == self_sha
          and _valid_sha(control.get("adapter_sha256")), "E_ADAPTER_SELF_PIN")
    _need(control.get("producer_path") == str(PRODUCER)
          and control.get("producer_sha256") == PRODUCER_SHA256
          and control.get("producer_test_path") == str(PRODUCER_TEST)
          and control.get("producer_test_sha256") == PRODUCER_TEST_SHA256
          and control.get("producer_manifest_path") == str(PRODUCER_MANIFEST)
          and control.get("producer_manifest_sha256") == PRODUCER_MANIFEST_SHA256,
          "E_PRODUCER_PINS")
    _need((execute and _valid_sha(control.get("input_identity_summary_sha256")))
          or (not execute and control.get("input_identity_summary_sha256") is None),
          "E_INPUT_SUMMARY_SHA")
    _need(control.get("limits") == {
        "raw_headroom_min_bytes": MIN_RAW_HEADROOM_BYTES,
        "effective_headroom_min_bytes": MIN_EFFECTIVE_HEADROOM_BYTES,
        "parent_as_bytes": MAX_PARENT_AS_BYTES,
        "worker_as_bytes": MAX_WORKER_AS_BYTES,
        "owned_tree_rss_bytes": MAX_TREE_RSS_BYTES,
        "minimum_free_bytes": MIN_FREE_BYTES,
        "nice_minimum": NICE_MINIMUM,
        "cuda_visible_devices": "",
        "omp_threads": 1,
        "blas_threads": 1,
        "timeout_seconds": TIMEOUT_SECONDS,
        "family_index_logical_bytes": EXPECTED_INDEX_BYTES,
        "roster_logical_bytes": EXPECTED_ROSTER_TOTAL_BYTES,
        "scratch_bytes": MAX_SCRATCH_BYTES,
        "scratch_journal_reserve_bytes": SCRATCH_JOURNAL_RESERVE_BYTES,
        "sqlite_cache_bytes": SQLITE_CACHE_BYTES,
        "output_total_bytes": MAX_OUTPUT_BYTES,
        "source_payload_reads": 0,
        "packed_array_reads": 0,
        "old_database_reads": 0,
        "controller_output_content_readback": False}, "E_CONTROL_LIMITS")
    _need(Path(control["worker_plan_path"]).is_absolute()
          and _valid_sha(control.get("worker_plan_sha256")), "E_WORKER_PLAN_REF")
    _need(Path(control["python_executable"]).is_absolute()
          and Path(control["python_executable"]).resolve() == Path(sys.executable).resolve(),
          "E_PYTHON_EXECUTABLE")
    attempt = Path(control["attempt_directory"])
    output = Path(control["output_directory"])
    _need(attempt.is_absolute() and attempt.parent == ATTEMPTS
          and output == attempt / "worker-output", "E_ATTEMPT_OUTPUT_LAYOUT")
    worker_plan_path = Path(control["worker_plan_path"])
    _need(attempt not in worker_plan_path.parents, "E_WORKER_PLAN_OUTSIDE_ATTEMPT")
    _need(not attempt.is_symlink() and not output.is_symlink(), "E_OUTPUT_SYMLINK")
    if worker:
        _need(attempt.is_dir() and output.parent == attempt and not output.exists(),
              "E_WORKER_ATTEMPT_STATE")
    else:
        _need(not attempt.exists() and not output.exists(), "E_OUTPUT_ALREADY_EXISTS")
    if execute:
        ticket_value = control.get("ticket_path")
        _need(type(ticket_value) is str, "E_TICKET_REF")
        ticket_path = Path(ticket_value)
        _need(ticket_path.is_absolute()
              and ticket_path != attempt
              and attempt not in ticket_path.parents,
              "E_TICKET_REF")
    else:
        _need(control.get("ticket_path") is None,
              "E_PREPARED_TICKET_PRESENT")


def _snapshot(pins: dict[str, str]) -> dict[str, dict[str, Any]]:
    result = {}
    for path, expected_sha in pins.items():
        _, digest, ident = _read_bounded(Path(path), expected_sha, 2 << 20, "E_SOURCE_PIN")
        result[path] = {"sha256": digest, "identity": ident}
    return result


def _code_pin_inputs(control: dict, control_path: Path, control_sha: str, worker_plan_sha: str,
                    ticket_sha: str | None = None) -> dict[str, str]:
    """One exact path→digest set for controller preflight and postflight."""
    pins = {str(SELF): control["adapter_sha256"], str(PRODUCER): PRODUCER_SHA256,
        str(PRODUCER_TEST): PRODUCER_TEST_SHA256,
        str(PRODUCER_MANIFEST): PRODUCER_MANIFEST_SHA256,
        str(OBSERVER): OBSERVER_SHA256, str(GUARD): GUARD_SHA256,
        str(GUARD_CONFIG): GUARD_CONFIG_SHA256,
        str(control_path): control_sha,
        control["worker_plan_path"]: worker_plan_sha}
    if ticket_sha is not None:
        pins[control["ticket_path"]] = ticket_sha
    return pins


def _input_stats(worker_plan: dict) -> dict[str, list[int]]:
    stats = {worker_plan["family_index"]["path"]:
             _path_identity(Path(worker_plan["family_index"]["path"]))}
    for scope in worker_plan["scopes"]:
        for spec in (scope["manifest"], scope["roster"]):
            stats[spec["path"]] = _path_identity(Path(spec["path"]))
            _need(stats[spec["path"]][2] == spec["bytes"], "E_INPUT_STAT_BYTES")
    _need(stats[worker_plan["family_index"]["path"]][2] == EXPECTED_INDEX_BYTES,
          "E_INDEX_STAT_BYTES")
    return stats


def _complete_input_identities(worker_plan: dict, metadata: dict[str, list[int]]) -> dict[str, list[int]]:
    result = dict(metadata)
    for path, identity in _input_stats(worker_plan).items():
        if path in result:
            _need(result[path] == identity, "E_INPUT_IDENTITY_ALIAS")
        result[path] = identity
    return result


def _input_identity_summary(worker_plan_sha: str,
                            identities: dict[str, list[int]]) -> str:
    _need(_valid_sha(worker_plan_sha), "E_INPUT_SUMMARY_PLAN_SHA")
    value = {"schema": "yuformer-sft-hash-frame-input-identities-v1",
             "worker_plan_sha256": worker_plan_sha,
             "paths": {path: identities[path] for path in sorted(identities)}}
    return hashlib.sha256(_canonical(value)).hexdigest()


def _stat_identity_map(identities: dict[str, list[int]]) -> dict[str, list[int]]:
    return {path: _path_identity(Path(path)) for path in identities}


def _headroom(guard_module, config: dict) -> dict:
    admission = guard_module.headroom(config)
    _need(admission.get("admitted") is True
          and admission.get("raw_headroom_bytes", 0) >= MIN_RAW_HEADROOM_BYTES
          and admission.get("effective_headroom_bytes", 0) >= MIN_EFFECTIVE_HEADROOM_BYTES,
          "E_ORIGINAL_GUARD_NOT_ADMITTED")
    return admission


def _worker_main(control_path: Path, control_sha: str,
                 worker_plan_path: Path, worker_plan_sha: str,
                 ticket_path: Path, ticket_sha: str) -> int:
    control_raw, actual_control_sha, _ = _read_bounded(
        control_path, control_sha, MAX_CONTROL_BYTES, "E_WORKER_CONTROL")
    control = _loads(control_raw, "E_WORKER_CONTROL_JSON")
    _check_control(control, control_raw, execute=True, worker=True)
    _need(control.get("adapter_path") == str(SELF)
          and control.get("producer_path") == str(PRODUCER)
          and control.get("producer_sha256") == PRODUCER_SHA256
          and control.get("producer_test_path") == str(PRODUCER_TEST)
          and control.get("producer_test_sha256") == PRODUCER_TEST_SHA256
          and control.get("producer_manifest_path") == str(PRODUCER_MANIFEST)
          and control.get("producer_manifest_sha256") == PRODUCER_MANIFEST_SHA256
          and control.get("worker_plan_path") == str(worker_plan_path)
          and control.get("worker_plan_sha256") == worker_plan_sha
          and control.get("ticket_path") == str(ticket_path)
          and Path(control["ticket_path"]) == ticket_path,
          "E_WORKER_CONTROL_BINDING")
    _, self_digest, _ = _read_bounded(SELF, control["adapter_sha256"], 2 << 20,
                                     "E_WORKER_ADAPTER_PIN")
    _need(Path(control["output_directory"]) == Path(control["attempt_directory"]) / "worker-output"
          and Path(control["output_directory"]) == Path(control["output_directory"]).absolute(),
          "E_WORKER_OUTPUT_LAYOUT")
    worker_raw, actual_plan_sha, _ = _read_bounded(
        worker_plan_path, worker_plan_sha, MAX_WORKER_PLAN_BYTES, "E_WORKER_PLAN")
    worker_plan = _loads(worker_raw, "E_WORKER_PLAN_JSON")
    _check_worker_plan(worker_plan, worker_raw)
    ticket, ticket_raw, _ = _load_json(ticket_path, ticket_sha, MAX_CONTROL_BYTES, "E_ROOT_TICKET")
    _need(_canonical(ticket) + b"\n" == ticket_raw, "E_TICKET_CANONICAL")
    # Ticket binds a fixed control plan's source identity summary; the summary is
    # recomputed from the canonical worker-plan SHA and exact outputs/limits.
    control_plan_sha = actual_control_sha
    _ticket_validate(ticket, ticket_sha, control, actual_plan_sha, control_path,
                     actual_control_sha)
    _need(ticket.get("worker_plan_path") == str(worker_plan_path)
          and ticket.get("worker_plan_sha256") == actual_plan_sha
          and ticket.get("adapter_path") == str(SELF)
          and ticket.get("producer_path") == str(PRODUCER)
          and ticket.get("producer_sha256") == PRODUCER_SHA256
          and ticket.get("output_directory") == worker_plan["output_dir"]
          and ticket.get("status") == TICKET_STATUS
          and ticket.get("execution_authorized") is True
          and ticket.get("formal_training_release") is False
          and ticket.get("gpu_allowed") is False, "E_WORKER_TICKET_BINDING")
    _need(ticket.get("adapter_sha256") == self_digest
          and ticket.get("input_identity_summary_sha256") == control["input_identity_summary_sha256"],
          "E_WORKER_TICKET_SUMMARY")
    worker_identities = _complete_input_identities(
        worker_plan, _check_outer_metadata(worker_plan, actual_plan_sha))
    _need(_input_identity_summary(actual_plan_sha, worker_identities)
          == control["input_identity_summary_sha256"], "E_WORKER_INPUT_IDENTITY_SUMMARY")
    _need(Path(worker_plan["output_dir"]).is_absolute()
          and not Path(worker_plan["output_dir"]).exists()
          and not Path(worker_plan["output_dir"]).is_symlink(), "E_WORKER_OUTPUT_FRESH")
    soft_as, hard_as = resource.getrlimit(resource.RLIMIT_AS)
    _need(soft_as == MAX_WORKER_AS_BYTES and hard_as == MAX_WORKER_AS_BYTES,
          "E_WORKER_AS_LIMIT")
    _need(os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and os.environ.get("OMP_NUM_THREADS") == "1"
          and os.environ.get("OPENBLAS_NUM_THREADS") == "1"
          and os.environ.get("MKL_NUM_THREADS") == "1", "E_WORKER_ENV")
    producer_raw, producer_sha, _ = _read_bounded(
        PRODUCER, PRODUCER_SHA256, 2 << 20, "E_PRODUCER_SOURCE")
    module = types.ModuleType("pinned_hash_frame_producer_v7")
    module.__file__ = str(PRODUCER)
    exec(compile(producer_raw, str(PRODUCER), "exec"), module.__dict__)
    try:
        result = module.produce_hash_frame(worker_plan_path,
                                           expected_plan_sha256=actual_plan_sha)
    except module.FrameBuildError as exc:
        # A trusted producer error is converted to its stable code only. Never
        # copy parser context, row content, or arbitrary exception text to logs.
        raise AdapterFailure(_producer_failure_code(module, exc)) from None
    _need(result.get("status") == "PRODUCED_HASH_FRAME_NOT_LABELS"
          and result.get("release_authorized") is False
          and result.get("release_eligible") is False, "E_PRODUCER_RETURN")
    output_dir = Path(worker_plan["output_dir"])
    producer_receipt_path = output_dir / "producer_receipt.json"
    producer_receipt_raw, producer_receipt_sha, producer_receipt_identity = _read_bounded(
        producer_receipt_path, result["receipt_sha256"], MAX_SMALL_RECEIPT_BYTES,
        "E_PRODUCER_RECEIPT_AFTER_WRITE")
    _need(len(producer_receipt_raw) == result["receipt_bytes"], "E_PRODUCER_RECEIPT_SIZE")
    producer_receipt = _loads(producer_receipt_raw, "E_PRODUCER_RECEIPT_JSON")
    _need(_canonical(producer_receipt) + b"\n" == producer_receipt_raw,
          "E_PRODUCER_RECEIPT_CANONICAL")
    adapter_receipt = _make_adapter_receipt(
        actual_plan_sha, control_plan_sha, producer_sha, self_digest, producer_receipt,
        producer_receipt_sha, len(producer_receipt_raw))
    adapter_receipt_raw = _canonical(adapter_receipt) + b"\n"
    _write_once(output_dir / "adapter_receipt.json", adapter_receipt_raw,
                MAX_SMALL_RECEIPT_BYTES, "E_ADAPTER_RECEIPT")
    print(json.dumps({"status": adapter_receipt["status"],
                      "producer_receipt_sha256": producer_receipt_sha,
                      "adapter_receipt_bytes": len(adapter_receipt_raw),
                      "adapter_receipt_sha256": hashlib.sha256(adapter_receipt_raw).hexdigest(),
                      "scope_count": adapter_receipt["scope_count"],
                      "rows": adapter_receipt["row_count_total"],
                      "release_authorized": False}, sort_keys=True))
    return 0


def _make_adapter_receipt(worker_plan_sha: str, control_plan_sha: str,
                          producer_sha: str, adapter_sha: str,
                          producer_receipt: dict, producer_receipt_sha: str,
                          producer_receipt_bytes: int) -> dict:
    scopes = producer_receipt["scopes"]
    return {
        "schema": "yuformer-sft-hash-frame-adapter-receipt-v1",
        "status": "PASS_HASH_FRAME_OUTPUT_ACCOUNTING_NOT_RELEASE",
        "worker_plan_sha256": worker_plan_sha,
        "control_plan_sha256": control_plan_sha,
        "producer_source_sha256": producer_sha,
        "adapter_source_sha256": adapter_sha,
        "producer_receipt": {"path": "producer_receipt.json",
                              "bytes": producer_receipt_bytes,
                              "sha256": producer_receipt_sha},
        "scope_count": len(scopes),
        "row_count_total": sum(row["rows"] for row in scopes),
        "total_output_bytes_claimed": sum(
            row["frame_bytes"] + row["pointer_ledger_bytes"]
            + row["source_asset_candidate_catalog_bytes"]
            + row["source_file_catalog_bytes"] for row in scopes),
        "release_authorized": False,
        "formal_training_release": False,
        "content_readback": False,
        "physical_index_sha_recomputed": False,
        "note": "producer returned streaming digests; this adapter does not reread frame or pointer-shard contents"
    }


def _prepare_attempt(control: dict) -> tuple[Path, Path, Path]:
    attempt = Path(control["attempt_directory"])
    output = Path(control["output_directory"])
    _need(not attempt.exists() and not attempt.is_symlink()
          and not output.exists() and not output.is_symlink(), "E_ATTEMPT_NOT_FRESH")
    _need(not ATTEMPTS.exists() or (ATTEMPTS.is_dir() and not ATTEMPTS.is_symlink()),
          "E_ATTEMPTS_ROOT")
    ATTEMPTS.mkdir(mode=0o700, parents=True, exist_ok=True)
    attempt.mkdir(mode=0o700, parents=False)
    tmp = attempt / "tmp"
    tmp.mkdir(mode=0o700)
    log = attempt / "worker.log"
    return attempt, tmp, log


def _set_limit(kind: int, soft: int, hard: int) -> None:
    old_soft, old_hard = resource.getrlimit(kind)
    _need(old_hard == resource.RLIM_INFINITY or old_hard >= hard, "E_INHERITED_HARD_LIMIT")
    resource.setrlimit(kind, (soft, hard))


def _status_write(path: Path, value: dict) -> str:
    raw = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    return _write_once(path, raw, MAX_CONTROL_BYTES, "E_STATUS")


def _execute(control: dict, control_path: Path, control_sha: str, worker_plan: dict,
             worker_plan_sha: str, ticket: dict, ticket_sha: str,
             input_stats_before: dict[str, list[int]], code_pins_before: dict,
             guard_module, observer_module, guard_config: dict, preflight_admission: dict) -> int:
    attempt = Path(control["attempt_directory"])
    tmp, log = attempt / "tmp", attempt / "worker.log"
    observer_owner = None
    child = None
    known = {}
    peak_rss = sample_count = 0
    timed_out = over_rss = False
    started = datetime.now(timezone.utc).isoformat()
    status = {"schema": "yuformer-sft-hash-frame-controller-status-v1",
        "status": "RUNNING", "control_plan_sha256": control_sha,
        "worker_plan_sha256": worker_plan_sha, "ticket_sha256": ticket_sha,
        "started_at": started, "gpu_allowed": False, "release_authorized": False,
        "payload_content_reads_by_controller": 0, "family_index_content_reads_by_controller": 0,
        "roster_content_reads_by_controller": 0, "source_payload_reads_by_controller": 0,
        "packed_array_reads_by_controller": 0, "input_stats_before": input_stats_before,
        "code_pins_before": code_pins_before, "guard_admission_before": preflight_admission,
        "limits": control["limits"], "attempt_directory": str(attempt),
        "worker_output_directory": str(control["output_directory"]),
        "python_executable": sys.executable}
    try:
        attempt, tmp, log = _prepare_attempt(control)
        observer_owner = observer_module.proc_record(os.getpid())
        os.setpriority(os.PRIO_PROCESS, 0, max(NICE_MINIMUM, os.getpriority(os.PRIO_PROCESS, 0)))
        env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
               "TZ": "UTC", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "NUMEXPR_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1", "TMPDIR": str(tmp)}
        def child_limits():
            _set_limit(resource.RLIMIT_AS, MAX_WORKER_AS_BYTES, MAX_WORKER_AS_BYTES)
            _set_limit(resource.RLIMIT_CPU, TIMEOUT_SECONDS, TIMEOUT_SECONDS)
            _set_limit(resource.RLIMIT_FSIZE, MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES)
        with log.open("xb") as log_handle:
            command = [sys.executable, str(SELF), "--worker",
                "--control-plan", str(control_path), "--control-plan-sha256", control_sha,
                "--worker-plan", control["worker_plan_path"],
                "--worker-plan-sha256", worker_plan_sha,
                "--ticket", control["ticket_path"], "--ticket-sha256", ticket_sha]
            child = subprocess.Popen(command, cwd=str(CANDIDATE), env=env,
                stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True,
                preexec_fn=child_limits)
            child_record = observer_module.proc_record(child.pid)
            known[(child.pid, child_record["process_start_ticks"])] = child_record
            status["child_started"] = True
            status["child_process"] = child_record
            status["child_nice"] = os.getpriority(os.PRIO_PROCESS, child.pid)
            child_started = time.monotonic()
            next_guard = child_started
            while child.poll() is None:
                tree = observer_module.descendant_tree_snapshot(
                    observer_owner["pid"], observer_owner["process_start_ticks"], known)
                own_now = observer_module.proc_record(observer_owner["pid"])
                rss = own_now["rss_bytes"] + sum(item["rss_bytes"] for item in tree)
                peak_rss = max(peak_rss, rss)
                sample_count += 1
                now = time.monotonic()
                if now >= next_guard:
                    admission = _headroom(guard_module, guard_config)
                    status["guard_admission_last"] = admission
                    next_guard = now + 10
                if rss > MAX_TREE_RSS_BYTES:
                    over_rss = True
                    raise AdapterFailure("E_OWNED_TREE_RSS_CAP")
                if now - child_started > TIMEOUT_SECONDS:
                    timed_out = True
                    raise AdapterFailure("E_WORKER_WALL_TIMEOUT")
                if log.stat().st_size > 2 << 20:
                    raise AdapterFailure("E_LOG_CAP")
                try:
                    child.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
            log_handle.flush()
            os.fsync(log_handle.fileno())
            status["child_returncode"] = child.returncode
        _need(child.returncode == 0, "E_WORKER_EXIT")
    except BaseException as exc:
        status.update(_failure(exc))
    finally:
        if observer_owner is not None:
            try:
                cleanup = observer_module.terminate_owned_descendants(
                    observer_owner["pid"], observer_owner["process_start_ticks"], known,
                    term_grace=1, kill_grace=2, poll_interval=0.05)
            except BaseException as exc:
                cleanup = {"termination_complete": False,
                           "members_before": None, "members_after": None,
                           "cleanup_error_type": type(exc).__name__}
        else:
            cleanup = {"termination_complete": child is None,
                       "members_before": [], "members_after": [],
                       "scope": "observer was not initialized; no child launch attempted"}
        status["cleanup"] = cleanup
        if child is not None:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                status["child_reap_error"] = True
            status["child_returncode"] = child.returncode
        if observer_owner is not None:
            try:
                status["no_descendants"] = not observer_module.descendant_tree_snapshot(
                    observer_owner["pid"], observer_owner["process_start_ticks"], known)
            except BaseException as exc:
                status.update(no_descendants=False, descendant_check_error=type(exc).__name__)
        else:
            status["no_descendants"] = child is None
        try:
            status["input_stats_after"] = _stat_identity_map(input_stats_before)
            status["inputs_stable"] = status["input_stats_after"] == input_stats_before
        except BaseException as exc:
            status.update(inputs_stable=False, input_postflight_error=type(exc).__name__)
        try:
            pins = _code_pin_inputs(control, control_path, control_sha,
                                    worker_plan_sha, ticket_sha)
            status["code_pins_after"] = _snapshot(pins)
            status["code_pins_stable"] = status["code_pins_after"] == code_pins_before
        except BaseException as exc:
            status.update(code_pins_stable=False, source_postflight_error=type(exc).__name__)
        try:
            if child is not None and child.returncode == 0:
                status["worker_receipt_validation"] = validate_worker_outputs(
                    worker_plan, worker_plan_sha, control_sha, Path(control["output_directory"]),
                    PRODUCER_SHA256, control["adapter_sha256"])
                status["worker_receipts_valid"] = True
            else:
                status["worker_receipts_valid"] = False
        except BaseException as exc:
            status.update(worker_receipts_valid=False, receipt_validation_error=type(exc).__name__)
        output_exists = Path(control["output_directory"]).exists()
        status.update(sampled_parent_descendant_rss_max_bytes=peak_rss,
                      rss_samples=sample_count, timed_out=timed_out,
                      tree_rss_cap_exceeded=over_rss,
                      completed_at=datetime.now(timezone.utc).isoformat(),
                      worker_output_exists_after=output_exists)
        try:
            _, log_sha, log_ident = _read_bounded(log, None, 2 << 20, "E_WORKER_LOG")
            status["worker_log"] = {"path": str(log), "bytes": log_ident[2], "sha256": log_sha}
        except BaseException as exc:
            status["log_capture_error"] = type(exc).__name__
        success = (child is not None and child.returncode == 0
            and observer_owner is not None
            and status.get("worker_receipts_valid") is True
            and status.get("inputs_stable") is True
            and status.get("code_pins_stable") is True
            and status.get("no_descendants") is True
            and cleanup.get("termination_complete") is True
            and not cleanup.get("members_before")
            and status.get("child_nice", 0) >= NICE_MINIMUM
            and not timed_out and not over_rss
            and not any(key in status for key in ("exception_type", "input_postflight_error",
                "source_postflight_error", "receipt_validation_error", "log_capture_error")))
        status["failed_partial_output_retained"] = (not success and output_exists)
        status.update(status=("PASS_HASH_FRAME_ACCOUNTING_NOT_TRAINING_RELEASE" if success
                              else "FAIL_PRESERVE_HASH_FRAME_EVIDENCE"),
                      controller_returncode=0 if success else 1,
                      release_authorized=False, formal_training_release=False)
        try:
            status_sha = _status_write(attempt / "controller_status.json", status)
            status["controller_status_sha256"] = status_sha
        except BaseException:
            # An incomplete or unwritable status is not upgraded to PASS.
            return 1
    print(json.dumps({"status": status["status"],
        "controller_returncode": status["controller_returncode"],
        "child_returncode": status.get("child_returncode"),
        "worker_receipts_valid": status.get("worker_receipts_valid"),
        "inputs_stable": status.get("inputs_stable"),
        "code_pins_stable": status.get("code_pins_stable"),
        "no_descendants": status.get("no_descendants"),
        "status_path": str(attempt / "controller_status.json"),
        "status_sha256": status.get("controller_status_sha256")}, sort_keys=True))
    return status["controller_returncode"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-plan", type=Path)
    parser.add_argument("--control-plan-sha256")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-plan", type=Path)
    parser.add_argument("--worker-plan-sha256")
    parser.add_argument("--ticket", type=Path)
    parser.add_argument("--ticket-sha256")
    args = parser.parse_args(argv)
    try:
        if args.worker:
            _need(args.control_plan and args.control_plan_sha256
                  and args.worker_plan and args.worker_plan_sha256 and args.ticket and args.ticket_sha256
                  and not args.preflight_only and not args.execute,
                  "E_WORKER_CLI")
            return _worker_main(args.control_plan, args.control_plan_sha256,
                                args.worker_plan, args.worker_plan_sha256,
                                args.ticket, args.ticket_sha256)
        _need(args.control_plan and args.control_plan_sha256
              and (args.preflight_only ^ args.execute), "E_CONTROLLER_CLI")
        _need(args.control_plan.is_absolute(), "E_CONTROL_PATH_ABSOLUTE")
        _need((args.execute and args.ticket and args.ticket_sha256)
              or (args.preflight_only and not args.ticket and not args.ticket_sha256),
              "E_CONTROLLER_TICKET_CLI")
        _set_limit(resource.RLIMIT_AS, MAX_PARENT_AS_BYTES, MAX_WORKER_AS_BYTES)
        control_raw, control_sha, _ = _read_bounded(
            args.control_plan, args.control_plan_sha256, MAX_CONTROL_BYTES, "E_CONTROL")
        control = _loads(control_raw, "E_CONTROL_JSON")
        _check_control(control, control_raw, execute=args.execute)
        worker_raw, worker_sha, _ = _read_bounded(
            Path(control["worker_plan_path"]), control["worker_plan_sha256"],
            MAX_WORKER_PLAN_BYTES, "E_WORKER_PLAN")
        worker_plan = _loads(worker_raw, "E_WORKER_PLAN_JSON")
        _check_worker_plan(worker_plan, worker_raw)
        _need(worker_plan["output_dir"] == control["output_directory"], "E_OUTPUT_PATH_CONTROL_BINDING")
        metadata_identities = _check_outer_metadata(worker_plan, worker_sha)
        input_stats_before = _complete_input_identities(worker_plan, metadata_identities)
        input_summary = _input_identity_summary(worker_sha, input_stats_before)
        if args.execute:
            _need(_valid_sha(args.ticket_sha256), "E_TICKET_SHA_FORMAT")
            _need(input_summary == control["input_identity_summary_sha256"],
                  "E_CONTROL_INPUT_IDENTITY_SUMMARY")
        ticket = None
        ticket_sha = None
        if args.execute:
            _need(str(Path(args.ticket).absolute()) == control["ticket_path"], "E_TICKET_PATH_CONTROL")
            ticket, ticket_raw, _ = _load_json(Path(args.ticket), args.ticket_sha256,
                                      MAX_CONTROL_BYTES, "E_ROOT_TICKET")
            _need(_canonical(ticket) + b"\n" == ticket_raw, "E_TICKET_CANONICAL")
            ticket_sha = args.ticket_sha256
            _ticket_validate(ticket, ticket_sha, control, worker_sha,
                             args.control_plan, control_sha)
        source_pins = _code_pin_inputs(control, args.control_plan, control_sha,
                                       worker_sha, ticket_sha)
        code_pins_before = _snapshot(source_pins)
        guard_config, _, _ = _load_json(GUARD_CONFIG, GUARD_CONFIG_SHA256, 2 << 20,
                                        "E_GUARD_CONFIG")
        guard_module, _ = _load_pinned_module(GUARD, GUARD_SHA256, "hash_frame_resource_guard")
        observer_module, _ = _load_pinned_module(OBSERVER, OBSERVER_SHA256,
                                                 "hash_frame_owned_tree_observer")
        admission = _headroom(guard_module, guard_config)
        _need(observer_module.phase_census_complete(), "E_PHASE_CENSUS_NOT_READY")
        _need(shutil.disk_usage(ATTEMPTS.parent).free >= MIN_FREE_BYTES, "E_DISK_FREE")
        if args.preflight_only:
            _need(ticket is None and not args.execute, "E_PREFLIGHT_TICKET")
            print(json.dumps({"status": "PASS_METADATA_ONLY_PREFLIGHT_NOT_AUTHORIZED",
                "worker_started": False, "ticket_read": False, "small_metadata_files": len(metadata_identities),
                "input_identity_summary_sha256": input_summary,
                "input_identity_path_count": len(input_stats_before),
                "family_index_stat_only": True, "roster_stat_only": True,
                "family_index_bytes": EXPECTED_INDEX_BYTES,
                "roster_bytes_total": EXPECTED_ROSTER_TOTAL_BYTES,
                "source_payload_reads": 0, "packed_array_reads": 0,
                "guard_admitted": True, "release_authorized": False}, sort_keys=True))
            return 0
        _need(args.execute and ticket is not None and ticket_sha is not None, "E_EXECUTION_NOT_AUTHORIZED")
        _need(Path(control["attempt_directory"]).parent == ATTEMPTS, "E_ATTEMPT_ROOT")
        _need(shutil.disk_usage(ATTEMPTS.parent).free >= MIN_FREE_BYTES, "E_ATTEMPT_DISK_FREE")
        return _execute(control, args.control_plan, control_sha, worker_plan, worker_sha, ticket,
                        ticket_sha, input_stats_before, code_pins_before,
                        guard_module, observer_module, guard_config, admission)
    except BaseException as exc:
        print(json.dumps({"status": "FAIL_ADAPTER_PREFLIGHT", **_failure(exc),
            "worker_started": False, "source_payload_reads": 0, "packed_array_reads": 0,
            "release_authorized": False}, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

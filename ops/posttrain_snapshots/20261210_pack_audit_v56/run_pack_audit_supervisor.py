#!/usr/bin/env python3
"""Prepare-only bounded supervisor for the V5 streaming packed-array audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
import types
import uuid
from datetime import datetime, timezone
from pathlib import Path

if not __debug__:
    raise RuntimeError("E_OPTIMIZED_SUPERVISOR_REFUSED")

BUILD = Path("/opt/yuformer-build")
ROOT = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer")
CANDIDATE = BUILD / "v5_full_pack_stream_audit_20261210_v6"
WORKER = CANDIDATE / "audit_packed_arrays_stream.py"
FIXTURES = CANDIDATE / "tests/test_stream_pack_audit.py"
WORKER_SHA256 = "443ef53d36786d2da63b3343f71755e3be0996e3aecfef3dbb04be2486d5dfa5"
FIXTURES_SHA256 = "52f0354dcd2973ad554ad4c559809648527f58cc283bc5b327f062c473fa05eb"
SUPERVISOR_FIXTURES = Path(__file__).resolve().with_name("test_supervisor_receipt.py")
SUPERVISOR_FIXTURES_SHA256 = "d1a0fddbb4af67b77bc1969b9419c91a0a78c7fdf47c15e64a9716222aab497f"
WORKER_TEMPLATE = CANDIDATE / "plan_template.json"
WORKER_TEMPLATE_SHA256 = "3cebff2408427e4ee5cb12e460a7ae6636c1a24bd93fdc66af7bb8031a084b32"
WORKER_INVENTORY = CANDIDATE / "pack_input_inventory.json"
WORKER_INVENTORY_SHA256 = "9c77e6a6abe87a27e4db0fe0251ab644fdea81876198b636bcd8062d04bcaf40"
WORKER_README = CANDIDATE / "README.md"
WORKER_README_SHA256 = "4cea787b17eb00feeb4b8d4a720b219dfba505dae488744c8e39edb970b71a67"
PUBLICATION_HELPER = ROOT / "sft/src/yuformer_sft/publication.py"
PUBLICATION_HELPER_SHA256 = "78fd3417797078b17127b0164bf6f97ec601a2a989b12843831e76ee303c0052"
PRIOR_AUDIT = BUILD / "v5_selected_scope_audit_execution_20261210_v10_buffered/actual-a1/worker-output/audit_aggregate.json"
PRIOR_AUDIT_SHA256 = "60d5c8d5879a28d7c609cd5d8c4838329e0f342e94c58e7789b615fbad72b2a5"
RIGHTS_INVENTORY = BUILD / "v5_selected_scope_audit_execution_20261210_v10_buffered/actual-a1/worker-output/source_use_rights_inventory.jsonl"
RIGHTS_INVENTORY_SHA256 = "e71783421e705fabfba12799cc97bda2cfe1ff0696da263799ae3528ab40a535"
OBSERVER = BUILD / "qualify_postintegration_rl_cpu_20261209_v46_1.py"
OBSERVER_SHA256 = "67b19c61f3b7d4e30b9610c0e2f3eebacaa31a2effee083c84cc9fe5dcb88fa4"
GUARD = ROOT / "sft/scripts/orchestrate_posttrain_cpu_pipeline.py"
GUARD_SHA256 = "a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499"
GUARD_CONFIG = ROOT / "sft/configs/posttrain_cpu_pipeline_v2.json"
GUARD_CONFIG_SHA256 = "93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232"

PREPARED = "PREPARED_NOT_AUTHORIZED"
AUTHORIZED = "ROOT_AUTHORIZED_V5_FULL_PACK_AUDIT_ONE_PASS"
EXPECTED_SCOPES = ("8k/train", "8k/validation", "8k/test",
                   "32k/train", "32k/validation", "32k/test")
EXPECTED_RECORDS = 1_608_542
EXPECTED_PACKS = 283_664
EXPECTED_LOGICAL_INPUT_BYTES = 24_313_035_864
MAX_LOGICAL_INPUT_BYTES = 24_400_000_000
ARRAY_INPUT_BYTES = 24_187_112_228
MAX_INDEX_BYTES = 512 << 20
MAX_OUTPUT_BYTES = 2 << 30
MAX_RECEIPT_BYTES = 1 << 20
SMALL_CAP = 1 << 20


class SupervisorFailure(RuntimeError):
    pass


def require(ok: bool, code: str) -> None:
    if not ok:
        raise SupervisorFailure(code)


def identity(path: Path) -> list[int]:
    import stat
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode), "E_INPUT_NOT_REGULAR")
    require(st.st_nlink == 1, "E_INPUT_NLINK")
    return [st.st_dev, st.st_ino, st.st_size, st.st_mode, st.st_nlink,
            st.st_mtime_ns, st.st_ctime_ns]


def bounded_read(path: Path, sha256: str | None = None, cap: int = SMALL_CAP):
    path = Path(path)
    before = identity(path)
    require(before[2] <= cap, "E_SMALL_FILE_CAP")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        opened = os.fstat(fd)
        opened_id = [opened.st_dev, opened.st_ino, opened.st_size, opened.st_mode,
                     opened.st_nlink, opened.st_mtime_ns, opened.st_ctime_ns]
        require(opened_id == before, "E_OPEN_IDENTITY")
        parts = []
        read_bytes = 0
        while read_bytes < before[2]:
            block = os.read(fd, min(64 << 10, before[2] - read_bytes))
            require(bool(block), "E_EARLY_EOF")
            parts.append(block)
            read_bytes += len(block)
        after_fd = os.fstat(fd)
        after_id = [after_fd.st_dev, after_fd.st_ino, after_fd.st_size,
                    after_fd.st_mode, after_fd.st_nlink,
                    after_fd.st_mtime_ns, after_fd.st_ctime_ns]
    finally:
        os.close(fd)
    after_path = identity(path)
    require(read_bytes == before[2] and before == after_id == after_path, "E_SMALL_FILE_CHANGED")
    raw = b"".join(parts)
    digest = hashlib.sha256(raw).hexdigest()
    require(sha256 is None or digest == sha256, "E_SMALL_FILE_SHA")
    return raw, digest, before


def pinned_module(path: Path, expected_sha: str, name: str):
    raw, _, _ = bounded_read(path, expected_sha, 2 << 20)
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), mod.__dict__)
    return mod


def source_snapshot(pins: dict[str, str]) -> dict[str, dict]:
    result = {}
    for filename, digest in pins.items():
        path = Path(filename)
        _, actual, ident = bounded_read(path, digest, 2 << 20)
        result[filename] = {"sha256": actual, "stat": ident}
    return result


def load_json(path: Path, expected_sha: str, cap: int = SMALL_CAP):
    raw, digest, ident = bounded_read(path, expected_sha, cap)
    try:
        data = json.loads(raw.decode("utf-8", "strict"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise SupervisorFailure("E_SMALL_JSON_INVALID") from None
    return data, {"path": str(path), "bytes": len(raw), "sha256": digest, "stat": ident}


def load_scope_metadata(worker_plan: dict) -> tuple[list[dict], dict[str, dict]]:
    require(worker_plan.get("expected_records") == EXPECTED_RECORDS
            and worker_plan.get("expected_packs") == EXPECTED_PACKS, "E_PRODUCTION_TOTALS")
    require(worker_plan.get("expected_input_bytes_excluding_old_sqlite") == EXPECTED_LOGICAL_INPUT_BYTES
            and worker_plan.get("max_total_input_bytes") == MAX_LOGICAL_INPUT_BYTES, "E_INPUT_BUDGET")
    require(worker_plan.get("max_id_index_bytes") == MAX_INDEX_BYTES
            and worker_plan.get("max_total_output_bytes") == MAX_OUTPUT_BYTES, "E_OUTPUT_BUDGET")
    resource_contract = worker_plan.get("resource_contract", {})
    require(resource_contract.get("raw_headroom_min_bytes") == 17 << 30
            and resource_contract.get("effective_headroom_min_bytes") == 32 << 30
            and resource_contract.get("worker_as_limit_bytes") == 512 << 20
            and resource_contract.get("worker_tree_rss_limit_bytes") == 512 << 20
            and resource_contract.get("nice") == 15
            and resource_contract.get("wall_timeout_seconds") == 7200
            and resource_contract.get("omp_threads") == 1
            and resource_contract.get("blas_threads") == 1
            and resource_contract.get("cuda_visible_devices") == ""
            and resource_contract.get("disk_free_min_bytes") == 3 << 30,
            "E_WORKER_RESOURCE_CONTRACT")
    scopes = worker_plan.get("scopes")
    require(type(scopes) is list and tuple(x.get("scope") for x in scopes) == EXPECTED_SCOPES,
            "E_SCOPE_SET")
    inv, _ = load_json(Path(worker_plan["input_inventory_path"]),
                       worker_plan["input_inventory_sha256"], 2 << 20)
    require(type(inv) is list and [x.get("scope") for x in inv] == list(EXPECTED_SCOPES),
            "E_INVENTORY_SCOPE_SET")
    manifests = []
    assets = {}
    logical_bytes = (worker_plan["input_inventory_bytes"] + worker_plan["prior_audit_bytes"]
                     + worker_plan["rights_inventory_bytes"])
    for spec, inventory_row in zip(scopes, inv):
        raw, digest, manifest_stat = bounded_read(Path(spec["manifest_path"]),
            spec["manifest_sha256"], 1 << 20)
        manifest = normalize_manifest_aux(json.loads(raw.decode("utf-8", "strict")))
        require(digest == inventory_row["manifest"]["sha256"]
                and len(raw) == spec["manifest_bytes"], "E_MANIFEST_PIN")
        require(manifest.get("schema_version") == "yuformer-sft-packs-v1"
                and manifest.get("status") == "PACKED_CANDIDATE_NOT_TRAINING_RELEASE"
                and manifest.get("split") == spec["split"], "E_MANIFEST_SCOPE")
        require(manifest.get("counts", {}).get("records") == spec["record_count"], "E_MANIFEST_RECORD_COUNT")
        require(manifest.get("tokenizer_sha256") == spec["tokenizer_sha256"], "E_MANIFEST_TOKENIZER")
        arrays_inventory = {x.get("kind"): x for x in inventory_row.get("binary_files", [])}
        require(set(arrays_inventory) == {"tokens", "targets", "offsets", "boundaries"},
                "E_INVENTORY_ARRAY_SET")
        for kind, entry in manifest.get("files", {}).items():
            inv_entry = arrays_inventory[kind]
            require(Path(inv_entry["path"]).name == entry["path"]
                    and inv_entry["bytes"] == entry["bytes"]
                    and inv_entry["sha256"] == entry["sha256"], "E_INVENTORY_ARRAY_BINDING")
        aux_inventory = {x.get("kind"): x for x in inventory_row.get("audit_files", [])}
        require(set(aux_inventory) == {"pack_records.jsonl", "overlength.jsonl",
                "assistant_target_mix_windows.jsonl"}, "E_INVENTORY_AUDIT_SET")
        for name, entry in manifest.get("audit_files", {}).items():
            if name == "sample_ids.sqlite":
                excluded = inventory_row.get("excluded_existing_sample_ids_sqlite", {})
                require(excluded.get("bytes") == entry["bytes"]
                        and excluded.get("sha256") == entry["sha256"], "E_INVENTORY_OLD_SQLITE_BINDING")
            else:
                inv_entry = aux_inventory[name]
                require(Path(inv_entry["path"]).name == entry["path"]
                        and inv_entry["bytes"] == entry["bytes"]
                        and inv_entry["sha256"] == entry["sha256"], "E_INVENTORY_AUX_BINDING")
        logical_bytes += len(raw)
        manifests.append({"scope": spec["scope"], "manifest": manifest,
                          "manifest_sha256": digest, "manifest_stat": manifest_stat})
        for kind, entry in manifest["files"].items():
            path = Path(spec["directory"]) / entry["path"]
            key = str(path)
            require(key not in assets, "E_ASSET_ALIAS")
            assets[key] = {"path": key, "scope": spec["scope"], "kind": kind,
                "bytes": entry["bytes"], "sha256": entry["sha256"],
                "content_read_by_supervisor": False}
            logical_bytes += entry["bytes"]
        for name, entry in manifest["audit_files"].items():
            path = Path(spec["directory"]) / entry["path"]
            key = str(path)
            require(key not in assets, "E_ASSET_ALIAS")
            is_old_db = name == "sample_ids.sqlite"
            assets[key] = {"path": key, "scope": spec["scope"], "kind": name,
                "bytes": entry["bytes"], "sha256": entry["sha256"],
                "content_read_by_supervisor": False, "old_sqlite_stat_only": is_old_db}
            if not is_old_db:
                logical_bytes += entry["bytes"]
    require(len(assets) == 48, "E_PACK_ASSET_COUNT")
    require(sum(a["bytes"] for a in assets.values() if a["kind"] in {"tokens", "targets", "offsets", "boundaries"}) == ARRAY_INPUT_BYTES,
            "E_ARRAY_BYTES")
    require(logical_bytes == EXPECTED_LOGICAL_INPUT_BYTES and logical_bytes <= MAX_LOGICAL_INPUT_BYTES,
            "E_LOGICAL_INPUT_SUM")
    require(sum(x["manifest"]["counts"]["records"] for x in manifests) == EXPECTED_RECORDS
            and sum(x["manifest"]["num_packs"] for x in manifests) == EXPECTED_PACKS,
            "E_MANIFEST_SUMS")
    return manifests, assets


def validate_ticket(control: dict, worker_plan: dict, ticket: dict,
                    worker_plan_sha: str, assets: dict[str, dict], observed_stats: dict):
    require(ticket.get("schema_version") == 1
            and ticket.get("authorization_status") == AUTHORIZED, "E_TICKET_STATUS")
    require(ticket.get("worker_plan_sha256") == worker_plan_sha, "E_TICKET_PLAN_BINDING")
    require(ticket.get("gpu_allowed") is False and ticket.get("formal_training_release") is False,
            "E_TICKET_SCOPE")
    require(ticket.get("old_sqlite_content_reads") == 0
            and ticket.get("source_payload_reads") == 0, "E_TICKET_NO_UNRELATED_DATA")
    require(ticket.get("logical_input_bytes_expected") == EXPECTED_LOGICAL_INPUT_BYTES
            and ticket.get("logical_input_bytes_maximum") == MAX_LOGICAL_INPUT_BYTES,
            "E_TICKET_INPUT_BUDGET")
    require(ticket.get("array_input_bytes_expected") == ARRAY_INPUT_BYTES
            and ticket.get("scope_count") == 6
            and ticket.get("record_count") == EXPECTED_RECORDS
            and ticket.get("pack_count") == EXPECTED_PACKS
            and ticket.get("asset_count") == len(assets), "E_TICKET_SCOPE_TOTALS")
    require(ticket.get("new_index_bytes_maximum") == MAX_INDEX_BYTES
            and ticket.get("output_bytes_maximum") == MAX_OUTPUT_BYTES
            and ticket.get("minimum_disk_free_bytes") == 3 << 30, "E_TICKET_OUTPUT_BUDGET")
    require(ticket.get("worker_as_limit_bytes") == 512 << 20
            and ticket.get("worker_tree_rss_limit_bytes") == 512 << 20
            and ticket.get("wall_timeout_seconds") == 7200
            and ticket.get("nice_minimum") == 15
            and ticket.get("omp_threads") == 1 and ticket.get("blas_threads") == 1
            and ticket.get("index_quick_check_passes") == 1
            and ticket.get("new_index_hash_passes") == 1,
            "E_TICKET_RUNTIME_CONTRACT")
    expected = set(assets)
    rows = ticket.get("assets")
    require(type(rows) is list and len(rows) == len(expected), "E_TICKET_ASSET_COUNT")
    seen = set()
    for row in rows:
        path = row.get("path")
        require(path in expected and path not in seen, "E_TICKET_ASSET_PATH")
        seen.add(path)
        require(row.get("bytes") == assets[path]["bytes"]
                and row.get("sha256") == assets[path]["sha256"], "E_TICKET_ASSET_BINDING")
        require(row.get("stat") == observed_stats[path], "E_TICKET_ASSET_STAT")
    require(seen == expected, "E_TICKET_ASSET_PARTITION")


def validate_worker_receipt(out: Path, worker_plan: dict, worker_plan_sha: str,
                            manifests: list[dict], expected_bytes: int,
                            observed_stats: dict[str, list[int]]) -> dict:
    receipt_path = out / "pack_audit_receipt.json"
    raw, digest, _ = bounded_read(receipt_path, cap=MAX_RECEIPT_BYTES)
    try:
        receipt = json.loads(raw.decode("utf-8", "strict"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise SupervisorFailure("E_WORKER_RECEIPT_INVALID") from None
    require(receipt.get("schema_version") == "yuformer-v5-streaming-pack-audit-v1"
            and receipt.get("status") == "PASS_FULL_PACK_ACCOUNTING_NOT_TRAINING_RELEASE",
            "E_WORKER_RECEIPT_STATUS")
    require(receipt.get("formal_training_release") is False
            and receipt.get("release_gates_issued") is False, "E_WORKER_RELEASE_ASSERTION")
    claims = receipt.get("claims", {})
    require(claims.get("training_release_authorized") is False
            and claims.get("license_rights_cleared") is False
            and claims.get("manifest_source_asset_binding") is False
            and claims.get("manifest_training_use_binding") is False
            and claims.get("semantic_answer_correctness_verified") is False,
            "E_WORKER_CLAIMS")
    require(receipt.get("plan_sha256") == worker_plan_sha, "E_WORKER_PLAN_BINDING")
    require(receipt.get("logical_input_bytes_read") == expected_bytes
            and receipt.get("logical_input_bytes_read") <= MAX_LOGICAL_INPUT_BYTES,
            "E_WORKER_INPUT_BYTES")
    scope_results = receipt.get("scopes")
    require(type(scope_results) is list and len(scope_results) == 6, "E_WORKER_SCOPE_COUNT")
    expected = {x["scope"]: {**x, "manifest": normalize_manifest_aux(x["manifest"])}
                for x in manifests}
    seen = set()
    file_inputs = {}
    for item in receipt.get("input_file_receipts", []):
        path = item.get("path")
        require(type(path) is str and path not in file_inputs, "E_WORKER_INPUT_FILE_DUPLICATE")
        file_inputs[path] = item
    require(len(file_inputs) == 6 * 6, "E_WORKER_INPUT_FILE_SET")
    for row in scope_results:
        scope = row.get("scope")
        require(scope in expected and scope not in seen, "E_WORKER_SCOPE_BINDING")
        seen.add(scope)
        source = expected[scope]["manifest"]
        spec = worker_plan["scopes"][EXPECTED_SCOPES.index(scope)]
        require(row.get("manifest_sha256") == expected[scope]["manifest_sha256"]
                and row.get("manifest_evidence", {}).get("sha256") == expected[scope]["manifest_sha256"],
                "E_WORKER_MANIFEST_BINDING")
        require(row["manifest_evidence"].get("bytes") == expected[scope]["manifest_stat"][2],
                "E_WORKER_MANIFEST_BYTES")
        manifest_path = str(Path(spec["manifest_path"]))
        require(row["manifest_evidence"].get("path") == manifest_path
                and _worker_identity_matches(row["manifest_evidence"].get("stat_before_after"),
                    observed_stats.get(manifest_path)), "E_WORKER_MANIFEST_STAT")
        counts = row.get("counts", {})
        manifest_counts = source["counts"]
        validate_scope_counts(counts, manifest_counts)
        require(type(manifest_counts.get("overlength_records")) is int
                and manifest_counts["overlength_records"] == 0
                and row.get("num_packs") == source["num_packs"],
                "E_WORKER_SCOPE_COUNTS")
        mix = row.get("mix_accounting", {})
        require(mix.get("window_count") == source.get("source_mix_windows")
                and mix.get("source_assistant_targets") == source.get("source_assistant_targets"),
                "E_WORKER_MIX_BINDING")
        require(row.get("manifest_source_asset_binding") is False
                and row.get("manifest_training_use_binding") is False, "E_WORKER_OPEN_BINDINGS")
        require(row.get("array_hashes_verified") is True, "E_WORKER_ARRAY_CLAIM")
        arrays = row.get("pack_records", {})
        require(arrays.get("sample_ids") == counts["records"]
                and arrays.get("pack_rows") == source["num_packs"], "E_WORKER_ROSTER_COUNTS")
        directory = Path(spec["directory"])
        for kind in ("tokens", "targets", "offsets", "boundaries"):
            entry = source["files"][kind]
            observed = file_inputs.get(str(directory / entry["path"]))
            require(observed is not None and observed.get("bytes") == entry["bytes"]
                    and observed.get("sha256") == entry["sha256"]
                    and observed.get("passes") == 1
                    and _worker_identity_matches(observed.get("stat_before_after"),
                        observed_stats.get(str(directory / entry["path"]))),
                    "E_WORKER_ARRAY_HASH_BINDING")
        for filename in ("pack_records.jsonl", "assistant_target_mix_windows.jsonl"):
            entry = source["audit_files"][filename]
            observed = file_inputs.get(str(directory / entry["path"]))
            require(observed is not None and observed.get("bytes") == entry["bytes"]
                    and observed.get("sha256") == entry["sha256"]
                    and observed.get("passes") == 1
                    and _worker_identity_matches(observed.get("stat_before_after"),
                        observed_stats.get(str(directory / entry["path"]))),
                    "E_WORKER_AUX_FILE_HASH_BINDING")
        over = row.get("overlength_evidence", {})
        empty_sha = hashlib.sha256(b"").hexdigest()
        require(source["audit_files"]["overlength.jsonl"]["bytes"] == 0
                and source["audit_files"]["overlength.jsonl"]["sha256"] == empty_sha
                and over.get("bytes") == 0
                and over.get("sha256") == empty_sha
                and over.get("path") == str(directory / source["audit_files"]["overlength.jsonl"]["path"])
                and _worker_identity_matches(over.get("stat_before_after"), observed_stats.get(
                    str(directory / source["audit_files"]["overlength.jsonl"]["path"]))),
                "E_WORKER_OVERLENGTH_BINDING")
    require(seen == set(EXPECTED_SCOPES), "E_WORKER_SCOPE_PARTITION")
    totals = receipt.get("totals", {})
    required_count_fields = ("assistant_targets", "real_tokens", "real_packs",
                             "padding_packs", "records")
    expected_totals = {key: sum(x["manifest"]["counts"].get(key, 0) for x in manifests)
                       for key in required_count_fields}
    expected_total_fields = {key for key, value in expected_totals.items() if value != 0}
    require(type(totals) is dict and set(totals) <= set(required_count_fields)
            and expected_total_fields <= set(totals)
            and all(type(value) is int for value in totals.values())
            and totals.get("records", 0) == EXPECTED_RECORDS
            and totals.get("real_packs", 0) + totals.get("padding_packs", 0) == EXPECTED_PACKS,
            "E_WORKER_TOTALS")
    for key in required_count_fields:
        require(totals.get(key, 0) == sum(x["counts"].get(key, 0) for x in scope_results)
                and totals.get(key, 0) == expected_totals[key],
                "E_WORKER_TOTAL_COUNT_BINDING")
    idx = receipt.get("new_id_only_index", {})
    index_path = out / "sample_ids.audit.sqlite"
    require(Path(idx.get("path", "")).resolve() == index_path.resolve(), "E_WORKER_INDEX_PATH")
    require(type(idx.get("bytes")) is int and 0 < idx["bytes"] <= MAX_INDEX_BYTES
            and re.fullmatch(r"[0-9a-f]{64}", idx.get("sha256_read_after_publish", ""))
            and idx.get("sha256_pass_bytes") == idx["bytes"]
            and idx.get("logical_index_hash_read_bytes") == idx["bytes"]
            and idx.get("quick_check") == "ok" and idx.get("sample_ids.sqlite_opened") is False
            and idx.get("old_sqlite_content_reads") == 0,
            "E_WORKER_INDEX_RECEIPT")
    # The supervisor checks the new index's existence/type/size only; it never hashes the index again.
    idx_stat = identity(index_path)
    require(idx_stat[2] == idx["bytes"], "E_WORKER_INDEX_SIZE")
    return {"receipt_sha256": digest, "receipt_bytes": len(raw),
            "scope_count": len(scope_results), "record_count": totals["records"],
            "pack_count": EXPECTED_PACKS, "new_index_bytes": idx["bytes"],
            "new_index_sha256_worker_claim": idx["sha256_read_after_publish"],
            "new_index_stat": idx_stat, "formal_training_release": False}


def _worker_identity_matches(value: object, supervisor_identity: list[int] | None) -> bool:
    if type(value) is not dict or type(supervisor_identity) is not list or len(supervisor_identity) != 7:
        return False
    import stat
    dev, ino, size, mode, nlink, mtime_ns, ctime_ns = supervisor_identity
    return value == {"device": dev, "inode": ino, "bytes": size,
        "mode": stat.S_IMODE(mode), "nlink": nlink,
        "mtime_ns": mtime_ns, "ctime_ns": ctime_ns}


def validate_scope_counts(observed: object, manifest_counts: object) -> None:
    """Compare only worker-emitted counters; zero-valued keys may be omitted."""
    fields = {"assistant_targets", "real_tokens", "real_packs", "padding_packs", "records"}
    require(type(observed) is dict and type(manifest_counts) is dict,
            "E_WORKER_SCOPE_COUNTS")
    require(set(observed) <= fields and all(type(value) is int for value in observed.values()),
            "E_WORKER_SCOPE_COUNTS")
    for key in fields:
        expected = manifest_counts.get(key)
        require(type(expected) is int and observed.get(key, 0) == expected,
                "E_WORKER_SCOPE_COUNTS")


_AUX_FILENAMES = frozenset({"pack_records.jsonl", "overlength.jsonl",
    "sample_ids.sqlite", "assistant_target_mix_windows.jsonl"})


def normalize_manifest_aux(manifest: dict) -> dict:
    """Normalize producer audit_files entries without changing raw manifest bytes.

    The map key is the canonical basename; producer values normally contain
    only bytes and sha256. If path is present, only the exact key basename is
    accepted. Resolved paths are constructed from the pinned scope directory.
    """
    require(type(manifest) is dict, "E_MANIFEST_AUX_SET")
    audits = manifest.get("audit_files")
    require(type(audits) is dict and set(audits) == _AUX_FILENAMES,
            "E_MANIFEST_AUX_SET")
    normalized = {}
    for name, entry in audits.items():
        require(type(entry) is dict and set(entry) in (
            {"bytes", "sha256"}, {"bytes", "sha256", "path"}),
            "E_MANIFEST_AUX_ENTRY")
        require(type(entry.get("bytes")) is int and entry["bytes"] >= 0
                and type(entry.get("sha256")) is str and len(entry["sha256"]) == 64
                and all(c in "0123456789abcdef" for c in entry["sha256"]),
                "E_MANIFEST_AUX_ENTRY")
        if "path" in entry:
            require(type(entry["path"]) is str and entry["path"] == name,
                    "E_MANIFEST_AUX_PATH")
        normalized[name] = {"path": name, "bytes": entry["bytes"],
                            "sha256": entry["sha256"]}
    result = dict(manifest)
    result["audit_files"] = normalized
    return result


def require_output_clean(out: Path) -> dict:
    import stat
    entries = total = 0
    def fail_walk(error):
        raise error
    for directory, dirs, files in os.walk(out, followlinks=False, onerror=fail_walk):
        for name in dirs + files:
            path = Path(directory) / name
            st = path.lstat()
            require(not stat.S_ISLNK(st.st_mode), "E_OUTPUT_SYMLINK")
            entries += 1
            require(entries <= 128, "E_OUTPUT_ENTRY_CAP")
            if stat.S_ISREG(st.st_mode):
                require(st.st_nlink == 1, "E_OUTPUT_HARDLINK")
                total += st.st_size
            else:
                require(stat.S_ISDIR(st.st_mode), "E_OUTPUT_SPECIAL")
            require(total <= MAX_OUTPUT_BYTES, "E_OUTPUT_SIZE_CAP")
    return {"entries": entries, "regular_file_bytes": total, "content_read": False}


def prepare_attempt_paths(attempt: Path, worker_output: Path) -> dict[str, Path]:
    """Create controller-owned paths while leaving the worker output absent.

    The production worker creates its output root itself and rejects an
    existing output directory. Controller logs and TMPDIR therefore live in
    the sibling attempt root, never inside the worker output root.
    """
    attempt = Path(attempt)
    worker_output = Path(worker_output)
    require(attempt.is_absolute() and not attempt.exists() and not attempt.is_symlink(),
            "E_ATTEMPT_PATH_FRESH")
    require(worker_output == attempt / "worker-output", "E_WORKER_OUTPUT_PATH")
    require(not worker_output.exists() and not worker_output.is_symlink(),
            "E_WORKER_OUTPUT_MUST_START_ABSENT")
    attempt.mkdir(mode=0o700)
    tmp = attempt / "tmp"
    tmp.mkdir(mode=0o700)
    log = attempt / "controller-worker.log"
    require(not log.exists() and not log.is_symlink(), "E_CONTROLLER_LOG_PATH_FRESH")
    return {"attempt": attempt, "tmp": tmp, "log": log, "worker_output": worker_output}


def failure_capsule(exc: BaseException) -> dict:
    """Return bounded, non-content failure fields without assuming .code."""
    if isinstance(exc, SupervisorFailure):
        candidate = exc.args[0] if len(exc.args) == 1 else None
        code = candidate if type(candidate) is str and re.fullmatch(r"E_[A-Z0-9_]+", candidate) else "E_SUPERVISOR_FAILURE"
    else:
        code = "E_CONTROLLER_EXCEPTION"
    return {"exception_type": type(exc).__name__, "failure_code": code}


def set_limit(kind: int, soft: int, hard: int):
    old_soft, old_hard = resource.getrlimit(kind)
    require(old_hard == resource.RLIM_INFINITY or old_hard >= hard, "E_INHERITED_HARD_LIMIT")
    resource.setrlimit(kind, (soft, hard))


def write_once(path: Path, payload: dict) -> str:
    raw = (json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    require(len(raw) <= 2 << 20, "E_STATUS_CAP")
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return hashlib.sha256(raw).hexdigest()


def validate_controller_plan(plan: dict, plan_sha: str, *, preflight: bool):
    require(plan.get("schema_version") == 1 and plan.get("gpu_allowed") is False,
            "E_CONTROL_PLAN_SCHEMA")
    require(plan.get("formal_training_release") is False, "E_CONTROL_RELEASE")
    require(plan.get("execution_authorized") is (not preflight), "E_CONTROL_AUTH_FLAG")
    require(plan.get("status") == (PREPARED if preflight else AUTHORIZED), "E_CONTROL_STATUS")
    require(plan.get("supervisor_path") == str(Path(__file__).resolve())
            and re.fullmatch(r"[0-9a-f]{64}", plan.get("supervisor_sha256", "")) is not None,
            "E_CONTROL_SUPERVISOR_PIN")
    require(plan.get("worker_path") == str(WORKER) and plan.get("worker_sha256") == WORKER_SHA256,
            "E_CONTROL_WORKER_PIN")
    require(plan.get("fixtures_path") == str(FIXTURES) and plan.get("fixtures_sha256") == FIXTURES_SHA256,
            "E_CONTROL_FIXTURE_PIN")
    require(plan.get("supervisor_fixtures_path") == str(SUPERVISOR_FIXTURES)
            and plan.get("supervisor_fixtures_sha256") == SUPERVISOR_FIXTURES_SHA256,
            "E_CONTROL_SUPERVISOR_FIXTURES_PIN")
    worker_plan_path = Path(plan.get("worker_plan_path", ""))
    require(worker_plan_path.is_absolute() and worker_plan_path.is_relative_to(CANDIDATE),
            "E_CONTROL_WORKER_PLAN_PATH")
    if preflight:
        require(str(worker_plan_path) == str(WORKER_TEMPLATE), "E_PREFLIGHT_WORKER_TEMPLATE_PATH")
    require(re.fullmatch(r"[0-9a-f]{64}", plan.get("worker_plan_sha256", "")) is not None,
            "E_CONTROL_WORKER_PLAN_PIN")
    ticket_path_value = plan.get("ticket_path")
    if not preflight:
        ticket_path = Path(ticket_path_value) if type(ticket_path_value) is str else Path("/")
        require(ticket_path.is_absolute() and ticket_path.is_relative_to(CANDIDATE),
                "E_CONTROL_TICKET_PATH")
    require(plan.get("worker_plan_template_path") == str(WORKER_TEMPLATE)
            and plan.get("worker_plan_template_sha256") == WORKER_TEMPLATE_SHA256,
            "E_CONTROL_WORKER_TEMPLATE_PIN")
    require(plan.get("observer_path") == str(OBSERVER) and plan.get("observer_sha256") == OBSERVER_SHA256,
            "E_CONTROL_OBSERVER_PIN")
    require(plan.get("guard_path") == str(GUARD) and plan.get("guard_sha256") == GUARD_SHA256,
            "E_CONTROL_GUARD_PIN")
    require(plan.get("guard_config_path") == str(GUARD_CONFIG)
            and plan.get("guard_config_sha256") == GUARD_CONFIG_SHA256, "E_CONTROL_GUARD_CONFIG_PIN")
    limits = plan.get("limits", {})
    require(limits.get("raw_headroom_min_bytes") == 17 << 30
            and limits.get("effective_headroom_min_bytes") == 32 << 30, "E_CONTROL_HEADROOM")
    require(limits.get("parent_soft_as_bytes") == 128 << 20
            and limits.get("worker_hard_as_bytes") == 512 << 20
            and limits.get("tree_rss_cap_bytes") == 512 << 20, "E_CONTROL_MEMORY")
    require(limits.get("nice_minimum") == 15 and limits.get("timeout_seconds") == 7200
            and limits.get("omp_threads") == 1 and limits.get("blas_threads") == 1
            and limits.get("cuda_visible_devices") == "", "E_CONTROL_RUNTIME_LIMITS")
    require(limits.get("minimum_disk_free_bytes") == 3 << 30,
            "E_CONTROL_DISK_MARGIN")
    require(limits.get("max_total_input_bytes") == MAX_LOGICAL_INPUT_BYTES
            and limits.get("expected_logical_input_bytes") == EXPECTED_LOGICAL_INPUT_BYTES
            and limits.get("array_input_bytes") == ARRAY_INPUT_BYTES
            and limits.get("max_index_bytes") == MAX_INDEX_BYTES
            and limits.get("max_total_output_bytes") == MAX_OUTPUT_BYTES
            and limits.get("old_sqlite_content_reads") == 0
            and limits.get("source_payload_reads") == 0
            and limits.get("index_quick_check_passes") == 1
            and limits.get("index_hash_passes") == 1, "E_CONTROL_IO_CAPS")


def run(plan_path: Path, plan_sha: str, *, preflight=False, execute=False, validate_authorized_only=False):
    require(plan_path.is_absolute(), "E_CONTROLLER_PLAN_PATH")
    raw, actual_sha, plan_identity = bounded_read(plan_path, plan_sha, 2 << 20)
    try:
        plan = json.loads(raw.decode("utf-8", "strict"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise SupervisorFailure("E_CONTROL_PLAN_JSON") from None
    validate_controller_plan(plan, actual_sha, preflight=preflight)
    require((preflight and not execute) or (not preflight and execute), "E_EXECUTE_SWITCH_REQUIRED")
    worker_plan_path = Path(plan["worker_plan_path"])
    worker_raw, worker_sha, _ = bounded_read(worker_plan_path,
        plan.get("worker_plan_sha256"), 64 << 10)
    worker_plan = json.loads(worker_raw.decode("utf-8", "strict"))
    require(worker_plan.get("release_authorized") is False, "E_WORKER_RELEASE_OPEN")
    require(worker_plan.get("execution_authorized") is False if preflight else True,
            "E_WORKER_EXECUTION_FLAG")
    require(worker_plan.get("old_sqlite_content_reads") == 0 and worker_plan.get("gpu_allowed") is False,
            "E_WORKER_IO_SCOPE")
    require(worker_plan.get("publication_helper_path") == str(PUBLICATION_HELPER)
            and worker_plan.get("publication_helper_sha256") == PUBLICATION_HELPER_SHA256,
            "E_PUBLICATION_HELPER_PIN")
    manifests, assets = load_scope_metadata(worker_plan)
    require(Path(worker_plan["candidate_root"]) == CANDIDATE, "E_WORKER_CANDIDATE_ROOT")
    ticket = None
    ticket_sha = None
    if preflight:
        require(plan.get("ticket_path") is None and plan.get("ticket_sha256") is None,
                "E_PREFLIGHT_TICKET_MUST_BE_ABSENT")
    else:
        ticket_path = Path(plan["ticket_path"])
        ticket, ticket_evidence = load_json(ticket_path, plan["ticket_sha256"], 4 << 20)
        ticket_sha = ticket_evidence["sha256"]
        require(ticket_sha == plan["ticket_sha256"], "E_TICKET_HASH")
    expected_source_pins = {
        str(plan_path): plan_sha,
        str(worker_plan_path): worker_sha,
        str(WORKER): WORKER_SHA256,
        str(WORKER_TEMPLATE): WORKER_TEMPLATE_SHA256,
        str(FIXTURES): FIXTURES_SHA256,
        str(SUPERVISOR_FIXTURES): SUPERVISOR_FIXTURES_SHA256,
        str(WORKER_INVENTORY): WORKER_INVENTORY_SHA256,
        str(WORKER_README): WORKER_README_SHA256,
        str(PUBLICATION_HELPER): PUBLICATION_HELPER_SHA256,
        str(PRIOR_AUDIT): PRIOR_AUDIT_SHA256,
        str(RIGHTS_INVENTORY): RIGHTS_INVENTORY_SHA256,
        str(OBSERVER): OBSERVER_SHA256,
        str(GUARD): GUARD_SHA256,
        str(GUARD_CONFIG): GUARD_CONFIG_SHA256,
        str(Path(__file__).resolve()): plan.get("supervisor_sha256", ""),
    }
    for scope in worker_plan["scopes"]:
        expected_source_pins[str(Path(scope["manifest_path"]))] = scope["manifest_sha256"]
    if not preflight:
        expected_source_pins[str(Path(plan["ticket_path"]))] = ticket_sha
    require(re.fullmatch(r"[0-9a-f]{64}", expected_source_pins[str(Path(__file__).resolve())]) is not None,
            "E_SUPERVISOR_SELF_PIN")
    pins_before = source_snapshot(expected_source_pins)
    stats_before = {path: identity(Path(path)) for path in assets}
    for path, row in assets.items():
        require(stats_before[path][2] == row["bytes"], "E_ASSET_STAT_BYTES")
    if not preflight:
        require(plan.get("worker_plan_sha256") == worker_sha, "E_CONTROL_WORKER_PLAN_SHA")
        validate_ticket(plan, worker_plan, ticket, worker_sha, assets, stats_before)
        require(worker_plan.get("execution_authorized") is True, "E_WORKER_AUTHORIZATION")
        require(plan.get("command") == [sys.executable, str(WORKER), "--plan", str(worker_plan_path), "--execute"],
                "E_COMMAND_BINDING")
    require(identity(plan_path) == plan_identity, "E_CONTROLLER_PLAN_CHANGED")
    require(shutil.disk_usage("/").free >= 1 << 30, "E_ROOT_DISK_FREE")
    attempt = Path(plan["attempt_directory"])
    out = Path(worker_plan["output_dir"])
    require(attempt.is_absolute() and attempt.is_relative_to(CANDIDATE)
            and not attempt.exists() and not attempt.is_symlink(),
            "E_OUTPUT_PATH_FRESH")
    if not preflight:
        require(out == attempt / "worker-output", "E_WORKER_OUTPUT_PATH")
    else:
        require(out.is_absolute() and out.is_relative_to(CANDIDATE), "E_PREFLIGHT_WORKER_OUTPUT_PATH")
    require(shutil.disk_usage(attempt.parent).free >= 3 << 30, "E_OUTPUT_DISK_FREE")
    observer = pinned_module(OBSERVER, OBSERVER_SHA256, "full_pack_owned_tree_observer")
    guard = pinned_module(GUARD, GUARD_SHA256, "full_pack_resource_guard")
    config_raw, config_sha, _ = bounded_read(GUARD_CONFIG, GUARD_CONFIG_SHA256)
    guard_config = json.loads(config_raw.decode("utf-8", "strict"))
    admission = guard.headroom(guard_config)
    require(admission["admitted"] and admission["raw_headroom_bytes"] >= 17 << 30
            and admission["effective_headroom_bytes"] >= 32 << 30
            and observer.phase_census_complete(), "E_ORIGINAL_GUARD_NOT_ADMITTED")
    if preflight or validate_authorized_only:
        print(json.dumps({"status": "PASS_AUTHORIZED_METADATA_ONLY_PREFLIGHT" if validate_authorized_only else "PASS_METADATA_ONLY_PREFLIGHT", "worker_started": False,
            "payload_content_reads": 0, "old_sqlite_content_reads": 0,
            "scope_count": len(manifests), "asset_stat_entries": len(stats_before),
            "expected_logical_input_bytes": EXPECTED_LOGICAL_INPUT_BYTES,
            "guard_admitted": True}, sort_keys=True))
        return 0
    attempt_paths = prepare_attempt_paths(attempt, out)
    log = attempt_paths["log"]
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
           "TZ": "UTC", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "NUMEXPR_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1", "TMPDIR": str(attempt_paths["tmp"])}
    observer_owner = observer.proc_record(os.getpid())
    child = None
    known = {}
    peak = samples = 0
    timed_out = over = False
    status = {"schema_version": 1, "status": "RUNNING", "plan_sha256": plan_sha,
        "worker_plan_sha256": worker_sha, "started_at": datetime.now(timezone.utc).isoformat(),
        "gpu_allowed": False, "release_authorized": False, "payload_content_reads_by_controller": 0,
        "old_sqlite_content_reads_by_controller": 0, "assets_before": stats_before,
        "source_pins_before": pins_before, "guard_admission": admission,
        "expected_scopes": list(EXPECTED_SCOPES), "expected_records": EXPECTED_RECORDS,
        "expected_packs": EXPECTED_PACKS, "expected_logical_input_bytes": EXPECTED_LOGICAL_INPUT_BYTES,
        "command": plan.get("command"), "limits": plan.get("limits")}
    os.setpriority(os.PRIO_PROCESS, 0, max(15, os.getpriority(os.PRIO_PROCESS, 0)))
    try:
        def child_limits():
            set_limit(resource.RLIMIT_AS, 512 << 20, 512 << 20)
            set_limit(resource.RLIMIT_CPU, 7200, 7200)
            set_limit(resource.RLIMIT_FSIZE, MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES)
        with log.open("xb") as log_handle:
            child = subprocess.Popen(plan["command"], cwd=CANDIDATE, env=env,
                stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True,
                preexec_fn=child_limits)
            status["child_started"] = True
            child_record = observer.proc_record(child.pid)
            known[(child.pid, child_record["process_start_ticks"])] = child_record
            status["child_process"] = child_record
            status["child_nice"] = os.getpriority(os.PRIO_PROCESS, child.pid)
            started = time.monotonic()
            next_guard = started
            while child.poll() is None:
                tree = observer.descendant_tree_snapshot(observer_owner["pid"],
                    observer_owner["process_start_ticks"], known)
                own_now = observer.proc_record(observer_owner["pid"])
                rss = own_now["rss_bytes"] + sum(x["rss_bytes"] for x in tree)
                peak = max(peak, rss)
                samples += 1
                now = time.monotonic()
                if now >= next_guard:
                    current = guard.headroom(guard_config)
                    status["last_guard_admission"] = current
                    if (not current["admitted"] or current["raw_headroom_bytes"] < 17 << 30
                            or current["effective_headroom_bytes"] < 32 << 30):
                        raise SupervisorFailure("E_ORIGINAL_HEADROOM_DROPPED")
                    next_guard = now + 10
                if rss > 512 << 20:
                    over = True
                    raise SupervisorFailure("E_TREE_RSS_CAP")
                if now - started > 7200:
                    timed_out = True
                    raise SupervisorFailure("E_WALL_TIMEOUT")
                if log.stat().st_size > 2 << 20:
                    raise SupervisorFailure("E_LOG_CAP")
                try:
                    child.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
            log_handle.flush()
            os.fsync(log_handle.fileno())
            status["child_returncode"] = child.returncode
        require(child.returncode == 0, "E_WORKER_EXIT")
    except BaseException as exc:
        status.update(failure_capsule(exc))
    finally:
        cleanup = observer.terminate_owned_descendants(observer_owner["pid"],
            observer_owner["process_start_ticks"], known, term_grace=1, kill_grace=2,
            poll_interval=0.05)
        status["cleanup"] = cleanup
        if child is not None:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                status["child_reap_error"] = True
            status["child_returncode"] = child.returncode
        try:
            status["no_descendants"] = not observer.descendant_tree_snapshot(
                observer_owner["pid"], observer_owner["process_start_ticks"], known)
        except BaseException as exc:
            status.update(no_descendants=False, descendant_check_error=type(exc).__name__)
        try:
            status["assets_after"] = {path: identity(Path(path)) for path in assets}
            status["assets_stable"] = status["assets_after"] == stats_before
        except BaseException as exc:
            status.update(assets_stable=False, asset_postflight_error=type(exc).__name__)
        try:
            status["source_pins_after"] = source_snapshot(expected_source_pins)
            status["pins_stable"] = status["source_pins_after"] == pins_before
        except BaseException as exc:
            status.update(pins_stable=False, postflight_error=type(exc).__name__)
        try:
            if child is not None and child.returncode == 0:
                status["worker_receipt_validation"] = validate_worker_receipt(
                    out, worker_plan, worker_sha, manifests, EXPECTED_LOGICAL_INPUT_BYTES,
                    {**stats_before, **{path: row["stat"] for path, row in pins_before.items()}})
                status["worker_receipts_valid"] = True
            else:
                status["worker_receipts_valid"] = False
        except BaseException as exc:
            status.update(worker_receipts_valid=False, receipt_validation_error=type(exc).__name__)
        try:
            status["output_usage"] = require_output_clean(out)
        except BaseException as exc:
            status.update(output_usage_error=type(exc).__name__)
        status.update(sampled_parent_descendant_RSS_max_bytes=peak, rss_samples=samples,
            timed_out=timed_out, tree_rss_cap_exceeded=over,
            controller_payload_reads=0, controller_old_sqlite_content_reads=0,
            completed_at=datetime.now(timezone.utc).isoformat())
        try:
            log_raw, log_sha, _ = bounded_read(log, cap=2 << 20)
            status["log_sha256"] = log_sha
            status["log_bytes"] = len(log_raw)
        except BaseException as exc:
            status["log_capture_error"] = type(exc).__name__
        success = (child is not None and child.returncode == 0
            and status.get("worker_receipts_valid") is True
            and status.get("assets_stable") is True and status.get("pins_stable") is True
            and status.get("no_descendants") is True and cleanup.get("termination_complete") is True
            and not cleanup.get("members_before") and status.get("child_nice", 0) >= 15
            and not timed_out and not over and not any(k in status for k in (
                "exception_type", "receipt_validation_error", "asset_postflight_error",
                "postflight_error", "output_usage_error", "log_capture_error")))
        status.update(status="PASS_FULL_PACK_ACCOUNTING_NOT_TRAINING_RELEASE" if success
                      else "FAIL_PRESERVE_AUDIT_EVIDENCE",
                      controller_returncode=0 if success else 1,
                      formal_training_release=False, release_gates_issued=False)
    status_hash = write_once(attempt / "controller_status.json", status)
    print(json.dumps({"status": status["status"],
        "controller_returncode": status["controller_returncode"],
        "child_returncode": status.get("child_returncode"), "pins_stable": status.get("pins_stable"),
        "assets_stable": status.get("assets_stable"), "no_descendants": status.get("no_descendants"),
        "sampled_parent_descendant_RSS_max_bytes": peak, "rss_samples": samples,
        "status_path": str(attempt / "controller_status.json"), "status_sha256": status_hash}, sort_keys=True))
    return status["controller_returncode"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--authorized-preflight-only", action="store_true")
    args = parser.parse_args(argv)
    set_limit(resource.RLIMIT_AS, 128 << 20, 512 << 20)
    try:
        if sum((args.preflight_only, args.execute, args.authorized_preflight_only)) > 1:
            raise SupervisorFailure("E_MODE_CONFLICT")
        return run(args.plan, args.plan_sha256, preflight=args.preflight_only,
            execute=args.execute or args.authorized_preflight_only,
            validate_authorized_only=args.authorized_preflight_only)
    except BaseException as exc:
        print(json.dumps({"status": "FAIL_CONTROLLER_PREFLIGHT", **failure_capsule(exc), "exception_message": str(exc)[:160],
                          "controller_payload_reads": 0, "formal_training_release": False}, sort_keys=True),
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

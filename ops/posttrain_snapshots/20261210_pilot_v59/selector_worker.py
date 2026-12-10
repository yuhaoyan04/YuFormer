"""Hash-only stratified pilot selection and pointer location worker.

The caller supplies a SHA-pinned plan and producer receipt. This worker never
opens source payloads, pack contents, tokenizers, or databases.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import heapq
import json
import os
import re
import stat
import sys
from pathlib import PurePosixPath

import bounded_reader as br

PLAN_SCHEMA = "yuformer-sft-pilot-selector-plan-v1"
OUTPUT_SCHEMA = "yuformer-sft-pilot-selector-receipt-v1"
PRODUCER_RECEIPT_SCHEMA = "yuformer-sft-hash-frame-producer-receipt-v3"
FRAME_SCHEMA = "yuformer-sft-semantic-frame-row-v1"
POINTER_SCHEMA = "yuformer-sft-semantic-pointer-row-v3"
SOURCE_FILE_SCHEMA = "yuformer-sft-source-file-pointer-catalog-v1"
CANDIDATE_SCHEMA = "yuformer-sft-scope-source-asset-candidate-v1"
SCOPE_KEYS = tuple((stage, split) for stage in ("8k", "32k")
                   for split in ("train", "validation", "test"))
SHA = re.compile(r"^[0-9a-f]{64}$")
MAX_PLAN_BYTES = 1 << 20
MAX_METADATA_BYTES = 1 << 20
MAX_LINE_BYTES = 1 << 20
MAX_PER_STRATUM = 8
MAX_TOTAL_SELECTED = 256
MAX_POINTER_SHARD_BYTES = 64 << 20
MAX_POINTER_ORDINAL_BITMAP_BYTES = 8 << 20
MAX_POINTER_ORDINAL_ROWS = MAX_POINTER_ORDINAL_BITMAP_BYTES * 8


class SelectorError(Exception):
    def __init__(self, code: str, diagnostic=None):
        self.code = code
        self.diagnostic = diagnostic
        super().__init__(code)


def need(ok, code):
    if not ok:
        raise SelectorError(code)


def is_int(value, low=0, high=None):
    return type(value) is int and value >= low and (high is None or value <= high)


def valid_sha(value):
    return type(value) is str and SHA.fullmatch(value) is not None


class OrdinalBitmap:
    """Fixed-size duplicate tracker with memory bounded before allocation."""
    def __init__(self, expected_rows, cap_bytes=MAX_POINTER_ORDINAL_BITMAP_BYTES):
        need(is_int(expected_rows, 1, MAX_POINTER_ORDINAL_ROWS),
             "POINTER_ORDINAL_RANGE")
        need(is_int(cap_bytes, 1, MAX_POINTER_ORDINAL_BITMAP_BYTES),
             "POINTER_ORDINAL_BITMAP_CAP")
        required = (expected_rows + 7) // 8
        need(required <= cap_bytes, "POINTER_ORDINAL_BITMAP_CAP")
        self.expected_rows = expected_rows
        self.storage = bytearray(required)
        self.storage_bytes = required

    def add(self, ordinal):
        need(is_int(ordinal, 1, self.expected_rows), "POINTER_ORDINAL_RANGE")
        bit = ordinal - 1
        slot, mask = bit >> 3, 1 << (bit & 7)
        need((self.storage[slot] & mask) == 0, "POINTER_ORDINAL_DUPLICATE")
        self.storage[slot] |= mask


def canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        raise SelectorError("CANONICAL_INVALID") from None


def read_spec(value, role, max_cap=None):
    need(type(value) is dict and set(value) == {"path", "bytes", "sha256", "cap_bytes"},
         "INPUT_SPEC_SCHEMA")
    need(type(value["path"]) is str and value["path"] and "\0" not in value["path"]
         and is_int(value["bytes"])
         and valid_sha(value["sha256"]) and is_int(value["cap_bytes"], 1),
         "INPUT_SPEC_VALUE")
    need(value["bytes"] <= value["cap_bytes"], "INPUT_SPEC_SIZE")
    if max_cap is not None:
        need(value["cap_bytes"] <= max_cap, "INPUT_SPEC_CAP")
    try:
        return br.ArtifactSpec(value["path"], value["bytes"], value["sha256"],
                               role, value["cap_bytes"])
    except br.BoundedReadError as exc:
        raise SelectorError("INPUT_" + exc.code) from None


def spec_record(spec):
    return {"path": os.fspath(spec.path), "bytes": spec.expected_bytes,
            "sha256": spec.expected_sha256}


def load_small_json(spec, budget, code):
    try:
        obj, evidence = br.read_json_object(spec, budget)
    except br.BoundedReadError as exc:
        raise SelectorError(code + "_" + exc.code) from None
    return obj, {"path": evidence.path, "role": evidence.role,
                 "bytes_read": evidence.bytes_read, "sha256": evidence.sha256,
                 "complete": evidence.complete,
                 "identity_before": [list(x) for x in evidence.identity_before],
                 "identity_after": [list(x) for x in evidence.identity_after]}


def iter_rows(spec, budget, line_cap=MAX_LINE_BYTES, evidence_sink=None):
    try:
        iterator = br.open_jsonl(spec, budget, line_cap)
    except br.BoundedReadError as exc:
        raise SelectorError("JSONL_OPEN_" + exc.code) from None
    try:
        for offset, raw, value in iterator:
            yield offset, raw, value
        ev = iterator.evidence
        need(ev is not None and ev.complete, "JSONL_INCOMPLETE")
        if evidence_sink is not None:
            evidence_sink["evidence"] = {"path": ev.path, "role": ev.role,
                                         "bytes_read": ev.bytes_read, "sha256": ev.sha256,
                                         "complete": ev.complete,
                                         "identity_before": [list(x) for x in ev.identity_before],
                                         "identity_after": [list(x) for x in ev.identity_after]}
    except br.BoundedReadError as exc:
        raise SelectorError("JSONL_" + exc.code) from None
    finally:
        iterator.close()


def _check_plan(plan):
    fields = {"schema", "status", "execution_authorized", "release_authorized",
              "seed_hex", "producer_plan_sha256", "total_read_budget_bytes", "output",
              "producer_receipt", "scopes"}
    need(type(plan) is dict and set(plan) == fields, "PLAN_SCHEMA")
    need(plan["schema"] == PLAN_SCHEMA and plan["status"] == "PREPARED_PILOT_SELECTOR_NOT_RELEASE",
         "PLAN_STATUS")
    need(plan["execution_authorized"] is True and plan["release_authorized"] is False,
         "PLAN_AUTHORIZATION")
    need(valid_sha(plan["seed_hex"]), "PLAN_SEED")
    need(valid_sha(plan["producer_plan_sha256"]), "PLAN_PRODUCER_PLAN_SHA")
    need(is_int(plan["total_read_budget_bytes"], 1), "PLAN_READ_BUDGET")
    output = plan["output"]
    need(type(output) is dict and set(output) == {"path", "cap_bytes"}
         and type(output["path"]) is str and output["path"] and "\0" not in output["path"]
         and is_int(output["cap_bytes"], 1, MAX_METADATA_BYTES), "PLAN_OUTPUT")
    receipt = read_spec(plan["producer_receipt"], "metadata", MAX_METADATA_BYTES)
    scopes = plan["scopes"]
    need(type(scopes) is list and len(scopes) == len(SCOPE_KEYS), "PLAN_SCOPE_COUNT")
    need(all(type(x) is dict and (x.get("stage"), x.get("split")) == key
             for x, key in zip(scopes, SCOPE_KEYS)), "PLAN_SCOPE_ORDER")
    total_quota = 0
    for scope in scopes:
        need(set(scope) == {"stage", "split", "expected_rows", "populations", "frame",
                            "source_file_catalog", "source_asset_candidate_catalog",
                            "pointer_shard_cap_bytes"}, "PLAN_SCOPE_FIELDS")
        need(is_int(scope["expected_rows"], 1), "PLAN_EXPECTED_ROWS")
        frame = read_spec(scope["frame"], "jsonl")
        catalog = read_spec(scope["source_file_catalog"], "jsonl", MAX_METADATA_BYTES)
        candidates = read_spec(scope["source_asset_candidate_catalog"], "jsonl", MAX_METADATA_BYTES)
        scope["_specs"] = (frame, catalog, candidates)
        need(is_int(scope["pointer_shard_cap_bytes"], 1, MAX_POINTER_SHARD_BYTES),
             "PLAN_POINTER_CAP")
        pops = scope["populations"]
        need(type(pops) is list and pops, "PLAN_POPULATIONS")
        seen_sources, seen_strata = set(), set()
        n_total = 0
        for pop in pops:
            need(type(pop) is dict and set(pop) == {
                "source_id_sha256", "stratum_id", "N", "quota"}, "PLAN_POPULATION_FIELDS")
            source_sha, stratum = pop["source_id_sha256"], pop["stratum_id"]
            need(valid_sha(source_sha) and type(stratum) is str and stratum,
                 "PLAN_POPULATION_ID")
            need(source_sha not in seen_sources and stratum not in seen_strata,
                 "PLAN_POPULATION_DUPLICATE")
            seen_sources.add(source_sha); seen_strata.add(stratum)
            need(is_int(pop["N"]) and is_int(pop["quota"], 0, MAX_PER_STRATUM),
                 "PLAN_POPULATION_COUNT")
            need((pop["N"] > 0 and pop["quota"] > 0)
                 or (pop["N"] == 0 and pop["quota"] == 0), "PLAN_POPULATION_QUOTA")
            need(pop["quota"] <= pop["N"], "PLAN_QUOTA_EXCEEDS_N")
            n_total += pop["N"]
            total_quota += pop["quota"]
        need(n_total == scope["expected_rows"], "PLAN_POPULATION_TOTAL")
    need(total_quota <= MAX_TOTAL_SELECTED, "PLAN_TOTAL_QUOTA")
    return receipt


def _check_receipt(receipt, plan):
    need(set(receipt) == {"schema", "status", "plan_sha256", "release_authorized",
                         "formal_training_release", "curation_status", "binder_receipt",
                         "audit_outer_receipt", "scope_bindings", "source_policy_registry",
                         "source_use_rights_inventory", "family_index", "scopes", "counts",
                         "asset_attribution", "teacher_status_policy", "limits", "scope",
                         "release_gates", "release_eligible"}, "RECEIPT_SCHEMA")
    need(receipt.get("plan_sha256") == plan.get("producer_plan_sha256"), "RECEIPT_PLAN_BINDING")
    need(receipt.get("schema") == PRODUCER_RECEIPT_SCHEMA
         and receipt.get("status") == "PRODUCED_HASH_FRAME_NOT_LABELS"
         and receipt.get("release_authorized") is False
         and receipt.get("formal_training_release") is False
         and receipt.get("release_gates") == "NOT_EVALUATED"
         and receipt.get("release_eligible") is False, "RECEIPT_STATUS")
    need(receipt.get("asset_attribution") == (
        "ROW_LEVEL_UNRESOLVED; pointer source_file_id joins the per-scope source-file catalog; "
        "candidate asset set is not row attribution"), "RECEIPT_ASSET_POLICY")
    need(receipt.get("teacher_status_policy") ==
         "unknown for every emitted sample; no source-card hash supplied", "RECEIPT_TEACHER_POLICY")
    evidence_caps = {"curation_status": 16 << 20, "binder_receipt": 4 << 20,
                     "audit_outer_receipt": 16 << 20, "source_policy_registry": 4 << 20,
                     "source_use_rights_inventory": 1 << 20}
    for name, cap in evidence_caps.items():
        value = receipt[name]
        need(type(value) is dict and set(value) == {"path", "bytes", "sha256", "stat_identity"}
             and type(value["path"]) is str and value["path"] and "\0" not in value["path"]
             and is_int(value["bytes"], 0, cap) and valid_sha(value["sha256"])
             and type(value["stat_identity"]) is list and len(value["stat_identity"]) == 7
             and all(is_int(x) for x in value["stat_identity"])
             and value["stat_identity"][2] == value["bytes"]
             and value["stat_identity"][4] == 1
             and stat.S_ISREG(value["stat_identity"][3]), "RECEIPT_INPUT_EVIDENCE")
    bindings = receipt["scope_bindings"]
    need(type(bindings) is dict and set(bindings) == {"path", "sha256", "bytes", "stat_identity"}
         and type(bindings["path"]) is str and bindings["path"] and "\0" not in bindings["path"]
         and valid_sha(bindings["sha256"]) and is_int(bindings["bytes"], 0, 2 << 20)
         and type(bindings["stat_identity"]) is list and len(bindings["stat_identity"]) == 7
         and all(is_int(x) for x in bindings["stat_identity"])
         and bindings["stat_identity"][2] == bindings["bytes"]
         and bindings["stat_identity"][4] == 1
         and stat.S_ISREG(bindings["stat_identity"][3]), "RECEIPT_BINDINGS_EVIDENCE")
    family = receipt["family_index"]
    need(type(family) is dict and set(family) == {
        "path", "bytes", "sha256_from_prior_audit_receipt", "current_file_sha256_recomputed",
        "scanned_prompt_projection_sha256", "identity_check"}
        and type(family["path"]) is str and family["path"] and "\0" not in family["path"]
        and is_int(family["bytes"], 0, 512 << 20)
        and valid_sha(family["sha256_from_prior_audit_receipt"])
        and family["current_file_sha256_recomputed"] is False
        and valid_sha(family["scanned_prompt_projection_sha256"])
        and family["identity_check"] == (
            "pre/post lstat plus read-only SQLite projection; physical SHA trusted from pinned prior audit receipt"),
        "RECEIPT_FAMILY_INDEX_EVIDENCE")
    limits = receipt["limits"]
    need(type(limits) is dict and set(limits) == {"scratch_bytes_cap", "output_total_bytes_cap",
         "index_max_bytes", "sqlite_cache_bytes", "roster_total_bytes_cap"}
         and all(is_int(x, 1) for x in limits.values())
         and limits["scratch_bytes_cap"] <= 512 << 20
         and limits["output_total_bytes_cap"] <= 2 << 30
         and limits["index_max_bytes"] == 512 << 20
         and limits["sqlite_cache_bytes"] == 32 << 20
         and limits["roster_total_bytes_cap"] == 6 * (128 << 20), "RECEIPT_LIMITS")
    need(type(receipt["counts"]) is dict
         and all(type(v) is int and v >= 0 for v in receipt["counts"].values()),
         "RECEIPT_COUNTS")
    need(receipt["scope"] == "metadata/pointers only; no source line or packed array contents read",
         "RECEIPT_SCOPE_POLICY")
    scopes = receipt.get("scopes")
    need(type(scopes) is list and len(scopes) == len(SCOPE_KEYS)
         and all(type(x) is dict for x in scopes), "RECEIPT_SCOPES")
    need([(x.get("stage"), x.get("split")) for x in scopes] == list(SCOPE_KEYS),
         "RECEIPT_SCOPE_ORDER")
    return { (x["stage"], x["split"]): x for x in scopes }


def preflight_metadata(plan, receipt, budget):
    """Validate all receipt bindings and six scope catalogs before large streams open."""
    receipt_scopes = _check_receipt(receipt, plan)
    validated = {}
    for scope_plan in plan["scopes"]:
        key = (scope_plan["stage"], scope_plan["split"])
        scope_receipt = receipt_scopes[key]
        shards = validate_receipt_scope(scope_plan, scope_receipt)
        scope_receipt["pointer_ledger_shards"] = shards
        files, candidates, file_ev, candidate_ev = load_catalogs(
            scope_plan, scope_receipt, budget)
        validated[key] = {"receipt_scope": scope_receipt, "files": files,
                          "candidates": candidates, "file_evidence": file_ev,
                          "candidate_evidence": candidate_ev}
    return validated


def preflight_plan_metadata(plan, receipt, budget):
    """Validate a parsed plan and pinned producer receipt without opening frames."""
    _check_plan(plan)
    need(isinstance(budget, br.ReadBudget), "INVALID_BUDGET")
    return preflight_metadata(plan, receipt, budget)


def validate_receipt_scope(scope_plan, receipt_scope):
    key = scope_plan["stage"] + "/" + scope_plan["split"]
    need(set(receipt_scope) == {"stage", "split", "pack_roster_path", "pack_roster_bytes",
                                "pack_roster_sha256", "source_asset_candidate_catalog_path",
                                "source_asset_candidate_catalog_bytes", "source_asset_candidate_catalog_sha256",
                                "source_asset_candidate_rows", "source_file_catalog_path",
                                "source_file_catalog_bytes", "source_file_catalog_sha256",
                                "source_file_catalog_rows", "frame_path", "frame_bytes", "frame_sha256",
                                "pointer_ledger_shards", "pointer_ledger_bytes", "pointer_ledger_sha256",
                                "pointer_ledger_rows", "pointer_ledger_shard_count",
                                "pointer_ledger_roll_sha256", "pointer_ledger_min_sample_id_sha256",
                                "pointer_ledger_max_sample_id_sha256", "rows", "status"},
         "RECEIPT_SCOPE_SCHEMA")
    need(receipt_scope["stage"] == scope_plan["stage"]
         and receipt_scope["split"] == scope_plan["split"], "RECEIPT_SCOPE_ID")
    need(receipt_scope.get("status") == "PRODUCED_HASH_FRAME_NOT_LABELS"
         and is_int(receipt_scope.get("rows"), 1)
         and receipt_scope.get("rows") == scope_plan["expected_rows"]
         and is_int(receipt_scope.get("pointer_ledger_rows"), 1)
         and receipt_scope.get("pointer_ledger_rows") == scope_plan["expected_rows"]
         and is_int(receipt_scope.get("frame_bytes"), 1)
         and receipt_scope.get("frame_bytes") == scope_plan["frame"]["bytes"]
         and receipt_scope.get("frame_sha256") == scope_plan["frame"]["sha256"]
         and receipt_scope.get("frame_path") == scope_plan["frame"]["path"], "RECEIPT_FRAME_BINDING")
    need(type(receipt_scope["pack_roster_path"]) is str and receipt_scope["pack_roster_path"]
         and is_int(receipt_scope["pack_roster_bytes"], 1)
         and valid_sha(receipt_scope["pack_roster_sha256"]), "RECEIPT_ROSTER_BINDING")
    need(is_int(receipt_scope.get("source_file_catalog_rows"), 1)
         and is_int(receipt_scope.get("source_asset_candidate_rows"), 1)
         and is_int(receipt_scope.get("pointer_ledger_bytes"), 1)
         and is_int(receipt_scope.get("pointer_ledger_shard_count"), 1),
         "RECEIPT_SCOPE_COUNTS")
    for field, plan_key in (("source_file_catalog_path", "source_file_catalog"),
                            ("source_asset_candidate_catalog_path", "source_asset_candidate_catalog")):
        input_spec = scope_plan[plan_key]
        bytes_field = "source_file_catalog_bytes" if plan_key == "source_file_catalog" else "source_asset_candidate_catalog_bytes"
        sha_field = "source_file_catalog_sha256" if plan_key == "source_file_catalog" else "source_asset_candidate_catalog_sha256"
        need(receipt_scope.get(field) == input_spec["path"]
             and receipt_scope.get(bytes_field) == input_spec["bytes"]
             and receipt_scope.get(sha_field) == input_spec["sha256"], "RECEIPT_CATALOG_BINDING")
    shards = receipt_scope.get("pointer_ledger_shards")
    need(type(shards) is list and shards, "RECEIPT_POINTER_SHARDS")
    prior_max = None
    for shard in shards:
        need(type(shard) is dict and set(shard) == {
            "path", "bytes", "sha256", "rows", "min_sample_id_sha256", "max_sample_id_sha256"},
            "RECEIPT_POINTER_SHARD_SCHEMA")
        need(type(shard["path"]) is str and shard["path"] and "\0" not in shard["path"]
             and valid_sha(shard["sha256"])
             and is_int(shard["bytes"], 1, scope_plan["pointer_shard_cap_bytes"])
             and is_int(shard["rows"], 1) and valid_sha(shard["min_sample_id_sha256"])
             and valid_sha(shard["max_sample_id_sha256"])
             and shard["min_sample_id_sha256"] <= shard["max_sample_id_sha256"],
             "RECEIPT_POINTER_SHARD_FIELDS")
        need(prior_max is None or prior_max < shard["min_sample_id_sha256"],
             "RECEIPT_POINTER_SHARD_ORDER")
        prior_max = shard["max_sample_id_sha256"]
    need(sum(x["rows"] for x in shards) == receipt_scope.get("pointer_ledger_rows")
         and sum(x["bytes"] for x in shards) == receipt_scope.get("pointer_ledger_bytes")
         and len(shards) == receipt_scope.get("pointer_ledger_shard_count")
         and shards[0]["min_sample_id_sha256"] == receipt_scope.get("pointer_ledger_min_sample_id_sha256")
         and shards[-1]["max_sample_id_sha256"] == receipt_scope.get("pointer_ledger_max_sample_id_sha256")
         and receipt_scope.get("pointer_ledger_sha256") == receipt_scope.get("pointer_ledger_roll_sha256")
         and valid_sha(receipt_scope.get("pointer_ledger_sha256")), "RECEIPT_POINTER_TOTALS")
    return shards


def _priority(seed: bytes, scope: str, sample_id: str) -> bytes:
    message = b"yuformer-pilot-priority-v1\0" + canonical(
        {"scope": scope, "sample_id_sha256": sample_id})
    return hmac.new(seed, message, hashlib.sha256).digest()


def _heap_key(priority: bytes, sample_id: str):
    return (-int.from_bytes(priority, "big"), tuple(-b for b in bytes.fromhex(sample_id)))


def select_scope(scope_plan, budget, seed):
    stage, split = scope_plan["stage"], scope_plan["split"]
    scope_key = stage + "/" + split
    frame_spec = scope_plan["_specs"][0]
    population = {p["stratum_id"]: p for p in scope_plan["populations"]}
    observed = {key: 0 for key in population}
    heaps = {key: [] for key, p in population.items() if p["quota"]}
    evidence = {}
    previous = None
    for _offset, _raw, row in iter_rows(frame_spec, budget, evidence_sink=evidence):
        need(type(row) is dict and set(row) == {
            "schema", "sample_id_sha256", "stratum_id", "teacher_status"}, "FRAME_ROW_SCHEMA")
        sample_id, stratum = row["sample_id_sha256"], row["stratum_id"]
        need(row["schema"] == FRAME_SCHEMA and valid_sha(sample_id)
             and type(stratum) is str and stratum in population
             and row["teacher_status"] == "unknown", "FRAME_ROW_VALUE")
        need(previous is None or previous < sample_id, "FRAME_ID_ORDER_OR_DUPLICATE")
        previous = sample_id
        observed[stratum] += 1
        priority = _priority(seed, scope_key, sample_id)
        quota = population[stratum]["quota"]
        if quota == 0:
            continue
        heap = heaps[stratum]
        entry = _heap_key(priority, sample_id)
        if len(heap) < quota:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    # Iterator's complete evidence is enforced by iter_rows; explicit counts bind N.
    for stratum, pop in population.items():
        need(observed[stratum] == pop["N"], "FRAME_POPULATION_MISMATCH")
        need(pop["N"] == 0 or observed[stratum] > 0, "FRAME_POSITIVE_STRATUM_MISSING")
    selected = []
    for stratum, heap in heaps.items():
        need(len(heap) == population[stratum]["quota"], "FRAME_QUOTA_UNFILLED")
        for neg_priority, neg_sid_tuple in heap:
            priority_int = -neg_priority
            sample_bytes = bytes(-x for x in neg_sid_tuple)
            sample_id = sample_bytes.hex()
            selected.append({"sample_id_sha256": sample_id, "stratum_id": stratum,
                             "priority_sha256": priority_int.to_bytes(32, "big").hex()})
    selected.sort(key=lambda x: x["sample_id_sha256"])
    need(len(selected) == sum(p["quota"] for p in scope_plan["populations"]), "SELECTION_COUNT")
    need("evidence" in evidence, "FRAME_EVIDENCE_MISSING")
    return selected, observed, evidence["evidence"]


def safe_relative_source(value, stage, split, source_id_sha):
    need(type(value) is str and value and "\\" not in value, "SOURCE_PATH_VALUE")
    path = PurePosixPath(value)
    parts = path.parts
    need(not path.is_absolute() and len(parts) == 5 and parts[0] == "sft"
         and parts[1] == stage and parts[2] == split and ".." not in parts
         and str(path) == value and hashlib.sha256(parts[3].encode("utf-8")).hexdigest() == source_id_sha,
         "SOURCE_PATH_UNSAFE")
    return value


def load_catalogs(scope_plan, receipt_scope, budget):
    stage, split = scope_plan["stage"], scope_plan["split"]
    key = stage + "/" + split
    file_spec, candidate_spec = scope_plan["_specs"][1:]
    files, source_ids, strata = {}, {}, {}
    file_count = receipt_scope.get("source_file_catalog_rows")
    need(is_int(file_count, 1), "SOURCE_FILE_CATALOG_COUNT")
    previous_id = 0
    file_evidence = {}
    for _offset, _raw, row in iter_rows(file_spec, budget, evidence_sink=file_evidence):
        need(type(row) is dict and set(row) == {
            "schema", "scope", "source_file_id", "source_id_sha256", "source_relative",
            "source_file_sha256", "source_file_bytes", "stratum_id", "teacher_status",
            "source_asset_sha256", "asset_binding_status", "source_card_sha256s",
            "scope_source_candidate_asset_set_sha256"}, "SOURCE_FILE_ROW_SCHEMA")
        fid, src_sha, stratum = row["source_file_id"], row["source_id_sha256"], row["stratum_id"]
        need(row["schema"] == SOURCE_FILE_SCHEMA and row["scope"] == key
             and is_int(fid, 1) and fid > previous_id and valid_sha(src_sha)
             and type(stratum) is str and row["teacher_status"] == "unknown"
             and row["source_asset_sha256"] is None
             and row["asset_binding_status"] == "UNRESOLVED_UNTIL_SELECTED_PAYLOAD_READ"
             and row["source_card_sha256s"] == []
             and valid_sha(row["scope_source_candidate_asset_set_sha256"]),
             "SOURCE_FILE_ROW_VALUE")
        safe_path = safe_relative_source(row["source_relative"], stage, split, src_sha)
        source_id_segment = PurePosixPath(safe_path).parts[3]
        need(stratum == "source:" + source_id_segment + "|" + key,
             "SOURCE_FILE_STRATUM_IDENTITY")
        need(valid_sha(row["source_file_sha256"]) and is_int(row["source_file_bytes"], 1),
             "SOURCE_FILE_IDENTITY")
        previous_id = fid
        need(fid not in files, "SOURCE_FILE_DUPLICATE_ID")
        files[fid] = row
        source_ids.setdefault(src_sha, set()).add(stratum)
        strata.setdefault(stratum, set()).add(src_sha)
    need(len(files) == file_count, "SOURCE_FILE_CATALOG_COUNT_MISMATCH")
    expected = {(p["source_id_sha256"], p["stratum_id"]) for p in scope_plan["populations"]}
    positive_expected = {(p["source_id_sha256"], p["stratum_id"])
                         for p in scope_plan["populations"] if p["N"] > 0}
    need(all((src, stratum) in expected for src, vals in source_ids.items() for stratum in vals),
         "SOURCE_FILE_UNKNOWN_POPULATION")
    need(positive_expected.issubset({(src, stratum) for src, vals in source_ids.items()
                                     for stratum in vals}), "SOURCE_FILE_POPULATION_MISSING")
    need(all(len(vals) == 1 for vals in source_ids.values())
         and all(len(vals) == 1 for vals in strata.values()), "SOURCE_FILE_STRATUM_BINDING")

    candidates = {}
    candidate_count = receipt_scope.get("source_asset_candidate_rows")
    need(is_int(candidate_count, 1), "CANDIDATE_CATALOG_COUNT")
    candidate_evidence = {}
    for _offset, _raw, row in iter_rows(candidate_spec, budget, evidence_sink=candidate_evidence):
        need(type(row) is dict and set(row) == {
            "schema", "scope", "source_id_sha256", "stratum_id", "teacher_status",
            "candidate_asset_sha256s", "candidate_asset_set_sha256",
            "asset_binding_status", "source_card_sha256s"}, "CANDIDATE_ROW_SCHEMA")
        src_sha, stratum = row["source_id_sha256"], row["stratum_id"]
        assets = row["candidate_asset_sha256s"]
        need(row["schema"] == CANDIDATE_SCHEMA and row["scope"] == key
             and valid_sha(src_sha) and type(stratum) is str
             and row["teacher_status"] == "unknown"
             and type(assets) is list and all(valid_sha(x) for x in assets)
             and assets == sorted(set(assets))
             and valid_sha(row["candidate_asset_set_sha256"])
             and hashlib.sha256(canonical(assets)).hexdigest() == row["candidate_asset_set_sha256"]
             and row["asset_binding_status"] == "GROUP_CANDIDATES_NOT_ROW_ATTRIBUTION"
             and row["source_card_sha256s"] == [], "CANDIDATE_ROW_VALUE")
        need((src_sha, stratum) in expected and src_sha not in candidates,
             "CANDIDATE_UNKNOWN_OR_DUPLICATE")
        candidates[src_sha] = {"stratum_id": stratum, "assets": assets,
                               "binding_status": row["asset_binding_status"]}
    need(len(candidates) == candidate_count, "CANDIDATE_CATALOG_COUNT_MISMATCH")
    for fid, row in files.items():
        src_sha = row["source_id_sha256"]
        need(src_sha in candidates and candidates[src_sha]["stratum_id"] == row["stratum_id"]
             and row["scope_source_candidate_asset_set_sha256"]
             == hashlib.sha256(canonical(candidates[src_sha]["assets"])).hexdigest(),
             "CANDIDATE_FILE_BINDING")
    need("evidence" in file_evidence and "evidence" in candidate_evidence,
         "CATALOG_EVIDENCE_MISSING")
    return files, candidates, file_evidence["evidence"], candidate_evidence["evidence"]


def _pointer_row(row, key, files, expected_rows, roster_bytes):
    need(type(row) is dict and set(row) == {
        "schema", "scope", "sample_id_sha256", "source_file_id", "scope_ordinal_1based",
        "source_byte_offset", "source_line_bytes", "pack_index_0based",
        "sample_index_0based", "roster_line_byte_offset", "roster_line_bytes",
        "prompt_digest_sha256"}, "POINTER_ROW_SCHEMA")
    need(row["schema"] == POINTER_SCHEMA and row["scope"] == key
         and valid_sha(row["sample_id_sha256"]) and is_int(row["source_file_id"], 1)
         and row["source_file_id"] in files and is_int(row["scope_ordinal_1based"], 1)
         and row["scope_ordinal_1based"] <= expected_rows
         and is_int(row["source_byte_offset"]) and is_int(row["source_line_bytes"], 1)
         and is_int(row["pack_index_0based"]) and is_int(row["sample_index_0based"])
         and is_int(row["roster_line_byte_offset"])
         and is_int(row["roster_line_bytes"], 1)
         and row["roster_line_byte_offset"] + row["roster_line_bytes"] <= roster_bytes
         and valid_sha(row["prompt_digest_sha256"]), "POINTER_ROW_VALUE")
    source_file = files[row["source_file_id"]]
    need(row["source_byte_offset"] + row["source_line_bytes"] <= source_file["source_file_bytes"],
         "POINTER_SOURCE_RANGE")
    return source_file


def locate_selected(scope_plan, receipt_scope, selected, files, budget):
    key = scope_plan["stage"] + "/" + scope_plan["split"]
    by_id = {x["sample_id_sha256"]: x for x in selected}
    selected_ids = set(by_id)
    shards = receipt_scope["pointer_ledger_shards"]
    chosen_shards = []
    inherited = []
    for shard in shards:
        overlaps = any(shard["min_sample_id_sha256"] <= sid <= shard["max_sample_id_sha256"]
                       for sid in selected_ids)
        if overlaps:
            chosen_shards.append(shard)
        else:
            inherited.append({**shard, "read": False, "inherited": True})
    found = {}
    evidence = []
    seen_ordinals = OrdinalBitmap(scope_plan["expected_rows"])
    for shard in chosen_shards:
        try:
            shard_spec = br.ArtifactSpec(shard["path"], shard["bytes"], shard["sha256"],
                                         "jsonl", scope_plan["pointer_shard_cap_bytes"])
        except br.BoundedReadError as exc:
            raise SelectorError("POINTER_SPEC_" + exc.code) from None
        count, previous, first, last = 0, None, None, None
        shard_evidence = {}
        for _offset, _raw, row in iter_rows(shard_spec, budget, evidence_sink=shard_evidence):
            source_file = _pointer_row(row, key, files, scope_plan["expected_rows"],
                                       receipt_scope["pack_roster_bytes"])
            sample_id = row["sample_id_sha256"]
            seen_ordinals.add(row["scope_ordinal_1based"])
            need(previous is None or previous < sample_id, "POINTER_ID_ORDER_OR_DUPLICATE")
            previous = sample_id
            first = first or sample_id
            last = sample_id
            count += 1
            if sample_id in selected_ids:
                need(sample_id not in found, "POINTER_SELECTED_DUPLICATE")
                expected = by_id[sample_id]
                need(source_file["stratum_id"] == expected["stratum_id"],
                     "POINTER_SELECTED_STRATUM")
                found[sample_id] = {"source_file_id": row["source_file_id"],
                                    "source_id_sha256": source_file["source_id_sha256"],
                                    "source_relative": source_file["source_relative"],
                                    "source_file_sha256": source_file["source_file_sha256"],
                                    "source_file_bytes": source_file["source_file_bytes"],
                                    "stratum_id": source_file["stratum_id"],
                                    "source_byte_offset": row["source_byte_offset"],
                                    "source_line_bytes": row["source_line_bytes"],
                                    "pack_index_0based": row["pack_index_0based"],
                                    "sample_index_0based": row["sample_index_0based"],
                                    "roster_line_byte_offset": row["roster_line_byte_offset"],
                                    "roster_line_bytes": row["roster_line_bytes"],
                                    "scope_ordinal_1based": row["scope_ordinal_1based"],
                                    "prompt_digest_sha256": row["prompt_digest_sha256"]}
        # Iterator reached and verified EOF before this comparison.
        need(count == shard["rows"] and first == shard["min_sample_id_sha256"]
             and last == shard["max_sample_id_sha256"], "POINTER_SHARD_ACCOUNTING")
        evidence.append({**shard, "read": True, "inherited": False,
                         "evidence": shard_evidence.get("evidence")})
    need(set(found) == selected_ids and len(found) == len(selected), "POINTER_SELECTED_COVERAGE")
    for record in selected:
        record["locator"] = found[record["sample_id_sha256"]]
    return evidence, inherited


def _run(plan_path, plan_bytes, plan_sha, execute, release_value, diagnostic):
    diagnostic["stage"] = "plan_pin_read"
    need(execute is True and release_value == "false", "EXECUTION_SWITCH_REQUIRED")
    need(is_int(plan_bytes, 1, MAX_PLAN_BYTES) and valid_sha(plan_sha), "PLAN_PIN")
    try:
        plan_spec = br.ArtifactSpec(plan_path, plan_bytes, plan_sha, "metadata", MAX_PLAN_BYTES)
    except br.BoundedReadError as exc:
        raise SelectorError("PLAN_" + exc.code) from None
    plan_budget = br.ReadBudget(MAX_PLAN_BYTES)
    diagnostic["plan_budget"] = plan_budget
    try:
        plan, plan_evidence = br.read_json_object(plan_spec, plan_budget)
    except br.BoundedReadError as exc:
        raise SelectorError("PLAN_" + exc.code) from None
    receipt_spec = _check_plan(plan)
    plan["_plan_sha256"] = plan_sha
    output_path = plan["output"]["path"]
    try:
        os.lstat(output_path)
        raise SelectorError("OUTPUT_NOT_FRESH")
    except FileNotFoundError:
        pass
    except OSError:
        raise SelectorError("OUTPUT_PATH_FAILED") from None
    budget = br.ReadBudget(plan["total_read_budget_bytes"])
    diagnostic["shared_budget"] = budget
    diagnostic["stage"] = "producer_receipt_read"
    receipt, receipt_ev = load_small_json(receipt_spec, budget, "RECEIPT")
    diagnostic["stage"] = "metadata_preflight"
    preflight = preflight_metadata(plan, receipt, budget)
    seed = bytes.fromhex(plan["seed_hex"])
    scope_results = []
    total_selected = 0
    for scope_plan in plan["scopes"]:
        scope_name = scope_plan["stage"] + "/" + scope_plan["split"]
        metadata = preflight[(scope_plan["stage"], scope_plan["split"])]
        scope_receipt = metadata["receipt_scope"]
        diagnostic["stage"] = "frame_selection:" + scope_name
        selected, observed, frame_evidence = select_scope(scope_plan, budget, seed)
        files, candidates = metadata["files"], metadata["candidates"]
        file_evidence, candidate_evidence = metadata["file_evidence"], metadata["candidate_evidence"]
        diagnostic["stage"] = "pointer_location:" + scope_name
        read_shards, inherited_shards = locate_selected(scope_plan, scope_receipt,
                                                        selected, files, budget)
        total_selected += len(selected)
        need(total_selected <= MAX_TOTAL_SELECTED, "SELECTION_TOTAL_CAP")
        scope_results.append({"scope": scope_plan["stage"] + "/" + scope_plan["split"],
                              "population_N": [{"source_id_sha256": p["source_id_sha256"],
                                                "stratum_id": p["stratum_id"], "N": p["N"],
                                                "quota": p["quota"],
                                                "observed_frame_rows": observed[p["stratum_id"]]}
                                               for p in scope_plan["populations"]],
                              "frame": frame_evidence,
                              "source_file_catalog_evidence": file_evidence,
                              "source_asset_candidate_catalog_evidence": candidate_evidence,
                              "selected": selected,
                              "source_file_catalog_rows": len(files),
                              "source_asset_candidates_not_row_attribution":[
                                  {"source_id_sha256": source_sha, "stratum_id": value["stratum_id"],
                                   "candidate_asset_sha256s": value["assets"],
                                   "binding_status": value["binding_status"]}
                                  for source_sha, value in sorted(candidates.items())],
                              "pointer_shards_read_and_verified": read_shards,
                              "pointer_shards_inherited_unread": inherited_shards})
    output = {"schema": OUTPUT_SCHEMA, "status": "PILOT_SELECTION_AND_LOCATORS_ONLY_NOT_RELEASE",
              "plan_sha256": plan_sha, "producer_receipt_sha256": receipt_spec.expected_sha256,
              "producer_plan_sha256": plan["producer_plan_sha256"],
              "method": "HMAC-SHA256(seed, domain || canonical({scope,sample_id_sha256})); lowest priority per stratum",
              "seed_hex": plan["seed_hex"], "per_stratum_quota_cap": MAX_PER_STRATUM,
              "total_selected": total_selected, "total_selected_cap": MAX_TOTAL_SELECTED,
              "semantic_labels": 0, "release_authorized": False,
              "formal_training_release": False, "release_gates": "NOT_EVALUATED",
              "source_payloads_read": False, "pack_contents_read": False,
              "tokenizer_or_database_read": False,
              "source_line_locator_semantics": "byte offsets only; source payload not opened",
              "asset_attribution": "ROW_LEVEL_UNRESOLVED; candidate source assets are grouped metadata, not row attribution",
              "producer_receipt_evidence": receipt_ev,
              "plan_evidence": {"path": plan_evidence.path, "role": plan_evidence.role,
                                "bytes_read": plan_evidence.bytes_read,
                                "sha256": plan_evidence.sha256,
                                "complete": plan_evidence.complete,
                                "identity_before": [list(x) for x in plan_evidence.identity_before],
                                "identity_after": [list(x) for x in plan_evidence.identity_after]},
              "shared_read_budget": {"limit": budget.max_bytes, "consumed": budget.consumed},
              "scopes": scope_results}
    raw = canonical(output) + b"\n"
    need(len(raw) <= plan["output"]["cap_bytes"], "OUTPUT_CAP")
    diagnostic["stage"] = "output_write"
    fd = None
    created_output = False
    try:
        fd = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                     getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0), 0o600)
        created_output = True
        view = memoryview(raw)
        sent = 0
        while sent < len(view):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise SelectorError("OUTPUT_WRITE_FAILED")
            sent += n
        os.fsync(fd)
        st = os.fstat(fd)
        need(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size == len(raw),
             "OUTPUT_IDENTITY_FAILED")
    except SelectorError:
        if created_output:
            try:
                os.unlink(output_path)
            except OSError:
                pass
        raise
    except MemoryError:
        if created_output:
            try:
                os.unlink(output_path)
            except OSError:
                pass
        raise
    except OSError:
        if created_output:
            try:
                os.unlink(output_path)
            except OSError:
                pass
        raise SelectorError("OUTPUT_WRITE_FAILED") from None
    except Exception:
        if created_output:
            try:
                os.unlink(output_path)
            except OSError:
                pass
        raise SelectorError("OUTPUT_WRITE_FAILED") from None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    return {"output_bytes": len(raw), "output_sha256": hashlib.sha256(raw).hexdigest(),
            "output_path": output_path}


def _diagnostic(code, exception_type, context):
    plan_budget = context.get("plan_budget")
    shared_budget = context.get("shared_budget")
    return {"code": code, "stage": context.get("stage", "unknown"),
            "exception_type": exception_type,
            "plan_bytes_read": plan_budget.consumed if plan_budget is not None else 0,
            "shared_budget_limit_bytes": shared_budget.max_bytes if shared_budget is not None else 0,
            "shared_budget_bytes_read": shared_budget.consumed if shared_budget is not None else 0}


def run(plan_path, plan_bytes, plan_sha, execute, release_value):
    diagnostic = {"stage": "plan_pin_read", "plan_budget": None, "shared_budget": None}
    try:
        return _run(plan_path, plan_bytes, plan_sha, execute, release_value, diagnostic)
    except SelectorError as exc:
        exc.diagnostic = _diagnostic(exc.code, "SelectorError", diagnostic)
        raise
    except MemoryError:
        raise SelectorError("MEMORY_LIMIT",
                            _diagnostic("MEMORY_LIMIT", "MemoryError", diagnostic)) from None
    except Exception as exc:
        raise SelectorError("E_INTERNAL",
                            _diagnostic("E_INTERNAL", type(exc).__name__, diagnostic)) from None


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-bytes", required=True, type=int)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--release", required=True, choices=("false",))
    args = parser.parse_args(argv)
    try:
        result = run(args.plan, args.plan_bytes, args.plan_sha256, args.execute, args.release)
        sys.stdout.write("OK " + result["output_sha256"] + "\n")
        return 0
    except SelectorError as exc:
        record = exc.diagnostic or _diagnostic(exc.code, "SelectorError", {"stage": "unknown"})
        sys.stderr.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

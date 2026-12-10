"""Candidate selected-mask guard v6 derived from frozen guard v5.

The caller supplies already parsed selector/manifest objects and lstat evidence.
This module performs no filesystem access, hashing, imports, or payload reads.
V6 changes adapter command binding: the serialized plan contains reserved
SHA/byte tokens, while the controller supplies the expansion from actual bytes.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import PurePosixPath


PLAN_SCHEMA = "yuformer-sft-selected-mask-audit-plan-v1"
TICKET_SCHEMA = "yuformer-sft-selected-mask-audit-ticket-v1"
SELECTOR_SCHEMA = "yuformer-sft-pilot-selector-receipt-v1"
MANIFEST_SCHEMA = "yuformer-sft-packs-v1"
SCOPE_KEYS = tuple((stage, split) for stage in ("8k", "32k")
                   for split in ("train", "validation", "test"))
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
STAT_KEYS = {"device", "inode", "bytes", "mode", "nlink", "mtime_ns", "ctime_ns"}
ARRAY_NAMES = {"tokens": "tokens.u32", "targets": "targets.i32",
               "boundaries": "boundaries.u32", "offsets": "offsets.u64"}
PRODUCTION_SOURCE_PATHS = frozenset({
    "sft/src/yuformer_sft/__init__.py", "sft/src/yuformer_sft/packing.py",
    "sft/src/yuformer_sft/data_contract.py", "sft/src/yuformer_sft/offline_dataset.py",
    "sft/src/yuformer_sft/training.py", "sft/src/yuformer_sft/packed_attention.py",
    "sft/backends/torchtitan/yuformer_sft_ext/data.py",
    "sft/backends/torchtitan/yuformer_sft_ext/model.py",
    "sft/backends/torchtitan/yuformer_sft_ext/runtime.py",
    "sft/scripts/materialize_curated_packs.py",
})
ADAPTER_REFERENCE_SHA256 = "e588066e8b7cd27366186cd970af53d26af61c5b0dbefd75f2f0c83354e8ac9a"
AUDITOR_REFERENCE_SHA256 = "94cb01cc61c80dd5cbd90e127796ecc66e9b3afbe205053fb844533c6cb30284"
MAX_METADATA_BYTES = 1 << 20
MAX_SELECTOR_BYTES = MAX_METADATA_BYTES
MAX_PATH_CHARS = 1024
MAX_TOKENIZER_BYTES = 256 << 20
MAX_SELECTED_ROWS = 24
MAX_SCOPE_ROWS = 256
MAX_SOURCE_LINE_BYTES = 8 << 20
MAX_PACK_LINE_BYTES = 1 << 20
MAX_SOURCE_RANGE_TOTAL_BYTES = MAX_SELECTED_ROWS * MAX_SOURCE_LINE_BYTES
MAX_ROSTER_RANGE_TOTAL_BYTES = MAX_SELECTED_ROWS * MAX_PACK_LINE_BYTES
MAX_PACK_RECORD_FILE_BYTES = 2 << 30
MAX_PACK_WIDTH = 32769
MAX_SEGMENTS_PER_PACK = 16385
MAX_ARRAY_RANGE_PER_ROW = 512_000
MAX_TOTAL_LOGICAL_READ_BYTES = 1536 << 20
MAX_PRIVATE_RECEIPT_BYTES = 4 << 20
MAX_V3_SELECTION_BYTES = 1 << 20
MAX_PRODUCTION_SOURCE_BYTES = 65_536
MAX_PRODUCTION_SOURCE_FILE_BYTES = 128 << 10
BIT_GIB = 1 << 30
ADAPTER_PLAN_SHA_TOKEN = "__WORKER_PLAN_SHA256__"
ADAPTER_PLAN_BYTES_TOKEN = "__WORKER_PLAN_BYTES__"
AUDITOR_PLAN_SHA_TOKEN = "@@AUDITOR_PLAN_SHA256@@"


class MaskGuardError(ValueError):
    """Content-free validation failure; use only the stable ``code``."""
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _need(condition, code):
    if not condition:
        raise MaskGuardError(code)


def _integer(value, minimum=0, maximum=None):
    return (type(value) is int and value >= minimum
            and (maximum is None or value <= maximum))


def _sha(value):
    return type(value) is str and SHA_RE.fullmatch(value) is not None


def _text(value):
    return type(value) is str and bool(value) and "\0" not in value


def _typed_equal(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(_typed_equal(left[key], right[key]) for key in left)
    if type(left) is list:
        return len(left) == len(right) and all(_typed_equal(a, b) for a, b in zip(left, right))
    return left == right


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise MaskGuardError("JSON_DUPLICATE_KEY")
        result[key] = value
    return result


def _reject_constant(_value):
    raise MaskGuardError("JSON_NONFINITE")


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise MaskGuardError("JSON_NONFINITE")
    return parsed


def strict_json_object(raw):
    """Strictly decode an object; rejects duplicate keys and all nonfinite floats."""
    _need(type(raw) is bytes, "JSON_INPUT_TYPE")
    try:
        value = json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=_pairs,
                           parse_constant=_reject_constant, parse_float=_finite_float)
    except MaskGuardError:
        raise
    except (UnicodeError, ValueError, RecursionError, TypeError):
        raise MaskGuardError("JSON_INVALID") from None
    _need(type(value) is dict, "JSON_OBJECT_REQUIRED")
    return value


def _absolute_path(value):
    _need(_text(value) and len(value) <= MAX_PATH_CHARS and "\\" not in value, "PATH_TYPE")
    path = PurePosixPath(value)
    _need(path.is_absolute() and str(path) == value and "." not in path.parts
          and ".." not in path.parts, "PATH_UNSAFE")
    return path


def _under(path, root):
    return len(path.parts) >= len(root.parts) and path.parts[:len(root.parts)] == root.parts


def _identity(value, *, file_size=None, file_pin=False):
    _need(type(value) is dict and set(value) == STAT_KEYS, "STAT_SHAPE")
    _need(all(_integer(value[key]) for key in STAT_KEYS), "STAT_VALUE")
    if file_size is not None:
        _need(value["bytes"] == file_size, "STAT_SIZE_BINDING")
    if file_pin:
        _need(value["nlink"] == 1, "STAT_LINK_COUNT")
    return value


def _pin(value, *, cap):
    _need(type(value) is dict and set(value) == {"path", "bytes", "sha256", "stat"},
          "PIN_SCHEMA")
    path = _absolute_path(value["path"])
    _need(_integer(value["bytes"], 1, cap) and _sha(value["sha256"]), "PIN_VALUE")
    _identity(value["stat"], file_size=value["bytes"], file_pin=True)
    return path


def _parent_chain(path):
    """Expected lexical directory ancestors, including the filesystem root."""
    cursor = PurePosixPath("/")
    chain = [str(cursor)]
    for component in path.parts[1:-1]:
        cursor = cursor / component
        chain.append(str(cursor))
    return chain


def _validate_path_evidence(pin, evidence):
    path = _absolute_path(pin["path"])
    _need(type(evidence) is dict and set(evidence) == {
        "resolved_path", "regular", "symlink", "stat", "ancestors"},
        "PATH_EVIDENCE_SHAPE")
    _need(evidence["resolved_path"] == pin["path"] and evidence["regular"] is True
          and evidence["symlink"] is False, "PATH_EVIDENCE_FILE_TYPE")
    _need(evidence["stat"] == pin["stat"], "PATH_EVIDENCE_FILE_IDENTITY")
    ancestors = evidence["ancestors"]
    expected_chain = _parent_chain(path)
    _need(type(ancestors) is list and len(ancestors) == len(expected_chain),
          "PATH_EVIDENCE_ANCESTOR_COUNT")
    for item, expected_path in zip(ancestors, expected_chain):
        _need(type(item) is dict and set(item) == {
            "path", "directory", "symlink", "stat"}
            and item["path"] == expected_path and item["directory"] is True
            and item["symlink"] is False, "PATH_EVIDENCE_ANCESTOR")
        _identity(item["stat"])


def _validate_output_evidence(output_dir, evidence, build_root):
    _need(type(evidence) is dict and set(evidence) == {
        "directory_exists", "directory_path", "parent_resolved", "parent_chain"}
        and evidence["directory_exists"] is False
        and evidence["directory_path"] == str(output_dir)
        and evidence["parent_resolved"] == str(build_root), "OUTPUT_FRESHNESS")
    expected_chain = _parent_chain(output_dir)
    chain = evidence["parent_chain"]
    _need(type(chain) is list and len(chain) == len(expected_chain), "OUTPUT_PARENT_CHAIN")
    identities = {}
    for item, path in zip(chain, expected_chain):
        _need(type(item) is dict and set(item) == {
            "path", "directory", "symlink", "stat"}
            and item["path"] == path and item["directory"] is True
            and item["symlink"] is False, "OUTPUT_PARENT_IDENTITY")
        _identity(item["stat"])
        identities[path] = item["stat"]
    return identities


PLAN_KEYS = {
    "schema", "status", "execution_authorized", "release_authorized", "gpu_allowed",
    "selector_plan_sha256", "producer_receipt_sha256", "scope_key", "selected_sample_ids",
    "roots", "input_pins", "predeclared_ranges", "production_source_pins",
    "resource_profile", "read_policy", "logical_read_budget_bytes", "output_directory",
    "bundle_output_path", "bundle_output_bytes_maximum", "auditor_plan_path",
    "auditor_plan_bytes_maximum", "private_receipt_path", "private_receipt_bytes_maximum",
    "commands",
}
TICKET_KEYS = {
    "schema", "ticket_id", "authorization_status", "asset_kind", "worker_plan_path",
    "worker_plan_sha256", "selector_path", "selector_bytes", "selector_sha256",
    "selector_plan_sha256", "producer_receipt_sha256", "scope_key", "selected_sample_ids",
    "authorized_inputs", "logical_read_budget_bytes", "array_range_bytes_per_row_maximum",
    "read_policy", "resource_profile", "commands", "output_directory", "bundle_output_path",
    "bundle_output_bytes_maximum", "auditor_plan_path", "auditor_plan_bytes_maximum",
    "private_receipt_path", "private_receipt_bytes_maximum", "release_authorized",
    "training_release", "gpu_allowed",
}
INPUT_PIN_KEYS = {"selector_output", "manifest", "tokenizer", "pack_records", "source_files",
                  "arrays", "production_source_files", "adapter_reference", "auditor_reference",
                  "adapter_worker", "auditor_worker"}
RESOURCE_KEYS = {"adapter_address_space_bytes", "adapter_tree_rss_bytes",
                 "auditor_address_space_bytes", "auditor_tree_rss_bytes",
                 "raw_headroom_bytes_minimum", "effective_headroom_bytes_minimum",
                 "nice_value", "cuda_visible_devices", "torch_allowed", "gpu_allowed"}
READ_POLICY_KEYS = {"source_full_file_reads", "source_full_file_hash_passes",
                    "source_range_pread_passes", "roster_full_file_reads",
                    "roster_range_pread_passes", "array_full_file_reads",
                    "array_full_hash_passes", "array_stat_only", "array_selected_pack_range_reads",
                    "tokenizer_hash_passes", "tokenizer_load_passes", "tokenizer_path_count",
                    "sqlite_index_reads", "index_reads", "old_raw_reads", "directory_scans",
                    "open_ended_path_scans", "selected_range_sha256_semantics",
                    "source_file_sha256_semantics", "roster_file_sha256_semantics",
                    "array_whole_sha256_semantics"}


def pack_scope_matches(path, stage, split):
    return path.parts[-2:] == (stage, split) or path.name == stage + "_" + split


def _check_plan(ticket, plan, *, worker_plan_path, worker_plan_sha256, worker_plan_bytes,
                build_root, allowed_root):
    _need(type(plan) is dict and set(plan) == PLAN_KEYS, "PLAN_SCHEMA")
    _need(plan["schema"] == PLAN_SCHEMA and plan["status"] == "PREPARED_SELECTED_MASK_AUDIT_NOT_RELEASE"
          and plan["execution_authorized"] is True and plan["release_authorized"] is False
          and plan["gpu_allowed"] is False, "PLAN_STATUS")
    _need(_integer(worker_plan_bytes, 1, MAX_METADATA_BYTES)
          and _absolute_path(worker_plan_path) and _sha(worker_plan_sha256), "WORKER_PLAN_PIN")
    _need(ticket["worker_plan_path"] == worker_plan_path
          and ticket["worker_plan_sha256"] == worker_plan_sha256, "WORKER_PLAN_BINDING")
    _need(_sha(plan["selector_plan_sha256"]) and _sha(plan["producer_receipt_sha256"]),
          "SELECTOR_LINEAGE_SHA")
    _need(ticket["selector_plan_sha256"] == plan["selector_plan_sha256"]
          and ticket["producer_receipt_sha256"] == plan["producer_receipt_sha256"],
          "SELECTOR_LINEAGE_BINDING")

    roots = plan["roots"]
    _need(type(roots) is dict and set(roots) == {
        "build_root", "allowed_root", "source_root", "pack_scope_root",
        "tokenizer_root", "repo_root"}, "ROOTS_SCHEMA")
    roots = {key: _absolute_path(value) for key, value in roots.items()}
    build, allowed = _absolute_path(build_root), _absolute_path(allowed_root)
    _need(roots["build_root"] == build and roots["allowed_root"] == allowed
          and _under(allowed, build), "ROOT_BINDING")

    pins = plan["input_pins"]
    _need(type(pins) is dict and set(pins) == INPUT_PIN_KEYS, "INPUT_PINS_SCHEMA")
    _pin(pins["selector_output"], cap=MAX_SELECTOR_BYTES)
    _pin(pins["manifest"], cap=MAX_METADATA_BYTES)
    _pin(pins["tokenizer"], cap=MAX_TOKENIZER_BYTES)
    _pin(pins["pack_records"], cap=MAX_PACK_RECORD_FILE_BYTES)
    _pin(pins["adapter_reference"], cap=MAX_METADATA_BYTES)
    _pin(pins["auditor_reference"], cap=MAX_METADATA_BYTES)
    _pin(pins["adapter_worker"], cap=MAX_METADATA_BYTES)
    _pin(pins["auditor_worker"], cap=MAX_METADATA_BYTES)
    _need(type(pins["arrays"]) is dict and set(pins["arrays"]) == set(ARRAY_NAMES),
          "ARRAY_PINS_SCHEMA")
    for array_pin in pins["arrays"].values():
        _pin(array_pin, cap=1 << 40)
    _need(type(pins["source_files"]) is list and 1 <= len(pins["source_files"]) <= MAX_SELECTED_ROWS,
          "SOURCE_FILE_PINS_SCHEMA")
    for entry in pins["source_files"]:
        _need(type(entry) is dict and set(entry) == {
            "source_relative", "source_id_sha256", "path", "bytes", "sha256", "stat",
            "sha256_semantics"}
            and type(entry["source_relative"]) is str and _sha(entry["source_id_sha256"])
            and entry["sha256_semantics"] == "INHERITED_FROM_SELECTOR_CATALOG_NOT_RECOMPUTED",
            "SOURCE_FILE_PIN_SCHEMA")
        _pin({key: entry[key] for key in ("path", "bytes", "sha256", "stat")}, cap=1 << 40)
    _need(type(pins["production_source_files"]) is list
          and len(pins["production_source_files"]) == len(PRODUCTION_SOURCE_PATHS),
          "PRODUCTION_SOURCE_PIN_COUNT")
    for entry in pins["production_source_files"]:
        _need(type(entry) is dict and set(entry) == {
            "relative_path", "path", "bytes", "sha256", "stat"}
            and type(entry["relative_path"]) is str,
            "PRODUCTION_SOURCE_PIN_SCHEMA")
        _pin({key: entry[key] for key in ("path", "bytes", "sha256", "stat")},
             cap=MAX_PRODUCTION_SOURCE_FILE_BYTES)
    _need(pins["adapter_reference"]["sha256"] == ADAPTER_REFERENCE_SHA256
          and pins["auditor_reference"]["sha256"] == AUDITOR_REFERENCE_SHA256,
          "REFERENCE_SOURCE_SHA")
    _need(pins["adapter_reference"]["path"] == str(allowed / "reference" / "mask_adapter_v7.py")
          and pins["auditor_reference"]["path"] == str(allowed / "reference" / "mask_auditor_v4.py"),
          "REFERENCE_SOURCE_PATH")

    selector_path = _absolute_path(pins["selector_output"]["path"])
    manifest_path = _absolute_path(pins["manifest"]["path"])
    token_path = _absolute_path(pins["tokenizer"]["path"])
    pack_path = _absolute_path(pins["pack_records"]["path"])
    _need(_under(selector_path, build) and not _under(selector_path, allowed),
          "SELECTOR_PATH_ROOT")
    for worker_key in ("adapter_worker", "auditor_worker"):
        worker_path = _absolute_path(pins[worker_key]["path"])
        _need(_under(worker_path, build) and not _under(worker_path, allowed),
              "WORKER_SCRIPT_ROOT")
    _need(manifest_path.parent == roots["pack_scope_root"]
          and pack_path == roots["pack_scope_root"] / "pack_records.jsonl",
          "PACK_SCOPE_ROOT")
    _need(pack_path.parent == manifest_path.parent and token_path.parts[:len(roots["tokenizer_root"].parts)]
          == roots["tokenizer_root"].parts, "TOKENIZER_OR_PACK_ROOT")
    _need(plan["scope_key"] in {stage + "/" + split for stage, split in SCOPE_KEYS},
          "SCOPE_KEY")
    stage, split = plan["scope_key"].split("/")
    _need(pack_scope_matches(roots["pack_scope_root"], stage, split), "PACK_SCOPE_KEY_BINDING")
    _need(ticket["scope_key"] == plan["scope_key"], "TICKET_SCOPE_BINDING")
    return roots, pins


def _validate_manifest(manifest, pins, scope_key):
    _need(type(manifest) is dict and manifest.get("schema_version") == MANIFEST_SCHEMA
          and manifest.get("status") == "PACKED_CANDIDATE_NOT_TRAINING_RELEASE"
          and manifest.get("shift") == "reader_once_S_plus_1"
          and type(manifest.get("padding_id")) is int and manifest["padding_id"] == 0,
          "MANIFEST_SCHEMA_OR_STATUS")
    _need(manifest.get("split") == scope_key.split("/", 1)[1], "MANIFEST_SCOPE")
    seq_len, width, count = manifest.get("seq_len"), manifest.get("stored_width"), manifest.get("num_packs")
    _need(_integer(seq_len, 2) and _integer(width, 3, MAX_PACK_WIDTH)
          and width == seq_len + 1 and _integer(count, 1), "MANIFEST_GEOMETRY")
    _need(_sha(manifest.get("chat_contract_sha256")), "MANIFEST_CHAT_CONTRACT_SHA")
    _need(_sha(manifest.get("tokenizer_sha256"))
          and manifest["tokenizer_sha256"] == pins["tokenizer"]["sha256"],
          "TOKENIZER_HISTORICAL_SHA_MISMATCH")
    files = manifest.get("files")
    _need(type(files) is dict and set(files) == set(ARRAY_NAMES), "MANIFEST_ARRAY_SET")
    sizes = {"tokens": count * width * 4, "targets": count * width * 4,
             "offsets": (count + 1) * 8}
    for name, expected_name in ARRAY_NAMES.items():
        entry, pin = files[name], pins["arrays"][name]
        _need(type(entry) is dict and {"path", "bytes", "sha256"}.issubset(entry)
              and _integer(entry.get("bytes")) and _sha(entry.get("sha256"))
              and entry.get("path") == expected_name
              and pin["path"] == str(_absolute_path(pins["manifest"]["path"]).parent / expected_name)
              and pin["bytes"] == entry.get("bytes") and pin["sha256"] == entry.get("sha256"),
              "ARRAY_MANIFEST_BINDING")
        if name in sizes:
            _need(entry["bytes"] == sizes[name], "ARRAY_GEOMETRY")
    boundary = files["boundaries"]
    _need(type(boundary) is dict and _integer(boundary.get("bytes"), 8)
          and boundary["bytes"] % 4 == 0 and _sha(boundary.get("sha256")),
          "BOUNDARY_ARRAY_GEOMETRY")
    audit = manifest.get("audit_files")
    record_entry = audit.get("pack_records.jsonl") if type(audit) is dict else None
    _need(type(record_entry) is dict and record_entry.get("path", "pack_records.jsonl") == "pack_records.jsonl"
          and _integer(record_entry.get("bytes"), 1, MAX_PACK_RECORD_FILE_BYTES)
          and _sha(record_entry.get("sha256"))
          and pins["pack_records"]["bytes"] == record_entry.get("bytes")
          and pins["pack_records"]["sha256"] == record_entry.get("sha256"),
          "PACK_RECORD_MANIFEST_BINDING")
    per_row_bound = 16 + MAX_SEGMENTS_PER_PACK * 4 + 2 * width * 4
    _need(per_row_bound <= MAX_ARRAY_RANGE_PER_ROW, "ARRAY_RANGE_BOUND")
    return {"seq_len": seq_len, "width": width, "num_packs": count,
            "per_row_array_range_bound": per_row_bound}


def _validate_selected_rows(plan, selector, manifest_meta, roots, pins):
    _need(type(selector) is dict and selector.get("schema") == SELECTOR_SCHEMA
          and selector.get("status") == "PILOT_SELECTION_AND_LOCATORS_ONLY_NOT_RELEASE"
          and selector.get("release_authorized") is False
          and selector.get("formal_training_release") is False
          and selector.get("release_gates") == "NOT_EVALUATED"
          and _integer(selector.get("semantic_labels")) and selector["semantic_labels"] == 0
          and selector.get("source_payloads_read") is False
          and selector.get("pack_contents_read") is False
          and selector.get("tokenizer_or_database_read") is False,
          "SELECTOR_STATUS")
    _need(selector.get("plan_sha256") == plan["selector_plan_sha256"]
          and selector.get("producer_receipt_sha256") == plan["producer_receipt_sha256"],
          "SELECTOR_LINEAGE")
    scopes = selector.get("scopes")
    _need(type(scopes) is list and len(scopes) == len(SCOPE_KEYS), "SELECTOR_SCOPE_COUNT")
    scope_map = {}
    for item, key in zip(scopes, SCOPE_KEYS):
        _need(type(item) is dict and item.get("scope") == key[0] + "/" + key[1]
              and item["scope"] not in scope_map and type(item.get("selected")) is list,
              "SELECTOR_SCOPE_ORDER")
        scope_map[item["scope"]] = item
    observed_total = sum(len(item["selected"]) for item in scopes)
    _need(_integer(selector.get("total_selected"), 0, MAX_SCOPE_ROWS)
          and selector["total_selected"] == observed_total
          and _integer(selector.get("total_selected_cap"), 1, MAX_SCOPE_ROWS)
          and selector["total_selected"] <= selector["total_selected_cap"],
          "SELECTOR_TOTAL_BINDING")
    scope_key = plan["scope_key"]
    selected = scope_map[scope_key]["selected"]
    _need(1 <= len(selected) <= MAX_SCOPE_ROWS, "SELECTOR_SELECTED_COUNT")
    requested = plan["selected_sample_ids"]
    _need(type(requested) is list and 1 <= len(requested) <= MAX_SELECTED_ROWS
          and all(_sha(value) for value in requested)
          and len(requested) == len(set(requested)), "SUBSET_SCHEMA")
    rows_by_id = {}
    ordered_ids = []
    stage, split = scope_key.split("/")
    for row in selected:
        _need(type(row) is dict and set(row) == {
            "sample_id_sha256", "stratum_id", "priority_sha256", "locator"}
            and _sha(row.get("sample_id_sha256")) and _text(row.get("stratum_id"))
            and _sha(row.get("priority_sha256")), "SELECTOR_ROW")
        sid = row["sample_id_sha256"]
        _need(sid not in rows_by_id, "SELECTOR_DUPLICATE_ID")
        rows_by_id[sid] = row
        ordered_ids.append(sid)
        locator = row.get("locator")
        expected_locator_keys = {"source_file_id", "source_id_sha256", "source_relative",
            "source_file_sha256", "source_file_bytes", "stratum_id", "source_byte_offset",
            "source_line_bytes", "pack_index_0based", "sample_index_0based",
            "roster_line_byte_offset", "roster_line_bytes", "scope_ordinal_1based",
            "prompt_digest_sha256"}
        _need(type(locator) is dict and set(locator) == expected_locator_keys,
              "SELECTOR_LOCATOR_SCHEMA")
        relative = locator["source_relative"]
        rel = PurePosixPath(relative) if type(relative) is str else PurePosixPath("/")
        parts = rel.parts
        _need(type(relative) is str and "\\" not in relative and not rel.is_absolute()
              and str(rel) == relative and len(parts) == 5 and parts[0] == "sft"
              and parts[1] == stage and parts[2] == split and ".." not in parts
              and "." not in parts and hashlib.sha256(parts[3].encode()).hexdigest()
                  == locator["source_id_sha256"], "SOURCE_RELATIVE_SCOPE")
        _need(_integer(locator["source_file_id"], 1) and _sha(locator["source_id_sha256"])
              and _sha(locator["source_file_sha256"]) and _integer(locator["source_file_bytes"], 1)
              and locator["stratum_id"] == "source:" + parts[3] + "|" + scope_key
              and row["stratum_id"] == locator["stratum_id"],
              "SELECTOR_SOURCE_IDENTITY")
        _need(_integer(locator["source_byte_offset"])
              and _integer(locator["source_line_bytes"], 1, MAX_SOURCE_LINE_BYTES)
              and locator["source_byte_offset"] <= locator["source_file_bytes"]
              and locator["source_line_bytes"] <= locator["source_file_bytes"] - locator["source_byte_offset"],
              "SOURCE_RANGE_BOUNDS")
        _need(_integer(locator["pack_index_0based"])
              and locator["pack_index_0based"] < manifest_meta["num_packs"]
              and _integer(locator["sample_index_0based"], 0, MAX_SEGMENTS_PER_PACK - 1)
              and _integer(locator["roster_line_byte_offset"])
              and _integer(locator["roster_line_bytes"], 1, MAX_PACK_LINE_BYTES)
              and locator["roster_line_byte_offset"] <= pins["pack_records"]["bytes"]
              and locator["roster_line_bytes"] <= pins["pack_records"]["bytes"] - locator["roster_line_byte_offset"]
              and _integer(locator["scope_ordinal_1based"], 1)
              and _sha(locator["prompt_digest_sha256"]), "PACK_RANGE_OR_LOCATOR")
    requested_set = set(requested)
    expected_subset = [sid for sid in ordered_ids if sid in requested_set]
    _need(requested == expected_subset, "SUBSET_NOT_IMMUTABLE_SELECTOR_ORDER")

    source_pins = pins["source_files"]
    _need(type(source_pins) is list, "SOURCE_FILE_PINS_SCHEMA")
    expected_source = {}
    for entry in source_pins:
        _need(type(entry) is dict and set(entry) == {
            "source_relative", "source_id_sha256", "path", "bytes", "sha256", "stat",
            "sha256_semantics"}, "SOURCE_FILE_PIN_SCHEMA")
        _need(type(entry["source_relative"]) is str and _sha(entry["source_id_sha256"])
              and entry["sha256_semantics"] == "INHERITED_FROM_SELECTOR_CATALOG_NOT_RECOMPUTED",
              "SOURCE_FILE_PIN_FIELDS")
        path = _pin({key: entry[key] for key in ("path", "bytes", "sha256", "stat")},
                    cap=1 << 40)
        relative = entry["source_relative"]
        relpath = PurePosixPath(relative)
        _need(not relpath.is_absolute() and ".." not in relpath.parts and "." not in relpath.parts
              and str(relpath) == relative
              and path == roots["source_root"].joinpath(*relpath.parts)
              and entry["sha256_semantics"] == "INHERITED_FROM_SELECTOR_CATALOG_NOT_RECOMPUTED",
              "SOURCE_FILE_PIN_BINDING")
        expected_source[str(path)] = entry
    _need(len(expected_source) == len(source_pins), "SOURCE_FILE_PIN_DUPLICATE")
    for sid in requested:
        locator = rows_by_id[sid]["locator"]
        source_path = roots["source_root"].joinpath(*PurePosixPath(locator["source_relative"]).parts)
        source = expected_source.get(str(source_path))
        _need(source is not None and source["bytes"] == locator["source_file_bytes"]
              and source["sha256"] == locator["source_file_sha256"]
              and source["source_id_sha256"] == locator["source_id_sha256"],
              "SOURCE_FILE_SELECTOR_BINDING")
    selected_source_paths = {
        str(roots["source_root"].joinpath(*PurePosixPath(rows_by_id[sid]["locator"]["source_relative"]).parts))
        for sid in requested}
    _need(set(expected_source) == selected_source_paths, "SOURCE_FILE_PIN_SET")

    expected_ranges = []
    for sid in requested:
        locator = rows_by_id[sid]["locator"]
        expected_ranges.append({"sample_id_sha256": sid,
            "source_path": str(roots["source_root"].joinpath(*PurePosixPath(locator["source_relative"]).parts)),
            "source_file_sha256_inherited": locator["source_file_sha256"],
            "source_offset": locator["source_byte_offset"],
            "source_length": locator["source_line_bytes"],
            "source_range_sha256_semantics": "FRESH_SHA256_OF_EXACT_PREAD_INCLUDING_NEWLINE",
            "pack_path": pins["pack_records"]["path"],
            "pack_file_sha256_inherited": pins["pack_records"]["sha256"],
            "pack_offset": locator["roster_line_byte_offset"],
            "pack_length": locator["roster_line_bytes"],
            "pack_range_sha256_semantics": "FRESH_SHA256_OF_EXACT_PREAD_INCLUDING_NEWLINE",
            "pack_index": locator["pack_index_0based"],
            "sample_index": locator["sample_index_0based"],
            "array_range_bytes_maximum": manifest_meta["per_row_array_range_bound"]})
    _need(_typed_equal(plan["predeclared_ranges"], expected_ranges),
          "PREDECLARED_RANGE_BINDING")
    _need(sum(item["source_length"] for item in expected_ranges)
          <= MAX_SOURCE_RANGE_TOTAL_BYTES
          and sum(item["pack_length"] for item in expected_ranges)
          <= MAX_ROSTER_RANGE_TOTAL_BYTES, "SELECTED_RANGE_TOTAL_CAP")
    return rows_by_id


def _authorized_inputs(plan):
    pins = plan["input_pins"]
    result = []

    def add(role, pin):
        result.append({"role": role, "path": pin["path"], "bytes": pin["bytes"],
                       "sha256": pin["sha256"], "stat": pin["stat"]})

    add("selector_output", pins["selector_output"])
    add("manifest", pins["manifest"])
    add("tokenizer", pins["tokenizer"])
    add("pack_records_ranges_only", pins["pack_records"])
    for entry in pins["source_files"]:
        add("source_ranges_only", {key: entry[key] for key in ("path", "bytes", "sha256", "stat")})
    for name in ARRAY_NAMES:
        add("array_stat_and_selected_ranges_only", pins["arrays"][name])
    for entry in pins["production_source_files"]:
        add("production_source_pin", {key: entry[key] for key in ("path", "bytes", "sha256", "stat")})
    for role in ("adapter_reference", "auditor_reference", "adapter_worker", "auditor_worker"):
        add(role, pins[role])
    result.sort(key=lambda item: (item["role"], item["path"]))
    paths = [item["path"] for item in result]
    _need(len(paths) == len(set(paths)), "AUTHORIZED_INPUT_DUPLICATE_PATH")
    return result


def _validate_inputs_and_roots(plan, roots, pins, path_evidence, output_path_evidence):
    input_list = _authorized_inputs(plan)
    paths = {item["path"] for item in input_list}
    _need(type(path_evidence) is dict and set(path_evidence) == paths,
          "INPUT_PATH_EVIDENCE_SET")
    ancestor_identities = {}
    for item in input_list:
        evidence = path_evidence[item["path"]]
        _validate_path_evidence(item, evidence)
        for ancestor in evidence["ancestors"]:
            old = ancestor_identities.get(ancestor["path"])
            _need(old is None or _typed_equal(old, ancestor["stat"]),
                  "ANCESTOR_IDENTITY_CONFLICT")
            ancestor_identities[ancestor["path"]] = ancestor["stat"]

    selector_path = _absolute_path(pins["selector_output"]["path"])
    _need(_under(selector_path, roots["build_root"]) and not _under(selector_path, roots["allowed_root"]),
          "SELECTOR_BUILD_SCOPE")
    _need(_under(_absolute_path(pins["manifest"]["path"]), roots["pack_scope_root"])
          and _under(_absolute_path(pins["pack_records"]["path"]), roots["pack_scope_root"]),
          "PACK_BUILD_SCOPE")
    for entry in pins["source_files"]:
        _need(_under(_absolute_path(entry["path"]), roots["source_root"]), "SOURCE_ROOT_ESCAPE")
    for pin in pins["arrays"].values():
        _need(_absolute_path(pin["path"]).parent == roots["pack_scope_root"], "ARRAY_SCOPE_ESCAPE")
    _need(_under(_absolute_path(pins["tokenizer"]["path"]), roots["tokenizer_root"]),
          "TOKENIZER_ROOT_ESCAPE")
    repo_root = roots["repo_root"]
    _need(type(pins["production_source_files"]) is list
          and len(pins["production_source_files"]) == len(PRODUCTION_SOURCE_PATHS),
          "PRODUCTION_SOURCE_PIN_COUNT")
    by_relative = {}
    total_source_bytes = 0
    for entry in pins["production_source_files"]:
        _need(type(entry) is dict and set(entry) == {
            "relative_path", "path", "bytes", "sha256", "stat"}
            and type(entry["relative_path"]) is str
            and entry["relative_path"] in PRODUCTION_SOURCE_PATHS,
            "PRODUCTION_SOURCE_PIN_SCHEMA")
        pin = {key: entry[key] for key in ("path", "bytes", "sha256", "stat")}
        path = _pin(pin, cap=MAX_PRODUCTION_SOURCE_FILE_BYTES)
        _need(path == repo_root.joinpath(*PurePosixPath(entry["relative_path"]).parts),
              "PRODUCTION_SOURCE_PATH_BINDING")
        _need(entry["relative_path"] not in by_relative, "PRODUCTION_SOURCE_DUPLICATE")
        by_relative[entry["relative_path"]] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
        total_source_bytes += entry["bytes"]
    _need(set(by_relative) == PRODUCTION_SOURCE_PATHS
          and total_source_bytes <= MAX_PRODUCTION_SOURCE_BYTES,
          "PRODUCTION_SOURCE_TOTAL")
    _need(_typed_equal(plan["production_source_pins"], by_relative), "PRODUCTION_SOURCE_BINDING")

    for name, expected_sha in (("adapter_reference", ADAPTER_REFERENCE_SHA256),
                               ("auditor_reference", AUDITOR_REFERENCE_SHA256)):
        pin = pins[name]
        _need(_absolute_path(pin["path"]).parent == roots["allowed_root"] / "reference"
              and pin["sha256"] == expected_sha, "REFERENCE_SOURCE_SCOPE")

    output_dir = _absolute_path(plan["output_directory"])
    _need(_under(output_dir, roots["build_root"]) and not _under(output_dir, roots["allowed_root"])
          and output_dir.parent == roots["build_root"], "OUTPUT_SIBLING_SCOPE")
    _need(plan["bundle_output_path"] == str(output_dir / "mask_selection.json")
          and plan["auditor_plan_path"] == str(output_dir / "auditor-plan.json")
          and plan["private_receipt_path"] == str(output_dir / "mask-audit-private-receipt.json"),
          "OUTPUT_NAMES")
    protected_dirs = {roots["pack_scope_root"], roots["tokenizer_root"]}
    protected_dirs.update(_absolute_path(entry["path"]).parent
                          for entry in pins["source_files"])
    _need(all(not _under(output_dir, protected) and not _under(protected, output_dir)
              for protected in protected_dirs), "OUTPUT_INPUT_ALIAS")
    _need(_integer(plan["bundle_output_bytes_maximum"], 1, MAX_V3_SELECTION_BYTES)
          and _integer(plan["auditor_plan_bytes_maximum"], 1, MAX_METADATA_BYTES)
          and _integer(plan["private_receipt_bytes_maximum"], 1, MAX_PRIVATE_RECEIPT_BYTES),
          "OUTPUT_BYTE_CAPS")
    output_ancestors = _validate_output_evidence(output_dir, output_path_evidence,
                                                 roots["build_root"])
    for path, identity in output_ancestors.items():
        old = ancestor_identities.get(path)
        _need(old is None or _typed_equal(old, identity), "OUTPUT_ANCESTOR_IDENTITY_CONFLICT")
    return input_list, total_source_bytes


def _validate_policy_and_budget(ticket, plan, manifest_meta, pins, total_source_bytes,
                                worker_plan_bytes, ticket_bytes):
    policy = plan["read_policy"]
    expected_policy = {
        "source_full_file_reads": 0, "source_full_file_hash_passes": 0,
        "source_range_pread_passes": 2, "roster_full_file_reads": 0,
        "roster_range_pread_passes": 2, "array_full_file_reads": 0,
        "array_full_hash_passes": 0, "array_stat_only": True,
        "array_selected_pack_range_reads": 1, "tokenizer_hash_passes": 1,
        "tokenizer_load_passes": 1, "tokenizer_path_count": 1,
        "sqlite_index_reads": 0, "index_reads": 0, "old_raw_reads": 0,
        "directory_scans": 0, "open_ended_path_scans": 0,
        "selected_range_sha256_semantics": "COMPUTED_FROM_EXACT_PREAD_BYTES",
        "source_file_sha256_semantics": "INHERITED_FROM_SELECTOR_NOT_RECOMPUTED",
        "roster_file_sha256_semantics": "INHERITED_FROM_PACK_MANIFEST_NOT_RECOMPUTED",
        "array_whole_sha256_semantics": "INHERITED_FROM_MANIFEST_NOT_RECOMPUTED",
    }
    _need(type(policy) is dict and set(policy) == READ_POLICY_KEYS
          and _typed_equal(policy, expected_policy), "READ_POLICY")
    _need(all(_integer(policy[key]) for key in READ_POLICY_KEYS
              if key not in {"array_stat_only", "selected_range_sha256_semantics",
                             "source_file_sha256_semantics", "roster_file_sha256_semantics",
                             "array_whole_sha256_semantics"})
          and policy["array_stat_only"] is True, "READ_POLICY_TYPE")
    resources = plan["resource_profile"]
    expected_resources = {
        "adapter_address_space_bytes": 128 << 20,
        "adapter_tree_rss_bytes": 128 << 20,
        "auditor_address_space_bytes": 512 << 20,
        "auditor_tree_rss_bytes": 512 << 20,
        "raw_headroom_bytes_minimum": 17 * BIT_GIB,
        "effective_headroom_bytes_minimum": 32 * BIT_GIB,
        "nice_value": 15, "cuda_visible_devices": "", "torch_allowed": False,
        "gpu_allowed": False,
    }
    _need(type(resources) is dict and set(resources) == RESOURCE_KEYS
          and resources == expected_resources
          and all(_integer(resources[key]) for key in {
              "adapter_address_space_bytes", "adapter_tree_rss_bytes",
              "auditor_address_space_bytes", "auditor_tree_rss_bytes",
              "raw_headroom_bytes_minimum", "effective_headroom_bytes_minimum", "nice_value"})
          and all(type(resources[key]) is bool for key in {"torch_allowed", "gpu_allowed"})
          and type(resources["cuda_visible_devices"]) is str,
          "RESOURCE_PROFILE")
    _need(plan["gpu_allowed"] is False and ticket["gpu_allowed"] is False
          and ticket["release_authorized"] is False and ticket["training_release"] is False,
          "RELEASE_OR_GPU")

    rows = len(plan["selected_sample_ids"])
    source_range_bytes = sum(item["source_length"] for item in plan["predeclared_ranges"])
    roster_range_bytes = sum(item["pack_length"] for item in plan["predeclared_ranges"])
    budget = (pins["selector_output"]["bytes"]
              + (rows + 2) * pins["manifest"]["bytes"]
              + plan["bundle_output_bytes_maximum"]
              + plan["auditor_plan_bytes_maximum"]
              + 2 * source_range_bytes + 2 * roster_range_bytes
              + 2 * pins["tokenizer"]["bytes"]
              + rows * manifest_meta["per_row_array_range_bound"]
              + total_source_bytes
              + pins["adapter_reference"]["bytes"] + pins["auditor_reference"]["bytes"]
              + pins["adapter_worker"]["bytes"] + pins["auditor_worker"]["bytes"]
              + 65_536 + worker_plan_bytes + ticket_bytes)
    _need(budget <= MAX_TOTAL_LOGICAL_READ_BYTES
          and _integer(plan["logical_read_budget_bytes"], budget, MAX_TOTAL_LOGICAL_READ_BYTES)
          and plan["logical_read_budget_bytes"] == budget
          and _integer(ticket["logical_read_budget_bytes"], budget, MAX_TOTAL_LOGICAL_READ_BYTES)
          and ticket["logical_read_budget_bytes"] == budget,
          "TOTAL_LOGICAL_READ_BUDGET")
    _need(_integer(ticket["array_range_bytes_per_row_maximum"], MAX_ARRAY_RANGE_PER_ROW,
                   MAX_ARRAY_RANGE_PER_ROW),
          "ARRAY_RANGE_TICKET_CAP")
    return budget


def _validate_commands(ticket, plan, *, worker_plan_path, worker_plan_sha256,
                       worker_plan_bytes, actual_adapter_argv, actual_auditor_template):
    commands = plan["commands"]
    _need(type(commands) is dict and set(commands) == {"adapter", "auditor_template"}
          and _typed_equal(commands, ticket["commands"]), "COMMAND_SCHEMA_OR_BINDING")
    adapter = commands["adapter"]
    auditor = commands["auditor_template"]
    _need(type(adapter) is list and type(auditor) is list
          and all(_text(x) for x in adapter + auditor), "COMMAND_VALUE")
    validate_expanded_adapter_argv(ticket, plan, worker_plan_path,
        worker_plan_sha256, worker_plan_bytes, actual_adapter_argv)
    _need(auditor == actual_auditor_template, "AUDITOR_ARGV_TEMPLATE_MISMATCH")
    pins = plan["input_pins"]
    expected_auditor = ["/opt/yuformer-cpu-tests/bin/python", pins["auditor_worker"]["path"],
        "--selection", plan["bundle_output_path"], "--repo-root", plan["roots"]["repo_root"],
        "--plan", plan["auditor_plan_path"], "--expected-plan-sha256", AUDITOR_PLAN_SHA_TOKEN,
        "--execute", "--output", plan["private_receipt_path"]]
    _need(auditor == expected_auditor, "AUDITOR_ARGV_BINDING")


def validate_expanded_adapter_argv(ticket, plan, worker_plan_path,
                                   worker_plan_sha256, worker_plan_bytes, actual_argv):
    """Check the SHA/length-expanded argv derived from the hashed template plan."""
    _need(_absolute_path(worker_plan_path) and _sha(worker_plan_sha256)
          and _integer(worker_plan_bytes, 1, MAX_METADATA_BYTES),
          "WORKER_PLAN_ACTUAL_PIN")
    commands = plan.get("commands")
    _need(type(commands) is dict and set(commands) == {"adapter", "auditor_template"}
          and _typed_equal(commands, ticket.get("commands")), "COMMAND_SCHEMA_OR_BINDING")
    template = commands.get("adapter")
    pins = plan.get("input_pins")
    _need(type(template) is list and type(pins) is dict
          and type(pins.get("adapter_worker")) is dict,
          "ADAPTER_ARGV_TEMPLATE_SCHEMA")
    expected_template = ["/usr/bin/python3", pins["adapter_worker"]["path"],
        "--plan", worker_plan_path, "--plan-bytes", ADAPTER_PLAN_BYTES_TOKEN,
        "--plan-sha256", ADAPTER_PLAN_SHA_TOKEN, "--execute", "--release", "false"]
    _need(template == expected_template
          and template.count(ADAPTER_PLAN_SHA_TOKEN) == 1
          and template.count(ADAPTER_PLAN_BYTES_TOKEN) == 1,
          "ADAPTER_ARGV_TEMPLATE_BINDING")
    expanded = [str(worker_plan_bytes) if item == ADAPTER_PLAN_BYTES_TOKEN else
                worker_plan_sha256 if item == ADAPTER_PLAN_SHA_TOKEN else item
                for item in template]
    _need(actual_argv == expanded, "ADAPTER_ARGV_MISMATCH")
    return True


def validate_expanded_auditor_argv(plan, auditor_plan_sha256, actual_argv):
    """Bind the post-adapter auditor invocation after its exact plan bytes exist."""
    _need(_sha(auditor_plan_sha256), "AUDITOR_PLAN_SHA")
    template = plan.get("commands", {}).get("auditor_template")
    _need(type(template) is list and template.count(AUDITOR_PLAN_SHA_TOKEN) == 1,
          "AUDITOR_ARGV_TEMPLATE")
    expected = [auditor_plan_sha256 if arg == AUDITOR_PLAN_SHA_TOKEN else arg for arg in template]
    _need(actual_argv == expected, "AUDITOR_ARGV_MISMATCH")
    return True


def validate_ticket_plan(ticket, plan, selector, manifest, *, worker_plan_path,
                         worker_plan_sha256, worker_plan_bytes, ticket_bytes,
                         build_root, allowed_root,
                         path_evidence, output_path_evidence, actual_adapter_argv,
                         actual_auditor_template):
    """Validate all pre-read authorization and caller-provided identity evidence."""
    _need(type(ticket) is dict and set(ticket) == TICKET_KEYS, "TICKET_SCHEMA")
    _need(_integer(ticket_bytes, 1, MAX_METADATA_BYTES), "TICKET_BYTES")
    _need(ticket["schema"] == TICKET_SCHEMA and _text(ticket["ticket_id"])
          and ticket["authorization_status"] == "AUTHORIZED_SELECTED_MASK_AUDIT"
          and ticket["asset_kind"] == "selected_mask_audit", "TICKET_STATUS")
    roots, pins = _check_plan(ticket, plan, worker_plan_path=worker_plan_path,
        worker_plan_sha256=worker_plan_sha256, worker_plan_bytes=worker_plan_bytes,
        build_root=build_root, allowed_root=allowed_root)
    _need(ticket["selector_path"] == pins["selector_output"]["path"]
          and _integer(ticket["selector_bytes"], 1, MAX_SELECTOR_BYTES)
          and ticket["selector_bytes"] == pins["selector_output"]["bytes"]
          and ticket["selector_sha256"] == pins["selector_output"]["sha256"],
          "TICKET_SELECTOR_BINDING")
    _need(_typed_equal(ticket["selected_sample_ids"], plan["selected_sample_ids"]),
          "TICKET_SUBSET_BINDING")
    manifest_meta = _validate_manifest(manifest, pins, plan["scope_key"])
    _need(plan["selected_sample_ids"] and type(plan["selected_sample_ids"]) is list,
          "PLAN_SUBSET_EMPTY")
    rows_by_id = _validate_selected_rows(plan, selector, manifest_meta, roots, pins)
    inputs, total_source_bytes = _validate_inputs_and_roots(
        plan, roots, pins, path_evidence, output_path_evidence)
    _need(_typed_equal(ticket["authorized_inputs"], inputs), "TICKET_INPUT_ALLOWLIST")
    budget = _validate_policy_and_budget(ticket, plan, manifest_meta, pins,
                                         total_source_bytes, worker_plan_bytes, ticket_bytes)

    output_fields = ("output_directory", "bundle_output_path", "bundle_output_bytes_maximum",
                     "auditor_plan_path", "auditor_plan_bytes_maximum", "private_receipt_path",
                     "private_receipt_bytes_maximum")
    for field in output_fields:
        _need(_typed_equal(ticket[field], plan[field]), "TICKET_OUTPUT_BINDING")
    _need(_typed_equal(ticket["resource_profile"], plan["resource_profile"])
          and _typed_equal(ticket["read_policy"], plan["read_policy"]), "TICKET_POLICY_BINDING")
    _validate_commands(ticket, plan, worker_plan_path=worker_plan_path,
        worker_plan_sha256=worker_plan_sha256, worker_plan_bytes=worker_plan_bytes,
        actual_adapter_argv=actual_adapter_argv,
        actual_auditor_template=actual_auditor_template)
    return {"scope_key": plan["scope_key"], "selected_rows": len(plan["selected_sample_ids"]),
            "authorized_inputs": len(inputs), "source_full_file_bytes_hashed": 0,
            "array_full_file_bytes_hashed": 0, "logical_read_budget_bytes": budget,
            "tokenizer_hash_and_load_bytes": 2 * pins["tokenizer"]["bytes"],
            "array_range_bytes_per_row_maximum": manifest_meta["per_row_array_range_bound"]}


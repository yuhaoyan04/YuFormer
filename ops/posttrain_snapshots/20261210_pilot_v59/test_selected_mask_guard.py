"""Synthetic-only tests for the pure selected-mask authorization validator."""
from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
import tempfile
import unittest
from unittest import mock

import selected_mask_guard as guard
assert Path(guard.__file__).resolve() == Path(__file__).with_name("selected_mask_guard.py").resolve()
assert hashlib.sha256(Path(guard.__file__).read_bytes()).hexdigest() == "721229404a0d8f8fc7ae95f7fe09b18d9101f63c38048f86ba6ec2ff08c55f20"


def sha(raw):
    if type(raw) is str:
        raw = raw.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def identity(size, inode, *, nlink=1):
    return {"device": 1, "inode": inode, "bytes": size, "mode": 0o600,
            "nlink": nlink, "mtime_ns": inode + 1, "ctime_ns": inode + 2}


def directory_identity(inode):
    return identity(4096, inode, nlink=2)


def directory_inode(path):
    return int(sha(path)[:8], 16) + 1


def file_pin(path, size, digest, inode):
    return {"path": path, "bytes": size, "sha256": digest,
            "stat": identity(size, inode)}


def parent_chain(path):
    cursor = PurePosixPath("/")
    result = [str(cursor)]
    for part in PurePosixPath(path).parts[1:-1]:
        cursor = cursor / part
        result.append(str(cursor))
    return result


def make_path_evidence(pin, _inode_base):
    chain = [{"path": path, "directory": True, "symlink": False,
              "stat": directory_identity(directory_inode(path))}
             for path in parent_chain(pin["path"])]
    return {"resolved_path": pin["path"], "regular": True, "symlink": False,
            "stat": dict(pin["stat"]), "ancestors": chain}


def make_case():
    build_root = "/build"
    allowed_root = "/build/source-only"
    source_root = "/data/canonical"
    pack_root = "/data/packs/8k/train"
    tokenizer_root = "/data/tokenizers"
    repo_root = "/repo"
    output_directory = "/build/mask-audit-run"
    worker_plan_path = "/build/mask-audit-worker-plan.json"
    worker_plan_bytes = 8192
    worker_plan_sha256 = sha("worker plan")
    scope_key = "8k/train"
    source_relative = "sft/8k/train/sourceA/records.jsonl"
    source_id_sha = sha("sourceA")
    source_path = source_root + "/" + source_relative
    manifest_path = pack_root + "/manifest.json"
    pack_path = pack_root + "/pack_records.jsonl"
    tokenizer_path = tokenizer_root + "/tokenizer.json"
    tokenizer_sha = sha("tokenizer")
    source_sha = sha("source file inherited")
    pack_sha = sha("pack records inherited")
    selector_sha = sha("selector output")
    manifest_sha = sha("manifest")
    input_pins = {
        "selector_output": file_pin("/build/selector-output.json", 512, selector_sha, 10),
        "manifest": file_pin(manifest_path, 512, manifest_sha, 11),
        "tokenizer": file_pin(tokenizer_path, 4096, tokenizer_sha, 12),
        "pack_records": file_pin(pack_path, 200, pack_sha, 13),
        "source_files": [{"source_relative": source_relative,
            "source_id_sha256": source_id_sha, "path": source_path, "bytes": 256,
            "sha256": source_sha, "stat": identity(256, 14),
            "sha256_semantics": "INHERITED_FROM_SELECTOR_CATALOG_NOT_RECOMPUTED"}],
        "arrays": {},
        "production_source_files": [],
        "adapter_reference": file_pin(allowed_root + "/reference/mask_adapter_v6.py",
            4096, guard.ADAPTER_REFERENCE_SHA256, 15),
        "auditor_reference": file_pin(allowed_root + "/reference/mask_auditor_v3.py",
            8192, guard.AUDITOR_REFERENCE_SHA256, 16),
        "adapter_worker": file_pin(build_root + "/mask_adapter_worker.py", 2048, sha("adapter worker"), 17),
        "auditor_worker": file_pin(build_root + "/mask_auditor_worker.py", 2048, sha("auditor worker"), 18),
    }
    array_bytes = {"tokens": 72, "targets": 72, "boundaries": 24, "offsets": 24}
    for index, (name, filename) in enumerate(guard.ARRAY_NAMES.items(), 20):
        input_pins["arrays"][name] = file_pin(pack_root + "/" + filename,
            array_bytes[name], sha("array-" + name), index)
    production_source_pins = {}
    for index, relative in enumerate(sorted(guard.PRODUCTION_SOURCE_PATHS), 40):
        source_digest = sha("production-" + relative)
        source_path_pin = repo_root + "/" + relative
        input_pins["production_source_files"].append({"relative_path": relative,
            "path": source_path_pin, "bytes": 100, "sha256": source_digest,
            "stat": identity(100, index)})
        production_source_pins[relative] = {"bytes": 100, "sha256": source_digest}

    ids = sorted((sha("sample-1"), sha("sample-2"), sha("sample-3")))
    selected_rows = []
    for index, sample_id in enumerate(ids):
        selected_rows.append({"sample_id_sha256": sample_id,
            "stratum_id": "source:sourceA|8k/train", "priority_sha256": sha("priority-" + str(index)),
            "locator": {"source_file_id": 1, "source_id_sha256": source_id_sha,
                "source_relative": source_relative, "source_file_sha256": source_sha,
                "source_file_bytes": 256, "stratum_id": "source:sourceA|8k/train",
                "source_byte_offset": index * 16, "source_line_bytes": 16,
                "pack_index_0based": 0 if index < 2 else 1,
                "sample_index_0based": index, "roster_line_byte_offset": index * 40,
                "roster_line_bytes": 40, "scope_ordinal_1based": index + 1,
                "prompt_digest_sha256": sha("prompt-" + str(index))}})
    selector_scopes = []
    for stage, split in guard.SCOPE_KEYS:
        selector_scopes.append({"scope": stage + "/" + split,
            "selected": selected_rows if (stage, split) == ("8k", "train") else []})
    selector = {"schema": guard.SELECTOR_SCHEMA,
        "status": "PILOT_SELECTION_AND_LOCATORS_ONLY_NOT_RELEASE",
        "plan_sha256": sha("selector plan"), "producer_receipt_sha256": sha("producer receipt"),
        "total_selected": 3, "total_selected_cap": 256, "semantic_labels": 0,
        "release_authorized": False, "formal_training_release": False,
        "release_gates": "NOT_EVALUATED", "source_payloads_read": False,
        "pack_contents_read": False, "tokenizer_or_database_read": False,
        "scopes": selector_scopes}

    files = {}
    for name, filename in guard.ARRAY_NAMES.items():
        files[name] = {"path": filename, "bytes": array_bytes[name],
                       "sha256": input_pins["arrays"][name]["sha256"]}
    manifest = {"schema_version": guard.MANIFEST_SCHEMA,
        "status": "PACKED_CANDIDATE_NOT_TRAINING_RELEASE",
        "shift": "reader_once_S_plus_1", "padding_id": 0,
        "seq_len": 8, "stored_width": 9, "num_packs": 2,
        "split": "train", "chat_contract_sha256": sha("chat contract"),
        "tokenizer_sha256": tokenizer_sha, "files": files,
        "audit_files": {"pack_records.jsonl": {"path": "pack_records.jsonl",
            "bytes": 200, "sha256": pack_sha}}}

    requested = ids[:2]
    ranges = []
    for sid in requested:
        row = next(item for item in selected_rows if item["sample_id_sha256"] == sid)
        locator = row["locator"]
        ranges.append({"sample_id_sha256": sid, "source_path": source_path,
            "source_file_sha256_inherited": source_sha,
            "source_offset": locator["source_byte_offset"], "source_length": 16,
            "source_range_sha256_semantics": "FRESH_SHA256_OF_EXACT_PREAD_INCLUDING_NEWLINE",
            "pack_path": pack_path, "pack_file_sha256_inherited": pack_sha,
            "pack_offset": locator["roster_line_byte_offset"], "pack_length": 40,
            "pack_range_sha256_semantics": "FRESH_SHA256_OF_EXACT_PREAD_INCLUDING_NEWLINE",
            "pack_index": locator["pack_index_0based"],
            "sample_index": locator["sample_index_0based"],
            "array_range_bytes_maximum": 16 + guard.MAX_SEGMENTS_PER_PACK * 4 + 2 * 9 * 4})
    roots = {"build_root": build_root, "allowed_root": allowed_root,
        "source_root": source_root, "pack_scope_root": pack_root,
        "tokenizer_root": tokenizer_root, "repo_root": repo_root}
    resource_profile = {"adapter_address_space_bytes": 128 << 20,
        "adapter_tree_rss_bytes": 128 << 20, "auditor_address_space_bytes": 512 << 20,
        "auditor_tree_rss_bytes": 512 << 20, "raw_headroom_bytes_minimum": 17 << 30,
        "effective_headroom_bytes_minimum": 32 << 30, "nice_value": 15,
        "cuda_visible_devices": "", "torch_allowed": False, "gpu_allowed": False}
    read_policy = {"source_full_file_reads": 0, "source_full_file_hash_passes": 0,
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
        "array_whole_sha256_semantics": "INHERITED_FROM_MANIFEST_NOT_RECOMPUTED"}
    plan = {"schema": guard.PLAN_SCHEMA,
        "status": "PREPARED_SELECTED_MASK_AUDIT_NOT_RELEASE",
        "execution_authorized": True, "release_authorized": False, "gpu_allowed": False,
        "selector_plan_sha256": selector["plan_sha256"],
        "producer_receipt_sha256": selector["producer_receipt_sha256"],
        "scope_key": "8k/train", "selected_sample_ids": requested,
        "roots": roots, "input_pins": input_pins, "predeclared_ranges": ranges,
        "production_source_pins": production_source_pins,
        "resource_profile": resource_profile, "read_policy": read_policy,
        "logical_read_budget_bytes": 0,
        "output_directory": output_directory,
        "bundle_output_path": output_directory + "/mask_selection.json",
        "bundle_output_bytes_maximum": guard.MAX_V3_SELECTION_BYTES,
        "auditor_plan_path": output_directory + "/auditor-plan.json",
        "auditor_plan_bytes_maximum": guard.MAX_METADATA_BYTES,
        "private_receipt_path": output_directory + "/mask-audit-private-receipt.json",
        "private_receipt_bytes_maximum": guard.MAX_PRIVATE_RECEIPT_BYTES}
    manifest_meta = guard._validate_manifest(manifest, input_pins, "8k/train")
    range_bytes = sum(x["source_length"] for x in ranges)
    roster_bytes = sum(x["pack_length"] for x in ranges)
    total_source_bytes = sum(x["bytes"] for x in input_pins["production_source_files"])
    budget = (input_pins["selector_output"]["bytes"] + (len(requested) + 2) * input_pins["manifest"]["bytes"]
        + plan["bundle_output_bytes_maximum"] + plan["auditor_plan_bytes_maximum"]
        + 2 * range_bytes + 2 * roster_bytes + 2 * input_pins["tokenizer"]["bytes"]
        + len(requested) * manifest_meta["per_row_array_range_bound"] + total_source_bytes
        + input_pins["adapter_reference"]["bytes"] + input_pins["auditor_reference"]["bytes"]
        + input_pins["adapter_worker"]["bytes"] + input_pins["auditor_worker"]["bytes"]
        + 65_536 + worker_plan_bytes + 4096)
    plan["logical_read_budget_bytes"] = budget
    adapter_argv = ["/usr/bin/python3", input_pins["adapter_worker"]["path"],
        "--plan", worker_plan_path, "--plan-bytes", str(worker_plan_bytes),
        "--plan-sha256", worker_plan_sha256, "--execute", "--release", "false"]
    auditor_template = ["/usr/bin/python3", input_pins["auditor_worker"]["path"],
        "--selection", plan["bundle_output_path"], "--repo-root", repo_root,
        "--plan", plan["auditor_plan_path"], "--expected-plan-sha256",
        guard.AUDITOR_PLAN_SHA_TOKEN, "--execute", "--output", plan["private_receipt_path"]]
    plan["commands"] = {"adapter": adapter_argv, "auditor_template": auditor_template}
    auth_inputs = guard._authorized_inputs(plan)
    ticket = {"schema": guard.TICKET_SCHEMA, "ticket_id": "synthetic-ticket",
        "authorization_status": "AUTHORIZED_SELECTED_MASK_AUDIT",
        "asset_kind": "selected_mask_audit", "worker_plan_path": worker_plan_path,
        "worker_plan_sha256": worker_plan_sha256,
        "selector_path": input_pins["selector_output"]["path"],
        "selector_bytes": input_pins["selector_output"]["bytes"],
        "selector_sha256": input_pins["selector_output"]["sha256"],
        "selector_plan_sha256": plan["selector_plan_sha256"],
        "producer_receipt_sha256": plan["producer_receipt_sha256"],
        "scope_key": plan["scope_key"], "selected_sample_ids": list(requested),
        "authorized_inputs": auth_inputs, "logical_read_budget_bytes": budget,
        "array_range_bytes_per_row_maximum": guard.MAX_ARRAY_RANGE_PER_ROW,
        "read_policy": read_policy, "resource_profile": resource_profile,
        "commands": plan["commands"], "output_directory": plan["output_directory"],
        "bundle_output_path": plan["bundle_output_path"],
        "bundle_output_bytes_maximum": plan["bundle_output_bytes_maximum"],
        "auditor_plan_path": plan["auditor_plan_path"],
        "auditor_plan_bytes_maximum": plan["auditor_plan_bytes_maximum"],
        "private_receipt_path": plan["private_receipt_path"],
        "private_receipt_bytes_maximum": plan["private_receipt_bytes_maximum"],
        "release_authorized": False, "training_release": False, "gpu_allowed": False}
    path_evidence = {item["path"]: make_path_evidence(item, 1000 + index * 20)
                     for index, item in enumerate(auth_inputs)}
    output_evidence = {"directory_exists": False, "directory_path": output_directory,
        "parent_resolved": build_root,
        "parent_chain": [{"path": path, "directory": True, "symlink": False,
                          "stat": directory_identity(directory_inode(path))}
                         for path in parent_chain(output_directory)]}
    return {"ticket": ticket, "plan": plan, "selector": selector, "manifest": manifest,
        "worker_plan_path": worker_plan_path, "worker_plan_sha256": worker_plan_sha256,
        "worker_plan_bytes": worker_plan_bytes, "build_root": build_root,
        "ticket_bytes": 4096,
        "allowed_root": allowed_root, "path_evidence": path_evidence,
        "output_path_evidence": output_evidence,
        "adapter_argv": adapter_argv, "auditor_template": auditor_template}


class SelectedMaskGuardTests(unittest.TestCase):
    def validate(self, case):
        return guard.validate_ticket_plan(case["ticket"], case["plan"], case["selector"],
            case["manifest"], worker_plan_path=case["worker_plan_path"],
            worker_plan_sha256=case["worker_plan_sha256"],
            worker_plan_bytes=case["worker_plan_bytes"], ticket_bytes=case["ticket_bytes"],
            build_root=case["build_root"],
            allowed_root=case["allowed_root"], path_evidence=case["path_evidence"],
            output_path_evidence=case["output_path_evidence"],
            actual_adapter_argv=case["adapter_argv"],
            actual_auditor_template=case["auditor_template"])

    def test_valid_explicit_subset_and_resource_contract(self):
        case = make_case()
        with mock.patch("builtins.open", side_effect=AssertionError("validator opened a file")):
            result = self.validate(case)
        self.assertEqual(result["selected_rows"], 2)
        self.assertEqual(result["source_full_file_bytes_hashed"], 0)
        self.assertEqual(result["array_full_file_bytes_hashed"], 0)
        self.assertLessEqual(result["array_range_bytes_per_row_maximum"], 512_000)
        self.assertLessEqual(result["logical_read_budget_bytes"], 1536 << 20)

    def test_strict_json_rejects_duplicate_nonfinite_and_overflow(self):
        self.assertEqual(guard.strict_json_object(b'{"valid":1}'), {"valid": 1})
        with self.assertRaises(guard.MaskGuardError) as caught:
            guard.strict_json_object('{"valid":1}')
        self.assertEqual(caught.exception.code, "JSON_INPUT_TYPE")
        for raw, code in ((b'{"x":1,"x":2}', "JSON_DUPLICATE_KEY"),
                          (b'{"x":NaN}', "JSON_NONFINITE"),
                          (b'{"x":Infinity}', "JSON_NONFINITE"),
                          (b'{"x":1e999}', "JSON_NONFINITE"),
                          (b'[]', "JSON_OBJECT_REQUIRED")):
            with self.subTest(raw=raw):
                with self.assertRaises(guard.MaskGuardError) as caught:
                    guard.strict_json_object(raw)
                self.assertEqual(caught.exception.code, code)

    def test_subset_must_be_predeclared_before_any_read(self):
        case = make_case()
        case["plan"]["selected_sample_ids"][0] = sha("not in selector")
        case["ticket"]["selected_sample_ids"] = list(case["plan"]["selected_sample_ids"])
        with mock.patch("builtins.open", side_effect=AssertionError("pre-read occurred")):
            with self.assertRaises(guard.MaskGuardError) as caught:
                self.validate(case)
        self.assertEqual(caught.exception.code, "SUBSET_NOT_IMMUTABLE_SELECTOR_ORDER")

    def test_tokenizer_must_match_manifest_and_only_one_path_is_allowed(self):
        case = make_case()
        case["plan"]["input_pins"]["tokenizer"]["sha256"] = sha("different tokenizer")
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "TOKENIZER_HISTORICAL_SHA_MISMATCH")

    def test_metadata_caps_and_total_read_cap_are_strict(self):
        case = make_case()
        case["plan"]["input_pins"]["manifest"]["bytes"] = (1 << 20) + 1
        case["plan"]["input_pins"]["manifest"]["stat"]["bytes"] = (1 << 20) + 1
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "PIN_VALUE")

        case = make_case()
        case["plan"]["logical_read_budget_bytes"] = (1536 << 20) + 1
        case["ticket"]["logical_read_budget_bytes"] = (1536 << 20) + 1
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "TOTAL_LOGICAL_READ_BUDGET")

    def test_array_whole_hash_and_oversized_selected_range_reject(self):
        case = make_case()
        case["plan"]["read_policy"]["array_full_hash_passes"] = 1
        case["ticket"]["read_policy"] = dict(case["plan"]["read_policy"])
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "READ_POLICY")

        case = make_case()
        case["plan"]["predeclared_ranges"][0]["array_range_bytes_maximum"] = 512_001
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "PREDECLARED_RANGE_BINDING")

    def test_symlink_ancestor_unsafe_path_and_stale_stat_reject(self):
        case = make_case()
        path = next(iter(case["path_evidence"]))
        case["path_evidence"][path]["ancestors"][0]["symlink"] = True
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "PATH_EVIDENCE_ANCESTOR")

        case = make_case()
        case["plan"]["input_pins"]["source_files"][0]["source_relative"] = "sft/8k/train/../escape/file.jsonl"
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "SOURCE_FILE_PIN_BINDING")

        case = make_case()
        path = next(iter(case["path_evidence"]))
        case["path_evidence"][path]["stat"]["inode"] += 1
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "PATH_EVIDENCE_FILE_IDENTITY")

    def test_exact_argv_output_and_release_invariants(self):
        case = make_case()
        case["adapter_argv"] = list(case["adapter_argv"])
        case["adapter_argv"].append("--unexpected")
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "ADAPTER_ARGV_MISMATCH")

        case = make_case()
        case["plan"]["output_directory"] = "/build/source-only/run"
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "OUTPUT_SIBLING_SCOPE")

        case = make_case()
        case["ticket"]["training_release"] = True
        with self.assertRaises(guard.MaskGuardError) as caught:
            self.validate(case)
        self.assertEqual(caught.exception.code, "RELEASE_OR_GPU")

    def test_auditor_argv_expansion_is_exact(self):
        case = make_case()
        auditor_plan_sha = sha("auditor plan")
        actual = [auditor_plan_sha if value == guard.AUDITOR_PLAN_SHA_TOKEN else value
                  for value in case["auditor_template"]]
        self.assertTrue(guard.validate_expanded_auditor_argv(
            case["plan"], auditor_plan_sha, actual))
        actual[-1] = "/other/output.json"
        with self.assertRaises(guard.MaskGuardError) as caught:
            guard.validate_expanded_auditor_argv(case["plan"], auditor_plan_sha, actual)
        self.assertEqual(caught.exception.code, "AUDITOR_ARGV_MISMATCH")


if __name__ == "__main__":
    unittest.main()

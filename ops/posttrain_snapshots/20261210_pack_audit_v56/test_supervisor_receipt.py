"""Synthetic supervisor contract fixtures; never opens production pack assets."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import stat
import tempfile
import unittest
from unittest import mock
from pathlib import Path

SOURCE = Path(__file__).with_name("run_pack_audit_supervisor.py")
spec = importlib.util.spec_from_file_location("pack_audit_supervisor_fixture", SOURCE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def h(byte: int) -> str:
    return hashlib.sha256(bytes([byte])).hexdigest()


def fixture(tmp: Path):
    out = tmp / "worker-output"
    out.mkdir()
    (out / "sample_ids.audit.sqlite").write_bytes(b"tiny index fixture")
    plan_scopes = []
    manifests = []
    rows = []
    file_inputs = []
    observed_stats = {}
    def worker_stat(size: int, inode: int):
        return {"device": 1, "inode": inode, "bytes": size, "mode": 0o600,
                "nlink": 1, "mtime_ns": 0, "ctime_ns": 0}
    def supervisor_stat(size: int, inode: int):
        return [1, inode, size, stat.S_IFREG | 0o600, 1, 0, 0]
    total_records = total_packs = 0
    for i, scope in enumerate(mod.EXPECTED_SCOPES):
        # Reuse exact production totals while keeping all payloads synthetic.
        record_count = [1545056, 4810, 4811, 52580, 641, 644][i]
        pack_count = [270000, 2000, 2000, 9000, 332, 332][i]
        if i == 0:
            pack_count = 270000
        total_records += record_count
        total_packs += pack_count
        directory = f"/synthetic/{i}"
        plan_scopes.append({"scope": scope, "directory": directory,
                            "manifest_path": f"{directory}/manifest.json"})
        file_entries = {}
        for j, kind in enumerate(("tokens", "targets", "offsets", "boundaries")):
            file_entries[kind] = {"path": f"{kind}.bin", "bytes": 100 + j,
                                  "sha256": h(i * 10 + j + 1)}
            full_path = f"{directory}/{kind}.bin"
            observed_stats[full_path] = supervisor_stat(100 + j, 1000 + i * 10 + j)
            file_inputs.append({"path": f"{directory}/{kind}.bin",
                "bytes": 100 + j, "sha256": h(i * 10 + j + 1), "passes": 1,
                "stat_before_after": worker_stat(100 + j, 1000 + i * 10 + j)})
        audit = {
            "pack_records.jsonl": {"bytes": 17,
                                    "sha256": h(i + 80)},
            "overlength.jsonl": {"bytes": 0,
                                  "sha256": hashlib.sha256(b"").hexdigest()},
            "assistant_target_mix_windows.jsonl": {
                                    "bytes": 19, "sha256": h(i + 90)},
            "sample_ids.sqlite": {"bytes": 4096,
                                  "sha256": h(i + 100)},
        }
        file_inputs.extend([
            {"path": f"{directory}/pack_records.jsonl", "bytes": 17,
             "sha256": h(i + 80), "passes": 1,
             "stat_before_after": worker_stat(17, 2000 + i)},
            {"path": f"{directory}/assistant_target_mix_windows.jsonl", "bytes": 19,
             "sha256": h(i + 90), "passes": 1, "kind": "assistant_target_mix_windows",
             "stat_before_after": worker_stat(19, 3000 + i)},
        ])
        observed_stats[f"{directory}/pack_records.jsonl"] = supervisor_stat(17, 2000 + i)
        observed_stats[f"{directory}/assistant_target_mix_windows.jsonl"] = supervisor_stat(19, 3000 + i)
        observed_stats[f"{directory}/overlength.jsonl"] = supervisor_stat(0, 4000 + i)
        observed_stats[f"/synthetic/{i}/manifest.json"] = supervisor_stat(23, 5000 + i)
        counts = {"assistant_targets": record_count, "real_tokens": record_count,
                  "real_packs": pack_count, "padding_packs": 0, "records": record_count}
        manifest_counts = {**counts, "overlength_records": 0}
        manifest = {"counts": manifest_counts, "num_packs": pack_count,
                    "files": file_entries, "audit_files": audit,
                    "source_mix_windows": 1,
                    "source_assistant_targets": {"fixture": record_count}}
        manifest_sha = h(i + 120)
        manifests.append({"scope": scope, "manifest": manifest,
                          "manifest_sha256": manifest_sha,
                          "manifest_stat": supervisor_stat(23, 5000 + i)})
        rows.append({"scope": scope, "manifest_sha256": manifest_sha,
            "manifest_evidence": {"sha256": manifest_sha, "bytes": 23,
                "path": f"/synthetic/{i}/manifest.json",
                "stat_before_after": worker_stat(23, 5000 + i)},
            "overlength_evidence": {"bytes": 0, "sha256": hashlib.sha256(b"").hexdigest(),
                "path": f"{directory}/overlength.jsonl",
                "stat_before_after": worker_stat(0, 4000 + i)},
            "counts": counts, "num_packs": pack_count, "array_hashes_verified": True,
            "pack_records": {"sample_ids": record_count, "pack_rows": pack_count},
            "mix_accounting": {"window_count": 1,
                                "source_assistant_targets": {"fixture": record_count}},
            "manifest_source_asset_binding": False, "manifest_training_use_binding": False})
    assert total_records == mod.EXPECTED_RECORDS
    assert total_packs == mod.EXPECTED_PACKS
    receipt = {"schema_version": "yuformer-v5-streaming-pack-audit-v1",
        "status": "PASS_FULL_PACK_ACCOUNTING_NOT_TRAINING_RELEASE",
        "formal_training_release": False, "release_gates_issued": False,
        "plan_sha256": "a" * 64, "logical_input_bytes_read": mod.EXPECTED_LOGICAL_INPUT_BYTES,
        "claims": {"training_release_authorized": False, "license_rights_cleared": False,
            "manifest_source_asset_binding": False, "manifest_training_use_binding": False,
            "semantic_answer_correctness_verified": False},
        "scopes": rows, "totals": {"records": total_records, "real_packs": total_packs,
            "padding_packs": 0, "assistant_targets": total_records, "real_tokens": total_records},
        "input_file_receipts": file_inputs,
        "new_id_only_index": {"path": str(out / "sample_ids.audit.sqlite"),
            "bytes": 18, "sha256_read_after_publish": hashlib.sha256(b"tiny index fixture").hexdigest(),
            "sha256_pass_bytes": 18, "logical_index_hash_read_bytes": 18,
            "quick_check": "ok", "sample_ids.sqlite_opened": False,
            "old_sqlite_content_reads": 0}}
    worker_plan = {"scopes": plan_scopes}
    return out, worker_plan, manifests, receipt, observed_stats


class ReceiptValidationTests(unittest.TestCase):
    def validate_case(self, mutate=None):
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            out, plan, manifests, receipt, observed_stats = fixture(tmp)
            if mutate:
                mutate(receipt)
            (out / "pack_audit_receipt.json").write_text(
                json.dumps(receipt, sort_keys=True), encoding="utf-8")
            return mod.validate_worker_receipt(out, plan, "a" * 64, manifests,
                                               mod.EXPECTED_LOGICAL_INPUT_BYTES,
                                               observed_stats)

    def test_six_scope_positive_receipt(self):
        result = self.validate_case()
        self.assertEqual(result["scope_count"], 6)
        self.assertEqual(result["record_count"], mod.EXPECTED_RECORDS)
        self.assertFalse(result["formal_training_release"])

    def test_actual_manifest_aux_shape_normalizes_without_path(self):
        manifest = {"audit_files": {name: {"bytes": 0,
            "sha256": hashlib.sha256(b"").hexdigest()} for name in mod._AUX_FILENAMES}}
        normalized = mod.normalize_manifest_aux(manifest)
        self.assertEqual(set(normalized["audit_files"]), set(mod._AUX_FILENAMES))
        self.assertEqual(normalized["audit_files"]["pack_records.jsonl"]["path"],
                         "pack_records.jsonl")
        self.assertNotIn("path", manifest["audit_files"]["pack_records.jsonl"])

    def test_aux_path_if_present_must_be_exact_canonical_name(self):
        manifest = {"audit_files": {name: {"bytes": 0,
            "sha256": hashlib.sha256(b"").hexdigest()} for name in mod._AUX_FILENAMES}}
        manifest["audit_files"]["pack_records.jsonl"]["path"] = "../pack_records.jsonl"
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_MANIFEST_AUX_PATH"):
            mod.normalize_manifest_aux(manifest)

    def test_rejects_release_flag(self):
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_RELEASE_ASSERTION"):
            self.validate_case(lambda r: r.update(formal_training_release=True))

    def test_rejects_scope_count_tamper(self):
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_SCOPE_COUNT"):
            self.validate_case(lambda r: r["scopes"].pop())

    def test_rejects_scope_total_tamper(self):
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_TOTALS"):
            self.validate_case(lambda r: r["totals"].update(records=mod.EXPECTED_RECORDS - 1))

    def test_rejects_input_digest_tamper(self):
        def change(r):
            r["input_file_receipts"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_ARRAY_HASH_BINDING"):
            self.validate_case(change)

    def test_rejects_missing_worker_counter(self):
        def change(r):
            r["scopes"][0]["counts"].pop("records")
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_SCOPE_COUNTS"):
            self.validate_case(change)

    def test_rejects_unexpected_manifest_counter_in_worker_row(self):
        def change(r):
            r["scopes"][0]["counts"]["overlength_records"] = 0
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_SCOPE_COUNTS"):
            self.validate_case(change)

    def test_requires_manifest_overlength_count_zero(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            out, plan, manifests, receipt, observed_stats = fixture(tmp)
            manifests[0]["manifest"]["counts"]["overlength_records"] = 1
            (out / "pack_audit_receipt.json").write_text(
                json.dumps(receipt, sort_keys=True), encoding="utf-8")
            with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_SCOPE_COUNTS"):
                mod.validate_worker_receipt(out, plan, "a" * 64, manifests,
                    mod.EXPECTED_LOGICAL_INPUT_BYTES, observed_stats)

    def test_requires_independently_empty_overlength_evidence(self):
        def change(r):
            r["scopes"][0]["overlength_evidence"]["bytes"] = 1
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_OVERLENGTH_BINDING"):
            self.validate_case(change)

    def test_scope_counters_allow_missing_zero(self):
        mod.validate_scope_counts({"records": 2, "real_packs": 1,
            "assistant_targets": 1, "real_tokens": 3},
            {"records": 2, "real_packs": 1, "padding_packs": 0,
             "assistant_targets": 1, "real_tokens": 3, "overlength_records": 0})

    def test_scope_counters_allow_explicit_zero(self):
        mod.validate_scope_counts({"records": 2, "real_packs": 1,
            "padding_packs": 0, "assistant_targets": 1, "real_tokens": 3},
            {"records": 2, "real_packs": 1, "padding_packs": 0,
             "assistant_targets": 1, "real_tokens": 3, "overlength_records": 0})

    def test_scope_counters_reject_missing_nonzero(self):
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_SCOPE_COUNTS"):
            mod.validate_scope_counts({"records": 2, "real_packs": 1,
                "assistant_targets": 1, "real_tokens": 3},
                {"records": 2, "real_packs": 1, "padding_packs": 1,
                 "assistant_targets": 1, "real_tokens": 3})

    def test_scope_counters_reject_unknown_counter(self):
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_SCOPE_COUNTS"):
            mod.validate_scope_counts({"records": 2, "overlength_records": 0},
                {"records": 2, "real_packs": 1, "padding_packs": 1,
                 "assistant_targets": 1, "real_tokens": 3})

    def test_rejects_unbound_index_read(self):
        def change(r):
            r["new_id_only_index"]["old_sqlite_content_reads"] = 1
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_INDEX_RECEIPT"):
            self.validate_case(change)

    def test_rejects_open_license_or_training_claim(self):
        def change(r):
            r["claims"]["license_rights_cleared"] = True
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_CLAIMS"):
            self.validate_case(change)

    def test_rejects_quick_check_failure(self):
        def change(r):
            r["new_id_only_index"]["quick_check"] = "not-ok"
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_WORKER_INDEX_RECEIPT"):
            self.validate_case(change)


class ControllerPlanContractTests(unittest.TestCase):
    def plan(self):
        return {"schema_version": 1, "gpu_allowed": False,
            "formal_training_release": False, "execution_authorized": False,
            "status": mod.PREPARED, "worker_path": str(mod.WORKER),
            "supervisor_path": str(SOURCE.resolve()), "supervisor_sha256": "b" * 64,
            "worker_sha256": mod.WORKER_SHA256,
            "fixtures_path": str(mod.FIXTURES), "fixtures_sha256": mod.FIXTURES_SHA256,
            "supervisor_fixtures_path": str(mod.SUPERVISOR_FIXTURES),
            "supervisor_fixtures_sha256": mod.SUPERVISOR_FIXTURES_SHA256,
            "worker_plan_path": str(mod.WORKER_TEMPLATE),
            "worker_plan_sha256": mod.WORKER_TEMPLATE_SHA256,
            "worker_plan_template_path": str(mod.WORKER_TEMPLATE),
            "worker_plan_template_sha256": mod.WORKER_TEMPLATE_SHA256,
            "observer_path": str(mod.OBSERVER), "observer_sha256": mod.OBSERVER_SHA256,
            "guard_path": str(mod.GUARD), "guard_sha256": mod.GUARD_SHA256,
            "guard_config_path": str(mod.GUARD_CONFIG),
            "guard_config_sha256": mod.GUARD_CONFIG_SHA256,
            "limits": {"raw_headroom_min_bytes": 17 << 30,
                "effective_headroom_min_bytes": 32 << 30,
                "parent_soft_as_bytes": 128 << 20,
                "worker_hard_as_bytes": 512 << 20,
                "tree_rss_cap_bytes": 512 << 20, "nice_minimum": 15,
                "timeout_seconds": 7200, "omp_threads": 1, "blas_threads": 1,
                "cuda_visible_devices": "", "minimum_disk_free_bytes": 3 << 30,
                "expected_logical_input_bytes": mod.EXPECTED_LOGICAL_INPUT_BYTES,
                "max_total_input_bytes": mod.MAX_LOGICAL_INPUT_BYTES,
                "array_input_bytes": mod.ARRAY_INPUT_BYTES,
                "max_index_bytes": mod.MAX_INDEX_BYTES,
                "max_total_output_bytes": mod.MAX_OUTPUT_BYTES,
                "old_sqlite_content_reads": 0, "source_payload_reads": 0,
                "index_quick_check_passes": 1, "index_hash_passes": 1}}

    def test_prepared_plan_is_metadata_only_contract(self):
        mod.validate_controller_plan(self.plan(), "a" * 64, preflight=True)

    def test_prepared_plan_rejects_authorization_flip(self):
        plan = self.plan()
        plan["execution_authorized"] = True
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_CONTROL_AUTH_FLAG"):
            mod.validate_controller_plan(plan, "a" * 64, preflight=True)

    def test_prepared_plan_rejects_weak_headroom(self):
        plan = self.plan()
        plan["limits"]["raw_headroom_min_bytes"] = 16 << 30
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_CONTROL_HEADROOM"):
            mod.validate_controller_plan(plan, "a" * 64, preflight=True)


class RootTicketContractTests(unittest.TestCase):
    def fixture_ticket(self):
        assets = {"/a/tokens.bin": {"bytes": 11, "sha256": "a" * 64},
                  "/a/sample_ids.sqlite": {"bytes": 12, "sha256": "b" * 64}}
        stats = {"/a/tokens.bin": [1, 2, 11, 0o100600, 1, 10, 11],
                 "/a/sample_ids.sqlite": [1, 3, 12, 0o100600, 1, 12, 13]}
        ticket = {"schema_version": 1,
            "authorization_status": mod.AUTHORIZED,
            "worker_plan_sha256": "c" * 64,
            "gpu_allowed": False, "formal_training_release": False,
            "old_sqlite_content_reads": 0, "source_payload_reads": 0,
            "logical_input_bytes_expected": mod.EXPECTED_LOGICAL_INPUT_BYTES,
            "logical_input_bytes_maximum": mod.MAX_LOGICAL_INPUT_BYTES,
            "array_input_bytes_expected": mod.ARRAY_INPUT_BYTES,
            "scope_count": 6, "record_count": mod.EXPECTED_RECORDS,
            "pack_count": mod.EXPECTED_PACKS, "asset_count": 2,
            "new_index_bytes_maximum": mod.MAX_INDEX_BYTES,
            "output_bytes_maximum": mod.MAX_OUTPUT_BYTES,
            "minimum_disk_free_bytes": 3 << 30,
            "worker_as_limit_bytes": 512 << 20,
            "worker_tree_rss_limit_bytes": 512 << 20,
            "wall_timeout_seconds": 7200, "nice_minimum": 15,
            "omp_threads": 1, "blas_threads": 1,
            "index_quick_check_passes": 1, "new_index_hash_passes": 1,
            "assets": [{"path": p, **entry, "stat": stats[p]}
                       for p, entry in assets.items()]}
        return ticket, assets, stats

    def test_exact_ticket_asset_partition(self):
        ticket, assets, stats = self.fixture_ticket()
        mod.validate_ticket({}, {}, ticket, "c" * 64, assets, stats)

    def test_ticket_rejects_wrong_scope_totals(self):
        ticket, assets, stats = self.fixture_ticket()
        ticket["record_count"] -= 1
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_TICKET_SCOPE_TOTALS"):
            mod.validate_ticket({}, {}, ticket, "c" * 64, assets, stats)

    def test_ticket_rejects_content_read_of_old_index(self):
        ticket, assets, stats = self.fixture_ticket()
        ticket["old_sqlite_content_reads"] = 1
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_TICKET_NO_UNRELATED_DATA"):
            mod.validate_ticket({}, {}, ticket, "c" * 64, assets, stats)

    def test_ticket_rejects_changed_asset_stat(self):
        ticket, assets, stats = self.fixture_ticket()
        ticket["assets"][0]["stat"] = [1, 99, 11, 0o100600, 1, 10, 11]
        with self.assertRaisesRegex(mod.SupervisorFailure, "E_TICKET_ASSET_STAT"):
            mod.validate_ticket({}, {}, ticket, "c" * 64, assets, stats)


class AttemptPathAndFailureTests(unittest.TestCase):
    def test_prepare_paths_keeps_worker_output_absent(self):
        with tempfile.TemporaryDirectory() as temp:
            attempt = Path(temp) / "attempt"
            output = attempt / "worker-output"
            paths = mod.prepare_attempt_paths(attempt, output)
            self.assertTrue(paths["attempt"].is_dir())
            self.assertTrue(paths["tmp"].is_dir())
            self.assertFalse(paths["worker_output"].exists())
            self.assertFalse(paths["log"].exists())

    def test_prepare_paths_rejects_precreated_worker_output(self):
        with tempfile.TemporaryDirectory() as temp:
            attempt = Path(temp) / "attempt"
            attempt.mkdir()
            output = attempt / "worker-output"
            output.mkdir()
            with self.assertRaisesRegex(mod.SupervisorFailure, "E_ATTEMPT_PATH_FRESH"):
                mod.prepare_attempt_paths(attempt, output)

    def test_failure_capsule_handles_supervisor_failure_without_code_attribute(self):
        failure = mod.SupervisorFailure("E_SYNTHETIC_FAILURE")
        self.assertFalse(hasattr(failure, "code"))
        self.assertEqual(mod.failure_capsule(failure), {
            "exception_type": "SupervisorFailure", "failure_code": "E_SYNTHETIC_FAILURE"})


class WorkerReceiptJointIntegrationTests(unittest.TestCase):
    def test_v6_worker_fixture_receipt_passes_independent_supervisor_validator(self):
        worker_test_path = Path(mod.FIXTURES).resolve()
        self.assertEqual(worker_test_path, Path(
            "/opt/yuformer-build/v5_full_pack_stream_audit_20261210_v6/tests/test_stream_pack_audit.py"))
        self.assertEqual(hashlib.sha256(worker_test_path.read_bytes()).hexdigest(), mod.FIXTURES_SHA256)
        worker_spec = importlib.util.spec_from_file_location("v6_worker_fixture_builder", worker_test_path)
        self.assertIsNotNone(worker_spec)
        worker_test_module = importlib.util.module_from_spec(worker_spec)
        worker_spec.loader.exec_module(worker_test_module)
        self.assertEqual(Path(worker_test_module.__file__).resolve(), worker_test_path)
        self.assertEqual(Path(worker_test_module.AUDIT.__file__).resolve(), Path(mod.WORKER).resolve())
        self.assertEqual(hashlib.sha256(Path(mod.WORKER).read_bytes()).hexdigest(), mod.WORKER_SHA256)
        real_worker_run = worker_test_module.AUDIT.run
        checked = {}

        def intercepted_run(plan, *, execute=False, publisher=None):
            output = Path(plan["output_dir"])
            attempt = output.parent
            paths = mod.prepare_attempt_paths(attempt, output)
            self.assertFalse(paths["worker_output"].exists())
            self.assertTrue(paths["tmp"].is_dir())
            self.assertFalse(paths["log"].exists())
            manifests = []
            observed = {}
            for scope_spec in plan["scopes"]:
                manifest_path = Path(scope_spec["manifest_path"])
                manifest_raw = manifest_path.read_bytes()
                manifest = json.loads(manifest_raw.decode("utf-8"))
                manifest_stat = mod.identity(manifest_path)
                observed[str(manifest_path)] = manifest_stat
                manifests.append({"scope": scope_spec["scope"], "manifest": manifest,
                    "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
                    "manifest_stat": manifest_stat})
                directory = Path(scope_spec["directory"])
                arrays = manifest.get("files")
                self.assertEqual(set(arrays), {"tokens", "targets", "offsets", "boundaries"})
                self.assertTrue(all(set(entry) == {"path", "bytes", "sha256"}
                                    for entry in arrays.values()))
                for entry in arrays.values():
                    asset = directory / entry["path"]
                    observed[str(asset)] = mod.identity(asset)

                raw_aux = manifest.get("audit_files")
                self.assertEqual(set(raw_aux), {"pack_records.jsonl", "overlength.jsonl",
                    "assistant_target_mix_windows.jsonl", "sample_ids.sqlite"})
                for name, entry in raw_aux.items():
                    self.assertIn(set(entry), ({"bytes", "sha256"},
                                               {"bytes", "sha256", "path"}))
                    if "path" in entry:
                        self.assertEqual(entry["path"], name)
                normalized_aux = worker_test_module.AUDIT._normalize_aux_entries(manifest)["audit_files"]
                content_aux_names = set(normalized_aux) - {"sample_ids.sqlite"}
                self.assertEqual(content_aux_names, {"pack_records.jsonl", "overlength.jsonl",
                    "assistant_target_mix_windows.jsonl"})
                for name in content_aux_names:
                    entry = normalized_aux[name]
                    self.assertEqual(entry["path"], name)
                    asset = directory / entry["path"]
                    observed[str(asset)] = mod.identity(asset)
            result = real_worker_run(plan, execute=execute, publisher=publisher)
            # These test-only totals bind the known tiny 6-scope fixture; no
            # production receipt or release gate is emitted by this patching.
            with mock.patch.multiple(mod,
                    EXPECTED_RECORDS=plan["expected_records"],
                    EXPECTED_PACKS=plan["expected_packs"],
                    EXPECTED_LOGICAL_INPUT_BYTES=plan["expected_input_bytes_excluding_old_sqlite"],
                    MAX_LOGICAL_INPUT_BYTES=plan["max_total_input_bytes"]):
                checked["summary"] = mod.validate_worker_receipt(output, plan,
                    plan["_loaded_plan_sha256"], manifests,
                    plan["expected_input_bytes_excluding_old_sqlite"], observed)
            checked["worker_result"] = result
            checked["worker_output_was_created_by_worker"] = output.is_dir()
            return result

        case = worker_test_module.PackAccountingTests(
            "test_run_full_six_scope_fixture_publishes_index_and_review_only_receipt")
        inner_result = unittest.TestResult()
        with mock.patch.object(worker_test_module.AUDIT, "run", side_effect=intercepted_run):
            case.run(inner_result)
        self.assertEqual(inner_result.errors, [])
        self.assertEqual(inner_result.failures, [])
        self.assertEqual(checked["summary"]["scope_count"], 6)
        self.assertEqual(checked["summary"]["record_count"], 18)
        self.assertEqual(checked["summary"]["pack_count"], 18)
        self.assertFalse(checked["summary"]["formal_training_release"])
        self.assertTrue(checked["worker_output_was_created_by_worker"])


if __name__ == "__main__":
    unittest.main()

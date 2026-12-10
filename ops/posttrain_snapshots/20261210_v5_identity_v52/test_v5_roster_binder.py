"""Synthetic-only contract fixtures for v5_roster_binder; never read V5 data."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKER_PATH = HERE / "v5_roster_binder.py"
REPO_ROOT = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer")
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("v5_roster_binder_fixture", WORKER_PATH)
binder = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(binder)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def failure_path_text(output: Path) -> str:
    pieces = []
    for path in (output / "binder_failure_receipt.json",
                 output / "binder_progress.jsonl.partial"):
        if path.is_file():
            pieces.append(path.read_text())
    return "\n".join(pieces)


SAMPLE_A = "a" * 64
SAMPLE_B = "b" * 64


def write_json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def write_json(path: Path, value) -> bytes:
    raw = write_json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def line_record(sample_id: str, shuffle_key: str, *, source_asset_sha256=None,
                use="sft") -> bytes:
    record = {
        "sample_id": sample_id,
        "split": "train",
        "messages": [{"role": "user", "content": "synthetic"},
                     {"role": "assistant", "content": "synthetic target"}],
        "metadata": {
            "source_id": "fixture_source",
            "source_asset_sha256": source_asset_sha256,
            "use": use,
            "quality": {"decision": "candidate"},
            "curation": {"shuffle_key": shuffle_key},
        },
    }
    return json.dumps(record, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


class BinderFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="v5-binder-fixture-")
        self.root = Path(self.tmp.name)
        self.candidate_root = self.root / "candidate"
        self.source_root = self.root / "corpus"
        self.pack_root = self.root / "packs"
        self.output = self.candidate_root / "attempt-001"
        for path in (self.candidate_root, self.source_root, self.pack_root):
            path.mkdir(parents=True)
        shutil.copyfile(WORKER_PATH, self.candidate_root / WORKER_PATH.name)
        shutil.copyfile(Path(__file__).resolve(), self.candidate_root / Path(__file__).name)
        self._make_fixture()

    def tearDown(self):
        self.tmp.cleanup()

    def _make_fixture(self, *, source_lines=None, roster_ids=None,
                      expected_source_sha_override=None, extra_rows=0,
                      padding_packs=0):
        if source_lines is None:
            source_lines = [
                line_record(SAMPLE_A, "0" * 64, source_asset_sha256="a" * 64),
                line_record(SAMPLE_B, "1" * 64, source_asset_sha256="b" * 64, use="sft_math"),
            ]
        # Two consecutive part files exercise cohort continuation and global order.
        parts = [source_lines[:1], source_lines[1:]]
        entries = []
        outputs = {}
        for index, part in enumerate(parts):
            if not part:
                continue
            rel = f"sft/8k/train/fixture_source/part-{index:05d}.jsonl"
            path = self.source_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = b"".join(part)
            path.write_bytes(raw)
            actual_sha = digest(raw)
            expected_sha = expected_source_sha_override or actual_sha
            outputs[rel] = {"bytes": len(raw), "rows": len(part), "sha256": expected_sha}
            entries.append({"relative_path": rel, "rows": len(part), "bytes": len(raw),
                            "expected_sha256": expected_sha, "branch": "sft", "stage": "8k",
                            "split": "train", "cohort": "sft/8k/train/fixture_source"})
        curation_status = {"status": "CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE",
                           "outputs": outputs}
        status_raw = write_json(self.source_root / "curation_status.json", curation_status)

        if roster_ids is None:
            roster_ids = [SAMPLE_A, SAMPLE_B] + [digest(f"extra-{i}".encode()) for i in range(extra_rows)]
        roster_path = self.pack_root / "8k_train" / "pack_records.jsonl"
        roster_rows = [{"pack": 0, "sample_ids": roster_ids, "padding_only": False}]
        roster_rows.extend({"pack": index + 1, "sample_ids": [], "padding_only": True}
                           for index in range(padding_packs))
        roster_raw = b"".join(write_json_bytes(row) for row in roster_rows)
        roster_path.parent.mkdir(parents=True, exist_ok=True)
        roster_path.write_bytes(roster_raw)
        # The tiny files are only stat-bound. The binder intentionally never hashes
        # these token/target arrays; a release loader performs that content check.
        files = {}
        for name in ("tokens.u32", "targets.i32", "boundaries.u32", "offsets.u64"):
            path = self.pack_root / "8k_train" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
            files[name.split(".")[0]] = {"path": name, "bytes": 1, "sha256": "c" * 64}
        manifest = {
            "schema_version": "yuformer-sft-packs-v1",
            "status": "PACKED_CANDIDATE_NOT_TRAINING_RELEASE",
            "seq_len": 8192,
            "stored_width": 8193,
            "split": "train",
            "num_packs": 1,
            "counts": {"records": len(source_lines), "assistant_targets": 2,
                       "real_tokens": 8, "real_packs": 1, "padding_packs": padding_packs,
                       "overlength_records": 0},
            "input_identity": {"curation_status_sha256": digest(status_raw),
                               "stage": "8k", "split": "train",
                               "order": "global independent shuffle SHA k-way merge; no source concatenation",
                               "materializer_sha256": "d" * 64,
                               "reader_sha256": "e" * 64,
                               "packing_implementation_sha256": "f" * 64,
                               "scope": "synthetic fixture"},
            "files": files,
            "audit_files": {"pack_records.jsonl": {"bytes": len(roster_raw),
                                                    "sha256": digest(roster_raw)}},
        }
        manifest_path = self.pack_root / "8k_train" / "manifest.json"
        manifest["num_packs"] = 1 + padding_packs
        manifest_raw = write_json(manifest_path, manifest)
        self.plan = {
            "schema_version": 1,
            "mode": "synthetic",
            "execution_authorized": False,
            "release_authorized": False,
            "source_root": str(self.source_root),
            "repo_root": str(REPO_ROOT),
            "pack_root": str(self.pack_root),
            "candidate_root": str(self.candidate_root),
            "curation_status_path": str(self.source_root / "curation_status.json"),
            "output_dir": str(self.output),
            "expected_curation_status_sha256": digest(status_raw),
            "publication_helper_sha256": digest((REPO_ROOT / "sft/src/yuformer_sft/publication.py").read_bytes()),
            "release_gate_source_sha256": digest((REPO_ROOT / "sft/src/yuformer_sft/release_gate.py").read_bytes()),
            "worker_path": str(self.candidate_root / WORKER_PATH.name),
            "worker_sha256": digest((self.candidate_root / WORKER_PATH.name).read_bytes()),
            "fixture_path": str(self.candidate_root / Path(__file__).name),
            "fixture_sha256": digest((self.candidate_root / Path(__file__).name).read_bytes()),
            "limits": {"max_source_bytes": binder.MAX_SOURCE_BYTES,
                       "max_pack_roster_bytes": binder.MAX_PACK_ROSTER_BYTES,
                       "max_output_bytes": binder.MAX_OUTPUT_BYTES,
                       "failure_output_reserve_bytes": binder.FAILURE_OUTPUT_RESERVE_BYTES,
                       "max_line_bytes": binder.MAX_LINE_BYTES,
                       "max_progress_bytes": binder.MAX_PROGRESS_BYTES,
                       "progress_checkpoint_bytes": binder.PROGRESS_CHECKPOINT_BYTES,
                       "max_source_assets_per_scope": binder.MAX_SOURCE_ASSETS_PER_SCOPE,
                       "max_uses_per_scope": binder.MAX_USES_PER_SCOPE,
                       "max_source_id_chars": binder.MAX_SOURCE_ID_BYTES,
                       "address_space_bytes": 512 << 20,
                       "tree_rss_bytes": 512 << 20,
                       "raw_headroom_min_bytes": 17 << 30,
                       "effective_headroom_min_bytes": 32 << 30,
                       "heavy_slots": 1,
                       "nice": 15,
                       "cuda_hidden": True,
                       "omp_threads": 1},
            "source_entries": entries,
            "candidate_packs": [{"stage": "8k", "split": "train",
                                 "manifest_path": str(manifest_path),
                                 "manifest_sha256": digest(manifest_raw),
                                 "record_count": len(source_lines),
                                 "pack_records_sha256": digest(roster_raw),
                                 "pack_records_bytes": len(roster_raw)}],
        }

    def _run(self):
        return binder.run_binder(self.plan, plan_sha256="a" * 64)

    def _assert_failure_diagnostic(self, code):
        failure_path = self.output / "binder_failure_receipt.json"
        self.assertTrue(failure_path.is_file())
        self.assertFalse((self.output / "binder_receipt.json").exists())
        failure = json.loads(failure_path.read_bytes())
        self.assertEqual(failure["status"], "FAILED_CANDIDATE_BINDER_DIAGNOSTIC_NOT_RELEASE")
        self.assertEqual(failure["error_chain"][0]["code"], code)
        self.assertFalse(failure["formal_training_release"])
        self.assertFalse(failure["quality_or_rights_gate_pass"])
        self.assertEqual(failure["progress_artifact"]["partial_path"], str(self.output / "binder_progress.jsonl.partial"))
        self.assertGreater(failure["progress_artifact"]["bytes"], 0)
        self.assertEqual(failure["progress_artifact"]["sha256"],
                         digest((self.output / "binder_progress.jsonl.partial").read_bytes()))
        return failure

    def test_candidate_roster_binding_is_explicitly_not_release(self):
        result = self._run()
        self.assertEqual(result["status"], "BOUND_CANDIDATE_SOURCE_ROSTER_NOT_RELEASE")
        self.assertFalse(result["training_release"])
        receipt = json.loads(Path(result["receipt_path"]).read_bytes())
        scope = receipt["scopes"][0]
        self.assertTrue(scope["packed_record_roster_matches_source_order"])
        self.assertEqual(scope["record_count"], 2)
        self.assertEqual(receipt["io"]["source_passes"], 1)
        self.assertEqual(receipt["io"]["pack_roster_passes"], 1)
        self.assertEqual(receipt["io"]["packed_array_bytes_read"], 0)
        self.assertEqual(receipt["io"]["sqlite_bytes_read"], 0)
        self.assertFalse(receipt["formal_training_release"])
        self.assertEqual(len(receipt["scope_receipts"]), 1)
        self.assertTrue(Path(receipt["progress"]["path"]).is_file())
        events = [json.loads(line) for line in Path(receipt["progress"]["path"]).read_text().splitlines()]
        self.assertTrue(any(row["phase"] == "SOURCE_COMPLETE" for row in events))
        self.assertTrue(any(row["phase"] == "PACK_ROSTER_COMPLETE" for row in events))

    def test_real_pack_then_padding_pack_shape_is_bound(self):
        self._make_fixture(padding_packs=1)
        result = self._run()
        self.assertFalse(result["training_release"])
        receipt = json.loads(Path(result["receipt_path"]).read_bytes())
        self.assertEqual(receipt["scopes"][0]["record_count"], 2)

    def test_pack_row_index_is_checked(self):
        self._make_fixture(padding_packs=1)
        roster_path = self.pack_root / "8k_train" / "pack_records.jsonl"
        rows = [json.loads(line) for line in roster_path.read_text().splitlines()]
        rows[1]["pack"] = 9
        roster_raw = b"".join(write_json_bytes(row) for row in rows)
        roster_path.write_bytes(roster_raw)
        self._rebind_roster(roster_raw)
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertEqual(caught.exception.code, "E_PACK_ROSTER_SHAPE")

    def test_padding_flag_and_empty_membership_must_match_manifest(self):
        self._make_fixture(padding_packs=1)
        roster_path = self.pack_root / "8k_train" / "pack_records.jsonl"
        rows = [json.loads(line) for line in roster_path.read_text().splitlines()]
        rows[1]["padding_only"] = False
        roster_raw = b"".join(write_json_bytes(row) for row in rows)
        roster_path.write_bytes(roster_raw)
        self._rebind_roster(roster_raw)
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertEqual(caught.exception.code, "E_PACK_ROSTER_PADDING_SHAPE")

    def _rebind_roster(self, roster_raw):
        manifest_path = self.pack_root / "8k_train" / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["audit_files"]["pack_records.jsonl"].update(
            bytes=len(roster_raw), sha256=digest(roster_raw))
        manifest_raw = write_json(manifest_path, manifest)
        self.plan["candidate_packs"][0].update(
            pack_records_bytes=len(roster_raw),
            pack_records_sha256=digest(roster_raw),
            manifest_sha256=digest(manifest_raw))

    def test_source_order_mismatch_fails_before_any_receipt(self):
        self._make_fixture(roster_ids=[SAMPLE_B, SAMPLE_A])
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertEqual(caught.exception.code, "E_PACK_ROSTER_ORDER_OR_ID_MISMATCH")
        failure = self._assert_failure_diagnostic(caught.exception.code)
        self.assertIn(failure["current_artifact"]["kind"], {"SOURCE", "PACK_ROSTER"})

    def test_extra_pack_roster_id_fails_exact_coverage(self):
        self._make_fixture(extra_rows=1)
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertEqual(caught.exception.code, "E_PACK_ROSTER_EXTRA_ID")
        self._assert_failure_diagnostic(caught.exception.code)

    def test_source_digest_mismatch_fails_closed(self):
        self._make_fixture(expected_source_sha_override="0" * 64)
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertEqual(caught.exception.code, "E_SOURCE_SHA_MISMATCH")
        failure = self._assert_failure_diagnostic(caught.exception.code)
        self.assertEqual(failure["current_artifact"]["kind"], "SOURCE")
        self.assertGreater(failure["current_artifact"]["bytes"], 0)
        self.assertLessEqual(failure["current_artifact"]["bytes"],
                             sum(e["bytes"] for e in self.plan["source_entries"]))

    def test_sample_id_must_be_canonical_sha256(self):
        bad = line_record("not-a-sha", "0" * 64, source_asset_sha256="a" * 64)
        self._make_fixture(source_lines=[bad], roster_ids=["not-a-sha"])
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertEqual(caught.exception.code, "E_SAMPLE_ID_SHAPE")
        failure = self._assert_failure_diagnostic(caught.exception.code)
        self.assertNotIn("not-a-sha", failure_path_text(self.output))

    def test_metadata_source_id_must_match_cohort(self):
        row = json.loads(line_record(SAMPLE_A, "0" * 64, source_asset_sha256="a" * 64))
        row["metadata"]["source_id"] = "different-source"
        self._make_fixture(source_lines=[write_json_bytes(row)], roster_ids=[SAMPLE_A])
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertEqual(caught.exception.code, "E_SOURCE_ID_COHORT_MISMATCH")
        self._assert_failure_diagnostic(caught.exception.code)

    def test_source_asset_cardinality_limit_fails_closed(self):
        lines = [
            line_record(SAMPLE_A, "0" * 64, source_asset_sha256="a" * 64),
            line_record(SAMPLE_B, "1" * 64, source_asset_sha256="b" * 64),
        ]
        self._make_fixture(source_lines=lines)
        old_cap = binder.MAX_SOURCE_ASSETS_PER_SCOPE
        binder.MAX_SOURCE_ASSETS_PER_SCOPE = 1
        self.plan["limits"]["max_source_assets_per_scope"] = 1
        try:
            with self.assertRaises(binder.BinderError) as caught:
                self._run()
        finally:
            binder.MAX_SOURCE_ASSETS_PER_SCOPE = old_cap
        self.assertEqual(caught.exception.code, "E_SOURCE_ASSET_CARDINALITY")
        failure = self._assert_failure_diagnostic(caught.exception.code)
        self.assertFalse(failure["formal_training_release"])

    def test_failure_receipt_keeps_completed_scope_and_safe_errno(self):
        self._make_fixture()
        original = binder._write_once_bytes

        def fail_source_ledger(destination, content, **kwargs):
            if destination.name == "source_artifact_identities.jsonl":
                raise OSError(5, "synthetic confidential message")
            return original(destination, content, **kwargs)

        with mock.patch.object(binder, "_write_once_bytes", side_effect=fail_source_ledger):
            with self.assertRaises(OSError):
                self._run()
        failure_path = self.output / "binder_failure_receipt.json"
        failure = json.loads(failure_path.read_bytes())
        self.assertEqual(failure["status"], "FAILED_CANDIDATE_BINDER_DIAGNOSTIC_NOT_RELEASE")
        self.assertEqual(failure["error_chain"][0]["type"], "OSError")
        self.assertEqual(failure["error_chain"][0]["errno"], 5)
        self.assertEqual(len(failure["scope_receipts_published"]), 1)
        self.assertTrue((self.output / "scope_receipts" / "sft_8k_train.json").is_file())
        self.assertNotIn("synthetic confidential message", failure_path_text(self.output))
        self.assertFalse((self.output / "binder_receipt.json").exists())

    def test_duplicate_json_key_is_asset_error(self):
        bad = b'{"sample_id":"x","sample_id":"y","split":"train"}\n'
        self._make_fixture(source_lines=[bad])
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertEqual(caught.exception.code, "E_JSON_INVALID")

    def test_invalid_utf8_is_asset_error(self):
        bad = b'{"sample_id":"\xff"}\n'
        self._make_fixture(source_lines=[bad])
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertEqual(caught.exception.code, "E_JSON_INVALID")

    def test_final_jsonl_record_without_newline_is_still_counted(self):
        raw = line_record(SAMPLE_A, "0" * 64, source_asset_sha256="a" * 64).rstrip(b"\n")
        # The synthetic roster has one record for this single-row fixture.
        self._make_fixture(source_lines=[raw], roster_ids=[SAMPLE_A])
        result = self._run()
        self.assertFalse(result["training_release"])
        receipt = json.loads(Path(result["receipt_path"]).read_bytes())
        self.assertEqual(receipt["scopes"][0]["record_count"], 1)

    def test_nonfinite_overflow_is_asset_error(self):
        good = line_record(SAMPLE_A, "0" * 64, source_asset_sha256="a" * 64)
        bad = good[:-2] + b',"unused":1e999}\n'
        self._make_fixture(source_lines=[bad])
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertEqual(caught.exception.code, "E_JSON_INVALID")

    def test_symlink_input_is_rejected_without_following(self):
        entry = self.plan["source_entries"][0]
        path = self.source_root / entry["relative_path"]
        real = path.with_suffix(".real")
        path.rename(real)
        path.symlink_to(real.name)
        with self.assertRaises(binder.BinderError) as caught:
            self._run()
        self.assertIn(caught.exception.code, {"E_PATH_SYMLINK", "E_INPUT_IDENTITY_PRE"})

    def test_production_plan_requires_explicit_ticket(self):
        plan = dict(self.plan)
        plan["mode"] = "production"
        plan["execution_authorized"] = False
        with self.assertRaises(binder.BinderError) as caught:
            binder._validate_plan(plan)
        self.assertEqual(caught.exception.code, "E_PLAN_NOT_AUTHORIZED")

    def test_production_execution_requires_both_authorized_plan_and_flag(self):
        plan = {"mode": "production", "execution_authorized": True}
        with self.assertRaises(binder.BinderError) as caught:
            binder._validate_execution_request(plan, False)
        self.assertEqual(caught.exception.code, "E_EXECUTE_FLAG_REQUIRED")
        binder._validate_execution_request(plan, True)

    def test_write_once_publication_refuses_destination_and_preserves_failure_partial(self):
        publisher, _ = binder._load_publication_helper(
            REPO_ROOT, self.plan["publication_helper_sha256"])
        destination = self.candidate_root / "tiny.receipt.json"
        destination.write_bytes(b"older")
        total_budget = binder.OutputBudget()
        with self.assertRaises(binder.BinderError) as caught:
            binder._write_once_bytes(destination, b"new", publisher=publisher,
                                     output_budget=1024, total_budget=total_budget)
        self.assertEqual(caught.exception.code, "E_OUTPUT_EXISTS")
        destination.unlink()

        def fail_publish(_partial, _destination):
            raise OSError("fixture only")

        with self.assertRaises(OSError):
            binder._write_once_bytes(destination, b"partial-evidence",
                                     publisher=fail_publish, output_budget=1024,
                                     total_budget=total_budget)
        self.assertFalse(destination.exists())
        self.assertEqual(destination.with_name(destination.name + ".partial").read_bytes(),
                         b"partial-evidence")

    def test_cumulative_output_cap_rejects_before_creating_partial(self):
        publisher, _ = binder._load_publication_helper(
            REPO_ROOT, self.plan["publication_helper_sha256"])
        destination = self.candidate_root / "over-budget.receipt.json"
        old_max = binder.MAX_OUTPUT_BYTES
        old_reserve = binder.FAILURE_OUTPUT_RESERVE_BYTES
        binder.MAX_OUTPUT_BYTES = 10
        binder.FAILURE_OUTPUT_RESERVE_BYTES = 2
        try:
            with self.assertRaises(binder.BinderError) as caught:
                binder._write_once_bytes(destination, b"123456789",
                                         publisher=publisher, output_budget=1024,
                                         total_budget=binder.OutputBudget())
        finally:
            binder.MAX_OUTPUT_BYTES = old_max
            binder.FAILURE_OUTPUT_RESERVE_BYTES = old_reserve
        self.assertEqual(caught.exception.code, "E_TOTAL_OUTPUT_BYTE_CAP")
        self.assertFalse(destination.exists())
        self.assertFalse(destination.with_name(destination.name + ".partial").exists())

    def test_identity_fingerprint_matches_release_gate_api(self):
        sys.path.insert(0, str(REPO_ROOT / "sft/src"))
        from yuformer_sft.release_gate import _identity_sha256
        identity = {"curation_status_sha256": "a" * 64, "stage": "8k", "split": "train"}
        self.assertEqual(binder.scope_identity_sha256(identity), _identity_sha256(identity))


if __name__ == "__main__":
    unittest.main()

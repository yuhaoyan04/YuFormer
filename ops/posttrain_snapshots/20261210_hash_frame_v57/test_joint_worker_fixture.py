"""Joint synthetic integration for the unrun V7 producer + V9 adapter.

Uses the producer's tiny six-scope fixture only. It does not open live index,
roster, source, array, DB, or model assets and is not execution qualification.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import frame_execution_adapter as adapter
import test_hash_frame_producer as producer_tests


class JointHashFrameAdapterTests(unittest.TestCase):
    def test_outer_lifecycle_uses_identical_control_and_ticket_pin_closure(self):
        control_path = Path("/root-controlled/control.json")
        control = {"adapter_sha256": "a" * 64,
                   "worker_plan_path": "/root-controlled/worker-plan.json",
                   "ticket_path": "/root-controlled/root-ticket.json"}
        before = adapter._code_pin_inputs(
            control, control_path, "b" * 64, "c" * 64, "d" * 64)
        # The finalizer uses the same helper and all the same captured inputs.
        after = adapter._code_pin_inputs(
            control, control_path, "b" * 64, "c" * 64, "d" * 64)
        self.assertEqual(before, after)
        self.assertEqual(before[str(control_path)], "b" * 64)
        self.assertEqual(before[control["ticket_path"]], "d" * 64)
        self.assertEqual(before[control["worker_plan_path"]], "c" * 64)
        self.assertIn(str(adapter.PRODUCER_MANIFEST), before)

    def test_producer_error_code_is_preserved_without_exception_text(self):
        producer = producer_tests.producer
        safe = adapter._producer_failure_code(
            producer, producer.FrameBuildError("E_SCOPE_BINDING_ROW_SCHEMA"))
        raw = adapter._producer_failure_code(
            producer, producer.FrameBuildError("E_PARSE failed on private payload"))
        self.assertEqual(safe, "E_SCOPE_BINDING_ROW_SCHEMA")
        self.assertEqual(raw, "E_PRODUCER_FRAME_ERROR")
        self.assertNotIn("private", raw)

    def test_root_ticket_binds_control_worker_input_summary_and_nonrelease_scope(self):
        control_path = Path("/root-controlled/control.json")
        control_sha = "1" * 64
        worker_sha = "2" * 64
        control = {"adapter_sha256": "3" * 64,
                   "worker_plan_path": "/root-controlled/worker-plan.json",
                   "attempt_directory": str(adapter.ATTEMPTS / "ticket-fixture"),
                   "output_directory": str(adapter.ATTEMPTS / "ticket-fixture" / "worker-output"),
                   "limits": {"fixture": "exact"},
                   "input_identity_summary_sha256": "4" * 64}
        ticket = {"schema": "yuformer-sft-hash-frame-root-ticket-v1",
            "status": adapter.TICKET_STATUS, "execution_authorized": True,
            "release_authorized": False, "formal_training_release": False,
            "gpu_allowed": False, "ticket_id": "root-ticket-fixture-1",
            "control_plan_path": str(control_path), "control_plan_sha256": control_sha,
            "worker_plan_path": control["worker_plan_path"],
            "worker_plan_sha256": worker_sha, "adapter_path": str(adapter.SELF),
            "adapter_sha256": control["adapter_sha256"],
            "producer_path": str(adapter.PRODUCER),
            "producer_sha256": adapter.PRODUCER_SHA256,
            "attempt_directory": control["attempt_directory"],
            "output_directory": control["output_directory"],
            "limits": control["limits"],
            "input_identity_summary_sha256": control["input_identity_summary_sha256"]}
        adapter._ticket_validate(ticket, "5" * 64, control, worker_sha,
                                 control_path, control_sha)
        bad = dict(ticket, release_authorized=True)
        with self.assertRaises(adapter.AdapterFailure):
            adapter._ticket_validate(bad, "5" * 64, control, worker_sha,
                                     control_path, control_sha)
        bad = dict(ticket, output_directory="/tmp/other-output")
        with self.assertRaises(adapter.AdapterFailure):
            adapter._ticket_validate(bad, "5" * 64, control, worker_sha,
                                     control_path, control_sha)

    def test_actual_v7_tiny_producer_output_passes_adapter_receipt_and_locator_checks(self):
        with tempfile.TemporaryDirectory(prefix="joint-v7-adapter-v9-") as temp:
            root = Path(temp)
            fixture_root = root / "producer-fixture"
            fixture = producer_tests.HashFrameProducerTests(
                "test_three_records_two_packs_plus_padding_joins_by_true_sample_id")
            plan_path, _, _ = fixture._build_fixture(fixture_root)
            producer = producer_tests.producer
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            attempt = root / "attempt"
            attempt.mkdir(mode=0o700)
            output = attempt / "worker-output"
            plan["output_dir"] = str(output)
            plan_raw = producer._canonical(plan)
            plan_path.write_bytes(plan_raw)
            plan_sha = hashlib.sha256(plan_raw).hexdigest()

            roster_total = sum(scope["roster"]["bytes"] for scope in plan["scopes"])
            with (mock.patch.object(adapter, "EXPECTED_INDEX_BYTES",
                                    plan["family_index"]["bytes"]),
                  mock.patch.object(adapter, "EXPECTED_ROSTER_TOTAL_BYTES", roster_total)):
                adapter._check_worker_plan(plan, plan_raw)
                identities = adapter._check_outer_metadata(plan, plan_sha)
                self.assertTrue(identities)
                result = producer.produce_hash_frame(
                    plan_path, expected_plan_sha256=plan_sha)
                self.assertEqual(result["status"], "PRODUCED_HASH_FRAME_NOT_LABELS")
                self.assertFalse(result["release_authorized"])
                receipt_path = output / "producer_receipt.json"
                receipt_raw = receipt_path.read_bytes()
                receipt_sha = hashlib.sha256(receipt_raw).hexdigest()
                producer_receipt = json.loads(receipt_raw)
                adapter_receipt = adapter._make_adapter_receipt(
                    plan_sha, "a" * 64, adapter.PRODUCER_SHA256,
                    hashlib.sha256(adapter.SELF.read_bytes()).hexdigest(),
                    producer_receipt, receipt_sha, len(receipt_raw))
                (output / "adapter_receipt.json").write_bytes(
                    adapter._canonical(adapter_receipt) + b"\n")
                validated = adapter.validate_worker_outputs(
                    plan, plan_sha, "a" * 64, output, adapter.PRODUCER_SHA256,
                    hashlib.sha256(adapter.SELF.read_bytes()).hexdigest())
                self.assertEqual(validated["scopes"], 6)
                self.assertEqual(validated["rows"], sum(s["record_count"] for s in plan["scopes"]))
                self.assertFalse(validated["content_readback"])
                train = next(x for x in producer_receipt["scopes"]
                             if (x["stage"], x["split"]) == ("8k", "train"))
                self.assertEqual(train["rows"], 3)
                catalog = [json.loads(line) for line in
                           Path(train["source_file_catalog_path"]).read_text().splitlines()]
                catalog_by_id = {row["source_file_id"]: row for row in catalog}
                pointers = []
                for shard in train["pointer_ledger_shards"]:
                    pointers.extend(json.loads(line) for line in
                                    Path(shard["path"]).read_text().splitlines())
                self.assertEqual(len(pointers), 3)
                self.assertEqual([x["sample_id_sha256"] for x in pointers],
                                 sorted(x["sample_id_sha256"] for x in pointers))
                for row in pointers:
                    source = catalog_by_id[row["source_file_id"]]
                    self.assertTrue(source["source_relative"])
                    self.assertTrue(source["source_file_sha256"])
                    self.assertGreaterEqual(row["source_byte_offset"], 0)
                    self.assertGreater(row["source_line_bytes"], 0)
                    self.assertIn("pack_index_0based", row)
                    self.assertIn("sample_index_0based", row)
                    self.assertIn("roster_line_byte_offset", row)
                    self.assertIsNone(source["source_asset_sha256"])
                    self.assertEqual(source["asset_binding_status"],
                                     "UNRESOLVED_UNTIL_SELECTED_PAYLOAD_READ")

                original_adapter_raw = adapter._canonical(adapter_receipt) + b"\n"
                wrong_producer_sha = (
                    "0" * 64 if adapter_receipt["producer_receipt"]["sha256"] != "0" * 64
                    else "1" * 64)
                negative_cases = []
                wrong_summary = dict(adapter_receipt)
                wrong_summary["row_count_total"] += 1
                negative_cases.append(("row_count_total", wrong_summary,
                                       "E_ADAPTER_ROW_COUNT_SUMMARY"))
                for field, wrong_value, expected_code in (
                    ("path", "other.json", "E_PRODUCER_RECEIPT_REF"),
                    ("bytes", adapter_receipt["producer_receipt"]["bytes"] + 1,
                     "E_PRODUCER_RECEIPT_BYTES"),
                    ("sha256", wrong_producer_sha, "E_PRODUCER_RECEIPT_SHA")):
                    bad_receipt = dict(adapter_receipt)
                    bad_nested = dict(adapter_receipt["producer_receipt"])
                    bad_nested[field] = wrong_value
                    bad_receipt["producer_receipt"] = bad_nested
                    negative_cases.append((f"producer_receipt.{field}", bad_receipt,
                                           expected_code))

                try:
                    for field, bad_receipt, expected_code in negative_cases:
                        (output / "adapter_receipt.json").write_bytes(
                            adapter._canonical(bad_receipt) + b"\n")
                        try:
                            with self.subTest(summary_field=field):
                                with self.assertRaisesRegex(adapter.AdapterFailure,
                                                            expected_code):
                                    adapter.validate_worker_outputs(
                                        plan, plan_sha, "a" * 64, output,
                                        adapter.PRODUCER_SHA256,
                                        hashlib.sha256(adapter.SELF.read_bytes()).hexdigest())
                        finally:
                            (output / "adapter_receipt.json").write_bytes(original_adapter_raw)
                finally:
                    (output / "adapter_receipt.json").write_bytes(original_adapter_raw)

if __name__ == "__main__":
    unittest.main()

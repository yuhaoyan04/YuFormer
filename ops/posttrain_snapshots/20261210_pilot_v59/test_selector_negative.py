"""Synthetic negative suite built from the pinned real hash-frame producer.

Root runs this suite under the original resource guard. This source authoring
agent does not import or execute the producer, selector, or tests.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


SOURCE_ROOT = Path(__file__).resolve().parent.parent
JOINT_TEST_PATH = SOURCE_ROOT / "pilot_selector_v3" / "test_selector_v3_joint.py"
JOINT_TEST_SHA256 = "a0cac0e1640f18d7c7a28d5b9f0f71df1b5364ee7f01de8882c38bed09cde00d"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_joint_test():
    resolved = JOINT_TEST_PATH.resolve(strict=True)
    raw = resolved.read_bytes()
    if digest(raw) != JOINT_TEST_SHA256:
        raise AssertionError("JOINT_TEST_SOURCE_SHA_MISMATCH")
    name = "pilot_selector_joint_builder_negative_v1"
    spec = importlib.util.spec_from_file_location(name, resolved)
    if spec is None or spec.loader is None:
        raise AssertionError("JOINT_TEST_IMPORT_SPEC")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve(strict=True) != resolved:
        raise AssertionError("JOINT_TEST_MODULE_PATH_MISMATCH")
    if digest(Path(module.__file__).read_bytes()) != JOINT_TEST_SHA256:
        raise AssertionError("JOINT_TEST_MODULE_SHA_MISMATCH")
    return module


def install_case(worker, plan_path, plan, receipt_path, receipt):
    receipt_raw = worker.canonical(receipt) + b"\n"
    receipt_path.write_bytes(receipt_raw)
    plan["producer_receipt"].update(bytes=len(receipt_raw), sha256=digest(receipt_raw),
                                    cap_bytes=max(1, len(receipt_raw)))
    plan_raw = worker.canonical(plan) + b"\n"
    plan_path.write_bytes(plan_raw)
    return len(plan_raw), digest(plan_raw)


def update_frame_binding(worker, plan, receipt, scope_index, raw):
    scope_plan = plan["scopes"][scope_index]
    scope_receipt = receipt["scopes"][scope_index]
    spec = scope_plan["frame"]
    Path(spec["path"]).write_bytes(raw)
    spec.update(bytes=len(raw), sha256=digest(raw), cap_bytes=max(1, len(raw)))
    scope_receipt.update(frame_bytes=len(raw), frame_sha256=digest(raw))


def update_catalog_binding(worker, plan, receipt, scope_index, role, raw):
    scope_plan = plan["scopes"][scope_index]
    scope_receipt = receipt["scopes"][scope_index]
    spec = scope_plan[role]
    Path(spec["path"]).write_bytes(raw)
    spec.update(bytes=len(raw), sha256=digest(raw), cap_bytes=max(1, len(raw)))
    if role == "source_file_catalog":
        scope_receipt.update(source_file_catalog_bytes=len(raw),
                             source_file_catalog_sha256=digest(raw))
    else:
        scope_receipt.update(source_asset_candidate_catalog_bytes=len(raw),
                             source_asset_candidate_catalog_sha256=digest(raw))


class RealProducerNegativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.joint = load_joint_test()
        cls.worker, cls.producer, cls.fixture_module = cls.joint.load_unique_modules()

    def make_case(self, root, name="negative-output.json"):
        return self.joint.build_joint_case(root, self.worker, self.producer,
                                           self.fixture_module, name)

    def execute(self, case):
        return self.worker.run(case["plan_path"], case["plan_bytes"],
                               case["plan_sha256"], True, "false")

    def expect_error(self, case, code):
        with self.assertRaises(self.worker.SelectorError) as caught:
            self.execute(case)
        self.assertEqual(caught.exception.code, code)
        self.assertFalse(case["output_path"].exists())

    def update_case(self, case, receipt):
        case["plan_bytes"], case["plan_sha256"] = install_case(
            self.worker, case["plan_path"], case["plan"], case["producer_receipt"], receipt)

    def test_same_seed_repeats_and_priority_changes_with_seed(self):
        with tempfile.TemporaryDirectory(prefix="selector-seed-negative-") as temp:
            root = Path(temp).resolve()
            case = self.make_case(root)
            first = self.execute(case)
            first_output = json.loads(Path(first["output_path"]).read_bytes())
            case["plan"]["output"]["path"] = str(root / "repeat-output.json")
            case["plan_bytes"], case["plan_sha256"] = install_case(
                self.worker, case["plan_path"], case["plan"], case["producer_receipt"],
                json.loads(case["producer_receipt"].read_bytes()))
            second = self.execute(case)
            second_output = json.loads(Path(second["output_path"]).read_bytes())
            self.assertEqual([x["selected"] for x in first_output["scopes"]],
                             [x["selected"] for x in second_output["scopes"]])
            sample_id = case["sample_ids"]["8k/train"][0]
            seed_a = bytes.fromhex(case["plan"]["seed_hex"])
            seed_b = bytes.fromhex("8b" * 32)
            self.assertNotEqual(self.worker._priority(seed_a, "8k/train", sample_id),
                                self.worker._priority(seed_b, "8k/train", sample_id))

    def test_quota_above_n_and_missing_positive_population_reject(self):
        with tempfile.TemporaryDirectory(prefix="selector-quota-negative-") as temp:
            root = Path(temp).resolve()
            case = self.make_case(root)
            population = case["plan"]["scopes"][0]["populations"][0]
            population["quota"] = population["N"] + 1
            case["plan_bytes"], case["plan_sha256"] = install_case(
                self.worker, case["plan_path"], case["plan"], case["producer_receipt"],
                json.loads(case["producer_receipt"].read_bytes()))
            self.expect_error(case, "PLAN_QUOTA_EXCEEDS_N")

        with tempfile.TemporaryDirectory(prefix="selector-missing-pop-negative-") as temp:
            root = Path(temp).resolve()
            case = self.make_case(root)
            population = case["plan"]["scopes"][0]["populations"][0]
            population["stratum_id"] += "|missing"
            case["plan_bytes"], case["plan_sha256"] = install_case(
                self.worker, case["plan_path"], case["plan"], case["producer_receipt"],
                json.loads(case["producer_receipt"].read_bytes()))
            self.expect_error(case, "SOURCE_FILE_UNKNOWN_POPULATION")

    def test_frame_sha_order_duplicate_and_unknown_stratum_reject(self):
        for mode, expected_code in (("sha", "JSONL_SHA256_MISMATCH"),
                                    ("order", "FRAME_ID_ORDER_OR_DUPLICATE"),
                                    ("duplicate", "FRAME_ID_ORDER_OR_DUPLICATE"),
                                    ("stratum", "FRAME_ROW_VALUE")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(
                    prefix="selector-frame-negative-") as temp:
                root = Path(temp).resolve()
                case = self.make_case(root)
                scope_plan = case["plan"]["scopes"][0]
                frame_path = Path(scope_plan["frame"]["path"])
                old_raw = frame_path.read_bytes()
                if mode == "sha":
                    self.assertTrue(old_raw.endswith(b"\n"))
                    frame_path.write_bytes(old_raw[:-1] + b" ")
                else:
                    rows = [json.loads(x) for x in old_raw.splitlines()]
                    if mode == "order":
                        rows[0], rows[1] = rows[1], rows[0]
                    elif mode == "duplicate":
                        rows[1]["sample_id_sha256"] = rows[0]["sample_id_sha256"]
                    else:
                        rows[0]["stratum_id"] = "unknown-stratum"
                    changed = b"".join(self.worker.canonical(x) + b"\n" for x in rows)
                    receipt = json.loads(case["producer_receipt"].read_bytes())
                    update_frame_binding(self.worker, case["plan"], receipt, 0, changed)
                    self.update_case(case, receipt)
                self.expect_error(case, expected_code)

    def test_unsafe_source_catalog_path_rejects_after_catalog_repin(self):
        with tempfile.TemporaryDirectory(prefix="selector-sourcepath-negative-") as temp:
            root = Path(temp).resolve()
            case = self.make_case(root)
            plan_scope = case["plan"]["scopes"][0]
            path = Path(plan_scope["source_file_catalog"]["path"])
            rows = [json.loads(x) for x in path.read_bytes().splitlines()]
            rows[0]["source_relative"] = "sft/8k/train/../unsafe/records.jsonl"
            changed = b"".join(self.worker.canonical(x) + b"\n" for x in rows)
            receipt = json.loads(case["producer_receipt"].read_bytes())
            update_catalog_binding(self.worker, case["plan"], receipt, 0,
                                   "source_file_catalog", changed)
            self.update_case(case, receipt)
            self.expect_error(case, "SOURCE_PATH_UNSAFE")

    def test_pointer_source_range_and_missing_selected_coverage_reject(self):
        with tempfile.TemporaryDirectory(prefix="selector-pointer-range-negative-") as temp:
            root = Path(temp).resolve()
            case = self.make_case(root)
            result = self.execute(case)
            selected_ids = {x["sample_id_sha256"] for scope in
                            json.loads(Path(result["output_path"]).read_bytes())["scopes"]
                            if scope["scope"] == "8k/train" for x in scope["selected"]}
            receipt = json.loads(case["producer_receipt"].read_bytes())
            scope_receipt = receipt["scopes"][0]
            selected_shard = None
            for shard in scope_receipt["pointer_ledger_shards"]:
                path = Path(shard["path"])
                rows = [json.loads(x) for x in path.read_bytes().splitlines()]
                if any(row["sample_id_sha256"] in selected_ids for row in rows):
                    selected_shard = (shard, path, rows)
                    break
            self.assertIsNotNone(selected_shard)
            shard, path, rows = selected_shard
            pointer = next(row for row in rows if row["sample_id_sha256"] in selected_ids)
            catalog_raw = Path(case["plan"]["scopes"][0]["source_file_catalog"]["path"]).read_bytes()
            catalog_rows = [json.loads(line) for line in catalog_raw.splitlines()]
            source_file = next(row for row in catalog_rows
                               if row["source_file_id"] == pointer["source_file_id"])
            pointer["source_byte_offset"] = source_file["source_file_bytes"]
            changed = b"".join(self.worker.canonical(x) + b"\n" for x in rows)
            path.write_bytes(changed)
            shard.update(bytes=len(changed), sha256=digest(changed))
            all_raw = []
            for item in scope_receipt["pointer_ledger_shards"]:
                raw = Path(item["path"]).read_bytes()
                item["bytes"] = len(raw)
                item["sha256"] = digest(raw)
                all_raw.append(raw)
            ledger_raw = b"".join(all_raw)
            scope_receipt.update(pointer_ledger_bytes=len(ledger_raw),
                                 pointer_ledger_sha256=digest(ledger_raw),
                                 pointer_ledger_roll_sha256=digest(ledger_raw))
            case["plan"]["output"]["path"] = str(root / "pointer-range-output.json")
            case["output_path"] = Path(case["plan"]["output"]["path"])
            self.update_case(case, receipt)
            self.expect_error(case, "POINTER_SOURCE_RANGE")

        with tempfile.TemporaryDirectory(prefix="selector-pointer-missing-negative-") as temp:
            root = Path(temp).resolve()
            case = self.make_case(root)
            result = self.execute(case)
            selected_ids = {x["sample_id_sha256"] for scope in
                            json.loads(Path(result["output_path"]).read_bytes())["scopes"]
                            if scope["scope"] == "8k/train" for x in scope["selected"]}
            receipt = json.loads(case["producer_receipt"].read_bytes())
            shards = receipt["scopes"][0]["pointer_ledger_shards"]
            self.assertEqual(len(shards), 1)
            chosen = shards[0]
            replacement = next(sample_id for sample_id in case["sample_ids"]["8k/train"]
                               if sample_id not in selected_ids)
            chosen["min_sample_id_sha256"] = replacement
            chosen["max_sample_id_sha256"] = replacement
            scope_receipt = receipt["scopes"][0]
            scope_receipt["pointer_ledger_min_sample_id_sha256"] = shards[0]["min_sample_id_sha256"]
            scope_receipt["pointer_ledger_max_sample_id_sha256"] = shards[-1]["max_sample_id_sha256"]
            case["plan"]["output"]["path"] = str(root / "pointer-missing-output.json")
            case["output_path"] = Path(case["plan"]["output"]["path"])
            self.update_case(case, receipt)
            self.expect_error(case, "POINTER_SELECTED_COVERAGE")

    def test_shared_budget_exhausts_after_real_metadata_preflight(self):
        with tempfile.TemporaryDirectory(prefix="selector-budget-negative-") as temp:
            root = Path(temp).resolve()
            case = self.make_case(root)
            receipt_bytes = case["plan"]["producer_receipt"]["bytes"]
            catalog_bytes = sum(scope[role]["bytes"] for scope in case["plan"]["scopes"]
                                for role in ("source_file_catalog",
                                             "source_asset_candidate_catalog"))
            case["plan"]["total_read_budget_bytes"] = receipt_bytes + catalog_bytes
            case["plan_bytes"], case["plan_sha256"] = install_case(
                self.worker, case["plan_path"], case["plan"], case["producer_receipt"],
                json.loads(case["producer_receipt"].read_bytes()))
            case["plan"]["total_read_budget_bytes"] = (
                case["plan"]["producer_receipt"]["bytes"] + catalog_bytes)
            case["plan_bytes"], case["plan_sha256"] = install_case(
                self.worker, case["plan_path"], case["plan"], case["producer_receipt"],
                json.loads(case["producer_receipt"].read_bytes()))
            self.expect_error(case, "JSONL_BYTE_BUDGET")

    def test_real_catalog_metadata_preflight_precedes_frame_and_pointer_open(self):
        joint_case = self.joint.ProducerSelectorJointTests
        joint_case.worker = self.worker
        joint_case.producer = self.producer
        joint_case.fixture_module = self.fixture_module
        existing = joint_case(
            "test_all_catalog_metadata_preflight_precedes_any_frame_or_pointer_open")
        existing.test_all_catalog_metadata_preflight_precedes_any_frame_or_pointer_open()


if __name__ == "__main__":
    unittest.main()

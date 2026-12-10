"""Real synthetic producer -> selector -> locator integration tests.

These tests load only pinned source modules and use the producer's synthetic
fixture builder. They never inspect live outputs or open source payloads.
Root runs them; this source-preparation agent does not import or execute them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


SOURCE_ROOT = Path(__file__).resolve().parent.parent
REFERENCE = SOURCE_ROOT / "reference"
EXPECTED_SHA = {
    "producer": "172d59ab49d0f8a38997f04b71a0c9408795e382d80b02fb1a9c4b893ce27159",
    "producer_test": "306b39d54c2624afc289c36a39dfaa19eaad62355770d661ccd613a8f8f285f0",
    "worker": "46f499aa5fc3505d5a5f7bca4842d72f88afc66ac7859e3869a00cd2bcc8d58f",
    "reader": "e6b51c5a45c3ada6ff60aca333252c197eca44d0b33e1bc45a1a0e05b33d0a8c",
}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_pinned(module_name: str, path: Path, expected_sha: str):
    resolved = path.resolve(strict=True)
    raw = resolved.read_bytes()
    if digest(raw) != expected_sha:
        raise AssertionError("SOURCE_SHA_MISMATCH")
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise AssertionError("SOURCE_IMPORT_SPEC")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve(strict=True) != resolved:
        raise AssertionError("SOURCE_MODULE_PATH_MISMATCH")
    if digest(Path(module.__file__).read_bytes()) != expected_sha:
        raise AssertionError("SOURCE_MODULE_SHA_MISMATCH")
    return module


def load_unique_modules():
    reader_path = SOURCE_ROOT / "pilot_selector_v2" / "bounded_reader.py"
    worker_path = SOURCE_ROOT / "pilot_selector_v2" / "selector_worker.py"
    producer_path = REFERENCE / "hash_frame_producer.py"
    fixture_path = REFERENCE / "test_hash_frame_producer.py"
    suffix = "joint_source_pin_v2"
    reader = load_pinned("bounded_reader_" + suffix, reader_path, EXPECTED_SHA["reader"])
    saved_reader_alias = sys.modules.get("bounded_reader")
    sentinel = object()
    if saved_reader_alias is None:
        saved_reader_alias = sentinel
    sys.modules["bounded_reader"] = reader
    try:
        worker = load_pinned("selector_worker_" + suffix, worker_path, EXPECTED_SHA["worker"])
    finally:
        if saved_reader_alias is sentinel:
            sys.modules.pop("bounded_reader", None)
        else:
            sys.modules["bounded_reader"] = saved_reader_alias
    producer = load_pinned("hash_frame_producer_" + suffix, producer_path,
                           EXPECTED_SHA["producer"])
    saved_producer_alias = sys.modules.get("hash_frame_producer")
    if saved_producer_alias is None:
        saved_producer_alias = sentinel
    sys.modules["hash_frame_producer"] = producer
    try:
        fixture_module = load_pinned("test_hash_frame_producer_" + suffix, fixture_path,
                                     EXPECTED_SHA["producer_test"])
    finally:
        if saved_producer_alias is sentinel:
            sys.modules.pop("hash_frame_producer", None)
        else:
            sys.modules["hash_frame_producer"] = saved_producer_alias
    if worker.br is not reader:
        raise AssertionError("WORKER_READER_VERSION_MISMATCH")
    if fixture_module.producer is not producer:
        raise AssertionError("FIXTURE_PRODUCER_VERSION_MISMATCH")
    if fixture_module.produce_hash_frame is not producer.produce_hash_frame:
        raise AssertionError("FIXTURE_PRODUCER_FUNCTION_MISMATCH")
    return worker, producer, fixture_module


def spec(path, size, sha, cap=None):
    return {"path": str(path), "bytes": size, "sha256": sha,
            "cap_bytes": max(1, size if cap is None else cap)}


def build_joint_case(root: Path, worker, producer, fixture_module, output_name="selector-output.json"):
    fixture_root = root / "producer-fixture"
    fixture = fixture_module.HashFrameProducerTests()
    producer_plan_path, producer_plan_sha, sample_ids = fixture._build_fixture(fixture_root)
    produced = producer.produce_hash_frame(producer_plan_path,
                                           expected_plan_sha256=producer_plan_sha)
    if produced["status"] != "PRODUCED_HASH_FRAME_NOT_LABELS":
        raise AssertionError("PRODUCER_STATUS")
    receipt_path = Path(produced["receipt_path"])
    receipt_raw = receipt_path.read_bytes()
    if len(receipt_raw) != produced["receipt_bytes"] or digest(receipt_raw) != produced["receipt_sha256"]:
        raise AssertionError("PRODUCER_RECEIPT_FILE_PIN")

    produced_scopes = {(row["stage"], row["split"]): row for row in produced["scopes"]}
    plan_scopes = []
    input_bytes = len(receipt_raw)
    for stage, split in worker.SCOPE_KEYS:
        row = produced_scopes[(stage, split)]
        frame_path = Path(row["frame_path"])
        frame_raw = frame_path.read_bytes()
        frame_rows = [json.loads(line) for line in frame_raw.splitlines()]
        population_counts = {}
        for frame_row in frame_rows:
            population_counts[frame_row["stratum_id"]] = population_counts.get(
                frame_row["stratum_id"], 0) + 1
        source_path = Path(row["source_file_catalog_path"])
        source_raw = source_path.read_bytes()
        source_rows = [json.loads(line) for line in source_raw.splitlines()]
        pop_by_pair = {}
        for source_row in source_rows:
            pair = (source_row["source_id_sha256"], source_row["stratum_id"])
            pop_by_pair[pair] = population_counts[pair[1]]
        populations = [{"source_id_sha256": source_sha, "stratum_id": stratum,
                        "N": n, "quota": min(1, n)}
                       for (source_sha, stratum), n in sorted(pop_by_pair.items())]
        frame_spec = spec(frame_path, len(frame_raw), digest(frame_raw))
        candidate_path = Path(row["source_asset_candidate_catalog_path"])
        candidate_raw = candidate_path.read_bytes()
        file_spec = spec(source_path, len(source_raw), digest(source_raw))
        candidate_spec = spec(candidate_path, len(candidate_raw), digest(candidate_raw))
        input_bytes += len(frame_raw) + len(source_raw) + len(candidate_raw)
        input_bytes += sum(shard["bytes"] for shard in row["pointer_ledger_shards"])
        plan_scopes.append({"stage": stage, "split": split, "expected_rows": row["rows"],
            "populations": populations, "frame": frame_spec,
            "source_file_catalog": file_spec,
            "source_asset_candidate_catalog": candidate_spec,
            "pointer_shard_cap_bytes": producer.MAX_POINTER_SHARD_BYTES})
    output_path = root / output_name
    if output_path.resolve().is_relative_to(SOURCE_ROOT):
        raise AssertionError("OUTPUT_PATH_INSIDE_SOURCE_ONLY_ROOT")
    plan = {"schema": worker.PLAN_SCHEMA,
        "status": "PREPARED_PILOT_SELECTOR_NOT_RELEASE",
        "execution_authorized": True, "release_authorized": False,
        "seed_hex": "7a" * 32, "producer_plan_sha256": produced["plan_sha256"],
        "total_read_budget_bytes": input_bytes + (1 << 20),
        "output": {"path": str(output_path), "cap_bytes": 1 << 20},
        "producer_receipt": spec(receipt_path, len(receipt_raw), digest(receipt_raw)),
        "scopes": plan_scopes}
    selector_plan_raw = worker.canonical(plan) + b"\n"
    selector_plan_path = root / "selector-plan.json"
    selector_plan_path.write_bytes(selector_plan_raw)
    return {"fixture": fixture, "sample_ids": sample_ids, "producer_result": produced,
            "producer_receipt": receipt_path, "producer_receipt_raw": receipt_raw,
            "plan": plan, "plan_path": selector_plan_path,
            "plan_bytes": len(selector_plan_raw), "plan_sha256": digest(selector_plan_raw),
            "output_path": output_path}


class ProducerSelectorJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker, cls.producer, cls.fixture_module = load_unique_modules()

    def test_real_tiny_producer_selector_locator_roundtrip(self):
        with tempfile.TemporaryDirectory(prefix="pilot-selector-joint-") as temp:
            root = Path(temp).resolve()
            case = build_joint_case(root, self.worker, self.producer, self.fixture_module)
            result = self.worker.run(case["plan_path"], case["plan_bytes"],
                                     case["plan_sha256"], True, "false")
            self.assertEqual(Path(result["output_path"]).resolve(), case["output_path"].resolve())
            self.assertFalse(case["output_path"].resolve().is_relative_to(SOURCE_ROOT))
            output_raw = case["output_path"].read_bytes()
            self.assertEqual(digest(output_raw), result["output_sha256"])
            output = json.loads(output_raw)
            self.assertEqual(output["producer_receipt_sha256"],
                             case["producer_result"]["receipt_sha256"])
            self.assertEqual(output["producer_plan_sha256"],
                             case["producer_result"]["plan_sha256"])
            by_scope = {(x["stage"], x["split"]): x
                        for x in case["producer_result"]["scopes"]}
            self.assertEqual(len(output["scopes"]), 6)
            for selected_scope in output["scopes"]:
                stage, split = selected_scope["scope"].split("/")
                producer_scope = by_scope[(stage, split)]
                frame_ids = set()
                with open(producer_scope["frame_path"], "rb") as stream:
                    for line in stream:
                        frame_row = json.loads(line)
                        frame_ids.add(frame_row["sample_id_sha256"])
                self.assertEqual(frame_ids, set(case["sample_ids"][selected_scope["scope"]]))
                source_catalog = {}
                with open(producer_scope["source_file_catalog_path"], "rb") as stream:
                    for line in stream:
                        row = json.loads(line)
                        source_catalog[row["source_file_id"]] = row
                candidate_rows = []
                with open(producer_scope["source_asset_candidate_catalog_path"], "rb") as stream:
                    for line in stream:
                        candidate_rows.append(json.loads(line))
                pointer_by_id = {}
                for shard in producer_scope["pointer_ledger_shards"]:
                    with open(shard["path"], "rb") as stream:
                        for line in stream:
                            pointer = json.loads(line)
                            pointer_by_id[pointer["sample_id_sha256"]] = pointer
                self.assertEqual(len(selected_scope["selected"]),
                                 sum(x["quota"] for x in selected_scope["population_N"]))
                for selected in selected_scope["selected"]:
                    sid = selected["sample_id_sha256"]
                    self.assertIn(sid, frame_ids)
                    self.assertIn(sid, pointer_by_id)
                    pointer = pointer_by_id[sid]
                    locator = selected["locator"]
                    source_file = source_catalog[pointer["source_file_id"]]
                    self.assertEqual(locator["source_file_id"], pointer["source_file_id"])
                    self.assertEqual(locator["source_relative"], source_file["source_relative"])
                    self.assertEqual(locator["source_file_sha256"], source_file["source_file_sha256"])
                    self.assertEqual(locator["source_byte_offset"], pointer["source_byte_offset"])
                    self.assertEqual(locator["source_line_bytes"], pointer["source_line_bytes"])
                    self.assertEqual(locator["pack_index_0based"], pointer["pack_index_0based"])
                    self.assertEqual(locator["sample_index_0based"], pointer["sample_index_0based"])
                    self.assertEqual(locator["roster_line_byte_offset"], pointer["roster_line_byte_offset"])
                    self.assertEqual(locator["roster_line_bytes"], pointer["roster_line_bytes"])
                    self.assertEqual(source_file["teacher_status"], "unknown")
                    self.assertIsNone(source_file["source_asset_sha256"])
                    self.assertEqual(source_file["asset_binding_status"],
                                     "UNRESOLVED_UNTIL_SELECTED_PAYLOAD_READ")
                    roster = Path(producer_scope["pack_roster_path"]).read_bytes()
                    start = locator["roster_line_byte_offset"]
                    end = start + locator["roster_line_bytes"]
                    roster_row = json.loads(roster[start:end])
                    self.assertEqual(roster_row["sample_ids"][locator["sample_index_0based"]], sid)
                    self.assertEqual(roster_row["pack"], locator["pack_index_0based"])
                    self.assertTrue(all(row["asset_binding_status"] ==
                                        "GROUP_CANDIDATES_NOT_ROW_ATTRIBUTION"
                                        for row in candidate_rows))
                    self.assertNotIn("candidate_asset_set", locator)

    def test_all_catalog_metadata_preflight_precedes_any_frame_or_pointer_open(self):
        with tempfile.TemporaryDirectory(prefix="pilot-selector-preflight-") as temp:
            root = Path(temp).resolve()
            case = build_joint_case(root, self.worker, self.producer, self.fixture_module,
                                    "preflight-output.json")
            receipt = json.loads(case["producer_receipt_raw"])
            scope = receipt["scopes"][0]
            original_spec = case["plan"]["scopes"][0]["source_asset_candidate_catalog"]
            candidate_path = Path(original_spec["path"])
            candidate_rows = [json.loads(x) for x in candidate_path.read_bytes().splitlines()]
            candidate_rows[0]["schema"] = "x" + candidate_rows[0]["schema"][1:]
            bad_candidate = b"".join(self.worker.canonical(x) + b"\n" for x in candidate_rows)
            candidate_path.write_bytes(bad_candidate)
            original_spec.update(bytes=len(bad_candidate), sha256=digest(bad_candidate),
                                 cap_bytes=max(1, len(bad_candidate)))
            scope["source_asset_candidate_catalog_bytes"] = len(bad_candidate)
            scope["source_asset_candidate_catalog_sha256"] = digest(bad_candidate)
            new_receipt_raw = self.worker.canonical(receipt) + b"\n"
            case["producer_receipt"].write_bytes(new_receipt_raw)
            case["plan"]["producer_receipt"].update(
                bytes=len(new_receipt_raw), sha256=digest(new_receipt_raw),
                cap_bytes=max(1, len(new_receipt_raw)))
            new_plan_raw = self.worker.canonical(case["plan"]) + b"\n"
            case["plan_path"].write_bytes(new_plan_raw)
            case["plan_bytes"] = len(new_plan_raw)
            case["plan_sha256"] = digest(new_plan_raw)
            forbidden = {x["frame"]["path"] for x in case["plan"]["scopes"]}
            forbidden.update(shard["path"] for scope_row in receipt["scopes"]
                             for shard in scope_row["pointer_ledger_shards"])
            real_open, opened = self.worker.br.os.open, []
            def guarded_open(path, *args, **kwargs):
                text_path = os.fspath(path)
                opened.append(text_path)
                if text_path in forbidden:
                    raise AssertionError("FRAME_OR_POINTER_OPEN_BEFORE_PREFLIGHT")
                return real_open(path, *args, **kwargs)
            with mock.patch.object(self.worker.br.os, "open", side_effect=guarded_open):
                with self.assertRaises(self.worker.SelectorError) as caught:
                    self.worker.run(case["plan_path"], case["plan_bytes"],
                                    case["plan_sha256"], True, "false")
            self.assertEqual(caught.exception.code, "CANDIDATE_ROW_VALUE")
            self.assertFalse(any(path in forbidden for path in opened))


if __name__ == "__main__":
    unittest.main()

"""Synthetic-only tests for collector V3. NOT_RUN; never pointed at real assets."""

import os
import tempfile
import unittest

import stage_collector_v3 as collector


class JsonContractTests(unittest.TestCase):
    def test_duplicate_keys_and_nonfinite_values_rejected(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}'):
            with self.subTest(raw=raw), self.assertRaises(collector.CollectorError):
                collector.parse_json(raw, max_depth=8, max_nodes=32)

    def test_json_depth_and_node_caps_are_enforced(self):
        with self.assertRaises(collector.CollectorError):
            collector.parse_json(b'{"a":{"b":0}}', max_depth=2, max_nodes=32)
        with self.assertRaises(collector.CollectorError):
            collector.parse_json(b'[1,2,3]', max_depth=8, max_nodes=3)


class SelectorContractTests(unittest.TestCase):
    def setUp(self):
        self.plan = {"expected_stage_runs": {
            "16384": "/authorized/long/training-16384",
            "65536": "/authorized/long/training-65536"}}

    def test_formal_wait_and_no_stage_states(self):
        for status, expected in (
            (collector.FORMAL_WAIT, "formal_wait"),
            ("INITIALIZING_FROZEN_CONTEXT_CHAIN", "initializing"),
            (collector.STOPPED, "stopped"), (collector.TERMINAL, "terminal"),
        ):
            health = {"status": status, "stage_seq_len": None}
            self.assertEqual(collector._chain_selection(health, self.plan)[0], expected)

    def test_stage_sequence_and_training_path_are_exact(self):
        health = {"status": "TRAINING_PRODUCTION_16384", "stage_seq_len": 16384,
                  "stage_run": self.plan["expected_stage_runs"]["16384"],
                  "active_stage": 65536}
        self.assertEqual(collector._chain_selection(health, self.plan),
                         ("stage_16384", 16384, "training"))
        health["stage_seq_len"] = 65536
        with self.assertRaises(collector.CollectorError):
            collector._chain_selection(health, self.plan)
        health["stage_seq_len"] = 16384
        health["stage_run"] = "/untrusted/other"
        with self.assertRaises(collector.CollectorError):
            collector._chain_selection(health, self.plan)

    def test_measurement_status_uses_authoritative_suffix(self):
        health = {"status": "MEASURING_CANDIDATE_65536", "stage_seq_len": 65536,
                  "active_evaluation_suite": "ruler"}
        self.assertEqual(collector._chain_selection(health, self.plan),
                         ("stage_65536", 65536, "measuring_candidate"))
        health["active_evaluation_suite"] = "unknown"
        with self.assertRaises(collector.CollectorError):
            collector._chain_selection(health, self.plan)


class BoundedIoTests(unittest.TestCase):
    def test_exact_bounded_read_hash_and_aggregate_budget(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "health.json")
            with open(path, "wb") as handle:
                handle.write(b'{"status":"ok"}')
            reader = collector.BoundedReader(root, 32)
            entry = {"id": "health", "path": "health.json", "kind": "json",
                     "max_bytes": 32}
            value = reader.read(entry, parse=True)
            self.assertEqual(value, {"status": "ok"})
            self.assertEqual(reader.rows[0]["bytes"], len(b'{"status":"ok"}'))
            over_budget = collector.BoundedReader(root, 4)
            with self.assertRaises(collector.CollectorError):
                over_budget.read(entry)

    def test_traversal_and_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            target = os.path.join(root, "target")
            link = os.path.join(root, "link")
            with open(target, "wb") as handle:
                handle.write(b"safe")
            os.symlink(target, link)
            reader = collector.BoundedReader(root, 64)
            with self.assertRaises(collector.CollectorError):
                reader.read({"id": "escape", "path": "../target", "kind": "opaque_sha256_only",
                             "max_bytes": 8})
            with self.assertRaises((collector.CollectorError, OSError)):
                reader.read({"id": "link", "path": "link", "kind": "opaque_sha256_only",
                             "max_bytes": 8})

    def test_stat_only_records_metadata_without_content_bytes(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "checkpoint-shard")
            with open(path, "wb") as handle:
                handle.write(b"synthetic payload not opened for content read")
            reader = collector.BoundedReader(root, 16)
            row = reader.stat({"id": "shard", "path": "checkpoint-shard", "kind": "stat_only",
                               "max_bytes": 0})
            self.assertGreater(row["bytes"], 0)
            self.assertEqual(reader.used, 0)
            self.assertTrue(reader.rows[0]["stat_only"])


if __name__ == "__main__":
    unittest.main()

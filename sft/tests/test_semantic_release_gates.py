"""Synthetic-only draft for the two explicit semantic release gates.

Run only from Root's isolated source-tree copy after review. Fixture receipts
exercise schema and fail-closed wiring; they are not semantic truth claims.
"""
import json
import unittest

import test_release_gate_stdlib as legacy
import yuformer_sft.release_gate as gate


class ExplicitSemanticGateTests(unittest.TestCase):
    def setUp(self):
        self.fixture = legacy.ReleaseGateTests(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)

    def _rewrite_semantic_receipt(self, name, mutate_coverage=None, method_kind=None):
        f = self.fixture
        release = json.loads(f.release_path.read_text())
        gate_ref = release["gates"][name]["evidence"]
        evidence_path = f.root / gate_ref["path"]
        evidence = json.loads(evidence_path.read_text())
        source_ref = evidence["source_receipts"][0]
        source_path = f.root / source_ref["path"]
        source = json.loads(source_path.read_text())
        coverage = evidence["coverage"]
        if mutate_coverage is not None:
            mutate_coverage(coverage)
        evidence["coverage"] = coverage
        source["coverage"] = coverage
        if method_kind is not None:
            evidence["method"]["kind"] = method_kind
            source["method"]["kind"] = method_kind
        source_path.write_text(json.dumps(source, sort_keys=True))
        source_ref["sha256"] = legacy.sha(source_path.read_bytes())
        evidence_path.write_text(json.dumps(evidence, sort_keys=True))
        gate_ref["sha256"] = legacy.sha(evidence_path.read_bytes())
        f.release_path.write_text(json.dumps(release, sort_keys=True))

    def _rewrite_manifest_assistant_turns(self, value=None, *, remove=False):
        f = self.fixture
        manifest = json.loads(f.packed_path.read_text())
        if remove:
            manifest["counts"].pop("assistant_turns", None)
        else:
            manifest["counts"]["assistant_turns"] = value
        packed = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        f.packed_path.write_bytes(packed)
        release = json.loads(f.release_path.read_text())
        release["packed_manifest_sha256"] = legacy.sha(packed)
        f.release_path.write_text(json.dumps(release, sort_keys=True))

    def test_complete_eight_gate_synthetic_receipt_reaches_real_verifier(self):
        result = gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(len(result["release_gates"]), 8)

    def test_legacy_six_gate_receipt_is_rejected(self):
        release = json.loads(self.fixture.release_path.read_text())
        release["schema_version"] = "yuformer-sft-data-release-v1"
        release["gates"].pop("label_correctness")
        release["gates"].pop("instruction_adherence")
        self.fixture.release_path.write_text(json.dumps(release, sort_keys=True))
        with self.assertRaisesRegex(ValueError, "release receipt is missing, stale"):
            gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)

    def test_v2_receipt_missing_new_semantic_gates_is_rejected(self):
        release = json.loads(self.fixture.release_path.read_text())
        release["gates"].pop("label_correctness")
        release["gates"].pop("instruction_adherence")
        self.fixture.release_path.write_text(json.dumps(release, sort_keys=True))
        with self.assertRaisesRegex(ValueError, "complete exact gate set"):
            gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)

    def test_missing_semantic_turn_coverage_is_rejected(self):
        self._rewrite_semantic_receipt(
            "label_correctness", lambda coverage: coverage.pop("semantic_turn_coverage"),
        )
        with self.assertRaisesRegex(ValueError, "semantic gate lacks exact all-assistant-turn coverage"):
            gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)

    def test_missing_manifest_turn_total_and_missing_roster_turn_count_are_rejected(self):
        self._rewrite_manifest_assistant_turns(remove=True)
        with self.assertRaisesRegex(ValueError, "exact assistant-turn total"):
            gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)

        self.fixture._write_bundle([self.fixture.safe_id])
        self.fixture.roster_path.write_text(json.dumps({
            "pack": 0, "sample_ids": [self.fixture.safe_id], "padding_only": False,
        }) + "\n")
        with self.assertRaisesRegex(ValueError, "invalid packed record roster row"):
            gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)

    def test_self_reported_turn_total_must_match_committed_pack_roster_sum(self):
        self.fixture._write_bundle([self.fixture.safe_id], assistant_turn_counts=[2])
        self._rewrite_manifest_assistant_turns(3)
        for name in ("label_correctness", "instruction_adherence"):
            self._rewrite_semantic_receipt(name, lambda coverage: coverage[
                "semantic_turn_coverage"].update(
                    assistant_turns_total=3, assistant_turns_covered=3))
        with self.assertRaisesRegex(ValueError, "roster assistant-turn sum differs"):
            gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)

    def test_last_turn_only_cannot_cover_two_turn_population(self):
        self.fixture._write_bundle([self.fixture.safe_id], assistant_turn_counts=[2])
        self._rewrite_semantic_receipt(
            "label_correctness",
            lambda coverage: coverage["semantic_turn_coverage"].update(
                assistant_turns_total=1, assistant_turns_covered=1,
                scope="FINAL_ASSISTANT_TURN_ONLY"),
        )
        with self.assertRaisesRegex(ValueError, "sampled or excludes assistant history"):
            gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)

    def test_sampling_and_last_turn_only_are_rejected(self):
        self._rewrite_semantic_receipt(
            "label_correctness",
            lambda coverage: coverage["semantic_turn_coverage"].update(sampled_records=1),
        )
        with self.assertRaisesRegex(ValueError, "incomplete, incorrect, violating, or sampled"):
            gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)

        self.fixture._write_bundle([self.fixture.safe_id])
        self._rewrite_semantic_receipt(
            "instruction_adherence",
            lambda coverage: coverage["semantic_turn_coverage"].update(
                scope="FINAL_ASSISTANT_TURN_ONLY"),
        )
        with self.assertRaisesRegex(ValueError, "sampled or excludes assistant history"):
            gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)

    def test_unverified_incorrect_or_constraint_violating_turn_is_rejected(self):
        cases = (
            {"assistant_turns_unverified": 1},
            {"incorrect_assistant_turns": 1},
            {"constraint_violating_assistant_turns": 1},
            {"assistant_turns_total": 2},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                self.fixture._write_bundle([self.fixture.safe_id])
                self._rewrite_semantic_receipt(
                    "label_correctness",
                    lambda coverage, c=changes: coverage["semantic_turn_coverage"].update(c),
                )
                with self.assertRaisesRegex(ValueError, "incomplete, incorrect, violating, or sampled"):
                    gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)

    def test_syntax_or_metadata_only_method_is_not_semantic_evidence(self):
        self._rewrite_semantic_receipt("label_correctness", method_kind="full_population_deterministic")
        with self.assertRaisesRegex(ValueError, "requires a source verifier or full-population review"):
            gate.verify_sft_release(self.fixture.packed_path, self.fixture.release_path)


if __name__ == "__main__":
    unittest.main()

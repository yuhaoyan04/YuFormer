"""Tiny stdlib-only fixtures using the repository's real sft/tests layout."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

from lineage_test_fixtures import make_release_parent_bundle, make_materialized_input_identity

REPO = Path(__file__).resolve().parents[2]
MODULE = REPO / "sft/src/yuformer_sft/release_gate.py"
import sys
sys.path.insert(0, str(REPO / "sft/src"))
from yuformer_sft import release_gate as gate


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ReleaseGateTests(unittest.TestCase):
    def test_loaded_release_gate_is_the_isolated_candidate_file(self):
        self.assertEqual(Path(gate.__file__).resolve(), MODULE.resolve())
        self.assertEqual(gate.REGISTRY_SCHEMA_SOURCEBYTE, 2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.safe_id = "safe-example-id"
        self.blocked_id = "blocked-example-id"
        self.registry = {
            "schema_version": 1,
            "status": gate.REGISTRY_STATUS,
            "registry_id": "fixture-review-blockers-v1",
            "source_output_sha256": "a" * 64,
            "records": [{
                "decision": "review",
                "positive_supervision": "EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED",
                "sample_id_sha256": sha(self.blocked_id.encode()),
                "normalized_line_ordinal_1based": 3,
                "normalized_byte_offset": 20,
                "normalized_line_bytes": 40,
                "normalized_line_sha256": "b" * 64,
            }],
        }
        self.registry_path = self.root / "registry.json"
        self.parent_bundle = make_release_parent_bundle(REPO, self.root, b"synthetic tokenizer fixture\n")
        self.registry_path.write_text(json.dumps(self.registry, sort_keys=True))
        self.registry_sha = gate._read_json(self.registry_path, max_bytes=gate.MAX_REGISTRY_BYTES)[1]
        self.roster_path = self.root / "pack_records.jsonl"
        self.packed_path = self.root / "packed-manifest.json"
        self.release_path = self.root / "release.json"
        self._write_bundle([self.safe_id])

    def tearDown(self):
        self.temp.cleanup()

    def _write_bundle(self, sample_ids, *, omit_gate=None, wrong_gate_identity=False,
                      wrong_registry_identity=False, roster_bytes_override=None,
                      sampled_gate=None, unresolved_gate=None, assistant_turn_counts=None):
        if assistant_turn_counts is None:
            assistant_turn_counts = [1 for _ in sample_ids]
        roster = (roster_bytes_override if roster_bytes_override is not None else
                  (json.dumps({"pack": 0, "sample_ids": sample_ids,
                               "assistant_turn_counts": assistant_turn_counts,
                               "padding_only": False}, separators=(",", ":")) + "\n").encode())
        assistant_turn_total = sum(assistant_turn_counts)
        self.roster_path.write_bytes(roster)
        base_identity = {"stage": "8k", "split": "train",
                         "release_blocker_registry_sha256": ("d" * 64 if wrong_registry_identity else self.registry_sha)}
        bundle = self.parent_bundle
        tokenizer_raw = b"synthetic tokenizer fixture\n"
        identity = make_materialized_input_identity(
            REPO, candidate_status=bundle["candidate_status"],
            candidate_raw=bundle["candidate_raw"], candidate_path=bundle["candidate_path"],
            audit_status=bundle["audit_status"], audit_raw=bundle["audit_raw"],
            audit_path=bundle["audit_path"], reservation_status=bundle["reservation_status"],
            reservation_raw=bundle["reservation_raw"], tokenizer_raw=tokenizer_raw,
            recipe_binding=gate.RECIPE_BINDING, base_identity=base_identity)
        if self.registry["schema_version"] == 2:
            identity.update({
                "release_blocker_selector_kind": "source_byte_v1",
                "release_blocker_source_output_sha256": self.registry["source_output_sha256"],
                "release_blocker_source_recipe_sha256": self.registry["source_recipe_sha256"],
                "release_blocker_source_implementation_sha256": self.registry["source_implementation_sha256"],
                "release_blocker_root_review_inventory_sha256": self.registry["root_review_inventory_sha256"],
            })
        identity_sha = gate._identity_sha256(identity)
        binding = {
            "schema_version": 1,
            "registry_id": self.registry["registry_id"],
            "sha256": self.registry_sha,
            "source_output_sha256": self.registry["source_output_sha256"],
            "checked_records": len(sample_ids),
            "blocked_matches": 0,
            "status": "PASS_NO_EXACT_BLOCKER_MATCH",
        }
        if self.registry["schema_version"] == 2:
            binding.update({key: self.registry[key] for key in (
                "schema_version", "selector_kind", "source_recipe_sha256",
                "source_implementation_sha256", "root_review_inventory_sha256")})
        manifest = {
            "schema_version": "yuformer-sft-packs-v1",
            "status": "PACKED_CANDIDATE_NOT_TRAINING_RELEASE",
            "split": "train",
            "input_identity": identity,
            "release_blocker_registry": binding,
            "source_asset_sha256s": ["e" * 64],
            "source_asset_sha256s_complete": True,
            "training_uses": ["sft"],
            "counts": {"records": len(sample_ids), "assistant_turns": assistant_turn_total},
            "audit_files": {"pack_records.jsonl": {
                "path": self.roster_path.name,
                "bytes": len(roster),
                "sha256": sha(roster),
            }},
        }
        scope = {
            "input_identity_sha256": identity_sha,
            "split": "train",
            "stage": "8k",
            "packed_record_count": len(sample_ids),
            "source_asset_sha256s": ["e" * 64],
            "training_uses": ["sft"],
        }
        coverage = {"status": "COMPLETE_PACKED_ROSTER", "packed_record_count": len(sample_ids),
                    "pack_records_sha256": sha(roster)}
        packed = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        self.packed_path.write_bytes(packed)
        policies = dict(gate.REQUIRED_POLICIES)
        gates = {}
        for name, policy in policies.items():
            artifact_path = self.root / (name + "-underlying-audit.json")
            artifact_path.write_text(json.dumps({"fixture_audit_artifact": name}, sort_keys=True))
            method = {"kind": ("stratified_semantic_audit" if name == sampled_gate
                                else ("full_population_source_verifier" if name in gate.SEMANTIC_RELEASE_GATES
                                      else "full_population_deterministic")),
                      "description": "synthetic binding fixture only; no semantic truth claim",
                      "method_sha256": sha(artifact_path.read_bytes())}
            gate_coverage = {"status": "COMPLETE_SELECTED_SCOPE",
                             "records_covered": len(sample_ids),
                             "population_sha256": sha(roster),
                             "unresolved_selected": 1 if name == unresolved_gate else 0,
                             "held_out_unresolved": 0,
                             "held_out_scope_sha256": "9" * 64}
            if name in gate.SEMANTIC_RELEASE_GATES:
                gate_coverage["semantic_turn_coverage"] = {
                    "schema_version": gate.SEMANTIC_COVERAGE_SCHEMA,
                    "scope": gate.SEMANTIC_COVERAGE_SCOPE,
                    "selection": "FULL_POPULATION_NO_SAMPLING",
                    "records_covered": len(sample_ids),
                    "assistant_turns_total": assistant_turn_total,
                    "assistant_turns_covered": assistant_turn_total,
                    "assistant_turns_unverified": 0,
                    "incorrect_assistant_turns": 0,
                    "constraint_violating_assistant_turns": 0,
                    "sampled_records": 0,
                }
            source_receipt = {
                "schema_version": gate.SOURCE_EVIDENCE_SCHEMA,
                "gate": name, "status": "PASS", "policy": policy,
                "input_identity_sha256": identity_sha,
                "selected_scope": scope,
                "population_sha256": sha(roster),
                "coverage": gate_coverage,
                "method": method,
                "source_artifact": {"path": artifact_path.name,
                                    "sha256": method["method_sha256"]},
            }
            source_path = self.root / (name + "-source-evidence.json")
            source_path.write_text(json.dumps(source_receipt, sort_keys=True))
            source_sha = sha(source_path.read_bytes())
            evidence = {
                "schema_version": gate.GATE_EVIDENCE_SCHEMA,
                "gate": name,
                "status": "PASS",
                "policy": policy,
                "input_identity_sha256": ("f" * 64 if wrong_gate_identity else identity_sha),
                "selected_scope": scope,
                "method": method,
                "population": {"input_identity_sha256": identity_sha,
                               "record_count": len(sample_ids),
                               "population_sha256": sha(roster)},
                "coverage": gate_coverage,
                "remaining_limitations": ["fixture only; no semantic truth claim"],
                "source_receipts": [{"path": source_path.name, "sha256": source_sha}],
            }
            path = self.root / (name + "-evidence.json")
            path.write_text(json.dumps(evidence, sort_keys=True))
            gates[name] = {"status": "PASS", "policy": policy,
                           "input_identity_sha256": ("f" * 64 if wrong_gate_identity else identity_sha),
                           "evidence": {"path": path.name, "sha256": sha(path.read_bytes())}}
        if omit_gate:
            gates.pop(omit_gate)
        release = {
            "schema_version": gate.RELEASE_SCHEMA,
            "status": "PASS",
            "packed_manifest_sha256": sha(packed),
            "split": "train",
            "scope": scope,
            "coverage": coverage,
            "blocker_registry": {"path": self.registry_path.name, "sha256": self.registry_sha,
                                 "registry_id": binding["registry_id"],
                                 "source_output_sha256": binding["source_output_sha256"]},
            "gates": gates,
        }
        if self.registry["schema_version"] == 2:
            release["blocker_registry"].update({key: self.registry[key] for key in (
                "schema_version", "selector_kind", "source_recipe_sha256",
                "source_implementation_sha256", "root_review_inventory_sha256")})
        self.release_path.write_text(json.dumps(release, sort_keys=True))

    def test_valid_typed_release_rechecks_exact_registry_and_roster(self):
        result = gate.verify_sft_release(self.packed_path, self.release_path)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["packed_records_rechecked"], 1)
        self.assertEqual(len(result["release_gates"]), 8)

    def test_blocked_exact_sample_is_refused_even_if_roster_was_rehashed(self):
        self._write_bundle([self.blocked_id])
        with self.assertRaisesRegex(ValueError, "exact sample is blocked"):
            gate.verify_sft_release(self.packed_path, self.release_path)

    def test_missing_history_gate_fails_closed(self):
        self._write_bundle([self.safe_id], omit_gate="history_supervision")
        with self.assertRaisesRegex(ValueError, "complete exact gate set"):
            gate.verify_sft_release(self.packed_path, self.release_path)

    def test_gate_for_different_input_identity_fails_closed(self):
        self._write_bundle([self.safe_id], wrong_gate_identity=True)
        with self.assertRaisesRegex(ValueError, "bound to other inputs"):
            gate.verify_sft_release(self.packed_path, self.release_path)

    def test_release_verifier_rejects_pack_time_registry_identity_mismatch(self):
        self._write_bundle([self.safe_id], wrong_registry_identity=True)
        with self.assertRaisesRegex(
                ValueError, "registry identity differs from the pack-time frozen input"):
            gate.verify_sft_release(self.packed_path, self.release_path)

    def test_arbitrary_hashed_evidence_is_not_a_typed_gate_receipt(self):
        release = json.loads(self.release_path.read_text())
        evidence_path = self.root / release["gates"]["teacher"]["evidence"]["path"]
        evidence_path.write_text('{"fixture":"hashes_are_not_receipts"}')
        release["gates"]["teacher"]["evidence"]["sha256"] = sha(evidence_path.read_bytes())
        self.release_path.write_text(json.dumps(release, sort_keys=True))
        with self.assertRaisesRegex(ValueError, "typed gate evidence"):
            gate.verify_sft_release(self.packed_path, self.release_path)

    def test_registry_mutation_after_receipt_fails_closed(self):
        self.registry_path.write_text(json.dumps({**self.registry, "status": "PASS"}))
        with self.assertRaisesRegex(ValueError, "blocker registry identity mismatch"):
            gate.verify_sft_release(self.packed_path, self.release_path)

    def test_unreviewed_positive_supervision_policy_is_rejected(self):
        changed = json.loads(self.registry_path.read_text())
        changed["records"][0]["positive_supervision"] = "ALLOW"
        self.registry_path.write_text(json.dumps(changed, sort_keys=True))
        updated = gate._read_json(self.registry_path, max_bytes=gate.MAX_REGISTRY_BYTES)[1]
        with self.assertRaisesRegex(ValueError, "invalid or duplicate exact blocker selector"):
            gate.BlockerRegistry.load(self.registry_path, updated)

    def test_duplicate_keys_and_overflow_numbers_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            gate._loads(b'{"schema_version":1,"schema_version":1}')
        with self.assertRaisesRegex(ValueError, "non-finite"):
            gate._loads(b'{"size":1e999}')

    def test_stratified_sample_cannot_be_declared_full_population_pass(self):
        self._write_bundle([self.safe_id], sampled_gate="teacher")
        with self.assertRaisesRegex(ValueError, "full-population method"):
            gate.verify_sft_release(self.packed_path, self.release_path)

    def test_unresolved_selected_record_fails_closed(self):
        self._write_bundle([self.safe_id], unresolved_gate="history_supervision")
        with self.assertRaisesRegex(ValueError, "complete selected-scope coverage"):
            gate.verify_sft_release(self.packed_path, self.release_path)

    def test_typed_evidence_source_reference_count_is_bounded(self):
        release = json.loads(self.release_path.read_text())
        gate_ref = release["gates"]["teacher"]["evidence"]
        evidence_path = self.root / gate_ref["path"]
        evidence = json.loads(evidence_path.read_text())
        evidence["source_receipts"] *= gate.MAX_SOURCE_RECEIPTS + 1
        evidence_path.write_text(json.dumps(evidence, sort_keys=True))
        gate_ref["sha256"] = sha(evidence_path.read_bytes())
        self.release_path.write_text(json.dumps(release, sort_keys=True))
        with self.assertRaisesRegex(ValueError, "source-receipt count budget"):
            gate.verify_sft_release(self.packed_path, self.release_path)

    def test_typed_evidence_json_byte_cap_is_separate_from_streamed_artifact_cap(self):
        release = json.loads(self.release_path.read_text())
        gate_ref = release["gates"]["teacher"]["evidence"]
        evidence_path = self.root / gate_ref["path"]
        oversized = b"{}" + b" " * gate.MAX_EVIDENCE_BYTES
        evidence_path.write_bytes(oversized)
        gate_ref["sha256"] = sha(oversized)
        self.release_path.write_text(json.dumps(release, sort_keys=True))
        with self.assertRaisesRegex(ValueError, "not a bounded regular file"):
            gate.verify_sft_release(self.packed_path, self.release_path)

    def test_stable_open_detects_controlled_metadata_change(self):
        path = self.root / "mutable-evidence.bin"
        path.write_bytes(b"before")
        with self.assertRaisesRegex(ValueError, "identity changed"):
            with gate._StableOpen(path, 100) as (stream, before):
                self.assertEqual(stream.read(6), b"before")
                path.write_bytes(b"change")
                after_write = path.stat(follow_symlinks=False)
                os.utime(path, ns=(after_write.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
                self.assertNotEqual(path.stat(follow_symlinks=False).st_mtime_ns, before.st_mtime_ns)

    def test_same_size_mutation_is_rejected_by_hash_of_retained_bytes(self):
        path = self.root / "same-size-evidence.json"
        before = b'"a123"'
        after = b'"b123"'
        self.assertEqual(len(before), len(after))
        path.write_bytes(before)
        expected_sha = sha(before)
        path.write_bytes(after)
        with self.assertRaisesRegex(ValueError, "artifact digest mismatch"):
            gate._read_json(path, max_bytes=100, expected_sha256=expected_sha)

    def test_json_shape_budgets_reject_deep_and_many_node_metadata(self):
        too_deep = b"[" * (gate.MAX_JSON_DEPTH + 1) + b"0" + b"]" * (gate.MAX_JSON_DEPTH + 1)
        with self.assertRaisesRegex(ValueError, "nesting exceeds bounded depth"):
            gate._loads(too_deep)
        too_many_nodes = b"[" + b",".join([b"0"] * gate.MAX_JSON_NODES) + b"]"
        with self.assertRaisesRegex(ValueError, "syntax-node budget exceeded"):
            gate._loads(too_many_nodes)

    def test_stable_open_detects_path_replacement_after_hash_open(self):
        path = self.root / "replace-me.bin"
        replacement = self.root / "replacement.bin"
        path.write_bytes(b"old")
        replacement.write_bytes(b"new")
        with self.assertRaisesRegex(ValueError, "identity changed"):
            with gate._StableOpen(path, 100) as (stream, _before):
                self.assertEqual(stream.read(3), b"old")
                os.replace(replacement, path)

    def test_roster_line_limit_is_checked_before_unbounded_read(self):
        original = gate.MAX_LINE_BYTES
        try:
            gate.MAX_LINE_BYTES = 64
            long_line = b"{" + b"x" * 80 + b"}\n"
            self._write_bundle([self.safe_id], roster_bytes_override=long_line)
            with self.assertRaisesRegex(ValueError, "line exceeds bounded size"):
                gate.verify_sft_release(self.packed_path, self.release_path)
        finally:
            gate.MAX_LINE_BYTES = original



if __name__ == "__main__":
    unittest.main(verbosity=2)

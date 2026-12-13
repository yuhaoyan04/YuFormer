"""Synthetic-only tests for prepare_scope.py. Synthetic inputs only."""
import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from lineage_test_fixtures import write_bound_status, make_audit_status

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "sft/scripts/prepare_scoped_sft_candidate.py"
spec = importlib.util.spec_from_file_location("prepare_scope_candidate", MODULE_PATH)
producer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(producer)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def row(*, sample="row-a", split="train", family="e" * 64, decision="candidate", source_id="toy",
        revision="a" * 40, source="toy/repo", use="sft_math", tool_schema=None):
    metadata = {
        "source_id": source_id, "use": use, "selected_curriculum": "8k",
        "source_file": "fixture.jsonl", "source_row": 0, "source_asset_sha256": "f" * 64,
        "task": "math", "language": "en", "token_count": 17, "assistant_target_tokens": 4,
        "quality": {"decision": decision, "reasons": []},
        "curation": {"shuffle_key": ("1" if sample == "row-a" else "2") * 64,
                     "canonical_question_sha256": family},
    }
    if tool_schema is not None:
        metadata["source_tool_schemas"] = tool_schema
    sample_id = hashlib.sha256(sample.encode()).hexdigest()
    return {"schema_version": "yuformer-posttrain-v1", "sample_id": sample_id, "source": source,
            "source_revision": revision, "license": "MIT", "split": split,
            "messages": [{"role": "user", "content": "question"},
                         {"role": "assistant", "content": "answer"}], "metadata": metadata}


def fixture(tmp, records=None, *, parent_rows_override=None, scope_splits=None, tokenizer_raw=b"synthetic tokenizer fixture\n"):
    tokenizer_sha = hashlib.sha256(tokenizer_raw).hexdigest()
    records = records or [row()]
    root = Path(tmp)
    parent_dir = root / "parent"
    outputs = {}
    candidate_inputs = {"tokenizer": tokenizer_raw}
    grouped = {}
    for record in records:
        grouped.setdefault((record["split"], record["metadata"]["source_id"]), []).append(record)
    for (split, source_id), split_records in grouped.items():
        rel = f"sft/8k/{split}/{source_id}/part-00000.jsonl"
        shard = parent_dir / rel
        shard.parent.mkdir(parents=True, exist_ok=True)
        shard_raw = b"".join(producer.canonical_bytes(r) + b"\n" for r in split_records)
        shard.write_bytes(shard_raw)
        candidate_inputs["parent_shard:" + rel] = shard_raw
        outputs[rel] = {"file": rel,
            "rows": len(split_records) if parent_rows_override is None else parent_rows_override,
            "bytes": len(shard_raw), "sha256": hashlib.sha256(shard_raw).hexdigest()}
    parent_status = {"status": "CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE",
                     "tokenizer_sha256": tokenizer_sha, "inputs": [], "source_pins": {},
                     "counts": {}, "outputs": outputs}
    parent_status_path = parent_dir / "curation_status.json"
    parent_status, parent_raw, parent_sha = write_bound_status(
        parent_status_path, ROOT, parent_status, "curation", inputs=candidate_inputs)
    audit_path = root / "audit.json"
    reservation_dir = root / "reservation"
    reservation_dir.mkdir(parents=True, exist_ok=True)
    reservation_path = reservation_dir / "reservation_status.json"
    roster_path = reservation_dir / "synthetic-roster.jsonl"
    roster_raw = b'{"sample_id":"synthetic-reserved"}\n'
    roster_path.write_bytes(roster_raw)
    reservation, reservation_raw, reservation_sha = write_bound_status(
        reservation_path, ROOT,
        {"status": "PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE",
         "output": {"sha256": hashlib.sha256(roster_raw).hexdigest(), "file": roster_path.name}},
        "question_reservation", inputs={"synthetic_roster": roster_raw})
    audit, audit_raw, _ = make_audit_status(
        ROOT, tokenizer_raw=tokenizer_raw, candidate_status=parent_status,
        candidate_raw=parent_raw, candidate_path="parent/curation_status.json",
        reservation_status=reservation, reservation_raw=reservation_raw,
        reservation_path="reservation/reservation_status.json", audit_path=audit_path,
        fixture_payload=b"synthetic audit input\n")
    audit_sha = hashlib.sha256(audit_raw).hexdigest()
    roster_sha = hashlib.sha256(roster_raw).hexdigest()
    family_path = root / "family.json"
    family_sha = dump(family_path, {"schema_version": producer.FAMILY_SCHEMA,
        "status": "PASS_GLOBAL_FAMILY_SPLIT_NOT_TRAINING_RELEASE",
        "parent_curation_status_sha256": parent_sha, "parent_audit_sha256": audit_sha,
        "reservation_status_sha256": reservation_sha, "reservation_roster_sha256": roster_sha,
        "cross_split_families": 0, "train_cross_branch_families": 0,
        "coverage": "FULL_PARENT_SELECTED_POOL"})
    scope_path = root / "scope.json"
    scope_sha = dump(scope_path, {"schema_version": "yuformer-sft-scope-request-v1", "scope_id": "synthetic",
        "branch": "sft", "stage": "8k", "splits": scope_splits or ["train"],
        "max_selected_rows": 20, "max_input_rows": 100, "max_input_bytes": 1 << 20,
        "sources": [{"source_id": "toy", "source": "toy/repo", "source_revision": "a" * 40,
                     "use": "sft_math", "source_asset_sha256s": ["f" * 64]}]})
    return {"scope_path": scope_path, "scope_sha256": scope_sha,
            "parent_status_path": parent_status_path, "parent_status_sha256": parent_sha,
            "parent_audit_path": audit_path, "parent_audit_sha256": audit_sha,
            "reservation_status_path": reservation_path, "reservation_status_sha256": reservation_sha,
            "family_evidence_path": family_path, "family_evidence_sha256": family_sha,
            "output_dir": root / "scoped"}


def run(args):
    return producer.produce(**args)


class ScopedProducerTests(unittest.TestCase):
    def test_standalone_cli_help_needs_no_external_pythonpath(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH", None)
        result = subprocess.run(["/usr/bin/python3", str(MODULE_PATH), "--help"],
            env=env, capture_output=True, text=True, timeout=20, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--blocker-registry", result.stdout)

    def test_small_scope_is_consumable_candidate_status_and_preserves_row(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td)
            status = run(args)
            self.assertEqual(status["status"], "CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE")
            self.assertEqual(status["counts"], {"selected_sft_train": 1})
            self.assertEqual(status["release_gates"], {k: "OPEN" for k in
                ("review", "quarantine", "teacher", "history_supervision", "split_contamination", "use_rights")})
            rel = next(iter(status["outputs"]))
            selected = json.loads((args["output_dir"] / rel).read_text())
            self.assertEqual(selected["split"], "train")
            self.assertEqual(selected["messages"], row()["messages"])
            self.assertTrue((args["output_dir"] / "scope_completion.json").is_file())

    def test_rows_outside_exact_source_use_are_filtered(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td, [row(), row(sample="row-b", use="sft_code"),
                                row(sample="row-c", source_id="other", source="other/repo")])
            status = run(args)
            self.assertEqual(status["counts"]["selected_sft_train"], 1)

    def test_selected_source_with_unpinned_revision_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td, [row(revision="b" * 40)])
            with self.assertRaises(ValueError):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_duplicate_sample_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            first, second = row(), row(sample="row-b")
            second["sample_id"] = first["sample_id"]
            args = fixture(td, [first, second])
            with self.assertRaises(ValueError):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_stale_parent_audit_pin_rejected_without_completion_status(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td)
            args["parent_audit_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_review_row_is_not_selected_or_promoted(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td, [row(decision="review")])
            with self.assertRaises(ValueError):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_parent_count_drift_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td, parent_rows_override=2)
            with self.assertRaises(ValueError):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_selected_family_cannot_cross_train_and_heldout(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td, [row(), row(sample="row-b", split="validation")],
                            scope_splits=["train", "validation"])
            with self.assertRaises(ValueError):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_source_selector_uses_metadata_paths_and_bounds_input_scan(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td)
            scope = json.loads(args["scope_path"].read_text())
            scope["max_input_bytes"] = 1
            args["scope_sha256"] = dump(args["scope_path"], scope)
            with self.assertRaises(ValueError):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td)
            args["output_dir"].mkdir()
            with self.assertRaises(FileExistsError):
                run(args)

    def test_tool_schema_requires_recipe_pin_and_keeps_packer_recount_boundary(self):
        schema = [{"type": "function", "function": {"name": "f", "parameters":
                  {"type": "object", "properties": {}}}}]
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td, [row(tool_schema=schema)])
            with self.assertRaises(ValueError):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_tool_schema_fake_hash_binding_is_rejected_even_with_source_sha(self):
        schema = [{"type": "function", "function": {"name": "f", "parameters":
                  {"type": "object", "properties": {}}}}]
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td, [row(tool_schema=schema)])
            tool_source = Path(td) / "tool_context.py"
            tool_source.write_bytes((ROOT / "sft/src/yuformer_sft/tool_context.py").read_bytes())
            scope = json.loads(args["scope_path"].read_text())
            scope["tool_context_binding"] = {"name": "yuformer-tool-context-record-to-messages-v5",
                                              "hash_kind": "canonical_recipe_spec_sha256", "sha256": "9" * 64}
            scope["tool_context_source_sha256"] = hashlib.sha256(tool_source.read_bytes()).hexdigest()
            args["scope_sha256"] = dump(args["scope_path"], scope)
            args["tool_context_source"] = tool_source
            with self.assertRaisesRegex(ValueError, "recipe binding"):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())


if __name__ == "__main__":
    unittest.main()

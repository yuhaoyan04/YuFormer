"""Targeted real build_packs -> release gate -> PackedSFTDataLoader fixture.

All rows and evidence are synthetic. PASS-shaped receipts here exercise schema
and wiring only; they are not semantic review or training-release evidence.
"""
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "model/src"),
    str(ROOT / "tokenizer/src"),
    str(ROOT / "pretrain/backends/torchtitan"),
    str(ROOT / "sft/src"),
    str(ROOT / "sft/backends/torchtitan"),
]
from test_packing import FixtureTokenizer
import yuformer_sft.offline_dataset as offline_dataset
from yuformer_sft.offline_dataset import build_packs, file_sha
from yuformer_sft.release_gate import (
    GATE_EVIDENCE_SCHEMA,
    REQUIRED_POLICIES,
    RELEASE_SCHEMA,
    SOURCE_EVIDENCE_SCHEMA,
    RECIPE_BINDING,
    _identity_sha256,
)
from lineage_test_fixtures import make_materialized_input_identity, make_release_parent_bundle
from yuformer_sft_ext.data import PackedSFTDataLoader


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _row(sample_id):
    return {
        "sample_id": sample_id,
        "split": "train",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ],
        "metadata": {
            "use": "sft",
            "quality": {"decision": "candidate"},
            "source_asset_sha256": "e" * 64,
        },
    }


def _registry(path, blocked_sample_id):
    value = {
        "schema_version": 1,
        "status": "REVIEW_BLOCKER_ANNOTATIONS_NOT_TRAINING_RELEASE",
        "registry_id": "synthetic-release-gate-fixture-v1",
        "source_output_sha256": "a" * 64,
        "records": [{
            "decision": "review",
            "positive_supervision": "EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED",
            "sample_id_sha256": _sha(blocked_sample_id.encode("utf-8")),
            "normalized_line_ordinal_1based": 1,
            "normalized_byte_offset": 0,
            "normalized_line_bytes": 2,
            "normalized_line_sha256": "b" * 64,
        }],
    }
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")))
    return value, file_sha(path)


def _issue_synthetic_release(pack_dir, registry_path, registry, release_path, *, omit_gate=None):
    manifest_path = pack_dir / "manifest.json"
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    packed_sha = _sha(manifest_raw)
    identity_sha = _identity_sha256(manifest["input_identity"])
    roster_entry = manifest["audit_files"]["pack_records.jsonl"]
    roster_path = pack_dir / "pack_records.jsonl"
    roster_raw = roster_path.read_bytes()
    scope = {
        "input_identity_sha256": identity_sha,
        "split": manifest["split"],
        "stage": manifest["input_identity"].get("stage"),
        "packed_record_count": manifest["counts"]["records"],
        "source_asset_sha256s": manifest["source_asset_sha256s"],
        "training_uses": manifest["training_uses"],
    }
    coverage = {
        "status": "COMPLETE_PACKED_ROSTER",
        "packed_record_count": manifest["counts"]["records"],
        "pack_records_sha256": roster_entry["sha256"],
    }
    gates = {}
    for name, policy in REQUIRED_POLICIES.items():
        artifact = release_path.parent / (name + "-synthetic-method.bin")
        artifact_bytes = ("fixture-only:" + name).encode("ascii")
        artifact.write_bytes(artifact_bytes)
        method = {
            "kind": ("full_population_source_verifier" if name in {
                "label_correctness", "instruction_adherence"} else "full_population_deterministic"),
            "description": "synthetic binding fixture only; no semantic truth claim",
            "method_sha256": _sha(artifact_bytes),
        }
        gate_coverage = {
            "status": "COMPLETE_SELECTED_SCOPE",
            "records_covered": manifest["counts"]["records"],
            "population_sha256": roster_entry["sha256"],
            "unresolved_selected": 0,
            "held_out_unresolved": 0,
            "held_out_scope_sha256": "9" * 64,
        }
        if name in {"label_correctness", "instruction_adherence"}:
            gate_coverage["semantic_turn_coverage"] = {
                "schema_version": "yuformer-sft-semantic-turn-coverage-v1",
                "scope": "ALL_ASSISTANT_TURNS_INCLUDING_HISTORY",
                "selection": "FULL_POPULATION_NO_SAMPLING",
                "records_covered": manifest["counts"]["records"],
                "assistant_turns_total": manifest["counts"]["assistant_turns"],
                "assistant_turns_covered": manifest["counts"]["assistant_turns"],
                "assistant_turns_unverified": 0,
                "incorrect_assistant_turns": 0,
                "constraint_violating_assistant_turns": 0,
                "sampled_records": 0,
            }
        source_receipt = {
            "schema_version": SOURCE_EVIDENCE_SCHEMA,
            "gate": name,
            "status": "PASS",
            "policy": policy,
            "input_identity_sha256": identity_sha,
            "selected_scope": scope,
            "population_sha256": roster_entry["sha256"],
            "coverage": gate_coverage,
            "method": method,
            "source_artifact": {"path": artifact.name, "sha256": _sha(artifact_bytes)},
        }
        source_path = release_path.parent / (name + "-synthetic-source.json")
        source_path.write_text(json.dumps(source_receipt, sort_keys=True, separators=(",", ":")))
        evidence = {
            "schema_version": GATE_EVIDENCE_SCHEMA,
            "gate": name,
            "status": "PASS",
            "policy": policy,
            "input_identity_sha256": identity_sha,
            "selected_scope": scope,
            "method": method,
            "population": {
                "input_identity_sha256": identity_sha,
                "record_count": manifest["counts"]["records"],
                "population_sha256": roster_entry["sha256"],
            },
            "coverage": gate_coverage,
            "remaining_limitations": ["synthetic fixture; no semantic truth claim"],
            "source_receipts": [{"path": source_path.name, "sha256": file_sha(source_path)}],
        }
        evidence_path = release_path.parent / (name + "-synthetic-evidence.json")
        evidence_path.write_text(json.dumps(evidence, sort_keys=True, separators=(",", ":")))
        gates[name] = {
            "status": "PASS",
            "policy": policy,
            "input_identity_sha256": identity_sha,
            "evidence": {"path": evidence_path.name, "sha256": file_sha(evidence_path)},
        }
    if omit_gate:
        gates.pop(omit_gate)
    release = {
        "schema_version": RELEASE_SCHEMA,
        "status": "PASS",
        "packed_manifest_sha256": packed_sha,
        "split": manifest["split"],
        "scope": scope,
        "coverage": coverage,
        "blocker_registry": {
            "path": registry_path.name,
            "sha256": file_sha(registry_path),
            "registry_id": registry["registry_id"],
            "source_output_sha256": registry["source_output_sha256"],
        },
        "gates": gates,
    }
    release_path.write_text(json.dumps(release, sort_keys=True, separators=(",", ":")))
    return packed_sha


def _pack_one(tmp_path, sample_id="safe-id", record=None):
    registry_path = tmp_path / "registry.json"
    registry, registry_sha = _registry(registry_path, "blocked-id")
    tokenizer_raw = b"synthetic FixtureTokenizer identity for source-lineage fixture"
    tokenizer_sha = _sha(tokenizer_raw)
    parents_dir = tmp_path / "lineage-parents"
    parents_dir.mkdir()
    parents = make_release_parent_bundle(ROOT, parents_dir, tokenizer_raw)
    identity = make_materialized_input_identity(
        ROOT,
        candidate_status=parents["candidate_status"],
        candidate_raw=parents["candidate_raw"],
        candidate_path=parents["candidate_path"],
        audit_status=parents["audit_status"],
        audit_raw=parents["audit_raw"],
        audit_path=parents["audit_path"],
        reservation_status=parents["reservation_status"],
        reservation_raw=parents["reservation_raw"],
        tokenizer_raw=tokenizer_raw,
        recipe_binding=RECIPE_BINDING,
        base_identity={
            "stage": "8k",
            "split": "train",
            "fixture": "synthetic",
            "release_blocker_registry_sha256": registry_sha,
        },
    )
    pack_dir = tmp_path / "packs"
    manifest = build_packs(
        [record if record is not None else _row(sample_id)], pack_dir,
        tokenizer=FixtureTokenizer(), tokenizer_sha256=tokenizer_sha,
        input_identity=identity, seq_len=64, alignment_packs=1, split="train",
        blocker_registry_path=registry_path, blocker_registry_sha256=registry_sha,
    )
    return pack_dir, registry_path, registry, manifest


def _loader(pack_dir, release_path, seq_len=64):
    manifest_path = pack_dir / "manifest.json"
    config = PackedSFTDataLoader.Config(
        manifest=str(manifest_path),
        manifest_sha256=file_sha(manifest_path),
        qualification_only=False,
        release_manifest=str(release_path),
        infinite=False,
    )
    return PackedSFTDataLoader(
        config, dp_world_size=1, dp_rank=0, tokenizer=FixtureTokenizer(),
        seq_len=seq_len, local_batch_size=1,
    )


def test_actual_builder_registry_pack_loader_targets_and_cursor_roundtrip(tmp_path):
    pack_dir, registry_path, registry, manifest = _pack_one(tmp_path)
    release_path = tmp_path / "release.json"
    _issue_synthetic_release(pack_dir, registry_path, registry, release_path)
    loader = _loader(pack_dir, release_path)
    values, labels = next(iter(loader))
    assert labels.shape == (1, 64)
    assert bool((labels != -100).any())
    assert bool((labels == 0).any())  # EOS=0 is supervised by the real packer.
    assert values["input"].shape == labels.shape
    assert manifest["counts"]["assistant_turns"] == 1
    roster_row = json.loads((pack_dir / "pack_records.jsonl").read_text().splitlines()[0])
    assert roster_row["assistant_turn_counts"] == [1]
    cursor = loader.state_dict()
    assert cursor["consumed_global_packs"] == 1
    restored = _loader(pack_dir, release_path)
    restored.load_state_dict(cursor)
    with pytest.raises(StopIteration):
        next(iter(restored))


def test_actual_builder_and_eight_gate_verifier_bind_every_assistant_history_turn(tmp_path):
    record = _row("multi-turn-id")
    record["messages"] = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "r"},
        {"role": "assistant", "content": "b"},
    ]
    pack_dir, registry_path, registry, manifest = _pack_one(
        tmp_path, sample_id="multi-turn-id", record=record,
    )
    assert manifest["counts"]["assistant_turns"] == 2
    roster_row = json.loads((pack_dir / "pack_records.jsonl").read_text().splitlines()[0])
    assert roster_row["sample_ids"] == ["multi-turn-id"]
    assert roster_row["assistant_turn_counts"] == [2]
    release_path = tmp_path / "release.json"
    _issue_synthetic_release(pack_dir, registry_path, registry, release_path)
    loader = _loader(pack_dir, release_path)
    next(iter(loader))


def test_actual_builder_rejects_blocked_candidate_and_registry_identity_mismatch(tmp_path):
    registry_path = tmp_path / "registry.json"
    _, registry_sha = _registry(registry_path, "blocked-id")
    base_identity = {"stage": "8k", "split": "train", "fixture": "synthetic"}
    with pytest.raises(ValueError, match="input identity must bind the exact blocker registry"):
        build_packs(
            [_row("safe-id")], tmp_path / "wrong-identity", tokenizer=FixtureTokenizer(),
            tokenizer_sha256="c" * 64,
            input_identity={**base_identity, "release_blocker_registry_sha256": "d" * 64},
            seq_len=64, alignment_packs=1, split="train",
            blocker_registry_path=registry_path, blocker_registry_sha256=registry_sha,
        )
    assert not (tmp_path / "wrong-identity").exists()
    identity = {**base_identity, "release_blocker_registry_sha256": registry_sha}
    with pytest.raises(ValueError, match="exact sample is blocked"):
        build_packs(
            [_row("blocked-id")], tmp_path / "blocked-candidate", tokenizer=FixtureTokenizer(),
            tokenizer_sha256="c" * 64, input_identity=identity, seq_len=64,
            alignment_packs=1, split="train", blocker_registry_path=registry_path,
            blocker_registry_sha256=registry_sha,
        )


def test_production_loader_rechecks_blocked_roster_and_missing_gate(tmp_path):
    pack_dir, registry_path, registry, _ = _pack_one(tmp_path)
    manifest_path = pack_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    roster_path = pack_dir / "pack_records.jsonl"
    roster = json.loads(roster_path.read_text())
    roster["sample_ids"] = ["blocked-id"]
    roster_path.write_text(json.dumps(roster, sort_keys=True) + "\n")
    manifest["audit_files"]["pack_records.jsonl"] = {
        "bytes": roster_path.stat().st_size,
        "sha256": file_sha(roster_path),
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
    blocked_release = tmp_path / "blocked-release.json"
    _issue_synthetic_release(pack_dir, registry_path, registry, blocked_release)
    with pytest.raises(ValueError, match="exact sample is blocked"):
        _loader(pack_dir, blocked_release)

    # Rebuild an unmodified clean pack to exercise missing-gate refusal at the
    # actual production loader boundary.
    clean_root = tmp_path / "clean"
    clean_root.mkdir()
    clean_pack, clean_registry_path, clean_registry, _ = _pack_one(clean_root)
    missing_gate_release = clean_root / "missing-gate.json"
    _issue_synthetic_release(clean_pack, clean_registry_path, clean_registry,
                             missing_gate_release, omit_gate="history_supervision")
    with pytest.raises(ValueError, match="complete exact gate set"):
        _loader(clean_pack, missing_gate_release)


class _TrackedFile:
    def __init__(self, wrapped, close_error=None):
        self.wrapped = wrapped
        self.close_error = close_error

    @property
    def closed(self):
        return self.wrapped.closed

    def close(self):
        self.wrapped.close()
        if self.close_error is not None:
            raise self.close_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __getattr__(self, name):
        return getattr(self.wrapped, name)


class _TrackedConnection:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.closed = False

    def close(self):
        self.wrapped.close()
        self.closed = True

    def __getattr__(self, name):
        return getattr(self.wrapped, name)


def test_blocked_builder_failure_closes_owned_streams_and_iterator_but_keeps_partial(tmp_path, monkeypatch):
    registry_path = tmp_path / "registry.json"
    registry, registry_sha = _registry(registry_path, "blocked-id")
    output = tmp_path / "failed-partial"
    identity = {
        "stage": "8k",
        "split": "train",
        "fixture": "synthetic",
        "release_blocker_registry_sha256": registry_sha,
    }
    original_open = Path.open
    opened = []

    def tracked_open(path, *args, **kwargs):
        wrapped = original_open(path, *args, **kwargs)
        close_error = OSError("synthetic close failure") if Path(wrapped.name).name == "tokens.u32" else None
        handle = _TrackedFile(wrapped, close_error=close_error)
        opened.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", tracked_open)
    original_connect = offline_dataset.sqlite3.connect
    connections = []

    def tracked_connect(*args, **kwargs):
        connection = _TrackedConnection(original_connect(*args, **kwargs))
        connections.append(connection)
        return connection

    monkeypatch.setattr(offline_dataset.sqlite3, "connect", tracked_connect)
    closed_iterator = []

    def rows():
        try:
            yield _row("blocked-id")
        finally:
            closed_iterator.append(True)

    with pytest.raises(ValueError, match="exact sample is blocked") as caught:
        build_packs(
            rows(), output, tokenizer=FixtureTokenizer(), tokenizer_sha256="c" * 64,
            input_identity=identity, seq_len=64, alignment_packs=1, split="train",
            blocker_registry_path=registry_path, blocker_registry_sha256=registry_sha,
        )
    assert closed_iterator == [True]
    assert any("OSError: synthetic close failure" in note for note in getattr(caught.value, "__notes__", []))
    assert opened and all(handle.closed for handle in opened)
    assert len(connections) == 1 and connections[0].closed
    assert output.is_dir()  # preserve the failed partial for diagnosis
    assert not (output / "manifest.json").exists()


def test_packer_initialization_failure_closes_prior_sqlite_and_file_handles(tmp_path, monkeypatch):
    registry_path = tmp_path / "registry.json"
    registry, registry_sha = _registry(registry_path, "blocked-id")
    identity = {
        "stage": "8k",
        "split": "train",
        "fixture": "synthetic",
        "release_blocker_registry_sha256": registry_sha,
    }
    output = tmp_path / "initialization-partial"
    original_open = Path.open
    opened = []

    def fail_roster_open(path, *args, **kwargs):
        if path.name == "pack_records.jsonl":
            raise OSError("synthetic failure opening roster")
        handle = _TrackedFile(original_open(path, *args, **kwargs))
        opened.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", fail_roster_open)
    original_connect = offline_dataset.sqlite3.connect
    connections = []

    def tracked_connect(*args, **kwargs):
        connection = _TrackedConnection(original_connect(*args, **kwargs))
        connections.append(connection)
        return connection

    monkeypatch.setattr(offline_dataset.sqlite3, "connect", tracked_connect)
    with pytest.raises(OSError, match="synthetic failure opening roster"):
        build_packs(
            [_row("safe-id")], output, tokenizer=FixtureTokenizer(), tokenizer_sha256="c" * 64,
            input_identity=identity, seq_len=64, alignment_packs=1, split="train",
            blocker_registry_path=registry_path, blocker_registry_sha256=registry_sha,
        )
    assert opened and all(handle.closed for handle in opened)
    assert len(connections) == 1 and connections[0].closed
    assert output.is_dir()
    assert not (output / "manifest.json").exists()

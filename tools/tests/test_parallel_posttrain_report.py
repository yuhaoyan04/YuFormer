"""Small fail-closed fixtures for the additive parallel post-train report."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tools import export_parallel_posttrain_progress as report


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_controller(root: Path) -> dict:
    attempt = root / report.CONTROLLER_REL.parent
    attempt.mkdir(parents=True)
    stages = {}
    for name in report.EXPECTED_STAGES:
        log = attempt / f"{name.lower()}.log"
        log.write_text("PASS fixture\n")
        stages[name] = {
            "status": "PASS_ACTUAL_CHILD_EXIT0",
            "returncode": 0,
            "log": str(log),
            "log_sha256": digest(log),
            "command": ["fixture", name],
        }
    return {
        "status": report.CONTROLLER_STATUS,
        "returncode": 0,
        "stages": stages,
    }


def test_running_or_nonzero_controller_cannot_publish_success(tmp_path: Path) -> None:
    controller = make_controller(tmp_path)
    controller["status"] = "RUNNING"
    with pytest.raises(ValueError, match="terminal PASS"):
        report.validate_controller_stages(tmp_path, controller)
    controller["status"] = report.CONTROLLER_STATUS
    controller["returncode"] = 2
    with pytest.raises(ValueError, match="terminal PASS"):
        report.validate_controller_stages(tmp_path, controller)


def test_nonzero_stage_and_incomplete_roster_fail_closed(tmp_path: Path) -> None:
    controller = make_controller(tmp_path)
    name = report.EXPECTED_STAGES[0]
    controller["stages"][name]["returncode"] = 1
    with pytest.raises(ValueError, match="stage is not terminal PASS"):
        report.validate_controller_stages(tmp_path, controller)
    controller = make_controller(tmp_path / "other")
    controller["stages"].pop(name)
    with pytest.raises(ValueError, match="roster"):
        report.validate_controller_stages(tmp_path / "other", controller)


def test_stale_or_hash_damaged_stage_log_is_rejected(tmp_path: Path) -> None:
    controller = make_controller(tmp_path)
    stage = controller["stages"][report.EXPECTED_STAGES[1]]
    Path(stage["log"]).write_text("damaged\n")
    with pytest.raises(ValueError, match="log hash/path mismatch"):
        report.validate_controller_stages(tmp_path, controller)


def test_stale_source_pin_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "pinned.py"
    source.write_text("version = 1\n")
    expected = digest(source)
    source.write_text("version = 2\n")
    with pytest.raises(ValueError, match="source pin mismatch"):
        report.verify_source_pins(tmp_path, {"pinned.py": expected}, "fixture")


def test_historical_pack_receipts_keep_their_dates_and_scope(tmp_path: Path) -> None:
    origin_path = tmp_path / report.HISTORICAL_PACKS["pack_origin"]
    pilot_path = tmp_path / report.HISTORICAL_PACKS["pilot_pack_origins"]
    origin_path.parent.mkdir(parents=True)
    pilot_path.parent.mkdir(parents=True, exist_ok=True)
    origin_path.write_text(json.dumps({
        "status": "ALL_SIX_ORIGIN_AUDITS_COMPLETE_NOT_RECIPE_OR_RELEASE",
        "checked_at": "2026-12-07T01:40:06Z",
        "completed_stages": 6,
        "expected_stages": 6,
        "results": {"8k_train": {"checked_at": "2026-12-06T20:00:00Z",
                                   "status": "PASS_ORIGIN",
                                   "result": {"split": "train", "stage": "8k", "manifest_sha256": "old-origin-sha"},
                                   "source_pins": {"old-source.py": "historical-source-sha"},
                                   "remaining_gates": ["recipe"]}},
    }))
    pilot_path.write_text(json.dumps({
        "status": "ACTUAL_ALL_THREE_WHOLE_RECORD_PILOT_PACKS_AND_SIX_ORIGINAL_SOURCE_AUDITS_COMPLETE_NOT_MODEL_RECIPE_RELEASE",
        "checked_at": "2026-12-06T23:55:34Z",
        "completed_independent_phase_audits": 6,
        "final_data_release_issued": False,
        "final_recipe_frozen": False,
        "source_record_index_digest_inherited_not_rehashed": "historic-index-sha",
        "source_selection_proof_sha256": "historic-selection-sha",
        "totals_per_variant": {"natural_control_250m": {"records": 1}},
        "variants": {"natural_control_250m": {"8k": {
            "manifest_path": "/historical/manifest.json", "manifest_sha256": "pilot-sha",
            "producer": {"path": "/historical/producer.json", "sha256": "producer-sha"},
            "independent_audit": {"path": "/historical/audit.json", "sha256": "audit-sha"},
            "context": 8192, "num_packs": 1, "optimizer_updates_per_single_pass": 1,
            "sample_ids_repeated_between_phases": 0, "counts": {"records": 1},
        }}},
    }))
    snapshot = report._historical_pack_summary(tmp_path)
    assert "HISTORICAL_ONLY" in snapshot["scope"]
    assert snapshot["pack_origin"]["checked_at"] == "2026-12-07T01:40:06Z"
    assert snapshot["whole_record_pilot_packs"]["checked_at"] == "2026-12-06T23:55:34Z"
    phase = snapshot["whole_record_pilot_packs"]["phase_origin_receipts"]["natural_control_250m"]["8k"]
    assert phase["manifest_sha256"] == "pilot-sha"
    assert phase["independent_audit"]["sha256"] == "audit-sha"
    assert snapshot["whole_record_pilot_packs"]["final_recipe_frozen"] is False


def test_current_receipt_roster_does_not_relabel_old_pack_or_rl_closure() -> None:
    current_paths = {path for path, _status in report.RECEIPTS.values()}
    assert not current_paths.intersection(report.HISTORICAL_PACKS.values())
    assert all(Path(path).name != "rl_current_closure_after_sft_update_20261206_v1.json" for path in current_paths)
    assert any(Path(path).name == "posttrain-cpu-tests-20261209-v31.json" for path in current_paths)


def test_reused_prior_proofs_are_not_reported_as_failures(tmp_path: Path) -> None:
    for version, failed_stage in zip((28, 29, 30), ("RUST", "SUITE", "SUITE")):
        path = tmp_path / report.PRIOR_ATTEMPTS[(version - 28)]
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "status": "FAIL_ATTEMPT",
            "stages": {
                failed_stage: {"status": "FAIL_ACTUAL_CHILD_EXIT_NONZERO", "returncode": 2, "log_sha256": "bad"},
                "REUSED_NARROW_PROOFS": {"status": "REUSED_PRIOR_ACTUAL_SUCCESSES_NOT_RERUN", "returncode": None},
            },
        }))
    attempts = report._prior_failed_attempts(tmp_path)
    assert all([stage["stage"] for stage in attempt["failed_stages"]] == [
        "RUST" if index == 0 else "SUITE"
    ] for index, attempt in enumerate(attempts))


def test_eos_bridge_validates_actual_receipt_shape_and_narrow_scope(tmp_path: Path) -> None:
    def add(relative: str, content: str) -> tuple[str, str]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return relative, digest(path)

    tool_path, tool_sha = add("tools/eos.py", "tool")
    test_path, test_sha = add("tools/test_eos.py", "test")
    packing_path, packing_sha = add("sft/src/packing.py", "packing")
    publisher_path, publisher_sha = add("sft/src/publication.py", "publisher")
    publisher_test_path, publisher_test_sha = add("sft/tests/test_publication.py", "publisher test")
    old_source_path, old_source_sha = add("sft/src/old.py", "historical")
    tokenizer_path, tokenizer_sha = add("tokenizer.json", "tokenizer")
    rust_path, rust_sha = add("tokenizers.so", "rust")
    good = {
        "status": "PASS_EOS_GUARD_COMPATIBILITY_NARROW_NOT_REENCODING",
        "scope": "Narrow. no old pack bytes, databases, or arrays are rescanned or re-encoded.",
        "baseline": {"sha256": "old-pack-module"},
        "tool": {"path": tool_path, "sha256": tool_sha},
        "test": {"path": test_path, "sha256": test_sha},
        "current_packing": {"path": packing_path, "sha256": packing_sha},
        "receipt_publisher": {"path": publisher_path, "sha256": publisher_sha,
                               "test_path": publisher_test_path, "test_sha256": publisher_test_sha},
        "pilot_history": {"historical_packing_sha256": "old-pack-module",
                          "other_historical_sources_verified": {old_source_path: old_source_sha}},
        "tokenizer_probe": {"eos_id": 0, "packing_module_sha256": packing_sha,
                            "tokenizer_json": tokenizer_path, "tokenizer_json_sha256": tokenizer_sha,
                            "rust_extension_path": rust_path, "rust_extension_sha256": rust_sha},
    }
    report.validate_narrow_eos(tmp_path, good)
    bad = {**good, "scope": "all historical packs re-encoded under current format"}
    with pytest.raises(ValueError, match="no-reencoding"):
        report.validate_narrow_eos(tmp_path, bad)


def test_build_snapshot_mock_success_keeps_receipt_wiring_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    controller = make_controller(tmp_path)
    core_path, _ = report.RECEIPTS["core_cpu_suite"]
    eos_path = "data/posttrain/qualifications/eos-fixture.json"
    core_sha = "a" * 64
    controller.update({
        "core_qualification": str(tmp_path / core_path),
        "core_qualification_sha256": core_sha,
        "compatibility_receipt": str(tmp_path / eos_path),
        "compatibility_receipt_sha256": "b" * 64,
    })
    receipts = {}
    for key, (relative, status) in report.RECEIPTS.items():
        receipts[(tmp_path / relative).resolve()] = ({
            "status": status, "returncode": 0, "checked_at": "fixture", "scope": "fixture",
            "source_pins": {}, "passed": 418 if key == "core_cpu_suite" else 21 if key == "durable_driver_21" else None,
            "included_subtests": 3 if key == "core_cpu_suite" else 0,
        }, core_sha if key == "core_cpu_suite" else f"{len(receipts) + 1:064x}")
    stage_keys = {"native_online": "NATIVE_ONLINE", "durable_online": "DURABLE_ONLINE",
                  "zero_infra_recovery": "ZERO_INFRA_RECOVERY", "prefill_reuse": "PREFILL_REUSE"}
    for key, stage_name in stage_keys.items():
        receipts[(tmp_path / report.RECEIPTS[key][0]).resolve()][0]["current_integration_stage"] = dict(controller["stages"][stage_name])
    eos = {"status": "PASS_EOS_GUARD_COMPATIBILITY_NARROW_NOT_REENCODING",
           "scope": "no old pack bytes, databases, or arrays are rescanned or re-encoded",
           "baseline": {"sha256": "old"}, "pilot_history": {"historical_packing_sha256": "old"}}
    json_values = {(tmp_path / report.CONTROLLER_REL).resolve(): (controller, "c" * 64),
                   (tmp_path / eos_path).resolve(): (eos, "b" * 64),
                   **receipts}
    monkeypatch.setattr(report, "read_json", lambda path: json_values[Path(path).resolve()])
    monkeypatch.setattr(report, "verify_source_pins", lambda root, pins, owner: {})
    monkeypatch.setattr(report, "validate_narrow_eos", lambda root, value: None)
    monkeypatch.setattr(report, "_candidate_snapshot", lambda *args: {"status": "review fixture"})
    monkeypatch.setattr(report, "_historical_pack_summary", lambda *args: {"scope": "historic fixture"})
    monkeypatch.setattr(report, "_prior_failed_attempts", lambda *args: [])

    def fake_sha(path: Path) -> str:
        path = Path(path).resolve()
        if path == (tmp_path / core_path).resolve():
            return core_sha
        for stage in controller["stages"].values():
            if path == Path(stage["log"]).resolve():
                return stage["log_sha256"]
        return "d" * 64

    monkeypatch.setattr(report, "sha256_file", fake_sha)
    snapshot = report.build_snapshot(tmp_path)
    assert snapshot["current_receipts"]["core_cpu_suite"]["returncode"] == 0
    assert snapshot["current_receipts"]["core_cpu_suite"]["included_subtests"] == 3
    assert snapshot["current_receipts"]["durable_driver_21"]["passed"] == 21
    assert snapshot["current_receipts"]["native_online"]["current_integration_stage"]["status"] == "PASS_ACTUAL_CHILD_EXIT0"

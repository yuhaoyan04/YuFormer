"""Small fail-closed fixtures for the additive parallel post-train report."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import copy

import pytest

from tools import export_parallel_posttrain_progress as report


BUNDLE_REL = "tools/configs/posttrain_iteration_20261209_v32.json"


def write_json(root: Path, relative: str, value: dict) -> tuple[Path, str]:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    return path, digest(path)


def make_v32_bundle_fixture(root: Path) -> tuple[dict, Path, dict]:
    config_source = Path(__file__).resolve().parents[1] / "configs/posttrain_iteration_20261209_v32.json"
    bundle = json.loads(config_source.read_text())
    bundle = copy.deepcopy(bundle)
    bundle["core"]["minimum_actual_passed"] = 1  # Tiny fixture has7 actual tests, not the production431 lower bound.
    native_basetemp = root / "scratch/current-full-suite"
    for lane in ("sft", "rl"):
        bundle["native_current"][lane]["pytest_basetemp"] = str(native_basetemp)
    # Use tiny fixture assets while preserving all bundle verification paths.
    for name, raw, out, receipt, sample in (
        ("toolace", b"toolace fixture source\n", b"toolace review\n",
         "data/raw/posttrain_research_20261209/review/toolace/toolace-review-v2.status.json",
         "data/posttrain/qualifications/parallel-data-next-20261209-v32/toolace-v2-bounded-shape-audit.json"),
        ("ultraif", b"ultraif fixture source\n", b"ultraif review\n",
         "data/raw/posttrain_research_20261209/review/ultraif/ultraif-review-v1.status.json",
         "data/posttrain/qualifications/parallel-data-next-20261209-v32/ultraif-v1-bounded-shape-audit.json"),
    ):
        spec = bundle["research_data"][name]
        spec["bytes"] = len(raw)
        spec["sha256"] = hashlib.sha256(raw).hexdigest()
        spec["receipt"], spec["sample"] = receipt, sample
        raw_path = root / "data/raw/posttrain_research_20261209/raw" / spec["source_id"] / spec["revision"] / spec["file"]
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(raw)
        sidecar = {"status": "VERIFIED_DOWNLOAD", "bytes": len(raw),
                   "actual_sha256": spec["sha256"], "repo": spec["repo"],
                   "revision": spec["revision"], "file": spec["file"], "license": spec["license"]}
        write_json(root, str(raw_path.relative_to(root)) + ".receipt.json", sidecar)
        output_path = root / spec["output"]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(out)
        out_sha = hashlib.sha256(out).hexdigest()
        if name == "toolace":
            spec["_fixture_receipt"] = {
                "receipt_schema_version": 2,
                "status": spec["status"], "release_status": spec["release_status"],
                "adapter_source_sha256": "0" * 64,
                "conversion": {"status": spec["status"], "release_status": spec["release_status"],
                    "source_sha256": spec["sha256"], "source_bytes": len(raw),
                    "output_path": str(output_path), "output_bytes": len(out), "output_sha256": out_sha,
                    "rows": 3, "adapter_source_sha256": "0" * 64},
            }
        else:
            spec["_fixture_receipt"] = {
                "status": spec["status"], "release_status": spec["release_status"],
                "source": {"sha256": spec["sha256"], "bytes": len(raw), "rows_actually_parsed": 3,
                           "exact_teacher_checkpoint_or_row_identity": "not_pinned"},
                "adapter_source": {"path": "fixture", "sha256": "0" * 64},
                "publication_source": {"path": "fixture", "sha256": "0" * 64,
                                       "contract": "yuformer-cooperative-write-once-flock-v1"},
                "output": {"path": str(output_path), "bytes": len(out),
                           "sha256": out_sha, "rows_actually_parsed": 3},
                "candidate_policy": {"status": "review_only_not_released",
                    "diagnostic_packing_status": "requires_explicit_parent_authorization",
                    "history_target_mask_policy_resolved": False,
                    "final_output_only_masking_claimed": False,
                    "automatic_rl_reward": "not_emitted"},
            }
        sample_value = {"status": "SAMPLE_AUDIT_ONLY", "content_emitted": False,
                        "sampled_nonblank_records": 2, "sampled_bytes": 100,
                        "coverage": {"fixture": 2}, "not_assessed": ["answer_truth"]}
        write_json(root, sample, sample_value)

    lock_assets = []
    for name in ("toolace", "ultraif"):
        spec = bundle["research_data"][name]
        lock_assets.append({"source_id": spec["source_id"], "kind": "data", "repo": spec["repo"],
                            "revision": spec["revision"], "file": spec["file"], "bytes": spec["bytes"],
                            "sha256": spec["sha256"], "license": spec["license"]})
    write_json(root, "data/raw/posttrain_research_20261209/source_assets.lock.json",
               {"status": "PINNED_CANDIDATE_ASSETS_NOT_TRAINING_RELEASE", "assets": lock_assets})

    pinned_paths = [
        "fixtures/current.py", "sft/src/yuformer_sft/toolace_research.py",
        "sft/src/yuformer_sft/ultraif_research.py", "sft/src/yuformer_sft/publication.py",
        "tools/eos.py", "tools/test_eos.py", "sft/src/yuformer_sft/packing.py",
        "sft/tests/test_publication.py", "sft/src/yuformer_sft/old_origin.py",
        "tokenizer/tokenizer.json", "tokenizer/tokenizers.so", "fixtures/recovery_workflow.py",
    ]
    pins = {}
    for path in pinned_paths:
        file_path = root / path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("fixture:" + path + "\n")
        pins[path] = digest(file_path)
    workflow_pins = {"fixtures/recovery_workflow.py": pins["fixtures/recovery_workflow.py"]}

    v33_origin_dir = root / Path(bundle["stage_origins"]["v33_failed_controller"]["path"]).parent
    v34_origin_dir = root / Path(bundle["stage_origins"]["v34_sealed_stages"]["path"]).parent
    v33_origin_dir.mkdir(parents=True, exist_ok=True)
    v34_origin_dir.mkdir(parents=True, exist_ok=True)
    stage_commands = {
        "SMALL_CURRENT_DATA_AST_CONTROLS": ["pytest", "small"],
        "FULL_CURRENT_SFT_RL_CPU_SUITE": ["pytest", "sft/tests", "rl/tests", "--basetemp", str(native_basetemp)],
        "FRESH_DURABLE_DRIVER_CONTROLS": ["pytest", "rl/tests/test_durable_cpu_online.py"],
    }
    for name in ("toolace", "ultraif"):
        spec = bundle["research_data"][name]
        raw_path = root / "data/raw/posttrain_research_20261209/raw" / spec["source_id"] / spec["revision"] / spec["file"]
        stage_commands[spec["conversion_stage"]] = ["python", "-m", "adapter", "--input", str(raw_path),
                                                     "--output", str(root / spec["output"])]
        stage_commands[spec["sample_stage"]] = ["python", "audit", "--input", str(root / spec["output"]),
                                                 "--out", str(root / spec["sample"]), "--max-records", "1000"]
    stages = {}
    for name, command in stage_commands.items():
        origin_spec = (bundle["stage_origins"]["v33_failed_controller"]
                       if name in bundle["stage_origins"]["v33_failed_controller"]["stages"]
                       else bundle["stage_origins"]["v34_sealed_stages"])
        origin_dir = root / Path(origin_spec["path"]).parent
        log = origin_dir / (name.lower() + ".log")
        if name == "FULL_CURRENT_SFT_RL_CPU_SUITE":
            log.write_text("7 passed, 2 subtests passed in 1.0s\n")
        else:
            log.write_text(name + " PASS\n")
        stages[name] = {"status": "PASS_ACTUAL_CHILD_EXIT0", "returncode": 0,
                        "log": str(log), "log_sha256": digest(log), "command": command,
                        "elapsed_seconds": 1.0, "lingering_owned_descendants": []}

    core_spec = bundle["core"]
    core_stage = stages[core_spec["stage"]]
    core = {"status": core_spec["status"], "returncode": 0, "passed": 7, "included_subtests": 2,
            "checked_at": "2026-12-09T09:00:00Z", "scope": "fixture core",
            "source_pins": pins, "log_sha256": core_stage["log_sha256"],
            "command": core_stage["command"]}
    core_path, core_sha = write_json(root, core_spec["path"], core)
    v33_spec = bundle["stage_origins"]["v33_failed_controller"]
    v33_controller, v33_sha = write_json(root, v33_spec["path"], {
        "status": v33_spec["status"], "returncode": None,
        "updated_at": "2026-12-09T09:00:30Z",
        "source_pins": pins, "exclusive_phase_dependencies_complete": True,
        "core_qualification": str(core_path), "core_qualification_sha256": core_sha,
        "stages": {name: stages[name] for name in v33_spec["stages"]},
    })
    v33_spec["sha256"] = v33_sha
    v34_spec = bundle["stage_origins"]["v34_sealed_stages"]
    sealed_receipt, sealed_sha = write_json(root, v34_spec["path"], {
        "status": v34_spec["status"], "returncode": 0,
        "checked_at": "2026-12-09T09:20:00Z", "scope": "five fresh stages fixture",
        "source_pins": pins, "workflow_source_pins": workflow_pins,
        "stages": {name: stages[name] for name in v34_spec["stages"]},
    })
    stage_origins = {
        name: {"path": str(v33_spec["path"]), "sha256": v33_sha, "stage": name}
        for name in v33_spec["stages"]
    }
    stage_origins.update({name: {"path": v34_spec["path"], "sha256": sealed_sha, "stage": name}
                          for name in v34_spec["stages"]})
    native = {}
    for lane in ("sft", "rl"):
        spec = bundle["native_current"][lane]
        raw_dir = native_basetemp / ("test_sft_native" if lane == "sft" else "test_rl_native") / "qualification"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / "qualification.json"
        raw = {"status": spec["status"], "checked_at": "2026-12-09T08:59:00Z",
               "scope": "raw current native fixture"}
        if lane == "sft":
            raw.update(qualifier_source="fixtures/current.py",
                       qualifier_source_sha256=pins["fixtures/current.py"])
        else:
            raw["source_pins"] = {"fixtures/current.py": pins["fixtures/current.py"]}
        raw_path.write_text(json.dumps(raw, sort_keys=True) + "\n")
        raw_sha = digest(raw_path)
        native[lane], _ = write_json(root, spec["path"], {
            "status": spec["status"], "checked_at": "2026-12-09T08:59:00Z",
            "collected_at": "2026-12-09T09:01:00Z", "scope": "fresh fixture",
            "source_pins": pins, "qualifying_full_suite_path": core_spec["path"],
            "qualifying_full_suite_sha256": core_sha, "qualifying_full_suite_tests": core["passed"],
            "qualification_report_origin": str(raw_path), "actual_report_sha256": raw_sha,
            "current_integration_stage": stages[core_spec["stage"]],
        })

    aux_receipts = {}
    prior = {}
    for item in bundle["reused_dependencies"]["original_rl_auxiliaries"]:
        path = item["path"]
        status = item["status_prefix"] + "FIXTURE"
        aux, aux_sha = write_json(root, path, {"status": status, "checked_at": "2026-12-08T12:00:00Z",
                                               "scope": "original fixture time", "source_pins": pins})
        prior[Path(path).name] = {"path": str(aux), "sha256": aux_sha, "status": status,
                                  "original_checked_at": "2026-12-08T12:00:00Z", "source_pins": pins,
                                  "execution_kind": "REUSED_UNCHANGED_PRIOR"}
        aux_receipts[Path(path).name] = aux

    # Build EOS v3-shaped fixture with actual file pin checks.
    eos = {"status": "PASS_EOS_GUARD_COMPATIBILITY_NARROW_NOT_REENCODING",
           "checked_at": "2026-12-08T11:00:00Z",
           "scope": "Only current tokenizer EOS contract. no old pack bytes, databases, or arrays are rescanned or re-encoded.",
           "baseline": {"sha256": "old-pack-sha"},
           "tool": {"path": "tools/eos.py", "sha256": pins["tools/eos.py"]},
           "test": {"path": "tools/test_eos.py", "sha256": pins["tools/test_eos.py"]},
           "current_packing": {"path": "sft/src/yuformer_sft/packing.py", "sha256": pins["sft/src/yuformer_sft/packing.py"]},
           "receipt_publisher": {"path": "sft/src/yuformer_sft/publication.py", "sha256": pins["sft/src/yuformer_sft/publication.py"],
                                 "test_path": "sft/tests/test_publication.py", "test_sha256": pins["sft/tests/test_publication.py"]},
           "pilot_history": {"historical_packing_sha256": "old-pack-sha",
                             "other_historical_sources_verified": {"sft/src/yuformer_sft/old_origin.py": pins["sft/src/yuformer_sft/old_origin.py"]}},
           "tokenizer_probe": {"eos_id": 0, "packing_module_sha256": pins["sft/src/yuformer_sft/packing.py"],
                               "tokenizer_json": "tokenizer/tokenizer.json", "tokenizer_json_sha256": pins["tokenizer/tokenizer.json"],
                               "rust_extension_path": str(root / "tokenizer/tokenizers.so"),
                               "rust_extension_sha256": pins["tokenizer/tokenizers.so"]}}
    eos_path = bundle["reused_dependencies"]["eos_receipt"]
    eos_file, eos_sha = write_json(root, eos_path, eos)
    driver_spec = bundle["fresh_driver_receipt"]
    driver_pins = {"fixtures/current.py": pins["fixtures/current.py"],
                   "fixtures/recovery_workflow.py": pins["fixtures/recovery_workflow.py"]}
    driver_stage = stages[driver_spec["stage"]]
    driver_file, driver_sha = write_json(root, driver_spec["path"], {
        "status": driver_spec["status"], "returncode": 0, "passed": driver_spec["passed"],
        "checked_at": "2026-12-09T09:19:00Z", "scope": "fresh current driver fixture",
        "source_pins": driver_pins, "stage": driver_stage,
        "current_integration_stage": driver_stage,
    })
    prior[Path(driver_spec["path"]).name] = {
        "path": str(driver_file), "sha256": driver_sha, "status": driver_spec["status"],
        "original_checked_at": "2026-12-09T09:19:00Z", "source_pins": driver_pins,
        "execution_kind": "FRESH_DRIVER_UNIT_RERUN", "actual_tests_run": driver_spec["passed"],
    }
    recheck_path = bundle["reused_dependencies"]["recheck_receipt"]["path"]
    recheck, recheck_sha = write_json(root, recheck_path, {
        "status": bundle["reused_dependencies"]["recheck_receipt"]["status"],
        "checked_at": "2026-12-09T09:20:00Z", "source_pins": pins,
        "workflow_source_pins": workflow_pins, "prior_proofs": prior,
        "eos_compatibility": {"path": str(eos_file), "sha256": eos_sha,
                              "original_checked_at": eos["checked_at"]},
    })

    toolace_spec = bundle["research_data"]["toolace"]
    ultraif_spec = bundle["research_data"]["ultraif"]
    toolace_spec["_fixture_receipt"]["adapter_source_sha256"] = pins["sft/src/yuformer_sft/toolace_research.py"]
    toolace_spec["_fixture_receipt"]["conversion"]["adapter_source_sha256"] = pins["sft/src/yuformer_sft/toolace_research.py"]
    ultraif_spec["_fixture_receipt"]["adapter_source"]["sha256"] = pins["sft/src/yuformer_sft/ultraif_research.py"]
    ultraif_spec["_fixture_receipt"]["publication_source"]["sha256"] = pins["sft/src/yuformer_sft/publication.py"]
    toolace_receipt, toolace_sha = write_json(root, toolace_spec["receipt"], toolace_spec["_fixture_receipt"])
    ultraif_receipt, ultraif_sha = write_json(root, ultraif_spec["receipt"], ultraif_spec["_fixture_receipt"])

    failed_refs = []
    for failure in bundle["prior_failed_attempts"]:
        if failure["path"] == v33_spec["path"]:
            failure["sha256"] = v33_sha
        else:
            _, failure["sha256"] = write_json(root, failure["path"], {
                "status": failure["status"], "updated_at": "2026-12-09T08:30:00Z",
                "error": "fixture preserved prior failure",
            })
        if failure["controller_reference_required"]:
            failed_refs.append({"path": failure["path"], "sha256": failure["sha256"],
                                "status": failure["status"]})

    controller = {
        "status": bundle["controller"]["terminal_status"], "returncode": 0,
        "exclusive_phase_dependencies_complete": True, "updated_at": "2026-12-09T09:03:00Z",
        "scope": "New data isolated review only", "source_pins": pins,
        "workflow_source_pins": workflow_pins, "stages": stages,
        "stage_origins": stage_origins, "prior_failed_attempts": failed_refs,
        "core_qualification": str(core_path), "core_qualification_sha256": core_sha,
        "reused_dependency_proofs": str(recheck), "reused_dependency_proofs_sha256": recheck_sha,
        "toolace_v2_receipt": {"path": str(toolace_receipt), "sha256": toolace_sha},
        "ultraif_v1_receipt": {"path": str(ultraif_receipt), "sha256": ultraif_sha},
        "bounded_samples": {},
    }
    for key, name in (("toolace-v2", "toolace"), ("ultraif-v1", "ultraif")):
        spec = bundle["research_data"][name]
        sample_path = root / spec["sample"]
        controller["bounded_samples"][key] = {"path": str(sample_path), "sha256": digest(sample_path)}
    controller_path, _ = write_json(root, bundle["controller"]["path"], controller)
    v31_metrics_path = root / bundle["historical_v31"]["metrics"]
    v31_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    v31_metrics_path.write_text(json.dumps({"status": "CURRENT_SOURCE_CPU_AND_AUXILIARY_INTEGRATION_PASS_NOT_GPU_OR_CAPABILITY",
                                           "generated_at": "2026-12-09T08:00:00Z"}))
    v31_report_path = root / bundle["historical_v31"]["report"]
    v31_report_path.parent.mkdir(parents=True, exist_ok=True)
    v31_report_path.write_text("v31 historical report\n")
    origin_path = root / bundle["historical_v31"]["pack_origin"]
    pilot_path = root / bundle["historical_v31"]["pilot_pack_origins"]
    write_json(root, str(origin_path.relative_to(root)), {
        "status": "ALL_SIX_ORIGIN_AUDITS_COMPLETE_NOT_RECIPE_OR_RELEASE", "checked_at": "2026-12-07T01:40:06Z",
        "completed_stages": 6, "expected_stages": 6, "results": {}})
    write_json(root, str(pilot_path.relative_to(root)), {
        "status": "ACTUAL_ALL_THREE_WHOLE_RECORD_PILOT_PACKS_AND_SIX_ORIGINAL_SOURCE_AUDITS_COMPLETE_NOT_MODEL_RECIPE_RELEASE",
        "checked_at": "2026-12-06T23:55:34Z", "completed_independent_phase_audits": 6,
        "final_data_release_issued": False, "final_recipe_frozen": False,
        "source_record_index_digest_inherited_not_rehashed": "history", "source_selection_proof_sha256": "proof",
        "variants": {}, "totals_per_variant": {}})
    bundle_path = root / BUNDLE_REL
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    for spec in bundle["research_data"].values():
        spec.pop("_fixture_receipt", None)
    bundle_path.write_text(json.dumps(bundle, indent=2) + "\n")
    return bundle, bundle_path, controller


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


def test_v32_explicit_bundle_end_to_end_preserves_current_and_historical_scopes(tmp_path: Path) -> None:
    bundle, bundle_path, _controller = make_v32_bundle_fixture(tmp_path)
    snapshot = report.build_bundle_snapshot(tmp_path, bundle_path)
    assert snapshot["bundle_id"] == "posttrain_research_20261209_v32"
    assert snapshot["core_cpu_suite"]["passed"] == 7  # read from fixture receipt; never hardcoded to v31's 418
    assert snapshot["core_cpu_suite"]["included_subtests"] == 2
    assert set(snapshot["stages"]) == set(bundle["stages"])
    for receipt in snapshot["research_candidates"]["candidates"].values():
        assert receipt["release_status"] == "REVIEW_CANDIDATE_NOT_RELEASED"
        assert receipt["rows_actually_parsed"] == 3
    reused = snapshot["reused_original_dependencies"]["original_rl_auxiliaries"]
    assert reused["native-online-20261209-v1.json"]["original_checked_at"] == "2026-12-08T12:00:00Z"
    assert snapshot["reused_original_dependencies"]["recheck"]["checked_at"] == "2026-12-09T09:20:00Z"
    assert snapshot["historical_v31_snapshot"]["generated_at"] == "2026-12-09T08:00:00Z"
    assert snapshot["historical_pack_origin"]["scope"].startswith("HISTORICAL_ONLY")
    assert snapshot["stages"]["SMALL_CURRENT_DATA_AST_CONTROLS"]["origin_status"] == \
        "FAIL_CURRENT_DATA_ITERATION_PRESERVE_ACTUAL_LOGS_NO_RELEASE"
    assert snapshot["prior_failed_attempts"][-1]["status"] == \
        "FAIL_CURRENT_DATA_ITERATION_PRESERVE_ACTUAL_LOGS_NO_RELEASE"
    assert snapshot["prior_failed_attempts"][0]["contributed_stage_origin"] is False
    assert snapshot["prior_failed_attempts"][1]["contributed_stage_origin"] is True
    assert snapshot["reused_original_dependencies"]["fresh_driver_control"]["passed"] == 21
    old_metrics = tmp_path / bundle["historical_v31"]["metrics"]
    old_report = tmp_path / bundle["historical_v31"]["report"]
    before = (old_metrics.read_bytes(), old_report.read_bytes())
    metrics, markdown = report.export_bundle(tmp_path, bundle_path)
    assert json.loads(metrics.read_text())["core_cpu_suite"]["passed"] == 7
    assert "review" in markdown.read_text().lower()
    assert (old_metrics.read_bytes(), old_report.read_bytes()) == before
    with pytest.raises(FileExistsError):
        report.export_bundle(tmp_path, bundle_path)


def test_v32_bundle_rejects_stale_core_incomplete_stage_source_or_log(tmp_path: Path) -> None:
    bundle, bundle_path, controller = make_v32_bundle_fixture(tmp_path)
    controller_path = tmp_path / bundle["controller"]["path"]
    controller["core_qualification_sha256"] = "0" * 64
    controller_path.write_text(json.dumps(controller))
    with pytest.raises(ValueError, match="receipt reference mismatch"):
        report.build_bundle_snapshot(tmp_path, bundle_path)

    _bundle, bundle_path, controller = make_v32_bundle_fixture(tmp_path / "incomplete")
    controller["stages"].pop("ULTRAIF_V1_BOUNDED_SHAPE")
    controller_path = tmp_path / "incomplete" / _bundle["controller"]["path"]
    controller_path.write_text(json.dumps(controller))
    with pytest.raises(ValueError, match="stage roster"):
        report.build_bundle_snapshot(tmp_path / "incomplete", bundle_path)

    root = tmp_path / "source-damaged"
    _bundle, bundle_path, _controller = make_v32_bundle_fixture(root)
    (root / "fixtures/current.py").write_text("changed after pin\n")
    with pytest.raises(ValueError, match="source pin mismatch"):
        report.build_bundle_snapshot(root, bundle_path)

    root = tmp_path / "log-damaged"
    _bundle, bundle_path, controller = make_v32_bundle_fixture(root)
    log_path = Path(controller["stages"]["FULL_CURRENT_SFT_RL_CPU_SUITE"]["log"])
    log_path.write_text("changed log\n")
    with pytest.raises(ValueError, match="stage log digest mismatch"):
        report.build_bundle_snapshot(root, bundle_path)


def test_v32_native_measurement_keeps_original_time_and_binds_raw_report(tmp_path: Path) -> None:
    bundle, bundle_path, _controller = make_v32_bundle_fixture(tmp_path)
    snapshot = report.build_bundle_snapshot(tmp_path, bundle_path)
    native_sft = snapshot["fresh_native_current_source"]["sft"]
    assert native_sft["checked_at"] == "2026-12-09T08:59:00Z"
    assert native_sft["raw_report"]["sha256"] == native_sft["actual_report_sha256"]

    receipt_path = tmp_path / bundle["native_current"]["sft"]["path"]
    receipt = json.loads(receipt_path.read_text())
    receipt["actual_report_sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="raw report digest/status"):
        report.build_bundle_snapshot(tmp_path, bundle_path)

    missing_root = tmp_path / "missing-raw"
    bundle, bundle_path, _controller = make_v32_bundle_fixture(missing_root)
    receipt = json.loads((missing_root / bundle["native_current"]["sft"]["path"]).read_text())
    Path(receipt["qualification_report_origin"]).unlink()
    with pytest.raises(ValueError, match="raw report is missing"):
        report.build_bundle_snapshot(missing_root, bundle_path)


def test_v32_full_suite_log_rejects_nonpassing_dispositions(tmp_path: Path) -> None:
    path = tmp_path / "pytest.log"
    path.write_text("431 passed, 1 skipped, 3 subtests passed in 1.0s\n")
    with pytest.raises(ValueError, match="non-passing pytest disposition: skipped"):
        report._pytest_log_counts(path)


def test_composed_stages_reject_origin_mismatch_forgery_and_nonzero_origin(tmp_path: Path) -> None:
    root = tmp_path / "origin-mismatch"
    bundle, bundle_path, controller = make_v32_bundle_fixture(root)
    controller["stage_origins"]["SMALL_CURRENT_DATA_AST_CONTROLS"]["stage"] = "FULL_CURRENT_SFT_RL_CPU_SUITE"
    (root / bundle["controller"]["path"]).write_text(json.dumps(controller))
    with pytest.raises(ValueError, match="origin reference mismatch"):
        report.build_bundle_snapshot(root, bundle_path)

    root = tmp_path / "forged-stage"
    bundle, bundle_path, controller = make_v32_bundle_fixture(root)
    controller["stages"]["TOOLACE_V2_STREAMED_REVIEW"]["command"] = ["forged"]
    (root / bundle["controller"]["path"]).write_text(json.dumps(controller))
    with pytest.raises(ValueError, match="differs from its immutable origin"):
        report.build_bundle_snapshot(root, bundle_path)

    root = tmp_path / "nonzero-origin-stage"
    bundle, bundle_path, controller = make_v32_bundle_fixture(root)
    sealed_path = root / bundle["stage_origins"]["v34_sealed_stages"]["path"]
    sealed = json.loads(sealed_path.read_text())
    failed_stage = "FRESH_DURABLE_DRIVER_CONTROLS"
    sealed["stages"][failed_stage]["returncode"] = 3
    sealed_sha = write_json(root, bundle["stage_origins"]["v34_sealed_stages"]["path"], sealed)[1]
    controller["stages"][failed_stage] = sealed["stages"][failed_stage]
    controller["stage_origins"][failed_stage]["sha256"] = sealed_sha
    (root / bundle["controller"]["path"]).write_text(json.dumps(controller))
    with pytest.raises(ValueError, match="not a terminal success"):
        report.build_bundle_snapshot(root, bundle_path)


def test_composite_does_not_claim_noncontributing_q32_failure_as_origin(tmp_path: Path) -> None:
    root = tmp_path / "noncontributing-q32"
    bundle, bundle_path, controller = make_v32_bundle_fixture(root)
    q32 = bundle["prior_failed_attempts"][0]
    controller["prior_failed_attempts"].append({"path": q32["path"], "sha256": q32["sha256"],
                                                "status": q32["status"]})
    (root / bundle["controller"]["path"]).write_text(json.dumps(controller))
    with pytest.raises(ValueError, match="historical-only failure"):
        report.build_bundle_snapshot(root, bundle_path)


def test_preserved_failure_missing_date_is_rejected_after_hash_rebinding(tmp_path: Path) -> None:
    bundle, bundle_path, controller = make_v32_bundle_fixture(tmp_path)
    failure = bundle["prior_failed_attempts"][0]
    # Exercise the failure-date contract independently of the file hash fence.
    value = json.loads((tmp_path / failure["path"]).read_text())
    value.pop("updated_at")
    _, digest_value = write_json(tmp_path, failure["path"], value)
    failure["sha256"] = digest_value
    for ref in controller["prior_failed_attempts"]:
        if ref["path"] == failure["path"]:
            ref["sha256"] = digest_value
    with pytest.raises(ValueError, match="no valid date"):
        report._validate_composed_prior_failures(tmp_path, bundle, controller)


def test_v36_fresh_stage_roster_is_complete_and_logs_stay_in_attempt(tmp_path: Path) -> None:
    names = ["SMALL_CURRENT_DATA_AST_CONTROLS", "FULL_CURRENT_SFT_RL_CPU_SUITE",
             "FRESH_DURABLE_DRIVER_CONTROLS", "TOOLACE_V2_EXISTING_REVIEW_RECHECK",
             "ULTRAIF_V2_STREAMED_REVIEW", "TOOLACE_V2_BOUNDED_SHAPE", "ULTRAIF_V2_BOUNDED_SHAPE"]
    attempt = tmp_path / "data/posttrain/qualifications/parallel-data-qualified-20261209-v36"
    attempt.mkdir(parents=True)
    stages = {}
    for name in names:
        path = attempt / (name.lower() + ".log")
        path.write_text("stage completed\n")
        stages[name] = {"status": "PASS_ACTUAL_CHILD_EXIT0", "returncode": 0,
                        "lingering_owned_descendants": [], "command": ["fixture", name],
                        "log": str(path), "log_sha256": digest(path)}
    bundle = {"stages": names, "controller": {"path": str((attempt / "controller_status.json").relative_to(tmp_path))}}
    result = report._validate_fresh_stages(tmp_path, bundle, {"stages": stages})
    assert set(result) == set(names)
    stages[names[0]]["log"] = str(tmp_path / "outside.log")
    (tmp_path / "outside.log").write_text("stage completed\n")
    stages[names[0]]["log_sha256"] = digest(tmp_path / "outside.log")
    with pytest.raises(ValueError, match="outside its fresh attempt"):
        report._validate_fresh_stages(tmp_path, bundle, {"stages": stages})


def _v36_ultraif_v2_fixture(tmp_path: Path) -> tuple[dict, dict, dict]:
    spec = {"repo": "fixture/ultraif", "revision": "rev", "file": "source.jsonl",
            "bytes": 20, "sha256": "a" * 64, "license": "CC-BY-4.0",
            "file_commit": "commit", "output": "review/review.jsonl",
            "quarantine_output": "review/quarantine.jsonl"}
    review = tmp_path / spec["output"]
    quarantine = tmp_path / spec["quarantine_output"]
    review.parent.mkdir(parents=True)
    review.write_bytes(b'{"review":true}\n')
    quarantine.write_bytes(b'{"quarantine":true}\n')
    pins = {}
    for rel in ("sft/src/yuformer_sft/ultraif_research.py",
                "sft/src/yuformer_sft/data_contract.py", "sft/src/yuformer_sft/publication.py"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("pinned source\n")
        pins[rel] = digest(path)
    stat = {"device": 1, "inode": 2, "size_bytes": 20, "mtime_ns": 3, "ctime_ns": 4}
    receipt = {
        "schema_version": 2,
        "status": "ISOLATED_ULTRAIF_V2_REVIEW_CANDIDATE_NOT_TRAINING_RELEASE",
        "release_status": "REVIEW_CANDIDATE_NOT_RELEASED",
        "checked_at": "2026-12-09T10:00:00Z",
        "source": {"repo": spec["repo"], "revision": spec["revision"], "file": spec["file"],
                   "bytes": spec["bytes"], "sha256": spec["sha256"], "license": spec["license"],
                   "file_commit": spec["file_commit"], "rows_actually_parsed": 4,
                   "source_rows_read": 4, "input_read_budget_bytes": 20, "input_bytes_read": 20,
                   "exact_teacher_checkpoint_or_row_identity": "not_pinned",
                   "stat_before": stat, "stat_after": stat, "full_input_stream_sha256_verified": True},
        "counts": {"source_rows_total": 4, "review_rows": 3, "quarantined_rows": 1,
                   "review_plus_quarantine_equals_source": True,
                   "quarantine_rows_by_reason": {"E_HISTORY_ROLE": 1}},
        "review_output": {"path": str(review), "bytes": review.stat().st_size,
                          "sha256": "b" * 64, "publication_method": "link"},
        "quarantine_ledger": {"path": str(quarantine), "bytes": quarantine.stat().st_size,
                              "sha256": "c" * 64, "publication_method": "link",
                              "contains_source_content": False},
        "resource_bounds": {"max_input_bytes": 20, "source_bytes_read": 20,
                            "source_rows_read": 4, "review_rows_written": 3,
                            "quarantine_rows_written": 1,
                            "review_output_bytes": review.stat().st_size,
                            "quarantine_ledger_bytes": quarantine.stat().st_size,
                            "max_record_bytes": 100, "max_review_output_bytes": 1000,
                            "max_quarantine_bytes": 1000},
        "adapter_source": {"version": "ultraif-review-adapter-v2", "sha256": pins["sft/src/yuformer_sft/ultraif_research.py"]},
        "data_contract_source": {"sha256": pins["sft/src/yuformer_sft/data_contract.py"]},
        "publication_source": {"contract": "yuformer-cooperative-write-once-flock-v1",
                               "sha256": pins["sft/src/yuformer_sft/publication.py"]},
        "candidate_policy": {"status": "review_only_not_released",
            "diagnostic_packing_status": "requires_explicit_parent_authorization",
            "canonical_alternating_user_first_history_only": True,
            "noncanonical_rows_in_review_output": False, "history_target_mask_policy_resolved": False,
            "final_output_only_masking_claimed": False, "automatic_rl_reward": "not_emitted"}}
    return spec, receipt, pins


def test_v36_ultraif_v2_receipt_reconciles_review_and_quarantine(tmp_path: Path) -> None:
    spec, receipt, pins = _v36_ultraif_v2_fixture(tmp_path)
    summary = report._validate_ultraif_v2_contract(tmp_path, spec, receipt, pins)
    assert summary["source_rows_total"] == summary["review_rows"] + summary["quarantined_rows"] == 4
    assert summary["outputs"]["quarantine"]["rows"] == 1
    receipt["counts"]["quarantined_rows"] = 2
    with pytest.raises(ValueError, match="row conservation"):
        report._validate_ultraif_v2_contract(tmp_path, spec, receipt, pins)


def test_v36_ultraif_v2_rejects_stale_adapter_or_released_history_policy(tmp_path: Path) -> None:
    spec, receipt, pins = _v36_ultraif_v2_fixture(tmp_path)
    pins["sft/src/yuformer_sft/ultraif_research.py"] = "0" * 64
    with pytest.raises(ValueError, match="current source binding is stale"):
        report._validate_ultraif_v2_contract(tmp_path, spec, receipt, pins)
    spec, receipt, pins = _v36_ultraif_v2_fixture(tmp_path / "policy")
    receipt["candidate_policy"]["final_output_only_masking_claimed"] = True
    with pytest.raises(ValueError, match="candidate policy"):
        report._validate_ultraif_v2_contract(tmp_path / "policy", spec, receipt, pins)


def test_v36_census_self_exit_field_is_not_outer_execution_proof(tmp_path: Path) -> None:
    out = tmp_path / "review/toolace.jsonl"
    out.parent.mkdir(parents=True)
    out.write_bytes(b"candidate\n")
    md = tmp_path / "census.md"
    md.write_text("Structural-only census\n")
    value = {"schema": "toolace-v2-call-prefix-census-v2",
        "status": "PASS_BOUNDED_FULL_V2_NORMALIZED_STRUCTURAL_CENSUS_NOT_TRAINING_ELIGIBILITY",
        "input_path": str(out), "input_bytes": out.stat().st_size, "input_rows": 1,
        "input_sha256": "a" * 64,
        "receipt_binding": {"output_sha256": "a" * 64, "output_bytes": out.stat().st_size,
                           "rows": 1, "adapter_source_sha256": "b" * 64},
        "interpretation_boundary": {"shape_only": True, "training_eligibility": False,
            "full_pool_quality_or_leakage_claim": False, "tool_code_or_checker_executed": False},
        "process": {"pid": 12, "start_ticks": 13, "session_id": 12,
                    "rss_current_cap_bytes": 100, "actual_process_exit_code": 71,
                    "rusage_maxrss_kib": 99, "proc_vmhwm_bytes": 101,
                    "script_path": "/opt/diagnostic.py", "script_sha256": "c" * 64},
        "counts": {"rows_with_prefix_shape": 1}, "input_caps": {"bytes": 1}}
    json_path = tmp_path / "census.json"
    raw = json.dumps(value, sort_keys=True).encode()
    json_path.write_bytes(raw)
    spec = {"json_path": "census.json", "json_sha256": hashlib.sha256(raw).hexdigest(),
            "markdown_path": "census.md", "markdown_sha256": digest(md),
            "schema": value["schema"], "qualification_count": 0}
    candidate = {"output": {"path": str(out.relative_to(tmp_path)), "bytes": out.stat().st_size,
                             "rows_actually_parsed": 1, "sha256": "a" * 64},
                 "existing_output_recheck": {"source_pins": {"sft/src/yuformer_sft/toolace_research.py": "b" * 64}}}
    result = report._validate_toolace_census(tmp_path, {"toolace_census": spec}, candidate)
    assert result["qualification_count"] == 0
    assert result["execution_exit_proof"].startswith("not inferred from embedded")
    assert result["process"]["actual_process_exit_code"] == 71  # Retained as script metadata only.


def _v36_toolace_recheck_fixture(tmp_path: Path) -> tuple[dict, dict, dict, dict]:
    spec = {"source_id": "team_ace_toolace", "revision": "rev", "file": "data.json",
            "bytes": 20, "sha256": "a" * 64,
            "receipt": "data/raw/review/toolace.status.json", "output": "data/raw/review/toolace.jsonl",
            "status": "ISOLATED_TOOLACE_REVIEW_CANDIDATE_NOT_TRAINING_RELEASE",
            "release_status": "REVIEW_CANDIDATE_NOT_RELEASED"}
    helper_spec = {"path": "data/posttrain/v36/recheck.json",
        "original_controller": "data/posttrain/v34/controller_status.json",
        "original_stage": "TOOLACE_V2_STREAMED_REVIEW", "stage": "TOOLACE_V2_EXISTING_REVIEW_RECHECK"}
    output_path = tmp_path / spec["output"]
    output_path.parent.mkdir(parents=True)
    output_path.write_bytes(b"converted rows\n")
    raw = (tmp_path / "data/raw/posttrain_research_20261209/raw" / spec["source_id"]
           / spec["revision"] / spec["file"])
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"source\n")
    pins = {}
    for rel in ("sft/src/yuformer_sft/toolace_research.py", "sft/src/yuformer_sft/publication.py",
                "sft/src/yuformer_sft/data_contract.py"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("current source\n")
        pins[rel] = digest(path)
    helper = tmp_path / "workflow/recheck.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("pinned helper\n")
    pins[str(helper)] = digest(helper)
    old_dir = tmp_path / "data/posttrain/v34"
    old_dir.mkdir(parents=True)
    old_log = old_dir / "toolace.log"
    old_log.write_text("converter actual log\n")
    conversion = {"source_sha256": spec["sha256"], "source_bytes": spec["bytes"],
        "adapter_source_sha256": pins["sft/src/yuformer_sft/toolace_research.py"],
        "output_path": str(output_path), "output_bytes": output_path.stat().st_size,
        "output_sha256": digest(output_path), "rows": 4}
    old_receipt, old_receipt_sha = write_json(tmp_path, spec["receipt"], {
        "receipt_schema_version": 2, "status": spec["status"],
        "release_status": spec["release_status"],
        "adapter_source_sha256": pins["sft/src/yuformer_sft/toolace_research.py"],
        "conversion": conversion})
    old_stage = {"status": "PASS_ACTUAL_CHILD_EXIT0", "returncode": 0,
        "lingering_owned_descendants": [], "log": str(old_log), "log_sha256": digest(old_log),
        "command": ["python", "converter.py", "--input", str(raw), "--output", str(output_path)]}
    old_controller, old_sha = write_json(tmp_path, helper_spec["original_controller"], {
        "status": "FAIL_RECOVERY_PRESERVE_ACTUAL_STAGES_AND_ORIGINAL_CORE",
        "updated_at": "2026-12-09T09:37:17Z", "toolace_v2_receipt": {"sha256": old_receipt_sha},
        "stages": {helper_spec["original_stage"]: old_stage}})
    stat = report.identity_stat(output_path)
    recheck_path = tmp_path / helper_spec["path"]
    recheck, recheck_sha = write_json(tmp_path, helper_spec["path"], {
        "status": "PASS_EXISTING_TOOLACE_V2_BYTES_AND_NARROW_DEPS_NOT_FRESH_CONVERSION",
        "checked_at": "2026-12-09T10:00:00Z",
        "execution_kind": "FRESH_CHECKSUM_AND_DEPENDENCY_RECHECK_OF_PRIOR_CONVERSION",
        "source_pins": {k: pins[k] for k in pins if k in {
            "sft/src/yuformer_sft/toolace_research.py", "sft/src/yuformer_sft/publication.py",
            "sft/src/yuformer_sft/data_contract.py"}},
        "original_conversion": {"controller_path": helper_spec["original_controller"],
            "controller_sha256": old_sha, "controller_status": "FAIL_RECOVERY_PRESERVE_ACTUAL_STAGES_AND_ORIGINAL_CORE",
            "controller_updated_at": "2026-12-09T09:37:17Z", "stage_name": helper_spec["original_stage"],
            "stage": old_stage, "receipt_path": spec["receipt"], "receipt_sha256": old_receipt_sha},
        "output": {"path": str(output_path), "bytes": output_path.stat().st_size,
            "sha256": digest(output_path), "rows_inherited_from_conversion_receipt": 4,
            "stat_before": stat, "stat_after": stat, "input_read_budget_bytes": output_path.stat().st_size},
        "not_established": ["fresh_conversion", "tool_execution_truth", "semantic_quality", "training_release"],
        "recheck_source": {"path": str(helper), "sha256": digest(helper)}})
    controller = {"toolace_v2_recheck_receipt": {"path": str(recheck_path), "sha256": recheck_sha},
        "toolace_v2_receipt": {"path": str(old_receipt), "sha256": old_receipt_sha},
        "stages": {helper_spec["stage"]: {"command": ["python", str(helper), "--root", str(tmp_path),
                                                              "--out", str(recheck_path)]}}}
    return spec, {"research_data": {"toolace": spec}, "toolace_recheck": helper_spec}, controller, pins


def test_v36_toolace_recheck_binds_existing_conversion_and_current_bytes(tmp_path: Path) -> None:
    spec, bundle, controller, pins = _v36_toolace_recheck_fixture(tmp_path)
    result = report._validate_toolace_v2_recheck(tmp_path, bundle, controller, pins)
    assert result["execution_kind"] == "FRESH_CHECKSUM_AND_DEPENDENCY_RECHECK_OF_PRIOR_CONVERSION"
    assert result["rows"] == 4
    recheck_path = tmp_path / bundle["toolace_recheck"]["path"]
    receipt = json.loads(recheck_path.read_text())
    receipt["output"]["stat_before"]["st_size"] += 1
    receipt["output"]["stat_after"]["st_size"] += 1
    _, new_sha = write_json(tmp_path, bundle["toolace_recheck"]["path"], receipt)
    controller["toolace_v2_recheck_receipt"]["sha256"] = new_sha
    with pytest.raises(ValueError, match="current stat"):
        report._validate_toolace_v2_recheck(tmp_path, bundle, controller, pins)


def test_schema3_fresh_bundle_dispatch_build_and_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    attempt_id = "parallel-data-fixture-001"
    bundle_id = "fresh-review-fixture-001"
    attempt = tmp_path / "data/posttrain/qualifications" / attempt_id
    attempt.mkdir(parents=True)
    required = ["sft/src/yuformer_sft/toolace_research.py", "sft/src/yuformer_sft/ultraif_research.py",
        "sft/src/yuformer_sft/data_contract.py", "sft/src/yuformer_sft/publication.py",
        "sft/tests/test_toolace_research.py", "sft/tests/test_ultraif_research.py",
        "sft/scripts/audit_instruction_agentic_samples.py", "sft/tests/test_audit_instruction_agentic_samples.py",
        "rl/backends/torchtitan/yuformer_rl_ext/agentic_masks.py", "rl/tests/test_torchtitan_agentic_masks.py"]
    pins = {}
    for relative in required:
        source = tmp_path / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("tiny pinned source\n")
        pins[relative] = digest(source)
    workflow = tmp_path / "fixtures/workflow.py"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("tiny workflow\n")
    workflow_pins = {str(workflow): digest(workflow)}

    names = ["SMALL_CURRENT_DATA_AST_CONTROLS", "FULL_CURRENT_SFT_RL_CPU_SUITE",
        "FRESH_DURABLE_DRIVER_CONTROLS", "TOOLACE_V2_EXISTING_REVIEW_RECHECK",
        "ULTRAIF_V2_STREAMED_REVIEW", "TOOLACE_V2_BOUNDED_SHAPE", "ULTRAIF_V2_BOUNDED_SHAPE"]
    stages = {}
    for name in names:
        log = attempt / (name.lower() + ".log")
        log.write_text("5 passed, 2 subtests passed in 0.1s\n" if name == "FULL_CURRENT_SFT_RL_CPU_SUITE"
                       else "stage passed\n")
        command = ["pytest", name]
        if name == "FULL_CURRENT_SFT_RL_CPU_SUITE":
            command += ["--basetemp", str(tmp_path / "scratch/full")]
        stages[name] = {"status": "PASS_ACTUAL_CHILD_EXIT0", "returncode": 0,
            "lingering_owned_descendants": [], "log": str(log), "log_sha256": digest(log), "command": command}

    core_path = "data/posttrain/qualifications/core.json"
    core_stage = stages["FULL_CURRENT_SFT_RL_CPU_SUITE"]
    core, core_sha = write_json(tmp_path, core_path, {"status": "PASS_CPU_TESTS", "returncode": 0,
        "passed": 5, "included_subtests": 2, "checked_at": "2026-12-09T10:00:00Z",
        "source_pins": pins, "log_sha256": core_stage["log_sha256"], "command": core_stage["command"]})
    native_specs = {
        "sft": {"path": "data/posttrain/qualifications/native-sft.json", "status": "PASS_NATIVE_SFT",
                "pytest_basetemp": str(tmp_path / "scratch/full")},
        "rl": {"path": "data/posttrain/qualifications/native-rl.json", "status": "PASS_NATIVE_RL",
               "pytest_basetemp": str(tmp_path / "scratch/full")}}
    native_refs = []
    for lane, spec in native_specs.items():
        receipt, receipt_sha = write_json(tmp_path, spec["path"], {"status": spec["status"],
            "checked_at": "2026-12-09T10:01:00Z", "collected_at": "2026-12-09T10:02:00Z",
            "source_pins": pins, "qualifying_full_suite_path": core_path,
            "qualifying_full_suite_sha256": core_sha, "actual_report_sha256": "a" * 64,
            "qualification_report_origin": str(tmp_path / "scratch/full/raw.json"),
            "current_integration_stage": core_stage})
        native_refs.append({"path": spec["path"], "sha256": receipt_sha, "status": spec["status"]})

    manifest = {"schema_version": 3, "bundle_type": "fresh_research_review_with_quarantine",
        "bundle_id": bundle_id, "attempt_id": attempt_id,
        "controller": {"path": f"data/posttrain/qualifications/{attempt_id}/controller_status.json",
            "returncode": 0, "terminal_status": "PASS_CURRENT_CPU_AND_RESEARCH_REVIEW_WITH_QUARANTINE_NOT_TRAINING_RELEASE",
            "scope_required": "New data isolated review only"},
        "core": {"path": core_path, "status": "PASS_CPU_TESTS", "stage": "FULL_CURRENT_SFT_RL_CPU_SUITE",
                 "minimum_actual_passed": 1, "minimum_included_subtests": 0},
        "stages": names, "required_source_pins": required, "native_current": native_specs,
        "outputs": {"metrics": "report/metrics/fresh-review-fixture.json",
                    "report": "report/fresh-review-fixture.md", "bundle_id": bundle_id,
                    "attempt_id": attempt_id},
        "historical_v31": {"metrics": "report/metrics/v31.json", "report": "report/v31.md"}}
    manifest_path = tmp_path / "tools/configs/fresh-review-fixture.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    controller = {"status": manifest["controller"]["terminal_status"], "returncode": 0,
        "updated_at": "2026-12-09T10:03:00Z", "scope": "New data isolated review only",
        "exclusive_phase_dependencies_complete": True, "source_pins": pins,
        "workflow_source_pins": workflow_pins,
        "core_qualification": {"path": core_path, "sha256": core_sha},
        "stages": stages, "native_current_reports": native_refs}
    write_json(tmp_path, manifest["controller"]["path"], controller)
    write_json(tmp_path, manifest["historical_v31"]["metrics"], {
        "status": "CURRENT_SOURCE_CPU_AND_AUXILIARY_INTEGRATION_PASS_NOT_GPU_OR_CAPABILITY",
        "generated_at": "2026-12-09T09:00:00Z"})
    old_report = tmp_path / manifest["historical_v31"]["report"]
    old_report.parent.mkdir(parents=True, exist_ok=True)
    old_report.write_text("preserved v31\n")
    old_report_bytes = old_report.read_bytes()

    monkeypatch.setattr(report, "_validate_native_raw_report", lambda *args, **kwargs: {"fixture": True})
    monkeypatch.setattr(report, "_validate_reused_dependencies", lambda *args, **kwargs: {
        "original_rl_auxiliaries": {"prior.json": {"status": "PASS_FIXTURE",
            "original_checked_at": "2026-12-08T10:00:00Z", "sha256": "b" * 64}},
        "fresh_driver_control": {"status": "PASS_DRIVER_FIXTURE", "passed": 21, "sha256": "c" * 64}})
    monkeypatch.setattr(report, "_validate_fresh_research", lambda *args, **kwargs: {
        "candidates": {"toolace": {"output": {"rows_actually_parsed": 1, "bytes": 10, "sha256": "d" * 64}},
                        "ultraif": {"counts": {"source_rows_total": 2, "review_rows": 1,
                                                   "quarantined_rows": 1}}},
        "toolace_structural_census": {"counts": {"rows_with_prefix_shape": 1,
            "completed_tool_cycle": 0, "pending_only_final_calls": 1}}})
    monkeypatch.setattr(report, "_validate_toolace_census", lambda *args, **kwargs: {
        "counts": {"rows_with_prefix_shape": 1, "completed_tool_cycle": 0,
                   "pending_only_final_calls": 1}, "qualification_count": 0})
    monkeypatch.setattr(report, "_historical_pack_summary", lambda *args, **kwargs: {})
    monkeypatch.setattr(report, "_validate_fresh_failures", lambda *args, **kwargs: [])

    snapshot = report.build_bundle_snapshot(tmp_path, manifest_path)
    assert snapshot["bundle_type"] == "fresh_research_review_with_quarantine"
    assert snapshot["bundle_id"] == bundle_id and snapshot["attempt_id"] == attempt_id
    assert snapshot["core_cpu_suite"]["passed"] == 5
    metrics_path, markdown_path = report.export_bundle(tmp_path, manifest_path)
    exported = json.loads(metrics_path.read_text())
    assert exported["bundle_id"] == bundle_id and exported["core_cpu_suite"]["included_subtests"] == 2
    assert bundle_id in markdown_path.read_text()
    assert old_report.read_bytes() == old_report_bytes
    manifest["outputs"]["bundle_id"] = "wrong-bundle-id"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="output identity"):
        report.build_bundle_snapshot(tmp_path, manifest_path)

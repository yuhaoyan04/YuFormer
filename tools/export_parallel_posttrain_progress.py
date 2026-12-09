#!/usr/bin/env python3
"""Additive, receipt-bound post-training status export for the 2026-12-09 run.

This exporter reads bounded JSON receipts and source files named by their pins.
It never opens training arrays, databases, checkpoints, or candidate JSONL rows.
It is deliberately independent from the legacy post-training exporter.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any


CONTROLLER_REL = Path("data/posttrain/qualifications/parallel-posttrain-20261209-v31/controller_status.json")
CONTROLLER_STATUS = "PASS_CURRENT_SOURCE_CPU_DATA_AND_AUXILIARY_INTEGRATION_NOT_GPU_OR_CAPABILITY"
RECEIPTS = {
    "core_cpu_suite": ("data/posttrain/qualifications/posttrain-cpu-tests-20261209-v31.json", "PASS_CPU_TESTS"),
    "sft_native_two_rank": ("data/posttrain/qualifications/sft-native-distributed-cpu-20261209-v4.json", "PASS_TWO_RANK_GLOO_DDP_SFT_AND_NATIVE_DCP_CPU_RESUME"),
    "rl_native_two_rank": ("data/posttrain/qualifications/native-rl-actor-two-rank-20261209-v4.json", "PASS_NATIVE_RL_ACTOR_TWO_RANK_CPU_ONLY"),
    "native_online": ("data/posttrain/qualifications/native-online-20261209-v1.json", "PASS_NATIVE_KEY_CPU_JOURNALED_ONLINE_RESTART_NOT_GPU_RELEASE"),
    "durable_online": ("data/posttrain/qualifications/durable-online-20261209-v1.json", "PASS_MULTISTEP_CPU_JOURNALED_ONLINE_RESTART_CONTROLS_NOT_GPU_RELEASE"),
    "zero_infra_recovery": ("data/posttrain/qualifications/zero-infra-recovery-20261209-v1.json", "PASS_CPU_DIRECTED_ZERO_VARIANCE_RECOVERY_AND_VERIFIER_INFRA_CONTROLS_NOT_GPU_RELEASE"),
    "prefill_reuse": ("data/posttrain/qualifications/prefill-reuse-20261209-v1.json", "MEASURED_CPU_GROUP_PREFILL_REUSE_NOT_GPU_OR_RUNTIME_RELEASE"),
    "durable_driver_21": ("data/posttrain/qualifications/rl-durable-online-unit-controls-20261209-v2.json", "PASS_DURABLE_DRIVER_CURRENT_CPU_CONTROLS"),
}
HISTORICAL_PACKS = {
    "pack_origin": "report/metrics/posttrain_v5_pack_origin_results_20261206_v1.json",
    "pilot_pack_origins": "report/metrics/posttrain_v5_whole_record_pilot_packs_full_20261206_v1.json",
}
EXPECTED_STAGES = (
    "ACTUAL_RUST_EOS_COMPATIBILITY", "ACTUAL_WORKSPACE_PUBLICATION_PROBE",
    "DURABLE_DRIVER_CONTROLS", "DURABLE_ONLINE", "FULL_CURRENT_SFT_RL_CPU_SUITE",
    "ISOLATED_PINNED_DOWNLOADS", "NATIVE_ONLINE", "PREFILL_REUSE",
    "SMALL_DATA_AST_CONTROLS", "TOOLACE_BOUNDED_SHAPE_SAMPLE",
    "TOOLACE_STREAMED_REVIEW_CONVERSION", "ZERO_INFRA_RECOVERY",
)
PRIOR_ATTEMPTS = tuple(
    f"data/posttrain/qualifications/parallel-posttrain-20261209-v{version}/controller_status.json"
    for version in (28, 29, 30)
)
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_STAGE_LOG_BYTES = 16 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> tuple[dict[str, Any], str]:
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError(f"receipt too large: {path}")
    with path.open("rb") as stream:
        raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError(f"receipt too large: {path}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"receipt must be a JSON object: {path}")
    return value, hashlib.sha256(raw).hexdigest()


def resolve_pin(root: Path, name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else root / path


def verify_source_pins(root: Path, pins: Any, owner: str) -> dict[str, str]:
    if not isinstance(pins, dict) or not pins:
        raise ValueError(f"{owner}: missing source_pins")
    checked: dict[str, str] = {}
    for name, expected in pins.items():
        if not isinstance(name, str) or not _sha_text(expected):
            raise ValueError(f"{owner}: malformed source pin")
        path = resolve_pin(root, name)
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"{owner}: source pin mismatch: {name}")
        checked[name] = expected
    return checked


def _receipt(root: Path, name: str, relative: str, expected_status: str) -> dict[str, Any]:
    path = root / relative
    value, digest = read_json(path)
    if value.get("status") != expected_status:
        raise ValueError(f"{name}: unexpected status {value.get('status')!r}")
    if "returncode" in value and value["returncode"] != 0:
        raise ValueError(f"{name}: nonzero returncode")
    pins = verify_source_pins(root, value.get("source_pins"), name)
    result: dict[str, Any] = {
        "path": relative,
        "sha256": digest,
        "status": value["status"],
        "returncode": value.get("returncode"),
        "checked_at": value.get("checked_at"),
        "scope": value.get("scope"),
        "source_pins": pins,
    }
    for key in ("passed", "included_subtests", "duration_seconds", "actual_sigkills", "actual_zero_variance_groups_after_bootstrap",
                "actual_artifact_sha256", "actual_report_sha256", "qualifier_source_sha256",
                "qualifying_full_suite_path", "qualifying_full_suite_sha256",
                "qualifying_full_suite_tests", "cases", "parameter_count", "dtype", "torch_threads",
                "current_integration_stage"):
        if key in value:
            result[key] = value[key]
    if value.get("qualifying_full_suite_sha256"):
        core_path = root / RECEIPTS["core_cpu_suite"][0]
        if value["qualifying_full_suite_sha256"] != sha256_file(core_path):
            raise ValueError(f"{name}: qualifying suite receipt is stale")
    return result


def _candidate_snapshot(root: Path, controller: dict[str, Any], stages: dict[str, Any]) -> dict[str, Any]:
    raw_root = root / "data/raw/posttrain_research_20261209"
    status, status_sha = read_json(raw_root / "download_status.json")
    lock, lock_sha = read_json(raw_root / "source_assets.lock.json")
    if status.get("status") != "VERIFIED_ALL_DOWNLOADS" or status.get("completed") != status.get("total"):
        raise ValueError("isolated candidate downloads are incomplete")
    if status.get("errors") not in ([], None) or lock.get("status") != "PINNED_CANDIDATE_ASSETS_NOT_TRAINING_RELEASE":
        raise ValueError("isolated candidate download metadata is not clean")
    if status.get("total_bytes") != lock.get("total_bytes") or lock.get("total_bytes") != sum(
            int(asset.get("bytes", 0)) for asset in lock.get("assets", [])):
        raise ValueError("isolated candidate byte totals disagree")
    if stages["ISOLATED_PINNED_DOWNLOADS"].get("returncode") != 0:
        raise ValueError("download stage did not exit zero")
    controller_download = controller.get("isolated_candidate_download_status")
    if not isinstance(controller_download, dict) or any(
            controller_download.get(key) != status.get(key)
            for key in ("status", "completed", "total", "total_bytes", "errors", "updated_at")):
        raise ValueError("controller download summary does not match isolated candidate receipt")
    assets = []
    for asset in lock.get("assets", []):
        sidecar = raw_root / "raw" / asset["source_id"] / asset["revision"] / (asset["file"] + ".receipt.json")
        receipt, receipt_sha = read_json(sidecar)
        if receipt.get("status") != "VERIFIED_DOWNLOAD" or receipt.get("bytes") != asset.get("bytes"):
            raise ValueError(f"candidate asset receipt invalid: {asset.get('file')}")
        if asset.get("sha256") and receipt.get("actual_sha256") != asset["sha256"]:
            raise ValueError(f"candidate asset digest receipt mismatch: {asset.get('file')}")
        file_path = raw_root / "raw" / asset["source_id"] / asset["revision"] / asset["file"]
        if not file_path.is_file() or file_path.stat().st_size != asset["bytes"]:
            raise ValueError(f"candidate asset size mismatch: {asset.get('file')}")
        assets.append({**asset, "receipt_path": str(sidecar.relative_to(root)), "receipt_sha256": receipt_sha})

    toolace_path = raw_root / "review/toolace/toolace-review-v1.status.json"
    toolace, toolace_sha = read_json(toolace_path)
    conv = toolace.get("conversion", {})
    output_path = root / conv.get("output_path", "")
    review_root = (raw_root / "review/toolace").resolve()
    if (toolace.get("status") != "ISOLATED_TOOLACE_REVIEW_CANDIDATE_NOT_TRAINING_RELEASE"
            or toolace.get("release_status") != "REVIEW_CANDIDATE_NOT_RELEASED"
            or conv.get("release_status") != "REVIEW_CANDIDATE_NOT_RELEASED"
            or not output_path.is_file() or output_path.stat().st_size != conv.get("output_bytes")
            or not output_path.resolve().is_relative_to(review_root)):
        raise ValueError("ToolACE conversion receipt is not a complete review-only candidate")
    declared_toolace_output = Path(controller.get("isolated_toolace_review_path", ""))
    if not declared_toolace_output.is_absolute():
        declared_toolace_output = root / declared_toolace_output
    if declared_toolace_output.resolve() != output_path.resolve():
        raise ValueError("controller ToolACE output path does not match review receipt")
    if (conv.get("output_sha256") != toolace.get("conversion", {}).get("output_sha256")
            or conv.get("source_sha256") != next((a.get("sha256") for a in assets if a.get("source_id") == "team_ace_toolace" and a.get("kind") == "data"), None)):
        raise ValueError("ToolACE source/output digest provenance mismatch")
    adapter = root / "sft/src/yuformer_sft/toolace_research.py"
    if not adapter.is_file() or sha256_file(adapter) != toolace.get("adapter_source_sha256"):
        raise ValueError("ToolACE adapter source digest mismatch")
    sample_path = root / "data/posttrain/qualifications/parallel-posttrain-20261209-v31/toolace-bounded-sample-audit.json"
    declared_sample_path = Path(controller.get("bounded_shape_audit", ""))
    if not declared_sample_path.is_absolute():
        declared_sample_path = root / declared_sample_path
    if declared_sample_path.resolve() != sample_path.resolve():
        raise ValueError("controller bounded-audit path does not match the pinned sample receipt")
    sample, sample_sha = read_json(sample_path)
    if sample.get("status") != "SAMPLE_AUDIT_ONLY" or sample.get("content_emitted") is not False:
        raise ValueError("ToolACE bounded audit is not an audit-only receipt")
    return {
        "status": "ISOLATED_RESEARCH_CANDIDATES_REVIEW_ONLY_NOT_TRAINING_RELEASE",
        "downloads": {"path": "data/raw/posttrain_research_20261209/download_status.json", "sha256": status_sha,
                      "completed": status.get("completed"), "total": status.get("total"), "total_bytes": status.get("total_bytes"),
                      "asset_lock_sha256": lock_sha, "assets": assets},
        "toolace_conversion": {"path": str(toolace_path.relative_to(root)), "sha256": toolace_sha,
            "release_status": toolace["release_status"], "rows": conv.get("rows"),
            "source_sha256": conv.get("source_sha256"), "adapter_source_sha256": toolace.get("adapter_source_sha256"),
            "output_bytes": conv.get("output_bytes"), "output_sha256": conv.get("output_sha256"),
            "output_path": str(output_path.relative_to(root)), "data_publication_method": conv.get("data_publication_method"),
            "review_reason_occurrences": conv.get("review_reason_occurrences"),
            "review_reason_key_count": len(conv.get("review_reason_counts", {})),
            "known_review_reasons": {key: conv.get("review_reason_counts", {}).get(key) for key in (
                "assistant_call_encoding_unparsed", "synthetic_tool_observations_not_independently_verified",
                "tool_result_pairing_missing_or_ambiguous")},
            "not_established": conv.get("not_established")},
        "toolace_bounded_audit": {"path": str(sample_path.relative_to(root)), "sha256": sample_sha,
            "sampled_nonblank_records": sample.get("sampled_nonblank_records"), "sampled_bytes": sample.get("sampled_bytes"),
            "sampled_prefix_sha256": sample.get("sampled_prefix_sha256"), "coverage": sample.get("coverage"),
            "tool_schema_issue_record_counts": sample.get("tool_schema_issue_record_counts"),
            "message_shape_issue_record_counts": sample.get("message_shape_issue_record_counts"),
            "instruction_marker_record_counts": sample.get("instruction_marker_record_counts"),
            "not_assessed": sample.get("not_assessed"), "content_emitted": sample.get("content_emitted")},
    }


def _historical_pack_summary(root: Path) -> dict[str, Any]:
    origin, origin_sha = read_json(root / HISTORICAL_PACKS["pack_origin"])
    pilot, pilot_sha = read_json(root / HISTORICAL_PACKS["pilot_pack_origins"])
    if origin.get("status") != "ALL_SIX_ORIGIN_AUDITS_COMPLETE_NOT_RECIPE_OR_RELEASE":
        raise ValueError("historical pack-origin receipt status changed")
    if pilot.get("status") != "ACTUAL_ALL_THREE_WHOLE_RECORD_PILOT_PACKS_AND_SIX_ORIGINAL_SOURCE_AUDITS_COMPLETE_NOT_MODEL_RECIPE_RELEASE":
        raise ValueError("historical pilot-pack receipt status changed")
    old_stages = {}
    for name, row in origin.get("results", {}).items():
        result = row.get("result", {})
        old_stages[name] = {
            "checked_at": row.get("checked_at"), "status": row.get("status"),
            "split": result.get("split"), "stage": result.get("stage"),
            "manifest_sha256": result.get("manifest_sha256"),
            "tokenizer_sha256": result.get("tokenizer_sha256"),
            "curation_status_sha256": result.get("curation_status_sha256"),
            "source_pins": row.get("source_pins"),
            "remaining_gates": row.get("remaining_gates"),
        }
    pilot_phases = {}
    for variant, phases in pilot.get("variants", {}).items():
        pilot_phases[variant] = {}
        for phase, row in phases.items():
            pilot_phases[variant][phase] = {
                "manifest_path": row.get("manifest_path"), "manifest_sha256": row.get("manifest_sha256"),
                "producer": row.get("producer"), "independent_audit": row.get("independent_audit"),
                "context": row.get("context"), "num_packs": row.get("num_packs"),
                "optimizer_updates_per_single_pass": row.get("optimizer_updates_per_single_pass"),
                "sample_ids_repeated_between_phases": row.get("sample_ids_repeated_between_phases"),
                "counts": row.get("counts"),
            }
    return {
        "scope": "HISTORICAL_ONLY_ORIGINAL_PACK_ORIGIN_AUDITS; not promoted by current receipts",
        "pack_origin": {"path": HISTORICAL_PACKS["pack_origin"], "sha256": origin_sha,
                        "checked_at": origin.get("checked_at"), "status": origin.get("status"),
                        "completed_stages": origin.get("completed_stages"), "expected_stages": origin.get("expected_stages"),
                        "stage_results": old_stages},
        "whole_record_pilot_packs": {"path": HISTORICAL_PACKS["pilot_pack_origins"], "sha256": pilot_sha,
            "checked_at": pilot.get("checked_at"), "status": pilot.get("status"),
            "completed_independent_phase_audits": pilot.get("completed_independent_phase_audits"),
            "final_data_release_issued": pilot.get("final_data_release_issued"),
            "final_recipe_frozen": pilot.get("final_recipe_frozen"),
            "source_record_index_digest_inherited_not_rehashed": pilot.get("source_record_index_digest_inherited_not_rehashed"),
            "source_selection_proof_sha256": pilot.get("source_selection_proof_sha256"),
            "totals_per_variant": pilot.get("totals_per_variant"),
            "phase_origin_receipts": pilot_phases},
    }


def _prior_failed_attempts(root: Path) -> list[dict[str, Any]]:
    attempts = []
    for relative in PRIOR_ATTEMPTS:
        value, digest = read_json(root / relative)
        failed = []
        for stage_name, stage in value.get("stages", {}).items():
            if (stage.get("status") or "").startswith("FAIL_") or (
                    isinstance(stage.get("returncode"), int) and stage["returncode"] != 0):
                failed.append({"stage": stage_name, "status": stage.get("status"),
                               "returncode": stage.get("returncode"), "log_sha256": stage.get("log_sha256")})
        if not value.get("status", "").startswith("FAIL_") or not failed:
            raise ValueError(f"prior attempt is not recorded as failed: {relative}")
        attempts.append({"path": relative, "sha256": digest, "status": value.get("status"),
                         "updated_at": value.get("updated_at"), "failed_stages": failed})
    return attempts


def validate_narrow_eos(root: Path, eos: dict[str, Any]) -> None:
    if eos.get("status") != "PASS_EOS_GUARD_COMPATIBILITY_NARROW_NOT_REENCODING":
        raise ValueError("EOS compatibility receipt is not narrow PASS")
    if "no old pack bytes, databases, or arrays are rescanned or re-encoded" not in eos.get("scope", ""):
        raise ValueError("EOS receipt lacks narrow no-reencoding scope")
    if eos.get("pilot_history", {}).get("historical_packing_sha256") != eos.get("baseline", {}).get("sha256"):
        raise ValueError("EOS bridge no longer preserves historical packing identity")
    for key in ("tool", "test", "current_packing"):
        entry = eos.get(key)
        if not isinstance(entry, dict) or sha256_file(resolve_pin(root, entry.get("path", ""))) != entry.get("sha256"):
            raise ValueError(f"EOS {key} source digest mismatch")
    publisher = eos.get("receipt_publisher", {})
    if (sha256_file(resolve_pin(root, publisher.get("path", ""))) != publisher.get("sha256")
            or sha256_file(resolve_pin(root, publisher.get("test_path", ""))) != publisher.get("test_sha256")):
        raise ValueError("EOS receipt publisher source digest mismatch")
    for relative, expected in eos.get("pilot_history", {}).get("other_historical_sources_verified", {}).items():
        if sha256_file(resolve_pin(root, relative)) != expected:
            raise ValueError(f"EOS historical source digest mismatch: {relative}")
    probe = eos.get("tokenizer_probe", {})
    if (probe.get("eos_id") != 0
            or probe.get("packing_module_sha256") != eos.get("current_packing", {}).get("sha256")
            or sha256_file(resolve_pin(root, probe.get("tokenizer_json", ""))) != probe.get("tokenizer_json_sha256")
            or sha256_file(resolve_pin(root, probe.get("rust_extension_path", ""))) != probe.get("rust_extension_sha256")):
        raise ValueError("EOS tokenizer/Rust probe digest or EOS identity mismatch")


def validate_controller_stages(root: Path, controller: dict[str, Any]) -> dict[str, Any]:
    if controller.get("status") != CONTROLLER_STATUS or controller.get("returncode") != 0:
        raise ValueError("v31 controller is not a terminal PASS with returncode 0")
    stages = controller.get("stages")
    if not isinstance(stages, dict) or set(stages) != set(EXPECTED_STAGES):
        raise ValueError("v31 stage roster incomplete or changed")
    stage_summary = {}
    attempt_root = (root / CONTROLLER_REL).parent.resolve()
    for name in EXPECTED_STAGES:
        stage = stages[name]
        if stage.get("status") != "PASS_ACTUAL_CHILD_EXIT0" or stage.get("returncode") != 0:
            raise ValueError(f"v31 stage is not terminal PASS: {name}")
        log = Path(stage.get("log", ""))
        if not log.is_absolute():
            log = root / log
        if not log.resolve().is_relative_to(attempt_root) or not log.is_file() or sha256_file(log) != stage.get("log_sha256"):
            raise ValueError(f"v31 stage log hash/path mismatch: {name}")
        stage_summary[name] = {"status": stage["status"], "returncode": 0,
                               "log": str(log.relative_to(root)), "log_sha256": stage["log_sha256"],
                               "command": stage.get("command")}
    return stage_summary


def build_snapshot(root: Path) -> dict[str, Any]:
    root = root.resolve()
    controller, controller_sha = read_json(root / CONTROLLER_REL)
    controller_pins = verify_source_pins(root, controller.get("source_pins"), "v31 controller")
    stage_summary = validate_controller_stages(root, controller)
    stages = controller["stages"]

    core_path = root / RECEIPTS["core_cpu_suite"][0]
    declared_core = Path(controller.get("core_qualification", ""))
    if not declared_core.is_absolute():
        declared_core = root / declared_core
    if declared_core.resolve() != core_path.resolve():
        raise ValueError("controller core qualification path is not the current v31 receipt")
    core_sha = sha256_file(core_path)
    if controller.get("core_qualification_sha256") != core_sha:
        raise ValueError("controller core qualification digest is stale")
    receipts = {name: _receipt(root, name, rel, status) for name, (rel, status) in RECEIPTS.items()}
    core = receipts["core_cpu_suite"]
    driver = receipts["durable_driver_21"]
    if (core.get("returncode") != 0 or core.get("passed") != 418 or core.get("included_subtests") != 3):
        raise ValueError("v31 core suite receipt is not the expected 418-pass/3-subtest terminal proof")
    if driver.get("returncode") != 0 or driver.get("passed") != 21:
        raise ValueError("durable driver receipt is not the expected 21-test terminal proof")
    stage_bindings = {
        "native_online": "NATIVE_ONLINE", "durable_online": "DURABLE_ONLINE",
        "zero_infra_recovery": "ZERO_INFRA_RECOVERY", "prefill_reuse": "PREFILL_REUSE",
    }
    for receipt_name, stage_name in stage_bindings.items():
        detail = receipts[receipt_name].get("current_integration_stage")
        stage = stages[stage_name]
        if not isinstance(detail, dict) or any(detail.get(field) != stage.get(field) for field in (
                "status", "returncode", "log", "log_sha256", "command")):
            raise ValueError(f"{receipt_name}: detailed current integration stage differs from controller")
    eos_path = Path(controller.get("compatibility_receipt", ""))
    if not eos_path.is_absolute():
        eos_path = root / eos_path
    eos, eos_sha = read_json(eos_path)
    if controller.get("compatibility_receipt_sha256") != eos_sha:
        raise ValueError("narrow EOS compatibility receipt is stale or not PASS")
    validate_narrow_eos(root, eos)
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "CURRENT_SOURCE_CPU_AND_AUXILIARY_INTEGRATION_PASS_NOT_GPU_OR_CAPABILITY",
        "controller": {"path": str(CONTROLLER_REL), "sha256": controller_sha,
                       "checked_at": controller.get("updated_at"), "status": controller["status"],
                       "scope": controller.get("scope"), "source_pins": controller_pins},
        "current_receipts": receipts,
        "stage_receipts": stage_summary,
        "isolated_candidates": _candidate_snapshot(root, controller, stages),
        "eos_narrow_bridge": {"path": str(eos_path.relative_to(root)), "sha256": eos_sha,
            "status": eos["status"], "scope": eos["scope"], "baseline": eos.get("baseline"),
            "current_packing": eos.get("current_packing"), "pilot_history": eos.get("pilot_history"),
            "meaning": "Narrow EOS compatibility only; historical pack-origin dates and SHAs remain unchanged; no old pack re-encoding."},
        "historical_pack_origin": _historical_pack_summary(root),
        "prior_failed_attempts": _prior_failed_attempts(root),
        "interpretation": "Receipts establish current-source CPU/control behavior and isolated review-candidate handling. They do not establish a production recipe, GPU qualification, data release, or model capability.",
    }


def _bundle_path(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"bundle paths must be root-relative: {value}")
    resolved = (root / path).resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ValueError(f"bundle path escapes repository root: {value}")
    return resolved


def _sha_text(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _zero_returncode(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == 0


def _validate_bundle_stages(root: Path, bundle: dict[str, Any], controller: dict[str, Any],
                            core: dict[str, Any], core_sha: str,
                            controller_pins: dict[str, str], workflow_pins: dict[str, str]) -> dict[str, Any]:
    names = bundle.get("stages")
    stages = controller.get("stages")
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError("bundle stage roster is invalid")
    if not isinstance(stages, dict) or set(stages) != set(names):
        raise ValueError("controller stage roster is incomplete or has extras")
    origin_specs = bundle.get("stage_origins")
    origins = controller.get("stage_origins")
    if not isinstance(origin_specs, dict) or not isinstance(origins, dict) or set(origins) != set(names):
        raise ValueError("composed controller stage origin roster is incomplete")
    allowed_by_stage = {}
    for origin_name, origin_spec in origin_specs.items():
        for stage_name in origin_spec.get("stages", []):
            if stage_name in allowed_by_stage:
                raise ValueError(f"stage is assigned to multiple origins: {stage_name}")
            allowed_by_stage[stage_name] = (origin_name, origin_spec)
    if set(allowed_by_stage) != set(names):
        raise ValueError("manifest stage origin roster differs from composed stage roster")

    loaded_origins = {}
    for origin_name, origin_spec in origin_specs.items():
        origin_path = _bundle_path(root, origin_spec["path"])
        origin_receipt, origin_sha = read_json(origin_path)
        if origin_receipt.get("status") != origin_spec["status"]:
            raise ValueError(f"stage origin parent status mismatch: {origin_name}")
        if origin_spec.get("sha256") and origin_sha != origin_spec["sha256"]:
            raise ValueError(f"stage origin receipt digest mismatch: {origin_name}")
        if origin_name == "v33_failed_controller":
            origin_returncode = origin_receipt.get("returncode")
            if origin_returncode is not None and (
                    not isinstance(origin_returncode, int) or isinstance(origin_returncode, bool)
                    or origin_returncode == 0):
                raise ValueError("v33 failed parent controller cannot claim global returncode zero")
            origin_core = Path(origin_receipt.get("core_qualification", ""))
            if not origin_core.is_absolute():
                origin_core = root / origin_core
            if (origin_core.resolve(strict=False) != _bundle_path(root, bundle["core"]["path"])
                    or origin_receipt.get("core_qualification_sha256") != core_sha
                    or origin_receipt.get("source_pins") != controller_pins):
                raise ValueError("v33 passing stage origin no longer binds the unchanged current core")
        elif origin_name == "v34_sealed_stages":
            if not _zero_returncode(origin_receipt.get("returncode")):
                raise ValueError("v34 sealed stage receipt is not terminal success")
            if (origin_receipt.get("source_pins") != controller_pins
                    or origin_receipt.get("workflow_source_pins") != workflow_pins):
                raise ValueError("v34 sealed source closure differs from composed current pins")
        else:
            raise ValueError(f"unknown stage origin kind: {origin_name}")
        origin_stages = origin_receipt.get("stages")
        if not isinstance(origin_stages, dict) or set(origin_stages) != set(origin_spec["stages"]):
            raise ValueError(f"stage origin stage roster mismatch: {origin_name}")
        loaded_origins[origin_name] = (origin_path, origin_sha, origin_receipt, origin_stages)

    summary = {}
    for name in names:
        stage = stages[name]
        origin_name, origin_spec = allowed_by_stage[name]
        origin_path, origin_sha, origin_receipt, origin_stages = loaded_origins[origin_name]
        origin_ref = origins[name]
        if (not isinstance(origin_ref, dict) or origin_ref.get("path") != origin_spec["path"]
                or origin_ref.get("sha256") != origin_sha or origin_ref.get("stage") != name):
            raise ValueError(f"composed stage origin reference mismatch: {name}")
        origin_stage = origin_stages.get(name)
        if stage != origin_stage:
            raise ValueError(f"composed stage differs from its immutable origin record: {name}")
        if stage.get("status") != "PASS_ACTUAL_CHILD_EXIT0" or not _zero_returncode(stage.get("returncode")):
            raise ValueError(f"current stage is not a terminal success: {name}")
        if stage.get("lingering_owned_descendants") != []:
            raise ValueError(f"current stage has unresolved owned descendants: {name}")
        log = Path(stage.get("log", ""))
        if not log.is_absolute():
            log = root / log
        log = log.resolve(strict=False)
        if not log.is_relative_to(origin_path.parent) or not log.is_file():
            raise ValueError(f"stage log is missing or outside its immutable origin attempt: {name}")
        actual = sha256_file(log)
        if not _sha_text(stage.get("log_sha256")) or actual != stage["log_sha256"]:
            raise ValueError(f"stage log digest mismatch: {name}")
        command = stage.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError(f"stage command missing: {name}")
        summary[name] = {"status": stage["status"], "returncode": 0,
                         "log": str(log.relative_to(root)), "log_sha256": actual,
                         "command": command, "elapsed_seconds": stage.get("elapsed_seconds"),
                         "origin_path": str(origin_path.relative_to(root)), "origin_sha256": origin_sha,
                         "origin_status": origin_receipt["status"], "origin_stage": name}
    return summary


def _pytest_log_counts(path: Path) -> tuple[int, int]:
    if path.stat().st_size > MAX_STAGE_LOG_BYTES:
        raise ValueError("full-suite log exceeds bounded report read limit")
    with path.open("rb") as stream:
        raw = stream.read(MAX_STAGE_LOG_BYTES + 1)
    if len(raw) > MAX_STAGE_LOG_BYTES:
        raise ValueError("full-suite log exceeds bounded report read limit")
    content = raw.decode("utf-8", errors="replace")
    passed_match = re.search(r"(\d+) passed", content)
    if not passed_match:
        raise ValueError("full-suite log lacks an actual pytest passed count")
    for disposition in ("failed", "error", "skipped", "xfailed", "xpassed"):
        match = re.search(rf"(\d+) {disposition}", content)
        if match and int(match.group(1)) > 0:
            raise ValueError(f"full-suite log has non-passing pytest disposition: {disposition}")
    subtests_match = re.search(r"(\d+) subtests passed", content)
    return int(passed_match.group(1)), int(subtests_match.group(1)) if subtests_match else 0


def _validate_native_raw_report(root: Path, controller_pins: dict[str, str],
                                stage: dict[str, Any], receipt: dict[str, Any],
                                core: dict[str, Any], core_path: Path, core_sha: str,
                                lane: str, expected_basetemp: str) -> dict[str, Any]:
    command = stage.get("command", [])
    try:
        basetemp_index = command.index("--basetemp")
        command_basetemp = Path(command[basetemp_index + 1]).resolve(strict=False)
    except (ValueError, IndexError):
        raise ValueError(f"current native {lane} report lacks the core pytest --basetemp") from None
    declared_basetemp = Path(expected_basetemp)
    if not declared_basetemp.is_absolute():
        raise ValueError("native pytest basetemp must be an explicit absolute isolated scratch path")
    declared_basetemp = declared_basetemp.resolve(strict=False)
    if command_basetemp != declared_basetemp:
        raise ValueError(f"current native {lane} pytest basetemp differs from iteration manifest")

    origin_value = receipt.get("qualification_report_origin")
    if not isinstance(origin_value, str) or not Path(origin_value).is_absolute():
        raise ValueError(f"current native {lane} report origin must be an absolute collected artifact path")
    origin_path = Path(origin_value)
    origin = origin_path.resolve(strict=False)
    if origin_path.is_symlink() or not origin.is_relative_to(declared_basetemp) or not origin.is_file():
        raise ValueError(f"current native {lane} raw report is missing or outside current pytest basetemp")
    raw_report, raw_sha = read_json(origin)
    if (raw_sha != receipt.get("actual_report_sha256")
            or raw_report.get("status") != receipt.get("status")
            or raw_report.get("checked_at") != receipt.get("checked_at")):
        raise ValueError(f"current native {lane} raw report digest/status differs from collected receipt")
    if (receipt.get("qualifying_full_suite_path") != str(core_path.relative_to(root))
            or receipt.get("qualifying_full_suite_sha256") != core_sha
            or receipt.get("qualifying_full_suite_tests") != core.get("passed")):
        raise ValueError(f"current native {lane} receipt does not bind the current core qualification")

    raw_pins = raw_report.get("source_pins")
    if isinstance(raw_pins, dict) and raw_pins:
        provenance = raw_pins.items()
    elif lane == "sft" and isinstance(raw_report.get("qualifier_source"), str):
        provenance = [(raw_report["qualifier_source"], raw_report.get("qualifier_source_sha256"))]
    else:
        raise ValueError(f"current native {lane} raw report has no verifiable source provenance")
    checked = 0
    for name, expected_sha in provenance:
        if not isinstance(name, str) or not _sha_text(expected_sha):
            raise ValueError(f"current native {lane} raw report has malformed source provenance")
        source_path = Path(name)
        if not source_path.is_absolute():
            source_path = root / source_path
        source = source_path.resolve(strict=False)
        if source.is_relative_to(root):
            relative = str(source.relative_to(root))
            if controller_pins.get(relative) != expected_sha:
                raise ValueError(f"current native {lane} raw report source is outside current source closure: {relative}")
        elif source.is_relative_to(declared_basetemp):
            pass  # Pytest may pin a generated fixture file inside this exact current run.
        else:
            raise ValueError(f"current native {lane} raw report source escapes repository/current pytest output")
        if source_path.is_symlink() or not source.is_file() or sha256_file(source) != expected_sha:
            raise ValueError(f"current native {lane} raw report source digest mismatch: {name}")
        checked += 1
    if not checked:
        raise ValueError(f"current native {lane} raw report source closure is empty")
    return {"origin": str(origin), "sha256": raw_sha, "source_pin_count": checked,
            "pytest_basetemp": expected_basetemp}


def _controller_receipt_ref(root: Path, controller: dict[str, Any], key: str,
                            expected_path: str, actual_sha: str) -> None:
    ref = controller.get(key)
    if isinstance(ref, dict):
        ref_value = ref.get("path", "")
        ref_sha = ref.get("sha256")
    elif isinstance(ref, str):
        ref_value = ref
        ref_sha = controller.get(key + "_sha256")
    else:
        raise ValueError(f"controller receipt reference missing: {key}")
    ref_path = Path(ref_value)
    if not ref_path.is_absolute():
        ref_path = root / ref_path
    expected = _bundle_path(root, expected_path)
    if ref_path.resolve(strict=False) != expected or ref_sha != actual_sha:
        raise ValueError(f"controller receipt reference mismatch: {key}")


def _validate_command_args(stage: dict[str, Any], pairs: dict[str, str]) -> None:
    command = stage.get("command", [])
    for option, value in pairs.items():
        try:
            index = command.index(option)
        except ValueError:
            raise ValueError(f"stage command missing {option}") from None
        if index + 1 >= len(command) or Path(command[index + 1]).resolve(strict=False) != Path(value).resolve(strict=False):
            raise ValueError(f"stage command {option} does not match the receipt path")


def _validate_bundle_source_asset(root: Path, bundle: dict[str, Any], data_root: Path) -> dict[str, dict[str, Any]]:
    lock_path = data_root / "source_assets.lock.json"
    lock, lock_sha = read_json(lock_path)
    if lock.get("status") != "PINNED_CANDIDATE_ASSETS_NOT_TRAINING_RELEASE":
        raise ValueError("source asset lock does not retain candidate-only status")
    assets = {}
    for source_name in ("toolace", "ultraif"):
        spec = bundle["research_data"][source_name]
        matches = [a for a in lock.get("assets", []) if a.get("source_id") == spec["source_id"] and a.get("kind") == "data"]
        if len(matches) != 1:
            raise ValueError(f"asset lock must contain exactly one {source_name} data asset")
        asset = matches[0]
        for field in ("repo", "revision", "file", "bytes", "sha256", "license"):
            if asset.get(field) != spec.get(field):
                raise ValueError(f"asset lock {source_name}.{field} differs from bundle manifest")
        sidecar = data_root / "raw" / spec["source_id"] / spec["revision"] / (spec["file"] + ".receipt.json")
        sidecar_value, sidecar_sha = read_json(sidecar)
        if (sidecar_value.get("status") != "VERIFIED_DOWNLOAD" or sidecar_value.get("bytes") != spec["bytes"]
                or sidecar_value.get("actual_sha256") != spec["sha256"]
                or any(sidecar_value.get(field) != spec.get(field)
                       for field in ("repo", "revision", "file", "license"))):
            raise ValueError(f"download sidecar does not match {source_name} manifest")
        raw_path = data_root / "raw" / spec["source_id"] / spec["revision"] / spec["file"]
        if not raw_path.is_file() or raw_path.stat().st_size != spec["bytes"]:
            raise ValueError(f"pinned {source_name} source file is absent or wrong size")
        assets[source_name] = {"asset_lock_sha256": lock_sha, "asset": asset,
                               "download_receipt_path": str(sidecar.relative_to(root)),
                               "download_receipt_sha256": sidecar_sha}
    return assets


def _validate_reused_dependencies(root: Path, bundle: dict[str, Any], controller: dict[str, Any],
                                  controller_pins: dict[str, str], workflow_pins: dict[str, str]) -> dict[str, Any]:
    spec = bundle["reused_dependencies"]
    recheck_path = spec["recheck_receipt"]["path"]
    recheck, recheck_sha = read_json(_bundle_path(root, recheck_path))
    if recheck.get("status") != spec["recheck_receipt"]["status"]:
        raise ValueError("v34 dependency recheck is missing or not terminal PASS")
    recheck_pins = verify_source_pins(root, recheck.get("source_pins"), "v32 unchanged-dependency recheck")
    if recheck_pins != controller_pins:
        raise ValueError("dependency recheck source closure differs from composed current-source pins")
    recheck_workflow_pins = verify_source_pins(root, recheck.get("workflow_source_pins"),
                                               "v34 dependency-recheck workflow")
    if recheck_workflow_pins != workflow_pins:
        raise ValueError("dependency recheck workflow closure differs from composed workflow pins")
    _controller_receipt_ref(root, controller, "reused_dependency_proofs", recheck_path, recheck_sha)
    prior = recheck.get("prior_proofs")
    if not isinstance(prior, dict):
        raise ValueError("recheck omitted original and fresh RL proof records")
    original = {}
    for item in spec["original_rl_auxiliaries"]:
        path = item["path"]
        value, digest = read_json(_bundle_path(root, path))
        key = Path(path).name
        saved = prior.get(key)
        if (not isinstance(saved, dict) or saved.get("sha256") != digest
                or saved.get("status") != value.get("status")
                or saved.get("original_checked_at") != value.get("checked_at")
                or saved.get("execution_kind") != "REUSED_UNCHANGED_PRIOR"
                or saved.get("path") not in {path, str((root / path).resolve())}):
            raise ValueError(f"original RL proof reference changed or was redated: {path}")
        if not str(value.get("status", "")).startswith(item["status_prefix"]):
            raise ValueError(f"original RL proof status changed: {path}")
        original_pins = verify_source_pins(root, value.get("source_pins"), key)
        if saved.get("source_pins") != original_pins:
            raise ValueError(f"original RL proof source pins changed: {path}")
        original[key] = {"path": path, "sha256": digest, "status": value["status"],
                         "original_checked_at": value.get("checked_at"),
                         "scope": value.get("scope"), "source_pins": original_pins,
                         "execution_kind": "REUSED_UNCHANGED_PRIOR"}

    driver_spec = bundle["fresh_driver_receipt"]
    driver_path = driver_spec["path"]
    driver, driver_sha = read_json(_bundle_path(root, driver_path))
    if (driver.get("status") != driver_spec["status"] or not _zero_returncode(driver.get("returncode"))
            or driver.get("passed") != driver_spec["passed"]):
        raise ValueError("fresh durable driver receipt is not the configured actual 21-test PASS")
    driver_pins = verify_source_pins(root, driver.get("source_pins"), "fresh durable driver v3")
    if any(controller_pins.get(path) != digest for path, digest in driver_pins.items()):
        raise ValueError("fresh durable driver source pins are not an exact subset of current core pins")
    driver_stage = controller.get("stages", {}).get(driver_spec["stage"])
    if (not isinstance(driver_stage, dict) or driver.get("stage") != driver.get("current_integration_stage")
            or not isinstance(driver.get("current_integration_stage"), dict)
            or any(driver["current_integration_stage"].get(field) != driver_stage.get(field)
                   for field in ("status", "returncode", "log", "log_sha256", "command"))):
        raise ValueError("fresh durable driver receipt does not bind its sealed current stage")
    driver_key = Path(driver_path).name
    saved_driver = prior.get(driver_key)
    if (not isinstance(saved_driver, dict) or saved_driver.get("path") not in
            {driver_path, str(_bundle_path(root, driver_path))}
            or saved_driver.get("sha256") != driver_sha
            or saved_driver.get("status") != driver.get("status")
            or saved_driver.get("original_checked_at") != driver.get("checked_at")
            or saved_driver.get("source_pins") != driver_pins
            or saved_driver.get("execution_kind") != "FRESH_DRIVER_UNIT_RERUN"
            or saved_driver.get("actual_tests_run") != driver_spec["passed"]):
        raise ValueError("recheck does not bind the actual fresh durable driver rerun")
    expected_prior_names = {Path(item["path"]).name for item in spec["original_rl_auxiliaries"]} | {driver_key}
    if set(prior) != expected_prior_names:
        raise ValueError("recheck prior_proofs roster mixes reused and fresh driver proofs")

    eos_path = spec["eos_receipt"]
    eos, eos_sha = read_json(_bundle_path(root, eos_path))
    eos_ref = recheck.get("eos_compatibility")
    expected_eos_path = _bundle_path(root, eos_path)
    if (not isinstance(eos_ref, dict) or eos_ref.get("sha256") != eos_sha
            or Path(eos_ref.get("path", "")).resolve(strict=False) != expected_eos_path
            or eos_ref.get("original_checked_at") != eos.get("checked_at")):
        raise ValueError("recheck EOS pointer changed or was redated")
    validate_narrow_eos(root, eos)
    return {"recheck": {"path": recheck_path, "sha256": recheck_sha,
                         "status": recheck["status"], "checked_at": recheck.get("checked_at")},
            "original_rl_auxiliaries": original,
            "fresh_driver_control": {"path": driver_path, "sha256": driver_sha,
                "status": driver["status"], "checked_at": driver.get("checked_at"),
                "passed": driver["passed"], "execution_kind": "FRESH_DRIVER_UNIT_RERUN",
                "source_pins": driver_pins},
            "eos_narrow_bridge": {"path": eos_path, "sha256": eos_sha,
                "original_checked_at": eos.get("checked_at"), "status": eos["status"],
                "scope": eos["scope"], "baseline": eos.get("baseline"),
                "current_packing": eos.get("current_packing"), "pilot_history": eos.get("pilot_history")}}


def _validate_composed_prior_failures(root: Path, bundle: dict[str, Any],
                                      controller: dict[str, Any]) -> list[dict[str, Any]]:
    expected = bundle.get("prior_failed_attempts")
    actual = controller.get("prior_failed_attempts")
    if not isinstance(expected, list) or not isinstance(actual, list):
        raise ValueError("composed controller or manifest omitted preserved failed-attempt references")
    required = {spec["path"]: spec for spec in expected if spec.get("controller_reference_required") is True}
    historical = {spec["path"]: spec for spec in expected if spec.get("controller_reference_required") is False}
    if len(required) + len(historical) != len(expected):
        raise ValueError("failed-attempt manifest must declare which receipts contribute to composition")
    actual_by_path = {}
    for ref in actual:
        if not isinstance(ref, dict) or not isinstance(ref.get("path"), str) or ref["path"] in actual_by_path:
            raise ValueError("composed failed-attempt references are malformed or duplicated")
        actual_by_path[ref["path"]] = ref
    if set(actual_by_path) != set(required):
        raise ValueError("composed controller references a historical-only failure or omits a contributing failure")
    summary = []
    for spec in expected:
        ref = actual_by_path.get(spec["path"])
        if spec["controller_reference_required"] and (
                ref.get("sha256") != spec["sha256"] or ref.get("status") != spec["status"]):
            raise ValueError("composed failed-attempt reference differs from its versioned manifest")
        value, digest = read_json(_bundle_path(root, spec["path"]))
        if digest != spec["sha256"] or value.get("status") != spec["status"]:
            raise ValueError(f"preserved failed-attempt receipt changed: {spec['path']}")
        if value.get("status") != "FAIL_CURRENT_DATA_ITERATION_PRESERVE_ACTUAL_LOGS_NO_RELEASE":
            raise ValueError(f"historical attempt is not a preserved failure: {spec['path']}")
        try:
            datetime.fromisoformat(str(value["updated_at"]).replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"preserved failed-attempt receipt has no valid date: {spec['path']}") from None
        summary.append({"path": spec["path"], "sha256": digest, "status": value["status"],
                        "updated_at": value["updated_at"], "error": value.get("error"),
                        "contributed_stage_origin": spec["controller_reference_required"]})
    return summary


def _validate_research_candidate(root: Path, bundle: dict[str, Any], controller: dict[str, Any],
                                 controller_pins: dict[str, str], source_assets: dict[str, dict[str, Any]],
                                 stage_receipts: dict[str, Any]) -> dict[str, Any]:
    data_root = root / "data/raw/posttrain_research_20261209"
    summaries = {}
    for source_name in ("toolace", "ultraif"):
        spec = bundle["research_data"][source_name]
        receipt_path = _bundle_path(root, spec["receipt"])
        receipt, receipt_sha = read_json(receipt_path)
        if receipt.get("status") != spec["status"] or receipt.get("release_status") != spec["release_status"]:
            raise ValueError(f"{source_name} receipt is not an isolated review candidate")
        controller_key = "toolace_v2_receipt" if source_name == "toolace" else "ultraif_v1_receipt"
        _controller_receipt_ref(root, controller, controller_key, spec["receipt"], receipt_sha)
        conv = receipt.get("conversion") if source_name == "toolace" else receipt
        if not isinstance(conv, dict):
            raise ValueError(f"{source_name} conversion receipt is malformed")
        output_path_value = conv.get("output_path") if source_name == "toolace" else conv.get("output", {}).get("path")
        output_bytes = conv.get("output_bytes") if source_name == "toolace" else conv.get("output", {}).get("bytes")
        output_sha = conv.get("output_sha256") if source_name == "toolace" else conv.get("output", {}).get("sha256")
        rows = conv.get("rows") if source_name == "toolace" else conv.get("output", {}).get("rows_actually_parsed")
        expected_output = _bundle_path(root, spec["output"])
        claimed_output = Path(output_path_value or "")
        if not claimed_output.is_absolute():
            claimed_output = root / claimed_output
        review_root = (data_root / "review" / source_name).resolve()
        if (claimed_output.resolve(strict=False) != expected_output
                or not expected_output.resolve(strict=False).is_relative_to(review_root)
                or not expected_output.is_file() or expected_output.stat().st_size != output_bytes
                or not _sha_text(output_sha) or not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0):
            raise ValueError(f"{source_name} output path/size/digest/row summary is invalid")
        asset = source_assets[source_name]["asset"]
        source_sha = conv.get("source_sha256") if source_name == "toolace" else conv.get("source", {}).get("sha256")
        source_bytes = conv.get("source_bytes") if source_name == "toolace" else conv.get("source", {}).get("bytes")
        if source_sha != asset["sha256"] or source_bytes != asset["bytes"]:
            raise ValueError(f"{source_name} conversion is not bound to the pinned source asset")
        if source_name == "toolace":
            adapter_sha = receipt.get("adapter_source_sha256")
            adapter_path = "sft/src/yuformer_sft/toolace_research.py"
            candidate_policy_summary = {"review_reason_occurrences": conv.get("review_reason_occurrences"),
                                        "not_established": conv.get("not_established")}
        else:
            adapter = receipt.get("adapter_source", {})
            adapter_sha = adapter.get("sha256")
            adapter_path = "sft/src/yuformer_sft/ultraif_research.py"
            policy = receipt.get("candidate_policy", {})
            if (policy.get("status") != "review_only_not_released"
                    or policy.get("diagnostic_packing_status") != "requires_explicit_parent_authorization"
                    or policy.get("history_target_mask_policy_resolved") is not False
                    or policy.get("final_output_only_masking_claimed") is not False
                    or policy.get("automatic_rl_reward") != "not_emitted"
                    or receipt.get("source", {}).get("exact_teacher_checkpoint_or_row_identity") != "not_pinned"):
                raise ValueError("UltraIF receipt must preserve its review, unresolved-history, and teacher limits")
            candidate_policy_summary = {"history_target_mask_policy_resolved": False,
                "final_output_only_masking_claimed": False, "automatic_rl_reward": "not_emitted",
                "teacher_identity": "not_pinned"}
            publisher = receipt.get("publication_source", {})
            if (publisher.get("contract") != "yuformer-cooperative-write-once-flock-v1"
                    or controller_pins.get("sft/src/yuformer_sft/publication.py") != publisher.get("sha256")):
                raise ValueError("UltraIF receipt publisher source binding is stale")
        if controller_pins.get(adapter_path) != adapter_sha:
            raise ValueError(f"{source_name} adapter source binding is stale")
        if source_name == "ultraif" and rows != conv.get("source", {}).get("rows_actually_parsed"):
            raise ValueError("UltraIF actual input/output row counts differ")

        sample_path = spec["sample"]
        sample, sample_sha = read_json(_bundle_path(root, sample_path))
        if sample.get("status") != "SAMPLE_AUDIT_ONLY" or sample.get("content_emitted") is not False:
            raise ValueError(f"{source_name} bounded sample is not audit-only")
        sample_key = "toolace-v2" if source_name == "toolace" else "ultraif-v1"
        sample_ref = controller.get("bounded_samples", {}).get(sample_key)
        if not isinstance(sample_ref, dict) or sample_ref.get("sha256") != sample_sha:
            raise ValueError(f"controller bounded sample reference mismatch: {source_name}")
        sample_ref_path = Path(sample_ref.get("path", ""))
        if not sample_ref_path.is_absolute():
            sample_ref_path = root / sample_ref_path
        if sample_ref_path.resolve(strict=False) != _bundle_path(root, sample_path):
            raise ValueError(f"controller bounded sample path mismatch: {source_name}")
        _validate_command_args(controller["stages"][spec["sample_stage"]],
                                {"--input": str(expected_output), "--out": str(_bundle_path(root, sample_path))})
        _validate_command_args(controller["stages"][spec["conversion_stage"]],
                                {"--input": str(data_root / "raw" / spec["source_id"] / spec["revision"] / spec["file"]),
                                 "--output": str(expected_output)})
        summaries[source_name] = {
            "receipt_path": spec["receipt"], "receipt_sha256": receipt_sha,
            "status": receipt["status"], "release_status": receipt["release_status"],
            "source": {"repo": spec["repo"], "revision": spec["revision"], "file": spec["file"],
                       "bytes": source_bytes, "sha256": source_sha, "license": spec["license"]},
            "output_path": spec["output"], "output_bytes": output_bytes,
            "output_sha256": output_sha, "rows_actually_parsed": rows,
            "adapter_source_sha256": adapter_sha,
            "review_policy": candidate_policy_summary,
            "sample": {"path": sample_path, "sha256": sample_sha,
                       "sampled_nonblank_records": sample.get("sampled_nonblank_records"),
                       "sampled_bytes": sample.get("sampled_bytes"),
                       "coverage": sample.get("coverage"), "not_assessed": sample.get("not_assessed")},
        }
    return {"status": "ISOLATED_RESEARCH_REVIEW_ONLY_NOT_TRAINING_RELEASE", "candidates": summaries}



def _validate_fresh_stages(root: Path, bundle: dict[str, Any], controller: dict[str, Any]) -> dict[str, Any]:
    names = bundle.get("stages")
    expected_names = ["SMALL_CURRENT_DATA_AST_CONTROLS", "FULL_CURRENT_SFT_RL_CPU_SUITE",
        "FRESH_DURABLE_DRIVER_CONTROLS", "TOOLACE_V2_EXISTING_REVIEW_RECHECK",
        "ULTRAIF_V2_STREAMED_REVIEW", "TOOLACE_V2_BOUNDED_SHAPE", "ULTRAIF_V2_BOUNDED_SHAPE"]
    stages = controller.get("stages")
    if names != expected_names:
        raise ValueError("fresh bundle manifest stage roster differs from the agreed seven fresh stages")
    if not isinstance(stages, dict) or set(stages) != set(names):
        raise ValueError("fresh controller stage roster is incomplete or has extras")
    attempt_dir = _bundle_path(root, bundle["controller"]["path"]).parent.resolve()
    result = {}
    for name in names:
        stage = stages[name]
        if stage.get("status") != "PASS_ACTUAL_CHILD_EXIT0" or not _zero_returncode(stage.get("returncode")):
            raise ValueError(f"fresh stage is not an actual child exit 0: {name}")
        if stage.get("lingering_owned_descendants") != []:
            raise ValueError(f"fresh stage has lingering owned descendants: {name}")
        command = stage.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError(f"fresh stage command missing: {name}")
        log = Path(stage.get("log", ""))
        if not log.is_absolute():
            log = root / log
        log = log.resolve(strict=False)
        if not log.is_relative_to(attempt_dir) or not log.is_file():
            raise ValueError(f"fresh stage log is missing or outside its fresh attempt: {name}")
        actual = sha256_file(log)
        if not _sha_text(stage.get("log_sha256")) or actual != stage["log_sha256"]:
            raise ValueError(f"fresh stage log digest mismatch: {name}")
        result[name] = {"status": stage["status"], "returncode": 0,
                        "log": str(log.relative_to(root)), "log_sha256": actual,
                        "command": command, "elapsed_seconds": stage.get("elapsed_seconds"),
                        "origin": "fresh_schema3_controller_stage"}
    return result


def _validate_ultraif_v2_contract(root: Path, spec: dict[str, Any], receipt: dict[str, Any],
                                  controller_pins: dict[str, str]) -> dict[str, Any]:
    if (receipt.get("schema_version") != 2
            or receipt.get("status") != "ISOLATED_ULTRAIF_V2_REVIEW_CANDIDATE_NOT_TRAINING_RELEASE"
            or receipt.get("release_status") != "REVIEW_CANDIDATE_NOT_RELEASED"):
        raise ValueError("UltraIF v2 receipt schema/status is not candidate-only")
    try:
        datetime.fromisoformat(str(receipt["checked_at"]).replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError):
        raise ValueError("UltraIF v2 receipt has no actual checked_at") from None
    source = receipt.get("source")
    counts = receipt.get("counts")
    review = receipt.get("review_output")
    quarantine = receipt.get("quarantine_ledger")
    if not all(isinstance(item, dict) for item in (source, counts, review, quarantine)):
        raise ValueError("UltraIF v2 source/count/output sections are malformed")
    for key in ("repo", "revision", "file", "bytes", "sha256", "license", "file_commit"):
        if key == "file_commit" and key not in spec:
            continue
        expected = spec.get(key)
        actual = source.get(key)
        if key == "bytes" and source.get("bytes") == spec.get("bytes"):
            continue
        if actual != expected:
            raise ValueError(f"UltraIF v2 source.{key} differs from manifest")
    count_values = (counts.get("source_rows_total"), counts.get("review_rows"), counts.get("quarantined_rows"),
                    source.get("rows_actually_parsed"))
    if (any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in count_values)
            or counts.get("source_rows_total") <= 0
            or source.get("rows_actually_parsed") != counts.get("source_rows_total")
            or counts.get("review_plus_quarantine_equals_source") is not True
            or counts.get("source_rows_total") != counts.get("review_rows") + counts.get("quarantined_rows")):
        raise ValueError("UltraIF v2 source/review/quarantine row conservation failed")
    reason_counts = counts.get("quarantine_rows_by_reason")
    if (not isinstance(reason_counts, dict)
            or any(not isinstance(code, str) or not isinstance(n, int) or isinstance(n, bool) or n <= 0
                   for code, n in reason_counts.items())
            or sum(reason_counts.values()) != counts.get("quarantined_rows")):
        raise ValueError("UltraIF v2 quarantine reason counts do not reconcile")
    expected_paths = ((review, "output", spec["output"]),
                      (quarantine, "quarantine", spec["quarantine_output"]))
    output_summary = {}
    for section, label, relative in expected_paths:
        destination = root / relative
        expected = _bundle_path(root, relative)
        claimed = Path(section.get("path", ""))
        if not claimed.is_absolute():
            claimed = root / claimed
        byte_count = section.get("bytes")
        digest = section.get("sha256")
        if (destination.is_symlink() or claimed.resolve(strict=False) != expected or not expected.is_file()
                or not isinstance(byte_count, int) or isinstance(byte_count, bool) or byte_count < 0
                or expected.stat().st_size != byte_count or not _sha_text(digest)):
            raise ValueError(f"UltraIF v2 {label} path/size/digest is invalid")
        if label == "quarantine" and section.get("contains_source_content") is not False:
            raise ValueError("UltraIF v2 quarantine ledger may not contain source content")
        output_summary[label] = {"path": relative, "bytes": byte_count, "sha256": digest,
                                 "rows": counts["review_rows" if label == "output" else "quarantined_rows"]}
    if output_summary["quarantine"]["rows"] == 0 and output_summary["quarantine"]["bytes"] != 0:
        raise ValueError("empty UltraIF v2 quarantine must have zero ledger bytes")
    bounds = receipt.get("resource_bounds", {})
    if (bounds.get("max_input_bytes") != source.get("bytes")
            or bounds.get("source_bytes_read") != source.get("bytes")
            or bounds.get("source_rows_read") != counts.get("source_rows_total")
            or bounds.get("review_rows_written") != counts.get("review_rows")
            or bounds.get("quarantine_rows_written") != counts.get("quarantined_rows")
            or bounds.get("review_output_bytes") != review.get("bytes")
            or bounds.get("quarantine_ledger_bytes") != quarantine.get("bytes")
            or not isinstance(bounds.get("max_record_bytes"), int)
            or isinstance(bounds.get("max_record_bytes"), bool)
            or bounds.get("max_record_bytes") <= 0
            or not isinstance(bounds.get("max_review_output_bytes"), int)
            or isinstance(bounds.get("max_review_output_bytes"), bool)
            or not isinstance(bounds.get("max_quarantine_bytes"), int)
            or isinstance(bounds.get("max_quarantine_bytes"), bool)
            or bounds.get("max_review_output_bytes") <= 0 or bounds.get("max_quarantine_bytes") <= 0
            or review.get("bytes") > bounds.get("max_review_output_bytes")
            or quarantine.get("bytes") > bounds.get("max_quarantine_bytes")):
        raise ValueError("UltraIF v2 source/output byte accounting or bounds mismatch")
    adapter = receipt.get("adapter_source", {})
    contract = receipt.get("data_contract_source", {})
    publisher = receipt.get("publication_source", {})
    pin_paths = {
        "sft/src/yuformer_sft/ultraif_research.py": adapter.get("sha256"),
        "sft/src/yuformer_sft/data_contract.py": contract.get("sha256"),
        "sft/src/yuformer_sft/publication.py": publisher.get("sha256"),
    }
    for path, digest in pin_paths.items():
        if not _sha_text(digest) or controller_pins.get(path) != digest:
            raise ValueError(f"UltraIF v2 current source binding is stale: {path}")
    if adapter.get("version") != "ultraif-review-adapter-v2":
        raise ValueError("UltraIF adapter version is not v2")
    if publisher.get("contract") != "yuformer-cooperative-write-once-flock-v1":
        raise ValueError("UltraIF v2 publication contract is not the qualified publisher")
    policy = receipt.get("candidate_policy", {})
    if (policy.get("status") != "review_only_not_released"
            or policy.get("diagnostic_packing_status") != "requires_explicit_parent_authorization"
            or policy.get("canonical_alternating_user_first_history_only") is not True
            or policy.get("noncanonical_rows_in_review_output") is not False
            or policy.get("history_target_mask_policy_resolved") is not False
            or policy.get("final_output_only_masking_claimed") is not False
            or policy.get("automatic_rl_reward") != "not_emitted"
            or source.get("exact_teacher_checkpoint_or_row_identity") != "not_pinned"):
        raise ValueError("UltraIF v2 candidate policy/teacher/history constraints changed")
    before, after = source.get("stat_before"), source.get("stat_after")
    if not isinstance(before, dict) or before != after or source.get("full_input_stream_sha256_verified") is not True:
        raise ValueError("UltraIF source identity/stat verification is incomplete")
    return {"schema_version": 2, "source_rows_total": counts["source_rows_total"],
            "review_rows": counts["review_rows"], "quarantined_rows": counts["quarantined_rows"],
            "quarantine_rows_by_reason": counts.get("quarantine_rows_by_reason", {}),
            "outputs": output_summary, "adapter_source_sha256": adapter["sha256"],
            "data_contract_source_sha256": contract["sha256"],
            "publication_source_sha256": publisher["sha256"], "candidate_policy": policy}


def _validate_toolace_v2_recheck(root: Path, bundle: dict[str, Any], controller: dict[str, Any],
                                 controller_pins: dict[str, str]) -> dict[str, Any]:
    spec = bundle["research_data"]["toolace"]
    recheck_spec = bundle["toolace_recheck"]
    path = recheck_spec["path"]
    value, digest = read_json(_bundle_path(root, path))
    if value.get("status") != "PASS_EXISTING_TOOLACE_V2_BYTES_AND_NARROW_DEPS_NOT_FRESH_CONVERSION":
        raise ValueError("ToolACE v2 recheck receipt is not the expected narrow PASS")
    _controller_receipt_ref(root, controller, "toolace_v2_recheck_receipt", path, digest)
    _controller_receipt_ref(root, controller, "toolace_v2_receipt", spec["receipt"],
                             read_json(_bundle_path(root, spec["receipt"]))[1])
    pins = value.get("source_pins")
    narrow = {p: controller_pins.get(p) for p in (
        "sft/src/yuformer_sft/toolace_research.py", "sft/src/yuformer_sft/publication.py",
        "sft/src/yuformer_sft/data_contract.py")}
    if pins != narrow or any(not _sha_text(v) for v in narrow.values()):
        raise ValueError("ToolACE v2 recheck narrow dependency pins differ from current closure")
    for name, sha in pins.items():
        if sha256_file(_bundle_path(root, name)) != sha:
            raise ValueError(f"ToolACE v2 recheck dependency is stale: {name}")
    old_controller_path = _bundle_path(root, recheck_spec["original_controller"])
    old, old_sha = read_json(old_controller_path)
    origin = value.get("original_conversion", {})
    if (origin.get("controller_path") != recheck_spec["original_controller"]
            or origin.get("controller_sha256") != old_sha
            or origin.get("controller_status") != "FAIL_RECOVERY_PRESERVE_ACTUAL_STAGES_AND_ORIGINAL_CORE"
            or old.get("status") != origin.get("controller_status")
            or origin.get("controller_updated_at") != old.get("updated_at")):
        raise ValueError("ToolACE recheck failed-parent provenance mismatch")
    stage_name = recheck_spec["original_stage"]
    old_stage = old.get("stages", {}).get(stage_name)
    if (not isinstance(old_stage, dict) or old_stage.get("status") != "PASS_ACTUAL_CHILD_EXIT0"
            or not _zero_returncode(old_stage.get("returncode"))
            or old_stage.get("lingering_owned_descendants") != []
            or origin.get("stage") != old_stage
            or origin.get("stage_name") != stage_name):
        raise ValueError("ToolACE recheck does not bind the original successful converter child")
    _validate_command_args(controller["stages"][recheck_spec["stage"]],
                           {"--root": str(root), "--out": str(_bundle_path(root, path))})
    old_log = Path(old_stage.get("log", ""))
    if not old_log.is_absolute():
        old_log = root / old_log
    old_log = old_log.resolve(strict=False)
    if (not old_log.is_relative_to(old_controller_path.parent.resolve()) or not old_log.is_file()
            or sha256_file(old_log) != old_stage.get("log_sha256")):
        raise ValueError("ToolACE original conversion log digest mismatch")
    old_source = root / "data/raw/posttrain_research_20261209/raw" / spec["source_id"] / spec["revision"] / spec["file"]
    _validate_command_args(old_stage, {"--input": str(old_source),
                                      "--output": str(_bundle_path(root, spec["output"]))})
    old_receipt_path = _bundle_path(root, spec["receipt"])
    old_receipt, old_receipt_sha = read_json(old_receipt_path)
    if (origin.get("receipt_path") != spec["receipt"] or origin.get("receipt_sha256") != old_receipt_sha
            or old_receipt.get("receipt_schema_version") != 2
            or old_receipt.get("release_status") != "REVIEW_CANDIDATE_NOT_RELEASED"):
        raise ValueError("ToolACE recheck original conversion receipt provenance mismatch")
    conversion = old_receipt.get("conversion", {})
    output = value.get("output", {})
    expected_output = _bundle_path(root, spec["output"])
    if (conversion.get("source_sha256") != spec["sha256"]
            or conversion.get("source_bytes") != spec["bytes"]
            or conversion.get("adapter_source_sha256") != pins.get("sft/src/yuformer_sft/toolace_research.py")
            or conversion.get("output_path") != str(expected_output)
            or output.get("path") != str(expected_output)
            or output.get("bytes") != conversion.get("output_bytes")
            or output.get("sha256") != conversion.get("output_sha256")
            or output.get("rows_inherited_from_conversion_receipt") != conversion.get("rows")
            or output.get("input_read_budget_bytes") != conversion.get("output_bytes")):
        raise ValueError("ToolACE v2 recheck output digest/byte/row binding mismatch")
    before, after = output.get("stat_before"), output.get("stat_after")
    if (not isinstance(before, dict) or before != after or before.get("st_size") != output.get("bytes")
            or expected_output.is_symlink() or not expected_output.is_file()
            or identity_stat(expected_output) != before):
        raise ValueError("ToolACE v2 recheck output current stat differs from rehashed bytes")
    helper = value.get("recheck_source", {})
    helper_path = str(Path(helper.get("path", "")).resolve(strict=False))
    if (not _sha_text(helper.get("sha256"))
            or controller_pins.get(helper_path) != helper.get("sha256")
            or sha256_file(Path(helper_path)) != helper.get("sha256")):
        raise ValueError("ToolACE v2 recheck helper source is not pinned by the current controller")
    if (value.get("execution_kind") != "FRESH_CHECKSUM_AND_DEPENDENCY_RECHECK_OF_PRIOR_CONVERSION"
            or "fresh_conversion" not in value.get("not_established", [])
            or "semantic_quality" not in value.get("not_established", [])):
        raise ValueError("ToolACE v2 recheck overstates its scope")
    return {"path": path, "sha256": digest, "status": value["status"],
            "checked_at": value.get("checked_at"), "bytes": output["bytes"],
            "output_sha256": output["sha256"], "rows": output["rows_inherited_from_conversion_receipt"],
            "source_pins": pins, "original_conversion": origin,
            "execution_kind": value["execution_kind"]}


def identity_stat(path: Path) -> dict[str, int]:
    st = path.stat()
    return {k: getattr(st, k) for k in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}


def _validate_fresh_research(root: Path, bundle: dict[str, Any], controller: dict[str, Any],
                            controller_pins: dict[str, str]) -> dict[str, Any]:
    data_root = root / "data/raw/posttrain_research_20261209"
    toolace_spec = bundle["research_data"]["toolace"]
    toolace_receipt, toolace_sha = read_json(_bundle_path(root, toolace_spec["receipt"]))
    if (toolace_receipt.get("status") != toolace_spec["status"]
            or toolace_receipt.get("release_status") != toolace_spec["release_status"]
            or toolace_receipt.get("adapter_source_sha256") != controller_pins.get("sft/src/yuformer_sft/toolace_research.py")):
        raise ValueError("ToolACE existing v2 conversion receipt is stale or not candidate-only")
    toolace = _validate_toolace_v2_recheck(root, bundle, controller, controller_pins)
    ultraif_spec = bundle["research_data"]["ultraif"]
    ultraif_receipt, ultraif_sha = read_json(_bundle_path(root, ultraif_spec["receipt"]))
    _controller_receipt_ref(root, controller, "ultraif_v2_receipt", ultraif_spec["receipt"], ultraif_sha)
    ultraif = _validate_ultraif_v2_contract(root, ultraif_spec, ultraif_receipt, controller_pins)
    _validate_command_args(controller["stages"][ultraif_spec["conversion_stage"]], {
        "--input": str(data_root / "raw" / ultraif_spec["source_id"] / ultraif_spec["revision"] / ultraif_spec["file"]),
        "--output": str(_bundle_path(root, ultraif_spec["output"])),
        "--quarantine": str(_bundle_path(root, ultraif_spec["quarantine_output"])),
        "--receipt": str(_bundle_path(root, ultraif_spec["receipt"]))})
    lock_assets = _validate_bundle_source_asset(root, bundle, root / "data/raw/posttrain_research_20261209")
    if (lock_assets["toolace"]["asset"]["sha256"] != toolace_spec["sha256"]
            or lock_assets["ultraif"]["asset"]["sha256"] != ultraif_spec["sha256"]):
        raise ValueError("fresh research source assets differ from source lock")
    summaries = {}
    for name, receipt, receipt_sha, stage_name, sample_key in (
        ("toolace", toolace_receipt, toolace_sha, toolace_spec["sample_stage"], "toolace-v2"),
        ("ultraif", ultraif_receipt, ultraif_sha, ultraif_spec["sample_stage"], "ultraif-v2")):
        spec = bundle["research_data"][name]
        sample, sample_sha = read_json(_bundle_path(root, spec["sample"]))
        if sample.get("status") != "SAMPLE_AUDIT_ONLY" or sample.get("content_emitted") is not False:
            raise ValueError(f"{name} v2 sample is not audit-only")
        sample_ref = controller.get("bounded_samples", {}).get(sample_key)
        if not isinstance(sample_ref, dict) or sample_ref.get("sha256") != sample_sha:
            raise ValueError(f"{name} v2 bounded sample reference mismatch")
        sample_path = Path(sample_ref.get("path", ""))
        if not sample_path.is_absolute():
            sample_path = root / sample_path
        if sample_path.resolve(strict=False) != _bundle_path(root, spec["sample"]):
            raise ValueError(f"{name} v2 sample path mismatch")
        source_output = toolace_spec["output"] if name == "toolace" else ultraif_spec["output"]
        _validate_command_args(controller["stages"][stage_name],
                               {"--input": str(_bundle_path(root, source_output)),
                                "--out": str(_bundle_path(root, spec["sample"]))})
        summaries[name] = {"receipt_path": spec["receipt"], "receipt_sha256": receipt_sha,
            "status": receipt["status"], "release_status": receipt["release_status"],
            "source": {k: spec[k] for k in ("repo", "revision", "file", "bytes", "sha256", "license")},
            "sample": {"path": spec["sample"], "sha256": sample_sha,
                       "sampled_nonblank_records": sample.get("sampled_nonblank_records"),
                       "sampled_bytes": sample.get("sampled_bytes"), "coverage": sample.get("coverage"),
                       "not_assessed": sample.get("not_assessed")}}
    summaries["toolace"]["existing_output_recheck"] = toolace
    summaries["toolace"]["output"] = {"path": toolace_spec["output"], "bytes": toolace["bytes"],
        "sha256": toolace["output_sha256"], "rows_actually_parsed": toolace["rows"]}
    summaries["ultraif"]["output"] = {"path": ultraif_spec["output"],
        **ultraif["outputs"]["output"], "rows_actually_parsed": ultraif["review_rows"]}
    summaries["ultraif"]["quarantine"] = ultraif["outputs"]["quarantine"]
    summaries["ultraif"]["counts"] = {k: ultraif[k] for k in
        ("source_rows_total", "review_rows", "quarantined_rows", "quarantine_rows_by_reason")}
    summaries["ultraif"]["candidate_policy"] = ultraif["candidate_policy"]
    return {"status": "ISOLATED_RESEARCH_REVIEW_WITH_QUARANTINE_NOT_TRAINING_RELEASE",
            "candidates": summaries}


def _validate_toolace_census(root: Path, bundle: dict[str, Any], toolace_candidate: dict[str, Any]) -> dict[str, Any]:
    spec = bundle["toolace_census"]
    json_path = _bundle_path(root, spec["json_path"])
    md_path = _bundle_path(root, spec["markdown_path"])
    census, digest = read_json(json_path)
    if md_path.stat().st_size > 1 * 1024 * 1024:
        raise ValueError("ToolACE census Markdown exceeds bounded report read limit")
    if digest != spec["json_sha256"] or sha256_file(md_path) != spec["markdown_sha256"]:
        raise ValueError("ToolACE census artifact digest mismatch")
    if (census.get("schema") != spec["schema"]
            or census.get("status") != "PASS_BOUNDED_FULL_V2_NORMALIZED_STRUCTURAL_CENSUS_NOT_TRAINING_ELIGIBILITY"
            or "checked_at" in census or "collected_at" in census
            or spec.get("qualification_count") != 0):
        raise ValueError("ToolACE census schema/scope/time contract changed")
    inp = census.get("input_path")
    output = toolace_candidate["output"]
    if (not isinstance(inp, str) or Path(inp).resolve(strict=False) != _bundle_path(root, output["path"])
            or census.get("input_bytes") != output["bytes"] or census.get("input_rows") != output["rows_actually_parsed"]
            or census.get("input_sha256") != output["sha256"]):
        raise ValueError("ToolACE census does not bind the rechecked existing v2 output")
    binding = census.get("receipt_binding", {})
    if (binding.get("output_sha256") != output["sha256"] or binding.get("output_bytes") != output["bytes"]
            or binding.get("rows") != output["rows_actually_parsed"]):
        raise ValueError("ToolACE census receipt binding mismatch")
    boundary = census.get("interpretation_boundary", {})
    if (boundary.get("shape_only") is not True or boundary.get("training_eligibility") is not False
            or boundary.get("full_pool_quality_or_leakage_claim") is not False
            or boundary.get("tool_code_or_checker_executed") is not False):
        raise ValueError("ToolACE census exceeds its structural-only scope")
    process = census.get("process", {})
    if not all(isinstance(process.get(k), int) and not isinstance(process.get(k), bool)
               for k in ("pid", "start_ticks", "session_id", "rss_current_cap_bytes")):
        raise ValueError("ToolACE census process identity/cap is incomplete")
    if (binding.get("adapter_source_sha256") != toolace_candidate["existing_output_recheck"]["source_pins"].get(
            "sft/src/yuformer_sft/toolace_research.py")
            or process.get("script_sha256") is None):
        raise ValueError("ToolACE census adapter/script source binding is incomplete")
    counts = census.get("counts", {})
    return {"json_path": spec["json_path"], "json_sha256": digest,
            "markdown_path": spec["markdown_path"], "markdown_sha256": spec["markdown_sha256"],
            "schema": census["schema"], "input_sha256": census["input_sha256"],
            "input_bytes": census["input_bytes"], "input_rows": census["input_rows"],
            "counts": counts, "input_caps": census.get("input_caps"),
            "script_path": process.get("script_path"), "script_sha256": process.get("script_sha256"),
            "process": process, "qualification_count": 0,
            "time_fields_absent": True,
            "execution_exit_proof": "not inferred from embedded actual_process_exit_code; outer census exit is not asserted here",
            "resource_interpretation": "recorded rusage_maxrss_kib differs from proc VmHWM; no node-safety claim"}


def build_fresh_bundle_snapshot(root: Path, bundle_path: Path) -> dict[str, Any]:
    root = root.resolve()
    bundle_path = Path(bundle_path)
    if not bundle_path.is_absolute():
        bundle_path = root / bundle_path
    bundle_path = bundle_path.resolve(strict=True)
    if not bundle_path.is_relative_to(root):
        raise ValueError("fresh bundle manifest must be inside repository root")
    manifest, manifest_sha = read_json(bundle_path)
    bundle_type = manifest.get("bundle_type")
    bundle_id = manifest.get("bundle_id")
    attempt_id = manifest.get("attempt_id")
    if (manifest.get("schema_version") != 3 or bundle_type != "fresh_research_review_with_quarantine"
            or not isinstance(bundle_id, str) or not bundle_id.strip()
            or not isinstance(attempt_id, str) or not attempt_id.strip()):
        raise ValueError("unsupported or incomplete fresh research bundle")
    controller_rel = Path(manifest["controller"]["path"])
    if (controller_rel.is_absolute() or ".." in controller_rel.parts
            or controller_rel.parent.name != attempt_id or controller_rel.name != "controller_status.json"):
        raise ValueError("fresh bundle controller path does not bind its attempt id")
    outputs = manifest.get("outputs", {})
    if outputs.get("bundle_id") != bundle_id or outputs.get("attempt_id") != attempt_id:
        raise ValueError("fresh bundle output identity differs from bundle/attempt identity")
    output_paths = []
    for output_name in ("metrics", "report"):
        output_value = outputs.get(output_name)
        if not isinstance(output_value, str) or not output_value.strip():
            raise ValueError(f"fresh bundle output path is missing: {output_name}")
        output_paths.append(_bundle_path(root, output_value))
    if output_paths[0] == output_paths[1]:
        raise ValueError("fresh bundle metrics and Markdown outputs must be distinct")
    controller_spec = manifest["controller"]
    controller_path = _bundle_path(root, controller_spec["path"])
    controller, controller_sha = read_json(controller_path)
    if (controller.get("status") != controller_spec["terminal_status"]
            or controller.get("status") != "PASS_CURRENT_CPU_AND_RESEARCH_REVIEW_WITH_QUARANTINE_NOT_TRAINING_RELEASE"
            or not _zero_returncode(controller.get("returncode"))
            or not _zero_returncode(controller_spec.get("returncode"))):
        raise ValueError("fresh controller is not terminal success")
    if controller_spec.get("scope_required") not in controller.get("scope", ""):
        raise ValueError("fresh controller scope does not establish isolated review")
    if controller.get("exclusive_phase_dependencies_complete") is not True:
        raise ValueError("fresh controller has incomplete exclusive phase dependencies")
    controller_pins = verify_source_pins(root, controller.get("source_pins"), "fresh controller")
    required_pins = manifest.get("required_source_pins")
    if not isinstance(required_pins, list) or not required_pins or any(path not in controller_pins for path in required_pins):
        raise ValueError("fresh controller source closure omits a required UltraIF/agentic/current adapter pin")
    workflow_pins = verify_source_pins(root, controller.get("workflow_source_pins"), "fresh workflow")
    core_spec = manifest["core"]
    core_path = _bundle_path(root, core_spec["path"])
    core, core_sha = read_json(core_path)
    minimum_passed = core_spec.get("minimum_actual_passed", 1)
    if (not isinstance(minimum_passed, int) or isinstance(minimum_passed, bool) or minimum_passed < 1
            or core.get("status") != core_spec["status"] or not _zero_returncode(core.get("returncode"))
            or not isinstance(core.get("passed"), int) or isinstance(core.get("passed"), bool)
            or core["passed"] < minimum_passed
            or not isinstance(core.get("included_subtests"), int) or isinstance(core.get("included_subtests"), bool)
            or core.get("source_pins") != controller.get("source_pins")):
        raise ValueError("fresh core is not a valid current actual-count receipt")
    _controller_receipt_ref(root, controller, "core_qualification", core_spec["path"], core_sha)
    stages = _validate_fresh_stages(root, manifest, controller)
    core_stage = controller["stages"][core_spec["stage"]]
    if core.get("log_sha256") != core_stage.get("log_sha256") or core.get("command") != core_stage.get("command"):
        raise ValueError("fresh core receipt does not bind current full-suite stage")
    core_log = Path(core_stage["log"])
    if not core_log.is_absolute():
        core_log = root / core_log
    actual_passed, actual_subtests = _pytest_log_counts(core_log)
    if (core["passed"] != actual_passed or core["included_subtests"] != actual_subtests
            or core["included_subtests"] < core_spec.get("minimum_included_subtests", 0)):
        raise ValueError("fresh core count fields differ from bound current pytest log")
    native = {}
    for lane in ("sft", "rl"):
        spec = manifest["native_current"][lane]
        value, digest = read_json(_bundle_path(root, spec["path"]))
        if value.get("status") != spec["status"] or value.get("source_pins") != controller.get("source_pins"):
            raise ValueError(f"fresh native {lane} receipt/status/source pins mismatch")
        stage_detail = value.get("current_integration_stage")
        if not isinstance(stage_detail, dict) or any(stage_detail.get(k) != core_stage.get(k)
                for k in ("status", "returncode", "log", "log_sha256", "command")):
            raise ValueError(f"fresh native {lane} does not bind current full-suite stage")
        claimed = Path(value.get("qualifying_full_suite_path", ""))
        if not claimed.is_absolute():
            claimed = root / claimed
        if (claimed.resolve(strict=False) != core_path or value.get("qualifying_full_suite_sha256") != core_sha
                or not _sha_text(value.get("actual_report_sha256"))):
            raise ValueError(f"fresh native {lane} does not bind current core/raw report")
        try:
            datetime.fromisoformat(str(value["checked_at"]).replace("Z", "+00:00"))
            datetime.fromisoformat(str(value["collected_at"]).replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"fresh native {lane} lacks original checked or collection time") from None
        raw = _validate_native_raw_report(root, controller_pins, core_stage, value, core, core_path, core_sha,
                                          lane, spec["pytest_basetemp"])
        native[lane] = {"path": spec["path"], "sha256": digest, "status": value["status"],
                        "checked_at": value["checked_at"], "collected_at": value["collected_at"],
                        "raw_artifact_origin": value["qualification_report_origin"],
                        "raw_artifact_sha256": value["actual_report_sha256"],
                        "qualifying_full_suite_sha256": core_sha, "source_pins": value["source_pins"],
                        "raw_report": raw}
    native_refs = controller.get("native_current_reports")
    expected_native_refs = {item["path"]: {"sha256": item["sha256"], "status": item["status"]}
                            for item in native.values()}
    if not isinstance(native_refs, list) or len(native_refs) != 2:
        raise ValueError("fresh controller native_current_reports roster is incomplete")
    observed_native_refs = {item.get("path"): {"sha256": item.get("sha256"), "status": item.get("status")}
                            for item in native_refs if isinstance(item, dict)}
    if observed_native_refs != expected_native_refs:
        raise ValueError("fresh controller native_current_reports references differ from native-v6 receipts")
    reused = _validate_reused_dependencies(root, manifest, controller, controller_pins, workflow_pins)
    research = _validate_fresh_research(root, manifest, controller, controller_pins)
    research["toolace_structural_census"] = _validate_toolace_census(
        root, manifest, research["candidates"]["toolace"])
    historical = _historical_pack_summary(root)
    failures = _validate_fresh_failures(root, manifest)
    v31_spec = manifest["historical_v31"]
    v31_metrics, v31_sha = read_json(_bundle_path(root, v31_spec["metrics"]))
    if v31_metrics.get("status") != "CURRENT_SOURCE_CPU_AND_AUXILIARY_INTEGRATION_PASS_NOT_GPU_OR_CAPABILITY":
        raise ValueError("preserved v31 snapshot status changed")
    v31_report = _bundle_path(root, v31_spec["report"])
    if not v31_report.is_file():
        raise ValueError("preserved v31 report is missing")
    return {"schema_version": 3, "bundle_type": bundle_type, "bundle_id": bundle_id,
        "attempt_id": attempt_id, "manifest_path": str(bundle_path.relative_to(root)), "manifest_sha256": manifest_sha,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_CURRENT_CPU_AND_RESEARCH_REVIEW_WITH_QUARANTINE_NOT_TRAINING_RELEASE",
        "controller": {"path": controller_spec["path"], "sha256": controller_sha,
            "status": controller["status"], "checked_at": controller.get("updated_at"),
            "source_pins": controller_pins, "workflow_source_pins": workflow_pins},
        "core_cpu_suite": {"path": core_spec["path"], "sha256": core_sha, "status": core["status"],
            "checked_at": core.get("checked_at"), "returncode": core["returncode"],
            "passed": core["passed"], "included_subtests": core["included_subtests"],
            "log_sha256": core["log_sha256"]},
        "stages": stages, "fresh_native_current_source": native,
        "reused_original_dependencies": reused, "research_candidates": research,
        "prior_failed_attempts": failures, "historical_pack_origin": historical,
        "historical_v31_snapshot": {"metrics_path": v31_spec["metrics"], "metrics_sha256": v31_sha,
            "generated_at": v31_metrics.get("generated_at"), "status": v31_metrics["status"],
            "report_path": v31_spec["report"], "report_sha256": sha256_file(v31_report)},
        "interpretation": "This schema-3 bundle verifies one fresh current-source CPU controller attempt, current native receipts, reused narrowly scoped RL/EOS evidence, and isolated research review/quarantine. It does not issue a training release, production recipe, GPU qualification, or capability claim."}


def _validate_fresh_failures(root: Path, bundle: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    specs = bundle.get("prior_failed_attempts")
    if not isinstance(specs, list) or not specs:
        raise ValueError("fresh bundle must retain prior failed attempt references")
    for spec in specs:
        value, digest = read_json(_bundle_path(root, spec["path"]))
        if (digest != spec["sha256"] or value.get("status") != spec["status"]
                or not str(value.get("status", "")).startswith("FAIL_")):
            raise ValueError(f"fresh preserved failure receipt changed: {spec['path']}")
        try:
            datetime.fromisoformat(str(value["updated_at"]).replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"fresh preserved failure receipt lacks actual date: {spec['path']}") from None
        rows.append({"path": spec["path"], "sha256": digest, "status": value["status"],
                     "updated_at": value["updated_at"], "error": value.get("error")})
    return rows


def render_fresh_markdown(snapshot: dict[str, Any]) -> str:
    core = snapshot["core_cpu_suite"]
    lines = [f"# Post-training preparation status — {snapshot['bundle_id']}", "",
        f"Generated from `{snapshot['bundle_id']}` at `{snapshot['generated_at']}`.",
        f"Status: **{snapshot['status']}**.", "", snapshot["interpretation"], "",
        "## Current CPU and native evidence", "",
        f"Core suite: `{core['status']}`, return code {core['returncode']}, {core['passed']} passed and {core['included_subtests']} nested subtests.",
        f"Core receipt `{core['path']}` SHA-256 `{core['sha256']}`; checked `{core['checked_at']}`."]
    for lane, item in snapshot["fresh_native_current_source"].items():
        lines.append(f"- Native {lane.upper()}: `{item['status']}`; original checked `{item['checked_at']}`, collected `{item['collected_at']}`; raw artifact SHA-256 `{item['raw_artifact_sha256']}`; current core SHA-256 `{item['qualifying_full_suite_sha256']}`.")
    lines.extend(["", "## Fresh stage evidence", ""])
    for name, item in snapshot["stages"].items():
        lines.append(f"- `{name}` — actual child exit 0; log SHA-256 `{item['log_sha256']}`.")
    lines.extend(["", "## Reused RL and EOS evidence", "",
        "The four RL auxiliaries retain their original timestamps and source pins. This attempt recheck validates those pins and the fresh 21-test driver receipt; EOS evidence keeps its original narrow scope.", ""])
    for name, item in snapshot["reused_original_dependencies"]["original_rl_auxiliaries"].items():
        lines.append(f"- `{name}` — `{item['status']}`; original checked `{item['original_checked_at']}`; SHA-256 `{item['sha256']}`.")
    driver = snapshot["reused_original_dependencies"]["fresh_driver_control"]
    lines.append(f"- Fresh durable driver: `{driver['status']}`, {driver['passed']} actual tests, receipt SHA-256 `{driver['sha256']}`.")
    lines.extend(["", "## Isolated research review and quarantine", ""])
    candidates = snapshot["research_candidates"]["candidates"]
    t = candidates["toolace"]
    lines.append(f"- ToolACE v2: {t['output']['rows_actually_parsed']} inherited rows; {t['output']['bytes']} bytes; SHA-256 `{t['output']['sha256']}`. This attempt freshly rehashed the existing converted bytes and rechecked narrow dependencies; conversion was not rerun.")
    u = candidates["ultraif"]
    lines.append(f"- UltraIF v2: {u['counts']['source_rows_total']} source rows = {u['counts']['review_rows']} review rows + {u['counts']['quarantined_rows']} quarantined rows. Review and quarantine remain isolated candidates; their recorded digests are bound to the v2 receipt and current sizes are checked.")
    census = snapshot["research_candidates"]["toolace_structural_census"]
    cc = census["counts"]
    lines.append(f"- ToolACE call-prefix census: {cc.get('rows_with_prefix_shape')} rows have call-prefix shape; {cc.get('completed_tool_cycle')} completed cycles and {cc.get('pending_only_final_calls')} rows with pending final calls. This is a shallow structural profile only. No timestamp was added; its internal exit-code field is not external execution proof. Recorded RSS high-water measures differ, so it makes no node-safety claim.")
    lines.extend(["", "UltraIF history-target masking remains unresolved. Quarantined rows are not included in review output or bounded review sampling. Neither dataset is a training release; the census is structural evidence only and contributes no model qualification count.",
        "", "## Preserved history", "", "v31 report and metrics remain unchanged. Existing pack-origin evidence remains historical only.",
        "", "## Prior failed attempts", ""])
    for item in snapshot["prior_failed_attempts"]:
        lines.append(f"- `{item['path']}` — `{item['status']}`, updated `{item['updated_at']}`, SHA-256 `{item['sha256']}`.")
    lines.extend(["", f"Manifest `{snapshot['manifest_path']}` SHA-256 `{snapshot['manifest_sha256']}`.",
        f"Controller `{snapshot['controller']['path']}` SHA-256 `{snapshot['controller']['sha256']}`.", ""])
    return "\n".join(lines)


def build_bundle_snapshot(root: Path, bundle_path: Path) -> dict[str, Any]:
    root = root.resolve()
    bundle_path = Path(bundle_path)
    if not bundle_path.is_absolute():
        bundle_path = root / bundle_path
    bundle_path = bundle_path.resolve(strict=True)
    if not bundle_path.is_relative_to(root):
        raise ValueError("bundle manifest must be inside repository root")
    manifest, manifest_sha = read_json(bundle_path)
    if manifest.get("schema_version") == 3 and manifest.get("bundle_type") == "fresh_research_review_with_quarantine":
        return build_fresh_bundle_snapshot(root, bundle_path)
    if manifest.get("schema_version") != 2 or manifest.get("bundle_id") != "posttrain_research_20261209_v32":
        raise ValueError("unsupported posttrain iteration bundle")
    controller_spec = manifest["controller"]
    controller_path = _bundle_path(root, controller_spec["path"])
    controller, controller_sha = read_json(controller_path)
    if (controller.get("status") != controller_spec["terminal_status"]
            or not _zero_returncode(controller.get("returncode"))
            or not _zero_returncode(controller_spec["returncode"])):
        raise ValueError("v32 controller is not the exact terminal success bundle requires")
    if controller_spec.get("scope_required") not in controller.get("scope", ""):
        raise ValueError("v32 controller scope does not establish isolated research review")
    if controller.get("exclusive_phase_dependencies_complete") is not True:
        raise ValueError("v32 controller has incomplete exclusive phase dependencies")
    controller_pins = verify_source_pins(root, controller.get("source_pins"), "v32 controller")
    workflow_pins = verify_source_pins(root, controller.get("workflow_source_pins"), "v34 recovery workflow")

    core_spec = manifest["core"]
    core_path = _bundle_path(root, core_spec["path"])
    core, core_sha = read_json(core_path)
    if (core.get("status") != core_spec["status"] or not _zero_returncode(core.get("returncode"))
            or not isinstance(core.get("passed"), int) or isinstance(core.get("passed"), bool)
            or core["passed"] < core_spec.get("minimum_actual_passed", 1)
            or not isinstance(core.get("included_subtests"), int) or isinstance(core.get("included_subtests"), bool)
            or core["included_subtests"] < 0):
        raise ValueError("v32 core result is not a valid terminal actual-count receipt")
    if core.get("source_pins") != controller.get("source_pins"):
        raise ValueError("v32 core source pins differ from the controller closure")
    _controller_receipt_ref(root, controller, "core_qualification", core_spec["path"], core_sha)
    stage_receipts = _validate_bundle_stages(root, manifest, controller, core, core_sha,
                                             controller_pins, workflow_pins)
    core_stage = controller["stages"][core_spec["stage"]]
    if (core.get("log_sha256") != core_stage.get("log_sha256")
            or core.get("command") != core_stage.get("command")):
        raise ValueError("v32 core receipt does not bind the current full-suite stage")
    core_log = Path(core_stage["log"])
    if not core_log.is_absolute():
        core_log = root / core_log
    actual_passed, actual_subtests = _pytest_log_counts(core_log)
    if (core["passed"] != actual_passed or core["included_subtests"] != actual_subtests):
        raise ValueError("v32 core count fields differ from the bound pytest log")

    native = {}
    for lane in ("sft", "rl"):
        spec = manifest["native_current"][lane]
        value, digest = read_json(_bundle_path(root, spec["path"]))
        if value.get("status") != spec["status"]:
            raise ValueError(f"current native {lane} receipt is missing or not PASS")
        if value.get("source_pins") != controller.get("source_pins"):
            raise ValueError(f"current native {lane} source pins differ from v32")
        stage_detail = value.get("current_integration_stage")
        core_stage_detail = controller["stages"][core_spec["stage"]]
        if not isinstance(stage_detail, dict) or any(stage_detail.get(field) != core_stage_detail.get(field)
                for field in ("status", "returncode", "log", "log_sha256", "command")):
            raise ValueError(f"current native {lane} receipt does not bind the current full-suite stage")
        claimed_suite = Path(value.get("qualifying_full_suite_path", ""))
        if not claimed_suite.is_absolute():
            claimed_suite = root / claimed_suite
        if (claimed_suite.resolve(strict=False) != core_path.resolve()
                or value.get("qualifying_full_suite_sha256") != core_sha):
            raise ValueError(f"current native {lane} receipt does not bind v32 core")
        if not _sha_text(value.get("actual_report_sha256")):
            raise ValueError(f"current native {lane} report SHA is missing")
        try:
            datetime.fromisoformat(str(value["checked_at"]).replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"current native {lane} receipt has no valid checked_at") from None
        raw_report = _validate_native_raw_report(root, controller_pins,
            controller["stages"][core_spec["stage"]], value, core, core_path, core_sha,
            lane, spec["pytest_basetemp"])
        native[lane] = {"path": spec["path"], "sha256": digest, "status": value["status"],
                        "checked_at": value.get("checked_at"), "scope": value.get("scope"),
                        "actual_report_sha256": value["actual_report_sha256"],
                        "qualifying_full_suite_sha256": value["qualifying_full_suite_sha256"],
                        "raw_report": raw_report}

    source_assets = _validate_bundle_source_asset(root, manifest, root / "data/raw/posttrain_research_20261209")
    reused = _validate_reused_dependencies(root, manifest, controller, controller_pins, workflow_pins)
    research = _validate_research_candidate(root, manifest, controller, controller_pins,
                                            source_assets, stage_receipts)
    historical = _historical_pack_summary(root)
    failed_attempts = _validate_composed_prior_failures(root, manifest, controller)
    v31_spec = manifest["historical_v31"]
    v31_metrics, v31_metrics_sha = read_json(_bundle_path(root, v31_spec["metrics"]))
    if v31_metrics.get("status") != "CURRENT_SOURCE_CPU_AND_AUXILIARY_INTEGRATION_PASS_NOT_GPU_OR_CAPABILITY":
        raise ValueError("preserved v31 metrics snapshot is missing or changed scope")
    v31_report = _bundle_path(root, v31_spec["report"])
    if not v31_report.is_file():
        raise ValueError("preserved v31 report is missing")
    v31_report_sha = sha256_file(v31_report)
    return {
        "schema_version": 2,
        "bundle_id": manifest["bundle_id"],
        "manifest_path": str(bundle_path.relative_to(root)),
        "manifest_sha256": manifest_sha,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_CURRENT_CPU_NATIVE_RECHECK_AND_ISOLATED_RESEARCH_REVIEWS_NOT_TRAINING_RELEASE",
        "controller": {"path": controller_spec["path"], "sha256": controller_sha,
                       "status": controller["status"], "checked_at": controller.get("updated_at"),
                       "scope": controller.get("scope"), "source_pins": controller_pins,
                       "workflow_source_pins": workflow_pins},
        "core_cpu_suite": {"path": core_spec["path"], "sha256": core_sha, "status": core["status"],
                           "checked_at": core.get("checked_at"), "returncode": core["returncode"],
                           "passed": core["passed"], "included_subtests": core["included_subtests"],
                           "scope": core.get("scope"), "log_sha256": core.get("log_sha256")},
        "stages": stage_receipts,
        "fresh_native_current_source": native,
        "reused_original_dependencies": reused,
        "prior_failed_attempts": failed_attempts,
        "research_candidates": research,
        "historical_pack_origin": historical,
        "historical_v31_snapshot": {"metrics_path": v31_spec["metrics"], "metrics_sha256": v31_metrics_sha,
            "generated_at": v31_metrics.get("generated_at"), "status": v31_metrics["status"],
            "report_path": v31_spec["report"], "report_sha256": v31_report_sha,
            "scope": "Preserved v31 snapshot; not rewritten by v32."},
        "interpretation": "v32 verifies current CPU controls, current native SFT/RL reports and isolated candidate review conversions. It does not issue a training release, production recipe, GPU qualification, or capability claim.",
    }
def render_markdown(snapshot: dict[str, Any]) -> str:
    receipts = snapshot["current_receipts"]
    candidates = snapshot["isolated_candidates"]
    sample = candidates["toolace_bounded_audit"]
    conversion = candidates["toolace_conversion"]
    old = snapshot["historical_pack_origin"]
    eos = snapshot["eos_narrow_bridge"]
    lines = [
        "# Post-training preparation status — 2026-12-09",
        "",
        f"Generated from terminal v31 receipts at `{snapshot['generated_at']}`. Status: **{snapshot['status']}**.",
        "",
        snapshot["interpretation"],
        "",
        "## Fresh current-source evidence",
        "",
        "The core SFT/RL suite is recorded as one suite count. Standalone controls and auxiliary receipts are reported separately and are not added to it.",
        "",
    ]
    for key, receipt in receipts.items():
        lines.append(f"- **{key}** — `{receipt['status']}`; checked `{receipt.get('checked_at')}`; receipt SHA-256 `{receipt['sha256']}`.")
        if receipt.get("passed") is not None:
            lines.append(f"  Passed: {receipt['passed']}; included subtests: {receipt.get('included_subtests', 0)} (nested, not added); scope: {receipt.get('scope','')}")
    lines += ["", "## Isolated research data", "",
        f"Pinned download status: {candidates['downloads']['completed']}/{candidates['downloads']['total']} assets, {candidates['downloads']['total_bytes']} bytes. These assets remain isolated research candidates.",
        f"ToolACE conversion: {candidates['toolace_conversion']['rows']} review rows, {candidates['toolace_conversion']['output_bytes']} bytes; `{candidates['toolace_conversion']['release_status']}`. Output SHA-256: `{candidates['toolace_conversion']['output_sha256']}`.",
        f"Conversion review reasons include {conversion['known_review_reasons'].get('assistant_call_encoding_unparsed')} unparsed assistant call encodings, {conversion['known_review_reasons'].get('tool_result_pairing_missing_or_ambiguous')} ambiguous/missing tool pairings, and {conversion['known_review_reasons'].get('synthetic_tool_observations_not_independently_verified')} synthetic observations without independent verification.",
        f"Bounded ToolACE audit: {sample['sampled_nonblank_records']} records / {sample['sampled_bytes']} bytes; coverage `{sample.get('coverage')}`; message-shape issues `{sample.get('message_shape_issue_record_counts')}`, tool-schema issues `{sample.get('tool_schema_issue_record_counts')}`. Instruction markers are weak lexical indicators only: `{sample.get('instruction_marker_record_counts')}`. Prefix digest only, content emitted: `{sample['content_emitted']}`.",
        "The conversion and sample review do not establish tool-call execution correctness, answer truth, deduplication, contamination clearance, or training eligibility.",
        "", "## EOS compatibility and historical pack evidence", "",
        f"EOS receipt `{eos['status']}` is narrowly scoped: {eos['scope']}",
        f"Historical full-pack origin record remains `{old['pack_origin']['checked_at']}` with {old['pack_origin']['completed_stages']}/{old['pack_origin']['expected_stages']} original stages. Whole-record pilot record remains `{old['whole_record_pilot_packs']['checked_at']}`. These source dates and hashes are retained as historical evidence; current receipts do not rewrite that scope.",
        "v28–v30 integration failures remain recorded separately: " + ", ".join(
            f"v{attempt['path'].split('-v')[-1].split('/')[0]} `{attempt['status']}` ({', '.join(row['stage'] for row in attempt['failed_stages'])})"
            for attempt in snapshot["prior_failed_attempts"]
        ) + ".",
        "", "## Receipt files", "",
        f"Metrics snapshot: `report/metrics/posttrain_parallel_integration_20261209_v31.json`.",
        f"Controller receipt: `{snapshot['controller']['path']}` (SHA-256 `{snapshot['controller']['sha256']}`).",
        "",
    ]
    return "\n".join(lines)


def render_bundle_markdown(snapshot: dict[str, Any]) -> str:
    if snapshot.get("bundle_type") == "fresh_research_review_with_quarantine":
        return render_fresh_markdown(snapshot)
    core = snapshot["core_cpu_suite"]
    lines = [
        "# Post-training preparation status — 2026-12-09 v32",
        "",
        f"Generated from the explicit `{snapshot['bundle_id']}` receipt bundle at `{snapshot['generated_at']}`.",
        f"Status: **{snapshot['status']}**.",
        "",
        snapshot["interpretation"],
        "",
        "## Current core and native receipts",
        "",
        f"Core CPU suite: `{core['status']}`, return code {core['returncode']}, {core['passed']} passed and {core['included_subtests']} included subtests. Subtests are nested and are not added to the main count.",
        f"Core receipt: `{core['path']}` (SHA-256 `{core['sha256']}`; checked `{core['checked_at']}`).",
        "",
    ]
    for lane, receipt in snapshot["fresh_native_current_source"].items():
        lines.append(f"- Native {lane.upper()}: `{receipt['status']}`; checked `{receipt.get('checked_at')}`; receipt SHA-256 `{receipt['sha256']}`; report artifact SHA-256 `{receipt['actual_report_sha256']}`.")
    lines += ["", "## Stage provenance", ""]
    for name, stage in snapshot["stages"].items():
        lines.append(f"- `{name}` — actual child exit 0; origin parent `{stage['origin_status']}` at `{stage['origin_path']}` (SHA-256 `{stage['origin_sha256']}`); stage log SHA-256 `{stage['log_sha256']}`.")
    lines += ["", "## Reused RL and EOS evidence", "",
        "The listed RL receipts retain their original checked dates and hashes. v32 rechecked their dependency source pins; it did not rerun or redated these experiments.", ""]
    for name, item in snapshot["reused_original_dependencies"]["original_rl_auxiliaries"].items():
        lines.append(f"- `{name}` — `{item['status']}`; original checked `{item['original_checked_at']}`; SHA-256 `{item['sha256']}`.")
    driver = snapshot["reused_original_dependencies"]["fresh_driver_control"]
    lines.append(f"- Fresh durable-driver controls: `{driver['status']}`; rerun checked `{driver['checked_at']}`; {driver['passed']} actual tests; receipt SHA-256 `{driver['sha256']}`. This is a fresh v3 run, not a reuse of the older v2 driver receipt.")
    eos = snapshot["reused_original_dependencies"]["eos_narrow_bridge"]
    lines += ["", f"EOS remains narrowly scoped: `{eos['status']}`; original checked `{eos['original_checked_at']}`. {eos['scope']}",
              "", "## Isolated data review", ""]
    for source, item in snapshot["research_candidates"]["candidates"].items():
        lines.append(f"- **{source}** — {item['rows_actually_parsed']} actual parsed rows; {item['output_bytes']} output bytes; output SHA-256 `{item['output_sha256']}`; `{item['release_status']}`. Bounded audit sampled `{item['sample']['sampled_nonblank_records']}` records / `{item['sample']['sampled_bytes']}` bytes and emitted no content.")
    lines += ["", "UltraIF history-turn masking remains unresolved: the current packer supervises all assistant turns, and this report makes no final-output-only masking claim. Neither source is promoted into a training release.",
        "These receipts establish conversion and bounded shape review only. They do not establish instruction compliance, answer truth, tool execution correctness, license applicability for every embedded item, contamination clearance, training eligibility, or capability.",
        "", "## Preserved historical snapshots", "",
        f"v31 remains unchanged at `{snapshot['historical_v31_snapshot']['metrics_path']}` (SHA-256 `{snapshot['historical_v31_snapshot']['metrics_sha256']}`, generated `{snapshot['historical_v31_snapshot']['generated_at']}`).",
        f"Original pack-origin evidence remains dated `{snapshot['historical_pack_origin']['pack_origin']['checked_at']}`; it is retained under its original source and is not rewritten by v32.",
        "Earlier v32/v33 parent attempts remain recorded as failures: " + ", ".join(
            f"`{row['path']}` `{row['status']}` SHA-256 `{row['sha256']}`"
            for row in snapshot["prior_failed_attempts"]
        ) + ". v33's two successful early stages are composed from their original stage receipts; its failed parent status remains preserved.",
        "", "## Receipt bundle", "",
        f"Manifest: `{snapshot['manifest_path']}` (SHA-256 `{snapshot['manifest_sha256']}`).",
        f"Controller: `{snapshot['controller']['path']}` (SHA-256 `{snapshot['controller']['sha256']}`).",
        "",
    ]
    return "\n".join(lines)


def export(root: Path) -> tuple[Path, Path]:
    root = root.resolve()
    snapshot = build_snapshot(root)
    metrics = root / "report/metrics/posttrain_parallel_integration_20261209_v31.json"
    report = root / "report/POSTTRAIN_PREPARATION_STATUS_20261209.md"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report.write_text(render_markdown(snapshot), encoding="utf-8")
    return metrics, report


def export_bundle(root: Path, bundle_path: Path) -> tuple[Path, Path]:
    root = root.resolve()
    manifest_path = Path(bundle_path)
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    manifest_path = manifest_path.resolve(strict=True)
    if not manifest_path.is_relative_to(root):
        raise ValueError("bundle manifest must be inside repository root")
    snapshot = build_bundle_snapshot(root, bundle_path)
    manifest, _ = read_json(manifest_path)
    metrics = _bundle_path(root, manifest["outputs"]["metrics"])
    report = _bundle_path(root, manifest["outputs"]["report"])
    if any(path.exists() or path.is_symlink() for path in (metrics, report)):
        raise FileExistsError("refusing to overwrite a dated report bundle output")
    metrics.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    for path, contents in (
        (metrics, json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"),
        (report, render_bundle_markdown(snapshot)),
    ):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
    return metrics, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--bundle", type=Path, help="explicit dated receipt bundle; omit to export the preserved v31 default")
    args = parser.parse_args()
    metrics, report = export_bundle(args.root, args.bundle) if args.bundle else export(args.root)
    print(json.dumps({"metrics": str(metrics), "report": str(report)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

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
from pathlib import Path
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
        if not isinstance(name, str) or not isinstance(expected, str) or len(expected) != 64:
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


def export(root: Path) -> tuple[Path, Path]:
    root = root.resolve()
    snapshot = build_snapshot(root)
    metrics = root / "report/metrics/posttrain_parallel_integration_20261209_v31.json"
    report = root / "report/POSTTRAIN_PREPARATION_STATUS_20261209.md"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report.write_text(render_markdown(snapshot), encoding="utf-8")
    return metrics, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    metrics, report = export(args.root)
    print(json.dumps({"metrics": str(metrics), "report": str(report)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Synthetic full-controller integration fixture; root executes it later."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parent
_GUARD_PATH = _HERE / "selected_mask_guard_v8.py"
_GUARD_SHA = "81537ae96b381a7e40de89725afe3e1bce807801667920c05810f9dd55b03274"
if hashlib.sha256(_GUARD_PATH.read_bytes()).hexdigest() != _GUARD_SHA:
    raise RuntimeError("guard pin mismatch")
_SPEC = importlib.util.spec_from_file_location("v7_full_fixture_guard", _GUARD_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("guard origin unavailable")
guard = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(guard)
if Path(guard.__file__).resolve() != _GUARD_PATH:
    raise RuntimeError("guard origin mismatch")
_EXECUTOR_PATH = _HERE / "mask_executor.py"
if hashlib.sha256(_EXECUTOR_PATH.read_bytes()).hexdigest() != (
        "d90d1f916ba206f12bef4775bf148343857104d0eb68f7071c261320c5a20225"):
    raise RuntimeError("controller source pin mismatch")
_EXECUTOR_SPEC = importlib.util.spec_from_file_location(
    "mask_executor_v7_full_controller_candidate", _EXECUTOR_PATH)
if _EXECUTOR_SPEC is None or _EXECUTOR_SPEC.loader is None:
    raise RuntimeError("controller origin unavailable")
executor = importlib.util.module_from_spec(_EXECUTOR_SPEC)
_EXECUTOR_SPEC.loader.exec_module(executor)
if Path(executor.__file__).resolve() != _EXECUTOR_PATH:
    raise RuntimeError("controller origin mismatch")

_PROJECT = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer")
_SOURCE_ONLY_ROOT = _HERE.parent
_ORCHESTRATOR_SHA = "a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499"
_CONFIG_SHA = "93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def _pin(path: Path, *, sha256: str | None = None):
    st = os.lstat(path)
    return {"path": str(path), "bytes": st.st_size,
            "sha256": sha256 or _sha(path.read_bytes()),
            "stat": executor._identity(st)}


def _write(path: Path, raw: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return _pin(path)


class FullControllerFixture(unittest.TestCase):
    def test_serialized_full_controller_reaches_both_stages_and_observer(self):
        with tempfile.TemporaryDirectory(dir=_HERE) as temp_name:
            temp = Path(temp_name)
            source_root = temp / "source"
            pack_root = temp / "packs" / "8k" / "train"
            tokenizer_root = temp / "tokenizer"
            repo_root = temp / "repo"
            plans_root = temp / "plans"
            build_inputs = Path(tempfile.mkdtemp(prefix="mask-v7-input-",
                                                  dir=executor.BUILD_ROOT))
            output_dir = executor.BUILD_ROOT / (build_inputs.name + "-output")
            self.addCleanup(shutil.rmtree, build_inputs, True)
            self.addCleanup(shutil.rmtree, output_dir, True)

            # These are the two specifically approved source pins, copied into
            # a synthetic repo tree so the controller's loaders use no other
            # repository files.
            orchestrator_raw = (_PROJECT /
                "sft/scripts/orchestrate_posttrain_cpu_pipeline.py").read_bytes()
            config_raw = (_PROJECT / "sft/configs/posttrain_cpu_pipeline_v2.json").read_bytes()
            self.assertEqual(_sha(orchestrator_raw), _ORCHESTRATOR_SHA)
            self.assertEqual(_sha(config_raw), _CONFIG_SHA)
            _write(repo_root / "sft/scripts/orchestrate_posttrain_cpu_pipeline.py",
                   orchestrator_raw)
            _write(repo_root / "sft/configs/posttrain_cpu_pipeline_v2.json", config_raw)
            pinned_admission = executor.load_headroom_admission(repo_root)
            self.assertEqual(pinned_admission.read_bytes,
                len(orchestrator_raw) + len(config_raw))
            adapter_ref = _SOURCE_ONLY_ROOT / "reference/mask_adapter_v7.py"
            auditor_ref = _SOURCE_ONLY_ROOT / "reference/mask_auditor_v4.py"
            adapter_worker = build_inputs / "mask_executor.py"
            auditor_worker = build_inputs / "mask_auditor_v4.py"
            shutil.copyfile(_HERE / "mask_executor.py", adapter_worker)
            shutil.copyfile(auditor_ref, auditor_worker)

            selector_path = build_inputs / "selector.json"
            manifest_path = pack_root / "manifest.json"
            tokenizer_path = tokenizer_root / "tokenizer.json"
            tokenizer_pin = _write(tokenizer_path, b"synthetic-tokenizer")
            tokenizer_sha = tokenizer_pin["sha256"]
            pack_bytes = b"{}\n"
            pack_path = pack_root / "pack_records.jsonl"
            pack_pin = _write(pack_path, pack_bytes)
            array_payloads = {"tokens": b"t" * 12, "targets": b"y" * 12,
                              "boundaries": b"b" * 8, "offsets": b"o" * 16}
            array_pins = {}
            manifest_files = {}
            for name, filename in guard.ARRAY_NAMES.items():
                pin = _write(pack_root / filename, array_payloads[name])
                array_pins[name] = pin
                manifest_files[name] = {"path": filename, "bytes": pin["bytes"],
                                        "sha256": pin["sha256"]}
            chat_sha = _sha(b"synthetic-chat-contract")
            manifest = {"schema_version": guard.MANIFEST_SCHEMA,
                "status": "PACKED_CANDIDATE_NOT_TRAINING_RELEASE",
                "shift": "reader_once_S_plus_1", "padding_id": 0,
                "split": "train", "seq_len": 2, "stored_width": 3,
                "num_packs": 1, "chat_contract_sha256": chat_sha,
                "tokenizer_sha256": tokenizer_sha, "files": manifest_files,
                "audit_files": {"pack_records.jsonl": {"path": "pack_records.jsonl",
                    "bytes": pack_pin["bytes"], "sha256": pack_pin["sha256"]}}}
            manifest_pin = _write(manifest_path, _canonical(manifest))

            sample_id = _sha(b"synthetic-sample-id")
            source_slug = "synthetic-source"
            source_id_sha = _sha(source_slug.encode())
            source_relative = f"sft/8k/train/{source_slug}/rows.jsonl"
            source_path = source_root / source_relative
            source_pin_base = _write(source_path, b"{}\n")
            source_pin = {"source_relative": source_relative,
                "source_id_sha256": source_id_sha, **source_pin_base,
                "sha256_semantics": "INHERITED_FROM_SELECTOR_CATALOG_NOT_RECOMPUTED"}
            selector_plan_sha = _sha(b"synthetic-selector-plan")
            receipt_sha = _sha(b"synthetic-producer-receipt")
            stratum = "source:" + source_slug + "|8k/train"
            locator = {"source_file_id": 1, "source_id_sha256": source_id_sha,
                "source_relative": source_relative,
                "source_file_sha256": source_pin_base["sha256"],
                "source_file_bytes": source_pin_base["bytes"], "stratum_id": stratum,
                "source_byte_offset": 0, "source_line_bytes": 3,
                "pack_index_0based": 0, "sample_index_0based": 0,
                "roster_line_byte_offset": 0, "roster_line_bytes": len(pack_bytes),
                "scope_ordinal_1based": 1,
                "prompt_digest_sha256": _sha(b"synthetic-prompt")}
            selected = [{"sample_id_sha256": sample_id, "stratum_id": stratum,
                         "priority_sha256": _sha(b"synthetic-priority"), "locator": locator}]
            scopes = [{"scope": stage + "/" + split,
                       "selected": selected if (stage, split) == ("8k", "train") else []}
                      for stage, split in guard.SCOPE_KEYS]
            selector = {"schema": guard.SELECTOR_SCHEMA,
                "status": "PILOT_SELECTION_AND_LOCATORS_ONLY_NOT_RELEASE",
                "release_authorized": False, "formal_training_release": False,
                "release_gates": "NOT_EVALUATED", "semantic_labels": 0,
                "source_payloads_read": False, "pack_contents_read": False,
                "tokenizer_or_database_read": False,
                "plan_sha256": selector_plan_sha,
                "producer_receipt_sha256": receipt_sha, "scopes": scopes,
                "total_selected": 1, "total_selected_cap": 24}
            selector_pin = _write(selector_path, _canonical(selector))

            production_entries = []
            production_summary = {}
            for relative in sorted(guard.PRODUCTION_SOURCE_PATHS):
                path = repo_root.joinpath(*Path(relative).parts)
                pin = _write(path, b"x")
                production_entries.append({"relative_path": relative, **pin})
                production_summary[relative] = {"bytes": pin["bytes"],
                                                "sha256": pin["sha256"]}
            allowed_ref_adapter = _pin(adapter_ref,
                sha256="e588066e8b7cd27366186cd970af53d26af61c5b0dbefd75f2f0c83354e8ac9a")
            allowed_ref_auditor = _pin(auditor_ref,
                sha256="94cb01cc61c80dd5cbd90e127796ecc66e9b3afbe205053fb844533c6cb30284")
            adapter_worker_pin = _pin(adapter_worker)
            auditor_worker_pin = _pin(auditor_worker,
                sha256="94cb01cc61c80dd5cbd90e127796ecc66e9b3afbe205053fb844533c6cb30284")

            roots = {"build_root": str(executor.BUILD_ROOT),
                "allowed_root": str(_SOURCE_ONLY_ROOT), "source_root": str(source_root),
                "pack_scope_root": str(pack_root), "tokenizer_root": str(tokenizer_root),
                "repo_root": str(repo_root)}
            pins = {"selector_output": selector_pin, "manifest": manifest_pin,
                "tokenizer": tokenizer_pin, "pack_records": pack_pin,
                "source_files": [source_pin], "arrays": array_pins,
                "production_source_files": production_entries,
                "adapter_reference": allowed_ref_adapter,
                "auditor_reference": allowed_ref_auditor,
                "adapter_worker": adapter_worker_pin,
                "auditor_worker": auditor_worker_pin}
            output_dir_s = str(output_dir)
            bundle_path = str(output_dir / "mask_selection.json")
            audit_plan_path = str(output_dir / "auditor-plan.json")
            receipt_path = str(output_dir / "mask-audit-private-receipt.json")
            plan_path = plans_root / "worker-plan.json"
            ticket_path = plans_root / "ticket.json"
            command_adapter = [executor.ADAPTER_PYTHON, str(adapter_worker), "--plan",
                str(plan_path), "--plan-bytes", executor.WORKER_PLAN_BYTES_TOKEN,
                "--plan-sha256", executor.WORKER_PLAN_SHA_TOKEN,
                "--execute", "--release", "false"]
            command_auditor = [executor.AUDITOR_PYTHON, str(auditor_worker),
                "--selection", bundle_path, "--repo-root", str(repo_root),
                "--plan", audit_plan_path, "--expected-plan-sha256",
                guard.AUDITOR_PLAN_SHA_TOKEN, "--execute", "--output", receipt_path]
            commands = {"adapter": command_adapter, "auditor_template": command_auditor}
            profile = {"adapter_address_space_bytes": 128 << 20,
                "adapter_tree_rss_bytes": 128 << 20,
                "auditor_address_space_bytes": 512 << 20,
                "auditor_tree_rss_bytes": 512 << 20,
                "raw_headroom_bytes_minimum": 17 << 30,
                "effective_headroom_bytes_minimum": 32 << 30,
                "nice_value": 15, "cuda_visible_devices": "",
                "torch_allowed": False, "gpu_allowed": False}
            policy = {"source_full_file_reads": 0, "source_full_file_hash_passes": 0,
                "source_range_pread_passes": 2, "roster_full_file_reads": 0,
                "roster_range_pread_passes": 2, "array_full_file_reads": 0,
                "array_full_hash_passes": 0, "array_stat_only": True,
                "array_selected_pack_range_reads": 1, "tokenizer_hash_passes": 1,
                "tokenizer_load_passes": 1, "tokenizer_path_count": 1,
                "sqlite_index_reads": 0, "index_reads": 0, "old_raw_reads": 0,
                "directory_scans": 0, "open_ended_path_scans": 0,
                "selected_range_sha256_semantics": "COMPUTED_FROM_EXACT_PREAD_BYTES",
                "source_file_sha256_semantics": "INHERITED_FROM_SELECTOR_NOT_RECOMPUTED",
                "roster_file_sha256_semantics": "INHERITED_FROM_PACK_MANIFEST_NOT_RECOMPUTED",
                "array_whole_sha256_semantics": "INHERITED_FROM_MANIFEST_NOT_RECOMPUTED"}
            range_row = {"sample_id_sha256": sample_id,
                "source_path": str(source_path),
                "source_file_sha256_inherited": source_pin_base["sha256"],
                "source_offset": 0, "source_length": 3,
                "source_range_sha256_semantics": "FRESH_SHA256_OF_EXACT_PREAD_INCLUDING_NEWLINE",
                "pack_path": str(pack_path),
                "pack_file_sha256_inherited": pack_pin["sha256"],
                "pack_offset": 0, "pack_length": len(pack_bytes),
                "pack_range_sha256_semantics": "FRESH_SHA256_OF_EXACT_PREAD_INCLUDING_NEWLINE",
                "pack_index": 0, "sample_index": 0,
                "array_range_bytes_maximum": guard._validate_manifest(manifest, pins, "8k/train")["per_row_array_range_bound"]}
            plan = {"schema": guard.PLAN_SCHEMA,
                "status": "PREPARED_SELECTED_MASK_AUDIT_NOT_RELEASE",
                "execution_authorized": True, "release_authorized": False,
                "gpu_allowed": False, "selector_plan_sha256": selector_plan_sha,
                "producer_receipt_sha256": receipt_sha, "scope_key": "8k/train",
                "selected_sample_ids": [sample_id], "roots": roots,
                "input_pins": pins, "predeclared_ranges": [range_row],
                "production_source_pins": production_summary,
                "resource_profile": profile, "read_policy": policy,
                "logical_read_budget_bytes": 0, "output_directory": output_dir_s,
                "bundle_output_path": bundle_path,
                "bundle_output_bytes_maximum": 1 << 20,
                "auditor_plan_path": audit_plan_path,
                "auditor_plan_bytes_maximum": 1 << 20,
                "private_receipt_path": receipt_path,
                "private_receipt_bytes_maximum": 512 << 10,
                "commands": commands}
            base_ticket = {"schema": guard.TICKET_SCHEMA, "ticket_id": "synthetic-v7",
                "authorization_status": "AUTHORIZED_SELECTED_MASK_AUDIT",
                "asset_kind": "selected_mask_audit", "worker_plan_path": str(plan_path),
                "worker_plan_sha256": "0" * 64,
                "selector_path": selector_pin["path"],
                "selector_bytes": selector_pin["bytes"],
                "selector_sha256": selector_pin["sha256"],
                "selector_plan_sha256": selector_plan_sha,
                "producer_receipt_sha256": receipt_sha, "scope_key": "8k/train",
                "selected_sample_ids": [sample_id],
                "authorized_inputs": guard._authorized_inputs(plan),
                "logical_read_budget_bytes": 0,
                "array_range_bytes_per_row_maximum": guard.MAX_ARRAY_RANGE_PER_ROW,
                "read_policy": policy, "resource_profile": profile,
                "commands": commands, "output_directory": output_dir_s,
                "bundle_output_path": bundle_path,
                "bundle_output_bytes_maximum": plan["bundle_output_bytes_maximum"],
                "auditor_plan_path": audit_plan_path,
                "auditor_plan_bytes_maximum": plan["auditor_plan_bytes_maximum"],
                "private_receipt_path": receipt_path,
                "private_receipt_bytes_maximum": plan["private_receipt_bytes_maximum"],
                "release_authorized": False, "training_release": False,
                "gpu_allowed": False}
            ticket = base_ticket
            previous = None
            for _ in range(16):
                raw_plan = _canonical(plan)
                raw_ticket = _canonical(ticket)
                manifest_meta = guard._validate_manifest(manifest, pins, plan["scope_key"])
                source_total = sum(item["bytes"] for item in production_entries)
                budget = (pins["selector_output"]["bytes"]
                    + 3 * pins["manifest"]["bytes"]
                    + plan["bundle_output_bytes_maximum"]
                    + plan["auditor_plan_bytes_maximum"] + 12
                    + 2 * tokenizer_pin["bytes"]
                    + manifest_meta["per_row_array_range_bound"] + source_total
                    + adapter_ref.stat().st_size + auditor_ref.stat().st_size
                    + adapter_worker.stat().st_size + auditor_worker.stat().st_size
                    + 65_536 + len(raw_plan) + len(raw_ticket))
                plan["logical_read_budget_bytes"] = budget
                raw_plan = _canonical(plan)
                plan_sha = _sha(raw_plan)
                ticket["worker_plan_sha256"] = plan_sha
                ticket["logical_read_budget_bytes"] = budget
                raw_ticket = _canonical(ticket)
                sizes = (len(raw_plan), len(raw_ticket), budget)
                if sizes == previous:
                    break
                previous = sizes
            else:
                self.fail("serialized plan/ticket budget lengths did not stabilize")
            raw_plan = _canonical(plan)
            plan_sha = _sha(raw_plan)
            ticket["worker_plan_sha256"] = plan_sha
            raw_ticket = _canonical(ticket)
            self.assertEqual(plan["logical_read_budget_bytes"], budget)
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_bytes(raw_plan)
            ticket_path.write_bytes(raw_ticket)

            stage_commands = []
            auditor_plan_hashes = []
            def fake_stage(command, *, stage, output_dir, **_kwargs):
                stage_commands.append((stage, list(command)))
                if stage == "adapter":
                    selection_obj = {"schema": "yuformer-sft-mask-audit-bundle-v1",
                        "selectors": [selector["scopes"][0]["selected"][0]],
                        "manifest_sha256": manifest_pin["sha256"]}
                    selection_raw = executor._json_bytes(selection_obj, 1 << 20)
                    executor._write_once(Path(bundle_path), selection_raw)
                    audit_plan = {"schema": "yuformer-sft-mask-fidelity-plan-v1",
                        "execution_authorized": True,
                        "candidate_worker_sha256": executor.AUDITOR_SHA256,
                        "output_path": receipt_path,
                        "selection_sha256": _sha(selection_raw)}
                    audit_raw = executor._json_bytes(audit_plan, 1 << 20)
                    executor._write_once(Path(audit_plan_path), audit_raw)
                    auditor_plan_hashes.append(_sha(audit_raw))
                    status = {"status": "ADAPTER_PREPARED", "release": False,
                        "selected_rows": 1, "selection_sha256": _sha(selection_raw),
                        "auditor_plan_sha256": _sha(audit_raw),
                        "source_range_bytes_first_pass": 3,
                        "roster_range_bytes_first_pass": len(pack_bytes)}
                    return {"stdout": _canonical(status), "log_bytes": 0}
                receipt = {"schema": "yuformer-sft-mask-fidelity-bundle-result-v1",
                    "status": "MATCH_SELECTED_ROWS_ONLY",
                    "training_release": "NOT_ISSUED", "release": False,
                    "semantic_answer_correctness_evaluated": False,
                    "population_coverage": False, "selected_rows": 1}
                executor._write_once(Path(receipt_path), _canonical(receipt))
                return {"stdout": b"", "log_bytes": 0}

            loads = []
            real_load = executor._load_module
            def load_module(path, sha256, name, **kwargs):
                loads.append((Path(path), name))
                module = real_load(path, sha256, name, **kwargs)
                return module

            good_memory = {"admitted": True, "under_oom": False,
                "raw_headroom_bytes": 17 << 30,
                "effective_headroom_bytes": 32 << 30,
                "conservative_reclaim_credit_bytes": 15 << 30}
            def check_memory():
                return executor.validate_headroom_sample(good_memory)
            check_memory.read_bytes = 0
            stdout = __import__("io").StringIO()
            argv = ["--ticket", str(ticket_path), "--ticket-bytes", str(len(raw_ticket)),
                "--ticket-sha256", _sha(raw_ticket), "--plan", str(plan_path),
                "--plan-bytes", str(len(raw_plan)), "--plan-sha256", plan_sha,
                "--build-root", str(executor.BUILD_ROOT),
                "--allowed-root", str(_SOURCE_ONLY_ROOT), "--execute", "--release", "false"]
            with mock.patch.object(executor, "_load_module", side_effect=load_module), \
                 mock.patch.object(executor, "load_headroom_admission",
                                   return_value=check_memory), \
                 mock.patch.object(executor, "_capture_child", side_effect=fake_stage) as stages, \
                 mock.patch.object(executor.resource, "getrlimit",
                                   return_value=(1 << 30, 1 << 30)), \
                 mock.patch.object(executor.resource, "setrlimit"), \
                 mock.patch.object(executor.os, "setpriority"), \
                 contextlib.redirect_stdout(stdout):
                result_code = executor.controller(argv)
            status_line = json.loads(stdout.getvalue())
            self.assertEqual(result_code, 0, stdout.getvalue())
            self.assertEqual(status_line["status"],
                             "PASS_SELECTED_MASK_AUDIT_NOT_RELEASE")
            self.assertEqual(stages.call_count, 2)
            self.assertEqual(stage_commands[0][0], "adapter")
            self.assertEqual(stage_commands[0][1], executor.expand_adapter_argv(
                ticket, plan, str(plan_path), plan_sha, len(raw_plan)))
            self.assertEqual(stage_commands[1][0], "auditor")
            expected_auditor = [auditor_plan_hashes[0] if arg == guard.AUDITOR_PLAN_SHA_TOKEN
                else arg for arg in command_auditor]
            self.assertEqual(stage_commands[1][1], expected_auditor)
            self.assertEqual([stage for _path, stage in loads if stage ==
                              "selected_mask_proc_observer"],
                             ["selected_mask_proc_observer"])
            self.assertIn((Path(_SOURCE_ONLY_ROOT) / executor.OBSERVER_RELATIVE,
                           "selected_mask_proc_observer"), loads)
            self.assertTrue((output_dir / "controller-status.json").is_file())

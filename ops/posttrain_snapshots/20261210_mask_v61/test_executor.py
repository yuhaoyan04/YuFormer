"""Synthetic-only admission and resource-policy tests; root runs these later."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import resource
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mask_executor as executor

_GUARD_PATH = Path(__file__).resolve().with_name("selected_mask_guard_v8.py")
_GUARD_BYTES = _GUARD_PATH.read_bytes()
if hashlib.sha256(_GUARD_BYTES).hexdigest() != executor.GUARD_SHA256:
    raise RuntimeError("candidate guard source pin mismatch")
_GUARD_SPEC = importlib.util.spec_from_file_location(
    "mask_executor_v5_selected_mask_guard_v7", _GUARD_PATH)
if _GUARD_SPEC is None or _GUARD_SPEC.loader is None:
    raise RuntimeError("candidate guard module origin unavailable")
guard = importlib.util.module_from_spec(_GUARD_SPEC)
_GUARD_SPEC.loader.exec_module(guard)
if Path(guard.__file__).resolve() != _GUARD_PATH:
    raise RuntimeError("candidate guard module origin mismatch")

_EXECUTOR_PATH = Path(__file__).resolve().with_name("mask_executor.py")
if hashlib.sha256(_EXECUTOR_PATH.read_bytes()).hexdigest() != (
        "d90d1f916ba206f12bef4775bf148343857104d0eb68f7071c261320c5a20225"):
    raise RuntimeError("candidate controller source pin mismatch")
_EXECUTOR_SPEC = importlib.util.spec_from_file_location(
    "mask_executor_v7_unit_candidate", _EXECUTOR_PATH)
if _EXECUTOR_SPEC is None or _EXECUTOR_SPEC.loader is None:
    raise RuntimeError("candidate controller module origin unavailable")
executor = importlib.util.module_from_spec(_EXECUTOR_SPEC)
_EXECUTOR_SPEC.loader.exec_module(executor)
if Path(executor.__file__).resolve() != _EXECUTOR_PATH:
    raise RuntimeError("candidate controller module origin mismatch")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class MaskExecutorAdmissionTests(unittest.TestCase):
    def test_observer_module_path_is_derived_from_plan_allowed_root(self):
        allowed = Path("/opt/yuformer-build/synthetic-allowed-root")
        self.assertEqual(executor.observer_source_path(allowed),
                         allowed / executor.OBSERVER_RELATIVE)

    def test_memory_floor_rejects_low_raw_or_effective_headroom(self):
        good = {"admitted": True, "under_oom": False,
                "raw_headroom_bytes": 17 << 30,
                "effective_headroom_bytes": 32 << 30,
                "conservative_reclaim_credit_bytes": 15 << 30}
        self.assertEqual(executor.validate_headroom_sample(good)["admitted"], True)
        for patch_values in ({"raw_headroom_bytes": (17 << 30) - 1},
                             {"effective_headroom_bytes": (32 << 30) - 1},
                             {"conservative_reclaim_credit_bytes": (16 << 30) + 1},
                             {"admitted": False}, {"under_oom": True}):
            sample = dict(good)
            sample.update(patch_values)
            with self.subTest(values=patch_values):
                with self.assertRaises(executor.ExecutorError) as caught:
                    executor.validate_headroom_sample(sample)
                self.assertEqual(caught.exception.code, "E_MEMORY_HEADROOM")

    def test_low_headroom_before_spawn_and_during_child_triggers_owned_cleanup(self):
        low = {"admitted": False, "under_oom": False,
               "raw_headroom_bytes": 0, "effective_headroom_bytes": 0,
               "conservative_reclaim_credit_bytes": 0}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            with mock.patch.object(executor.subprocess, "Popen") as popen, mock.patch.object(executor.resource, "getrlimit", return_value=(1 << 30, 1 << 30)):
                with self.assertRaises(executor.ExecutorError) as caught:
                    executor._capture_child(["/synthetic/worker"], cwd=output, env={},
                        stage="adapter", observer=None, root_pid=1, root_start=1,
                        known={}, output_dir=output, log_remaining=1024,
                        admission_check=lambda: executor.validate_headroom_sample(low))
                self.assertEqual(caught.exception.code, "E_MEMORY_HEADROOM")
                popen.assert_not_called()

            class Stream:
                def fileno(self):
                    return 987654
                def close(self):
                    self.closed = True

            class Child:
                pid = 456
                returncode = None
                def __init__(self):
                    self.stdout = Stream()
                    self.terminated = False
                    self.waited = False
                def poll(self):
                    return None
                def terminate(self):
                    self.terminated = True
                def wait(self, timeout=None):
                    self.waited = True
                    return 0
            child = Child()
            good = {"admitted": True, "under_oom": False,
                    "raw_headroom_bytes": 17 << 30,
                    "effective_headroom_bytes": 32 << 30,
                    "conservative_reclaim_credit_bytes": 15 << 30}
            calls = []
            def admission():
                calls.append(len(calls))
                return executor.validate_headroom_sample(good if len(calls) == 1 else low)
            observer = mock.Mock()
            observer.proc_record.return_value = {"process_start_ticks": 1, "rss_bytes": 1}
            with mock.patch.object(executor.subprocess, "Popen", return_value=child) as popen, \
                 mock.patch.object(executor.resource, "getrlimit", return_value=(1 << 30, 1 << 30)), \
                 mock.patch.object(executor.os, "set_blocking"), \
                 mock.patch.object(executor.os, "getpriority", return_value=15), \
                 mock.patch.object(executor, "cleanup_only_owned", return_value={"termination_complete": True}) as cleanup:
                with self.assertRaises(executor.ExecutorError) as caught:
                    executor._capture_child(["/synthetic/worker"], cwd=output, env={},
                        stage="adapter", observer=observer, root_pid=123, root_start=1,
                        known={}, output_dir=output, log_remaining=1024,
                        admission_check=admission)
            self.assertEqual(caught.exception.code, "E_MEMORY_HEADROOM")
            popen.assert_called_once()
            self.assertTrue(child.terminated)
            self.assertTrue(child.waited)
            cleanup.assert_called()

    def test_strict_json_rejects_duplicate_and_nonfinite_values(self):
        self.assertEqual(executor.strict_object(b'{"ok":true}'), {"ok": True})
        fixtures = ((b'{"a":1,"a":2}', "E_JSON_DUPLICATE_KEY"),
                    (b'{"a":NaN}', "E_JSON_NONFINITE"),
                    (b'{"a":Infinity}', "E_JSON_NONFINITE"),
                    (b'{"a":1e999}', "E_JSON_NONFINITE"),
                    (b'[]', "E_JSON_OBJECT_REQUIRED"))
        for raw, expected in fixtures:
            with self.subTest(expected=expected):
                with self.assertRaises(executor.ExecutorError) as caught:
                    executor.strict_object(raw)
                self.assertEqual(caught.exception.code, expected)

    def test_authorization_is_false_by_default_and_release_is_never_accepted(self):
        ticket = {"authorization_status": "UNAUTHORIZED_PREPARE_ONLY",
                  "asset_kind": "selected_mask_audit", "release_authorized": False,
                  "training_release": False, "gpu_allowed": False}
        plan = {"execution_authorized": False, "release_authorized": False,
                "gpu_allowed": False}
        for release, execute, expected in ((False, False, "E_EXECUTION_FLAGS"),
                (True, True, "E_EXECUTION_FLAGS"),
                (False, True, "E_TICKET_AUTHORIZATION")):
            with self.subTest(expected=expected):
                with self.assertRaises(executor.ExecutorError) as caught:
                    executor.validate_outer_authorization(ticket, plan,
                        release=release, execute=execute)
                self.assertEqual(caught.exception.code, expected)

    def test_invalid_ticket_stops_before_any_child_process(self):
        ticket_raw = b'{"authorization_status":"DENIED"}'
        plan_raw = b'{}'
        ticket = {"bytes": len(ticket_raw)}
        plan = {"bytes": len(plan_raw)}
        stdout = io.StringIO()
        with mock.patch.object(executor, "_strict_pin_read",
                side_effect=[(ticket_raw, ticket), (plan_raw, plan)]), \
             mock.patch.object(executor.subprocess, "Popen") as popen, \
             contextlib.redirect_stdout(stdout):
            code = executor.controller([
                "--ticket", "/synthetic/ticket.json", "--ticket-bytes", str(len(ticket_raw)),
                "--ticket-sha256", sha(ticket_raw), "--plan", "/synthetic/plan.json",
                "--plan-bytes", str(len(plan_raw)), "--plan-sha256", sha(plan_raw),
                "--build-root", str(executor.BUILD_ROOT), "--allowed-root", "/synthetic/source-only",
                "--execute", "--release", "false"])
        self.assertEqual(code, 2)
        popen.assert_not_called()
        status = json.loads(stdout.getvalue())
        self.assertEqual(status["failure_code"], "E_TICKET_AUTHORIZATION")
        self.assertIsNone(status["status_path"])

    def test_adapter_worker_requires_controller_cached_plan_before_loading_code(self):
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(executor, "_load_module") as load_module, \
             contextlib.redirect_stdout(stdout):
            code = executor.adapter_worker(["--plan", "/synthetic/plan.json",
                "--plan-bytes", "8", "--plan-sha256", sha(b"plan"),
                "--execute", "--release", "false"])
        self.assertEqual(code, 2)
        load_module.assert_not_called()
        self.assertIn('"failure_code": "E_CACHED_PLAN_FD"', stdout.getvalue())

    def test_inherited_hard_cap_is_never_raised_and_stage_caps_are_exact(self):
        soft, hard = 192 << 20, 1 << 30
        adapter_soft, parent_hard = executor.validate_resource_caps(soft, hard, "adapter")
        self.assertEqual(adapter_soft, 128 << 20)
        self.assertEqual(parent_hard, 512 << 20)
        audit_soft, audit_hard = executor.validate_resource_caps(soft, hard, "auditor")
        self.assertEqual((audit_soft, audit_hard), (512 << 20, 512 << 20))
        with self.assertRaises(executor.ExecutorError) as caught:
            executor.validate_resource_caps(soft, 511 << 20, "adapter")
        self.assertEqual(caught.exception.code, "E_INHERITED_AS_HARD_TOO_LOW")
        infinite = resource.RLIM_INFINITY
        _soft, reduced_hard = executor.validate_resource_caps(infinite, infinite, "auditor")
        self.assertEqual(reduced_hard, 512 << 20)
        self.assertEqual(executor.lower_limit_pair(2 << 20, 3 << 20, 4 << 20),
                         (2 << 20, 2 << 20))
        self.assertEqual(executor.lower_limit_pair(infinite, 3 << 20, 4 << 20),
                         (3 << 20, 3 << 20))

    def test_output_caps_include_logs_and_status_reserve(self):
        allowed = executor.MAX_STAGED_ARTIFACT_BYTES
        self.assertEqual(executor.validate_output_caps(1 << 20, 1 << 20,
                                                       allowed - (2 << 20)), allowed)
        for args, code in (((True, 1, 1), "E_OUTPUT_CAP_VALUE"),
                           ((1 << 20, 1 << 20, 1 << 20), "E_TICKET_TOTAL_OUTPUT_CAP")):
            with self.subTest(code=code):
                with self.assertRaises(executor.ExecutorError) as caught:
                    executor.validate_output_caps(*args)
                self.assertEqual(caught.exception.code, code)

    def test_adapter_and_auditor_interpreters_are_separately_pinned(self):
        executor.validate_adapter_interpreter([
            "/usr/bin/python3", "/build/adapter.py", "--plan"])
        executor.validate_auditor_interpreter([
            "/opt/yuformer-cpu-tests/bin/python", "/build/mask_auditor_v4.py",
            "--execute"])
        with self.assertRaises(executor.ExecutorError) as caught:
            executor.validate_auditor_interpreter([
                "/usr/bin/python3", "/build/mask_auditor_v4.py", "--execute"])
        self.assertEqual(caught.exception.code, "E_AUDITOR_INTERPRETER")
        with self.assertRaises(executor.ExecutorError) as caught:
            executor.validate_adapter_interpreter([
                "/opt/yuformer-cpu-tests/bin/python", "/build/adapter.py"])
        self.assertEqual(caught.exception.code, "E_ADAPTER_INTERPRETER")

    @staticmethod
    def _template_plan():
        plan_path = "/build/mask-audit-worker-plan.json"
        command_template = [executor.ADAPTER_PYTHON,
            "/build/mask-audit-run/mask_executor.py", "--plan", plan_path,
            "--plan-bytes", executor.WORKER_PLAN_BYTES_TOKEN,
            "--plan-sha256", executor.WORKER_PLAN_SHA_TOKEN,
            "--execute", "--release", "false"]
        auditor_template = [executor.AUDITOR_PYTHON,
            "/build/mask-audit-run/mask_auditor_v4.py", "--selection",
            "/build/mask-audit-run/mask_selection.json", "--repo-root", "/repo",
            "--plan", "/build/mask-audit-run/auditor-plan.json",
            "--expected-plan-sha256", guard.AUDITOR_PLAN_SHA_TOKEN,
            "--execute", "--output",
            "/build/mask-audit-run/mask-audit-private-receipt.json"]
        return {"roots": {"repo_root": "/repo"},
            "input_pins": {"adapter_worker": {"path": command_template[1]},
                           "auditor_worker": {"path": auditor_template[1]}},
            "bundle_output_path": "/build/mask-audit-run/mask_selection.json",
            "auditor_plan_path": "/build/mask-audit-run/auditor-plan.json",
            "private_receipt_path": "/build/mask-audit-run/mask-audit-private-receipt.json",
            "logical_read_budget_bytes": 0,
            "commands": {"adapter": command_template,
                         "auditor_template": auditor_template}}, plan_path

    @staticmethod
    def _canonical(raw_obj):
        return (json.dumps(raw_obj, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":")) + "\n").encode("utf-8")

    def _serialized_plan_and_ticket(self):
        plan, plan_path = self._template_plan()
        ticket = {"worker_plan_path": plan_path, "worker_plan_sha256": "0" * 64,
                  "logical_read_budget_bytes": 0, "commands": plan["commands"]}
        plan_raw = ticket_raw = b""
        previous_sizes = None
        for _ in range(16):
            budget = 4096 + len(plan_raw) + len(ticket_raw)
            plan["logical_read_budget_bytes"] = budget
            plan_raw = self._canonical(plan)
            plan_sha = sha(plan_raw)
            ticket["worker_plan_sha256"] = plan_sha
            ticket["logical_read_budget_bytes"] = budget
            ticket_raw = self._canonical(ticket)
            sizes = (len(plan_raw), len(ticket_raw))
            if sizes == previous_sizes:
                break
            previous_sizes = sizes
        else:
            self.fail("canonical plan/ticket byte counts did not stabilize")
        self.assertEqual(plan["logical_read_budget_bytes"],
                         4096 + len(plan_raw) + len(ticket_raw))
        self.assertEqual(ticket["logical_read_budget_bytes"],
                         plan["logical_read_budget_bytes"])
        plan_sha = sha(plan_raw)
        self.assertNotIn(plan_sha.encode("ascii"), plan_raw)
        return plan, ticket, plan_path, plan_raw, ticket_raw, plan_sha

    def test_serialized_plan_sha_and_bytes_expand_template_without_fixed_point(self):
        plan, ticket, path, plan_raw, ticket_raw, actual_sha = self._serialized_plan_and_ticket()
        actual_bytes = len(plan_raw)
        executor.bind_serialized_worker_plan(ticket, path, actual_sha, actual_bytes, plan_raw)
        with self.assertRaises(executor.ExecutorError) as caught:
            executor.bind_serialized_worker_plan(ticket, path, actual_sha,
                                                 actual_bytes + 1, plan_raw)
        self.assertEqual(caught.exception.code, "E_WORKER_PLAN_ACTUAL_SHA")
        actual_argv = executor.expand_adapter_argv(ticket, plan, path, actual_sha, actual_bytes)
        self.assertEqual(actual_argv[actual_argv.index("--plan-bytes") + 1],
                         str(actual_bytes))
        self.assertEqual(actual_argv[actual_argv.index("--plan-sha256") + 1], actual_sha)
        self.assertEqual(len(ticket_raw), len(self._canonical(ticket)))
        # Exercise the qualified V6 command admission with the actual serialized
        # worker-plan digest and byte count, rather than a made-up placeholder SHA.
        guard._validate_commands(ticket, plan, worker_plan_path=path,
            worker_plan_sha256=actual_sha, worker_plan_bytes=actual_bytes,
            actual_adapter_argv=actual_argv,
            actual_auditor_template=plan["commands"]["auditor_template"])

    def test_serialized_plan_replay_sha_and_mutated_tokens_or_argv_reject(self):
        plan, ticket, path, plan_raw, _ticket_raw, actual_sha = self._serialized_plan_and_ticket()
        actual_bytes = len(plan_raw)
        replay_sha = sha(b"different worker plan")
        with self.assertRaises(executor.ExecutorError) as caught:
            executor.bind_serialized_worker_plan(ticket, path, replay_sha, actual_bytes, plan_raw)
        self.assertEqual(caught.exception.code, "E_WORKER_PLAN_ACTUAL_SHA")
        replay_ticket = dict(ticket)
        replay_ticket["worker_plan_sha256"] = replay_sha
        with self.assertRaises(executor.ExecutorError) as caught:
            executor.bind_serialized_worker_plan(replay_ticket, path, actual_sha,
                                                 actual_bytes, plan_raw)
        self.assertEqual(caught.exception.code, "E_TICKET_WORKER_PLAN_BINDING")

        actual_argv = executor.expand_adapter_argv(ticket, plan, path, actual_sha, actual_bytes)
        bad_argv = list(actual_argv)
        bad_argv[-1] = "true"
        with self.assertRaises(guard.MaskGuardError) as caught:
            guard._validate_commands(ticket, plan, worker_plan_path=path,
                worker_plan_sha256=actual_sha, worker_plan_bytes=actual_bytes,
                actual_adapter_argv=bad_argv,
                actual_auditor_template=plan["commands"]["auditor_template"])
        self.assertEqual(caught.exception.code, "ADAPTER_ARGV_MISMATCH")

        bad_plan = json.loads(plan_raw)
        bad_plan["commands"]["adapter"][6] = "/usr/bin/python3"
        bad_ticket = dict(ticket)
        bad_ticket["commands"] = bad_plan["commands"]
        with self.assertRaises(executor.ExecutorError) as caught:
            executor.expand_adapter_argv(bad_ticket, bad_plan, path,
                                         sha(plan_raw), len(plan_raw))
        self.assertEqual(caught.exception.code, "E_ADAPTER_COMMAND_TEMPLATE_BINDING")

        bad_plan["commands"]["adapter"].append(executor.WORKER_PLAN_SHA_TOKEN)
        bad_ticket["commands"] = bad_plan["commands"]
        with self.assertRaises(executor.ExecutorError) as caught:
            executor.expand_adapter_argv(bad_ticket, bad_plan, path,
                                         sha(plan_raw), len(plan_raw))
        self.assertEqual(caught.exception.code, "E_ADAPTER_COMMAND_TEMPLATE_TOKENS")

    def test_canonical_roster_entry_does_not_require_redundant_path(self):
        sizes={"tokens":72,"targets":72,"boundaries":24,"offsets":24}
        files={k:{"path":v,"bytes":sizes[k],"sha256":"a"*64}
               for k,v in guard.ARRAY_NAMES.items()}
        pins={"manifest":{"path":"/packs/8k_train/manifest.json"},
              "tokenizer":{"sha256":"b"*64},
              "arrays":{k:{"path":"/packs/8k_train/"+v,"bytes":sizes[k],"sha256":"a"*64}
                        for k,v in guard.ARRAY_NAMES.items()},
              "pack_records":{"bytes":200,"sha256":"c"*64}}
        manifest={"schema_version":guard.MANIFEST_SCHEMA,
            "status":"PACKED_CANDIDATE_NOT_TRAINING_RELEASE","shift":"reader_once_S_plus_1",
            "padding_id":0,"split":"train","seq_len":8,"stored_width":9,"num_packs":2,
            "chat_contract_sha256":"d"*64,"tokenizer_sha256":"b"*64,"files":files,
            "audit_files":{"pack_records.jsonl":{"bytes":200,"sha256":"c"*64}}}
        self.assertEqual(guard._validate_manifest(manifest,pins,"8k/train")["width"],9)
        manifest["audit_files"]["pack_records.jsonl"]["path"]="../escape.jsonl"
        with self.assertRaises(guard.MaskGuardError) as caught:
            guard._validate_manifest(manifest,pins,"8k/train")
        self.assertEqual(caught.exception.code,"PACK_RECORD_MANIFEST_BINDING")

    def test_declared_pack_scope_matches_canonical_combined_directory(self):
        from pathlib import PurePosixPath
        self.assertTrue(guard.pack_scope_matches(PurePosixPath("/packs/8k_train"),"8k","train"))
        self.assertTrue(guard.pack_scope_matches(PurePosixPath("/packs/8k/train"),"8k","train"))
        self.assertFalse(guard.pack_scope_matches(PurePosixPath("/packs/32k_train"),"8k","train"))

    def test_actual_pin_mode_matches_adapter_and_auditor_permission_encoding(self):
        import tempfile,stat
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"synthetic.json"
            raw=b"{}\n";path.write_bytes(raw)
            identity=executor._identity(path.lstat())
            self.assertEqual(identity["mode"],stat.S_IMODE(path.lstat().st_mode))
            pin={"path":str(path),"bytes":len(raw),"sha256":sha(raw),"stat":identity}
            self.assertEqual(executor._check_pin_stat(pin,1024)[0],path)

    def test_cleanup_delegates_only_owned_root_identity(self):
        sentinel = {"pid_start_pairs": [(301, 7788)]}

        class Observer:
            def terminate_owned_descendants(self, root_pid, root_start, known, **kwargs):
                self.call = (root_pid, root_start, known, kwargs)
                return {"termination_complete": True}

        observer = Observer()
        result = executor.cleanup_only_owned(observer, 201, 4444, sentinel)
        self.assertTrue(result["termination_complete"])
        self.assertEqual(observer.call[:3], (201, 4444, sentinel))
        self.assertEqual(observer.call[3], {"term_grace": 1, "kill_grace": 2,
                                            "poll_interval": 0.05})


if __name__ == "__main__":
    unittest.main()

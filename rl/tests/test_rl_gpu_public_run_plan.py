"""Zero-GPU run_plan lifecycle tests with synthetic handoff and dispatch. NOT RUN."""
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

REPO = Path(os.environ.get("YUFORMER_ROOT", Path(__file__).resolve().parents[2])).resolve()
for _entry in (REPO / "rl/backends/torchtitan", REPO / "rl/src", REPO / "model/src",
               REPO / "pretrain/src", REPO / "pretrain/backends/torchtitan", REPO / "eval/src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from yuformer_rl_ext import gpu_qualification_cli as cli


class FakeLease:
    def __init__(self, events, *, active=False):
        self.events = events
        self.active = active

    def acquire(self):
        self.events.append("lease.acquire")
        if self.active:
            raise RuntimeError("synthetic active owner")
        return self

    def assert_owner(self):
        self.events.append("lease.assert_owner")

    def release(self):
        self.events.append("lease.release")


def plan():
    return {
        "schema": "gpu_qualification_plan_v3",
        "scope": "tiny_fresh",
        "run_root": "/tmp/context-output/diagnostic-run",
        "context_config_path": "/tmp/context/config.json",
        "context_config_sha256": "a" * 64,
        "context_state_path": "/tmp/context/state.json",
        "context_controller_exit_code": 0,
        "context_controller_pid": 123,
        "context_controller_start_ticks": 456,
        "world_size": 1,
        "training_seed": 17,
        "timeout_seconds": 60,
    }


class RunPlanLifecycleTests(unittest.TestCase):
    def _run_with_stubs(self, *, active=False, handoff_changes=False, launch_error=False,
            event_sink=None):
        events = event_sink if event_sink is not None else []
        lease = FakeLease(events, active=active)
        initial = ("c" * 64, (0,), "/tmp/context-output")
        changed = ("d" * 64, (0,), "/tmp/context-output")
        handoffs = [initial, changed if handoff_changes else initial]

        def admit_node(output_dir):
            self.assertEqual(output_dir, plan()["run_root"])
            events.append("node.admit")
            return "/tmp/synthetic-node-src", "9" * 64, object()

        def verify(_plan):
            self.assertEqual(events[0], "node.admit")
            events.append("verify_handoff")
            return handoffs.pop(0)

        def idle(_repo, _world):
            events.append("idle_check")
            return (0,)

        def tokenizer(_path):
            events.append("tokenizer.create")
            return "/tmp/synthetic-tokenizer"

        def launch(**_kwargs):
            self.assertEqual(_kwargs["node_control_source_root"], "/tmp/synthetic-node-src")
            self.assertEqual(_kwargs["node_control_identity_sha256"], "9" * 64)
            self.assertEqual(_kwargs["node_output_dir"], plan()["run_root"])
            events.append("torchrun.dispatch")
            if launch_error:
                raise RuntimeError("synthetic dispatch exception")
            return 0

        class Attestation:
            sha256 = "e" * 64

        origin = types.ModuleType("yuformer_rl_ext.rl_origin_launcher")
        origin.make_fresh_origin = lambda **_kwargs: object()
        config = types.ModuleType("yuformer_rl_ext.rl_gpu_tiny_config")
        config.source_attestation = lambda **_kwargs: Attestation()
        launcher = types.ModuleType("yuformer_rl_ext.rl_production_launcher")
        launcher._factory_identity = lambda *_args: "f" * 64
        launcher.launch = launch
        launcher._require_common_node_context = admit_node
        package = types.ModuleType("yuformer_rl_ext")
        package.__path__ = []
        package.rl_origin_launcher = origin
        package.rl_gpu_tiny_config = config
        package.rl_production_launcher = launcher
        lease_package = types.ModuleType("yuformer_pretrain")
        lease_package.__path__ = []
        lease_module = types.ModuleType("yuformer_pretrain.lease")
        lease_module.RunLease = lambda *_args, **_kwargs: lease
        lease_package.lease = lease_module
        modules = {
            "yuformer_rl_ext": package,
            "yuformer_rl_ext.rl_origin_launcher": origin,
            "yuformer_rl_ext.rl_gpu_tiny_config": config,
            "yuformer_rl_ext.rl_production_launcher": launcher,
            "yuformer_pretrain": lease_package,
            "yuformer_pretrain.lease": lease_module,
        }
        with patch.dict(sys.modules, modules), \
             patch.object(cli, "verify_handoff", side_effect=verify), \
             patch.object(cli, "_verify_idle_and_resource_policy", side_effect=idle), \
             patch.object(cli, "make_synthetic_tokenizer", side_effect=tokenizer), \
             patch.object(cli, "_read_regular", return_value=json.dumps({
                 "status": "GPU_TINY_RL_TRAINER_STEP_DIAGNOSTIC_COMPLETE_NOT_QUALIFICATION",
                 "world_size": 1, "context_handoff_identity_sha256": "c" * 64,
                 "formal_release": False,
             }).encode()):
            result = cli.run_plan(plan())
        return result, events

    def test_success_holds_lease_through_tokenizer_dispatch_and_result(self):
        result, events = self._run_with_stubs()
        self.assertEqual(result, 0)
        self.assertLess(events.index("lease.acquire"), events.index("tokenizer.create"))
        self.assertEqual(events[0], "node.admit")
        verifications = [index for index, name in enumerate(events) if name == "verify_handoff"]
        self.assertEqual(len(verifications), 2)
        self.assertLess(events.index("lease.acquire"), verifications[1])
        self.assertLess(verifications[1], events.index("tokenizer.create"))
        self.assertLess(events.index("tokenizer.create"), events.index("torchrun.dispatch"))
        self.assertEqual(events[-1], "lease.release")

    def test_active_lease_fails_before_tokenizer_or_dispatch(self):
        events = []
        with self.assertRaisesRegex(RuntimeError, "active owner"):
            self._run_with_stubs(active=True, event_sink=events)
        self.assertIn("lease.acquire", events)
        self.assertNotIn("tokenizer.create", events)
        self.assertNotIn("torchrun.dispatch", events)
        self.assertNotIn("lease.release", events)

    def test_changed_handoff_fails_under_lease_and_releases(self):
        events = []
        with self.assertRaisesRegex(cli.HandoffError, "changed while acquiring"):
            self._run_with_stubs(handoff_changes=True, event_sink=events)
        self.assertNotIn("tokenizer.create", events)
        self.assertNotIn("torchrun.dispatch", events)
        self.assertEqual(events[-1], "lease.release")

    def test_dispatch_exception_releases_lease(self):
        events = []
        with self.assertRaisesRegex(RuntimeError, "synthetic dispatch exception"):
            self._run_with_stubs(launch_error=True, event_sink=events)
        self.assertIn("torchrun.dispatch", events)
        self.assertEqual(events[-1], "lease.release")


if __name__ == "__main__":
    unittest.main()

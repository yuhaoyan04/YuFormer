"""Synthetic plan-shape tests for the isolated V4 CLI. NOT RUN."""
import os
from pathlib import Path
import sys
import unittest

REPO = Path(os.environ.get("YUFORMER_ROOT", Path(__file__).resolve().parents[2])).resolve()
for _entry in (REPO / "rl/backends/torchtitan", REPO / "rl/src", REPO / "model/src",
               REPO / "pretrain/src", REPO / "pretrain/backends/torchtitan", REPO / "eval/src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from yuformer_rl_ext.gpu_qualification_cli import validate_plan


def plan(**overrides):
    value = {
        "schema": "gpu_qualification_plan_v3",
        "scope": "tiny_fresh",
        "run_root": "/tmp/qualification/run-1",
        "context_config_path": "/tmp/context/config.json",
        "context_config_sha256": "a" * 64,
        "context_state_path": "/tmp/context/health.json",
        "context_controller_exit_code": 0,
        "context_controller_pid": 1234,
        "context_controller_start_ticks": 987654,
        "world_size": 2,
        "training_seed": 17,
        "timeout_seconds": 600,
    }
    value.update(overrides)
    return value


class PlanTests(unittest.TestCase):
    def test_one_two_eight_rank_scopes(self):
        for width in (1, 2, 8):
            validate_plan(plan(world_size=width))

    def test_parent_or_production_scope_is_never_downgraded(self):
        for scope in ("parent_weight_only", "production", "fresh_fallback"):
            with self.assertRaises(ValueError):
                validate_plan(plan(scope=scope))

    def test_other_ranks_or_unbounded_steps_are_rejected(self):
        for width in (0, 4, 16):
            with self.assertRaises(ValueError):
                validate_plan(plan(world_size=width))
        with self.assertRaises(ValueError):
            validate_plan(plan(timeout_seconds=1801))

    def test_source_state_and_controller_exit_are_required(self):
        with self.assertRaises(ValueError):
            validate_plan(plan(context_controller_exit_code=1))
        with self.assertRaises(ValueError):
            validate_plan(plan(context_config_sha256="bad"))
        with self.assertRaises(ValueError):
            validate_plan(plan(unexpected="field"))


if __name__ == "__main__":
    unittest.main()

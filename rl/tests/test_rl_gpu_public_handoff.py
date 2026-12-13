"""Synthetic zero-GPU lifecycle tests. NOT RUN; no installed lease is imported."""
import json
import os
from pathlib import Path
import sys
import unittest

REPO = Path(os.environ.get("YUFORMER_ROOT", Path(__file__).resolve().parents[2])).resolve()
for _entry in (REPO / "rl/backends/torchtitan", REPO / "rl/src", REPO / "model/src",
               REPO / "pretrain/src", REPO / "pretrain/backends/torchtitan", REPO / "eval/src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from yuformer_rl_ext.gpu_handoff import (HandoffError, acquired_run_lease, _json_object,
                                         validate_controller_exit_observation)


class FakeLease:
    def __init__(self, *, active=False):
        self.active = active
        self.acquired = 0
        self.asserted = 0
        self.released = 0

    def acquire(self):
        self.acquired += 1
        if self.active:
            raise RuntimeError("synthetic active generation")
        return self

    def assert_owner(self):
        self.asserted += 1

    def release(self):
        self.released += 1


class LifecycleTests(unittest.TestCase):
    def test_same_controller_identity_is_still_active(self):
        with self.assertRaises(HandoffError):
            validate_controller_exit_observation(pid=123, start_ticks=77,
                exit_code=0, observed_start_ticks=77)

    def test_controller_exit_requires_zero_and_observed_pid_disappearance(self):
        validate_controller_exit_observation(pid=123, start_ticks=77,
            exit_code=0, observed_start_ticks=None)
        # PID reuse proves the pinned original start time no longer owns the PID.
        validate_controller_exit_observation(pid=123, start_ticks=77,
            exit_code=0, observed_start_ticks=88)
        with self.assertRaises(HandoffError):
            validate_controller_exit_observation(pid=123, start_ticks=77,
                exit_code=1, observed_start_ticks=None)

    def test_active_lease_refuses_before_protected_action(self):
        fake = FakeLease(active=True)
        actions = []
        with self.assertRaises(RuntimeError):
            with acquired_run_lease(lambda *a, **kw: fake, "/tmp/synthetic-output"):
                actions.append("launch")
        self.assertEqual(actions, [])
        self.assertEqual((fake.acquired, fake.asserted, fake.released), (1, 0, 0))

    def test_success_and_exception_both_release_generation(self):
        success = FakeLease()
        with acquired_run_lease(lambda *a, **kw: success, "/tmp/synthetic-output") as held:
            self.assertIs(held, success)
        self.assertEqual((success.acquired, success.asserted, success.released), (1, 1, 1))

        failure = FakeLease()
        with self.assertRaisesRegex(RuntimeError, "synthetic dispatch failure"):
            with acquired_run_lease(lambda *a, **kw: failure, "/tmp/synthetic-output"):
                raise RuntimeError("synthetic dispatch failure")
        self.assertEqual((failure.acquired, failure.asserted, failure.released), (1, 1, 1))

    def test_json_rejects_overflowing_float(self):
        with self.assertRaises(HandoffError):
            _json_object(b'{"x":1e999}')
        self.assertEqual(_json_object(json.dumps({"x": 1.25}).encode()), {"x": 1.25})


if __name__ == "__main__":
    unittest.main()

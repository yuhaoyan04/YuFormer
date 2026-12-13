"""Synthetic node fence and launcher regression draft; NOT_RUN."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "posttrain-control/src"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from yuformer_posttrain_control.lease import RunLease
from yuformer_posttrain_control.managed_child import spawn_registered_stage
from yuformer_posttrain_control.node_reservation import (
    CleanupEvidence, NodeReservation, PostAcquireEvidence, ReservationError,
)
from yuformer_posttrain_control.runtime_context import (
    ENV_TICKET, NodeContext, NodeFenceError, install_train_step_fence, make_stage_ticket,
    require_node_context,
)
import yuformer_posttrain_control.runtime_context as runtime_context
from unittest import mock

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/launch_torchtitan_sft.py"
HANDOFF = "a" * 64
UUIDS = tuple(f"GPU-{i:016x}" for i in range(8))
ATTEMPT = "b" * 32


def _reservation(shared, output):
    return NodeReservation(
        shared_node_root=str(shared), full_gpu_uuids=UUIDS,
        attempt_id=ATTEMPT, preflight_handoff_sha256=HANDOFF,
        lease_factory=lambda root, name, **kw: RunLease(root, name, **kw),
        post_acquire_probe=lambda _lease: PostAcquireEvidence(HANDOFF, UUIDS, True),
        final_cleanup_probe=lambda _lease, _pgid: CleanupEvidence(True, True, True, HANDOFF, UUIDS),
        output_dir=str(output),
    )


def _finish(reservation):
    reservation.finish_after_cleanup()


def _env_for_ticket(ticket, control_source=PACKAGE_ROOT):
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(control_source),
            ENV_TICKET: json.dumps(ticket, sort_keys=True, separators=(",", ":"))}


class NodeFenceSyntheticDraft(unittest.TestCase):
    def test_actual_parent_and_worker_without_context_reject_before_build(self):
        with tempfile.TemporaryDirectory(prefix="sft-node-gate-") as td:
            root = Path(td)
            vendor = root / "vendor"; vendor.mkdir()
            fake_sft = root / "fake_sft" / "yuformer_sft_ext"
            fake_sft.mkdir(parents=True)
            marker = root / "build-called"
            (fake_sft / "config.py").write_text(
                "from pathlib import Path\n"
                f"Path({str(marker)!r}).write_text('called')\n"
                "def build_config(c): raise AssertionError('should be gated before config build')\n",
                encoding="utf-8")
            contract = {"source_roots": [str(vendor), str(PACKAGE_ROOT)],
                        "out_dir": str(root / "output")}
            config = root / "contract.json"
            config.write_text(json.dumps(contract), encoding="utf-8")
            blocked_bin = root / "empty-bin"; blocked_bin.mkdir()
            common = {"PATH": str(blocked_bin),
                "YUFORMER_POSTTRAIN_CONTROL_SRC": str(PACKAGE_ROOT),
                "YUFORMER_SFT_SRC": str(fake_sft.parent),
                "YUFORMER_MODEL_SRC": str(root),
                "YUFORMER_PRETRAIN_ADAPTER_ROOT": str(root),
                "YUFORMER_SFT_ADAPTER_ROOT": str(root),
                "PYTHONPATH": str(PACKAGE_ROOT)}
            for mode in ("parent", "worker-replay"):
                env = dict(common)
                if mode == "worker-replay":
                    env["YUFORMER_SFT_LAUNCH_IDENTITY"] = "replayed-old-identity"
                argv = [sys.executable, str(LAUNCHER), "--config", str(config)]
                if mode == "worker-replay": argv.append("--worker")
                proc = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=5)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("E_NODE_CONTEXT_MISSING", proc.stderr)
                self.assertFalse(marker.exists())
                self.assertNotIn("nvidia-smi", proc.stdout + proc.stderr)

    def test_root_registered_stage_and_rank_descendants_validate(self):
        with tempfile.TemporaryDirectory(prefix="sft-node-rank-") as td:
            root = Path(td); shared = root / "shared"; output = root / "run" / "sft"
            reservation = _reservation(shared, output)
            reservation.acquire()
            ticket = make_stage_ticket(reservation, expires_at_epoch=int(time.time()) + 120)
            rank_code = (
                "from yuformer_posttrain_control.runtime_context import require_node_context\n"
                "import os\n"
                "c=require_node_context({'out_dir':os.environ['EXPECTED_OUT']})\n"
                "c.assert_current()\n"
                "print('rank-fence-ok')\n")
            stage_code = (
                "import os,subprocess,sys\n"
                "from yuformer_posttrain_control.runtime_context import require_node_context\n"
                "c=require_node_context({'out_dir':os.environ['EXPECTED_OUT']})\n"
                "c.assert_current()\n"
                "p=subprocess.run([sys.executable,'-c',os.environ['RANK_PROBE']],capture_output=True,text=True,timeout=5,start_new_session=True)\n"
                "print(p.stdout.strip())\n"
                "raise SystemExit(p.returncode)\n")
            env = _env_for_ticket(ticket)
            env.update(EXPECTED_OUT=str(output), RANK_PROBE=rank_code)
            proc = None
            try:
                proc = spawn_registered_stage(reservation, [sys.executable, "-c", stage_code], env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                stdout, stderr = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 0, stderr)
                self.assertIn("rank-fence-ok", stdout)
                _finish(reservation)
            finally:
                if proc is not None and proc.poll() is None:
                    try: os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                    try: proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try: os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                        proc.wait(timeout=2)
                if not reservation._closed:
                    _finish(reservation)

    def test_lost_step_fence_rejects_next_update_before_call(self):
        class Context:
            active = True
            checks = 0
            def assert_current(self):
                self.checks += 1
                if not self.active: raise NodeFenceError("E_TEST_FENCE_LOST")
        class Trainer:
            calls = 0
            _sft_terminal = False
            def train_step(self, iterator):
                self.calls += 1
                return iterator
        ctx = Context(); trainer = Trainer()
        install_train_step_fence(trainer, ctx)
        self.assertEqual(trainer.train_step("batch-1"), "batch-1")
        self.assertEqual(trainer.calls, 1)
        ctx.active = False
        with self.assertRaises(NodeFenceError):
            trainer.train_step("batch-2")
        self.assertEqual(trainer.calls, 1)
        self.assertTrue(trainer._sft_terminal)
        prior_checks = ctx.checks
        ctx.active = True
        with self.assertRaisesRegex(NodeFenceError, "E_STEP_FENCE_POISONED"):
            trainer.train_step("batch-after-recovery")
        self.assertEqual(trainer.calls, 1)
        self.assertEqual(ctx.checks, prior_checks)

    def test_ticket_builder_rejects_expired_or_overlong_window_before_spawn(self):
        with tempfile.TemporaryDirectory(prefix="sft-node-ticket-window-") as td:
            root=Path(td); reservation=_reservation(root/"shared",root/"out")
            reservation.acquire()
            now=int(time.time())
            try:
                for expiry in (now-1,now+3601):
                    with self.assertRaisesRegex(NodeFenceError,"E_TICKET_WINDOW"):
                        make_stage_ticket(reservation,expires_at_epoch=expiry,issued_at_epoch=now)
                self.assertIsNone(reservation.child_pid)
                _finish(reservation)
            finally:
                if not reservation._closed: _finish(reservation)

    def test_registration_wait_rechecks_current_generation_before_each_wait(self):
        ticket={"parent_pid":1,"parent_start_ticks":1,"shared_node_root":"/synthetic",
                "witness_path":"/synthetic/generation-00000000000000000001/witness",
                "generation":1,"lease_token":"a"*32,"attempt_id":"b"*32,
                "output_dir":"/synthetic/out","issued_at_epoch":1,"expires_epoch":9999999999}
        context=NodeContext(ticket,registration_wait_seconds=1.0)
        with mock.patch.object(NodeContext,"_assert_current",side_effect=[
                NodeFenceError("E_WORKER_WITNESS_PHASE"),NodeFenceError("E_WORKER_WITNESS_PHASE")]) as current, \
             mock.patch.object(runtime_context,"_verify_waitable_registration",side_effect=[
                None,NodeFenceError("E_LEASE_FENCED")]) as waitable, \
             mock.patch.object(runtime_context.time,"sleep") as sleep:
            with self.assertRaisesRegex(NodeFenceError,"E_LEASE_FENCED"):
                context.assert_current()
            self.assertEqual(current.call_count,2)
            self.assertEqual(waitable.call_count,2)
            self.assertEqual(sleep.call_count,1)

    def test_shared_root_rejects_simultaneous_distinct_output_dirs(self):
        with tempfile.TemporaryDirectory(prefix="sft-node-exclusive-") as td:
            root = Path(td); shared = root / "shared"
            first = _reservation(shared, root / "output-a")
            second = _reservation(shared, root / "output-b")
            first.acquire()
            try:
                with self.assertRaises(ReservationError):
                    second.acquire()
                _finish(first)
                second.acquire()
                _finish(second)
            finally:
                # A failure before closure intentionally leaves the lease as a
                # quarantine; this fixture does not fake release evidence.
                pass

    def test_stale_token_and_wrong_output_are_not_valid_contexts(self):
        with tempfile.TemporaryDirectory(prefix="sft-node-ticket-") as td:
            root=Path(td); shared=root/"shared"; out=root/"sft"
            reservation=_reservation(shared,out); reservation.acquire()
            try:
                good=make_stage_ticket(reservation,expires_at_epoch=int(time.time())+120)
                stale=dict(good); stale["lease_token"]="0"*32
                with self.assertRaises(NodeFenceError):
                    require_node_context({"out_dir":str(out)},environ={ENV_TICKET:json.dumps(stale)})
                with self.assertRaises(NodeFenceError):
                    require_node_context({"out_dir":str(root/"other")},environ={ENV_TICKET:json.dumps(good)})
            finally:
                # No child registered; synthetic outer cleanup proof is valid
                # only in this local test after no worker was started.
                _finish(reservation)


if __name__ == "__main__":
    unittest.main()

"""Actual candidate launcher with local Root lease and fake CPU-only stack; NOT_RUN."""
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

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_SRC = ROOT / "posttrain-control/src"
TESTS = ROOT / "sft/tests"
for item in (str(ROOT), str(PACKAGE_SRC), str(TESTS)):
    if item not in sys.path: sys.path.insert(0, item)

from node_fence_fixture_generator import IDENTITY, build_fixture
from yuformer_posttrain_control.managed_child import spawn_registered_stage
from yuformer_posttrain_control.runtime_context import ENV_TICKET, make_stage_ticket
from yuformer_posttrain_control.node_reservation import _pid_start_if_current
from test_node_fence import _reservation, _finish

LAUNCHER = ROOT / "sft/scripts/launch_torchtitan_sft.py"


def _fixture(root):
    out=root/"sft-output"; events=root/"events"
    return build_fixture(root/"harness",LAUNCHER,out_dir=out,event_dir=events)


def _context_env(fx,ticket):
    env=dict(fx["env"])
    env[ENV_TICKET]=json.dumps(ticket,sort_keys=True,separators=(",",":"))
    return env


def _detached_worker_identity(events):
    identity=Path(events)/"torchrun_worker_identity"
    if not identity.is_file(): return None
    try:
        pid_text,tick_text=identity.read_text(encoding="ascii").split()
        return int(pid_text),int(tick_text)
    except (OSError,ValueError): return None


def _cleanup_detached_worker(events):
    identity=_detached_worker_identity(events)
    if identity is None: return
    pid,ticks=identity
    if not _pid_start_if_current(pid,ticks): return
    try:
        if os.getpgid(pid)!=pid: return
        os.killpg(pid,signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline=time.monotonic()+2
    while time.monotonic()<deadline and _pid_start_if_current(pid,ticks): time.sleep(0.02)
    if _pid_start_if_current(pid,ticks):
        try: os.killpg(pid,signal.SIGKILL)
        except ProcessLookupError: pass


def _finish_spawned(proc):
    if proc is None: return
    if proc.poll() is None:
        try: os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError: pass
        try: proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(timeout=2)


class SFTLauncherNodeFenceE2EDraft(unittest.TestCase):
    def test_root_lease_parent_and_real_candidate_worker_train_with_fake_busy_query(self):
        with tempfile.TemporaryDirectory(prefix="sft-node-e2e-") as td:
            root=Path(td); fx=_fixture(root)
            reservation=_reservation(root/"shared",fx["out_dir"])
            reservation.acquire()
            ticket=make_stage_ticket(reservation,expires_at_epoch=int(time.time())+180)
            env=_context_env(fx,ticket)
            proc=None
            try:
                proc=spawn_registered_stage(reservation,
                    [sys.executable,str(fx["launcher"]),"--config",str(fx["contract"])],
                    env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                stdout,stderr=proc.communicate(timeout=30)
                self.assertEqual(proc.returncode,0,stderr)
                events=fx["events"]
                for marker in ("nvidia.query.parent","nvidia.query.worker",
                    "config.build_config.parent","config.build_config.worker",
                    "trainer.build.worker","trainer.train_step.worker",
                    "trainer.train.worker","trainer.close.worker"):
                    self.assertTrue((events/marker).is_file(),marker)
                self.assertEqual((events/"cuda.visible.parent").read_text(),"")
                self.assertTrue((events/"nvidia.query.worker").is_file(),
                    "the worker still queries, but its busy result is not enforced")
                self.assertTrue((fx["out_dir"]/"launch.lock").exists())
                self.assertTrue(reservation.child_pid is not None)
                worker_identity=_detached_worker_identity(events)
                self.assertIsNotNone(worker_identity)
                self.assertFalse(_pid_start_if_current(*worker_identity))
            finally:
                _finish_spawned(proc)
                _cleanup_detached_worker(fx["events"])
                if not reservation._closed:
                    _finish(reservation)

    def test_registered_stage_workers_reject_missing_wrong_output_and_old_token_before_build(self):
        with tempfile.TemporaryDirectory(prefix="sft-node-worker-reject-") as td:
            root=Path(td); fx=_fixture(root)
            reservation=_reservation(root/"shared",fx["out_dir"]); reservation.acquire()
            ticket=make_stage_ticket(reservation,expires_at_epoch=int(time.time())+180)
            gate_script=root/"worker_gate_parent.py"
            gate_script.write_text(r'''import json,os,subprocess,sys
from pathlib import Path
base=json.loads(os.environ["BASE_TICKET"])
candidate=os.environ["CANDIDATE"]
config=os.environ["CONFIG"]
events=Path(os.environ["FAKE_EVENTS_DIR"])
expected={"missing":"E_NODE_CONTEXT_MISSING","wrong-output":"E_TICKET_OUTPUT_MISMATCH","old-token":"E_WORKER_WITNESS_BINDING"}
for mode,code in expected.items():
    env=dict(os.environ); env["YUFORMER_SFT_LAUNCH_IDENTITY"]=os.environ["FAKE_IDENTITY"]
    env["FAKE_LAUNCH_ROLE"]="worker"
    current=dict(base)
    if mode=="missing": env.pop("YUFORMER_POSTTRAIN_NODE_TICKET",None)
    else:
        if mode=="wrong-output": current["output_dir"] += ".wrong"
        if mode=="old-token": current["lease_token"]="0"*32
        env["YUFORMER_POSTTRAIN_NODE_TICKET"]=json.dumps(current,sort_keys=True,separators=(",",":"))
    p=subprocess.run([sys.executable,candidate,"--config",config,"--worker"],env=env,
        stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=8)
    if p.returncode==0 or code not in p.stderr:
        raise SystemExit("candidate worker did not reject expected context: "+mode)
    if (events/"config.build_config.worker").exists():
        raise SystemExit("config build ran before node admission")
print("three-node-context-rejections-ok")
''',encoding="utf-8")
            env=_context_env(fx,ticket)
            env.update(BASE_TICKET=json.dumps(ticket,sort_keys=True,separators=(",",":")),
                CANDIDATE=str(fx["launcher"]),CONFIG=str(fx["contract"]))
            proc=None
            try:
                proc=spawn_registered_stage(reservation,[sys.executable,str(gate_script)],env=env,
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                stdout,stderr=proc.communicate(timeout=25)
                self.assertEqual(proc.returncode,0,stderr)
                self.assertIn("three-node-context-rejections-ok",stdout)
                self.assertFalse((fx["events"]/"config.build_config.worker").exists())
                _finish(reservation)
            finally:
                _finish_spawned(proc)
                _cleanup_detached_worker(fx["events"])
                if not reservation._closed: _finish(reservation)

    def test_worker_preflight_is_cpu_hidden_and_needs_no_node_context(self):
        with tempfile.TemporaryDirectory(prefix="sft-node-preflight-") as td:
            root=Path(td); fx=_fixture(root)
            env=dict(fx["env"])
            env.pop(ENV_TICKET,None)
            proc=subprocess.run([sys.executable,str(fx["launcher"]),"--config",str(fx["contract"]),
                "--worker","--preflight-only"],env=env,capture_output=True,text=True,timeout=8)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertIn("PASS_CONFIG_PREFLIGHT_NOT_GPU_QUALIFICATION",proc.stdout)
            self.assertEqual((fx["events"]/"cuda.visible.parent").read_text(),"")
            self.assertFalse((fx["events"]/"nvidia.query.parent").exists())


    def test_resume_parent_worker_policy_matches_and_reaches_trainer(self):
        with tempfile.TemporaryDirectory(prefix="sft-node-resume-e2e-") as td:
            root=Path(td); fx=_fixture(root)
            reservation=_reservation(root/"shared",fx["out_dir"]); reservation.acquire()
            ticket=make_stage_ticket(reservation,expires_at_epoch=int(time.time())+180)
            env=_context_env(fx,ticket); proc=None
            try:
                proc=spawn_registered_stage(reservation,
                    [sys.executable,str(fx["launcher"]),"--config",str(fx["contract"]),"--resume"],
                    env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                stdout,stderr=proc.communicate(timeout=30)
                self.assertEqual(proc.returncode,0,stderr)
                events=fx["events"]
                for marker in ("config.build_config.parent","config.build_config.worker",
                    "trainer.build.worker","trainer.train.worker","trainer.close.worker"):
                    self.assertTrue((events/marker).is_file(),marker)
                self.assertTrue((events/"torchrun_worker_identity").is_file())
                self.assertIsNotNone(reservation.child_pid)
            finally:
                _finish_spawned(proc)
                _cleanup_detached_worker(fx["events"])
                if not reservation._closed:
                    _finish(reservation)

    def test_missing_changed_or_dropped_resume_policy_fails_before_trainer_ctor(self):
        with tempfile.TemporaryDirectory(prefix="sft-node-policy-reject-") as td:
            root=Path(td); fx=_fixture(root)
            reservation=_reservation(root/"shared",fx["out_dir"]); reservation.acquire()
            ticket=make_stage_ticket(reservation,expires_at_epoch=int(time.time())+180)
            env=_context_env(fx,ticket)
            env.update(FAKE_IDENTITY=fx["env"]["FAKE_IDENTITY"],
                CANDIDATE=str(fx["launcher"]),CONFIG=str(fx["contract"]))
            gate=root/"policy_gate.py"
            gate.write_text(r'''import os,subprocess,sys
from pathlib import Path
candidate=os.environ["CANDIDATE"];config=os.environ["CONFIG"]
expected=os.environ["EXPECTED_RESUME_POLICY"]
events=Path(os.environ["FAKE_EVENTS_DIR"])
for case in ("missing","changed","resume-flag-dropped"):
    env=dict(os.environ);env["YUFORMER_SFT_LAUNCH_IDENTITY"]=env["FAKE_IDENTITY"]
    env["FAKE_LAUNCH_ROLE"]="worker"
    env.pop("YUFORMER_SFT_LOAD_POLICY_SHA256",None)
    args=[sys.executable,candidate,"--config",config,"--worker"]
    if case=="changed":env["YUFORMER_SFT_LOAD_POLICY_SHA256"]="0"*64
    if case=="resume-flag-dropped":env["YUFORMER_SFT_LOAD_POLICY_SHA256"]=expected
    proc=subprocess.run(args,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,text=True,timeout=10)
    if proc.returncode==0 or "checkpoint load-policy SHA" not in proc.stderr:
        raise SystemExit("expected load-policy rejection did not occur: "+case+" "+proc.stderr)
    if (events/"trainer.build.worker").exists():
        raise SystemExit("Trainer constructor ran before policy rejection: "+case)
print("load-policy-rejections-ok")
''',encoding="utf-8")
            import importlib.util
            from types import SimpleNamespace
            spec=importlib.util.spec_from_file_location("candidate_launcher",fx["launcher"])
            launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
            cfg=SimpleNamespace(sft_identity=fx["env"]["FAKE_IDENTITY"],checkpoint=SimpleNamespace(
                require_initial_model_load=False,require_full_state_resume=False,
                initial_load_path=None,initial_load_model_only=False))
            launcher._apply_resume_mode(cfg,True)
            env["EXPECTED_RESUME_POLICY"]=launcher.checkpoint_load_policy_sha256(cfg)
            proc=None
            try:
                proc=spawn_registered_stage(reservation,[sys.executable,str(gate)],env=env,
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                stdout,stderr=proc.communicate(timeout=30)
                self.assertEqual(proc.returncode,0,stderr)
                self.assertIn("load-policy-rejections-ok",stdout)
                self.assertTrue((fx["events"]/"config.build_config.worker").is_file())
                self.assertFalse((fx["events"]/"trainer.build.worker").exists())
            finally:
                _finish_spawned(proc)
                _cleanup_detached_worker(fx["events"])
                if not reservation._closed:_finish(reservation)


if __name__ == "__main__":
    unittest.main()

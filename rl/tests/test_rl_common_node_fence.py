"""Synthetic RL common-node fence tests; source-only draft, NOT_RUN."""
from __future__ import annotations

import json
from dataclasses import replace
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
RL_SOURCE = ROOT / "rl/backends/torchtitan"
COMMON_SOURCE = ROOT / "posttrain-control/src"
if str(RL_SOURCE) not in sys.path:
    sys.path.insert(0, str(RL_SOURCE))
if str(COMMON_SOURCE) not in sys.path:
    sys.path.insert(0, str(COMMON_SOURCE))

from yuformer_rl_ext.rl_production_launcher import (
    LaunchSpec, _NODE_CONTROL_IDENTITY_SHA256, _require_common_node_context,
    worker_main,
)
from yuformer_posttrain_control.lease import RunLease
from yuformer_posttrain_control.managed_child import spawn_registered_stage
from yuformer_posttrain_control.node_reservation import (
    CleanupEvidence, NodeReservation, PostAcquireEvidence, ReservationError,
)
from yuformer_posttrain_control.runtime_context import (
    ENV_TICKET, NodeFenceError, install_train_step_fence, make_stage_ticket,
)

UUIDS = tuple(f"GPU-{index:016x}" for index in range(8))
HANDOFF = "a" * 64
ATTEMPT = "b" * 32


def _reservation(shared: Path, output: Path, attempt: str = ATTEMPT):
    return NodeReservation(
        shared_node_root=str(shared), full_gpu_uuids=UUIDS,
        attempt_id=attempt, preflight_handoff_sha256=HANDOFF,
        lease_factory=lambda root, name, **kw: RunLease(root, name, **kw),
        post_acquire_probe=lambda _lease: PostAcquireEvidence(HANDOFF, UUIDS, True),
        final_cleanup_probe=lambda _lease, _pgid: CleanupEvidence(
            True, True, True, HANDOFF, UUIDS),
        output_dir=str(output),
    )


def _finish(reservation):
    reservation.finish_after_cleanup()


def _gpu_spec(run_root: Path, node_output: Path | None = None, *, identity=None,
              factory_kwargs=None):
    if factory_kwargs is None:
        factory_kwargs = {}
    factory_kwargs_json = json.dumps(factory_kwargs, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False)
    return LaunchSpec(
        schema="yuformer-rl-launch-spec-v5", run_root=str(run_root),
        run_intent="new_run", origin_manifest_sha256="1" * 64,
        config_factory_selector="yuformer_rl_ext.rl_gpu_tiny_config:build_config",
        config_factory_identity_sha256="2" * 64,
        config_factory_dependencies_json="[]", factory_kwargs_json=factory_kwargs_json,
        expected_config_sha256="3" * 64, nproc_per_node=1,
        rendezvous_timeout_seconds=10, mode="gpu_qualification",
        launch_id="0123456789abcdef0123456789abcdef",
        production_approval_sha256="", resource_approval_sha256="",
        cpu_runner_selector="", cpu_runner_identity_sha256="",
        cpu_runner_dependencies_json="[]", cpu_runner_args_json="{}",
        node_control_source_root=str(COMMON_SOURCE),
        node_control_identity_sha256=identity or _NODE_CONTROL_IDENTITY_SHA256,
        node_output_dir=str(node_output or run_root),
    )


def _registered_env(ticket):
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": os.pathsep.join((str(RL_SOURCE), str(COMMON_SOURCE))),
        "YUFORMER_POSTTRAIN_CONTROL_SRC": str(COMMON_SOURCE),
        ENV_TICKET: json.dumps(ticket, sort_keys=True, separators=(",", ":")),
    }


class RLCommonNodeFenceDraft(unittest.TestCase):
    def test_cpu_launch_spec_remains_node_lease_free(self):
        spec = LaunchSpec(
            schema="yuformer-rl-launch-spec-v5", run_root="/tmp/rl-run",
            run_intent="new_run", origin_manifest_sha256="1" * 64,
            config_factory_selector="example.factory:build",
            config_factory_identity_sha256="2" * 64,
            config_factory_dependencies_json="[]", factory_kwargs_json="{}",
            expected_config_sha256="3" * 64, nproc_per_node=1,
            rendezvous_timeout_seconds=10, mode="cpu_qualification",
            launch_id="0123456789abcdef0123456789abcdef",
            production_approval_sha256="", resource_approval_sha256="",
            cpu_runner_selector="example.runner:run",
            cpu_runner_identity_sha256="4" * 64,
            cpu_runner_dependencies_json="[]", cpu_runner_args_json="{}",
        )
        spec.validate()
        self.assertEqual(spec.node_control_source_root, "")
        self.assertEqual(spec.node_output_dir, "")

    def test_gpu_launch_spec_rejects_missing_or_unpinned_common_source(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good = _gpu_spec(root / "run")
            good.validate()
            with self.assertRaises(ValueError):
                _gpu_spec(root / "run", identity="f" * 64).validate()
            with self.assertRaises(ValueError):
                _gpu_spec(root / "run", root / "old-context-output").validate()
            bad = _gpu_spec(root / "run")
            with self.assertRaises(ValueError):
                replace(bad, node_control_source_root="").validate()

    def test_public_gpu_launch_api_requires_node_context_before_factory(self):
        with tempfile.TemporaryDirectory(prefix="rl-parent-node-missing-") as td:
            root = Path(td)
            code = (
                "from yuformer_rl_ext.rl_production_launcher import launch, _NODE_CONTROL_IDENTITY_SHA256\n"
                "launch(run_root='" + str(root / "run") + "', run_intent='new_run', origin=None, "
                "config_factory_selector='yuformer_rl_ext.rl_gpu_tiny_config:build_config', "
                "config_factory_dependencies=(), factory_kwargs={}, nproc_per_node=1, "
                "timeout_seconds=5, mode='gpu_qualification', gpu_indices=(0,), "
                "node_control_source_root='" + str(COMMON_SOURCE) + "', "
                "node_control_identity_sha256=_NODE_CONTROL_IDENTITY_SHA256, "
                "node_output_dir='" + str(root / "run") + "')\n"
            )
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                   "PYTHONPATH": str(RL_SOURCE),
                   "YUFORMER_POSTTRAIN_CONTROL_SRC": str(COMMON_SOURCE)}
            proc = subprocess.run([sys.executable, "-c", code], env=env,
                                  capture_output=True, text=True, timeout=10)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("E_NODE_CONTEXT_MISSING", proc.stderr)

    def test_gpu_cli_gates_node_context_before_first_h0_inventory(self):
        with tempfile.TemporaryDirectory(prefix="rl-gpu-cli-node-missing-") as td:
            root = Path(td)
            output = root / "context-output"
            config_path = root / "context-config.json"
            config_raw = json.dumps({"output": str(output)}, sort_keys=True,
                                    separators=(",", ":")).encode()
            # Deliberately absent: node admission must fail before the PT
            # context config path is opened.
            plan = {
                "schema": "gpu_qualification_plan_v3", "scope": "tiny_fresh",
                "run_root": str(output / "rl-run"),
                "context_config_path": str(config_path),
                "context_config_sha256": __import__("hashlib").sha256(config_raw).hexdigest(),
                "context_state_path": str(root / "not-read-context-state.json"),
                "context_controller_exit_code": 0, "context_controller_pid": 123,
                "context_controller_start_ticks": 456, "world_size": 1,
                "training_seed": 7, "timeout_seconds": 30,
            }
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            code = (
                "from yuformer_rl_ext import gpu_qualification_cli as cli\n"
                "cli.verify_handoff=lambda _plan: (_ for _ in ()).throw(AssertionError('H0 reached'))\n"
                f"cli.run_plan(json.loads(open({str(plan_path)!r},encoding='utf-8').read()))\n"
            )
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                   "PYTHONPATH": str(RL_SOURCE),
                   "YUFORMER_POSTTRAIN_CONTROL_SRC": str(COMMON_SOURCE)}
            proc = subprocess.run([sys.executable, "-c", "import json\n" + code], env=env,
                                  capture_output=True, text=True, timeout=10)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("E_NODE_CONTEXT_MISSING", proc.stderr)
            self.assertNotIn("H0 reached", proc.stderr)

    def test_common_loader_uses_pinned_source_bytes_not_bad_pyc(self):
        with tempfile.TemporaryDirectory(prefix="rl-common-source-pyc-") as td:
            root = Path(td) / "src"
            shutil.copytree(COMMON_SOURCE / "yuformer_posttrain_control",
                            root / "yuformer_posttrain_control",
                            ignore=shutil.ignore_patterns("__pycache__"))
            cache = root / "yuformer_posttrain_control" / "__pycache__"
            cache.mkdir()
            (cache / "runtime_context.cpython-310.pyc").write_bytes(b"not-bytecode")
            code = (
                "from yuformer_rl_ext import rl_production_launcher as launcher\n"
                f"identity,sources,hashes=launcher._node_control_snapshot({str(root)!r})\n"
                f"runtime=launcher._load_verified_node_package({str(root)!r},identity,sources,hashes)\n"
                "assert runtime.__file__.endswith('/yuformer_posttrain_control/runtime_context.py')\n"
                "assert getattr(runtime,'_posttrain_node_source_sha256',None)==hashes['runtime_context.py']\n"
                "assert all(getattr(__import__('sys').modules['yuformer_posttrain_control'+('.'+n[:-3] if n!='__init__.py' else '')],"
                "'_posttrain_node_source_identity',None)==identity for n in launcher._NODE_CONTROL_FILES)\n"
            )
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                   "PYTHONPATH": str(RL_SOURCE)}
            proc = subprocess.run([sys.executable, "-c", code], env=env,
                                  capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_common_loader_rejects_foreign_preloaded_member(self):
        code = (
            "import sys,types\n"
            "sys.modules['yuformer_posttrain_control']=types.ModuleType('yuformer_posttrain_control')\n"
            "from yuformer_rl_ext import rl_production_launcher as launcher\n"
            f"identity,sources,hashes=launcher._node_control_snapshot({str(COMMON_SOURCE)!r})\n"
            "try:\n"
            f" launcher._load_verified_node_package({str(COMMON_SOURCE)!r},identity,sources,hashes)\n"
            "except ValueError as exc:\n"
            " assert str(exc)=='E_NODE_CONTROL_PARTIAL_PRELOAD'\n"
            "else: raise AssertionError('foreign package preload was admitted')\n"
        )
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               "PYTHONPATH": str(RL_SOURCE)}
        proc = subprocess.run([sys.executable, "-c", code], env=env,
                              capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_common_loader_rejects_fully_preloaded_foreign_package(self):
        code = (
            "import sys,types\n"
            "names=('yuformer_posttrain_control','yuformer_posttrain_control.config',"
            "'yuformer_posttrain_control.lease','yuformer_posttrain_control.node_reservation',"
            "'yuformer_posttrain_control.managed_child','yuformer_posttrain_control.runtime_context')\n"
            "for name in names:\n"
            " m=types.ModuleType(name); m.__file__='/foreign/'+name.rsplit('.',1)[-1]+'.py'; sys.modules[name]=m\n"
            "from yuformer_rl_ext import rl_production_launcher as launcher\n"
            f"identity,sources,hashes=launcher._node_control_snapshot({str(COMMON_SOURCE)!r})\n"
            "try:\n"
            f" launcher._load_verified_node_package({str(COMMON_SOURCE)!r},identity,sources,hashes)\n"
            "except ValueError as exc:\n"
            " assert str(exc)=='E_NODE_CONTROL_FOREIGN_PRELOAD'\n"
            "else: raise AssertionError('foreign complete package preload was admitted')\n"
        )
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               "PYTHONPATH": str(RL_SOURCE)}
        proc = subprocess.run([sys.executable, "-c", code], env=env,
                              capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_source_snapshot_rejects_mutation_between_fstat_and_named_stat(self):
        with tempfile.TemporaryDirectory(prefix="rl-common-source-mutation-") as td:
            source_root = Path(td) / "src"
            shutil.copytree(COMMON_SOURCE / "yuformer_posttrain_control",
                            source_root / "yuformer_posttrain_control",
                            ignore=shutil.ignore_patterns("__pycache__"))
            code = r'''import os
from pathlib import Path
from yuformer_rl_ext import rl_production_launcher as launcher
root = Path(os.environ["TEST_SOURCE_ROOT"])
real_stat = os.stat
seen = {"runtime_context.py": 0}
def mutate_before_named_stat(path, *args, **kwargs):
    if path == "runtime_context.py" and kwargs.get("dir_fd") is not None:
        seen[path] += 1
        if seen[path] == 2:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND, dir_fd=kwargs["dir_fd"])
            try: os.write(fd, b"# changed between descriptor check and pathname check\\n")
            finally: os.close(fd)
    return real_stat(path, *args, **kwargs)
os.stat = mutate_before_named_stat
try:
    launcher._node_control_snapshot(str(root))
except ValueError as exc:
    assert "changed while reading" in str(exc)
else:
    raise AssertionError("pathname mutation after fstat was admitted")
assert seen["runtime_context.py"] == 2
'''
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                   "PYTHONPATH": str(RL_SOURCE), "TEST_SOURCE_ROOT": str(source_root)}
            proc = subprocess.run([sys.executable, "-c", code], env=env,
                                  capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_source_snapshot_rejects_symlinked_ancestor(self):
        with tempfile.TemporaryDirectory(prefix="rl-common-source-alias-") as td:
            base = Path(td)
            real = base / "real"
            shutil.copytree(COMMON_SOURCE / "yuformer_posttrain_control",
                            real / "src" / "yuformer_posttrain_control",
                            ignore=shutil.ignore_patterns("__pycache__"))
            alias = base / "alias"
            alias.symlink_to(real, target_is_directory=True)
            code = (
                "from yuformer_rl_ext import rl_production_launcher as launcher\n"
                f"launcher._node_control_snapshot({str(alias / 'src')!r})\n"
            )
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                   "PYTHONPATH": str(RL_SOURCE)}
            proc = subprocess.run([sys.executable, "-c", code], env=env,
                                  capture_output=True, text=True, timeout=10)
            self.assertNotEqual(proc.returncode, 0)

    def test_registered_ticket_reaches_rl_context_in_rank_descendant(self):
        with tempfile.TemporaryDirectory(prefix="rl-common-node-positive-") as td:
            root = Path(td)
            output = root / "rl-run-root"
            reservation = _reservation(root / "shared-node", output)
            reservation.acquire()
            ticket = make_stage_ticket(reservation, expires_at_epoch=int(time.time()) + 120)
            rank_code = (
                "from yuformer_rl_ext.rl_production_launcher import _require_common_node_context\n"
                "import os\n"
                "_r,_i,c=_require_common_node_context(os.environ['EXPECTED_OUT'])\n"
                "c.assert_current()\n"
                "print('rl-rank-node-fence-ok')\n"
            )
            stage_code = (
                "from yuformer_rl_ext.rl_production_launcher import _require_common_node_context\n"
                "import os,subprocess,sys\n"
                "_r,_i,c=_require_common_node_context(os.environ['EXPECTED_OUT'])\n"
                "c.assert_current()\n"
                "p=subprocess.run([sys.executable,'-c',os.environ['RANK_CODE']],"
                "capture_output=True,text=True,timeout=5)\n"
                "print(p.stdout.strip())\n"
                "raise SystemExit(p.returncode)\n"
            )
            env = _registered_env(ticket)
            env.update(EXPECTED_OUT=str(output), RANK_CODE=rank_code)
            proc = None
            try:
                proc = spawn_registered_stage(
                    reservation, [sys.executable, "-c", stage_code], env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                stdout, stderr = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 0, stderr)
                self.assertIn("rl-rank-node-fence-ok", stdout)
                _finish(reservation)
            finally:
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=2)
                if not reservation._closed:
                    _finish(reservation)

    def test_registered_rank_runs_actual_worker_main_with_fake_typed_factory(self):
        with tempfile.TemporaryDirectory(prefix="rl-worker-main-node-positive-") as td:
            root = Path(td)
            run_root = root / "rl-run-root"
            reservation = _reservation(root / "shared-node", run_root)
            reservation.acquire()
            ticket = make_stage_ticket(reservation, expires_at_epoch=int(time.time()) + 120)
            spec = _gpu_spec(run_root, factory_kwargs={
                "model_config_path": str(root / "synthetic-model.yaml"),
                "context_handoff_sha256": HANDOFF,
                "selected_gpu_indices": [0],
            })
            spec_path = root / "launch-spec.json"
            spec_path.write_bytes(spec.serialized())
            event_path = root / "worker-events.txt"
            worker_code = r'''import os, sys, types
from pathlib import Path
from types import SimpleNamespace
from yuformer_rl_ext import rl_production_launcher as launcher
spec_path = sys.argv[1]
spec = launcher.LaunchSpec.parse(launcher._read_bounded(Path(spec_path), launcher._MAX_SPEC_BYTES))
manifest = SimpleNamespace(sha256=spec.origin_manifest_sha256,
    origin_kind="fresh_initialization", parent_proof=None, training_seed=7,
    config_factory_selector=spec.config_factory_selector,
    config_factory_identity_sha256=spec.config_factory_identity_sha256)
origin = object()
events = Path(os.environ["RL_NODE_EVENTS"])
def mark(value):
    with events.open("a", encoding="utf-8") as stream: stream.write(value + "\n")
class Trainer:
    def __init__(self): self._rl_terminal = False
    def train_step(self, iterator): mark("step"); return "updated"
    def close(self): mark("close")
class Config:
    window_source_identity = "d" * 64
    debug = SimpleNamespace(seed=7)
    def build(self): mark("build"); return Trainer()
def factory(**kwargs): mark("factory"); return Config()
launcher._factory_identity = lambda *_args: spec.config_factory_identity_sha256
launcher._resolve_factory = lambda *_args: factory
launcher.OriginManifest.parse = staticmethod(lambda _raw: manifest)
launcher._issue = lambda _manifest: origin
launcher.validate_origin_for_recipe = lambda *_args, **_kwargs: origin
launcher._validate_built_config = lambda *_args, **_kwargs: None
launcher.stable_config_sha256 = lambda _config: spec.expected_config_sha256
class RankAgreement:
    def __init__(self, *_args, **_kwargs): pass
    def agree(self, _sha): mark("rank-agreed")
launcher.RankAgreement = RankAgreement
real_read = launcher._read_bounded
def read_bounded(path, limit):
    if Path(path).name == "rl-origin-manifest.json": return b"synthetic-origin-manifest"
    return real_read(path, limit)
launcher._read_bounded = read_bounded
canary = types.ModuleType("yuformer_rl_ext.rl_gpu_tiny_canary")
def run_fake_canary(**kw):
    trainer = kw["trainer"]
    assert trainer._posttrain_node_fence_installed is True
    mark("fence-installed")
    trainer.train_step("synthetic")
canary.run_full_trainer_one_update = run_fake_canary
sys.modules[canary.__name__] = canary
launcher.worker_main(spec_path)
'''
            stage_code = (
                "import os,subprocess,sys\n"
                "p=subprocess.run([sys.executable,'-c',os.environ['RL_WORKER_CODE'],"
                "os.environ['RL_SPEC_PATH']],capture_output=True,text=True,timeout=20,start_new_session=True)\n"
                "print(p.stdout)\n"
                "print(p.stderr,file=sys.stderr)\n"
                "raise SystemExit(p.returncode)\n"
            )
            env = _registered_env(ticket)
            env.update(RL_NODE_EVENTS=str(event_path), RL_SPEC_PATH=str(spec_path),
                       RL_WORKER_CODE=worker_code, RANK="0", WORLD_SIZE="1",
                       LOCAL_RANK="0")
            empty_path = root / "empty-bin"
            empty_path.mkdir()
            env["PATH"] = str(empty_path)
            proc = None
            try:
                proc = spawn_registered_stage(
                    reservation, [sys.executable, "-c", stage_code], env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                stdout, stderr = proc.communicate(timeout=30)
                self.assertEqual(proc.returncode, 0, stderr)
                self.assertEqual(event_path.read_text().splitlines(),
                                 ["factory", "rank-agreed", "build", "fence-installed", "step", "close"])
            finally:
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=2)
                if not reservation._closed:
                    _finish(reservation)

    def test_direct_gpu_worker_without_ticket_fails_before_factory(self):
        with tempfile.TemporaryDirectory(prefix="rl-worker-node-missing-") as td:
            root = Path(td)
            spec_path = root / "launch-spec.json"
            spec_path.write_bytes(_gpu_spec(root / "run").serialized())
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONPATH": os.pathsep.join((str(RL_SOURCE), str(COMMON_SOURCE))),
                "YUFORMER_POSTTRAIN_CONTROL_SRC": str(COMMON_SOURCE),
                "RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0",
            }
            code = (
                "from yuformer_rl_ext.rl_production_launcher import worker_main\n"
                f"worker_main({str(spec_path)!r})\n"
            )
            proc = subprocess.run([sys.executable, "-c", code], env=env,
                                  capture_output=True, text=True, timeout=10)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("E_NODE_CONTEXT_MISSING", proc.stderr)

    def test_registered_but_stale_token_rejects_worker_before_factory(self):
        with tempfile.TemporaryDirectory(prefix="rl-worker-node-stale-") as td:
            root = Path(td)
            output = root / "context-output"
            reservation = _reservation(root / "shared-node", output)
            reservation.acquire()
            ticket = make_stage_ticket(reservation, expires_at_epoch=int(time.time()) + 120)
            stale = dict(ticket, lease_token="0" * 32)
            spec_path = root / "launch-spec.json"
            spec_path.write_bytes(_gpu_spec(output).serialized())
            env = _registered_env(stale)
            env.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
            code = (
                "from yuformer_rl_ext.rl_production_launcher import worker_main\n"
                f"worker_main({str(spec_path)!r})\n"
            )
            proc = None
            try:
                proc = spawn_registered_stage(
                    reservation, [sys.executable, "-c", code], env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                stdout, stderr = proc.communicate(timeout=10)
                self.assertNotEqual(proc.returncode, 0, stdout)
                self.assertIn("E_WORKER_WITNESS_BINDING", stderr)
                _finish(reservation)
            finally:
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=2)
                if not reservation._closed:
                    _finish(reservation)

    def test_rl_step_poison_survives_context_recovery_and_blocks_state_save(self):
        class Context:
            active = True
            def assert_current(self):
                if not self.active:
                    raise NodeFenceError("E_SYNTHETIC_NODE_LEASE_LOST")

        class Trainer:
            def __init__(self):
                self._rl_terminal = False
                self.calls = 0
            def train_step(self, data_iterator):
                self.calls += 1
                return data_iterator
            def state_dict(self):
                if self._rl_terminal:
                    raise RuntimeError("terminal RL trainer cannot be checkpointed")
                return {"ok": True}

        from yuformer_posttrain_control.runtime_context import install_train_step_fence
        context = Context()
        trainer = Trainer()
        install_train_step_fence(trainer, context, terminal_attribute="_rl_terminal")
        self.assertEqual(trainer.train_step("first"), "first")
        context.active = False
        with self.assertRaises(NodeFenceError):
            trainer.train_step("fails-after-step")
        self.assertTrue(trainer._rl_terminal)
        before = trainer.calls
        context.active = True
        with self.assertRaisesRegex(NodeFenceError, "E_STEP_FENCE_POISONED"):
            trainer.train_step("must-not-run")
        self.assertEqual(trainer.calls, before)
        with self.assertRaisesRegex(RuntimeError, "cannot be checkpointed"):
            trainer.state_dict()

    def test_shared_root_serializes_distinct_output_directories(self):
        with tempfile.TemporaryDirectory(prefix="rl-common-node-exclusive-") as td:
            root = Path(td)
            first = _reservation(root / "shared-node", root / "out-a")
            second = _reservation(root / "shared-node", root / "out-b", "c" * 32)
            first.acquire()
            try:
                with self.assertRaises(ReservationError):
                    second.acquire()
                _finish(first)
                second.acquire()
                _finish(second)
            finally:
                if not first._closed:
                    _finish(first)
                if not second._closed:
                    _finish(second)


if __name__ == "__main__":
    unittest.main()

"""Read-only H0 machine handoff checks for a fresh tiny GPU diagnostic."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from typing import Any

REPO = Path(os.environ.get("YUFORMER_ROOT", Path(__file__).resolve().parents[4])).resolve()
MAX_JSON = 2 * 1024 * 1024


class HandoffError(ValueError):
    pass


def _file_identity(value: os.stat_result) -> tuple[int, ...]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns,
            value.st_ctime_ns, value.st_mode, value.st_nlink)


def _read_regular(path: str, *, cap: int = MAX_JSON) -> bytes:
    if not isinstance(path, str) or not os.path.isabs(path):
        raise HandoffError("handoff evidence path must be absolute")
    before = os.lstat(path)
    if (not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode)
            or before.st_nlink != 1 or before.st_size > cap):
        raise HandoffError("handoff evidence must be a bounded regular non-symlink file")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
    try:
        opened = os.fstat(fd)
        identity = _file_identity(opened)
        if identity != _file_identity(before):
            raise HandoffError("handoff file changed before open")
        chunks = []
        remaining = opened.st_size
        while remaining:
            block = os.read(fd, min(65536, remaining))
            if not block:
                raise HandoffError("handoff file ended before its declared extent")
            chunks.append(block)
            remaining -= len(block)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    after_path = os.lstat(path)
    if (_file_identity(after) != identity or _file_identity(after_path) != identity):
        raise HandoffError("handoff file changed during bounded read")
    return b"".join(chunks)


def _json_object(raw: bytes) -> dict[str, Any]:
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise HandoffError("duplicate JSON key in handoff")
            out[key] = value
        return out
    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise HandoffError("nonfinite JSON number")
        return value
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(HandoffError("nonfinite JSON number")),
            parse_float=finite_float)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HandoffError("invalid handoff JSON") from exc
    if not isinstance(value, dict):
        raise HandoffError("handoff JSON root must be an object")
    return value


def validate_controller_exit_observation(*, pid: int, start_ticks: int,
        exit_code: int, observed_start_ticks: int | None) -> None:
    """Require supervisor exit-zero evidence and prove the captured PID is gone."""
    if (type(pid) is not int or pid <= 0 or type(start_ticks) is not int or start_ticks <= 0
            or type(exit_code) is not int or exit_code != 0):
        raise HandoffError("controller supervisor evidence is incomplete or nonzero")
    if observed_start_ticks == start_ticks:
        raise HandoffError("the context controller process identity is still alive")
    if observed_start_ticks is not None and (type(observed_start_ticks) is not int
            or observed_start_ticks <= 0):
        raise HandoffError("observed controller process identity is malformed")


def _proc_start_ticks(pid: int) -> int | None:
    """Read only this PID's bounded Linux proc stat identity; None means absent."""
    path = f"/proc/{pid}/stat"
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
                     | getattr(os, "O_NOFOLLOW", 0))
    except (FileNotFoundError, ProcessLookupError):
        return None
    try:
        chunks = []
        total = 0
        limit = 4096
        while total < limit:
            block = os.read(fd, min(512, limit - total))
            if not block:
                break
            chunks.append(block)
            total += len(block)
        if total == limit:
            raise HandoffError("proc stat identity exceeds its fixed read bound")
    finally:
        os.close(fd)
    try:
        raw = b"".join(chunks).decode("ascii")
        tail = raw[raw.rfind(")") + 2:].split()
        return int(tail[19])  # Linux field 22: starttime.
    except (UnicodeDecodeError, ValueError, IndexError) as exc:
        raise HandoffError("cannot parse the observed controller process identity") from exc


@contextmanager
def acquired_run_lease(lease_factory, output: str):
    """Use the existing RunLease with age-based takeover disabled."""
    lease = lease_factory(output, "gpu-tiny-diagnostic",
        heartbeat_seconds=30.0, stale_seconds=float("inf"))
    lease.acquire()
    try:
        lease.assert_owner()
        yield lease
    finally:
        lease.release()


def _sha(value: Any, name: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise HandoffError(f"{name} must be lowercase SHA-256")
    return value


def _admission(path: str, expected_sha: str, verify_admission) -> tuple[dict[str, Any], str]:
    raw = _read_regular(path)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != _sha(expected_sha, "admission_sha256"):
        raise HandoffError("stage admission differs from its recorded SHA")
    # Keep the existing validator's path API, but give it a private immutable
    # snapshot of the exact bytes whose stage-recorded SHA was checked.
    with tempfile.TemporaryDirectory(prefix="gpu-h0-admission-") as temp:
        candidate = Path(temp) / "admission.json"
        fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            view = memoryview(raw)
            while view:
                n = os.write(fd, view)
                view = view[n:]
            os.fsync(fd)
        finally:
            os.close(fd)
        report = verify_admission(str(candidate))
    if not isinstance(report, dict):
        raise HandoffError("public stage admission verifier returned no report")
    return report, digest


def _verify_idle_and_resource_policy(repo_root: Path, world_size: int) -> tuple[int, ...]:
    """Use the source-defined GPU policy and its exact non-mutating idle rules."""
    import sys
    scripts = str(repo_root / "pretrain/scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from gpu_resource_policy import resource_policy

    health = repo_root / "data/health"
    policy = resource_policy(health)  # checks ACTIVE roster against live nvidia-smi
    if set(policy["allowed_gpu_indices"]) != set(range(8)):
        raise HandoffError("frozen context handoff requires its eight-GPU resource roster")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid",
        "--format=csv,noheader,nounits"], capture_output=True, text=True,
        timeout=30, check=True)
    inventory = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
        "--format=csv,noheader,nounits"], capture_output=True, text=True,
        timeout=30, check=True)
    rows = [tuple(int(v.strip()) for v in line.split(","))
            for line in inventory.stdout.splitlines() if line.strip()]
    if (apps.stdout.strip() or {row[0] for row in rows} != set(range(8))
            or any(memory > 1024 for _, memory in rows)):
        raise HandoffError("all eight GPUs must be idle under the existing context policy")
    return tuple(range(world_size))


def verify_handoff(plan: dict[str, Any]) -> tuple[str, tuple[int, ...], str]:
    """Revalidate context state/admissions and fresh idle resources before launch."""
    required = {"schema", "scope", "run_root", "context_config_path",
        "context_config_sha256", "context_state_path", "context_controller_exit_code",
        "context_controller_pid", "context_controller_start_ticks",
        "world_size", "training_seed", "timeout_seconds"}
    if set(plan) != required or plan.get("schema") != "gpu_qualification_plan_v3":
        raise HandoffError("plan fields or schema are not the exact v2 allowlist")
    if plan["scope"] != "tiny_fresh" or type(plan["world_size"]) is not int or plan["world_size"] not in (1, 2, 8):
        raise HandoffError("this entry supports only fresh tiny 1/2/8-rank diagnostics")
    if type(plan["training_seed"]) is not int or plan["training_seed"] < 0:
        raise HandoffError("fresh origin requires a nonnegative seed")
    if type(plan["timeout_seconds"]) is not int or not 1 <= plan["timeout_seconds"] <= 1800:
        raise HandoffError("diagnostic timeout is outside the strict bound")
    if type(plan["context_controller_exit_code"]) is not int or plan["context_controller_exit_code"] != 0:
        raise HandoffError("context controller must have exited normally with status zero")
    if type(plan["context_controller_pid"]) is not int or plan["context_controller_pid"] <= 0:
        raise HandoffError("context controller PID must be observed by the supervising launcher")
    if (type(plan["context_controller_start_ticks"]) is not int
            or plan["context_controller_start_ticks"] <= 0):
        raise HandoffError("context controller start ticks must be observed by its supervisor")
    validate_controller_exit_observation(
        pid=plan["context_controller_pid"],
        start_ticks=plan["context_controller_start_ticks"],
        exit_code=plan["context_controller_exit_code"],
        observed_start_ticks=_proc_start_ticks(plan["context_controller_pid"]))
    run_root = Path(plan["run_root"])
    if not run_root.is_absolute() or os.path.normpath(str(run_root)) != str(run_root):
        raise HandoffError("run root must be absolute and normalized")
    config_path = plan["context_config_path"]
    expected_config_sha = _sha(plan["context_config_sha256"], "context_config_sha256")
    config_raw = _read_regular(config_path)
    if hashlib.sha256(config_raw).hexdigest() != expected_config_sha:
        raise HandoffError("frozen context config SHA differs from the handoff plan")
    context_config = _json_object(config_raw)
    if Path(context_config.get("health", "")).resolve() != Path(plan["context_state_path"]).resolve():
        raise HandoffError("context state path is not the frozen config's health output")
    if Path(context_config.get("root", "")).resolve() != REPO:
        raise HandoffError("context repo root differs from this source-pinned candidate")
    output = context_config.get("output")
    if (not isinstance(output, str) or not Path(output).is_absolute()
            or os.path.normpath(output) != output):
        raise HandoffError("context output must be absolute and normalized for lease ownership")
    if run_root.parent != Path(output) or run_root == Path(output):
        raise HandoffError("diagnostic run root must be a direct child of the leased context output")

    import sys
    eval_src = str(REPO / "eval/src")
    if eval_src not in sys.path:
        sys.path.insert(0, eval_src)
    from yuformer_eval.context_pipeline import ContextPipeline, formal_completion_state
    from yuformer_eval.stage_admission import verify_admission

    pipeline = ContextPipeline(config_path)
    if pipeline.config_sha != expected_config_sha:
        raise HandoffError("existing ContextPipeline config binding differs")
    pipeline.guard()  # existing frozen config/source-input closure check; no run()/publish()
    if formal_completion_state(context_config["formal_run"]) != "ACTUAL_4K_PROCESS_COMPLETED_REQUIRES_RESULT_AND_NATIVE_AUDIT":
        raise HandoffError("actual 4K run is still waiting or lacks matching successful terminal evidence")

    state_raw = _read_regular(plan["context_state_path"])
    state = _json_object(state_raw)
    if (state.get("scope") != "ACTUAL_4K_WSD_PLUS_16K_PLUS_64K_WITH_REAL_CAPABILITY_GATES"
            or state.get("status") != "PASS_COMPLETE_4K_WSD_16K_64K_TRAINING_AND_ACTUAL_CAPABILITY_GATES"
            or Path(state.get("config_file", "")).resolve() != Path(config_path).resolve()
            or state.get("config_sha256") != expected_config_sha
            or state.get("pid") != plan["context_controller_pid"]):
        raise HandoffError("context state does not bind to the completed frozen chain config")
    stages = state.get("stages")
    if not isinstance(stages, dict):
        raise HandoffError("context state has no authoritative stage records")
    verified = {}
    stage_hashes = []
    for seq in (16384, 65536):
        row = stages.get(str(seq))
        if (not isinstance(row, dict)
                or row.get("status") != "PASS_TRAINED_AND_ACTUAL_LONG_SHORT_CAPABILITY"):
            raise HandoffError(f"{seq} stage is not in the authoritative completed state")
        audit = row.get("complete_checkpoint_audit")
        if (not isinstance(audit, dict)
                or audit.get("status") != "PASS_ACTUAL_COMPLETE_PRODUCTION_CHECKPOINT_FINAL_VALIDATION_AND_NATIVE_COUNTERS"
                or audit.get("seq_len") != seq):
            raise HandoffError(f"{seq} stage complete-checkpoint audit is absent or mismatched")
        admission_path = row.get("admission")
        if not isinstance(admission_path, str):
            raise HandoffError(f"{seq} stage admission path is absent")
        report, admission_sha = _admission(admission_path, row.get("admission_sha256"), verify_admission)
        if (report.get("status") != "PASS_STAGE_LONG_AND_SHORT_EVALUATION"
                or report.get("scope") != "PRODUCTION" or report.get("seq_len") != seq
                or report.get("checkpoint_handoff_sha256") != audit.get("checkpoint_handoff_sha256")
                or report.get("run_identity_sha256") != audit.get("run_identity_sha256")):
            raise HandoffError(f"{seq} existing capability verifier result differs from stage audit")
        verified[seq] = report
        stage_hashes.append(admission_sha)
    if verified[65536].get("baseline_checkpoint_handoff_sha256") != verified[16384].get("checkpoint_handoff_sha256"):
        raise HandoffError("64K baseline handoff does not continue from the admitted 16K checkpoint")

    # The context pipeline's wait_idle() writes state while waiting, so do not
    # instantiate that mutating wait path here. Mirror its source-defined,
    # read-only GPU inventory conditions and recheck immediately before launch.
    devices = _verify_idle_and_resource_policy(REPO, plan["world_size"])
    state_after = _json_object(_read_regular(plan["context_state_path"]))
    if (state_after.get("status") != state.get("status")
            or state_after.get("config_sha256") != expected_config_sha
            or state_after.get("stages") != state.get("stages")):
        raise HandoffError("context handoff changed during final resource check")
    handoff = hashlib.sha256((expected_config_sha + "\n" +
        hashlib.sha256(state_raw).hexdigest() + "\n" + "\n".join(stage_hashes)).encode()).hexdigest()
    return handoff, devices, output

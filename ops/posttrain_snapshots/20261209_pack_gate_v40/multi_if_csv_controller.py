"""Guarded one-pass CSV stage using an already passed code-only preflight."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time


ROOT = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer")
STAGE = Path("/opt/yuformer-build/multi_if_grader_static_profile_v3")
PLAN = STAGE / "plan.json"
PROFILE = STAGE / "profile.py"
TESTS = STAGE / "test_profile.py"
WORKER = STAGE / "csv_worker.py"
CODE_PREFLIGHT = STAGE / "code_preflight.json"
CODE_PREFLIGHT_STATUS = STAGE / "code_preflight_status.json"
STATUS = STAGE / "csv_controller_status.json"
TEST_LOG = STAGE / "csv_synthetic_tests.log"
WORKER_LOG = STAGE / "csv_worker.log"
RESULT = STAGE / "csv_controller_result.json"
OUTPUT = STAGE / "output/static_argument_profile.json"
PYTHON = Path("/opt/yuformer-cpu-tests/bin/python")
GUARD_PATH = ROOT / "sft/scripts/orchestrate_posttrain_cpu_pipeline.py"
CONFIG_PATH = ROOT / "sft/configs/posttrain_cpu_pipeline_v2.json"
CSV_PATH = ROOT / "data/raw/posttrain_eval_research_20261209/multi_if/dataset/0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa/multiIF_20241018.csv"
RAW_FLOOR = 17 << 30
EFFECTIVE_FLOOR = 32 << 30
TREE_RSS_LIMIT = 128 << 20
TIMEOUT = 1800

EXPECTED_SMALL_PINS = {
    "sft/scripts/orchestrate_posttrain_cpu_pipeline.py": "a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499",
    "sft/configs/posttrain_cpu_pipeline_v2.json": "93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232",
    "data/raw/posttrain_eval_research_20261209/multi_if/acquisition-receipt-v1.json": "30ec8e42b280eb3ca0c8ca5b0564791f4026598e2d1c3d110129e832f6decc6a",
    "data/raw/posttrain_eval_research_20261209/multi_if/schema-audit-v3.json": "8242016393aa59e0d6f5170bc6e654aeec04a0081945b8dcf13b8d8a15a0c004",
    "data/raw/posttrain_eval_research_20261209/multi_if/language-cohort-profile-v1.json": "894bc9eacb2d866926379edf2384c37e26ba7417faa71795c53bf6f7136e3fd9",
}


def sha256_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            digest.update(chunk)
    return total, digest.hexdigest()


def stat_identity(path: Path) -> dict[str, int]:
    value = path.stat()
    return {key: int(getattr(value, key)) for key in
            ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    payload = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with temp.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def proc(pid: int) -> dict:
    fields = Path("/proc", str(pid), "stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": pid, "state": fields[0], "process_start_ticks": int(fields[19]),
            "rss_bytes": int(fields[21]) * os.sysconf("SC_PAGE_SIZE")}


def tree(pid: int) -> list[dict]:
    try:
        result = [proc(pid)]
        children = Path("/proc", str(pid), "task", str(pid), "children").read_text().split()
    except (FileNotFoundError, ProcessLookupError):
        return []
    for child in children:
        result.extend(tree(int(child)))
    return result


def memory_admission() -> dict:
    spec = importlib.util.spec_from_file_location("multi_if_csv_guard", GUARD_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("E_GUARD_IMPORT")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return module.headroom(config)


def admitted(value: dict) -> bool:
    return (value.get("admitted") is True
            and value.get("raw_headroom_bytes", 0) >= RAW_FLOOR
            and value.get("effective_headroom_bytes", 0) >= EFFECTIVE_FLOOR)


def check_guard(status: dict, phase: str) -> bool:
    value = memory_admission()
    status["last_memory_admission"] = value
    status["guard_phase"] = phase
    if not admitted(value):
        status["status"] = "WAIT_ORIGINAL_RESOURCE_GUARD_" + phase
        status["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        atomic_json(STATUS, status)
        return False
    return True


def collect_pins() -> dict[str, str]:
    pins = {}
    for relative, expected in EXPECTED_SMALL_PINS.items():
        _, actual = sha256_file(ROOT / relative)
        if actual != expected:
            raise RuntimeError("E_PIN_" + Path(relative).name)
        pins[relative] = actual
    for path in (PLAN, PROFILE, TESTS, WORKER, CODE_PREFLIGHT, CODE_PREFLIGHT_STATUS,
                 Path(__file__).resolve()):
        _, actual = sha256_file(path)
        pins[str(path)] = actual
    preflight = json.loads(CODE_PREFLIGHT.read_text(encoding="utf-8"))
    preflight_status = json.loads(CODE_PREFLIGHT_STATUS.read_text(encoding="utf-8"))
    if (preflight.get("status") != "PASS_STATIC_AST_PREFLIGHT_ONLY_NO_CSV_READ"
            or preflight_status.get("status") != preflight.get("status")
            or preflight_status.get("preflight_checks", {}).get("csv_opened_or_read") is not False
            or preflight.get("source", {}).get("sha256") != "61a56d4510a0b8cbacc511d50d4707d20ff72e521d02e29a2898dec69a5507b2"):
        raise RuntimeError("E_CODE_PREFLIGHT_INVALID")
    if CSV_PATH.stat().st_size != 7_402_992:
        raise RuntimeError("E_CSV_SIZE_PRELAUNCH")
    pins["csv_stat_size_only"] = str(CSV_PATH.stat().st_size)
    return pins


def run_child(name: str, command: list[str], log: Path, status: dict, env: dict) -> dict:
    start = time.monotonic()
    seen: dict[tuple[int, int], dict] = {}
    stage = {"status": "RUNNING", "command": command, "log": str(log),
             "tree_rss_limit_bytes": TREE_RSS_LIMIT}
    status["stages"][name] = stage
    with log.open("x", encoding="utf-8") as sink:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=sink,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        stage["child"] = proc(child.pid)
        while child.poll() is None:
            nodes = tree(child.pid)
            for node in nodes:
                seen[(node["pid"], node["process_start_ticks"])] = node
            rss = sum(node["rss_bytes"] for node in nodes)
            stage["sampled_tree_rss_bytes"] = rss
            stage["sampled_tree_rss_max_bytes"] = max(stage.get("sampled_tree_rss_max_bytes", 0), rss)
            stage["elapsed_seconds"] = time.monotonic() - start
            stage["observed_child_identities"] = [
                {"pid": pid, "process_start_ticks": ticks} for pid, ticks in seen]
            if rss > TREE_RSS_LIMIT or stage["elapsed_seconds"] > TIMEOUT:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
                raise RuntimeError("E_CHILD_RESOURCE_LIMIT_" + name)
            atomic_json(STATUS, status)
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
    log_bytes, log_sha = sha256_file(log)
    lingering = []
    for pid, ticks in seen:
        try:
            current = proc(pid)
        except FileNotFoundError:
            continue
        if current["process_start_ticks"] == ticks and current["state"] not in {"Z", "X"}:
            lingering.append(current)
    stage.update(returncode=child.returncode, elapsed_seconds=time.monotonic() - start,
                 log_bytes=log_bytes, log_sha256=log_sha, lingering_owned_descendants=lingering,
                 status="PASS_ACTUAL_CHILD_EXIT0" if child.returncode == 0 else "FAIL_ACTUAL_CHILD_EXIT_NONZERO")
    atomic_json(STATUS, status)
    if lingering:
        raise RuntimeError("E_CHILD_DESCENDANT_REMAINS_" + name)
    if child.returncode != 0:
        raise RuntimeError("E_CHILD_EXIT_NONZERO_" + name)
    return stage


def main() -> int:
    if any(path.exists() for path in (STATUS, TEST_LOG, WORKER_LOG, RESULT, OUTPUT)):
        raise SystemExit("E_OUTPUT_EXISTS_NO_RETRY")
    if os.getpriority(os.PRIO_PROCESS, 0) < 15:
        os.nice(15 - os.getpriority(os.PRIO_PROCESS, 0))
    pins = collect_pins()
    status = {"schema_version": 1, "status": "PREPARING_FINAL_CSV_PROFILE_PASS",
              "started_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
              "source_pins": pins, "stages": {},
              "scope": "One remaining authorized CSV pass after passed static code preflight; evaluation-reference profiling only, no grader execution, V5/heldout, or training.",
              "previous_full_csv_passes_failed_before_row_profile": 2,
              "cumulative_csv_bytes_after_this_pass": 22_208_976,
              "cumulative_grader_source_bytes": 267_150}
    atomic_json(STATUS, status)
    if not check_guard(status, "SYNTHETIC_CONTROLS"):
        status["controller_returncode"] = 75
        atomic_json(STATUS, status)
        return 75
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(STAGE)}
    try:
        tests = run_child("SYNTHETIC_STATIC_PROFILE_TESTS",
                          [str(PYTHON), str(TESTS)], TEST_LOG, status, env)
        test_text = TEST_LOG.read_text(encoding="utf-8")
        if "Ran 3 tests" not in test_text or "OK" not in test_text:
            raise RuntimeError("E_SYNTHETIC_TEST_SUMMARY")
        status["synthetic_tests_passed"] = True
        if not check_guard(status, "FINAL_CSV_ONE_PASS"):
            status["controller_returncode"] = 75
            atomic_json(STATUS, status)
            return 75
        worker_stage = run_child("ONE_PASS_PINNED_CSV_STATIC_PROFILE",
                                 [str(PYTHON), str(WORKER)], WORKER_LOG, status, env)
        final = json.loads(WORKER_LOG.read_text(encoding="utf-8").splitlines()[-1])
        if (final.get("status") != "COMPLETE_STATIC_GRADER_ARGUMENT_PROFILE_NOT_RUNTIME_PARITY"
                or final.get("rows") != 4501 or final.get("csv_bytes_read") != 7_402_992
                or final.get("csv_sha256") != "6c588af031fe67b17c535b9ba0ccc14a1b9d77b4faf88c294f83aaa5a3000018"):
            raise RuntimeError("E_CSV_WORKER_RESULT")
        output_bytes, output_sha = sha256_file(OUTPUT)
        if output_bytes != final.get("output_bytes") or output_sha != final.get("output_sha256"):
            raise RuntimeError("E_OUTPUT_HASH")
        status.update(status="PASS_SYNTHETIC_AND_FINAL_CSV_STATIC_PROFILE",
                      checked_at=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                      csv_bytes_read=7_402_992, cumulative_csv_bytes=22_208_976,
                      cumulative_grader_source_bytes=267_150, worker_result=final,
                      output={"path": str(OUTPUT), "bytes": output_bytes, "sha256": output_sha},
                      stages={"SYNTHETIC_STATIC_PROFILE_TESTS": tests,
                              "ONE_PASS_PINNED_CSV_STATIC_PROFILE": worker_stage})
        status["controller_returncode"] = 0
        atomic_json(STATUS, status)
        result = {"status": status["status"], "controller_status_path": str(STATUS),
                  "controller_status_sha256": sha256_file(STATUS)[1], "output": status["output"],
                  "worker_result": final, "source_pins": pins,
                  "synthetic_log_sha256": tests["log_sha256"], "worker_log_sha256": worker_stage["log_sha256"]}
        atomic_json(RESULT, result)
        return 0
    except Exception as exc:
        status.update(status="FAIL_PRESERVE_ARTIFACTS_NO_RETRY", failure_code=str(exc),
                      updated_at=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                      controller_returncode=1)
        atomic_json(STATUS, status)
        raise


if __name__ == "__main__":
    raise SystemExit(main())

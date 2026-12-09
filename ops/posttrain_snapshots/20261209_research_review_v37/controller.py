"""Guarded one-shot controller for UltraIF serialized output size diagnosis."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer")
STAGE = Path("/opt/yuformer-build/ultraif_output_budget_diagnostic_v37_1")
WORKER = STAGE / "worker.py"
LOG = Path("/opt/yuformer-build/ultraif_output_budget_v37_1.log")
RESULT = Path("/opt/yuformer-build/ultraif_output_budget_v37_1_result.json")
STATUS = STAGE / "controller_status.json"
PYTHON = Path("/opt/yuformer-cpu-tests/bin/python")
MIN_RAW_HEADROOM = 17 << 30
MIN_EFFECTIVE_HEADROOM = 32 << 30
TREE_RSS_LIMIT = 128 << 20
TIMEOUT_SECONDS = 3600
EXPECTED = {
    "sft/src/yuformer_sft/ultraif_research.py": "282d701d3f93d5db16e2d8a88428f7df8fd734f7a635867ab3c59dd3a724e501",
    "sft/src/yuformer_sft/data_contract.py": "ccf17cb82924b1e9114b8305c58b020c3e986d260dbd4778bff91283b7174ca8",
    "sft/src/yuformer_sft/publication.py": "78fd3417797078b17127b0164bf6f97ec601a2a989b12843831e76ee303c0052",
    "sft/scripts/orchestrate_posttrain_cpu_pipeline.py": "a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499",
    "sft/configs/posttrain_cpu_pipeline_v2.json": "93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232",
    "data/raw/posttrain_research_20261209/raw/ultraif_sft_175k/1c14ef537756de2a41ee75a61c34711719f18d74/UltraIF_llama31_8B_generated_sft_175k.jsonl.receipt.json": "f24f9940052de3a11d48dac989f335a1668bcae50b8308e874235842fb6e1b0a",
}


def sha256(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    with Path(path).open("rb") as handle:
        while chunk := handle.read(64 * 1024):
            total += len(chunk)
            digest.update(chunk)
    return total, digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    payload = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def process(pid: int) -> dict:
    fields = Path("/proc", str(pid), "stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": pid, "state": fields[0], "process_start_ticks": int(fields[19]),
            "rss_bytes": int(fields[21]) * os.sysconf("SC_PAGE_SIZE")}


def process_tree(pid: int) -> list[dict]:
    found = []
    try:
        found.append(process(pid))
        children = Path("/proc", str(pid), "task", str(pid), "children").read_text().split()
    except (FileNotFoundError, ProcessLookupError):
        return found
    for child_pid in children:
        found.extend(process_tree(int(child_pid)))
    return found


def collect_source_pins() -> dict[str, str]:
    actual = {}
    for relative, expected_sha in EXPECTED.items():
        _, value = sha256(ROOT / relative)
        if value != expected_sha:
            raise RuntimeError("E_SOURCE_PIN_" + Path(relative).name)
        actual[relative] = value
    for path in (WORKER, STAGE / "plan.json"):
        _, value = sha256(path)
        actual[str(path)] = value
    _, value = sha256(Path(__file__).resolve())
    actual[str(Path(__file__).resolve())] = value
    return actual


def memory_guard() -> dict:
    guard_path = ROOT / "sft/scripts/orchestrate_posttrain_cpu_pipeline.py"
    spec = importlib.util.spec_from_file_location("posttrain_memory_guard_v37", guard_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("E_MEMORY_GUARD_IMPORT")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((ROOT / "sft/configs/posttrain_cpu_pipeline_v2.json").read_text(encoding="utf-8"))
    return module.headroom(config)


def main() -> int:
    if STATUS.exists() or LOG.exists() or RESULT.exists():
        raise SystemExit("E_V37_OUTPUT_EXISTS_NO_RETRY")
    if os.getpriority(os.PRIO_PROCESS, 0) < 15:
        os.nice(15 - os.getpriority(os.PRIO_PROCESS, 0))
    source_pins = collect_source_pins()
    memory = memory_guard()
    status = {
        "schema_version": 1,
        "status": "WAIT_ORIGINAL_RESOURCE_GUARD" if not (
            memory.get("admitted") is True
            and memory.get("raw_headroom_bytes", 0) >= MIN_RAW_HEADROOM
            and memory.get("effective_headroom_bytes", 0) >= MIN_EFFECTIVE_HEADROOM
        ) else "RUNNING_ULTRAIF_OUTPUT_BUDGET_DIAGNOSTIC",
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "returncode": None,
        "memory_admission": memory,
        "required_raw_headroom_bytes": MIN_RAW_HEADROOM,
        "required_effective_headroom_bytes": MIN_EFFECTIVE_HEADROOM,
        "worker_tree_rss_limit_bytes": TREE_RSS_LIMIT,
        "source_pins": source_pins,
        "worker_command": [str(PYTHON), str(WORKER)],
        "scope": "One isolated read-only exact-byte full-stream diagnostic; no sample JSONL, GPU, model, training, source mutation, or retry.",
        "log": str(LOG),
        "result_json": str(RESULT),
    }
    atomic_json(STATUS, status)
    if status["status"] != "RUNNING_ULTRAIF_OUTPUT_BUDGET_DIAGNOSTIC":
        status["returncode"] = 75
        status["controller_returncode"] = 75
        status["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        atomic_json(STATUS, status)
        return 75

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
           "PYTHONPATH": str(ROOT / "sft/src")}
    started = time.monotonic()
    seen: dict[tuple[int, int], dict] = {}
    child = None
    try:
        with LOG.open("x", encoding="utf-8") as sink:
            child = subprocess.Popen([str(PYTHON), str(WORKER)], cwd=ROOT, env=env,
                                     stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
            status["child"] = process(child.pid)
            atomic_json(STATUS, status)
            while child.poll() is None:
                nodes = process_tree(child.pid)
                for node in nodes:
                    seen[(node["pid"], node["process_start_ticks"])] = node
                rss = sum(node["rss_bytes"] for node in nodes)
                status["sampled_tree_rss_bytes"] = rss
                status["sampled_tree_rss_max_bytes"] = max(status.get("sampled_tree_rss_max_bytes", 0), rss)
                status["observed_child_identities"] = [
                    {"pid": pid, "process_start_ticks": ticks} for pid, ticks in seen]
                status["elapsed_seconds"] = time.monotonic() - started
                if rss > TREE_RSS_LIMIT:
                    raise RuntimeError("E_WORKER_TREE_RSS_LIMIT")
                if status["elapsed_seconds"] > TIMEOUT_SECONDS:
                    raise RuntimeError("E_WORKER_TIMEOUT")
                atomic_json(STATUS, status)
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        log_bytes, log_sha = sha256(LOG)
        status.update(returncode=child.returncode, elapsed_seconds=time.monotonic() - started,
                      log_bytes=log_bytes, log_sha256=log_sha,
                      status="PASS_DIAGNOSTIC_CHILD_EXIT0" if child.returncode == 0 else "FAIL_DIAGNOSTIC_CHILD_EXIT_NONZERO")
        lingering = []
        for pid, ticks in seen:
            try:
                current = process(pid)
            except FileNotFoundError:
                continue
            if current["process_start_ticks"] == ticks and current["state"] not in {"Z", "X"}:
                lingering.append(current)
        status["lingering_owned_descendants"] = lingering
        if lingering:
            raise RuntimeError("E_WORKER_DESCENDANT_REMAINS")
        if child.returncode == 0:
            lines = LOG.read_text(encoding="utf-8").splitlines()
            if len(lines) != 1:
                raise RuntimeError("E_WORKER_OUTPUT_LINE_COUNT")
            result = json.loads(lines[0])
            if (result.get("status") != "PASS_ULTRAIF_V2_SERIALIZED_OUTPUT_BUDGET_DIAGNOSTIC_ONLY_NOT_WRITTEN"
                    or result.get("outputs_written") is not False
                    or result.get("source", {}).get("bytes_read") != 503_664_171
                    or result.get("source", {}).get("sha256") != "a79953464e7ccdb8f83ef9b603b87532142f6cbd20c61a4b555c4ce04fe5cc9d"
                    or result.get("counts", {}).get("source_rows_total") != (
                        result.get("counts", {}).get("review_rows", -1)
                        + result.get("counts", {}).get("quarantined_rows", -1))
                    or sum(result.get("counts", {}).get("quarantine_rows_by_reason", {}).values())
                        != result.get("counts", {}).get("quarantined_rows")
                    or result.get("serialized_total_bytes") != (
                        result.get("serialized_review", {}).get("bytes", -1)
                        + result.get("serialized_quarantine_ledger", {}).get("bytes", -1))
                    or result.get("margin_to_3gib_bytes", -1) < 0):
                raise RuntimeError("E_WORKER_RESULT_VALIDATION")
            atomic_json(RESULT, {**result, "controller_stage": {
                "returncode": child.returncode, "elapsed_seconds": status["elapsed_seconds"],
                "log_bytes": log_bytes, "log_sha256": log_sha,
                "sampled_tree_rss_max_bytes": status.get("sampled_tree_rss_max_bytes", 0),
                "observed_child_identities": status.get("observed_child_identities", [])},
                "controller_source_pins": source_pins})
        status["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        status["controller_returncode"] = 0 if child.returncode == 0 else 1
        atomic_json(STATUS, status)
        return 0 if child.returncode == 0 else 1
    except BaseException as error:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
        status.update(status="FAIL_DIAGNOSTIC_PRESERVE_LOG_NO_RETRY",
                      error_code="E_" + type(error).__name__,
                      returncode=child.returncode if child is not None else None,
                      controller_returncode=1,
                      elapsed_seconds=time.monotonic() - started,
                      updated_at=datetime.now(timezone.utc).isoformat(timespec="microseconds"))
        if LOG.exists():
            size, digest = sha256(LOG)
            status.update(log_bytes=size, log_sha256=digest)
        atomic_json(STATUS, status)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

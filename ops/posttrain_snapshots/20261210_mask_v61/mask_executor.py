"""Two-stage, source-pinned selected-mask audit controller and adapter worker.

Prepare-only candidate.  Root must place a one-use ticket and worker plan,
bind their exact paths/bytes/SHA values on the controller argv, and invoke it
in a fresh process.  This file contains no dataset paths or default authority.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import resource
import select
import stat
import subprocess
import sys
import time
import types


BUILD_ROOT = Path("/opt/yuformer-build")
GUARD_FILENAME = "selected_mask_guard_v8.py"
GUARD_SHA256 = "81537ae96b381a7e40de89725afe3e1bce807801667920c05810f9dd55b03274"
OBSERVER_RELATIVE = "reference/observer_reference_v46.py"
OBSERVER_SHA256 = "67b19c61f3b7d4e30b9610c0e2f3eebacaa31a2effee083c84cc9fe5dcb88fa4"
ADAPTER_SHA256 = "e588066e8b7cd27366186cd970af53d26af61c5b0dbefd75f2f0c83354e8ac9a"
AUDITOR_SHA256 = "94cb01cc61c80dd5cbd90e127796ecc66e9b3afbe205053fb844533c6cb30284"
HEADROOM_GUARD_RELATIVE = "sft/scripts/orchestrate_posttrain_cpu_pipeline.py"
HEADROOM_GUARD_SHA256 = "a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499"
HEADROOM_CONFIG_RELATIVE = "sft/configs/posttrain_cpu_pipeline_v2.json"
HEADROOM_CONFIG_SHA256 = "93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232"
ADAPTER_PYTHON = "/usr/bin/python3"
AUDITOR_PYTHON = "/opt/yuformer-cpu-tests/bin/python"
WORKER_PLAN_SHA_TOKEN = "__WORKER_PLAN_SHA256__"
WORKER_PLAN_BYTES_TOKEN = "__WORKER_PLAN_BYTES__"
MAX_META = 1 << 20
MAX_TOTAL_READ = 1536 << 20
MAX_WALL_SECONDS = 600
MAX_LOG_BYTES = 1 << 20
MAX_TOTAL_OUTPUT_BYTES = 4 << 20
MAX_STATUS_BYTES = 65536
MAX_STAGED_ARTIFACT_BYTES = MAX_TOTAL_OUTPUT_BYTES - MAX_LOG_BYTES - MAX_STATUS_BYTES
STAGE_AS = {"adapter": 128 << 20, "auditor": 512 << 20}
MIN_RAW_HEADROOM = 17 << 30
MIN_EFFECTIVE_HEADROOM = 32 << 30
MAX_INACTIVE_FILE_CREDIT = 16 << 30
MEMFD_PLAN_ENV = "YUFORMER_WORKER_PLAN_FD"
MEMFD_SELECTOR_ENV = "YUFORMER_SELECTOR_META_FD"
MEMFD_MANIFEST_ENV = "YUFORMER_MANIFEST_META_FD"


class ExecutorError(Exception):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _need(ok: bool, code: str) -> None:
    if not ok:
        raise ExecutorError(code)


def _is_int(value, low=0, high=None) -> bool:
    return type(value) is int and value >= low and (high is None or value <= high)


def _is_sha(value) -> bool:
    if type(value) is not str or len(value) != 64:
        return False
    return all(c in "0123456789abcdef" for c in value)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ExecutorError("E_JSON_DUPLICATE_KEY")
        result[key] = value
    return result


def _constant(_value):
    raise ExecutorError("E_JSON_NONFINITE")


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ExecutorError("E_JSON_NONFINITE")
    return parsed


def strict_object(raw: bytes) -> dict:
    _need(type(raw) is bytes, "E_JSON_INPUT_TYPE")
    try:
        obj = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_pairs,
                         parse_constant=_constant, parse_float=_finite_float)
    except ExecutorError:
        raise
    except (UnicodeError, ValueError, RecursionError, TypeError):
        raise ExecutorError("E_JSON_INVALID") from None
    _need(type(obj) is dict, "E_JSON_OBJECT_REQUIRED")
    return obj


def _json_bytes(value, cap: int) -> bytes:
    try:
        raw = (json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":")) + "\n").encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        raise ExecutorError("E_JSON_ENCODE") from None
    _need(len(raw) <= cap, "E_OUTPUT_BYTE_CAP")
    return raw


def _path_text(value: str) -> Path:
    _need(type(value) is str and value and len(value) <= 1024 and "\\" not in value
          and "\0" not in value, "E_PATH_TYPE")
    path = PurePosixPath(value)
    _need(path.is_absolute() and str(path) == value and "." not in path.parts
          and ".." not in path.parts, "E_PATH_UNSAFE")
    return Path(value)


def _check_directory_path(path: Path) -> None:
    _need(path.is_absolute() and "." not in path.parts and ".." not in path.parts,
          "E_DIRECTORY_PATH")
    cursor = Path("/")
    root_st = os.lstat(cursor)
    _need(stat.S_ISDIR(root_st.st_mode) and not stat.S_ISLNK(root_st.st_mode),
          "E_DIRECTORY_IDENTITY")
    for component in path.parts[1:]:
        cursor = cursor / component
        st = os.lstat(cursor)
        _need(stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode),
              "E_DIRECTORY_IDENTITY")


def _identity(st) -> dict:
    return {"device": st.st_dev, "inode": st.st_ino, "bytes": st.st_size,
            "mode": stat.S_IMODE(st.st_mode), "nlink": st.st_nlink,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


def _path_evidence(path: Path) -> dict:
    """lstat every lexical component; reject symlinks and nonregular inputs."""
    _need(path.is_absolute() and ".." not in path.parts and "." not in path.parts,
          "E_PATH_UNSAFE")
    ancestors = []
    cursor = Path("/")
    root_st = os.lstat(cursor)
    _need(stat.S_ISDIR(root_st.st_mode) and not stat.S_ISLNK(root_st.st_mode),
          "E_PATH_ANCESTOR")
    ancestors.append({"path": "/", "directory": True, "symlink": False,
                      "stat": _identity(root_st)})
    for part in path.parts[1:-1]:
        cursor = cursor / part
        st = os.lstat(cursor)
        _need(stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode),
              "E_PATH_ANCESTOR")
        ancestors.append({"path": str(cursor), "directory": True, "symlink": False,
                          "stat": _identity(st)})
    st = os.lstat(path)
    _need(stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode) and st.st_nlink == 1,
          "E_PATH_FILE_TYPE")
    return {"resolved_path": str(path), "regular": True, "symlink": False,
            "stat": _identity(st), "ancestors": ancestors}


def _check_pin_stat(pin: dict, cap: int) -> tuple[Path, dict]:
    _need(type(pin) is dict and set(pin) == {"path", "bytes", "sha256", "stat"},
          "E_PIN_SHAPE")
    path = _path_text(pin["path"])
    _need(_is_int(pin["bytes"], 1, cap) and _is_sha(pin["sha256"]), "E_PIN_VALUE")
    _need(type(pin["stat"]) is dict and set(pin["stat"]) == {
        "device", "inode", "bytes", "mode", "nlink", "mtime_ns", "ctime_ns"}
        and all(_is_int(x) for x in pin["stat"].values())
        and pin["stat"]["bytes"] == pin["bytes"] and pin["stat"]["nlink"] == 1,
        "E_PIN_STAT")
    evidence = _path_evidence(path)
    _need(evidence["stat"] == pin["stat"], "E_PIN_IDENTITY")
    return path, evidence


def _read_exact_pinned(path: Path, expected_bytes: int, expected_sha: str,
                       expected_stat: dict, cap: int) -> bytes:
    _need(_is_int(expected_bytes, 1, cap) and _is_sha(expected_sha), "E_READ_PIN")
    before = _path_evidence(path)
    _need(before["stat"] == expected_stat, "E_READ_BEFORE_IDENTITY")
    fd = -1
    raw = bytearray()
    digest = hashlib.sha256()
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_CLOEXEC", 0))
        opened = _identity(os.fstat(fd))
        _need(opened == expected_stat, "E_READ_OPEN_IDENTITY")
        cursor = 0
        while cursor < expected_bytes:
            block = os.pread(fd, min(65536, expected_bytes - cursor), cursor)
            _need(bool(block), "E_READ_SHORT")
            _need(len(block) <= expected_bytes - cursor, "E_READ_OVERLONG")
            digest.update(block)
            raw.extend(block)
            cursor += len(block)
        after = _identity(os.fstat(fd))
        _need(after == expected_stat and _path_evidence(path)["stat"] == expected_stat,
              "E_READ_AFTER_IDENTITY")
    except ExecutorError:
        raise
    except OSError:
        raise ExecutorError("E_READ_IO") from None
    finally:
        if fd >= 0:
            os.close(fd)
    _need(len(raw) == expected_bytes and digest.hexdigest() == expected_sha,
          "E_READ_SHA")
    return bytes(raw)


def _read_dynamic_pinned(path: Path, cap: int) -> tuple[bytes, dict]:
    """Read a newly-created bounded output once, deriving its SHA from bytes."""
    before = _path_evidence(path)
    st = before["stat"]
    _need(0 <= st["bytes"] <= cap, "E_DYNAMIC_OUTPUT_CAP")
    fd = -1
    data = bytearray()
    digest = hashlib.sha256()
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_CLOEXEC", 0))
        _need(_identity(os.fstat(fd)) == st, "E_DYNAMIC_OUTPUT_OPEN_IDENTITY")
        cursor = 0
        while cursor < st["bytes"]:
            block = os.pread(fd, min(65536, st["bytes"] - cursor), cursor)
            _need(bool(block), "E_DYNAMIC_OUTPUT_SHORT")
            data.extend(block)
            digest.update(block)
            cursor += len(block)
        _need(_identity(os.fstat(fd)) == st and _path_evidence(path)["stat"] == st,
              "E_DYNAMIC_OUTPUT_AFTER_IDENTITY")
    except ExecutorError:
        raise
    except OSError:
        raise ExecutorError("E_DYNAMIC_OUTPUT_IO") from None
    finally:
        if fd >= 0:
            os.close(fd)
    _need(len(data) == st["bytes"], "E_DYNAMIC_OUTPUT_SIZE")
    return bytes(data), {"stat": st, "sha256": digest.hexdigest(), "bytes": len(data)}


def _load_module(path: Path, sha256: str, name: str, *, cap=MAX_META):
    evidence = _path_evidence(path)
    st = evidence["stat"]
    raw = _read_exact_pinned(path, st["bytes"], sha256, st, cap)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)
    except BaseException:
        raise ExecutorError("E_MODULE_LOAD") from None
    return module


def _evidence_from_pin_list(plan: dict) -> tuple[dict, dict]:
    pins = plan["input_pins"]
    from_guard = {}
    for item in pins["source_files"]:
        pin = {key: item[key] for key in ("path", "bytes", "sha256", "stat")}
        from_guard[pin["path"]] = pin
    for entry in pins["production_source_files"]:
        pin = {key: entry[key] for key in ("path", "bytes", "sha256", "stat")}
        from_guard[pin["path"]] = pin
    for name in ("selector_output", "manifest", "tokenizer", "pack_records",
                 "adapter_reference", "auditor_reference", "adapter_worker", "auditor_worker"):
        pin = pins[name]
        from_guard[pin["path"]] = pin
    for pin in pins["arrays"].values():
        from_guard[pin["path"]] = pin
    evidence = {}
    for path, pin in from_guard.items():
        checked, item = _check_pin_stat(pin, max(1, pin["bytes"]))
        evidence[str(checked)] = item
    return from_guard, evidence


def _output_evidence(output_dir: Path, build_root: Path) -> dict:
    _need(not output_dir.exists() and not output_dir.is_symlink(), "E_OUTPUT_EXISTS")
    _need(output_dir.parent == build_root, "E_OUTPUT_NOT_SIBLING")
    root_stat = os.lstat(Path("/"))
    _need(stat.S_ISDIR(root_stat.st_mode) and not stat.S_ISLNK(root_stat.st_mode),
          "E_OUTPUT_PARENT")
    chain = [{"path": "/", "directory": True, "symlink": False,
              "stat": _identity(root_stat)}]
    cursor = Path("/")
    for part in output_dir.parent.parts[1:]:
        cursor = cursor / part
        st = os.lstat(cursor)
        _need(stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode), "E_OUTPUT_PARENT")
        chain.append({"path": str(cursor), "directory": True, "symlink": False,
                      "stat": _identity(st)})
    return {"directory_exists": False, "directory_path": str(output_dir),
            "parent_resolved": str(build_root), "parent_chain": chain}


def validate_resource_caps(inherited_soft: int, inherited_hard: int, stage: str) -> tuple[int, int]:
    """Return stage limits without raising an inherited hard cap."""
    infinity = getattr(resource, "RLIM_INFINITY", -1)
    _need(stage in STAGE_AS
          and (inherited_soft == infinity or _is_int(inherited_soft))
          and (inherited_hard == infinity or _is_int(inherited_hard)), "E_RESOURCE_INPUT")
    minimum_parent_hard = 512 << 20
    _need(inherited_hard == infinity or inherited_hard >= minimum_parent_hard,
          "E_INHERITED_AS_HARD_TOO_LOW")
    parent_hard = minimum_parent_hard if inherited_hard == infinity else min(
        inherited_hard, minimum_parent_hard)
    target = STAGE_AS[stage]
    _need(target <= parent_hard, "E_STAGE_AS_EXCEEDS_PARENT_HARD")
    return min(target, parent_hard), parent_hard


def lower_limit_pair(inherited_soft: int, inherited_hard: int,
                     requested: int) -> tuple[int, int]:
    """Apply a limit without increasing either inherited finite bound."""
    infinity = getattr(resource, "RLIM_INFINITY", -1)
    _need(_is_int(requested, 1)
          and (inherited_soft == infinity or _is_int(inherited_soft))
          and (inherited_hard == infinity or _is_int(inherited_hard)), "E_LIMIT_INPUT")
    finite = [requested]
    if inherited_soft != infinity:
        finite.append(inherited_soft)
    if inherited_hard != infinity:
        finite.append(inherited_hard)
    target = min(finite)
    _need(inherited_soft == infinity or target <= inherited_soft,
          "E_SOFT_LIMIT_RAISE_DENIED")
    _need(inherited_hard == infinity or target <= inherited_hard,
          "E_HARD_LIMIT_RAISE_DENIED")
    return target, target


def validate_outer_authorization(ticket: dict, plan: dict, *, release: bool,
                                 execute: bool) -> None:
    """Cheap fail-closed gate usable before loading guard or starting a child."""
    _need(execute is True and release is False, "E_EXECUTION_FLAGS")
    _need(type(ticket) is dict and ticket.get("authorization_status")
          == "AUTHORIZED_SELECTED_MASK_AUDIT"
          and ticket.get("asset_kind") == "selected_mask_audit"
          and ticket.get("release_authorized") is False
          and ticket.get("training_release") is False
          and ticket.get("gpu_allowed") is False, "E_TICKET_AUTHORIZATION")
    _need(type(plan) is dict and plan.get("execution_authorized") is True
          and plan.get("release_authorized") is False and plan.get("gpu_allowed") is False,
          "E_PLAN_AUTHORIZATION")


def validate_output_caps(bundle_bytes: int, plan_bytes: int, receipt_bytes: int) -> int:
    _need(_is_int(bundle_bytes, 1, MAX_META) and _is_int(plan_bytes, 1, MAX_META)
          and _is_int(receipt_bytes, 1, MAX_META), "E_OUTPUT_CAP_VALUE")
    total = bundle_bytes + plan_bytes + receipt_bytes
    _need(total <= MAX_STAGED_ARTIFACT_BYTES, "E_TICKET_TOTAL_OUTPUT_CAP")
    return total


def validate_auditor_interpreter(argv: list[str]) -> None:
    """Require the exact preinstalled CPU Python 3.12 interpreter for audit."""
    _need(type(argv) is list and len(argv) >= 2 and argv[0] == AUDITOR_PYTHON,
          "E_AUDITOR_INTERPRETER")


def validate_adapter_interpreter(argv: list[str]) -> None:
    """Keep the source-only adapter on the approved system stdlib Python."""
    _need(type(argv) is list and len(argv) >= 2 and argv[0] == ADAPTER_PYTHON,
          "E_ADAPTER_INTERPRETER")


def observer_source_path(allowed_root: str | Path) -> Path:
    """Resolve the pinned observer beneath the caller's already-bound root."""
    return Path(allowed_root) / OBSERVER_RELATIVE


def validate_headroom_sample(sample: dict) -> dict:
    """Enforce the original raw/effective memory floor and bounded cache credit."""
    _need(type(sample) is dict and sample.get("admitted") is True
          and sample.get("under_oom") is False, "E_MEMORY_HEADROOM")
    raw = sample.get("raw_headroom_bytes")
    effective = sample.get("effective_headroom_bytes")
    credit = sample.get("conservative_reclaim_credit_bytes")
    _need(_is_int(raw) and raw >= MIN_RAW_HEADROOM
          and _is_int(effective) and effective >= MIN_EFFECTIVE_HEADROOM
          and _is_int(credit, 0, MAX_INACTIVE_FILE_CREDIT)
          and effective == raw + credit, "E_MEMORY_HEADROOM")
    return {"admitted": True, "raw_headroom_bytes": raw,
            "effective_headroom_bytes": effective,
            "conservative_reclaim_credit_bytes": credit}


def load_headroom_admission(repo_root: Path):
    """Load the pinned upstream guard and its exact pinned admission config."""
    guard_path = repo_root / HEADROOM_GUARD_RELATIVE
    guard_evidence = _path_evidence(guard_path)
    guard_bytes = guard_evidence["stat"]["bytes"]
    _need(_is_int(guard_bytes, 1, MAX_META), "E_HEADROOM_GUARD_SIZE")
    guard = _load_module(guard_path, HEADROOM_GUARD_SHA256,
                         "selected_mask_upstream_headroom_guard", cap=MAX_META)
    config_path = repo_root / HEADROOM_CONFIG_RELATIVE
    evidence = _path_evidence(config_path)
    size = evidence["stat"]["bytes"]
    _need(_is_int(size, 1, MAX_META), "E_HEADROOM_CONFIG_SIZE")
    raw = _read_exact_pinned(config_path, size, HEADROOM_CONFIG_SHA256,
                             evidence["stat"], MAX_META)
    config = strict_object(raw)
    required = {"minimum_cgroup_headroom_bytes": MIN_EFFECTIVE_HEADROOM,
        "minimum_unreclaimed_headroom_bytes": 16 << 30,  # Pinned upstream floor; runtime adds 1 GiB reserve.
        "maximum_reclaim_credit_bytes": MAX_INACTIVE_FILE_CREDIT,
        "inactive_file_credit_divisor": 4}
    _need(all(config.get(key) == value and type(config.get(key)) is int
              for key, value in required.items()), "E_HEADROOM_CONFIG_POLICY")

    def check():
        try:
            sample = guard.headroom(config)
        except BaseException:
            raise ExecutorError("E_MEMORY_HEADROOM_READ") from None
        return validate_headroom_sample(sample)
    check.read_bytes = size + guard_bytes
    return check


def bind_serialized_worker_plan(ticket: dict, plan_path: str, plan_sha256: str,
                                plan_bytes: int, raw_plan: bytes) -> None:
    """Bind CLI and ticket to the actual serialized template plan, no fixed point."""
    _need(type(raw_plan) is bytes and _is_int(plan_bytes, 1, MAX_META)
          and len(raw_plan) == plan_bytes and _is_sha(plan_sha256)
          and hashlib.sha256(raw_plan).hexdigest() == plan_sha256,
          "E_WORKER_PLAN_ACTUAL_SHA")
    _need(type(ticket) is dict and ticket.get("worker_plan_path") == plan_path
          and ticket.get("worker_plan_sha256") == plan_sha256,
          "E_TICKET_WORKER_PLAN_BINDING")


def expand_adapter_argv(ticket: dict, plan: dict, plan_path: str,
                        plan_sha256: str, plan_bytes: int) -> list[str]:
    """Expand the two reserved template tokens only after the plan is SHA-bound."""
    pins = plan.get("input_pins")
    commands = plan.get("commands")
    _need(type(pins) is dict and type(pins.get("adapter_worker")) is dict
          and type(commands) is dict and set(commands) == {"adapter", "auditor_template"}
          and type(ticket) is dict and ticket.get("commands") == commands,
          "E_ADAPTER_COMMAND_TEMPLATE_SCHEMA")
    template = commands.get("adapter")
    _need(type(template) is list and all(type(item) is str for item in template)
          and template.count(WORKER_PLAN_SHA_TOKEN) == 1
          and template.count(WORKER_PLAN_BYTES_TOKEN) == 1,
          "E_ADAPTER_COMMAND_TEMPLATE_TOKENS")
    expected = [ADAPTER_PYTHON, pins["adapter_worker"]["path"], "--plan", plan_path,
        "--plan-bytes", WORKER_PLAN_BYTES_TOKEN, "--plan-sha256", WORKER_PLAN_SHA_TOKEN,
        "--execute", "--release", "false"]
    _need(template == expected and _is_sha(plan_sha256)
          and _is_int(plan_bytes, 1, MAX_META), "E_ADAPTER_COMMAND_TEMPLATE_BINDING")
    expanded = [str(plan_bytes) if item == WORKER_PLAN_BYTES_TOKEN else
                plan_sha256 if item == WORKER_PLAN_SHA_TOKEN else item
                for item in template]
    _need(expanded == [ADAPTER_PYTHON, pins["adapter_worker"]["path"], "--plan", plan_path,
        "--plan-bytes", str(plan_bytes), "--plan-sha256", plan_sha256,
        "--execute", "--release", "false"], "E_ADAPTER_ARGV_EXPANSION")
    return expanded


def cleanup_only_owned(observer, root_pid: int, root_start: int, known: dict):
    """Delegate cleanup only to the observer's root-identity-owned tree API."""
    return observer.terminate_owned_descendants(root_pid, root_start, known,
        term_grace=1, kill_grace=2, poll_interval=0.05)


def _memfd(raw: bytes, name: str) -> int:
    _need(hasattr(os, "memfd_create"), "E_MEMFD_UNAVAILABLE")
    try:
        fd = os.memfd_create(name, getattr(os, "MFD_CLOEXEC", 0))
        view = memoryview(raw)
        while view:
            count = os.write(fd, view)
            _need(count > 0, "E_MEMFD_WRITE")
            view = view[count:]
        os.lseek(fd, 0, os.SEEK_SET)
        return fd
    except ExecutorError:
        raise
    except OSError:
        raise ExecutorError("E_MEMFD_CREATE") from None


def _child_cached_metadata(env_name: str, expected_path: str, pin: dict, cap: int) -> tuple[bytes, dict]:
    fd_text = os.environ.get(env_name)
    _need(type(fd_text) is str and fd_text.isdecimal(), "E_CACHED_METADATA_FD")
    fd = int(fd_text)
    try:
        st = os.fstat(fd)
        _need(stat.S_ISREG(st.st_mode) and st.st_size == pin["bytes"]
              and st.st_nlink == 0, "E_CACHED_METADATA_STAT")
        raw = os.pread(fd, st.st_size, 0)
    except OSError:
        raise ExecutorError("E_CACHED_METADATA_READ") from None
    _need(len(raw) == pin["bytes"] and hashlib.sha256(raw).hexdigest() == pin["sha256"]
          and pin["path"] == expected_path and len(raw) <= cap,
          "E_CACHED_METADATA_SHA")
    return raw, {"path": expected_path, "bytes": len(raw),
                 "sha256": pin["sha256"], "stat": pin["stat"]}


def _child_cached_plan(env_name: str, expected_bytes: int, expected_sha: str,
                       cap: int) -> bytes:
    fd_text = os.environ.get(env_name)
    _need(type(fd_text) is str and fd_text.isdecimal(), "E_CACHED_PLAN_FD")
    try:
        fd = int(fd_text)
        st = os.fstat(fd)
        _need(stat.S_ISREG(st.st_mode) and st.st_size == expected_bytes
              and st.st_nlink == 0 and expected_bytes <= cap, "E_CACHED_PLAN_STAT")
        raw = os.pread(fd, expected_bytes, 0)
    except ExecutorError:
        raise
    except OSError:
        raise ExecutorError("E_CACHED_PLAN_READ") from None
    _need(len(raw) == expected_bytes and hashlib.sha256(raw).hexdigest() == expected_sha,
          "E_CACHED_PLAN_SHA")
    return raw


def _write_once(path: Path, raw: bytes) -> None:
    _check_directory_path(path.parent)
    _need(path.is_absolute() and path.parent.is_dir() and not path.exists()
          and not path.is_symlink(), "E_OUTPUT_PATH")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    try:
        fd = os.open(path, flags, 0o600)
        view = memoryview(raw)
        while view:
            count = os.write(fd, view)
            _need(count > 0, "E_OUTPUT_WRITE")
            view = view[count:]
        os.fsync(fd)
    except ExecutorError:
        raise
    except OSError:
        raise ExecutorError("E_OUTPUT_WRITE") from None
    finally:
        if fd >= 0:
            os.close(fd)


def _fsync_directory(path: Path) -> None:
    _check_directory_path(path)
    fd = -1
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                     | getattr(os, "O_NOFOLLOW", 0))
        os.fsync(fd)
    except OSError:
        raise ExecutorError("E_DIRECTORY_FSYNC") from None
    finally:
        if fd >= 0:
            os.close(fd)


def adapter_worker(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-bytes", required=True, type=int)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--release", choices=("false",), required=True)
    args = parser.parse_args(argv)
    try:
        _need(args.execute is True and args.release == "false", "E_WORKER_FLAGS")
        plan_raw = _child_cached_plan(MEMFD_PLAN_ENV, args.plan_bytes,
                                      args.plan_sha256, MAX_META)
        plan = strict_object(plan_raw)
        _need(plan.get("execution_authorized") is True
              and plan.get("release_authorized") is False and plan.get("gpu_allowed") is False,
              "E_WORKER_PLAN_AUTHORIZATION")
        pins = plan["input_pins"]
        selector_pin, manifest_pin = pins["selector_output"], pins["manifest"]
        selector_raw, _ = _child_cached_metadata(MEMFD_SELECTOR_ENV,
            selector_pin["path"], selector_pin, MAX_META)
        manifest_raw, _ = _child_cached_metadata(MEMFD_MANIFEST_ENV,
            manifest_pin["path"], manifest_pin, MAX_META)
        _need(hashlib.sha256(plan_raw).hexdigest() == args.plan_sha256,
              "E_WORKER_PLAN_IDENTITY")

        adapter_path = Path(pins["adapter_reference"]["path"])
        adapter = _load_module(adapter_path, ADAPTER_SHA256,
                               "selected_mask_adapter_v6", cap=MAX_META)
        # Reuse the controller's exact, hashed selector/manifest bytes so the
        # declared read budget is not exceeded by a second full metadata pass.
        original_read_small = adapter._read_small
        cached = {selector_pin["path"]: selector_raw, manifest_pin["path"]: manifest_raw}
        def read_small(pin, cap):
            if pin.get("path") in cached:
                raw = cached[pin["path"]]
                _need(len(raw) <= cap and hashlib.sha256(raw).hexdigest() == pin["sha256"],
                      "E_CACHED_METADATA_BINDING")
                return raw, {"path": pin["path"], "bytes": pin["bytes"],
                             "sha256": pin["sha256"], "stat": pin["stat"]}
            return original_read_small(pin, cap)
        adapter._read_small = read_small
        bundle, private_receipt = adapter.prepare_bundle(
            selector_output_pin=selector_pin,
            selector_output_sha256=selector_pin["sha256"],
            expected_selector_plan_sha256=plan["selector_plan_sha256"],
            expected_producer_receipt_sha256=plan["producer_receipt_sha256"],
            scope_key=plan["scope_key"], selected_sample_ids=plan["selected_sample_ids"],
            source_root=Path(plan["roots"]["source_root"]), manifest_file_pin=manifest_pin,
            tokenizer_file_pin=pins["tokenizer"],
            production_source_pins=plan["production_source_pins"])
        selection_raw = (json.dumps(bundle, sort_keys=True, separators=(",", ":")) + "\n").encode()
        _need(len(selection_raw) <= plan["bundle_output_bytes_maximum"], "E_SELECTION_OUTPUT_CAP")
        auditor_plan = private_receipt.get("v3_plan_template")
        _need(type(auditor_plan) is dict, "E_AUDITOR_PLAN_TEMPLATE")
        auditor_plan = dict(auditor_plan)
        auditor_plan.update(execution_authorized=True,
                            output_path=plan["private_receipt_path"])
        auditor_plan_raw = _json_bytes(auditor_plan, plan["auditor_plan_bytes_maximum"])
        artifact_total = len(selection_raw) + len(auditor_plan_raw)
        _need(artifact_total <= MAX_STAGED_ARTIFACT_BYTES,
              "E_TOTAL_OUTPUT_CAP")
        _write_once(Path(plan["bundle_output_path"]), selection_raw)
        _write_once(Path(plan["auditor_plan_path"]), auditor_plan_raw)
        _fsync_directory(Path(plan["output_directory"]))
        counts = private_receipt.get("counts")
        _need(type(counts) is dict and _is_int(counts.get("source_range_bytes_first_pass"))
              and _is_int(counts.get("roster_range_bytes_first_pass")),
              "E_ADAPTER_COUNT_EVIDENCE")
        print(json.dumps({"status": "ADAPTER_PREPARED", "selection_sha256":
                          hashlib.sha256(selection_raw).hexdigest(),
                          "auditor_plan_sha256": hashlib.sha256(auditor_plan_raw).hexdigest(),
                          "selected_rows": len(bundle.get("selectors", [])),
                          "source_range_bytes_first_pass": counts["source_range_bytes_first_pass"],
                          "roster_range_bytes_first_pass": counts["roster_range_bytes_first_pass"],
                          "release": False}, sort_keys=True))
        return 0
    except ExecutorError as exc:
        print(json.dumps({"status": "FAIL", "failure_code": exc.code, "release": False}, sort_keys=True))
        return 2
    except BaseException:
        print(json.dumps({"status": "FAIL", "failure_code": "E_ADAPTER_WORKER_INTERNAL",
                          "release": False}, sort_keys=True))
        return 2


def _strict_pin_read(path: str, expected_bytes: int, expected_sha: str,
                     expected_stat: dict | None, cap: int) -> tuple[bytes, dict]:
    lexical = _path_text(path)
    evidence = _path_evidence(lexical)
    identity = evidence["stat"]
    _need(expected_stat is None or identity == expected_stat, "E_METADATA_STAT_BINDING")
    raw = _read_exact_pinned(lexical, expected_bytes, expected_sha, identity, cap)
    return raw, identity


def _write_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        count = os.write(fd, view)
        _need(count > 0, "E_LOG_WRITE")
        view = view[count:]


def _capture_child(command: list[str], *, cwd: Path, env: dict, stage: str,
                   observer, root_pid: int, root_start: int,
                   known: dict, output_dir: Path, log_remaining: int,
                   inherited_fds: tuple[int, ...] = (), on_spawn=None,
                   admission_check=None) -> dict:
    """Run one stage serially, enforce AS/tree-RSS/wall/log caps, reap only descendants."""
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    stage_soft, child_hard = validate_resource_caps(soft, hard, stage)
    child_hard = stage_soft
    _need(stage_soft <= child_hard <= hard, "E_CHILD_AS_HARD_BINDING")
    log_path = output_dir / (stage + ".log")
    fd = -1
    child = None
    peak = samples = 0
    timed_out = False
    output = bytearray()
    log_written = False
    try:
        if admission_check is not None:
            admission_check()
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                     | getattr(os, "O_NOFOLLOW", 0), 0o600)
        def limits():
            resource.setrlimit(resource.RLIMIT_AS, (stage_soft, child_hard))
            cpu_soft, cpu_hard = resource.getrlimit(resource.RLIMIT_CPU)
            file_soft, file_hard = resource.getrlimit(resource.RLIMIT_FSIZE)
            resource.setrlimit(resource.RLIMIT_CPU,
                lower_limit_pair(cpu_soft, cpu_hard, MAX_WALL_SECONDS))
            resource.setrlimit(resource.RLIMIT_FSIZE,
                lower_limit_pair(file_soft, file_hard, MAX_TOTAL_OUTPUT_BYTES))
            os.setpriority(os.PRIO_PROCESS, 0, 15)
        child = subprocess.Popen(command, cwd=str(cwd), env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True, preexec_fn=limits,
            pass_fds=inherited_fds)
        if on_spawn is not None:
            on_spawn()
        if child.stdout:
            os.set_blocking(child.stdout.fileno(), False)
        _need(os.getpriority(os.PRIO_PROCESS, child.pid) >= 15, "E_CHILD_NICE")
        child_record = observer.proc_record(child.pid)
        known[(child.pid, child_record["process_start_ticks"])] = child_record
        child_nice = os.getpriority(os.PRIO_PROCESS, child.pid)
        start = time.monotonic()
        next_admission_check = start
        initial_rss = observer.proc_record(root_pid)["rss_bytes"] + child_record["rss_bytes"]
        peak, samples = initial_rss, 1
        _need(initial_rss <= STAGE_AS[stage], "E_TREE_RSS_CAP")
        while child.poll() is None:
            if admission_check is not None and time.monotonic() >= next_admission_check:
                admission_check()
                next_admission_check = time.monotonic() + 1.0
            if child.stdout:
                ready, _, _ = select.select([child.stdout], [], [], 0.05)
                if ready:
                    try:
                        chunk = os.read(child.stdout.fileno(), 65536)
                    except OSError:
                        raise ExecutorError("E_CHILD_PIPE") from None
                    if chunk:
                        _need(len(output) + len(chunk) <= log_remaining, "E_LOG_BYTE_CAP")
                        output.extend(chunk)
            tree = observer.descendant_tree_snapshot(root_pid, root_start, known)
            own = observer.proc_record(root_pid)
            rss = own["rss_bytes"] + sum(item["rss_bytes"] for item in tree)
            peak = max(peak, rss)
            samples += 1
            _need(rss <= STAGE_AS[stage], "E_TREE_RSS_CAP")
            _need(time.monotonic() - start <= MAX_WALL_SECONDS, "E_WALL_TIMEOUT")
        # A child may have descendants holding its pipe open. End that owned
        # tree before draining the final bounded bytes; never block on it.
        cleanup_only_owned(observer, root_pid, root_start, known)
        if child.stdout:
            drain_deadline = time.monotonic() + 2.0
            while time.monotonic() < drain_deadline:
                ready, _, _ = select.select([child.stdout], [], [], 0.05)
                if not ready:
                    continue
                try:
                    chunk = os.read(child.stdout.fileno(), 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    raise ExecutorError("E_CHILD_PIPE") from None
                if not chunk:
                    break
                _need(len(output) + len(chunk) <= log_remaining, "E_LOG_BYTE_CAP")
                output.extend(chunk)
        _need(len(output) <= log_remaining, "E_LOG_BYTE_CAP")
        _write_fd(fd, bytes(output))
        os.fsync(fd)
        log_written = True
        _need(child.returncode == 0, "E_CHILD_NONZERO")
        return {"returncode": child.returncode, "log_bytes": len(output),
                "log_sha256": hashlib.sha256(output).hexdigest(),
                "sampled_tree_rss_peak_bytes": peak, "rss_samples": samples,
                "wall_seconds": time.monotonic() - start, "timed_out": timed_out,
                "child_pid": child.pid,
                "child_start_ticks": child_record["process_start_ticks"],
                "child_nice": child_nice,
                "stdout": bytes(output)}
    except ExecutorError:
        raise
    except BaseException:
        raise ExecutorError("E_CHILD_INTERNAL") from None
    finally:
        if child is not None:
            if child.poll() is None:
                try:
                    child.terminate()
                    child.wait(timeout=1)
                except BaseException:
                    try:
                        child.kill()
                        child.wait(timeout=2)
                    except BaseException:
                        pass
            try:
                cleanup_only_owned(observer, root_pid, root_start, known)
            except BaseException:
                pass
            if child.stdout is not None:
                try:
                    child.stdout.close()
                except OSError:
                    pass
        if fd >= 0 and not log_written:
            try:
                _write_fd(fd, bytes(output))
                os.fsync(fd)
            except BaseException:
                pass
        if fd >= 0:
            os.close(fd)


def _snapshot_pins(plan) -> dict:
    pins, _ = _evidence_from_pin_list(plan)
    output = {}
    for path, pin in pins.items():
        evidence = _path_evidence(Path(path))
        _need(evidence["stat"] == pin["stat"], "E_PIN_IDENTITY")
        output[path] = evidence["stat"]
    return output


def _verify_code_pin(plan, name: str) -> dict:
    pin = plan["input_pins"][name]
    path, evidence = _check_pin_stat(pin, MAX_META)
    _read_exact_pinned(path, pin["bytes"], pin["sha256"], pin["stat"], MAX_META)
    return evidence["stat"]


def controller(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticket", required=True)
    parser.add_argument("--ticket-bytes", type=int, required=True)
    parser.add_argument("--ticket-sha256", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-bytes", type=int, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--build-root", required=True)
    parser.add_argument("--allowed-root", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--release", choices=("false",), required=True)
    args = parser.parse_args(argv)
    output_dir = None
    output_created = False
    memfds = []
    stage_results = []
    result = {"schema": "yuformer-selected-mask-execution-status-v1",
              "release": False, "training_release": "NOT_ISSUED", "child_started": False}
    current_stage = "preflight"
    try:
        ticket_raw, ticket_stat = _strict_pin_read(args.ticket, args.ticket_bytes,
            args.ticket_sha256, None, MAX_META)
        plan_raw, plan_stat = _strict_pin_read(args.plan, args.plan_bytes,
            args.plan_sha256, None, MAX_META)
        ticket, plan = strict_object(ticket_raw), strict_object(plan_raw)
        validate_outer_authorization(ticket, plan, release=args.release == "true",
                                     execute=args.execute)
        _need(args.release == "false" and args.build_root == str(BUILD_ROOT)
              and plan.get("roots", {}).get("build_root") == args.build_root
              and plan.get("roots", {}).get("allowed_root") == args.allowed_root,
              "E_ROOT_BINDING")
        allowed = Path(plan["roots"]["allowed_root"])
        _need(_is_sha(args.plan_sha256) and _is_sha(args.ticket_sha256)
              and _is_int(args.ticket_bytes, 1, MAX_META)
              and _is_int(args.plan_bytes, 1, MAX_META), "E_CLI_METADATA_PIN")
        _need(ticket_stat["bytes"] == args.ticket_bytes
              and plan_stat["bytes"] == args.plan_bytes, "E_CLI_METADATA_SIZE")
        bind_serialized_worker_plan(ticket, args.plan, args.plan_sha256,
                                    args.plan_bytes, plan_raw)
        adapter_argv = expand_adapter_argv(ticket, plan, args.plan,
                                           args.plan_sha256, args.plan_bytes)
        inherited_soft, inherited_hard = resource.getrlimit(resource.RLIMIT_AS)
        parent_soft, parent_hard = validate_resource_caps(inherited_soft, inherited_hard, "auditor")
        resource.setrlimit(resource.RLIMIT_AS, (min(128 << 20, parent_hard), parent_hard))
        os.setpriority(os.PRIO_PROCESS, 0, 15)

        # Pin every input path by lstat before reading selector/manifest metadata.
        _, path_evidence = _evidence_from_pin_list(plan)
        pins = plan["input_pins"]
        selector_pin = pins["selector_output"]
        manifest_pin = pins["manifest"]
        selector_raw = _read_exact_pinned(Path(selector_pin["path"]), selector_pin["bytes"],
            selector_pin["sha256"], selector_pin["stat"], MAX_META)
        manifest_raw = _read_exact_pinned(Path(manifest_pin["path"]), manifest_pin["bytes"],
            manifest_pin["sha256"], manifest_pin["stat"], MAX_META)
        selector, manifest = strict_object(selector_raw), strict_object(manifest_raw)

        guard_path = Path(__file__).absolute().parent / GUARD_FILENAME
        guard = _load_module(guard_path, GUARD_SHA256,
                             "selected_mask_guard_root_v7", cap=MAX_META)
        output_dir = Path(plan["output_directory"])
        output_evidence = _output_evidence(output_dir, Path(args.build_root))
        result["output_paths"] = [plan["bundle_output_path"], plan["auditor_plan_path"],
            plan["private_receipt_path"], str(output_dir / "adapter.log"),
            str(output_dir / "auditor.log")]
        audit_template = plan["commands"]["auditor_template"]
        guard_result = guard.validate_ticket_plan(ticket, plan, selector, manifest,
            worker_plan_path=args.plan, worker_plan_sha256=args.plan_sha256,
            worker_plan_bytes=args.plan_bytes, ticket_bytes=args.ticket_bytes,
            build_root=args.build_root, allowed_root=args.allowed_root,
            path_evidence=path_evidence, output_path_evidence=output_evidence,
            actual_adapter_argv=adapter_argv,
            actual_auditor_template=audit_template)
        _need(guard_result["logical_read_budget_bytes"] <= MAX_TOTAL_READ,
              "E_TOTAL_READ_BUDGET")
        validate_adapter_interpreter(adapter_argv)
        validate_output_caps(plan["bundle_output_bytes_maximum"],
            plan["auditor_plan_bytes_maximum"], plan["private_receipt_bytes_maximum"])
        _need(pins["auditor_worker"]["sha256"] == AUDITOR_SHA256,
              "E_AUDITOR_WORKER_SHA_POLICY")
        admission_check = load_headroom_admission(Path(plan["roots"]["repo_root"]))
        _need(guard_result["logical_read_budget_bytes"] + admission_check.read_bytes
              <= MAX_TOTAL_READ, "E_TOTAL_READ_BUDGET")
        result["memory_admission"] = admission_check()

        observer_path = observer_source_path(allowed)
        observer = _load_module(observer_path, OBSERVER_SHA256,
                                "selected_mask_proc_observer", cap=MAX_META)
        root_record = observer.proc_record(os.getpid())
        known = {}  # Only observed descendants belong here; never include controller PID.
        _need(not observer.descendant_tree_snapshot(
            os.getpid(), root_record["process_start_ticks"], known),
            "E_CONTROLLER_NOT_FRESH_PROCESS")
        initial_limits = {"inherited_soft": inherited_soft, "inherited_hard": inherited_hard,
                          "controller_soft": resource.getrlimit(resource.RLIMIT_AS)[0],
                          "controller_hard": resource.getrlimit(resource.RLIMIT_AS)[1]}
        code_stat_before = {name: _verify_code_pin(plan, name)
                            for name in ("adapter_worker", "auditor_worker")}
        output_dir.mkdir(mode=0o700)
        output_created = True
        _check_directory_path(output_dir)
        _fsync_directory(output_dir.parent)
        tmp_dir = output_dir / "tmp"
        tmp_dir.mkdir(mode=0o700)
        selector_fd = _memfd(selector_raw, "selected-mask-selector")
        manifest_fd = _memfd(manifest_raw, "selected-mask-manifest")
        memfds.extend((selector_fd, manifest_fd))
        plan_fd = _memfd(plan_raw, "selected-mask-plan")
        memfds.append(plan_fd)
        env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
            "TZ": "UTC", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false", "RAYON_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
            "PYTHONUNBUFFERED": "1", "TMPDIR": str(tmp_dir),
            "PYTHONPATH": "/opt/yuformer-posttrain-data-deps",
            MEMFD_PLAN_ENV: str(plan_fd),
            MEMFD_SELECTOR_ENV: str(selector_fd), MEMFD_MANIFEST_ENV: str(manifest_fd)}
        inherited_fds = (plan_fd, selector_fd, manifest_fd)
        before_pins = _snapshot_pins(plan)
        current_stage = "adapter"
        adapter_result = _capture_child(adapter_argv, cwd=Path(plan["roots"]["repo_root"]),
            env={key: value for key, value in env.items() if key != "PYTHONPATH"},
            stage="adapter", observer=observer, root_pid=os.getpid(),
            root_start=root_record["process_start_ticks"], known=known,
            output_dir=output_dir, log_remaining=MAX_LOG_BYTES,
            inherited_fds=inherited_fds,
            on_spawn=lambda: result.__setitem__("child_started", True),
            admission_check=admission_check)
        adapter_stdout = adapter_result.pop("stdout")
        stage_results.append(adapter_result)
        adapter_status = strict_object(adapter_stdout.strip())
        _need(adapter_status.get("status") == "ADAPTER_PREPARED"
              and adapter_status.get("release") is False
              and _is_int(adapter_status.get("selected_rows"), 1, 24)
              and _is_sha(adapter_status.get("selection_sha256"))
              and _is_sha(adapter_status.get("auditor_plan_sha256"))
              and _is_int(adapter_status.get("source_range_bytes_first_pass"))
              and _is_int(adapter_status.get("roster_range_bytes_first_pass")),
              "E_ADAPTER_RESULT")
        expected_source_ranges = sum(item["source_length"] for item in plan["predeclared_ranges"])
        expected_roster_ranges = sum(item["pack_length"] for item in plan["predeclared_ranges"])
        _need(adapter_status["source_range_bytes_first_pass"] == expected_source_ranges
              and adapter_status["roster_range_bytes_first_pass"] == expected_roster_ranges,
              "E_ADAPTER_RANGE_BYTE_BINDING")
        result["adapter_first_pass_source_range_bytes"] = expected_source_ranges
        result["adapter_first_pass_roster_range_bytes"] = expected_roster_ranges
        result["auditor_second_pass_source_range_bytes_expected"] = expected_source_ranges
        result["auditor_second_pass_roster_range_bytes_expected"] = expected_roster_ranges
        no_adapter_children = not observer.descendant_tree_snapshot(
            os.getpid(), root_record["process_start_ticks"], known)
        stage_results[-1]["no_descendants_after_stage"] = no_adapter_children
        _need(no_adapter_children,
              "E_ADAPTER_DESCENDANTS_REMAIN")

        selection_raw, selection_evidence = _read_dynamic_pinned(
            Path(plan["bundle_output_path"]), plan["bundle_output_bytes_maximum"])
        selection = strict_object(selection_raw)
        _need(selection.get("schema") == "yuformer-sft-mask-audit-bundle-v1"
              and type(selection.get("selectors")) is list
              and len(selection["selectors"]) == len(plan["selected_sample_ids"])
              and selection.get("manifest_sha256") == pins["manifest"]["sha256"],
              "E_SELECTION_OUTPUT_CONTRACT")
        auditor_plan_raw, auditor_plan_evidence = _read_dynamic_pinned(
            Path(plan["auditor_plan_path"]), plan["auditor_plan_bytes_maximum"])
        auditor_plan = strict_object(auditor_plan_raw)
        auditor_plan_sha = auditor_plan_evidence["sha256"]
        _need(auditor_plan.get("schema") == "yuformer-sft-mask-fidelity-plan-v1"
              and auditor_plan.get("execution_authorized") is True
              and auditor_plan.get("candidate_worker_sha256") == AUDITOR_SHA256
              and auditor_plan.get("output_path") == plan["private_receipt_path"]
              and auditor_plan.get("selection_sha256") == selection_evidence["sha256"]
              and auditor_plan_sha == adapter_status["auditor_plan_sha256"]
              and selection_evidence["sha256"] == adapter_status["selection_sha256"],
              "E_AUDITOR_PLAN_BINDING")
        expanded_argv = [auditor_plan_sha if arg == guard.AUDITOR_PLAN_SHA_TOKEN else arg
                         for arg in audit_template]
        guard.validate_expanded_auditor_argv(plan, auditor_plan_sha, expanded_argv)
        validate_auditor_interpreter(expanded_argv)
        _need(Path(expanded_argv[1]).is_absolute()
              and Path(expanded_argv[1]) == Path(pins["auditor_worker"]["path"]),
              "E_AUDITOR_WORKER_PATH")
        result["auditor_plan_sha256"] = auditor_plan_sha
        current_stage = "auditor"
        result["memory_admission"] = admission_check()
        auditor_result = _capture_child(expanded_argv, cwd=Path(plan["roots"]["repo_root"]),
            env={key: value for key, value in env.items() if key not in {
                MEMFD_PLAN_ENV, MEMFD_SELECTOR_ENV, MEMFD_MANIFEST_ENV}},
            stage="auditor", observer=observer, root_pid=os.getpid(),
            root_start=root_record["process_start_ticks"], known=known,
            output_dir=output_dir,
            log_remaining=MAX_LOG_BYTES - sum(item["log_bytes"] for item in stage_results),
            inherited_fds=(),
            on_spawn=lambda: result.__setitem__("child_started", True),
            admission_check=admission_check)
        auditor_result.pop("stdout")
        stage_results.append(auditor_result)
        no_auditor_children = not observer.descendant_tree_snapshot(
            os.getpid(), root_record["process_start_ticks"], known)
        stage_results[-1]["no_descendants_after_stage"] = no_auditor_children
        _need(no_auditor_children,
              "E_AUDITOR_DESCENDANTS_REMAIN")
        after_pins = _snapshot_pins(plan)
        _need(before_pins == after_pins, "E_INPUT_PINS_CHANGED")
        for name, old_stat in code_stat_before.items():
            _need(_verify_code_pin(plan, name) == old_stat, "E_WORKER_CODE_CHANGED")
        receipt_path = Path(plan["private_receipt_path"])
        receipt_raw, receipt_ev = _read_dynamic_pinned(receipt_path, MAX_META)
        _need(receipt_ev["bytes"] <= plan["private_receipt_bytes_maximum"],
              "E_AUDIT_RECEIPT_SIZE")
        receipt = strict_object(receipt_raw)
        _need(receipt.get("schema") == "yuformer-sft-mask-fidelity-bundle-result-v1"
              and receipt.get("status") == "MATCH_SELECTED_ROWS_ONLY"
              and receipt.get("training_release") == "NOT_ISSUED"
              and receipt.get("release") is False
              and receipt.get("semantic_answer_correctness_evaluated") is False
              and receipt.get("population_coverage") is False
              and receipt.get("selected_rows") == len(plan["selected_sample_ids"]),
              "E_AUDIT_RECEIPT_CONTRACT")
        result["audit_receipt_sha256"] = receipt_ev["sha256"]
        result["audit_receipt_bytes"] = receipt_ev["bytes"]
        result.update(status="PASS_SELECTED_MASK_AUDIT_NOT_RELEASE", scope_key=plan["scope_key"],
            selected_rows=len(plan["selected_sample_ids"]), stages=stage_results,
            logical_read_budget_bytes=guard_result["logical_read_budget_bytes"],
            pins_stable=True, limits=initial_limits)
        result["output_paths"] = [plan["bundle_output_path"], plan["auditor_plan_path"],
            plan["private_receipt_path"], str(output_dir / "adapter.log"),
            str(output_dir / "auditor.log")]
        try:
            tmp_dir.rmdir()
        except OSError:
            raise ExecutorError("E_TMP_NOT_EMPTY") from None
        return _finalize_status(output_dir if output_created else None, result, 0)
    except ExecutorError as exc:
        result.update(status="FAIL_PRESERVE_EVIDENCE", failure_code=exc.code,
                      failure_stage=current_stage, exception_type="ExecutorError",
                      stages=stage_results)
        return _finalize_status(output_dir if output_created else None, result, 2)
    except BaseException:
        result.update(status="FAIL_PRESERVE_EVIDENCE", failure_code="E_CONTROLLER_INTERNAL",
                      failure_stage=current_stage, exception_type="InternalError",
                      stages=stage_results)
        return _finalize_status(output_dir if output_created else None, result, 2)
    finally:
        for fd in memfds:
            try:
                os.close(fd)
            except OSError:
                pass


def _finalize_status(output_dir: Path | None, result: dict, code: int) -> int:
    # Status output is content-free; stdout contains only this small JSON object.
    try:
        if output_dir is not None and output_dir.is_dir():
            path = output_dir / "controller-status.json"
            raw = _json_bytes(result, MAX_STATUS_BYTES)
            _write_once(path, raw)
            _fsync_directory(output_dir)
            exact_paths = list(result.get("output_paths", [])) + [str(path)]
            total = 0
            for item_path in exact_paths:
                try:
                    st = os.lstat(item_path)
                except FileNotFoundError:
                    continue
                _need(stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode),
                      "E_OUTPUT_FILE_TYPE")
                total += st.st_size
            _need(total <= MAX_TOTAL_OUTPUT_BYTES, "E_TOTAL_OUTPUT_CAP")
        print(json.dumps({"status": result.get("status", "FAIL"),
                          "failure_code": result.get("failure_code"),
                          "status_path": str(output_dir / "controller-status.json")
                          if output_dir else None}, sort_keys=True))
    except BaseException:
        print(json.dumps({"status": "FAIL", "failure_code": "E_STATUS_WRITE"}, sort_keys=True))
        return 2
    return code


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--plan":
        return adapter_worker(argv)
    return controller(argv)


if __name__ == "__main__":
    raise SystemExit(main())

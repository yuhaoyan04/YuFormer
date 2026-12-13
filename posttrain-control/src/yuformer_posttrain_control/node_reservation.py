"""NOT_PRODUCTION node-wide post-training reservation adapter.

This module delegates mutual exclusion to the supplied public RunLease factory.
It does not launch work, query GPUs, authenticate H0, or issue release approval.
All evidence callbacks are outer-controller inputs and this module never
returns a production-ready result.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import time
from typing import Any, Callable, Mapping, Sequence

RUN_NAME = "posttrain-node-gpu"
MAX_GENERATIONS = 4096
MAX_WITNESS_BYTES = 8192
_HEX32 = re.compile(r"[0-9a-f]{32}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_GENERATION = re.compile(r"generation-([0-9]{20})\Z")
_UUID = re.compile(r"GPU-[0-9a-fA-F-]{16,128}\Z")


class ReservationError(RuntimeError):
    pass


def _need(ok: bool, code: str) -> None:
    if not ok:
        raise ReservationError(code)


def _proc_identity(pid: int) -> tuple[int, int]:
    """Return (parent_pid, start_ticks) from a bounded Linux proc stat read."""
    _need(type(pid) is int and pid > 0, "E_PID")
    fd = os.open(f"/proc/{pid}/stat", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_CLOEXEC", 0))
    try:
        raw = bytearray()
        while len(raw) <= 4096:
            block = os.read(fd, min(512, 4097 - len(raw)))
            if not block:
                break
            raw.extend(block)
        _need(0 < len(raw) <= 4096, "E_PROC_STAT_SIZE")
    finally:
        os.close(fd)
    try:
        text = raw.decode("ascii")
        suffix = text[text.rfind(")") + 2:].split()
        ppid = int(suffix[1])
        start_ticks = int(suffix[19])
    except (UnicodeError, ValueError, IndexError):
        raise ReservationError("E_PROC_STAT_PARSE") from None
    _need(ppid >= 0 and start_ticks > 0, "E_PROC_IDENTITY")
    return ppid, start_ticks


def _is_descendant(pid: int, ancestor_pid: int, ancestor_start_ticks: int) -> bool:
    """Check actual proc ancestry and PID start time; no env identity shortcut."""
    _need(type(pid) is int and pid > 0, "E_WORKER_PID")
    current = pid
    seen = set()
    for _ in range(64):
        if current in seen:
            return False
        seen.add(current)
        ppid, start_ticks = _proc_identity(current)
        if current == ancestor_pid:
            return start_ticks == ancestor_start_ticks
        if ppid <= 1 or ppid == current:
            return False
        current = ppid
    return False


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        raise ReservationError("E_CANONICAL_JSON") from None


def _pairs_unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ReservationError("E_DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _read_regular(path: Path, cap: int) -> bytes:
    try:
        before = os.stat(path, follow_symlinks=False)
        _need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1
              and before.st_size <= cap, "E_WITNESS_FILE_TYPE_OR_CAP")
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_CLOEXEC", 0))
    except ReservationError:
        raise
    except OSError:
        raise ReservationError("E_WITNESS_OPEN") from None
    try:
        opened = os.fstat(fd)
        initial_identity = _stat_identity(before)
        _need(_stat_identity(opened) == initial_identity, "E_WITNESS_RACE")
        chunks = []
        remaining = opened.st_size
        while remaining:
            block = os.read(fd, min(4096, remaining))
            _need(bool(block), "E_WITNESS_SHORT_READ")
            chunks.append(block)
            remaining -= len(block)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    try:
        current = os.stat(path, follow_symlinks=False)
    except OSError:
        raise ReservationError("E_WITNESS_CHANGED") from None
    _need(_stat_identity(after) == initial_identity == _stat_identity(opened)
          == _stat_identity(current), "E_WITNESS_CHANGED")
    return b"".join(chunks)


def _stat_identity(info: os.stat_result) -> tuple[int, ...]:
    """Identity/metadata tuple used across named-path and opened-FD checks."""
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_uid,
            info.st_gid, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _json_object(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_pairs_unique,
                           parse_constant=lambda _: (_ for _ in ()).throw(
                               ReservationError("E_WITNESS_NONFINITE")))
    except ReservationError:
        raise
    except (UnicodeError, ValueError, RecursionError):
        raise ReservationError("E_WITNESS_JSON") from None
    _need(type(value) is dict, "E_WITNESS_SCHEMA")
    return value


def _write_once_or_replace(path: Path, value: Mapping[str, Any], *, exclusive: bool) -> None:
    raw = _canonical(dict(value))
    _need(len(raw) <= MAX_WITNESS_BYTES, "E_WITNESS_SIZE")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.{time.monotonic_ns()}.partial")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(temp, flags, 0o600)
    try:
        view = memoryview(raw)
        while view:
            count = os.write(fd, view)
            _need(count > 0, "E_WITNESS_SHORT_WRITE")
            view = view[count:]
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        if exclusive:
            os.link(temp, path, follow_symlinks=False)
            temp.unlink()
        else:
            os.replace(temp, path)
        dfd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                      | getattr(os, "O_NOFOLLOW", 0))
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass


def _generation_state(shared_root: Path) -> tuple[int, Path, dict[str, Any], dict[str, Any], bool] | None:
    lock_root = shared_root / ".run.lease"
    try:
        info = os.stat(lock_root, follow_symlinks=False)
    except FileNotFoundError:
        return None
    _need(stat.S_ISDIR(info.st_mode), "E_LEASE_ROOT_TYPE")
    generations = []
    try:
        with os.scandir(lock_root) as entries:
            for entry in entries:
                match = _GENERATION.fullmatch(entry.name)
                _need(match is not None and entry.is_dir(follow_symlinks=False),
                      "E_UNKNOWN_LEASE_ENTRY")
                generations.append((int(match.group(1)), Path(entry.path)))
                _need(len(generations) <= MAX_GENERATIONS, "E_GENERATION_COUNT")
    except ReservationError:
        raise
    except OSError:
        raise ReservationError("E_GENERATION_SCAN") from None
    if not generations:
        return None
    number, path = max(generations, key=lambda pair: pair[0])
    owner = _json_object(_read_regular(path / "owner.json", 4096))
    token = owner.get("token")
    _need(type(token) is str and _HEX32.fullmatch(token) is not None, "E_OWNER_TOKEN")
    released_path = path / f"released-{token}"
    try:
        relstat = os.stat(released_path, follow_symlinks=False)
        released = stat.S_ISREG(relstat.st_mode)
    except FileNotFoundError:
        released = False
    except OSError:
        raise ReservationError("E_RELEASE_MARKER") from None
    witness_path = path / "posttrain-parent-witness.json"
    try:
        witness = _json_object(_read_regular(witness_path, MAX_WITNESS_BYTES))
    except (FileNotFoundError, ReservationError):
        # No witness, malformed witness, or symlink all mean unknown ownership.
        raise ReservationError("E_PRIOR_OWNER_WITNESS_UNKNOWN") from None
    _need(witness.get("generation") == number and witness.get("lease_token") == token,
          "E_PRIOR_WITNESS_BINDING")
    return number, path, owner, witness, released


def _pid_start_if_current(pid: Any, expected_ticks: Any) -> bool:
    if type(pid) is not int or pid <= 0 or type(expected_ticks) is not int or expected_ticks <= 0:
        return False
    try:
        return _proc_identity(pid)[1] == expected_ticks
    except (FileNotFoundError, ProcessLookupError, PermissionError, ReservationError, OSError):
        return False


def _process_group_alive(pgid: int) -> bool:
    if type(pgid) is not int or pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _guard_previous_generation(shared_root: Path) -> None:
    previous = _generation_state(shared_root)
    if previous is None:
        return
    number, _path, owner, witness, released = previous
    _need(witness.get("schema") == "posttrain-node-parent-witness-v1"
          and witness.get("phase") == "CLOSED"
          and witness.get("attempt_id") and witness.get("full_gpu_uuids"),
          "E_PRIOR_GENERATION_NOT_CLOSED")
    _need(owner.get("pid") == witness.get("parent_pid"), "E_PRIOR_OWNER_PID")
    _need(type(witness.get("parent_start_ticks")) is int
          and witness["parent_start_ticks"] > 0, "E_PRIOR_PARENT_START")
    _need(released, "E_PRIOR_GENERATION_UNRELEASED")
    pgid = witness.get("child_pgid")
    _need(pgid is None or (type(pgid) is int and not _process_group_alive(pgid)),
          "E_PRIOR_CHILD_GROUP_ALIVE_OR_UNKNOWN")
    _need(witness.get("owned_tree_closed") is True
          and witness.get("cleanup_complete") is True
          and witness.get("final_idle") is True,
          "E_PRIOR_CLEANUP_UNPROVEN")


def _latest_owner(shared_root: Path) -> tuple[int, Path, dict[str, Any]]:
    state = _generation_state(shared_root)
    _need(state is not None, "E_LEASE_GENERATION_MISSING")
    number, path, owner, _witness, released = state
    _need(not released, "E_LEASE_ALREADY_RELEASED")
    return number, path, owner


@dataclass(frozen=True)
class PostAcquireEvidence:
    handoff_sha256: str
    full_gpu_uuids: tuple[str, ...]
    all_idle: bool


@dataclass(frozen=True)
class CleanupEvidence:
    owned_tree_closed: bool
    cleanup_complete: bool
    final_idle: bool
    handoff_sha256: str
    full_gpu_uuids: tuple[str, ...]


class NodeReservation:
    """One node-wide RunLease wrapper; not a production broker.

    `post_acquire_probe` and `final_cleanup_probe` must be provided by the
    outer source-pinned controller. This wrapper validates their returned
    shape but cannot authenticate callbacks or mint production status.
    """

    def __init__(self, *, shared_node_root: str | Path, full_gpu_uuids: Sequence[str],
                 attempt_id: str, preflight_handoff_sha256: str,
                 lease_factory: Callable[..., Any], post_acquire_probe: Callable[..., Any],
                 final_cleanup_probe: Callable[..., Any], output_dir: str | Path):
        root = Path(shared_node_root)
        _need(root.is_absolute() and os.path.normpath(str(root)) == str(root), "E_NODE_ROOT_PATH")
        output = Path(output_dir)
        _need(output.is_absolute() and os.path.normpath(str(output)) == str(output),
              "E_OUTPUT_DIR_PATH")
        uuids = tuple(full_gpu_uuids)
        _need(len(uuids) == 8 and all(type(v) is str and _UUID.fullmatch(v) for v in uuids)
              and len(set(uuids)) == 8, "E_FULL_GPU_ROSTER")
        _need(uuids == tuple(sorted(uuids)), "E_GPU_ROSTER_CANONICAL")
        _need(type(attempt_id) is str and _HEX32.fullmatch(attempt_id), "E_ATTEMPT_ID")
        _need(type(preflight_handoff_sha256) is str
              and _HEX64.fullmatch(preflight_handoff_sha256), "E_PREFLIGHT_HANDOFF_SHA")
        _need(callable(lease_factory) and callable(post_acquire_probe)
              and callable(final_cleanup_probe), "E_OUTER_CONTROLLER_API")
        self.root = root
        self.full_gpu_uuids = uuids
        self.attempt_id = attempt_id
        self.preflight_handoff_sha256 = preflight_handoff_sha256
        self.lease_factory = lease_factory
        self.post_acquire_probe = post_acquire_probe
        self.final_cleanup_probe = final_cleanup_probe
        self.output_dir = str(output)
        self.parent_pid = os.getpid()
        self.parent_start_ticks = _proc_identity(self.parent_pid)[1]
        self.lease = None
        self.generation = None
        self.generation_path = None
        self.token = None
        self.witness_path = None
        self.child_pid = None
        self.child_start_ticks = None
        self.child_pgid = None
        self._closed = False
        self._quarantined = True

    def acquire(self) -> "NodeReservation":
        _need(self.lease is None, "E_RESERVATION_REUSED")
        _guard_previous_generation(self.root)
        # One root/name shared by SFT, RL, and every subset of the same node.
        # Infinite staleness avoids remote age takeover; dead-local takeover is
        # separately guarded by the previous witness above.
        lease = self.lease_factory(self.root, RUN_NAME, heartbeat_seconds=30.0,
                                   stale_seconds=float("inf"))
        self.lease = lease
        lease.acquire()
        try:
            lease.assert_owner()
            path = lease.path
            _need(path is not None, "E_LEASE_PATH")
            match = _GENERATION.fullmatch(Path(path).name)
            _need(match is not None, "E_LEASE_GENERATION_NAME")
            self.generation = int(match.group(1))
            self.generation_path = Path(path)
            self.token = lease.token
            self.witness_path = self.generation_path / "posttrain-parent-witness.json"
            _need(_HEX32.fullmatch(self.token) is not None, "E_LEASE_TOKEN")
            witness = self._witness("CLAIMED", handoff_sha256=self.preflight_handoff_sha256)
            _write_once_or_replace(self.witness_path, witness, exclusive=True)
            evidence = self.post_acquire_probe(lease)
            self._validate_post_acquire(evidence)
            witness = self._witness("RESERVED", handoff_sha256=evidence.handoff_sha256)
            _write_once_or_replace(self.witness_path, witness, exclusive=False)
            self.assert_owner()
            return self
        except BaseException:
            # Preserve the generation/lease as quarantine; never auto-release
            # after unknown H0, identity, or child state.
            self._quarantined = True
            raise

    def _validate_post_acquire(self, evidence: Any) -> None:
        _need(type(evidence) is PostAcquireEvidence, "E_POST_ACQUIRE_EVIDENCE_TYPE")
        _need(evidence.handoff_sha256 == self.preflight_handoff_sha256,
              "E_HANDOFF_CHANGED_AFTER_RESERVATION")
        _need(evidence.full_gpu_uuids == self.full_gpu_uuids and evidence.all_idle is True,
              "E_POST_ACQUIRE_GPU_RECHECK")

    def _witness(self, phase: str, *, handoff_sha256: str,
                 child_pid: int | None = None, child_start_ticks: int | None = None,
                 child_pgid: int | None = None, owned_tree_closed: bool = False,
                 cleanup_complete: bool = False, final_idle: bool = False) -> dict[str, Any]:
        return {"schema": "posttrain-node-parent-witness-v1", "phase": phase,
            "attempt_id": self.attempt_id, "shared_node_root": str(self.root),
            "output_dir": self.output_dir, "run_name": RUN_NAME,
            "generation": self.generation, "lease_token": self.token,
            "parent_pid": self.parent_pid, "parent_start_ticks": self.parent_start_ticks,
            "child_pid": child_pid, "child_start_ticks": child_start_ticks,
            "child_pgid": child_pgid, "full_gpu_uuids": list(self.full_gpu_uuids),
            "handoff_sha256": handoff_sha256, "owned_tree_closed": owned_tree_closed,
            "cleanup_complete": cleanup_complete, "final_idle": final_idle}

    def assert_owner(self) -> None:
        _need(self.lease is not None and self.generation_path is not None, "E_NOT_ACQUIRED")
        self.lease.assert_owner()
        _need(self.lease.token == self.token and Path(self.lease.path) == self.generation_path,
              "E_PARENT_LEASE_IDENTITY")
        _need(os.getpid() == self.parent_pid
              and _proc_identity(self.parent_pid)[1] == self.parent_start_ticks,
              "E_PARENT_PROCESS_IDENTITY")
        current_number,current_path,owner=_latest_owner(self.root)
        _need(current_number==self.generation and current_path==self.generation_path
              and owner.get("token")==self.token and owner.get("pid")==self.parent_pid
              and owner.get("hostname")==socket.gethostname(), "E_PARENT_OWNER_RECORD")
        current = _json_object(_read_regular(self.witness_path, MAX_WITNESS_BYTES))
        _need(current.get("attempt_id") == self.attempt_id
              and current.get("generation") == self.generation
              and current.get("lease_token") == self.token
              and current.get("parent_start_ticks") == self.parent_start_ticks,
              "E_PARENT_WITNESS_CHANGED")

    def register_child(self, pid: int) -> None:
        self.assert_owner()
        _need(self.child_pid is None, "E_CHILD_ALREADY_REGISTERED")
        start = _proc_identity(pid)[1]
        _need(_is_descendant(pid, self.parent_pid, self.parent_start_ticks),
              "E_CHILD_NOT_DESCENDANT")
        pgid = os.getpgid(pid)
        _need(pgid == pid, "E_CHILD_NOT_PROCESS_GROUP_LEADER")
        self.child_pid, self.child_start_ticks, self.child_pgid = pid, start, pgid
        current = _json_object(_read_regular(self.witness_path, MAX_WITNESS_BYTES))
        _need(current.get("phase") == "RESERVED", "E_WITNESS_PHASE")
        _write_once_or_replace(self.witness_path,
            self._witness("CHILD_RUNNING", handoff_sha256=current["handoff_sha256"],
                child_pid=pid, child_start_ticks=start, child_pgid=pgid), exclusive=False)
        self.assert_owner()

    def finish_after_cleanup(self) -> None:
        """Release only after actual process-group absence and outer idle/tree proof."""
        self.assert_owner()
        _need(not self._closed, "E_ALREADY_CLOSED")
        if self.child_pid is None:
            _need(self.child_pgid is None, "E_CHILD_STATE")
        else:
            _need(not _pid_start_if_current(self.child_pid,self.child_start_ticks),
                  "E_CHILD_PID_STILL_CURRENT")
            _need(not _process_group_alive(self.child_pgid), "E_CHILD_GROUP_STILL_ALIVE")
        evidence = self.final_cleanup_probe(self.lease, self.child_pgid)
        _need(type(evidence) is CleanupEvidence, "E_CLEANUP_EVIDENCE_TYPE")
        _need(evidence.owned_tree_closed is True and evidence.cleanup_complete is True
              and evidence.final_idle is True, "E_CLEANUP_NOT_COMPLETE")
        _need(evidence.handoff_sha256 == self.preflight_handoff_sha256
              and evidence.full_gpu_uuids == self.full_gpu_uuids, "E_FINAL_INVENTORY_OR_HANDOFF")
        current = _json_object(_read_regular(self.witness_path, MAX_WITNESS_BYTES))
        _need(current.get("phase") in {"RESERVED", "CHILD_RUNNING"}, "E_WITNESS_PHASE")
        closed = self._witness("CLOSED", handoff_sha256=evidence.handoff_sha256,
            child_pid=self.child_pid, child_start_ticks=self.child_start_ticks,
            child_pgid=self.child_pgid, owned_tree_closed=True,
            cleanup_complete=True, final_idle=True)
        _write_once_or_replace(self.witness_path, closed, exclusive=False)
        self.lease.release()
        self._closed = True
        self._quarantined = False


def assert_worker_current(*, witness_path: str | Path, shared_node_root: str | Path,
                          expected_attempt_id: str, expected_generation: int,
                          expected_token: str, expected_parent_pid: int,
                          expected_parent_start_ticks: int,
                          expected_full_gpu_uuids: Sequence[str], worker_pid: int | None = None) -> None:
    """Per-step worker fence: verify process ancestry and current lease token."""
    path = Path(witness_path)
    witness = _json_object(_read_regular(path, MAX_WITNESS_BYTES))
    uuids = tuple(expected_full_gpu_uuids)
    _need(witness.get("schema") == "posttrain-node-parent-witness-v1"
          and witness.get("phase") == "CHILD_RUNNING", "E_WORKER_WITNESS_PHASE")
    _need(witness.get("attempt_id") == expected_attempt_id
          and witness.get("generation") == expected_generation
          and witness.get("lease_token") == expected_token
          and witness.get("parent_pid") == expected_parent_pid
          and witness.get("parent_start_ticks") == expected_parent_start_ticks
          and tuple(witness.get("full_gpu_uuids", ())) == uuids,
          "E_WORKER_WITNESS_BINDING")
    _need(Path(witness.get("shared_node_root", "")) == Path(shared_node_root),
          "E_WORKER_NODE_ROOT")
    _need(_pid_start_if_current(expected_parent_pid, expected_parent_start_ticks),
          "E_WORKER_PARENT_IDENTITY")
    number, generation_path, owner = _latest_owner(Path(shared_node_root))
    _need(number == expected_generation and generation_path == path.parent
          and owner.get("token") == expected_token
          and owner.get("pid")==expected_parent_pid
          and owner.get("hostname")==socket.gethostname(), "E_WORKER_LEASE_FENCED")
    _need(not (generation_path / f"released-{expected_token}").exists(), "E_WORKER_LEASE_RELEASED")
    leader_pid = witness.get("child_pid")
    leader_start = witness.get("child_start_ticks")
    leader_pgid = witness.get("child_pgid")
    _need(type(leader_pid) is int and type(leader_start) is int
          and type(leader_pgid) is int and leader_pid > 0 and leader_start > 0,
          "E_WORKER_LEADER_WITNESS")
    _need(_pid_start_if_current(leader_pid, leader_start), "E_WORKER_LEADER_IDENTITY")
    try:
        current_leader_pgid = os.getpgid(leader_pid)
    except OSError:
        raise ReservationError("E_WORKER_LEADER_GONE") from None
    _need(current_leader_pgid == leader_pgid == leader_pid,
          "E_WORKER_LEADER_PROCESS_GROUP")
    _need(_is_descendant(leader_pid, expected_parent_pid, expected_parent_start_ticks),
          "E_WORKER_LEADER_NOT_PARENT_DESCENDANT")
    pid = os.getpid() if worker_pid is None else worker_pid
    _need(_is_descendant(pid, expected_parent_pid, expected_parent_start_ticks),
          "E_WORKER_NOT_PARENT_DESCENDANT")
    _need(_is_descendant(pid, leader_pid, leader_start),
          "E_WORKER_NOT_REGISTERED_LEADER_DESCENDANT")


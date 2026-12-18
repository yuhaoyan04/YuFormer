"""Prepare-only typed process pool around the reviewed schema-v4 Pipe adapter.

The legacy tiny wire remains the default.  The explicit shadow CPU profile
adds a separate manifest-bound install wire; neither profile qualifies a full
GPU trainer, FSDP shard transport, or large-model memory/performance.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import math
import json
import multiprocessing as mp
import os
from pathlib import Path
import secrets
import socket
import stat
import struct
import threading
import time
from typing import Any, Mapping

import torch

from .durable_rollouts import RolloutJournal, canonical
from .online_training import NativeRolloutWorker
from .schema4_sampler_worker import (
    DCPInstallRequest, MAX_INSTALL_MESSAGE_BYTES, PipeDCPInstallCoordinator,
    serve_schema4_sampler_worker,
)
from .tensor_cached_sampler import SamplerLimits, model_config_sha256
from .schema4_shadow_dcp_stage import (cleanup_empty_incarnation_stage_root,
    MAX_CUDA_FILES, MAX_FILES)

_MAX_CONFIG_BYTES = 32 << 10
_MAX_CONTROL_BYTES = 4096
_MAX_BOOTSTRAP_BYTES = 64 << 10
_SHA_CHARS = frozenset("0123456789abcdef")
_SHADOW_WIRE_SCHEMA = "yuformer-rl-sampler-shadow-install-v2"
_SHADOW_CONTROL_SCHEMA = "yuformer-rl-shadow-worker-control-v1"
_SHADOW_MAX_CONTROL_BYTES = (8 << 20) + (16 << 10)


class PipeEndpointStateError(RuntimeError):
    """The Pipe descriptor could not be restored to a known usable state."""


def _canonical_sha(value: Any, label: str) -> str:
    if (type(value) is not str or len(value) != 64
            or any(char not in _SHA_CHARS for char in value)):
        raise ValueError(f"{label} must be lowercase SHA256")
    return value


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _restore_pipe_blocking(sock, was_blocking: bool) -> None:
    """Small injection seam for descriptor-mode restoration and its tests."""
    sock.setblocking(was_blocking)


def _close_pipe_endpoint(connection):
    """Close a Connection and fallback to its fd if its close wrapper fails."""
    try:
        fd = connection.fileno()
    except (OSError, ValueError):
        fd = -1
    try:
        connection.close()
        return None
    except Exception as exc:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        return exc


def _safe_cleanup_note(primary_error: BaseException, phase: str, cleanup_error: BaseException) -> None:
    add_note = getattr(primary_error, "add_note", None)
    if callable(add_note):
        error_type = type(cleanup_error).__name__
        if not error_type.isascii() or not error_type.replace("_", "").isalnum():
            error_type = "UnknownError"
        add_note(f"Pipe cleanup failed during {phase} ({error_type}); endpoint was closed")


def _finish_pipe_socket(connection, sock, duplicate_fd, original_blocking,
                        primary_error: BaseException | None) -> None:
    """Restore shared flags, close duplicate descriptors, and preserve failures."""
    cleanup_errors = []
    if primary_error is not None:
        close_error = _close_pipe_endpoint(connection)
        if close_error is not None:
            cleanup_errors.append(("close_endpoint", close_error))
    if sock is not None:
        try:
            if original_blocking is not None:
                _restore_pipe_blocking(sock, original_blocking)
        except Exception as exc:
            cleanup_errors.append(("restore_blocking", exc))
            close_error = _close_pipe_endpoint(connection)
            if close_error is not None:
                cleanup_errors.append(("close_endpoint", close_error))
        try:
            duplicate_socket_fd = sock.fileno()
        except OSError:
            duplicate_socket_fd = -1
        try:
            sock.close()
        except Exception as exc:
            cleanup_errors.append(("close_duplicate", exc))
            if duplicate_socket_fd >= 0:
                try:
                    os.close(duplicate_socket_fd)
                except OSError as fallback_error:
                    cleanup_errors.append(("close_duplicate_fd", fallback_error))
    if duplicate_fd is not None:
        try:
            os.close(duplicate_fd)
        except OSError as exc:
            cleanup_errors.append(("close_duplicate_fd", exc))
    if cleanup_errors:
        if primary_error is not None:
            for phase, cleanup_error in cleanup_errors:
                _safe_cleanup_note(primary_error, phase, cleanup_error)
            return
        close_error = _close_pipe_endpoint(connection)
        if close_error is not None:
            cleanup_errors.append(("close_endpoint", close_error))
        phase, cause = cleanup_errors[0]
        error = PipeEndpointStateError(
            f"Pipe endpoint cleanup failed during {phase}; endpoint was closed")
        for note_phase, cleanup_error in cleanup_errors[1:]:
            _safe_cleanup_note(error, note_phase, cleanup_error)
        raise error from cause


def _send_pipe_bytes_until(connection, payload: bytes, *, deadline: float) -> None:
    """Send one multiprocessing.Connection frame without a blocking write.

    POSIX ``Pipe(duplex=True)`` uses a stream socket. We preserve its documented
    ``send_bytes`` frame format (signed network-order 32-bit length then bytes),
    but use a temporary socket wrapper with a deadline instead of the blocking
    ``Connection.send_bytes`` implementation. A timeout may leave a partial
    frame, so this closes the pool-owned endpoint; callers must terminalize the
    pool and recover from the still-fenced journal rather than retrying it.
    """
    if type(payload) is not bytes or not 0 < len(payload) <= _SHADOW_MAX_CONTROL_BYTES:
        raise ValueError("shadow Pipe payload is outside its explicit byte bound")
    if os.name != "posix" or not hasattr(connection, "fileno"):
        raise RuntimeError("hard-deadline shadow transport requires a POSIX stream Pipe")
    sock = None
    duplicate_fd = None
    original_blocking = None
    primary_error = None
    try:
        duplicate_fd = os.dup(connection.fileno())
        original_blocking = os.get_blocking(duplicate_fd)
        sock = socket.socket(fileno=duplicate_fd)
        duplicate_fd = None
        if sock.family != socket.AF_UNIX or (sock.type & 0xF) != socket.SOCK_STREAM:
            raise RuntimeError("shadow Pipe endpoint is not the qualified POSIX stream socket")
        header = struct.pack("!i", len(payload))
        for segment in (header, payload):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("shadow Pipe send deadline expired")
            sock.settimeout(remaining)
            sock.sendall(segment)
    except (socket.timeout, TimeoutError) as exc:
        wrapped = TimeoutError("shadow Pipe send deadline expired; pool endpoint was closed")
        primary_error = wrapped
        raise wrapped from exc
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        _finish_pipe_socket(connection, sock, duplicate_fd, original_blocking,
            primary_error)


def _recv_pipe_bytes_until(connection, *, max_bytes: int, deadline: float) -> bytes:
    """Receive exactly one bounded multiprocessing Pipe frame by a deadline.

    ``Connection.poll`` only says that some bytes are available; following it
    with ``recv_bytes`` can still block forever on a partial frame. Shadow
    endpoints therefore use this raw exact-read path for *every* response.
    On any framing error/timeout the endpoint is closed because its stream
    position cannot be safely reused. Do not mix this with ``recv_bytes`` on
    the same endpoint.
    """
    try:
        finite_deadline = float(deadline)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("invalid bounded Pipe receive contract") from exc
    if (type(max_bytes) is not int or max_bytes < 1 or max_bytes >= (1 << 31)
            or isinstance(deadline, bool) or not isinstance(deadline, (int, float))
            or not math.isfinite(finite_deadline)):
        raise ValueError("invalid bounded Pipe receive contract")
    deadline = finite_deadline
    if os.name != "posix" or not hasattr(connection, "fileno"):
        raise RuntimeError("hard-deadline shadow transport requires a POSIX stream Pipe")
    sock = None
    duplicate_fd = None
    original_blocking = None
    primary_error = None
    try:
        duplicate_fd = os.dup(connection.fileno())
        original_blocking = os.get_blocking(duplicate_fd)
        sock = socket.socket(fileno=duplicate_fd)
        duplicate_fd = None
        if sock.family != socket.AF_UNIX or (sock.type & 0xF) != socket.SOCK_STREAM:
            raise RuntimeError("shadow Pipe endpoint is not the qualified POSIX stream socket")

        def read_exact(size: int) -> bytes:
            data = bytearray(size)
            view = memoryview(data)
            offset = 0
            while offset < size:
                remaining = float(deadline) - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("shadow Pipe receive deadline expired")
                sock.settimeout(remaining)
                try:
                    count = sock.recv_into(view[offset:])
                except socket.timeout as exc:
                    raise TimeoutError("shadow Pipe receive deadline expired") from exc
                if count == 0:
                    raise EOFError("shadow Pipe closed during a framed receive")
                offset += count
            return bytes(data)

        header = read_exact(4)
        size = struct.unpack("!i", header)[0]
        if size <= 0 or size > max_bytes:
            raise ValueError("shadow Pipe frame length is invalid or exceeds its bound")
        return read_exact(size)
    except BaseException as exc:
        # Partial header/payload leaves the stream unusable. Finalization
        # closes the pool-owned Connection and preserves this primary error.
        primary_error = exc
        raise
    finally:
        _finish_pipe_socket(connection, sock, duplicate_fd, original_blocking,
            primary_error)


def _resolve_source_bound(selector: str, expected_file_sha256: str):
    if (type(selector) is not str or selector.count(":") != 1
            or len(selector.encode()) > 256):
        raise ValueError("worker factories must be bounded module:attribute selectors")
    _canonical_sha(expected_file_sha256, "factory source SHA")
    module_name, attr = selector.split(":", 1)
    module = importlib.import_module(module_name)
    path = getattr(module, "__file__", None)
    if not isinstance(path, str):
        raise ValueError("worker factory module has no regular source file")
    before = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_size > (4 << 20):
        raise ValueError("worker factory source must be a regular file no larger than 4 MiB")
    h = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    after = os.stat(path, follow_symlinks=False)
    if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
        raise ValueError("worker factory source changed while being verified")
    if h.hexdigest() != expected_file_sha256:
        raise ValueError("worker factory source differs from typed recipe pin")
    value = getattr(module, attr, None)
    if not callable(value) or getattr(value, "__module__", None) != module_name:
        raise ValueError("worker selector must name a module-defined callable")
    return value


@dataclass(frozen=True, slots=True)
class WorkerFactoryPin:
    selector: str
    module_file_sha256: str

    def __post_init__(self):
        _canonical_sha(self.module_file_sha256, "worker factory module SHA")
        if self.selector.count(":") != 1 or len(self.selector.encode()) > 256:
            raise ValueError("invalid worker factory selector")


@dataclass(frozen=True, slots=True)
class Schema4SamplerPoolConfig:
    """Content-addressed worker recipe; paths are confined to explicit roots.

    Factory contracts:
      journal_factory(config: dict) -> non-owner schema-4 RolloutJournal
      model_factory(config: dict) -> fresh CPU torch.nn.Module
      prompt_resolver(prompt_id: str) -> immutable token-ID sequence
      reward_function(leased_task_spec: dict, response_ids, terminated) -> finite numeric reward

    The prompt/reward factories are separately bound in ``WorkerFactoryPin``;
    verifier truth and task data remain the journal/task producer's contract.
    """

    worker_ids: tuple[str, ...]
    journal_factory: WorkerFactoryPin
    model_factory: WorkerFactoryPin
    prompt_resolver: WorkerFactoryPin
    reward_function: WorkerFactoryPin
    worker_journal_config_json: str
    model_config_json: str
    group_size: int
    max_new_tokens: int
    eos_token_id: int
    sampler_max_group_size: int
    sampler_max_prompt_tokens: int
    sampler_max_new_tokens: int
    sampler_max_group_action_tokens: int
    sampler_max_estimated_kv_bytes: int
    sampler_max_output_buffer_bytes: int
    trainer_dp_world_size: int = 1
    trainer_topology_variant: str = "single_rank_v1"
    lease_seconds: int = 30
    rpc_timeout_seconds: float = 30.0
    child_start_timeout_seconds: float = 30.0
    child_stop_timeout_seconds: float = 10.0
    max_install_state_bytes: int = 64 << 20
    install_mode: str = "tiny_inplace_v1"
    shadow_staging_root: str | None = None
    shadow_max_model_state_bytes: int | None = None
    shadow_max_two_actor_resident_bytes: int | None = None
    shadow_max_generation_bytes: int | None = None
    shadow_chunk_bytes: int | None = None
    shadow_lock_timeout_seconds: float = 30.0
    cuda_full152_profile_json: str | None = None

    def __post_init__(self):
        if (not isinstance(self.worker_ids, tuple) or not self.worker_ids
                or len(self.worker_ids) > 16 or len(set(self.worker_ids)) != len(self.worker_ids)
                or any(type(v) is not str or not v or len(v.encode()) > 128 for v in self.worker_ids)):
            raise ValueError("worker IDs must be a unique bounded 1..16 tuple")
        for name in ("journal_factory", "model_factory", "prompt_resolver", "reward_function"):
            if not isinstance(getattr(self, name), WorkerFactoryPin):
                raise TypeError(f"{name} must be a typed WorkerFactoryPin")
        for name in ("worker_journal_config_json", "model_config_json"):
            raw = getattr(self, name)
            if type(raw) is not str or not raw or len(raw.encode()) > _MAX_CONFIG_BYTES:
                raise ValueError(f"{name} must be bounded canonical JSON")
            body = json.loads(raw)
            if _canonical(body).decode() != raw or type(body) is not dict:
                raise ValueError(f"{name} must be a canonical JSON object")
        worker_journal = json.loads(self.worker_journal_config_json)
        journal_root = worker_journal.get("directory")
        if (type(journal_root) is not str or not os.path.isabs(journal_root)
                or len(journal_root.encode()) > 4096):
            raise ValueError("worker journal directory must be a bounded absolute path")
        for name in ("group_size", "max_new_tokens", "sampler_max_group_size",
                     "sampler_max_prompt_tokens", "sampler_max_new_tokens",
                     "sampler_max_group_action_tokens", "sampler_max_estimated_kv_bytes",
                     "sampler_max_output_buffer_bytes", "lease_seconds", "max_install_state_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        topology_ok = (
            (self.trainer_dp_world_size == 1
             and self.trainer_topology_variant == "single_rank_v1")
            or (self.trainer_dp_world_size == 8
                and self.trainer_topology_variant == "replica8_shard1_v1"
                and self.install_mode == "tiny_inplace_v1")
            or (self.trainer_dp_world_size == 8
                and self.trainer_topology_variant == "hsdp2x4_cuda_child_v1"
                and self.install_mode == "cuda_full152_v1")
        )
        if (type(self.eos_token_id) is not int or self.eos_token_id < 0
                or type(self.trainer_dp_world_size) is not int or not topology_ok
                or self.group_size > self.sampler_max_group_size
                or self.max_new_tokens > self.sampler_max_new_tokens
                or self.lease_seconds > 3600
                or self.max_install_state_bytes > 64 << 20):
            raise ValueError("worker generation/install limits exceed the reviewed tiny-CPU contract")
        for name in ("rpc_timeout_seconds", "child_start_timeout_seconds", "child_stop_timeout_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 3600:
                raise ValueError(f"{name} must be finite, positive and bounded")
        if self.install_mode not in {"tiny_inplace_v1", "shadow_cpu_v2", "cuda_full152_v1"}:
            raise ValueError("install_mode must explicitly select legacy, CPU shadow, or CUDA full152 wire")
        shadow_values = (self.shadow_staging_root, self.shadow_max_model_state_bytes,
            self.shadow_max_two_actor_resident_bytes, self.shadow_max_generation_bytes,
            self.shadow_chunk_bytes)
        if self.install_mode == "tiny_inplace_v1":
            if any(value is not None for value in shadow_values) or self.cuda_full152_profile_json is not None:
                raise ValueError("legacy install mode rejects shadow/full152 profile fields")
            if self.shadow_lock_timeout_seconds != 30.0:
                raise ValueError("legacy install mode rejects shadow-only timeout changes")
        elif self.install_mode == "cuda_full152_v1":
            if self.trainer_topology_variant != "hsdp2x4_cuda_child_v1" or self.trainer_dp_world_size != 8:
                raise ValueError("CUDA full152 child mode requires the exact HSDP2x4 profile")
            if len(self.worker_ids) != 1:
                raise ValueError("CUDA full152 diagnostic is limited to one owned sampler child")
            if not isinstance(self.cuda_full152_profile_json, str) or len(self.cuda_full152_profile_json.encode()) > 32768:
                raise ValueError("CUDA full152 profile must be bounded canonical JSON")
            cuda_profile = json.loads(self.cuda_full152_profile_json)
            required_cuda = {"schema", "factory_spec", "node_context_contract", "staging_root",
                "max_model_state_bytes", "max_two_actor_resident_bytes", "max_generation_bytes",
                "chunk_bytes", "lock_timeout_seconds"}
            if type(cuda_profile) is not dict or set(cuda_profile) != required_cuda or _canonical(cuda_profile).decode() != self.cuda_full152_profile_json:
                raise ValueError("CUDA full152 profile schema/canonical JSON mismatch")
            if cuda_profile.get("schema") != "schema4-cuda-full152-profile-v1":
                raise ValueError("CUDA full152 profile schema mismatch")
            contract = cuda_profile.get("node_context_contract")
            if (type(contract) is not dict or set(contract) != {"out_dir"}
                    or type(contract["out_dir"]) is not str or not os.path.isabs(contract["out_dir"])
                    or os.path.normpath(contract["out_dir"]) != contract["out_dir"]
                    or str(Path(contract["out_dir"]).resolve(strict=True)) != contract["out_dir"]
                    or not Path(contract["out_dir"]).is_dir()):
                raise ValueError("CUDA child requires an exact absolute NodeContext out_dir contract")
            if type(cuda_profile.get("factory_spec")) is not dict or not cuda_profile["factory_spec"]:
                raise ValueError("CUDA child factory spec must be a nonempty object")
            factory_spec = cuda_profile["factory_spec"]
            if (set(factory_spec) != {"schema", "model_config", "semantic_sha256",
                    "initial_actor_sha256", "parent_checkpoint_path", "preset", "model_config_path"}
                    or factory_spec.get("schema") != "full152-gpu-sampler-factory-spec-v1"):
                raise ValueError("CUDA child factory spec schema mismatch")
            if any(type(cuda_profile.get(key)) is not int or cuda_profile[key] < 1 for key in
                    ("max_model_state_bytes", "max_two_actor_resident_bytes", "max_generation_bytes", "chunk_bytes")):
                raise ValueError("CUDA child resource limits must be positive integers")
            if (cuda_profile["max_model_state_bytes"] > 8 << 30
                    or cuda_profile["max_two_actor_resident_bytes"] > 16 << 30
                    or cuda_profile["max_generation_bytes"] > 64 << 30
                    or cuda_profile["chunk_bytes"] > 8 << 20
                    or cuda_profile["max_two_actor_resident_bytes"] < cuda_profile["max_model_state_bytes"]
                    or isinstance(cuda_profile["lock_timeout_seconds"], bool)
                    or not isinstance(cuda_profile["lock_timeout_seconds"], (int, float))
                    or not 0 < cuda_profile["lock_timeout_seconds"] <= 3600):
                raise ValueError("CUDA full152 state, generation, or lock caps exceed the fixed profile")
            if not self.shadow_staging_root or any(value is None for value in shadow_values[1:]):
                raise ValueError("CUDA profile requires explicit private staging and shadow caps")
            stage_root = Path(self.shadow_staging_root)
            out_dir = Path(cuda_profile["node_context_contract"]["out_dir"])
            if (not stage_root.is_absolute() or os.path.normpath(str(stage_root)) != str(stage_root)
                    or str(stage_root.resolve(strict=False)) != str(stage_root)
                    or stage_root.parent != out_dir or stage_root.name != "sampler-stage"):
                raise ValueError("CUDA stage root must be the fixed private child of the NodeContext output")
            if (self.shadow_staging_root != cuda_profile["staging_root"]
                    or self.shadow_max_model_state_bytes != cuda_profile["max_model_state_bytes"]
                    or self.shadow_max_two_actor_resident_bytes != cuda_profile["max_two_actor_resident_bytes"]
                    or self.shadow_max_generation_bytes != cuda_profile["max_generation_bytes"]
                    or self.shadow_chunk_bytes != cuda_profile["chunk_bytes"]
                    or self.shadow_lock_timeout_seconds != cuda_profile["lock_timeout_seconds"]):
                raise ValueError("CUDA shadow and factory profile caps must match exactly")
        else:
            if self.cuda_full152_profile_json is not None:
                raise ValueError("CPU shadow profile refuses CUDA-only fields")
            if len(self.worker_ids) != 1:
                raise ValueError("shadow CPU v2 qualification profile is limited to one worker process")
            root = self.shadow_staging_root
            if (type(root) is not str or not root or not os.path.isabs(root)
                    or os.path.normpath(root) != root or len(root.encode()) > 4096
                    or str(Path(root).resolve(strict=False)) != root):
                raise ValueError("shadow staging root must be a normalized absolute path without symlink aliases")
            for name in ("shadow_max_model_state_bytes", "shadow_max_two_actor_resident_bytes",
                         "shadow_max_generation_bytes", "shadow_chunk_bytes"):
                value = getattr(self, name)
                if type(value) is not int or value < 1:
                    raise ValueError(f"{name} is required and must be a positive integer")
            if (self.shadow_max_model_state_bytes > (8 << 30 if self.install_mode == "cuda_full152_v1" else 256 << 20)
                    or self.shadow_max_two_actor_resident_bytes > (16 << 30 if self.install_mode == "cuda_full152_v1" else 512 << 20)
                    or self.shadow_max_generation_bytes > (64 << 30 if self.install_mode == "cuda_full152_v1" else 1 << 30)
                    or self.shadow_chunk_bytes > (8 << 20 if self.install_mode == "cuda_full152_v1" else 8 << 20)
                    or self.shadow_max_two_actor_resident_bytes < self.shadow_max_model_state_bytes
                    or isinstance(self.shadow_lock_timeout_seconds, bool)
                    or not isinstance(self.shadow_lock_timeout_seconds, (int, float))
                    or not 0 < self.shadow_lock_timeout_seconds <= 3600):
                raise ValueError("shadow CPU install profile exceeds its explicit byte/chunk bounds")
        _canonical(self.identity_dict())

    def identity_dict(self) -> dict[str, Any]:
        body = {
            "schema": ("schema4-sampler-process-pool-cuda-full152-v1"
                if self.install_mode == "cuda_full152_v1"
                else ("schema4-sampler-process-pool-replica8-v1"
                    if self.trainer_topology_variant == "replica8_shard1_v1"
                    else ("schema4-sampler-process-pool-config-v1"
                        if self.install_mode == "tiny_inplace_v1"
                        else "schema4-sampler-process-pool-shadow-v2"))),
            "worker_ids": list(self.worker_ids),
            "factories": {name: {"selector": getattr(self, name).selector,
                                  "module_file_sha256": getattr(self, name).module_file_sha256}
                          for name in ("journal_factory", "model_factory", "prompt_resolver", "reward_function")},
            "worker_journal_config": json.loads(self.worker_journal_config_json),
            "model_config": json.loads(self.model_config_json),
            "group_size": self.group_size, "max_new_tokens": self.max_new_tokens,
            "eos_token_id": self.eos_token_id,
            "sampler_max_group_size": self.sampler_max_group_size,
            "sampler_max_prompt_tokens": self.sampler_max_prompt_tokens,
            "sampler_max_new_tokens": self.sampler_max_new_tokens,
            "sampler_max_group_action_tokens": self.sampler_max_group_action_tokens,
            "sampler_max_estimated_kv_bytes": self.sampler_max_estimated_kv_bytes,
            "sampler_max_output_buffer_bytes": self.sampler_max_output_buffer_bytes,
            "trainer_dp_world_size": self.trainer_dp_world_size,
            "lease_seconds": self.lease_seconds,
            "rpc_timeout_seconds": self.rpc_timeout_seconds,
            "child_start_timeout_seconds": self.child_start_timeout_seconds,
            "child_stop_timeout_seconds": self.child_stop_timeout_seconds,
            "max_install_state_bytes": self.max_install_state_bytes,
        }
        if self.trainer_topology_variant in {"replica8_shard1_v1", "hsdp2x4_cuda_child_v1"}:
            body["trainer_topology_variant"] = self.trainer_topology_variant
        if self.install_mode == "cuda_full152_v1":
            body["cuda_full152_profile"] = json.loads(self.cuda_full152_profile_json)
        if self.install_mode in {"shadow_cpu_v2", "cuda_full152_v1"}:
            body["shadow_profile"] = {
                "staging_root": self.shadow_staging_root,
                "max_model_state_bytes": self.shadow_max_model_state_bytes,
                "max_two_actor_resident_bytes": self.shadow_max_two_actor_resident_bytes,
                "max_generation_bytes": self.shadow_max_generation_bytes,
                "chunk_bytes": self.shadow_chunk_bytes,
                "lock_timeout_seconds": self.shadow_lock_timeout_seconds,
            }
        return body

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical(self.identity_dict())).hexdigest()

    def build(self) -> "Schema4SamplerPool":
        return Schema4SamplerPool(self)


def _control_packet(kind: str, worker_id: str, incarnation: str, *,
                    model_sha: str | None = None, stage: str | None = None,
                    error_type: str | None = None) -> bytes:
    body = {"schema": "schema4-sampler-pool-control-v1", "kind": kind,
            "worker_id": worker_id, "worker_incarnation": incarnation}
    if kind == "READY" and model_sha is not None:
        body["model_config_sha256"] = model_sha
    elif kind == "START_FAILED" and stage is not None and error_type is not None:
        body["stage"] = stage
        body["error_type"] = error_type
    else:
        raise ValueError("worker control packet kind/fields mismatch")
    raw = _canonical(body)
    if len(raw) > _MAX_CONTROL_BYTES:
        raise ValueError("worker control packet exceeds bound")
    return raw


def _encode_worker_bootstrap(config: Schema4SamplerPoolConfig, *,
        expected_journal_config: Mapping[str, Any], worker_id: str,
        worker_incarnation: str) -> bytes:
    """Serialize the exact typed recipe shape used by the spawned child."""
    if not isinstance(config, Schema4SamplerPoolConfig):
        raise TypeError("worker bootstrap requires the typed pool config")
    if worker_id not in config.worker_ids or type(worker_incarnation) is not str or not worker_incarnation:
        raise ValueError("worker bootstrap identity is outside the typed roster")
    if not isinstance(expected_journal_config, Mapping):
        raise TypeError("worker bootstrap requires the coordinator's typed journal config")
    body = config.identity_dict()
    body.update({
        "expected_journal_config": dict(expected_journal_config),
        "worker_id": worker_id,
        "worker_incarnation": worker_incarnation,
        "recipe_sha256": config.sha256,
    })
    raw = _canonical(body)
    if len(raw) > _MAX_BOOTSTRAP_BYTES:
        raise ValueError("worker bootstrap payload exceeds its 64 KiB bound")
    return raw


def _decode_worker_bootstrap(raw: bytes) -> dict[str, Any]:
    if type(raw) is not bytes or not 0 < len(raw) <= _MAX_BOOTSTRAP_BYTES:
        raise ValueError("worker bootstrap bytes exceed the configured bound")
    body = json.loads(raw)
    base_identity_fields = {
        "schema", "worker_ids", "factories", "worker_journal_config", "model_config",
        "group_size", "max_new_tokens", "eos_token_id", "sampler_max_group_size",
        "sampler_max_prompt_tokens", "sampler_max_new_tokens", "sampler_max_group_action_tokens",
        "sampler_max_estimated_kv_bytes", "sampler_max_output_buffer_bytes",
        "trainer_dp_world_size", "lease_seconds", "rpc_timeout_seconds",
        "child_start_timeout_seconds", "child_stop_timeout_seconds", "max_install_state_bytes",
    }
    schema = body.get("schema") if type(body) is dict else None
    if schema == "schema4-sampler-process-pool-config-v1":
        identity_fields = base_identity_fields
    elif schema == "schema4-sampler-process-pool-replica8-v1":
        identity_fields = base_identity_fields | {"trainer_topology_variant"}
    elif schema == "schema4-sampler-process-pool-shadow-v2":
        identity_fields = base_identity_fields | {"shadow_profile"}
    elif schema == "schema4-sampler-process-pool-cuda-full152-v1":
        identity_fields = base_identity_fields | {"trainer_topology_variant", "shadow_profile", "cuda_full152_profile"}
    else:
        raise ValueError("worker bootstrap install profile/schema is unsupported")
    required = identity_fields | {
        "expected_journal_config", "worker_id", "worker_incarnation", "recipe_sha256",
    }
    if (type(body) is not dict or set(body) != required or _canonical(body) != raw):
        raise ValueError("worker bootstrap schema or canonical encoding mismatch")
    identity_body = {key: body[key] for key in identity_fields}
    if hashlib.sha256(_canonical(identity_body)).hexdigest() != body["recipe_sha256"]:
        raise ValueError("worker bootstrap config digest mismatch")
    typed_pool = build_schema4_sampler_pool(_canonical(identity_body).decode())
    if typed_pool.config.identity_dict() != identity_body:
        raise ValueError("worker bootstrap config does not round-trip through its typed recipe")
    if (type(body["worker_ids"]) is not list or body["worker_id"] not in body["worker_ids"]
            or type(body["worker_incarnation"]) is not str or not body["worker_incarnation"]
            or len(body["worker_incarnation"].encode()) > 256
            or type(body["factories"]) is not dict
            or set(body["factories"]) != {"journal_factory", "model_factory", "prompt_resolver", "reward_function"}
            or type(body["worker_journal_config"]) is not dict
            or type(body["expected_journal_config"]) is not dict
            or type(body["model_config"]) is not dict):
        raise ValueError("worker bootstrap typed field shapes mismatch")
    if schema in {"schema4-sampler-process-pool-shadow-v2", "schema4-sampler-process-pool-cuda-full152-v1"}:
        profile = body["shadow_profile"]
        if type(profile) is not dict or set(profile) != {
                "staging_root", "max_model_state_bytes", "max_two_actor_resident_bytes",
                "max_generation_bytes", "chunk_bytes", "lock_timeout_seconds"}:
            raise ValueError("worker shadow profile shape mismatch")
    if schema == "schema4-sampler-process-pool-cuda-full152-v1":
        cp = body["cuda_full152_profile"]
        if type(cp) is not dict or set(cp) != {"schema", "factory_spec", "node_context_contract", "staging_root",
                "max_model_state_bytes", "max_two_actor_resident_bytes", "max_generation_bytes", "chunk_bytes", "lock_timeout_seconds"}:
            raise ValueError("worker CUDA profile shape mismatch")
    return body


def _build_worker_from_bootstrap_model(model_factory, model_config, *, expected_model_config_sha256: str,
        worker_id: str, incarnation: str, seed: int, group_size: int,
        max_new_tokens: int, eos_token_id: int, cuda_profile=None, node_context=None):
    """Keep CPU defaults; CUDA allocation exists only under full152 child profile."""
    if cuda_profile is None:
        bootstrap_model = model_factory(model_config)
        if not isinstance(bootstrap_model, torch.nn.Module):
            raise TypeError("worker model factory did not return a torch module")
        if any(parameter.device.type != "cpu" for parameter in bootstrap_model.parameters()):
            raise ValueError("C2 worker pool is CPU-only")
    else:
        if node_context is None:
            raise RuntimeError("CUDA child cannot allocate before verified NodeContext")
        node_context.assert_current()
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            raise RuntimeError("CUDA sampler child must not join learner NCCL")
        if (not torch.cuda.is_available() or torch.cuda.device_count() < 1
                or torch.cuda.current_device() != 0):
            raise RuntimeError("CUDA sampler requires managed visible cuda:0")
        bootstrap_model = model_factory(model_config, factory_spec=cuda_profile["factory_spec"])
        if not isinstance(bootstrap_model, torch.nn.Module):
            raise TypeError("CUDA worker model factory did not return a torch module")
        params = tuple(bootstrap_model.parameters())
        state_bytes = sum(param.numel() * param.element_size() for param in params)
        if (not params or any(param.device != torch.device("cuda:0") or param.dtype != torch.float32
                              for param in params)
                or state_bytes > cuda_profile["max_model_state_bytes"]):
            raise ValueError("CUDA child model violates FP32/device/state cap")
        if 2 * state_bytes > cuda_profile["max_two_actor_resident_bytes"]:
            raise ValueError("bootstrap copy plus DCP shadow exceeds the two-actor resident cap")
        del params
        node_context.assert_current()
    if model_config_sha256(bootstrap_model) != expected_model_config_sha256:
        raise ValueError("worker model config SHA differs from immutable journal")
    worker = NativeRolloutWorker(worker_id, bootstrap_model, seed=seed,
        group_size=group_size, max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id, worker_incarnation=incarnation)
    del bootstrap_model
    if cuda_profile is not None:
        # Keep startup unactivated: step-0 DCP shadow install creates the sampler.
        worker._posttrain_node_context = node_context
    worker_model_sha = model_config_sha256(worker.model)
    if worker_model_sha != expected_model_config_sha256:
        raise ValueError("worker-owned model config SHA differs from immutable journal")
    return worker, worker_model_sha


def _worker_process_main(connection, *, bootstrap_packet: bytes, worker_id: str,
                         incarnation: str, stop_event) -> None:
    """Spawn target; safe startup failures expose only stage and exception type."""
    journal = None
    stage = "bootstrap_decode"
    # Select only the transport framing from this untrusted hint. Full schema,
    # identity, and recipe validation still happens in _decode_worker_bootstrap.
    try:
        bootstrap_hint = json.loads(bootstrap_packet)
        shadow_wire = (type(bootstrap_hint) is dict
            and bootstrap_hint.get("schema") in {"schema4-sampler-process-pool-shadow-v2",
                "schema4-sampler-process-pool-cuda-full152-v1"})
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        shadow_wire = False
    try:
        config = _decode_worker_bootstrap(bootstrap_packet)
        if (config["worker_id"] != worker_id
                or config["worker_incarnation"] != incarnation):
            raise ValueError("bootstrap packet does not match the spawn identity")
        node_context = None
        cuda_profile = config.get("cuda_full152_profile")
        if config.get("schema") == "schema4-sampler-process-pool-cuda-full152-v1":
            stage = "node_context"
            from yuformer_posttrain_control.runtime_context import require_node_context
            node_context = require_node_context(cuda_profile["node_context_contract"])
            node_context.assert_current()
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                raise RuntimeError("CUDA sampler process must not join NCCL")
        stage = "source_bindings"
        pins = config["factories"]
        journal_factory = _resolve_source_bound(pins["journal_factory"]["selector"],
                                                 pins["journal_factory"]["module_file_sha256"])
        model_factory = _resolve_source_bound(pins["model_factory"]["selector"],
                                              pins["model_factory"]["module_file_sha256"])
        prompt_resolver = _resolve_source_bound(pins["prompt_resolver"]["selector"],
                                                 pins["prompt_resolver"]["module_file_sha256"])
        reward_function = _resolve_source_bound(pins["reward_function"]["selector"],
                                                pins["reward_function"]["module_file_sha256"])
        stage = "journal_open"
        journal = journal_factory(config["worker_journal_config"])
        expected_journal = config["expected_journal_config"]
        if (not isinstance(journal, RolloutJournal) or journal.owner or journal.schema_version != 4
                or _canonical(journal.config) != _canonical(expected_journal)
                or journal.config.get("workers") != sorted(config["worker_ids"])):
            raise ValueError("worker journal factory returned an incompatible non-owner schema-4 journal")
        stage = "model_build"
        worker, worker_model_sha = _build_worker_from_bootstrap_model(
            model_factory, config["model_config"],
            expected_model_config_sha256=journal.config.get("model_config_sha256"),
            worker_id=worker_id, incarnation=incarnation,
            seed=int.from_bytes(os.urandom(8), "big"),
            group_size=config["group_size"],
            max_new_tokens=config["max_new_tokens"],
            eos_token_id=config["eos_token_id"],
            cuda_profile=cuda_profile, node_context=node_context)
        ready_packet = _control_packet("READY", worker_id, incarnation,
            model_sha=worker_model_sha)
        if config["schema"] in {"schema4-sampler-process-pool-shadow-v2", "schema4-sampler-process-pool-cuda-full152-v1"}:
            _send_pipe_bytes_until(connection, ready_packet,
                deadline=time.monotonic() + float(config["child_start_timeout_seconds"]))
        else:
            connection.send_bytes(ready_packet)
        limits = SamplerLimits(max_group_size=config["sampler_max_group_size"],
            max_prompt_tokens=config["sampler_max_prompt_tokens"],
            max_new_tokens=config["sampler_max_new_tokens"],
            max_group_action_tokens=config["sampler_max_group_action_tokens"],
            max_estimated_kv_bytes=config["sampler_max_estimated_kv_bytes"],
            max_output_buffer_bytes=config["sampler_max_output_buffer_bytes"])
        import asyncio
        service_kwargs = {
            "sampler_limits": limits,
            "prompt_resolver": prompt_resolver,
            "reward_function": reward_function,
            "stop_event": stop_event,
            "lease_seconds": config["lease_seconds"],
        }
        if config["schema"] in {"schema4-sampler-process-pool-shadow-v2", "schema4-sampler-process-pool-cuda-full152-v1"}:
            profile = config["shadow_profile"]
            worker_root = (Path(profile["staging_root"])
                / hashlib.sha256(worker_id.encode()).hexdigest() / incarnation)
            from .schema4_sampler_pool import WorkerFactoryPin
            if config["schema"] == "schema4-sampler-process-pool-cuda-full152-v1":
                from .schema4_shadow_dcp_installer import CudaFull152InstallProfile
                cp = config["cuda_full152_profile"]
                service_kwargs.update(install_mode="cuda_full152_v1",
                    model_factory_pin=WorkerFactoryPin(**pins["model_factory"]),
                    model_config=config["model_config"], factory_spec=cp["factory_spec"],
                    node_context=node_context,
                    shadow_profile=CudaFull152InstallProfile(staging_root=str(worker_root),
                        max_model_state_bytes=cp["max_model_state_bytes"],
                        max_two_actor_resident_bytes=cp["max_two_actor_resident_bytes"],
                        max_generation_bytes=cp["max_generation_bytes"],
                        chunk_bytes=cp["chunk_bytes"],lock_timeout_seconds=cp["lock_timeout_seconds"]),
                    pipe_send_timeout_seconds=config["rpc_timeout_seconds"])
            else:
                from .schema4_shadow_dcp_installer import ShadowCPUInstallProfile
                service_kwargs.update(install_mode="shadow_cpu_v2",
                    model_factory_pin=WorkerFactoryPin(**pins["model_factory"]),
                    model_config=config["model_config"],
                    shadow_profile=ShadowCPUInstallProfile(staging_root=str(worker_root),
                        max_model_state_bytes=profile["max_model_state_bytes"],
                        max_two_actor_resident_bytes=profile["max_two_actor_resident_bytes"],
                        max_generation_bytes=profile["max_generation_bytes"],
                        chunk_bytes=profile["chunk_bytes"],lock_timeout_seconds=profile["lock_timeout_seconds"]),
                    pipe_send_timeout_seconds=config["rpc_timeout_seconds"])
            if node_context is not None:
                service_kwargs["node_context"] = node_context
        asyncio.run(serve_schema4_sampler_worker(connection, worker=worker, journal=journal,
            **service_kwargs))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        try:
            safe_type = type(exc).__name__
            if (type(safe_type) is not str or not safe_type.isascii()
                    or not safe_type.replace("_", "").isalnum() or len(safe_type) > 64):
                safe_type = "UnknownError"
            failed_packet = _control_packet("START_FAILED", worker_id, incarnation,
                stage=stage, error_type=safe_type)
            config_value = locals().get("config")
            timeout = (config_value.get("child_start_timeout_seconds", 30.0)
                if isinstance(config_value, dict) else 30.0)
            if shadow_wire:
                _send_pipe_bytes_until(connection, failed_packet,
                    deadline=time.monotonic() + float(timeout))
            else:
                connection.send_bytes(failed_packet)
        except BaseException:
            pass
        raise
    finally:
        if journal is not None:
            journal.close()
        connection.close()


class ShadowDCPInstallRefused(RuntimeError):
    """A request-bound worker refusal; the journal head remains fenced."""

    def __init__(self, refusals):
        self.refusals = tuple(refusals)
        # The coordinator already validated every field and hard-bounded these
        # records. Preserve stage/reason/type for the owner without serializing
        # exception text, paths, or data payloads.
        summary = [{key: row[key] for key in (
            "worker_id", "stage", "reason_code", "error_type")}
            for row in self.refusals]
        super().__init__("shadow sampler DCP install refused: "
            + _canonical(summary).decode("utf-8"))


class PipeShadowDCPInstallCoordinator:
    """Manifest-bound, bounded Pipe coordinator for the opt-in shadow-v2 mode."""

    def __init__(self, *, journal: RolloutJournal, worker_connections: Mapping[str, Any],
            config: Schema4SamplerPoolConfig, timeout_seconds: float):
        if (not isinstance(journal, RolloutJournal) or journal.schema_version != 4
                or not journal.owner or config.install_mode not in {"shadow_cpu_v2", "cuda_full152_v1"}
                or set(worker_connections) != set(config.worker_ids)):
            raise ValueError("shadow coordinator requires the owner schema-v4 journal and exact typed roster")
        self.journal = journal
        self.worker_connections = dict(worker_connections)
        self.config = config
        self.timeout_seconds = float(timeout_seconds)
        self._io_lock = threading.Lock()

    def _verify_response(self, raw: bytes, *, request_bytes: bytes, request: DCPInstallRequest):
        try:
            body = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("shadow worker response is not JSON") from exc
        if (type(body) is not dict or _canonical(body) != raw
                or body.get("schema") != _SHADOW_WIRE_SCHEMA):
            raise ValueError("shadow worker response schema/canonical bytes mismatch")
        if body.get("status") == "REFUSED":
            required = {"schema", "status", "worker_id", "worker_incarnation",
                "request_sha256", "stage", "reason_code", "error_type"}
            if (set(body) != required or body["worker_id"] != request.worker_id
                    or body["worker_incarnation"] != request.worker_incarnation
                    or body["request_sha256"] != hashlib.sha256(request_bytes).hexdigest()
                    or body["stage"] not in {"request_decode", "preflight", "file_stage",
                        "factory_source", "state_budget", "model_factory",
                        "dcp_load_shadow", "weight_digest", "sampler_activation",
                        "stage_cleanup"}
                    or body["reason_code"] not in {"invalid_install_request", "stale_binding",
                        "deadline_expired", "generation_rejected", "factory_source_rejected",
                        "state_budget_rejected", "model_factory_rejected",
                        "dcp_load_failed", "weight_digest_mismatch",
                        "sampler_activation_rejected", "stage_cleanup_rejected",
                        "install_contract_rejected"}
                    or type(body["error_type"]) is not str
                    or not body["error_type"].isascii()
                    or not body["error_type"].replace("_", "").isalnum()
                    or not 1 <= len(body["error_type"]) <= 64):
                raise ValueError("shadow refusal does not bind the exact request/incarnation")
            return body
        required = {"schema", "status", "worker_id", "worker_incarnation", "sync_epoch",
            "policy_head_sha256", "checkpoint_manifest_sha256", "observed_weight_sha256",
            "sampler_contract_sha256", "request_sha256"}
        if (set(body) != required or body["status"] != "ACK"
                or body["worker_id"] != request.worker_id
                or body["worker_incarnation"] != request.worker_incarnation
                or body["sync_epoch"] != request.sync_epoch
                or body["policy_head_sha256"] != request.policy_head_sha256
                or body["checkpoint_manifest_sha256"] != request.checkpoint_manifest_sha256
                or body["request_sha256"] != hashlib.sha256(request_bytes).hexdigest()):
            raise ValueError("shadow ACK differs from the exact install request")
        for key in ("observed_weight_sha256", "sampler_contract_sha256"):
            _canonical_sha(body[key], key)
        return body

    def __call__(self, *, transaction_id, generation_path, manifest,
            checkpoint_manifest_sha256):
        from .schema4_shadow_dcp_installer import (
            ShadowDCPInstallRequestV2, _read_marker_bounded,
        )
        from .schema4_shadow_dcp_stage import _manifest_rows, MARKER_NAME

        with self._io_lock:
            tx = self.journal.dcp_checkpoint_transaction(transaction_id)
            bridge = self.journal.dcp_bridge_state()
            pending = tx is not None and tx["state"] == "INSTALL_PENDING"
            reinstall = (tx is not None and tx["state"] == "ACTIVE"
                and bridge["state"] == "RECOVERING"
                and bridge["generation_id"] == tx["generation_id"]
                and bridge["manifest_sha256"] == tx["manifest_sha"]
                and bridge["step"] == tx["expected_post_step"])
            if (tx is None or not (pending or reinstall)
                    or not isinstance(manifest, dict)
                    or tx["generation_id"] != manifest.get("generation_id")
                    or tx["manifest_sha"] != checkpoint_manifest_sha256
                    or manifest.get("manifest_sha256") != checkpoint_manifest_sha256):
                raise ValueError("shadow install request differs from the pending durable journal head")
            head = self.journal.sampler_policy_head()
            if head["actor_weight_sha256"] != tx["actor_weight_sha"]:
                raise ValueError("shadow DCP actor SHA differs from the journal head")
            max_files = MAX_CUDA_FILES if self.config.install_mode == "cuda_full152_v1" else MAX_FILES
            rows, _ = _manifest_rows(manifest, max_total_bytes=self.config.shadow_max_generation_bytes,
                max_files=max_files)
            if manifest["trainer_step"] != tx["expected_post_step"]:
                raise ValueError("shadow manifest step differs from the journal transaction")
            source = Path(generation_path)
            if (not source.is_absolute() or source.is_symlink() or not source.is_dir()
                    or source.resolve(strict=True) != source
                    or source.name != f"generation-{tx['generation_id']}" ):
                raise ValueError("shadow DCP source path is not the exact normalized generation")
            marker = _read_marker_bounded(source / MARKER_NAME)
            marker_sha = hashlib.sha256(marker).hexdigest()
            if marker_sha != tx["marker_sha"]:
                raise ValueError("shadow DCP marker bytes differ from the owner journal pin")

            deadline = time.monotonic() + self.timeout_seconds
            requests = {}
            responses = {}
            for worker in sorted(self.worker_connections):
                if time.monotonic() >= deadline:
                    raise TimeoutError("shadow install deadline expired while sending requests")
                binding = self.journal.worker_binding(worker)
                request = DCPInstallRequest(
                    transaction_id=transaction_id, generation_id=tx["generation_id"],
                    generation_path=str(source),
                    checkpoint_manifest_sha256=checkpoint_manifest_sha256,
                    worker_id=worker, worker_incarnation=binding["incarnation"],
                    sync_epoch=binding["sync_epoch"],
                    policy_head_sha256=head["policy_head_sha256"],
                )
                envelope = ShadowDCPInstallRequestV2.from_manifest(
                    request, manifest, marker_sha, max_files=max_files)
                raw = envelope.encode()
                if len(raw) > _SHADOW_MAX_CONTROL_BYTES:
                    raise ValueError("shadow install envelope exceeds the configured Pipe bound")
                _send_pipe_bytes_until(self.worker_connections[worker], raw,
                    deadline=deadline)
                requests[worker] = (request, raw)
            for worker in sorted(self.worker_connections):
                connection = self.worker_connections[worker]
                request, sent = requests[worker]
                raw = _recv_pipe_bytes_until(connection,
                    max_bytes=_SHADOW_MAX_CONTROL_BYTES, deadline=deadline)
                response = self._verify_response(raw, request_bytes=sent, request=request)
                responses[worker] = response
            refusals = [dict(worker_id=worker, stage=response["stage"],
                    reason_code=response["reason_code"], error_type=response["error_type"])
                for worker, response in responses.items() if response["status"] == "REFUSED"]
            if refusals:
                # Every worker reply has been drained, so a whole callback retry
                # cannot misread an old ACK as the next request's response.
                raise ShadowDCPInstallRefused(refusals)
            acknowledgements = {}
            for worker, response in responses.items():
                if (response["observed_weight_sha256"] != tx["actor_weight_sha"]
                        or response["sampler_contract_sha256"] != head["sampler_contract_sha256"]):
                    raise ValueError("shadow worker ACK digest differs from the committed journal head")
                acknowledgements[worker] = {key: response[key] for key in (
                    "worker_id", "worker_incarnation", "sync_epoch", "policy_head_sha256",
                    "checkpoint_manifest_sha256", "observed_weight_sha256", "sampler_contract_sha256")}
            return acknowledgements

    def worker_status(self, worker_id: str) -> dict[str, Any]:
        """Bounded local diagnostic used by owner/tests; not an install ACK."""
        with self._io_lock:
            if worker_id not in self.worker_connections:
                raise ValueError("unknown shadow worker")
            binding = self.journal.worker_binding(worker_id)
            nonce = secrets.token_hex(16)
            request = {"schema": _SHADOW_CONTROL_SCHEMA, "operation": "STATUS",
                "worker_id": worker_id, "worker_incarnation": binding["incarnation"],
                "nonce": nonce}
            raw_request = _canonical(request)
            connection = self.worker_connections[worker_id]
            deadline = time.monotonic() + self.timeout_seconds
            _send_pipe_bytes_until(connection, raw_request,
                deadline=deadline)
            raw = _recv_pipe_bytes_until(connection, max_bytes=4096,
                deadline=deadline)
            response = json.loads(raw)
            required = {"schema", "operation", "worker_id", "worker_incarnation", "nonce",
                "policy_head_sha256", "actor_weight_sha256", "sync_epoch", "transaction_id",
                "generation_id", "manifest_sha256", "observed_actual_weight_sha256",
                "rng_state_sha256", "sampler_generation",
                "terminal", "cursor", "generated_tokens", "terminated_responses"}
            if (type(response) is not dict or set(response) != required
                    or _canonical(response) != raw
                    or response["schema"] != _SHADOW_CONTROL_SCHEMA
                    or response["operation"] != "STATUS_ACK"
                    or response["worker_id"] != worker_id
                    or response["worker_incarnation"] != binding["incarnation"]
                    or response["nonce"] != nonce or type(response["terminal"]) is not bool
                    or type(response["sampler_generation"]) is not int
                    or response["sampler_generation"] < 0
                    or type(response["rng_state_sha256"]) is not str
                    or len(response["rng_state_sha256"]) != 64
                    or any(c not in _SHA_CHARS for c in response["rng_state_sha256"])
                    or type(response["observed_actual_weight_sha256"]) is not str
                    or len(response["observed_actual_weight_sha256"]) != 64
                    or any(c not in _SHA_CHARS for c in response["observed_actual_weight_sha256"])
                    or any(type(response[key]) is not int or response[key] < 0
                        for key in ("cursor", "generated_tokens", "terminated_responses"))):
                raise ValueError("shadow worker status response is malformed or stale")
            return response

    def close(self) -> None:
        """Pipe endpoints remain owned and closed by Schema4SamplerPool."""
        return None


class Schema4SamplerPool:
    """Lazy owned process roster, install callback, and explicit cleanup."""
    def __init__(self, config: Schema4SamplerPoolConfig):
        if not isinstance(config, Schema4SamplerPoolConfig):
            raise TypeError("typed schema-4 sampler pool config required")
        self.config = config
        self._processes: dict[str, Any] = {}
        self._connections: dict[str, Any] = {}
        self._events: dict[str, Any] = {}
        self._incarnations: dict[str, str] = {}
        self._coordinator: PipeDCPInstallCoordinator | PipeShadowDCPInstallCoordinator | None = None
        self._journal: RolloutJournal | None = None
        self._terminal = False
        self.failed_exitcodes: dict[str, int] = {}
        self.stage_cleanup_errors: dict[str, str] = {}

    def worker_incarnations(self, *, journal: RolloutJournal, trainer) -> Mapping[str, str]:
        if self._terminal:
            raise RuntimeError("sampler pool is terminal")
        if self.config.trainer_topology_variant in {"replica8_shard1_v1", "hsdp2x4_cuda_child_v1"}:
            import torch.distributed as dist
            parallelism = getattr(getattr(trainer, "config", None), "parallelism", None)
            replicate, shard = ((8, 1) if self.config.trainer_topology_variant == "replica8_shard1_v1" else (2, 4))
            if (not dist.is_available() or not dist.is_initialized()
                    or dist.get_world_size() != 8 or dist.get_rank() != 0
                    or getattr(parallelism, "data_parallel_replicate_degree", None) != replicate
                    or getattr(parallelism, "data_parallel_shard_degree", None) != shard
                    or getattr(parallelism, "tensor_parallel_degree", None) != 1
                    or getattr(parallelism, "context_parallel_degree", None) != 1
                    or getattr(parallelism, "pipeline_parallel_degree", None) != 1
                    or getattr(parallelism, "expert_parallel_degree", None) != 1
                    or getattr(parallelism, "spmd_backend", None) != "partial_dtensor"):
                raise ValueError("sampler pool requires the actual sealed eight-rank topology")
        if not isinstance(journal, RolloutJournal) or journal.schema_version != 4 or not journal.owner:
            raise ValueError("pool startup requires the real owner schema-4 journal")
        if set(journal.config["workers"]) != set(self.config.worker_ids):
            raise ValueError("typed process roster differs from immutable journal worker roster")
        bridge = journal.dcp_bridge_state()
        bridge_state = bridge.get("state")
        if bridge_state not in ("EMPTY", "RECOVERING", "INSTALL_PENDING"):
            raise ValueError("owned pool startup requires EMPTY bootstrap or a fenced durable restore")
        if bridge_state == "EMPTY" and journal.meta("version") != journal.config["base_version"]:
            raise ValueError("fresh owned pool version differs from immutable journal base")
        restoring = bridge_state in ("RECOVERING", "INSTALL_PENDING")
        resume = journal.active_dcp_resume_context() if restoring else None
        if restoring:
            cursor = journal.meta("dispatch_next_update")
            tx = None if resume is None else journal.dcp_checkpoint_transaction(resume["transaction_id"])
            if (resume is None or resume["state"] != bridge_state
                    or tx is None
                    or tx["state"] not in ("ACTIVE", "INSTALL_PENDING")
                    or tx["generation_id"] != resume["generation_id"]
                    or tx["manifest_sha"] != resume["manifest_sha256"]
                    or tx["expected_post_step"] != resume["step"]
                    or journal.meta("dcp_durable_step") != resume["step"]
                    or trainer.step != resume["step"]
                    or not resume["manifest_sha256"]):
                raise ValueError("owned pool recovery requires the exact journal-selected DCP step and manifest")
            if bridge_state == "RECOVERING":
                if tx["state"] == "ACTIVE" and resume["step"] != cursor:
                    raise ValueError("active-head reinstall must preserve the committed dispatch cursor")
                if tx["state"] == "INSTALL_PENDING" and resume["step"] not in (cursor, cursor + 1):
                    raise ValueError("marker-complete pending generation is not adjacent to the cursor")
            if bridge_state == "INSTALL_PENDING" and resume["step"] not in (cursor, cursor + 1):
                raise ValueError("pending durable restore is not adjacent to the unadvanced dispatch cursor")
        old_bindings = {}
        for worker_id in self.config.worker_ids:
            try:
                old_bindings[worker_id] = journal.worker_binding(worker_id)
            except ValueError:
                if restoring:
                    raise ValueError("recovery refuses missing historical worker binding")
                old_bindings[worker_id] = None
        if self._processes:
            raise RuntimeError("process pool startup is exactly once")
        self._journal = journal
        # Bind each new process incarnation before it can observe the journal
        # service loop. During recovery this advances the persisted sync epoch
        # and invalidates every old lease/ACK before a worker can receive a
        # DCP reinstall request.
        for worker_id in self.config.worker_ids:
            prior = old_bindings[worker_id]
            if prior is None:
                if restoring:
                    raise ValueError("recovery cannot manufacture a missing worker epoch")
                epoch = 1
            else:
                if (type(prior["sync_epoch"]) is not int or prior["sync_epoch"] < 1
                        or not isinstance(prior["incarnation"], str) or not prior["incarnation"]):
                    raise ValueError("pool restart refuses a malformed historical worker epoch")
                if not restoring and (bridge_state != "EMPTY" or any(prior[name] is not None
                        for name in ("policy_head_sha", "version", "weights", "sampler_contract_sha",
                                     "acknowledged_epoch"))):
                    raise ValueError("fresh pool may rotate only an unacknowledged empty-head binding")
                epoch = prior["sync_epoch"] + 1
            journal.register_sampler_worker(worker_id,
                incarnation=secrets.token_hex(32), sync_epoch=epoch)
            self._incarnations[worker_id] = journal.worker_binding(worker_id)["incarnation"]
        ctx = mp.get_context("spawn")
        try:
            for worker_id in self.config.worker_ids:
                incarnation = self._incarnations[worker_id]
                bootstrap_packet = _encode_worker_bootstrap(self.config,
                    expected_journal_config=journal.config,
                    worker_id=worker_id, worker_incarnation=incarnation)
                parent_conn, child_conn = ctx.Pipe(duplex=True)
                stop_event = ctx.Event()
                process = ctx.Process(target=_worker_process_main, kwargs={
                    "connection": child_conn, "bootstrap_packet": bootstrap_packet,
                    "worker_id": worker_id, "incarnation": incarnation,
                    "stop_event": stop_event,
                }, name=f"yuformer-schema4-{worker_id}", daemon=False)
                process.start()
                child_conn.close()
                self._processes[worker_id] = process
                self._connections[worker_id] = parent_conn
                self._events[worker_id] = stop_event
                self._incarnations[worker_id] = incarnation
            deadline = time.monotonic() + self.config.child_start_timeout_seconds
            for worker_id in self.config.worker_ids:
                conn = self._connections[worker_id]
                if self.config.install_mode == "shadow_cpu_v2":
                    raw = _recv_pipe_bytes_until(conn, max_bytes=_MAX_CONTROL_BYTES,
                        deadline=deadline)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not conn.poll(remaining):
                        raise TimeoutError("sampler child startup deadline expired")
                    raw = conn.recv_bytes(_MAX_CONTROL_BYTES)
                packet = json.loads(raw)
                common = {"schema", "kind", "worker_id", "worker_incarnation"}
                if (not isinstance(packet, dict) or not common.issubset(packet)
                        or packet["schema"] != "schema4-sampler-pool-control-v1"
                        or packet["worker_id"] != worker_id
                        or packet["worker_incarnation"] != self._incarnations[worker_id]
                        or _canonical(packet) != raw):
                    raise RuntimeError("sampler worker startup identity/config ACK mismatch")
                if packet["kind"] == "START_FAILED":
                    if set(packet) != common | {"stage", "error_type"}:
                        raise RuntimeError("sampler worker startup failure packet schema mismatch")
                    raise RuntimeError(f"sampler worker startup failed at {packet['stage']} ({packet['error_type']})")
                if (packet["kind"] != "READY"
                        or set(packet) != common | {"model_config_sha256"}
                        or packet["model_config_sha256"] != journal.config["model_config_sha256"]):
                    raise RuntimeError("sampler worker startup identity/config ACK mismatch")
            if self.config.install_mode in {"shadow_cpu_v2", "cuda_full152_v1"}:
                self._coordinator = PipeShadowDCPInstallCoordinator(journal=journal,
                    worker_connections=self._connections, config=self.config,
                    timeout_seconds=self.config.rpc_timeout_seconds)
            else:
                self._coordinator = PipeDCPInstallCoordinator(journal=journal,
                    worker_connections=self._connections,
                    timeout_seconds=self.config.rpc_timeout_seconds)
            return dict(self._incarnations)
        except BaseException as startup_error:
            try:
                self.close()
            except BaseException as cleanup_error:
                if hasattr(startup_error, "add_note"):
                    startup_error.add_note(
                        f"sampler startup cleanup also failed: {type(cleanup_error).__name__}; "
                        f"worker exit codes={self.failed_exitcodes}")
            raise

    def install_checkpoint(self, *, transaction_id, generation_path, manifest,
                           checkpoint_manifest_sha256):
        if self._terminal or self._coordinator is None:
            raise RuntimeError("sampler process pool is not started or is terminal")
        if not isinstance(manifest, dict) or manifest.get("generation_id") is None:
            raise ValueError("verified DCP manifest is required")
        try:
            return self._coordinator(transaction_id=transaction_id,
                generation_path=generation_path, manifest=manifest,
                checkpoint_manifest_sha256=checkpoint_manifest_sha256)
        except ShadowDCPInstallRefused:
            # Worker refusal is typed and request-bound; every response was
            # drained, old actors remain usable, and the journal stays fenced.
            # A caller may retry the same durable transaction after diagnosis.
            raise
        except BaseException:
            self._terminal = True
            raise

    def worker_status(self, worker_id: str) -> dict[str, Any]:
        if (self._terminal or self.config.install_mode not in {"shadow_cpu_v2", "cuda_full152_v1"}
                or not isinstance(self._coordinator, PipeShadowDCPInstallCoordinator)):
            raise RuntimeError("bounded worker status is available only for a live shadow-v2 pool or CUDA full152 pool")
        process = self._processes.get(worker_id)
        if process is None or not process.is_alive():
            raise RuntimeError("shadow worker process is not alive")
        try:
            return self._coordinator.worker_status(worker_id)
        except BaseException:
            # A timed-out status response may arrive late on the shared Pipe.
            # Do not reuse that endpoint for a later install/ACK exchange.
            self._terminal = True
            raise

    def close(self) -> None:
        """Bounded shutdown; any surviving child makes the pool terminal."""
        previous_failure = getattr(self, '_cleanup_failure', None)
        if previous_failure is not None:
            raise previous_failure
        try:
            if self._terminal and not self._processes:
                return
            for event in self._events.values():
                event.set()
            deadline = time.monotonic() + self.config.child_stop_timeout_seconds
            for process in self._processes.values():
                process.join(max(0.0, deadline - time.monotonic()))
            alive = [worker for worker, process in self._processes.items() if process.is_alive()]
            for worker in alive:
                self._processes[worker].terminate()
            kill_deadline = time.monotonic() + 2.0
            for worker in alive:
                self._processes[worker].join(max(0.0, kill_deadline - time.monotonic()))
            stubborn = [worker for worker, process in self._processes.items() if process.is_alive()]
            for worker in stubborn:
                self._processes[worker].kill()
            final_deadline = time.monotonic() + 2.0
            for worker in stubborn:
                self._processes[worker].join(max(0.0, final_deadline - time.monotonic()))
            surviving = [worker for worker, process in self._processes.items() if process.is_alive()]
            failed_exits = {worker: process.exitcode for worker, process in self._processes.items()
                            if process.exitcode not in (0, None)}
            self.failed_exitcodes = dict(failed_exits)
            pipe_close_errors = []
            for conn in self._connections.values():
                try:
                    conn.close()
                except OSError as exc:
                    pipe_close_errors.append(exc)
            coordinator_close_error = None
            if self._coordinator is not None:
                try:
                    self._coordinator.close()
                except BaseException as exc:
                    coordinator_close_error = exc
            self._terminal = True
            if surviving:
                raise SamplerPoolCleanupError('children_survived', failed_exitcodes=self.failed_exitcodes,
                    stage_cleanup_errors=self.stage_cleanup_errors, surviving_children=len(surviving))
            if self.config.install_mode in {"shadow_cpu_v2", "cuda_full152_v1"}:
                for worker_id, incarnation in self._incarnations.items():
                    process = self._processes.get(worker_id)
                    if process is None or process.exitcode is None:
                        self.stage_cleanup_errors[worker_id] = "child exit was not verified"
                        continue
                    stage_root = (Path(self.config.shadow_staging_root)
                        / hashlib.sha256(worker_id.encode()).hexdigest() / incarnation)
                    try:
                        cleanup_empty_incarnation_stage_root(stage_root)
                    except BaseException as exc:
                        # Unknown/orphan files are retained; cleanup never recurses.
                        self.stage_cleanup_errors[worker_id] = type(exc).__name__
            handle_close_errors = []
            for process in self._processes.values():
                try:
                    process.close()
                except BaseException as exc:
                    handle_close_errors.append(exc)
            self._processes.clear()
            self._connections.clear()
            self._events.clear()
            self._incarnations.clear()
            self._coordinator = None
            if coordinator_close_error is not None:
                raise SamplerPoolCleanupError('coordinator_close_failed',
                    failed_exitcodes=self.failed_exitcodes,
                    stage_cleanup_errors=self.stage_cleanup_errors,
                    cause=coordinator_close_error) from coordinator_close_error
            if self.stage_cleanup_errors:
                raise SamplerPoolCleanupError('stage_cleanup_failed',
                    failed_exitcodes=self.failed_exitcodes, stage_cleanup_errors=self.stage_cleanup_errors)
            if failed_exits:
                raise SamplerPoolCleanupError('child_exit_failed',
                    failed_exitcodes=self.failed_exitcodes, stage_cleanup_errors=self.stage_cleanup_errors)

            if pipe_close_errors:
                raise SamplerPoolCleanupError('pipe_close_failed',
                    failed_exitcodes=self.failed_exitcodes, cause=pipe_close_errors[0])
            if handle_close_errors:
                raise SamplerPoolCleanupError('child_handle_close_failed',
                    failed_exitcodes=self.failed_exitcodes, cause=handle_close_errors[0])

        except BaseException as exc:
            self._cleanup_failure = exc
            raise


_CLEANUP_REASON_CODES = frozenset({
    'children_survived', 'stage_cleanup_failed', 'child_exit_failed',
    'coordinator_close_failed', 'child_handle_close_failed', 'pool_close_unclassified',
    'pipe_close_failed',
})


def _cleanup_safe_error_type(value):
    name = type(value).__name__ if isinstance(value, BaseException) else value
    return (name if type(name) is str and 1 <= len(name) <= 64 and name.isascii()
            and name.replace('_', '').isalnum() else 'UnknownError')


def validate_pool_cleanup_diagnostic(value):
    """Accept only fixed schema/enums/bounded numeric exit data, never messages."""
    fields = {'schema', 'reason_codes', 'error_types', 'failed_exit_codes',
              'surviving_children', 'stage_cleanup_error_count'}
    if type(value) is not dict or set(value) != fields:
        raise ValueError('invalid pool cleanup diagnostic schema')
    if value['schema'] != 'yuformer-sampler-pool-cleanup-diagnostic-v1':
        raise ValueError('invalid pool cleanup diagnostic schema')
    reasons, types, exits = value['reason_codes'], value['error_types'], value['failed_exit_codes']
    if (type(reasons) is not list or not 1 <= len(reasons) <= 7
            or any(type(code) is not str or code not in _CLEANUP_REASON_CODES for code in reasons)
            or len(set(reasons)) != len(reasons)
            or type(types) is not list or len(types) > 64
            or any(_cleanup_safe_error_type(name) != name for name in types)
            or type(exits) is not list or len(exits) > 64
            or any(type(code) is not int or not -65535 <= code <= 65535 for code in exits)
            or any(type(value[key]) is not int or not 0 <= value[key] <= 64
                   for key in ('surviving_children', 'stage_cleanup_error_count'))):
        raise ValueError('invalid bounded pool cleanup diagnostic fields')
    return dict(value, reason_codes=list(reasons), error_types=list(types), failed_exit_codes=list(exits))


class SamplerPoolCleanupError(RuntimeError):
    """Typed, fixed-field pool teardown evidence; text contains no worker paths."""
    def __init__(self, reason, *, failed_exitcodes=None, stage_cleanup_errors=None,
                 surviving_children=0, cause=None):
        failed = {} if failed_exitcodes is None else failed_exitcodes
        stages = {} if stage_cleanup_errors is None else stage_cleanup_errors
        types = ([] if cause is None else [_cleanup_safe_error_type(cause)])
        types.extend(_cleanup_safe_error_type(value) for value in stages.values())
        report = {'schema':'yuformer-sampler-pool-cleanup-diagnostic-v1',
            'reason_codes':[reason], 'error_types':sorted(set(types)),
            'failed_exit_codes':sorted(failed.values()),
            'surviving_children':surviving_children,
            'stage_cleanup_error_count':len(stages)}
        self.cleanup_diagnostic = validate_pool_cleanup_diagnostic(report)
        super().__init__('sampler pool cleanup failed: ' + _canonical(self.cleanup_diagnostic).decode())


def pool_cleanup_diagnostic(error, pool=None):
    if isinstance(error, SamplerPoolCleanupError):
        return validate_pool_cleanup_diagnostic(error.cleanup_diagnostic)
    # Preserve numeric evidence for an otherwise unclassified failure. Never
    # derive reason codes by parsing arbitrary exception text or worker paths.
    return SamplerPoolCleanupError('pool_close_unclassified',
        failed_exitcodes=getattr(pool, 'failed_exitcodes', {}),
        stage_cleanup_errors=getattr(pool, 'stage_cleanup_errors', {}),
        cause=error).cleanup_diagnostic

def make_pool_callbacks(config: Schema4SamplerPoolConfig):
    """Factory exposed to a typed Loader.Config selector; no global registry."""
    pool = config.build()
    return pool.worker_incarnations, pool.install_checkpoint, pool


def build_schema4_sampler_pool(config_json: str) -> Schema4SamplerPool:
    """Loader.Config selector: parse a fully typed, canonical pool recipe."""
    if type(config_json) is not str or not 0 < len(config_json.encode()) <= _MAX_CONFIG_BYTES:
        raise ValueError("sampler pool config JSON is outside its byte bound")
    body = json.loads(config_json)
    if type(body) is not dict or _canonical(body).decode() != config_json:
        raise ValueError("sampler pool config must be canonical JSON")
    base_expected = {
        "schema", "worker_ids", "factories", "worker_journal_config",
        "model_config", "group_size", "max_new_tokens", "eos_token_id",
        "sampler_max_group_size", "sampler_max_prompt_tokens", "sampler_max_new_tokens",
        "sampler_max_group_action_tokens", "sampler_max_estimated_kv_bytes",
        "sampler_max_output_buffer_bytes", "trainer_dp_world_size", "lease_seconds",
        "rpc_timeout_seconds", "child_start_timeout_seconds", "child_stop_timeout_seconds",
        "max_install_state_bytes",
    }
    if body.get("schema") == "schema4-sampler-process-pool-config-v1":
        expected = base_expected
        install_mode = "tiny_inplace_v1"
        profile_values = {}
    elif body.get("schema") == "schema4-sampler-process-pool-replica8-v1":
        expected = base_expected | {"trainer_topology_variant"}
        install_mode = "tiny_inplace_v1"
        if body.get("trainer_topology_variant") != "replica8_shard1_v1":
            raise ValueError("replica8 topology tag mismatch")
        profile_values = {}
    elif body.get("schema") == "schema4-sampler-process-pool-cuda-full152-v1":
        expected = base_expected | {"trainer_topology_variant", "shadow_profile", "cuda_full152_profile"}
        install_mode = "cuda_full152_v1"
        profile = body.get("shadow_profile")
        cuda_profile = body.get("cuda_full152_profile")
        if type(profile) is not dict or type(cuda_profile) is not dict:
            raise ValueError("CUDA child profile is malformed")
        if (type(profile) is not dict or set(profile) != {
                "staging_root", "max_model_state_bytes", "max_two_actor_resident_bytes",
                "max_generation_bytes", "chunk_bytes", "lock_timeout_seconds"}
                or any(profile[key] != cuda_profile.get(cuda_key) for key, cuda_key in (
                    ("staging_root", "staging_root"),
                    ("max_model_state_bytes", "max_model_state_bytes"),
                    ("max_two_actor_resident_bytes", "max_two_actor_resident_bytes"),
                    ("max_generation_bytes", "max_generation_bytes"),
                    ("chunk_bytes", "chunk_bytes"),
                    ("lock_timeout_seconds", "lock_timeout_seconds")))):
            raise ValueError("CUDA profile and shadow caps diverged")
        profile_values = {
            "shadow_staging_root": profile.get("staging_root"),
            "shadow_max_model_state_bytes": profile.get("max_model_state_bytes"),
            "shadow_max_two_actor_resident_bytes": profile.get("max_two_actor_resident_bytes"),
            "shadow_max_generation_bytes": profile.get("max_generation_bytes"),
            "shadow_chunk_bytes": profile.get("chunk_bytes"),
            "shadow_lock_timeout_seconds": profile.get("lock_timeout_seconds"),
            "cuda_full152_profile_json": _canonical(cuda_profile).decode(),
        }
    elif body.get("schema") == "schema4-sampler-process-pool-shadow-v2":
        expected = base_expected | {"shadow_profile"}
        install_mode = "shadow_cpu_v2"
        profile = body.get("shadow_profile")
        if type(profile) is not dict or set(profile) != {
                "staging_root", "max_model_state_bytes", "max_two_actor_resident_bytes",
                "max_generation_bytes", "chunk_bytes", "lock_timeout_seconds"}:
            raise ValueError("shadow sampler install profile schema mismatch")
        profile_values = {
            "shadow_staging_root": profile["staging_root"],
            "shadow_max_model_state_bytes": profile["max_model_state_bytes"],
            "shadow_max_two_actor_resident_bytes": profile["max_two_actor_resident_bytes"],
            "shadow_max_generation_bytes": profile["max_generation_bytes"],
            "shadow_chunk_bytes": profile["chunk_bytes"],
            "shadow_lock_timeout_seconds": profile["lock_timeout_seconds"],
        }
    else:
        raise ValueError("sampler pool config schema mismatch")
    if set(body) != expected:
        raise ValueError("sampler pool config schema mismatch")
    factories = body["factories"]
    if type(factories) is not dict or set(factories) != {
            "journal_factory", "model_factory", "prompt_resolver", "reward_function"}:
        raise ValueError("sampler worker factory set differs from typed schema")
    pins = {}
    for name, item in factories.items():
        if type(item) is not dict or set(item) != {"selector", "module_file_sha256"}:
            raise ValueError("sampler factory pin is malformed")
        pins[name] = WorkerFactoryPin(**item)
    config = Schema4SamplerPoolConfig(
        worker_ids=tuple(body["worker_ids"]),
        journal_factory=pins["journal_factory"], model_factory=pins["model_factory"],
        prompt_resolver=pins["prompt_resolver"], reward_function=pins["reward_function"],
        worker_journal_config_json=_canonical(body["worker_journal_config"]).decode(),
        model_config_json=_canonical(body["model_config"]).decode(),
        install_mode=install_mode,
        **profile_values,
        **{key: body[key] for key in expected - {
            "schema", "worker_ids", "factories", "worker_journal_config",
            "model_config", "shadow_profile", "cuda_full152_profile"}},
    )
    return config.build()

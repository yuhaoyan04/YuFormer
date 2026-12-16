"""Tiny-CPU schema-v4 DCP install/ACK adapter for independent sampler workers.

This adapter is intentionally bounded to regular CPU tensors at most 64 MiB.
It is not a YuFormer 1.52B shard reader, GPU installer, or production service.
The trainer-side manager remains the SQLite coordinator; worker processes open
their own non-coordinator RolloutJournal connection and use a local Pipe.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping

import torch
import torch.distributed.checkpoint as dcp

from .durable_rollouts import (
    DCP_ADMISSION_WAIT_STATES, RolloutAdmissionFenced, RolloutJournal, canonical,
)
from .online_training import NativeRolloutWorker, StaleLease, settled_thread
from .tensor_cached_sampler import (
    PolicyHead, SAMPLER_CONTRACT_SHA256, SamplerLimits, TensorCachedSampler,
    WorkerBinding, model_config_sha256,
)


INSTALL_SCHEMA = "yuformer-rl-sampler-dcp-install-v1"
MAX_INSTALL_MESSAGE_BYTES = 16 << 10
MAX_SHADOW_INSTALL_MESSAGE_BYTES = (8 << 20) + (16 << 10)
MAX_TINY_WORKER_STATE_BYTES = 64 << 20
_SHA = frozenset("0123456789abcdef")
_REFUSAL_STAGES = frozenset({
    "request_decode", "journal_preflight", "worker_binding", "policy_head",
    "generation_verify", "state_budget", "dcp_load", "weight_digest",
    "sampler_boundary", "sampler_activation",
})
_REFUSAL_CODES = frozenset({
    "invalid_install_request", "stale_binding", "deadline_expired",
    "generation_rejected", "state_budget_rejected", "dcp_load_failed",
    "weight_digest_mismatch", "sampler_activation_rejected",
    "install_contract_rejected",
})
_STATE_PREFIXES = (
    "", "core.", "module.core.", "model.core.", "module.model.core.",
    "model_parts.0.core.", "model_parts.0.module.core.",
)


def _sha(value: Any, label: str) -> str:
    if (type(value) is not str or len(value) != 64
            or any(char not in _SHA for char in value)):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return value


def _wire_bytes(value: Mapping[str, Any]) -> bytes:
    if not isinstance(value, Mapping):
        raise TypeError("sampler install packet must be a mapping")
    raw = canonical(dict(value))
    if len(raw) > MAX_INSTALL_MESSAGE_BYTES:
        raise ValueError("sampler install packet exceeds the 16 KiB wire limit")
    return raw


def _safe_error_type(exc: BaseException) -> str:
    name = type(exc).__name__
    if (not name.isascii() or not name.replace("_", "").isalnum()
            or not 1 <= len(name) <= 64):
        return "UnknownError"
    return name


def _refusal_code(stage: str, exc: BaseException) -> str:
    if stage == "request_decode":
        return "invalid_install_request"
    if isinstance(exc, StaleLease):
        return "stale_binding"
    if isinstance(exc, TimeoutError):
        return "deadline_expired"
    if stage == "generation_verify":
        return "generation_rejected"
    if stage == "state_budget":
        return "state_budget_rejected"
    if stage == "dcp_load":
        return "dcp_load_failed"
    if stage == "weight_digest":
        return "weight_digest_mismatch"
    if stage in {"sampler_boundary", "sampler_activation"}:
        return "sampler_activation_rejected"
    return "install_contract_rejected"


def _refusal_response(raw_request: bytes, *, worker_id: str, worker_incarnation: str,
                      stage: str, exc: BaseException) -> dict[str, Any]:
    if stage not in _REFUSAL_STAGES:
        stage = "journal_preflight"
    return {
        "schema": INSTALL_SCHEMA,
        "status": "REFUSED",
        "worker_id": worker_id,
        "worker_incarnation": worker_incarnation,
        "request_sha256": hashlib.sha256(raw_request).hexdigest(),
        "stage": stage,
        "reason_code": _refusal_code(stage, exc),
        "error_type": _safe_error_type(exc),
    }


class DCPInstallRefused(RuntimeError):
    """Safe refusal diagnostic; contains no exception message or local path."""

    def __init__(self, *, stage: str, reason_code: str, error_type: str):
        self.stage = stage
        self.reason_code = reason_code
        self.error_type = error_type
        super().__init__(f"sampler DCP install refused at {stage} ({reason_code}; {error_type})")


def _raise_if_refused(response: Mapping[str, Any]) -> Mapping[str, Any]:
    if response.get("status") == "REFUSED":
        raise DCPInstallRefused(stage=response["stage"], reason_code=response["reason_code"],
            error_type=response["error_type"])
    return response


def _decode_install_response(raw: bytes, request: DCPInstallRequest) -> dict[str, Any]:
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_INSTALL_MESSAGE_BYTES:
        raise ValueError("sampler DCP install response exceeds its bound")
    try:
        body = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("sampler DCP install response is not JSON") from exc
    if not isinstance(body, dict) or canonical(body) != raw or body.get("schema") != INSTALL_SCHEMA:
        raise ValueError("sampler DCP install response schema/canonical encoding mismatch")
    if body.get("status") == "REFUSED":
        required = {"schema", "status", "worker_id", "worker_incarnation", "request_sha256",
                    "stage", "reason_code", "error_type"}
        if (set(body) != required or body.get("worker_id") != request.worker_id
                or body.get("worker_incarnation") != request.worker_incarnation
                or body.get("request_sha256") != hashlib.sha256(request.encode()).hexdigest()
                or body.get("stage") not in _REFUSAL_STAGES
                or body.get("reason_code") not in _REFUSAL_CODES
                or type(body.get("error_type")) is not str
                or not body["error_type"].isascii()
                or not body["error_type"].replace("_", "").isalnum()
                or not 1 <= len(body["error_type"]) <= 64):
            raise ValueError("sampler DCP refusal does not bind the exact install request")
        return body
    ack_fields = {
        "schema", "status", "worker_id", "worker_incarnation", "sync_epoch",
        "policy_head_sha256", "checkpoint_manifest_sha256",
        "observed_weight_sha256", "sampler_contract_sha256",
    }
    if set(body) != ack_fields or body.get("status") != "ACK":
        raise ValueError("sampler DCP worker returned an unknown response schema")
    if (body.get("worker_id") != request.worker_id
            or body.get("worker_incarnation") != request.worker_incarnation
            or body.get("sync_epoch") != request.sync_epoch
            or body.get("policy_head_sha256") != request.policy_head_sha256
            or body.get("checkpoint_manifest_sha256") != request.checkpoint_manifest_sha256):
        raise StaleLease("sampler DCP ACK does not bind the exact install request")
    for name in ("observed_weight_sha256", "sampler_contract_sha256"):
        _sha(body.get(name), name)
    return body


@dataclass(frozen=True, slots=True)
class DCPInstallRequest:
    transaction_id: str
    generation_id: str
    generation_path: str
    checkpoint_manifest_sha256: str
    worker_id: str
    worker_incarnation: str
    sync_epoch: int
    policy_head_sha256: str

    def __post_init__(self):
        for name in ("transaction_id", "generation_id", "checkpoint_manifest_sha256",
                     "policy_head_sha256"):
            _sha(getattr(self, name), name)
        for name in ("worker_id", "worker_incarnation"):
            value = getattr(self, name)
            if type(value) is not str or not value or len(value.encode()) > 256:
                raise ValueError(f"{name} must be bounded nonempty text")
        if (type(self.sync_epoch) is not int or self.sync_epoch < 1
                or type(self.generation_path) is not str
                or not os.path.isabs(self.generation_path)
                or len(self.generation_path.encode()) > 4096):
            raise ValueError("invalid worker sync epoch or absolute generation path")

    def encode(self) -> bytes:
        return _wire_bytes({
            "schema": INSTALL_SCHEMA, "operation": "INSTALL_DCP_GENERATION",
            "transaction_id": self.transaction_id, "generation_id": self.generation_id,
            "generation_path": self.generation_path,
            "checkpoint_manifest_sha256": self.checkpoint_manifest_sha256,
            "worker_id": self.worker_id, "worker_incarnation": self.worker_incarnation,
            "sync_epoch": self.sync_epoch, "policy_head_sha256": self.policy_head_sha256,
        })

    @classmethod
    def decode(cls, raw: bytes) -> "DCPInstallRequest":
        if type(raw) is not bytes or not 0 < len(raw) <= MAX_INSTALL_MESSAGE_BYTES:
            raise ValueError("invalid sampler DCP install request size")
        try:
            body = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("sampler DCP install request is not JSON") from exc
        required = {
            "schema", "operation", "transaction_id", "generation_id", "generation_path",
            "checkpoint_manifest_sha256", "worker_id", "worker_incarnation", "sync_epoch",
            "policy_head_sha256",
        }
        if (not isinstance(body, dict) or set(body) != required
                or body.get("schema") != INSTALL_SCHEMA
                or body.get("operation") != "INSTALL_DCP_GENERATION"
                or canonical(body) != raw):
            raise ValueError("sampler DCP install request schema/canonical encoding mismatch")
        body.pop("schema")
        body.pop("operation")
        return cls(**body)


def _verify_journal_pinned_marker(generation: Path, transaction: Mapping[str, Any],
                                  request: DCPInstallRequest) -> str:
    """Check the exact small completion marker pinned by the schema-v4 journal.

    The coordinator already recomputed the full generation manifest immediately
    before invoking its installer callback. The sampler rechecks marker bytes,
    transaction fields and the loaded actor-weight digest; it deliberately does
    not rehash every potentially large DCP shard a second time.
    """
    marker_path = generation / "rl-dcp-complete.json"
    if marker_path.is_symlink() or not marker_path.is_file():
        raise ValueError("DCP generation lacks a regular RL completion marker")
    size = marker_path.stat().st_size
    if not 0 < size <= 4096:
        raise ValueError("DCP completion marker exceeds the 4 KiB limit")
    raw = marker_path.read_bytes()
    marker_sha = hashlib.sha256(raw).hexdigest()
    try:
        marker = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("DCP completion marker is not JSON") from exc
    expected = {
        "schema": "rl-native-dcp-complete-v1",
        "generation_id": request.generation_id,
        "trainer_step": transaction["expected_post_step"],
        "manifest_sha256": request.checkpoint_manifest_sha256,
    }
    if (not isinstance(marker, dict) or set(marker) != set(expected)
            or canonical(marker) != raw or marker != expected
            or marker_sha != transaction.get("marker_sha")):
        raise StaleLease("DCP completion marker bytes differ from the journal-pinned transaction")
    return marker_sha


def _state_prefix(model, generation_path: Path) -> tuple[str, dict[str, torch.Tensor]]:
    """Match one reviewed actor state-key prefix and verify metadata geometry.

    In the current YuFormer actor the unwrapped Titan state keys are expected
    to start with ``core.`` while the cached model has native keys. The
    explicit allowlist also includes the documented DDP wrapper prefix. Any
    unknown or ambiguous tree fails before DCP mutates the worker model.
    """
    target = model.state_dict()
    if not target or any(not isinstance(value, torch.Tensor) for value in target.values()):
        raise TypeError("cached sampler model state must contain tensors only")
    reader = dcp.FileSystemReader(str(generation_path))
    metadata = reader.read_metadata()
    entries = getattr(metadata, "state_dict_metadata", None)
    if not isinstance(entries, Mapping):
        raise ValueError("DCP generation metadata has no typed state-key map")
    matches = []
    for prefix in _STATE_PREFIXES:
        names = {prefix + name for name in target}
        if not names.issubset(entries):
            continue
        valid = True
        for name, tensor in target.items():
            entry = entries[prefix + name]
            size = getattr(entry, "size", None)
            properties = getattr(entry, "properties", None)
            dtype = getattr(properties, "dtype", None)
            if tuple(size or ()) != tuple(tensor.shape) or dtype != tensor.dtype:
                valid = False
                break
        if valid:
            matches.append((prefix, {prefix + name: tensor for name, tensor in target.items()}))
    if len(matches) != 1:
        raise ValueError("DCP actor state keys do not match exactly one supported YuFormer prefix")
    return matches[0]


def _canonical_actor_weight_name(name: str) -> str:
    # TorchTitan/DDP/DCP may prepend a container namespace. The actor's stable
    # weight_digest names its wrapped YuFormer core as core.<key>.
    for wrapper in ("model_parts.0.module.", "model_parts.0.",
                    "module.model.", "module.", "model."):
        if name.startswith(wrapper):
            return name[len(wrapper):]
    return name


def _prefixed_weight_digest(state: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        canonical_name = _canonical_actor_weight_name(name)
        tensor = value.detach().cpu().contiguous()
        h.update(repr((canonical_name, str(tensor.dtype), tuple(tensor.shape))).encode())
        h.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _live_actor_weight_digest(model: torch.nn.Module) -> str:
    """Hash current tiny-worker tensors in the durable ``core.*`` namespace."""
    state = model.state_dict()
    if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise TypeError("live sampler actor must expose a nonempty tensor state")
    has_core_prefix = [name.startswith("core.") for name in state]
    if all(has_core_prefix):
        actor_state = state
    elif not any(has_core_prefix):
        actor_state = {"core." + name: value for name, value in state.items()}
    else:
        raise ValueError("live sampler model mixes wrapped and bare actor state names")
    devices = {value.device.type for value in actor_state.values()}
    if devices == {"cuda"}:
        from yuformer_rl_ext.full152_gpu_sampler import _worker_compatible_local_digest

        return _worker_compatible_local_digest(
            actor_state, max_block_bytes=16 << 20, require_cuda=True,
        )
    if devices != {"cpu"}:
        raise ValueError("live sampler actor state must be entirely CPU or CUDA")
    return _prefixed_weight_digest(actor_state)


async def install_tiny_cpu_dcp_generation(worker: NativeRolloutWorker, journal: RolloutJournal,
        request: DCPInstallRequest, *, sampler_limits: SamplerLimits,
        max_state_bytes: int = MAX_TINY_WORKER_STATE_BYTES,
        progress: dict[str, str] | None = None) -> dict[str, Any]:
    """Install one journal-selected DCP generation into an independent CPU worker.

    The worker does not own the coordinator lock. The manager has already
    verified the generation marker/manifest before sending this request; the
    worker independently checks the exact transaction/head/worker binding and
    verifies its loaded actor digest before activating the sampler.
    """
    if progress is not None:
        progress["stage"] = "journal_preflight"
    if not isinstance(worker, NativeRolloutWorker) or not isinstance(journal, RolloutJournal):
        raise TypeError("schema-v4 install requires the actual NativeRolloutWorker and RolloutJournal")
    if journal.schema_version != 4 or journal.owner:
        raise ValueError("sampler DCP worker requires a non-owner schema-v4 journal connection")
    if not isinstance(request, DCPInstallRequest) or not isinstance(sampler_limits, SamplerLimits):
        raise TypeError("typed DCP install request and SamplerLimits are required")
    if request.worker_id != worker.name:
        raise StaleLease("DCP install request targets another worker ID")
    if type(max_state_bytes) is not int or not 1 <= max_state_bytes <= MAX_TINY_WORKER_STATE_BYTES:
        raise ValueError("tiny CPU worker state cap must be at most 64 MiB")

    if progress is not None:
        progress["stage"] = "journal_preflight"
    transaction = journal.dcp_checkpoint_transaction(request.transaction_id)
    bridge_state = journal.dcp_bridge_state()
    reinstall = (transaction is not None and transaction["state"] == "ACTIVE"
        and bridge_state["state"] == "RECOVERING"
        and bridge_state["generation_id"] == request.generation_id)
    if (transaction is None
            or (transaction["state"] != "INSTALL_PENDING" and not reinstall)
            or transaction["generation_id"] != request.generation_id
            or transaction["manifest_sha"] != request.checkpoint_manifest_sha256
            or transaction["actor_weight_sha"] is None
            or bridge_state["generation_id"] != request.generation_id
            or bridge_state["manifest_sha256"] != request.checkpoint_manifest_sha256):
        raise StaleLease("install request is not the journal's exact pending durable generation")

    if progress is not None:
        progress["stage"] = "worker_binding"
    binding = journal.worker_binding(worker.name)
    if (worker.worker_incarnation != request.worker_incarnation
            or binding["incarnation"] != request.worker_incarnation
            or binding["sync_epoch"] != request.sync_epoch
            or worker.group_size != journal.limits.group_size
            or worker.eos != journal.limits.eos_token_id
            or sampler_limits.max_group_size < journal.limits.group_size
            or sampler_limits.max_new_tokens < journal.limits.max_response_tokens):
        raise StaleLease("DCP install worker incarnation/epoch/limits are stale")

    if progress is not None:
        progress["stage"] = "policy_head"
    head_fields = journal.sampler_policy_head()
    head = PolicyHead(
        run_id=head_fields["run_id"],
        trainer_incarnation=head_fields["trainer_incarnation"],
        journal_epoch=head_fields["journal_epoch"],
        policy_revision=head_fields["policy_revision"],
        actor_weight_sha256=head_fields["actor_weight_sha256"],
        model_config_sha256=head_fields["model_config_sha256"],
        sampler_contract_sha256=head_fields["sampler_contract_sha256"],
    )
    if (head.digest != request.policy_head_sha256
            or head.digest != head_fields["policy_head_sha256"]
            or head.actor_weight_sha256 != transaction["actor_weight_sha"]
            or head.sampler_contract_sha256 != SAMPLER_CONTRACT_SHA256
            or model_config_sha256(worker.model) != head.model_config_sha256):
        raise StaleLease("DCP install request differs from the canonical journal policy head")

    if progress is not None:
        progress["stage"] = "generation_verify"
    generation = Path(request.generation_path)
    if (not generation.is_absolute() or generation.is_symlink()
            or generation.name != "generation-" + request.generation_id
            or not generation.is_dir() or (generation / ".metadata").is_symlink()
            or not (generation / ".metadata").is_file()):
        raise ValueError("DCP generation path is not the requested regular completed generation")
    resolved_generation = generation.resolve(strict=True)
    if resolved_generation != generation:
        raise ValueError("DCP generation path must already be normalized without symlink aliases")
    if progress is not None:
        progress["stage"] = "state_budget"
    model_state = worker.model.state_dict()
    state_bytes = sum(value.numel() * value.element_size() for value in model_state.values())
    if state_bytes > max_state_bytes or any(value.device.type != "cpu" for value in model_state.values()):
        raise ValueError("tiny sampler installer accepts only bounded regular CPU model state")
    if progress is not None:
        progress["stage"] = "generation_verify"
    _verify_journal_pinned_marker(resolved_generation, transaction, request)
    prefix, dcp_target = _state_prefix(worker.model, resolved_generation)

    if progress is not None:
        progress["stage"] = "sampler_boundary"
    if worker._journal_install_terminal:
        raise RuntimeError("sampler worker is terminal after a prior failed installation")
    try:
        async with worker.lock:
            if worker._journal_install_in_progress:
                raise RuntimeError("another DCP installation is already in progress")
            worker._journal_install_in_progress = True
            sampler = worker.journal_sampler
            sampler_lock_acquired = False
            try:
                if progress is not None:
                    progress["stage"] = "sampler_boundary"
                if sampler is not None:
                    # Sampling holds this lock across all model/cache use. Acquire
                    # it before DCP load so weights cannot change underneath a
                    # live group; activation then uses the corresponding locked
                    # internal method without a release/reacquire race.
                    sampler_lock_acquired = await settled_thread(
                        sampler._state_lock.acquire, True, 30.0)
                    if not sampler_lock_acquired:
                        raise TimeoutError("sampler did not reach an install boundary within 30 seconds")

                if progress is not None:
                    progress["stage"] = "dcp_load"
                def load_actor():
                    # Explicit no_dist prevents entering the trainer WORLD while
                    # its peer ranks wait for the install-ACK broadcast.
                    dcp.load(dcp_target, checkpoint_id=str(resolved_generation), no_dist=True)
                    return _prefixed_weight_digest(dcp_target)

                observed = await settled_thread(load_actor)
                if progress is not None:
                    progress["stage"] = "weight_digest"
                if observed != head.actor_weight_sha256:
                    raise ValueError("loaded cached-model tensors do not match the durable actor weight SHA")
                if progress is not None:
                    progress["stage"] = "sampler_activation"
                if sampler is None:
                    if request.sync_epoch < 1:
                        raise ValueError("first sampler sync epoch must be positive")
                    initial_binding = WorkerBinding(worker.name, request.worker_incarnation,
                        request.sync_epoch - 1)
                    sampler = TensorCachedSampler(
                        worker.model, binding=initial_binding, limits=sampler_limits)
                current_binding = WorkerBinding(worker.name, request.worker_incarnation, request.sync_epoch)
                if sampler_lock_acquired:
                    ack = sampler._activate_after_install_locked(
                        head, worker_binding=current_binding, observed_weight_sha256=observed)
                else:
                    ack = sampler.activate_after_install(
                        head, worker_binding=current_binding, observed_weight_sha256=observed)
                worker.journal_sampler = sampler
                worker.journal_binding = current_binding
                worker.journal_head = head
                worker.version = head.policy_revision
                worker.sha = observed
                worker.journal_dcp_transaction_id = request.transaction_id
                worker.journal_dcp_generation_id = request.generation_id
                worker.journal_dcp_manifest_sha256 = request.checkpoint_manifest_sha256
                if progress is not None:
                    progress["stage"] = "sampler_activation"
                return {
                    "worker_id": current_binding.worker_id,
                    "worker_incarnation": current_binding.worker_incarnation,
                    "sync_epoch": current_binding.sync_epoch,
                    "policy_head_sha256": ack.policy_head_sha256,
                    "checkpoint_manifest_sha256": request.checkpoint_manifest_sha256,
                    "observed_weight_sha256": ack.observed_weight_sha256,
                    "sampler_contract_sha256": head.sampler_contract_sha256,
                }
            finally:
                if sampler_lock_acquired:
                    sampler._state_lock.release()
                worker._journal_install_in_progress = False
    except BaseException:
        # DCP may have partially mutated the worker model. Reuse is forbidden;
        # the supervisor must restart this process before it can claim again.
        worker._journal_install_terminal = True
        raise


class PipeDCPInstallCoordinator:
    """Bounded local-Pipe adapter used as the DCP manager install callback.

    The callback runs on the journal-owning rank 0. Pipe endpoints are created
    by the external supervisor and handed to this object; this class does not
    spawn workers or silently substitute an in-process state-dict copy.
    """

    def __init__(self, *, journal: RolloutJournal, worker_connections: Mapping[str, Any],
                 timeout_seconds: float = 30.0):
        if not isinstance(journal, RolloutJournal) or journal.schema_version != 4 or not journal.owner:
            raise ValueError("DCP install coordinator requires the owner schema-v4 journal")
        if (not isinstance(worker_connections, Mapping)
                or set(worker_connections) != set(journal.config["workers"])
                or not 1 <= len(worker_connections) <= 64):
            raise ValueError("one local Pipe connection per configured worker is required (1..64 workers)")
        if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
                or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 3600):
            raise ValueError("install RPC timeout must be finite and bounded to one hour")
        self.journal = journal
        self.worker_connections = dict(worker_connections)
        self.timeout_seconds = float(timeout_seconds)

    def __call__(self, *, transaction_id, generation_path, manifest,
                 checkpoint_manifest_sha256):
        tx = self.journal.dcp_checkpoint_transaction(transaction_id)
        bridge = self.journal.dcp_bridge_state()
        pending_install = tx is not None and tx["state"] == "INSTALL_PENDING"
        active_reinstall = (tx is not None and tx["state"] == "ACTIVE"
            and bridge["state"] == "RECOVERING"
            and bridge["generation_id"] == tx["generation_id"]
            and bridge["manifest_sha256"] == tx["manifest_sha"]
            and bridge["step"] == tx["expected_post_step"])
        if (tx is None or not (pending_install or active_reinstall)
                or tx["generation_id"] != manifest.get("generation_id")
                or tx["manifest_sha"] != checkpoint_manifest_sha256
                or manifest.get("manifest_sha256") != checkpoint_manifest_sha256):
            raise ValueError("rank-0 installer request differs from pending or recovering durable DCP head")
        head = self.journal.sampler_policy_head()
        if head["actor_weight_sha256"] != tx["actor_weight_sha"]:
            raise ValueError("pending DCP actor digest differs from active sampler head candidate")
        requests = {}
        deadline = time.monotonic() + self.timeout_seconds
        for worker in sorted(self.worker_connections):
            if time.monotonic() >= deadline:
                raise TimeoutError("sampler DCP install deadline expired while sending requests")
            binding = self.journal.worker_binding(worker)
            request = DCPInstallRequest(
                transaction_id=transaction_id,
                generation_id=tx["generation_id"],
                generation_path=str(Path(generation_path).resolve(strict=True)),
                checkpoint_manifest_sha256=checkpoint_manifest_sha256,
                worker_id=worker,
                worker_incarnation=binding["incarnation"],
                sync_epoch=binding["sync_epoch"],
                policy_head_sha256=head["policy_head_sha256"],
            )
            self.worker_connections[worker].send_bytes(request.encode())
            requests[worker] = request

        acknowledgements = {}
        for worker in sorted(self.worker_connections):
            connection = self.worker_connections[worker]
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not connection.poll(remaining):
                raise TimeoutError("sampler DCP install ACK deadline expired; durable head remains fenced")
            request = requests[worker]
            try:
                raw = connection.recv_bytes(MAX_INSTALL_MESSAGE_BYTES)
                ack = _decode_install_response(raw, request)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                raise RuntimeError("sampler DCP worker returned an invalid bounded ACK") from exc
            _raise_if_refused(ack)
            required = {
                "schema", "status", "worker_id", "worker_incarnation", "sync_epoch",
                "policy_head_sha256", "checkpoint_manifest_sha256",
                "observed_weight_sha256", "sampler_contract_sha256",
            }
            if (not isinstance(ack, dict) or set(ack) != required
                    or canonical(ack) != raw
                    or ack.get("schema") != INSTALL_SCHEMA or ack.get("status") != "ACK"):
                raise RuntimeError("sampler DCP worker did not return the exact ACK schema")
            if (ack["worker_id"] != worker
                    or ack["worker_incarnation"] != request.worker_incarnation
                    or ack["sync_epoch"] != request.sync_epoch
                    or ack["policy_head_sha256"] != request.policy_head_sha256
                    or ack["checkpoint_manifest_sha256"] != checkpoint_manifest_sha256
                    or ack["observed_weight_sha256"] != tx["actor_weight_sha"]
                    or ack["sampler_contract_sha256"] != head["sampler_contract_sha256"]):
                raise StaleLease("sampler DCP install ACK is stale or binds another worker/head/manifest")
            acknowledgements[worker] = {key: ack[key] for key in required - {"schema", "status"}}
        return acknowledgements

    def close(self) -> None:
        """Close only this adapter's Pipe endpoints; process cleanup stays external."""
        for connection in self.worker_connections.values():
            connection.close()


async def handle_one_install_message(connection, *, worker: NativeRolloutWorker,
        journal: RolloutJournal, sampler_limits: SamplerLimits,
        max_state_bytes: int = MAX_TINY_WORKER_STATE_BYTES,
        install_mode: str = "tiny_inplace_v1", model_factory_pin=None,
        model_config=None, shadow_profile=None, factory_spec=None, node_context=None,
        pipe_send_timeout_seconds: float = 30.0) -> bool:
    """Handle one bounded Pipe command in the independent sampler process."""
    if not connection.poll(0):
        return False
    if install_mode in {"shadow_cpu_v2", "cuda_full152_v1"}:
        return await handle_one_shadow_install_message(connection, worker=worker,
            journal=journal, sampler_limits=sampler_limits,
            model_factory_pin=model_factory_pin, model_config=model_config,
            shadow_profile=shadow_profile, factory_spec=factory_spec,
            node_context=node_context,
            pipe_send_timeout_seconds=pipe_send_timeout_seconds)
    if install_mode != "tiny_inplace_v1":
        raise ValueError("sampler service install mode is unsupported")
    raw = connection.recv_bytes(MAX_INSTALL_MESSAGE_BYTES)
    progress = {"stage": "request_decode"}
    try:
        request = DCPInstallRequest.decode(raw)
        progress["stage"] = "journal_preflight"
        if request.worker_id != worker.name:
            raise StaleLease("install request targets another worker ID")
        ack = await install_tiny_cpu_dcp_generation(worker, journal, request,
            sampler_limits=sampler_limits, max_state_bytes=max_state_bytes,
            progress=progress)
        response = {"schema": INSTALL_SCHEMA, "status": "ACK", **ack}
    except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        # Never serialize exception text, local paths, or arbitrary payloads.
        response = _refusal_response(raw, worker_id=worker.name,
            worker_incarnation=worker.worker_incarnation,
            stage=progress["stage"], exc=exc)
    connection.send_bytes(_wire_bytes(response))
    return True


_SHADOW_CONTROL_SCHEMA = "yuformer-rl-shadow-worker-control-v1"
_SHADOW_REFUSAL_STAGES = frozenset({
    "request_decode", "preflight", "file_stage", "factory_source",
    "state_budget", "model_factory",
    "dcp_load_shadow", "weight_digest", "sampler_activation", "stage_cleanup",
})
_SHADOW_REFUSAL_CODES = frozenset({
    "invalid_install_request", "stale_binding", "deadline_expired",
    "generation_rejected", "factory_source_rejected", "state_budget_rejected",
    "model_factory_rejected", "dcp_load_failed",
    "weight_digest_mismatch", "sampler_activation_rejected", "stage_cleanup_rejected",
    "install_contract_rejected",
})


def _shadow_refusal(raw: bytes, *, worker, stage: str, exc: BaseException) -> dict[str, Any]:
    from .schema4_shadow_dcp_installer import SHADOW_INSTALL_SCHEMA
    if stage not in _SHADOW_REFUSAL_STAGES:
        stage = "preflight"
    if stage == "request_decode":
        reason = "invalid_install_request"
    elif isinstance(exc, StaleLease):
        reason = "stale_binding"
    elif isinstance(exc, TimeoutError):
        reason = "deadline_expired"
    elif stage == "file_stage":
        reason = "generation_rejected"
    elif stage == "factory_source":
        reason = "factory_source_rejected"
    elif type(exc).__name__ == "ShadowStateBudgetError":
        reason = "state_budget_rejected"
    elif stage == "state_budget":
        reason = "install_contract_rejected"
    elif stage == "model_factory":
        reason = "model_factory_rejected"
    elif stage == "dcp_load_shadow":
        reason = "dcp_load_failed"
    elif stage == "weight_digest":
        reason = "weight_digest_mismatch"
    elif stage == "sampler_activation":
        reason = "sampler_activation_rejected"
    elif stage == "stage_cleanup":
        reason = "stage_cleanup_rejected"
    else:
        reason = "install_contract_rejected"
    error_type = type(exc).__name__
    if (not isinstance(error_type, str) or not error_type.isascii()
            or not error_type.replace("_", "").isalnum() or len(error_type) > 64):
        error_type = "UnknownError"
    return {
        "schema": SHADOW_INSTALL_SCHEMA, "status": "REFUSED",
        "worker_id": worker.name, "worker_incarnation": worker.worker_incarnation,
        "request_sha256": hashlib.sha256(raw).hexdigest(), "stage": stage,
        "reason_code": reason, "error_type": error_type,
    }


def _shadow_status_response(packet: Mapping[str, Any], worker: NativeRolloutWorker) -> dict[str, Any]:
    required = {"schema", "operation", "worker_id", "worker_incarnation", "nonce"}
    if (not isinstance(packet, dict) or set(packet) != required
            or packet.get("schema") != _SHADOW_CONTROL_SCHEMA
            or packet.get("operation") != "STATUS"
            or packet.get("worker_id") != worker.name
            or packet.get("worker_incarnation") != worker.worker_incarnation
            or type(packet.get("nonce")) is not str or len(packet["nonce"]) != 32
            or any(c not in "0123456789abcdef" for c in packet["nonce"])):
        raise ValueError("shadow worker status request identity mismatch")
    sampler = worker.journal_sampler
    if sampler is not None:
        sampler._assert_model_snapshot()
    actual_weight_sha = _live_actor_weight_digest(worker.model)
    generator_state = worker.generator.get_state().contiguous()
    head = worker.journal_head
    binding = worker.journal_binding
    return {
        "schema": _SHADOW_CONTROL_SCHEMA, "operation": "STATUS_ACK",
        "worker_id": worker.name, "worker_incarnation": worker.worker_incarnation,
        "nonce": packet["nonce"],
        "policy_head_sha256": None if head is None else head.digest,
        "actor_weight_sha256": worker.sha,
        "observed_actual_weight_sha256": actual_weight_sha,
        "sync_epoch": None if binding is None else binding.sync_epoch,
        "transaction_id": worker.journal_dcp_transaction_id,
        "generation_id": worker.journal_dcp_generation_id,
        "manifest_sha256": worker.journal_dcp_manifest_sha256,
        "rng_state_sha256": hashlib.sha256(
            generator_state.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
        "sampler_generation": getattr(worker, "_shadow_sampler_generation", 0),
        "terminal": worker._journal_install_terminal,
        "cursor": worker.cursor,
        "generated_tokens": worker.generated_tokens,
        "terminated_responses": worker.terminated_responses,
    }


async def handle_one_shadow_install_message(connection, *, worker: NativeRolloutWorker,
        journal: RolloutJournal, sampler_limits: SamplerLimits,
        model_factory_pin, model_config, shadow_profile, factory_spec=None, node_context=None,
        pipe_send_timeout_seconds: float = 30.0) -> bool:
    """Serialize all Pipe receive/response frames for one child worker."""
    import asyncio
    lock = getattr(worker, "_shadow_pipe_io_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        worker._shadow_pipe_io_lock = lock
    async with lock:
        return await _handle_one_shadow_install_message_locked(connection,
            worker=worker, journal=journal, sampler_limits=sampler_limits,
            model_factory_pin=model_factory_pin, model_config=model_config,
            shadow_profile=shadow_profile, factory_spec=factory_spec,
            node_context=node_context,
            pipe_send_timeout_seconds=pipe_send_timeout_seconds)


async def _handle_one_shadow_install_message_locked(connection, *, worker: NativeRolloutWorker,
        journal: RolloutJournal, sampler_limits: SamplerLimits,
        model_factory_pin, model_config, shadow_profile, factory_spec=None, node_context=None,
        pipe_send_timeout_seconds: float = 30.0) -> bool:
    """Version-2 manifest install route; refusal keeps the old worker alive."""
    from .schema4_sampler_pool import WorkerFactoryPin
    from .schema4_shadow_dcp_stage import MAX_CUDA_FILES, MAX_FILES
    from .schema4_shadow_dcp_installer import (
        CudaFull152InstallProfile, ShadowCPUInstallProfile, ShadowDCPInstallRequestV2,
        install_cuda_full152_dcp_generation, install_shadow_cpu_dcp_generation,
    )
    is_cuda = isinstance(shadow_profile, CudaFull152InstallProfile)
    if (not isinstance(model_factory_pin, WorkerFactoryPin)
            or not isinstance(model_config, dict)
            or not isinstance(shadow_profile, (ShadowCPUInstallProfile, CudaFull152InstallProfile))
            or (is_cuda and (type(factory_spec) is not dict or node_context is None))
            or isinstance(pipe_send_timeout_seconds, bool)
            or not isinstance(pipe_send_timeout_seconds, (int, float))
            or not math.isfinite(pipe_send_timeout_seconds)
            or not 0 < pipe_send_timeout_seconds <= 3600):
        raise TypeError("shadow service requires the exact typed factory/config/profile")
    from .schema4_sampler_pool import _recv_pipe_bytes_until
    deadline = time.monotonic() + float(pipe_send_timeout_seconds)
    raw = _recv_pipe_bytes_until(connection, max_bytes=MAX_SHADOW_INSTALL_MESSAGE_BYTES,
        deadline=deadline)
    progress = {"stage": "request_decode"}
    try:
        try:
            control = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            control = None
        if isinstance(control, dict) and control.get("operation") == "STATUS":
            if canonical(control) != raw:
                raise ValueError("shadow status packet is not canonical")
            response = _shadow_status_response(control, worker)
        else:
            envelope = ShadowDCPInstallRequestV2.decode(raw,
                max_files=MAX_CUDA_FILES if is_cuda else MAX_FILES)
            if envelope.request.worker_id != worker.name:
                raise StaleLease("shadow request targets another worker ID")
            if is_cuda:
                node_context.assert_current()
                ack = await install_cuda_full152_dcp_generation(worker, journal, envelope,
                    model_factory_pin=model_factory_pin, model_config=model_config,
                    factory_spec=factory_spec, node_context=node_context,
                    sampler_limits=sampler_limits, profile=shadow_profile, progress=progress)
            else:
                ack = await install_shadow_cpu_dcp_generation(worker, journal, envelope,
                    model_factory_pin=model_factory_pin, model_config=model_config,
                    sampler_limits=sampler_limits, profile=shadow_profile, progress=progress)
            response = {**ack, "request_sha256": hashlib.sha256(raw).hexdigest()}
    except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        response = _shadow_refusal(raw, worker=worker,
            stage=progress["stage"], exc=exc)
    wire = canonical(response)
    if not 0 < len(wire) <= MAX_SHADOW_INSTALL_MESSAGE_BYTES:
        # A malformed local status cannot cause an unbounded/error packet.
        response = _shadow_refusal(raw, worker=worker,
            stage="preflight", exc=ValueError("bounded response overflow"))
        wire = canonical(response)
    from .schema4_sampler_pool import _send_pipe_bytes_until
    _send_pipe_bytes_until(connection, wire,
        deadline=deadline)
    return True


_ADMISSION_FENCED = object()
def _worker_service_mode(journal, worker) -> str:
    """Classify one worker against a consistent committed journal view."""
    with journal.read_snapshot():
        return _worker_service_mode_snapshot(journal, worker)


def _worker_service_mode_snapshot(journal, worker) -> str:
    """Return WAIT only for known DCP transitions; active identity drift is fatal."""
    state = journal.meta("dcp_bridge_state")
    if state == "RECOVERING":
        # A replacement owned-pool process is registered before it starts its
        # service loop. It may wait for the coordinator's exact active-head
        # reinstall command, but it cannot claim work in this state. A stale
        # process/epoch or a non-active transaction is terminal instead.
        resume = journal.active_dcp_resume_context()
        if resume is None:
            raise StaleLease("recovering journal has no complete durable generation")
        tx = journal.dcp_checkpoint_transaction(resume["transaction_id"])
        binding = journal.worker_binding(worker.name)
        if (tx is None or tx["state"] not in ("ACTIVE", "INSTALL_PENDING")
                or tx["generation_id"] != resume["generation_id"]
                or tx["manifest_sha"] != resume["manifest_sha256"]
                or tx["expected_post_step"] != resume["step"]
                or (tx["state"] == "ACTIVE"
                    and resume["step"] != journal.meta("dispatch_next_update"))
                or (tx["state"] == "INSTALL_PENDING"
                    and resume["step"] not in (journal.meta("dispatch_next_update"),
                        journal.meta("dispatch_next_update") + 1))
                or binding["incarnation"] != worker.worker_incarnation
                or type(binding["sync_epoch"]) is not int or binding["sync_epoch"] < 1):
            raise StaleLease("recovering sampler process differs from the registered durable incarnation")
        unacknowledged = (binding["policy_head_sha"] is None
            and binding["acknowledged_epoch"] is None)
        if not unacknowledged:
            # Owner ACK and bridge activation use separate committed SQLite
            # transactions. An exact installed/recorded ACK in between is still
            # fenced: WAIT, never claim a rollout before bridge ACTIVE.
            head = journal.sampler_policy_head()
            local = worker.journal_binding
            installed = worker.journal_head
            ack = journal.db.execute('SELECT * FROM dcp_install_acks '
                'WHERE transaction_id=? AND worker=?', (resume["transaction_id"], worker.name)).fetchone()
            expected_ack = (resume["transaction_id"], worker.name, binding["incarnation"],
                binding["sync_epoch"], head["policy_head_sha256"], tx["manifest_sha"],
                tx["actor_weight_sha"], journal.config["sampler_contract_sha256"])
            acknowledged_wait = (
                local is not None and installed is not None
                and local.worker_incarnation == binding["incarnation"]
                and local.sync_epoch == binding["sync_epoch"]
                and installed.digest == head["policy_head_sha256"]
                and installed.actor_weight_sha256 == tx["actor_weight_sha"]
                and worker.journal_dcp_transaction_id == resume["transaction_id"]
                and worker.journal_dcp_generation_id == resume["generation_id"]
                and worker.journal_dcp_manifest_sha256 == resume["manifest_sha256"]
                and binding["policy_head_sha"] == head["policy_head_sha256"]
                and binding["acknowledged_epoch"] == journal.meta("epoch")
                and binding["version"] == head["policy_revision"]
                and binding["weights"] == head["actor_weight_sha256"]
                and binding["sampler_contract_sha"] == head["sampler_contract_sha256"]
                and ack is not None and tuple(ack) == expected_ack)
            if not acknowledged_wait:
                raise StaleLease("recovering sampler ACK differs from its exact installed durable binding")
        return "WAIT"
    if state in DCP_ADMISSION_WAIT_STATES:
        return "WAIT"
    if state != "ACTIVE":
        raise ValueError("schema-v4 worker observed an unknown durable bridge state")
    durable_generation = journal.meta("dcp_durable_generation_id")
    durable_manifest = journal.meta("dcp_durable_manifest_sha256")
    head_sha = journal.meta("policy_head_sha256")
    if (worker.journal_head is None or worker.journal_binding is None
            or worker.journal_dcp_transaction_id is None
            or worker.journal_dcp_generation_id != durable_generation
            or worker.journal_dcp_manifest_sha256 != durable_manifest
            or worker.journal_head.digest != head_sha):
        raise StaleLease("active durable head differs from worker's installed identity")
    binding = journal.worker_binding(worker.name)
    if (binding["incarnation"] != worker.journal_binding.worker_incarnation
            or binding["sync_epoch"] != worker.journal_binding.sync_epoch
            or binding["policy_head_sha"] != head_sha
            or binding["acknowledged_epoch"] != journal.meta("epoch")):
        raise StaleLease("active worker registration/ACK differs from its local incarnation")
    tx = journal.dcp_checkpoint_transaction(worker.journal_dcp_transaction_id)
    if (tx is None or tx["state"] != "ACTIVE"
            or tx["generation_id"] != durable_generation
            or tx["manifest_sha"] != durable_manifest
            or tx["actor_weight_sha"] != worker.journal_head.actor_weight_sha256
            or tx["expected_post_step"] != journal.meta("dcp_durable_step")):
        raise StaleLease("active worker transaction differs from the complete durable head")
    return "ACTIVE"


async def _process_once_or_wait_for_install(worker, journal, *, prompt_resolver,
        reward_function, lease_seconds):
    """Retry only a typed, pre-claim DCP admission fence; other errors escape."""
    try:
        return await worker.process_journal_once(journal,
            prompt_resolver=prompt_resolver,
            reward_function=reward_function,
            lease_seconds=lease_seconds)
    except RolloutAdmissionFenced:
        return _ADMISSION_FENCED


async def serve_schema4_sampler_worker(connection, *, worker: NativeRolloutWorker,
        journal: RolloutJournal, sampler_limits: SamplerLimits,
        prompt_resolver, reward_function, stop_event,
        lease_seconds: int = 30, poll_seconds: float = 0.05,
        install_mode: str = "tiny_inplace_v1", model_factory_pin=None,
        model_config=None, shadow_profile=None, factory_spec=None, node_context=None,
        pipe_send_timeout_seconds: float = 30.0) -> None:
    """Run one already-created worker loop inside its separate process.

    The supervisor must create/open the non-coordinator journal connection in
    this process and must join/terminate the process as a process-tree owner.
    The service checks install messages before claiming tasks and never samples
    while the DCP journal is fenced in INSTALL_PENDING/RECOVERING.
    """
    if not isinstance(worker, NativeRolloutWorker) or not isinstance(journal, RolloutJournal):
        raise TypeError("worker service requires the actual NativeRolloutWorker and RolloutJournal")
    if journal.schema_version != 4 or journal.owner:
        raise ValueError("sampler service requires an independent non-owner schema-v4 journal connection")
    if (not callable(prompt_resolver) or not callable(reward_function)
            or not callable(getattr(stop_event, "is_set", None))
            or type(lease_seconds) is not int or not 1 <= lease_seconds <= 3600
            or isinstance(poll_seconds, bool) or not isinstance(poll_seconds, (int, float))
            or not math.isfinite(poll_seconds) or not 0 < poll_seconds <= 5):
        raise ValueError("invalid bounded sampler worker service contract")
    if install_mode == "tiny_inplace_v1":
        if any(value is not None for value in (model_factory_pin, model_config, shadow_profile)):
            raise ValueError("legacy sampler wire rejects shadow-v2 fields")
    elif install_mode in {"shadow_cpu_v2", "cuda_full152_v1"}:
        from .schema4_sampler_pool import WorkerFactoryPin
        from .schema4_shadow_dcp_installer import CudaFull152InstallProfile, ShadowCPUInstallProfile
        profile_ok = (isinstance(shadow_profile, CudaFull152InstallProfile)
            if install_mode == "cuda_full152_v1" else isinstance(shadow_profile, ShadowCPUInstallProfile))
        if (not isinstance(model_factory_pin, WorkerFactoryPin)
                or not isinstance(model_config, dict)
                or not profile_ok
                or (install_mode == "cuda_full152_v1" and (type(factory_spec) is not dict or node_context is None))
                or isinstance(pipe_send_timeout_seconds, bool)
                or not isinstance(pipe_send_timeout_seconds, (int, float))
                or not math.isfinite(pipe_send_timeout_seconds)
                or not 0 < pipe_send_timeout_seconds <= 3600):
            raise ValueError("shadow-v2 service requires its explicit factory/config/profile")
    else:
        raise ValueError("unsupported sampler install wire mode")
    while not stop_event.is_set():
        if node_context is not None:
            node_context.assert_current()
        handled = await handle_one_install_message(connection, worker=worker,
            journal=journal, sampler_limits=sampler_limits,
            install_mode=install_mode, model_factory_pin=model_factory_pin,
            model_config=model_config, shadow_profile=shadow_profile,
            factory_spec=factory_spec, node_context=node_context,
            pipe_send_timeout_seconds=pipe_send_timeout_seconds)
        if stop_event.is_set():
            break
        mode = _worker_service_mode(journal, worker)
        if mode == "ACTIVE":
            if node_context is not None:
                node_context.assert_current()
            result = await _process_once_or_wait_for_install(worker, journal,
                prompt_resolver=prompt_resolver, reward_function=reward_function,
                lease_seconds=lease_seconds)
            if node_context is not None:
                node_context.assert_current()
            if result is _ADMISSION_FENCED or result is None or result.get("status") == "VERIFIER_INFRA_RETRY":
                await asyncio.sleep(float(poll_seconds))
        elif not handled:
            await asyncio.sleep(float(poll_seconds))
        if handled:
            await asyncio.sleep(0)

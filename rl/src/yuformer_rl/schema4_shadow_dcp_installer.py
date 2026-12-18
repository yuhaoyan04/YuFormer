"""Opt-in CPU DCP installer that loads into a shadow model before activation.

This module is an unintegrated candidate. The caller must invoke it from the
source-pinned schema-4 worker process, with the actual non-owner journal and
resolved model factory from that process's typed pool bootstrap. It does not
provide GPU residency or a distributed shard reader.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any, Mapping

import torch
import torch.distributed.checkpoint as dcp

from . import schema4_shadow_dcp_stage as _chunked_stage_module
from .schema4_shadow_dcp_stage import (
    DCPGenerationStage, MARKER_NAME, MAX_CHUNK_BYTES, MAX_CUDA_FILES, MAX_FILES, MAX_GENERATION_BYTES,
    _manifest_rows, stage_generation_from_local_source,
)
from yuformer_rl.durable_rollouts import RolloutJournal
from yuformer_rl.online_training import NativeRolloutWorker, StaleLease, settled_thread
from yuformer_rl.schema4_sampler_pool import WorkerFactoryPin, _resolve_source_bound
from yuformer_rl.schema4_sampler_worker import (
    DCPInstallRequest, _live_actor_weight_digest, _prefixed_weight_digest, _state_prefix,
    _verify_journal_pinned_marker,
)
from yuformer_rl.tensor_cached_sampler import (
    PolicyHead, SAMPLER_CONTRACT_SHA256, SamplerLimits, TensorCachedSampler,
    WorkerBinding, model_config_sha256,
)

SHADOW_INSTALL_SCHEMA = "yuformer-rl-sampler-shadow-install-v2"
MAX_SHADOW_CONTROL_BYTES = (8 << 20) + (16 << 10)
CHUNKED_STAGE_SOURCE_SHA256 = "1a04b9d77a0f42107e3ab266c0d103188128360907e015c2abc0351e346f6ae8"


class ShadowStateBudgetError(ValueError):
    """A checked CPU-profile state/residency ceiling was exceeded."""


def _validate_sha(value: Any, label: str) -> str:
    if (type(value) is not str or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return value


def _verify_stage_helper_source() -> None:
    """Pin the exact no-replace/chunk stage implementation used by this worker."""
    module_path = getattr(_chunked_stage_module, "__file__", None)
    if type(module_path) is not str:
        raise RuntimeError("bounded DCP stage helper has no source file")
    path = Path(module_path)
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise RuntimeError("bounded DCP stage helper source path is not normalized")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 1 <= info.st_size <= (1 << 20):
            raise RuntimeError("bounded DCP stage helper source is not a bounded regular file")
        digest = hashlib.sha256()
        total = 0
        while total <= (1 << 20):
            block = os.read(fd, min(65536, (1 << 20) + 1 - total))
            if not block:
                break
            digest.update(block)
            total += len(block)
        after = os.fstat(fd)
        before_identity = (info.st_dev, info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)
        after_identity = (after.st_dev, after.st_ino, after.st_size,
            after.st_mtime_ns, after.st_ctime_ns)
        if total != info.st_size or total > (1 << 20) or before_identity != after_identity:
            raise RuntimeError("bounded DCP stage helper changed during source verification")
        actual = digest.hexdigest()
    finally:
        os.close(fd)
    if actual != CHUNKED_STAGE_SOURCE_SHA256:
        raise RuntimeError("bounded DCP stage helper source differs from the reviewed no-replace implementation")


@dataclass(frozen=True, slots=True)
class ShadowDCPInstallRequestV2:
    """Versioned manifest envelope; tiny in-place DCP request stays v1."""

    request: DCPInstallRequest
    manifest_json: bytes
    marker_sha256: str
    max_files: int = MAX_FILES  # selected by local pool install_mode; never serialized

    def __post_init__(self):
        if not isinstance(self.request, DCPInstallRequest):
            raise TypeError("shadow v2 request must wrap the exact legacy identity fields")
        if (type(self.manifest_json) is not bytes or not self.manifest_json
                or len(self.manifest_json) > (8 << 20)):
            raise ValueError("shadow v2 manifest bytes exceed the 8 MiB bound")
        try:
            manifest = json.loads(self.manifest_json)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("shadow v2 manifest is not JSON") from exc
        if not isinstance(manifest, dict) or _canonical_json(manifest) != self.manifest_json:
            raise ValueError("shadow v2 manifest is not canonical JSON")
        _manifest_rows(manifest, max_total_bytes=MAX_GENERATION_BYTES, max_files=self.max_files)
        if (manifest["generation_id"] != self.request.generation_id
                or manifest["manifest_sha256"] != self.request.checkpoint_manifest_sha256):
            raise StaleLease("shadow v2 manifest differs from install request identity")
        _validate_sha(self.marker_sha256, "shadow v2 marker SHA")

    @classmethod
    def from_manifest(cls, request: DCPInstallRequest, manifest: Mapping[str, Any],
            marker_sha256: str, *, max_files: int = MAX_FILES) -> "ShadowDCPInstallRequestV2":
        return cls(request, _canonical_json(dict(manifest)), marker_sha256, max_files)

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_json)

    def encode(self) -> bytes:
        body = {"schema": SHADOW_INSTALL_SCHEMA,
            "request": json.loads(self.request.encode()),
            "manifest": self.manifest, "marker_sha256": self.marker_sha256}
        raw = _canonical_json(body)
        if len(raw) > MAX_SHADOW_CONTROL_BYTES:
            raise ValueError("shadow v2 install metadata exceeds its explicit bound")
        return raw

    @classmethod
    def decode(cls, raw: bytes, *, max_files: int = MAX_FILES) -> "ShadowDCPInstallRequestV2":
        if type(raw) is not bytes or not 0 < len(raw) <= MAX_SHADOW_CONTROL_BYTES:
            raise ValueError("shadow v2 request exceeds its explicit control-frame bound")
        try:
            body = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("shadow v2 request is not JSON") from exc
        if (not isinstance(body, dict) or set(body) != {
                "schema", "request", "manifest", "marker_sha256"}
                or body["schema"] != SHADOW_INSTALL_SCHEMA
                or _canonical_json(body) != raw):
            raise ValueError("shadow v2 request schema/canonical encoding mismatch")
        request = DCPInstallRequest.decode(_canonical_json(body["request"]))
        return cls.from_manifest(request, body["manifest"], body["marker_sha256"],
            max_files=max_files)


@dataclass(frozen=True, slots=True)
class ShadowCPUInstallProfile:
    """Separate bounded profile; the legacy in-place 64 MiB path is unchanged."""

    staging_root: str
    max_model_state_bytes: int
    max_two_actor_resident_bytes: int
    max_generation_bytes: int
    chunk_bytes: int
    lock_timeout_seconds: float = 30.0

    def __post_init__(self):
        if (type(self.staging_root) is not str or not os.path.isabs(self.staging_root)
                or len(self.staging_root.encode()) > 4096):
            raise ValueError("shadow staging root must be an absolute bounded path")
        if (type(self.max_model_state_bytes) is not int
                or not 1 <= self.max_model_state_bytes <= (256 << 20)
                or type(self.max_two_actor_resident_bytes) is not int
                or not 1 <= self.max_two_actor_resident_bytes <= (512 << 20)
                or type(self.max_generation_bytes) is not int
                or not 1 <= self.max_generation_bytes <= (1 << 30)
                or type(self.chunk_bytes) is not int
                or not 1 <= self.chunk_bytes <= MAX_CHUNK_BYTES):
            raise ValueError("shadow model/generation/chunk bounds are invalid")
        if (isinstance(self.lock_timeout_seconds, bool)
                or not isinstance(self.lock_timeout_seconds, (int, float))
                or not 0 < self.lock_timeout_seconds <= 3600):
            raise ValueError("shadow lock timeout must be finite and bounded")


def _ensure_private_root(path: Path) -> None:
    if not path.exists():
        path.mkdir(parents=True, mode=0o700)
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or path.is_symlink()
            or path.resolve(strict=True) != path or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError("per-incarnation shadow stage root must be a real owner-only 0700 directory")


def _check_stage_root_inventory(path: Path) -> None:
    """Allow only the persistent lock; crash leftovers require supervisor cleanup."""
    # The single per-incarnation lock is reused across update generations.
    # Keeping one persistent file avoids unbounded lock-file accumulation.
    expected_lock = ".transport.lock"
    for entry in path.iterdir():
        if entry.name != expected_lock:
            raise RuntimeError("shadow root has an orphan/unknown stage; owner cleanup is required")
        info = entry.lstat()
        if (not stat.S_ISREG(info.st_mode) or entry.is_symlink()
                or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_nlink != 1 or info.st_size != 0):
            raise RuntimeError("shadow root persistent lock is not the expected empty regular file")


def _state_bytes(model: torch.nn.Module) -> int:
    state = model.state_dict()
    if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise TypeError("shadow model state must be a nonempty tensor mapping")
    if any(value.device.type != "cpu" for value in state.values()):
        raise ValueError("this profile only accepts CPU shadow actors")
    return sum(value.numel() * value.element_size() for value in state.values())


def _cuda_state_bytes(model: torch.nn.Module) -> int:
    """Count CUDA state metadata without copying tensor payloads to the host."""
    state = model.state_dict()
    if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise TypeError("CUDA shadow state must be a nonempty tensor mapping")
    if any(value.device != torch.device("cuda:0") or value.dtype != torch.float32
           or value.layout != torch.strided for value in state.values()):
        raise ValueError("CUDA shadow state requires strided FP32 tensors on visible cuda:0")
    # Count aliases conservatively, matching the complete state-dict caps.
    return sum(value.numel() * value.element_size() for value in state.values())


def _read_marker_bounded(path: Path) -> bytes:
    """Read a pinned completion marker without an unbounded read_bytes call."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if (not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= 4096
                or before.st_nlink != 1):
            raise ValueError("shadow marker must be a bounded single-link regular file")
        chunks = bytearray()
        while len(chunks) <= 4096:
            block = os.read(fd, min(1024, 4097 - len(chunks)))
            if not block:
                break
            chunks.extend(block)
        after = os.fstat(fd)
        before_identity = (before.st_dev, before.st_ino, before.st_size,
            before.st_mtime_ns, before.st_ctime_ns)
        after_identity = (after.st_dev, after.st_ino, after.st_size,
            after.st_mtime_ns, after.st_ctime_ns)
        if (len(chunks) != before.st_size or len(chunks) > 4096
                or before_identity != after_identity):
            raise ValueError("shadow marker changed or exceeded its bounded size while reading")
        return bytes(chunks)
    finally:
        os.close(fd)


def _yuformer_state_upper_bound(config: Mapping[str, Any], *, dtype_bytes: int = 8,
        buffer_allowance_bytes: int = 0) -> int:
    """Bound logical state bytes; CUDA profile opts into FP32 plus buffer headroom."""
    names = ("vocab_size", "hidden_size", "intermediate_size", "num_layers",
        "num_heads", "num_kv_heads", "max_seq_len", "attention_every")
    values = {name: config.get(name) for name in names}
    ceilings = {"vocab_size": 1 << 24, "hidden_size": 32768,
        "intermediate_size": 65536, "num_layers": 256,
        "num_heads": 2048, "num_kv_heads": 2048,
        "max_seq_len": 1 << 20, "attention_every": 256}
    for name, value in values.items():
        if type(value) is not int or not 1 <= value <= ceilings[name]:
            raise ValueError("shadow model geometry is not within the bounded YuFormer recipe")
    hidden, heads, kv_heads = values["hidden_size"], values["num_heads"], values["num_kv_heads"]
    if hidden % heads or heads % kv_heads or kv_heads > heads:
        raise ValueError("shadow YuFormer head geometry is invalid")
    for name in ("qk_norm", "attention_output_gate", "tie_word_embeddings"):
        if type(config.get(name)) is not bool:
            raise ValueError(f"shadow YuFormer config requires explicit {name}")
    if (type(dtype_bytes) is not int or dtype_bytes not in (4, 8)
            or type(buffer_allowance_bytes) is not int or buffer_allowance_bytes < 0):
        raise ValueError("shadow state estimate policy is invalid")
    head_dim = hidden // heads
    kv_width = kv_heads * head_dim
    gate_layers = (values["num_layers"] - values["num_layers"] // values["attention_every"]
        if config["attention_output_gate"] else 0)
    logical_weights = 2 * values["vocab_size"] * hidden
    logical_weights += values["num_layers"] * (
        hidden * (hidden + 2 * kv_width) + hidden * hidden
        + 2 * hidden + 3 * hidden * values["intermediate_size"]
        + (2 * head_dim if config["qk_norm"] else 0))
    logical_weights += gate_layers * hidden * hidden
    logical_weights += hidden  # final RMS norm
    logical_buffers = 2 * values["max_seq_len"] * head_dim
    # The default CPU estimate stays at eight bytes per logical element.
    # The CUDA-only caller uses FP32 storage plus a fixed 512 MiB allowance for
    # persistent buffers/allocator-facing state; tied embeddings are counted
    # twice conservatively, and a later live-state cap still applies.
    return (logical_weights + logical_buffers) * dtype_bytes + buffer_allowance_bytes


def _head_from_journal(journal: RolloutJournal) -> PolicyHead:
    fields = journal.sampler_policy_head()
    head = PolicyHead(
        run_id=fields["run_id"], trainer_incarnation=fields["trainer_incarnation"],
        journal_epoch=fields["journal_epoch"], policy_revision=fields["policy_revision"],
        actor_weight_sha256=fields["actor_weight_sha256"],
        model_config_sha256=fields["model_config_sha256"],
        sampler_contract_sha256=fields["sampler_contract_sha256"],
    )
    if head.digest != fields["policy_head_sha256"]:
        raise StaleLease("journal policy-head encoding is inconsistent")
    return head


def _check_worker_monotonicity(worker: NativeRolloutWorker, head: PolicyHead,
        binding: WorkerBinding) -> None:
    old = worker.journal_sampler
    if old is None:
        if worker.journal_binding is not None or worker.journal_head is not None:
            raise StaleLease("worker has partial prior sampler identity")
        return
    if worker.journal_binding != old.binding or worker.journal_head != old.head:
        raise StaleLease("worker sampler and worker identity fields disagree")
    if worker.sha != old.head.actor_weight_sha256:
        raise StaleLease("worker's recorded active weight SHA differs from its sampler head")
    old._assert_model_snapshot()
    if binding.worker_incarnation != old.binding.worker_incarnation:
        raise StaleLease("shadow install cannot change worker incarnation")
    if binding.sync_epoch <= old.binding.sync_epoch:
        raise StaleLease("shadow install must advance the worker sync epoch")
    previous = old.head
    if previous is None or head.run_id != previous.run_id:
        raise StaleLease("shadow install cannot change or omit the active run head")
    if head.trainer_incarnation == previous.trainer_incarnation:
        if head.journal_epoch < previous.journal_epoch:
            raise StaleLease("shadow policy journal epoch cannot move backwards")
        if (head.journal_epoch == previous.journal_epoch
                and head.policy_revision < previous.policy_revision):
            raise StaleLease("shadow policy revision cannot move backwards")
        if (head.journal_epoch == previous.journal_epoch
                and head.policy_revision == previous.policy_revision and head != previous):
            raise StaleLease("one policy epoch/revision cannot identify two weight heads")
    elif head.journal_epoch <= previous.journal_epoch:
        raise StaleLease("shadow policy journal epoch must advance across trainer incarnations")


def _verify_repeated_ack_live_weights(worker: NativeRolloutWorker,
        head: PolicyHead) -> str:
    """Re-hash current bytes before answering a duplicate install request."""
    sampler = worker.journal_sampler
    if sampler is None or sampler.head != head:
        raise StaleLease("duplicate shadow ACK has no matching active sampler head")
    sampler._assert_model_snapshot()
    actual_weight_sha = _live_actor_weight_digest(worker.model)
    if actual_weight_sha != head.actor_weight_sha256:
        raise StaleLease("current shadow worker tensor bytes differ from the durable head")
    return actual_weight_sha


def _remove_completed_stage(stage_root: Path, generation_id: str,
        manifest: Mapping[str, Any], *, max_files: int = MAX_FILES) -> None:
    """Delete only the exact published files from this private install attempt."""
    final = stage_root / f"generation-{generation_id}"
    if not final.exists() and not final.is_symlink():
        return
    if final.is_symlink() or not final.is_dir() or final.resolve(strict=True) != final:
        raise RuntimeError("published shadow stage changed identity before cleanup")
    rows, _ = _manifest_rows(dict(manifest), max_total_bytes=MAX_GENERATION_BYTES,
        max_files=max_files)
    expected = {row["path"] for row in rows} | {MARKER_NAME}
    actual = set()
    for item in final.rglob("*"):
        if item.is_symlink():
            raise RuntimeError("shadow stage cleanup found an unexpected symlink")
        if item.is_file():
            actual.add(item.relative_to(final).as_posix())
        elif not item.is_dir():
            raise RuntimeError("shadow stage cleanup found an unsupported filesystem object")
    if actual != expected:
        raise RuntimeError("shadow stage cleanup refuses unknown or missing generation files")
    for relative in sorted(expected, key=lambda value: (value.count("/"), value), reverse=True):
        item = final.joinpath(*PurePosixPath(relative).parts)
        item.unlink()
        parent = item.parent
        while parent != final:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
    final.rmdir()
    parent_fd = os.open(stage_root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)




@dataclass(frozen=True, slots=True)
class CudaFull152InstallProfile:
    """Explicit one-worker CUDA shadow profile; legacy CPU limits remain unchanged."""
    staging_root: str
    max_model_state_bytes: int
    max_two_actor_resident_bytes: int
    max_generation_bytes: int
    chunk_bytes: int
    lock_timeout_seconds: float = 30.0

    def __post_init__(self):
        if (type(self.staging_root) is not str or not os.path.isabs(self.staging_root)
                or os.path.normpath(self.staging_root) != self.staging_root
                or str(Path(self.staging_root).resolve(strict=False)) != self.staging_root):
            raise ValueError("CUDA staging root must be normalized and absolute")
        for key in ("max_model_state_bytes", "max_two_actor_resident_bytes", "max_generation_bytes", "chunk_bytes"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError("CUDA shadow byte caps must be positive integers")
        if (self.max_model_state_bytes > 8 << 30
                or self.max_two_actor_resident_bytes > 16 << 30
                or self.max_two_actor_resident_bytes < self.max_model_state_bytes
                or self.max_generation_bytes > 64 << 30
                or self.chunk_bytes > MAX_CHUNK_BYTES
                or isinstance(self.lock_timeout_seconds, bool)
                or not isinstance(self.lock_timeout_seconds, (int, float))
                or not 0 < self.lock_timeout_seconds <= 3600):
            raise ValueError("CUDA shadow profile exceeds the fixed full152 resource cap")


async def install_shadow_cpu_dcp_generation(worker: NativeRolloutWorker,
        journal: RolloutJournal, envelope: ShadowDCPInstallRequestV2, *,
        model_factory_pin: WorkerFactoryPin, model_config: Mapping[str, Any],
        sampler_limits: SamplerLimits, profile: ShadowCPUInstallProfile,
        progress: dict[str, str] | None = None) -> dict[str, Any]:
    """Stage a verified generation, DCP-load a fresh actor, then swap+ACK.

    The currently active ``worker.model`` and sampler are never passed to
    ``dcp.load``. Any staging, construction, DCP, digest, or activation failure
    before the pointer swap leaves that old actor/head intact. This is a CPU
    shadow-model proof path; resident memory temporarily includes two models.
    """
    if progress is not None:
        progress["stage"] = "preflight"
    _verify_stage_helper_source()
    if (not isinstance(worker, NativeRolloutWorker) or not isinstance(journal, RolloutJournal)
            or journal.schema_version != 4 or journal.owner
            or not isinstance(envelope, ShadowDCPInstallRequestV2)
            or not isinstance(model_factory_pin, WorkerFactoryPin)
            or not isinstance(sampler_limits, SamplerLimits)
            or not isinstance(profile, ShadowCPUInstallProfile)):
        raise TypeError("shadow installer requires typed schema-4 worker/profile inputs")
    request = envelope.request
    manifest = envelope.manifest
    journal.check_coordinator_alive()
    if request.worker_id != worker.name or request.worker_incarnation != worker.worker_incarnation:
        raise StaleLease("shadow DCP request targets a different worker incarnation")
    tx = journal.dcp_checkpoint_transaction(request.transaction_id)
    bridge = journal.dcp_bridge_state()
    reinstall = (tx is not None and tx["state"] == "ACTIVE"
        and bridge["state"] == "RECOVERING"
        and bridge["generation_id"] == request.generation_id)
    if (tx is None or (tx["state"] != "INSTALL_PENDING" and not reinstall)
            or tx["generation_id"] != request.generation_id
            or tx["manifest_sha"] != request.checkpoint_manifest_sha256
            or tx["actor_weight_sha"] is None
            or bridge["generation_id"] != request.generation_id
            or bridge["manifest_sha256"] != request.checkpoint_manifest_sha256):
        raise StaleLease("shadow request is not the exact pending/recovering durable generation")
    registered = journal.worker_binding(worker.name)
    if (registered["incarnation"] != request.worker_incarnation
            or registered["sync_epoch"] != request.sync_epoch
            or worker.group_size != journal.limits.group_size
            or worker.eos != journal.limits.eos_token_id
            or sampler_limits.max_group_size < journal.limits.group_size
            or sampler_limits.max_new_tokens < journal.limits.max_response_tokens):
        raise StaleLease("shadow request differs from current worker binding/limits")
    head = _head_from_journal(journal)
    if (head.digest != request.policy_head_sha256
            or head.actor_weight_sha256 != tx["actor_weight_sha"]
            or head.sampler_contract_sha256 != SAMPLER_CONTRACT_SHA256):
        raise StaleLease("shadow request differs from canonical durable policy head")
    if not isinstance(manifest, Mapping):
        raise TypeError("native DCP manifest mapping is required")
    manifest_raw = _canonical_json(dict(manifest))
    if len(manifest_raw) > (8 << 20):
        raise ValueError("native DCP manifest exceeds the shadow profile bound")
    _, generation_bytes = _manifest_rows(dict(manifest),
        max_total_bytes=profile.max_generation_bytes)
    if (manifest.get("generation_id") != request.generation_id
            or manifest.get("manifest_sha256") != request.checkpoint_manifest_sha256
            or manifest.get("trainer_step") != tx["expected_post_step"]):
        raise StaleLease("shadow manifest differs from the journal transaction")
    if generation_bytes > profile.max_generation_bytes:
        raise ShadowStateBudgetError("DCP generation exceeds the explicit shadow disk budget")
    source = Path(request.generation_path)
    if (not source.is_absolute() or source.is_symlink()
            or source.name != f"generation-{request.generation_id}"
            or not source.is_dir() or source.resolve(strict=True) != source):
        raise ValueError("shadow source must be the normalized immutable generation path")
    _verify_journal_pinned_marker(source, tx, request)
    marker_path = source / MARKER_NAME
    marker_bytes = _read_marker_bounded(marker_path)
    marker_sha = hashlib.sha256(marker_bytes).hexdigest()
    if (marker_sha != tx["marker_sha"] or marker_sha != envelope.marker_sha256):
        raise StaleLease("shadow source marker differs from journal byte pin")
    if (worker.journal_dcp_transaction_id == request.transaction_id
            and worker.journal_dcp_generation_id == request.generation_id
            and worker.journal_dcp_manifest_sha256 == request.checkpoint_manifest_sha256
            and worker.journal_binding == WorkerBinding(worker.name,
                request.worker_incarnation, request.sync_epoch)
            and worker.journal_head == head and worker.journal_sampler is not None
            and worker.sha == head.actor_weight_sha256):
        # The coordinator can retry an ACK after a lost response. Verify local
        # object/version fences and current tensor bytes, then repeat the
        # identical ACK without reloading the DCP payload.
        actual_weight_sha = _verify_repeated_ack_live_weights(worker, head)
        return {
            "schema": SHADOW_INSTALL_SCHEMA,
            "status": "ACK",
            "worker_id": worker.name,
            "worker_incarnation": request.worker_incarnation,
            "sync_epoch": request.sync_epoch,
            "policy_head_sha256": head.digest,
            "checkpoint_manifest_sha256": request.checkpoint_manifest_sha256,
            "observed_weight_sha256": actual_weight_sha,
            "sampler_contract_sha256": head.sampler_contract_sha256,
        }
    if type(model_config) is not dict or len(_canonical_json(model_config)) > (64 << 10):
        raise ValueError("shadow factory config must be a bounded JSON object")
    estimated_state_bytes = _yuformer_state_upper_bound(model_config)
    old_state_bytes = _state_bytes(worker.model)
    if progress is not None:
        progress["stage"] = "state_budget"
    if estimated_state_bytes > profile.max_model_state_bytes:
        raise ShadowStateBudgetError("preflight YuFormer state estimate exceeds the shadow actor cap")
    if old_state_bytes + estimated_state_bytes > profile.max_two_actor_resident_bytes:
        raise ShadowStateBudgetError("old+shadow actor state estimate exceeds the explicit resident cap")
    if progress is not None:
        progress["stage"] = "factory_source"
    factory = _resolve_source_bound(model_factory_pin.selector,
        model_factory_pin.module_file_sha256)
    stage_root = Path(profile.staging_root)
    # Protect the configured pool root and both generated path components;
    # securing only the final incarnation directory leaves sibling staging
    # roots enumerable through a permissive parent directory.
    _ensure_private_root(stage_root.parent.parent)
    _ensure_private_root(stage_root.parent)
    _ensure_private_root(stage_root)
    _check_stage_root_inventory(stage_root)
    stage = DCPGenerationStage(staging_root=stage_root,
        transaction_id=request.transaction_id, generation_id=request.generation_id,
        manifest=manifest, marker_bytes=marker_bytes, marker_sha256=marker_sha,
        worker_id=worker.name, worker_incarnation=request.worker_incarnation,
        sync_epoch=request.sync_epoch, policy_head_sha256=request.policy_head_sha256,
        chunk_bytes=profile.chunk_bytes, max_total_bytes=profile.max_generation_bytes)
    staged_generation = None
    original_error = None
    try:
        if progress is not None:
            progress["stage"] = "file_stage"
        staged_generation = stage_generation_from_local_source(
            source_generation=source, stage=stage)
        # Worker lock fences claims and the sampler lock fences direct sampler
        # callers. Hold both before allocating/loading the second actor so an
        # old in-flight cache cannot overlap the explicit two-actor budget.
        await asyncio.wait_for(worker.lock.acquire(),
            timeout=float(profile.lock_timeout_seconds))
        if worker._journal_install_terminal or worker._journal_install_in_progress:
            worker.lock.release()
            raise RuntimeError("worker is terminal or already installing")
        worker._journal_install_in_progress = True
        old_sampler = worker.journal_sampler
        sampler_lock_acquired = False
        try:
            if old_sampler is not None:
                sampler_lock_acquired = old_sampler._state_lock.acquire(blocking=False)
                if not sampler_lock_acquired:
                    raise RuntimeError("old sampler has an active caller outside the worker lock")
            # Re-read journal fencing and worker epoch after waiting for
            # the old sample to finish; a stale installer may not swap.
            journal.check_coordinator_alive()
            now_tx = journal.dcp_checkpoint_transaction(request.transaction_id)
            now_bridge = journal.dcp_bridge_state()
            now_binding = journal.worker_binding(worker.name)
            if (now_tx is None or now_tx["manifest_sha"] != request.checkpoint_manifest_sha256
                    or now_bridge["generation_id"] != request.generation_id
                    or now_binding["incarnation"] != request.worker_incarnation
                    or now_binding["sync_epoch"] != request.sync_epoch
                    or _head_from_journal(journal) != head):
                raise StaleLease("durable head changed while the shadow actor was being prepared")
            if old_sampler is not None:
                _check_worker_monotonicity(worker, head,
                    WorkerBinding(worker.name, request.worker_incarnation, request.sync_epoch))
                if tx["window_id"] is None:
                    predecessor_sha = journal.config["base_weight_sha256"]
                    predecessor_revision = journal.config["base_version"]
                else:
                    predecessor = journal.db.execute(
                        "SELECT actor_weight_sha FROM dcp_generation_history WHERE generation_id=? "
                        "AND manifest_sha=? AND state='ACTIVE'",
                        (tx["predecessor_generation"], tx["predecessor_manifest_sha"]),
                    ).fetchone()
                    if predecessor is None:
                        raise StaleLease("shadow update has no complete active predecessor generation")
                    predecessor_sha = predecessor["actor_weight_sha"]
                    predecessor_revision = tx["expected_post_step"] - 1
                old_expected = PolicyHead(
                    run_id=journal.config["run_sha256"],
                    trainer_incarnation=journal.config["trainer_incarnation"],
                    journal_epoch=tx["journal_epoch"],
                    policy_revision=predecessor_revision,
                    actor_weight_sha256=predecessor_sha,
                    model_config_sha256=journal.config["model_config_sha256"],
                    sampler_contract_sha256=journal.config["sampler_contract_sha256"],
                )
                if old_sampler.head != old_expected:
                    raise StaleLease("shadow install does not follow this worker's exact durable predecessor head")
            elif (worker.journal_binding is not None or worker.journal_head is not None
                    or worker.journal_dcp_generation_id is not None or request.sync_epoch < 1):
                raise StaleLease("worker has inconsistent prior identity or invalid first epoch")

            if progress is not None:
                progress["stage"] = "model_factory"
            shadow = factory(json.loads(_canonical_json(model_config)))
            if not isinstance(shadow, torch.nn.Module):
                raise TypeError("source-pinned model factory did not return torch.nn.Module")
            shadow.eval()
            actual_shadow_bytes = _state_bytes(shadow)
            if progress is not None:
                progress["stage"] = "state_budget"
            if actual_shadow_bytes > profile.max_model_state_bytes:
                raise ShadowStateBudgetError("shadow model state exceeds the explicit profile byte cap")
            if progress is not None:
                progress["stage"] = "preflight"
            if model_config_sha256(shadow) != head.model_config_sha256:
                raise StaleLease("shadow model config differs from the durable head")
            prefix, dcp_target = _state_prefix(shadow, staged_generation)
            del prefix

            if progress is not None:
                progress["stage"] = "dcp_load_shadow"
            def load_shadow():
                dcp.load(dcp_target, checkpoint_id=str(staged_generation), no_dist=True)
            await settled_thread(load_shadow)
            if progress is not None:
                progress["stage"] = "weight_digest"
            # The schema-4 head digest is the wrapped actor namespace
            # (``core.<name>``), while the shadow module exposes bare actor
            # keys. Hash the exact DCP target mapping after the supported
            # prefix normalization used by the legacy installer.
            observed = _prefixed_weight_digest(dcp_target)
            if observed != head.actor_weight_sha256:
                raise ValueError("shadow actor SHA differs from the exact durable head")

            if progress is not None:
                progress["stage"] = "sampler_activation"
            binding = WorkerBinding(worker.name, request.worker_incarnation, request.sync_epoch)
            initial_binding = WorkerBinding(worker.name, request.worker_incarnation,
                request.sync_epoch - 1)
            replacement_sampler = TensorCachedSampler(shadow,
                binding=initial_binding, limits=sampler_limits)
            ack = replacement_sampler.activate_after_install(head,
                worker_binding=binding, observed_weight_sha256=observed)
            result = {
                "schema": SHADOW_INSTALL_SCHEMA,
                "status": "ACK",
                "worker_id": binding.worker_id,
                "worker_incarnation": binding.worker_incarnation,
                "sync_epoch": binding.sync_epoch,
                "policy_head_sha256": ack.policy_head_sha256,
                "checkpoint_manifest_sha256": request.checkpoint_manifest_sha256,
                "observed_weight_sha256": ack.observed_weight_sha256,
                "sampler_contract_sha256": head.sampler_contract_sha256,
            }
            # Release stage bytes before pointer activation. If exact cleanup
            # fails, the old model/head remain the only active worker state.
            if progress is not None:
                progress["stage"] = "stage_cleanup"
            _remove_completed_stage(stage_root, request.generation_id, manifest)
            staged_generation = None
            worker.model = shadow
            worker.journal_sampler = replacement_sampler
            worker._shadow_sampler_generation = getattr(worker, "_shadow_sampler_generation", 0) + 1
            worker.journal_binding = binding
            worker.journal_head = head
            worker.version = head.policy_revision
            worker.sha = observed
            worker.journal_dcp_transaction_id = request.transaction_id
            worker.journal_dcp_generation_id = request.generation_id
            worker.journal_dcp_manifest_sha256 = request.checkpoint_manifest_sha256
            return result
        finally:
            if sampler_lock_acquired:
                old_sampler._state_lock.release()
            worker._journal_install_in_progress = False
            worker.lock.release()
    except BaseException as exc:
        original_error = exc
        raise
    finally:
        if staged_generation is not None:
            try:
                _remove_completed_stage(stage_root, request.generation_id, manifest)
            except BaseException as cleanup_error:
                if original_error is not None and hasattr(original_error, "add_note"):
                    original_error.add_note(
                        f"shadow stage cleanup also failed: {type(cleanup_error).__name__}")
                elif original_error is None:
                    raise

async def install_cuda_full152_dcp_generation(worker: NativeRolloutWorker,
        journal: RolloutJournal, envelope: ShadowDCPInstallRequestV2, *,
        model_factory_pin: WorkerFactoryPin, model_config: Mapping[str, Any],
        factory_spec: Mapping[str, Any], node_context, sampler_limits: SamplerLimits, profile: CudaFull152InstallProfile,
        progress: dict[str, str] | None = None) -> dict[str, Any]:
    """Stage a verified generation, DCP-load a fresh actor, then swap+ACK.

    The currently active ``worker.model`` and sampler are never passed to
    ``dcp.load``. Any staging, construction, DCP, digest, or activation failure
    before the pointer swap leaves that old actor/head intact. Both actors stay
    on visible cuda:0; state accounting reads metadata and preserves the fixed
    model and two-actor residency caps.
    """
    if progress is not None:
        progress["stage"] = "preflight"
    _verify_stage_helper_source()
    if (not isinstance(worker, NativeRolloutWorker) or not isinstance(journal, RolloutJournal)
            or journal.schema_version != 4 or journal.owner
            or not isinstance(envelope, ShadowDCPInstallRequestV2)
            or not isinstance(model_factory_pin, WorkerFactoryPin)
            or not isinstance(sampler_limits, SamplerLimits)
            or not isinstance(profile, CudaFull152InstallProfile)
            or not isinstance(factory_spec, Mapping) or node_context is None):
        raise TypeError("shadow installer requires typed schema-4 worker/profile inputs")
    node_context.assert_current()
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        raise RuntimeError("CUDA sampler child must not join NCCL")
    request = envelope.request
    manifest = envelope.manifest
    journal.check_coordinator_alive()
    if request.worker_id != worker.name or request.worker_incarnation != worker.worker_incarnation:
        raise StaleLease("shadow DCP request targets a different worker incarnation")
    tx = journal.dcp_checkpoint_transaction(request.transaction_id)
    bridge = journal.dcp_bridge_state()
    reinstall = (tx is not None and tx["state"] == "ACTIVE"
        and bridge["state"] == "RECOVERING"
        and bridge["generation_id"] == request.generation_id)
    if (tx is None or (tx["state"] != "INSTALL_PENDING" and not reinstall)
            or tx["generation_id"] != request.generation_id
            or tx["manifest_sha"] != request.checkpoint_manifest_sha256
            or tx["actor_weight_sha"] is None
            or bridge["generation_id"] != request.generation_id
            or bridge["manifest_sha256"] != request.checkpoint_manifest_sha256):
        raise StaleLease("shadow request is not the exact pending/recovering durable generation")
    registered = journal.worker_binding(worker.name)
    if (registered["incarnation"] != request.worker_incarnation
            or registered["sync_epoch"] != request.sync_epoch
            or worker.group_size != journal.limits.group_size
            or worker.eos != journal.limits.eos_token_id
            or sampler_limits.max_group_size < journal.limits.group_size
            or sampler_limits.max_new_tokens < journal.limits.max_response_tokens):
        raise StaleLease("shadow request differs from current worker binding/limits")
    head = _head_from_journal(journal)
    if (head.digest != request.policy_head_sha256
            or head.actor_weight_sha256 != tx["actor_weight_sha"]
            or head.sampler_contract_sha256 != SAMPLER_CONTRACT_SHA256):
        raise StaleLease("shadow request differs from canonical durable policy head")
    if not isinstance(manifest, Mapping):
        raise TypeError("native DCP manifest mapping is required")
    manifest_raw = _canonical_json(dict(manifest))
    if len(manifest_raw) > (8 << 20):
        raise ValueError("native DCP manifest exceeds the shadow profile bound")
    _, generation_bytes = _manifest_rows(dict(manifest),
        max_total_bytes=profile.max_generation_bytes, max_files=MAX_CUDA_FILES)
    if (manifest.get("generation_id") != request.generation_id
            or manifest.get("manifest_sha256") != request.checkpoint_manifest_sha256
            or manifest.get("trainer_step") != tx["expected_post_step"]):
        raise StaleLease("shadow manifest differs from the journal transaction")
    if generation_bytes > profile.max_generation_bytes:
        raise ShadowStateBudgetError("DCP generation exceeds the explicit shadow disk budget")
    source = Path(request.generation_path)
    if (not source.is_absolute() or source.is_symlink()
            or source.name != f"generation-{request.generation_id}"
            or not source.is_dir() or source.resolve(strict=True) != source):
        raise ValueError("shadow source must be the normalized immutable generation path")
    _verify_journal_pinned_marker(source, tx, request)
    marker_path = source / MARKER_NAME
    marker_bytes = _read_marker_bounded(marker_path)
    marker_sha = hashlib.sha256(marker_bytes).hexdigest()
    if (marker_sha != tx["marker_sha"] or marker_sha != envelope.marker_sha256):
        raise StaleLease("shadow source marker differs from journal byte pin")
    if (worker.journal_dcp_transaction_id == request.transaction_id
            and worker.journal_dcp_generation_id == request.generation_id
            and worker.journal_dcp_manifest_sha256 == request.checkpoint_manifest_sha256
            and worker.journal_binding == WorkerBinding(worker.name,
                request.worker_incarnation, request.sync_epoch)
            and worker.journal_head == head and worker.journal_sampler is not None
            and worker.sha == head.actor_weight_sha256):
        # The coordinator can retry an ACK after a lost response. Verify local
        # object/version fences and current tensor bytes, then repeat the
        # identical ACK without reloading the DCP payload.
        from yuformer_rl_ext.full152_gpu_sampler import _worker_compatible_local_digest
        actual_weight_sha = _worker_compatible_local_digest(
            worker.model.state_dict(), max_block_bytes=16 << 20, require_cuda=True)
        if actual_weight_sha != head.actor_weight_sha256:
            raise StaleLease("CUDA repeated ACK no longer matches live actor bytes")
        return {
            "schema": SHADOW_INSTALL_SCHEMA,
            "status": "ACK",
            "worker_id": worker.name,
            "worker_incarnation": request.worker_incarnation,
            "sync_epoch": request.sync_epoch,
            "policy_head_sha256": head.digest,
            "checkpoint_manifest_sha256": request.checkpoint_manifest_sha256,
            "observed_weight_sha256": actual_weight_sha,
            "sampler_contract_sha256": head.sampler_contract_sha256,
        }
    if type(model_config) is not dict or len(_canonical_json(model_config)) > (64 << 10):
        raise ValueError("shadow factory config must be a bounded JSON object")
    estimated_state_bytes = _yuformer_state_upper_bound(model_config, dtype_bytes=4, buffer_allowance_bytes=512 << 20)
    old_state_bytes = _cuda_state_bytes(worker.model)
    if progress is not None:
        progress["stage"] = "state_budget"
    if estimated_state_bytes > profile.max_model_state_bytes:
        raise ShadowStateBudgetError("preflight YuFormer state estimate exceeds the shadow actor cap")
    if old_state_bytes + estimated_state_bytes > profile.max_two_actor_resident_bytes:
        raise ShadowStateBudgetError("old+shadow actor state estimate exceeds the explicit resident cap")
    if progress is not None:
        progress["stage"] = "factory_source"
    factory = _resolve_source_bound(model_factory_pin.selector,
        model_factory_pin.module_file_sha256)
    stage_root = Path(profile.staging_root)
    # Protect the configured pool root and both generated path components;
    # securing only the final incarnation directory leaves sibling staging
    # roots enumerable through a permissive parent directory.
    _ensure_private_root(stage_root.parent.parent)
    _ensure_private_root(stage_root.parent)
    _ensure_private_root(stage_root)
    _check_stage_root_inventory(stage_root)
    stage = DCPGenerationStage(staging_root=stage_root,
        transaction_id=request.transaction_id, generation_id=request.generation_id,
        manifest=manifest, marker_bytes=marker_bytes, marker_sha256=marker_sha,
        worker_id=worker.name, worker_incarnation=request.worker_incarnation,
        sync_epoch=request.sync_epoch, policy_head_sha256=request.policy_head_sha256,
        chunk_bytes=profile.chunk_bytes, max_total_bytes=profile.max_generation_bytes,
        max_files=MAX_CUDA_FILES)
    staged_generation = None
    original_error = None
    try:
        if progress is not None:
            progress["stage"] = "file_stage"
        staged_generation = stage_generation_from_local_source(
            source_generation=source, stage=stage)
        # Worker lock fences claims and the sampler lock fences direct sampler
        # callers. Hold both before allocating/loading the second actor so an
        # old in-flight cache cannot overlap the explicit two-actor budget.
        await asyncio.wait_for(worker.lock.acquire(),
            timeout=float(profile.lock_timeout_seconds))
        if worker._journal_install_terminal or worker._journal_install_in_progress:
            worker.lock.release()
            raise RuntimeError("worker is terminal or already installing")
        worker._journal_install_in_progress = True
        old_sampler = worker.journal_sampler
        sampler_lock_acquired = False
        try:
            if old_sampler is not None:
                sampler_lock_acquired = old_sampler._state_lock.acquire(blocking=False)
                if not sampler_lock_acquired:
                    raise RuntimeError("old sampler has an active caller outside the worker lock")
            # Re-read journal fencing and worker epoch after waiting for
            # the old sample to finish; a stale installer may not swap.
            journal.check_coordinator_alive()
            now_tx = journal.dcp_checkpoint_transaction(request.transaction_id)
            now_bridge = journal.dcp_bridge_state()
            now_binding = journal.worker_binding(worker.name)
            if (now_tx is None or now_tx["manifest_sha"] != request.checkpoint_manifest_sha256
                    or now_bridge["generation_id"] != request.generation_id
                    or now_binding["incarnation"] != request.worker_incarnation
                    or now_binding["sync_epoch"] != request.sync_epoch
                    or _head_from_journal(journal) != head):
                raise StaleLease("durable head changed while the shadow actor was being prepared")
            if old_sampler is not None:
                _check_worker_monotonicity(worker, head,
                    WorkerBinding(worker.name, request.worker_incarnation, request.sync_epoch))
                if tx["window_id"] is None:
                    predecessor_sha = journal.config["base_weight_sha256"]
                    predecessor_revision = journal.config["base_version"]
                else:
                    predecessor = journal.db.execute(
                        "SELECT actor_weight_sha FROM dcp_generation_history WHERE generation_id=? "
                        "AND manifest_sha=? AND state='ACTIVE'",
                        (tx["predecessor_generation"], tx["predecessor_manifest_sha"]),
                    ).fetchone()
                    if predecessor is None:
                        raise StaleLease("shadow update has no complete active predecessor generation")
                    predecessor_sha = predecessor["actor_weight_sha"]
                    predecessor_revision = tx["expected_post_step"] - 1
                old_expected = PolicyHead(
                    run_id=journal.config["run_sha256"],
                    trainer_incarnation=journal.config["trainer_incarnation"],
                    journal_epoch=tx["journal_epoch"],
                    policy_revision=predecessor_revision,
                    actor_weight_sha256=predecessor_sha,
                    model_config_sha256=journal.config["model_config_sha256"],
                    sampler_contract_sha256=journal.config["sampler_contract_sha256"],
                )
                if old_sampler.head != old_expected:
                    raise StaleLease("shadow install does not follow this worker's exact durable predecessor head")
            elif (worker.journal_binding is not None or worker.journal_head is not None
                    or worker.journal_dcp_generation_id is not None or request.sync_epoch < 1):
                raise StaleLease("worker has inconsistent prior identity or invalid first epoch")

            if progress is not None:
                progress["stage"] = "model_factory"
            node_context.assert_current()
            shadow = factory(json.loads(_canonical_json(model_config)), factory_spec=dict(factory_spec))
            if not isinstance(shadow, torch.nn.Module):
                raise TypeError("source-pinned GPU model factory did not return torch.nn.Module")
            shadow.eval()
            actual_shadow_bytes = _cuda_state_bytes(shadow)
            if (not tuple(shadow.parameters())
                    or any(parameter.device != torch.device("cuda:0") or parameter.dtype != torch.float32
                           for parameter in shadow.parameters())):
                raise ShadowStateBudgetError("CUDA shadow must be the FP32 actor on visible cuda:0")
            if progress is not None:
                progress["stage"] = "state_budget"
            if actual_shadow_bytes > profile.max_model_state_bytes:
                raise ShadowStateBudgetError("shadow model state exceeds the explicit profile byte cap")
            if progress is not None:
                progress["stage"] = "preflight"
            if model_config_sha256(shadow) != head.model_config_sha256:
                raise StaleLease("shadow model config differs from the durable head")
            prefix, dcp_target = _state_prefix(shadow, staged_generation)
            del prefix

            if progress is not None:
                progress["stage"] = "dcp_load_shadow"
            node_context.assert_current()
            from yuformer_rl_ext.full152_gpu_sampler import install_gpu_sampler_policy_checkpoint
            observed = install_gpu_sampler_policy_checkpoint(
                shadow, checkpoint_path=str(staged_generation),
                expected_model_config_sha256=head.model_config_sha256,
                expected_actor_weight_sha256=head.actor_weight_sha256,
                device="cuda:0")
            node_context.assert_current()
            if progress is not None:
                progress["stage"] = "weight_digest"
            if observed != head.actor_weight_sha256:
                raise ValueError("CUDA shadow actor SHA differs from the exact durable head")

            if progress is not None:
                progress["stage"] = "sampler_activation"
            binding = WorkerBinding(worker.name, request.worker_incarnation, request.sync_epoch)
            initial_binding = WorkerBinding(worker.name, request.worker_incarnation,
                request.sync_epoch - 1)
            replacement_sampler = TensorCachedSampler(shadow,
                binding=initial_binding, limits=sampler_limits)
            from yuformer_rl_ext.full152_gpu_sampler import bf16_generation_callable
            replacement_sampler.generate_group = bf16_generation_callable(
                replacement_sampler, replacement_sampler.generate_group,
                context_guard=node_context.assert_current)
            node_context.assert_current()
            ack = replacement_sampler.activate_after_install(head,
                worker_binding=binding, observed_weight_sha256=observed)
            result = {
                "schema": SHADOW_INSTALL_SCHEMA,
                "status": "ACK",
                "worker_id": binding.worker_id,
                "worker_incarnation": binding.worker_incarnation,
                "sync_epoch": binding.sync_epoch,
                "policy_head_sha256": ack.policy_head_sha256,
                "checkpoint_manifest_sha256": request.checkpoint_manifest_sha256,
                "observed_weight_sha256": ack.observed_weight_sha256,
                "sampler_contract_sha256": head.sampler_contract_sha256,
            }
            # Release stage bytes before pointer activation. If exact cleanup
            # fails, the old model/head remain the only active worker state.
            if progress is not None:
                progress["stage"] = "stage_cleanup"
            node_context.assert_current()
            _remove_completed_stage(stage_root, request.generation_id, manifest,
                max_files=MAX_CUDA_FILES)
            staged_generation = None
            node_context.assert_current()
            worker.model = shadow
            worker.journal_sampler = replacement_sampler
            worker._shadow_sampler_generation = getattr(worker, "_shadow_sampler_generation", 0) + 1
            worker.journal_binding = binding
            worker.journal_head = head
            worker.version = head.policy_revision
            worker.sha = observed
            worker.journal_dcp_transaction_id = request.transaction_id
            worker.journal_dcp_generation_id = request.generation_id
            worker.journal_dcp_manifest_sha256 = request.checkpoint_manifest_sha256
            return result
        finally:
            if sampler_lock_acquired:
                old_sampler._state_lock.release()
            worker._journal_install_in_progress = False
            worker.lock.release()
    except BaseException as exc:
        original_error = exc
        raise
    finally:
        if staged_generation is not None:
            try:
                _remove_completed_stage(stage_root, request.generation_id, manifest,
                max_files=MAX_CUDA_FILES)
            except BaseException as cleanup_error:
                if original_error is not None and hasattr(original_error, "add_note"):
                    original_error.add_note(
                        f"shadow stage cleanup also failed: {type(cleanup_error).__name__}")
                elif original_error is None:
                    raise



def _canonical_json(value: Any) -> bytes:
    import json
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False).encode("utf-8")

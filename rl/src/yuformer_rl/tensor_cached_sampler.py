"""Same-prompt, complete-group tensor sampler.

It reuses the real CachedYuFormerPolicy.prefill()/forward_chunk() and supports
one prompt and one output cap per complete group. It does not provide model
transport, multi-request batching, or a GPU inference service.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import threading
from typing import Tuple

import torch

from yuformer_rl.cached_policy import (CachedYuFormerPolicy, BF16_GPU_CACHED_VIEW_V1,
    MAX_BF16_GPU_CACHED_VIEW_BYTES)


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
SAMPLER_CONTRACT = {
    "name": "yuformer_cached_full_vocab_raw_logprob_v2",
    "distribution": "softmax(raw_logits), temperature=1, no top-k/top-p",
    "eos_is_action": True,
    "group_prompt": "one exact unpadded prompt shared by all group members",
    "stop": "sample all fixed rows each step; stop after all active rows emit EOS",
    "lease_loss": "cancel at decode boundary and discard the incomplete group",
    "kv": "private cache per complete group; no reuse after head change",
}
SAMPLER_CONTRACT_SHA256 = hashlib.sha256(json.dumps(
    SAMPLER_CONTRACT, sort_keys=True, separators=(",", ":"), allow_nan=False
).encode()).hexdigest()


def _canonical_sha256(value) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


@dataclass(frozen=True)
class PolicyHead:
    """Canonical delivery-policy identity, independent of worker process ID.

    Its digest schema matches the journal schema-v2 `sampler_policy_head()`
    fields. It is not the TwoHeadMachine update/durable-checkpoint head used by
    the trainer, and that trainer/DCP mapping remains a separate integration.
    """

    run_id: str
    trainer_incarnation: str
    journal_epoch: int
    policy_revision: int
    actor_weight_sha256: str
    model_config_sha256: str
    sampler_contract_sha256: str = SAMPLER_CONTRACT_SHA256

    def __post_init__(self):
        text_fields = (
            self.run_id, self.trainer_incarnation, self.actor_weight_sha256,
            self.model_config_sha256, self.sampler_contract_sha256,
        )
        if (any(type(value) is not str or not value or len(value.encode()) > 256
                for value in text_fields)
                or type(self.journal_epoch) is not int or self.journal_epoch < 0
                or type(self.policy_revision) is not int or self.policy_revision < 0
                or not _SHA256.fullmatch(self.actor_weight_sha256)
                or not _SHA256.fullmatch(self.model_config_sha256)
                or not _SHA256.fullmatch(self.sampler_contract_sha256)):
            raise ValueError("invalid canonical policy-head identity")

    @property
    def digest(self) -> str:
        return _canonical_sha256({
            "run_id": self.run_id,
            "trainer_incarnation": self.trainer_incarnation,
            "journal_epoch": self.journal_epoch,
            "policy_revision": self.policy_revision,
            "actor_weight_sha256": self.actor_weight_sha256,
            "model_config_sha256": self.model_config_sha256,
            "sampler_contract_sha256": self.sampler_contract_sha256,
        })


@dataclass(frozen=True)
class WorkerBinding:
    """Local engine incarnation and its independent install/sync attempt."""

    worker_id: str
    worker_incarnation: str
    sync_epoch: int

    def __post_init__(self):
        if (type(self.worker_id) is not str or not self.worker_id or len(self.worker_id.encode()) > 256
                or type(self.worker_incarnation) is not str or not self.worker_incarnation
                or len(self.worker_incarnation.encode()) > 256
                or type(self.sync_epoch) is not int or self.sync_epoch < 0):
            raise ValueError("invalid worker binding")


@dataclass(frozen=True)
class InstallAck:
    policy_head_sha256: str
    worker_binding: WorkerBinding
    observed_weight_sha256: str


@dataclass(frozen=True)
class SamplerLimits:
    """Explicit admission ceilings; the estimated-KV field is only nominal."""

    max_group_size: int
    max_prompt_tokens: int
    max_new_tokens: int
    max_group_action_tokens: int
    max_estimated_kv_bytes: int
    max_output_buffer_bytes: int

    def __post_init__(self):
        values = (
            self.max_group_size, self.max_prompt_tokens, self.max_new_tokens,
            self.max_group_action_tokens, self.max_estimated_kv_bytes,
            self.max_output_buffer_bytes,
        )
        if any(type(value) is not int or value < 1 for value in values):
            raise ValueError("sampler limits must be positive plain integers")
        if self.max_group_size < 2:
            raise ValueError("RL complete-group limit must permit at least two members")


@dataclass(frozen=True)
class SampledMember:
    member_index: int
    response_ids: Tuple[int, ...]
    behavior_logprobs: Tuple[float, ...]
    action_mask: Tuple[bool, ...]
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class SampledGroup:
    task_id: str
    prompt_id: str
    sampling_seed: int
    policy_head: PolicyHead
    policy_head_sha256: str
    sampler_contract_sha256: str
    prompt_token_count: int
    max_new_tokens: int
    estimated_kv_bytes: int
    members: Tuple[SampledMember, ...]


def model_config_sha256(model) -> str:
    """Digest the actual small config object, not a caller-supplied label."""
    to_dict = getattr(model.config, "to_dict", None)
    if not callable(to_dict):
        raise TypeError("model config must expose to_dict()")
    return _canonical_sha256(to_dict())


def parameter_object_snapshot(model) -> tuple:
    """Capture parameter, buffer and module-mode identity without hashing.

    `data_ptr`, storage pointer, and `_version` detect common replacement and
    in-place-update paths. This is intentionally a local mutation fence, not a
    cryptographic weight verifier; a separately qualified installer must
    verify actual model bytes and supply that attestation.
    """
    rows = []
    try:
        named = model.named_parameters(remove_duplicate=False)
    except TypeError:
        named = model.named_parameters()
    for name, parameter in named:
        storage = parameter.untyped_storage()
        rows.append(("parameter", name, id(parameter), parameter.data_ptr(),
                     storage.data_ptr(), storage.nbytes(), parameter.storage_offset(),
                     tuple(parameter.shape), tuple(parameter.stride()), str(parameter.dtype),
                     str(parameter.device), int(parameter._version), bool(parameter.requires_grad)))
    try:
        named_buffers = model.named_buffers(remove_duplicate=False)
    except TypeError:
        named_buffers = model.named_buffers()
    for name, buffer in named_buffers:
        storage = buffer.untyped_storage()
        rows.append(("buffer", name, id(buffer), buffer.data_ptr(),
                     storage.data_ptr(), storage.nbytes(), buffer.storage_offset(),
                     tuple(buffer.shape), tuple(buffer.stride()), str(buffer.dtype),
                     str(buffer.device), int(buffer._version), None))
    if not rows:
        raise ValueError("model has no parameters")
    module_modes = tuple((name, module.training) for name, module in model.named_modules())
    return tuple(rows), module_modes


def estimate_kv_bytes(model, *, batch_size: int, prompt_tokens: int,
                      max_new_tokens: int, prefill_chunk_size: int = 128) -> int:
    """Nominal admission reservation before sampler allocation, not a peak bound.

    Uses four bytes per K/V element even for lower precision. Counts full-attention
    capacity, a retained-plus-current-chunk SWA allowance, and one layer's projected
    K/V chunk. It does not account for overlapping old-cache, concatenated and cloned
    SWA tensors; with small prefill chunks it can understate even logical K/V live
    storage. It is not an allocator, activation, or HBM peak guarantee.
    """
    config = model.config
    total_tokens = prompt_tokens + max_new_tokens
    chunk = min(prefill_chunk_size, total_tokens)
    kv_width = config.num_kv_heads * config.head_dim
    bytes_per_pair_token = 2 * kv_width * 4  # K and V; nominal four-byte element assumption
    full = (batch_size * config.num_full_attn_layers * total_tokens
            * bytes_per_pair_token)
    swa_live = min(total_tokens, max(0, config.window_size - 1) + chunk)
    swa = batch_size * config.num_swa_layers * swa_live * bytes_per_pair_token
    one_layer_projection = batch_size * chunk * bytes_per_pair_token
    return full + swa + one_layer_projection


class SamplerCancelled(RuntimeError):
    """A lease was lost; partial group output is not publishable."""


class TensorCachedSampler:
    """Sample one complete group from one prompt and one immutable policy head.

    This v4 supports only one prompt and output cap per group. It has no
    multiple-prompt batching, per-row lengths, padding, dynamic slot admission,
    paged KV, cross-request prefix reuse, or mixed-policy trajectories.
    """

    def __init__(self, model, *, binding: WorkerBinding, limits: SamplerLimits):
        if not isinstance(binding, WorkerBinding) or not isinstance(limits, SamplerLimits):
            raise TypeError("explicit worker binding and hard sampler limits required")
        if model.training:
            raise ValueError("sampler model must be in eval mode")
        if not any(True for _ in model.parameters()):
            raise ValueError("sampler model must have parameters")
        self.model = model
        self.binding = binding
        self.limits = limits
        self.device = next(model.parameters()).device
        self.head: PolicyHead | None = None
        self._parameter_snapshot: tuple | None = None
        self._config_snapshot: str | None = None
        self._compute_profile_snapshot = None
        self._compute_view_cap_snapshot = None
        self._busy = False
        self._state_lock = threading.Lock()

    def _assert_model_snapshot(self) -> None:
        if getattr(self.model, "_yuformer_sampler_install_terminal", False):
            raise RuntimeError("sampler is terminal after a failed DCP mutation")
        if (self._parameter_snapshot is None or self._config_snapshot is None
                or parameter_object_snapshot(self.model) != self._parameter_snapshot
                or model_config_sha256(self.model) != self._config_snapshot
                or getattr(self.model, "_yuformer_sampler_compute_profile", None)
                   != self._compute_profile_snapshot
                or getattr(self.model, "_yuformer_sampler_compute_view_max_bytes", None)
                   != self._compute_view_cap_snapshot):
            raise RuntimeError("installed model parameters/config changed after ACK")

    def activate_after_install(self, head: PolicyHead, *, worker_binding: WorkerBinding,
                               observed_weight_sha256: str) -> InstallAck:
        if not self._state_lock.acquire(blocking=False):
            raise RuntimeError("cannot activate while sampler work is active")
        try:
            return self._activate_after_install_locked(
                head, worker_binding=worker_binding,
                observed_weight_sha256=observed_weight_sha256,
            )
        finally:
            self._state_lock.release()

    def _activate_after_install_locked(self, head: PolicyHead, *, worker_binding: WorkerBinding,
                                       observed_weight_sha256: str) -> InstallAck:
        """Bind externally installed weights and snapshot local objects/config.

        This function does not calculate a full model SHA. The exact active
        model hash, sharded DCP loading, all-worker ACK barrier, and physical
        weight transport remain external integration gates.
        """
        if self._busy:
            raise RuntimeError("cannot activate a head while a group is sampling")
        if (not isinstance(head, PolicyHead) or not isinstance(worker_binding, WorkerBinding)
                or worker_binding.worker_id != self.binding.worker_id
                or worker_binding.worker_incarnation != self.binding.worker_incarnation
                or head.model_config_sha256 != model_config_sha256(self.model)
                or head.sampler_contract_sha256 != SAMPLER_CONTRACT_SHA256
                or observed_weight_sha256 != head.actor_weight_sha256):
            raise ValueError("head, actual model config, worker binding, or observed SHA mismatch")
        if getattr(self.model, "_yuformer_sampler_install_terminal", False):
            raise RuntimeError("terminal sampler requires a newly staged model")
        previous = self.head
        if previous is not None and head == previous and worker_binding == self.binding:
            self._assert_model_snapshot()
            return InstallAck(head.digest, worker_binding, observed_weight_sha256)
        if worker_binding.sync_epoch <= self.binding.sync_epoch:
            raise ValueError("worker sync epoch must increase for a changed install")
        if previous is not None:
            same_trainer = head.trainer_incarnation == previous.trainer_incarnation
            if head.run_id != previous.run_id:
                raise ValueError("run changes require a new sampler/worker instance")
            if same_trainer:
                if head.journal_epoch < previous.journal_epoch:
                    raise ValueError("journal epoch cannot move backwards")
                if (head.journal_epoch == previous.journal_epoch
                        and head.policy_revision < previous.policy_revision):
                    raise ValueError("policy revision cannot move backwards within an epoch")
                if (head.journal_epoch == previous.journal_epoch
                        and head.policy_revision == previous.policy_revision
                        and head != previous):
                    raise ValueError("same journal epoch/revision cannot name another head")
            elif head.journal_epoch <= previous.journal_epoch:
                raise ValueError("journal epoch must increase across trainer incarnations")

        # Capture the explicit compute profile only after external installation.
        profile = getattr(self.model, "_yuformer_sampler_compute_profile", None)
        cap = getattr(self.model, "_yuformer_sampler_compute_view_max_bytes", None)
        if profile is not None:
            if (profile != BF16_GPU_CACHED_VIEW_V1 or type(cap) is not int
                    or not 1 <= cap <= MAX_BF16_GPU_CACHED_VIEW_BYTES):
                raise ValueError("unsupported or unbounded cached compute profile")
            parameters = list(self.model.parameters())
            if not parameters or any(p.dtype != torch.float32 for p in parameters):
                raise ValueError("BF16 cached compute profile requires FP32 master parameters")
        elif cap is not None:
            raise ValueError("compute-view cap set without an explicit profile")
        self._compute_profile_snapshot = profile
        self._compute_view_cap_snapshot = cap
        # Record actual local parameter object/storage/version and config
        # *after* external installation. Later local drift is rejected.
        self._parameter_snapshot = parameter_object_snapshot(self.model)
        self._config_snapshot = model_config_sha256(self.model)
        self.head = head
        self.binding = worker_binding
        return InstallAck(head.digest, worker_binding, observed_weight_sha256)

    def _preflight(self, *, prompt_ids: torch.Tensor, group_size: int,
                   max_new_tokens: int, eos_token_id: int,
                   prefill_chunk_size: int) -> tuple[torch.Tensor, int, int]:
        if self.head is None:
            raise ValueError("sampler has no acknowledged policy head")
        if self._busy:
            raise RuntimeError("one sampler instance admits only one group at a time")
        if (type(group_size) is not int or group_size < 2
                or group_size > self.limits.max_group_size
                or type(max_new_tokens) is not int or max_new_tokens < 1
                or max_new_tokens > self.limits.max_new_tokens
                or type(eos_token_id) is not int
                or type(prefill_chunk_size) is not int or prefill_chunk_size < 1):
            raise ValueError("group or generation request exceeds explicit limits")
        if not isinstance(prompt_ids, torch.Tensor) or prompt_ids.dtype != torch.int64:
            raise TypeError("prompt_ids must be an int64 tensor")
        if prompt_ids.ndim == 2:
            if prompt_ids.shape[0] != 1:
                raise ValueError("only one shared prompt per group is supported")
            prompt_ids = prompt_ids[0]
        if prompt_ids.ndim != 1 or prompt_ids.numel() < 1:
            raise ValueError("one nonempty prompt token sequence is required")
        prompt_tokens = prompt_ids.numel()
        config = self.model.config
        if prompt_tokens > self.limits.max_prompt_tokens:
            raise ValueError("prompt exceeds explicit token limit")
        if not 0 <= eos_token_id < config.vocab_size:
            raise ValueError("EOS token outside model vocabulary")
        if prompt_tokens + max_new_tokens > config.max_seq_len:
            raise ValueError("prompt plus generation cap exceeds model context")
        action_reservation = group_size * max_new_tokens
        if action_reservation > self.limits.max_group_action_tokens:
            raise ValueError("group action-token reservation exceeds explicit limit")
        kv_bytes = estimate_kv_bytes(
            self.model,
            batch_size=group_size,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            prefill_chunk_size=prefill_chunk_size,
        )
        if kv_bytes > self.limits.max_estimated_kv_bytes:
            raise ValueError("nominal estimated K/V reservation exceeds explicit byte limit")
        output_bytes = group_size * max_new_tokens * (8 + 4 + 1) + group_size * 8
        if output_bytes > self.limits.max_output_buffer_bytes:
            raise ValueError("device output buffers exceed explicit byte limit")
        self._assert_model_snapshot()
        return prompt_ids, prompt_tokens, kv_bytes

    def generate_group(
        self,
        *,
        task_id: str,
        prompt_id: str,
        sampling_seed: int,
        prompt_ids: torch.Tensor,
        group_size: int,
        max_new_tokens: int,
        eos_token_id: int,
        expected_head_sha256: str,
        prefill_chunk_size: int = 128,
        cancel_event: threading.Event | None = None,
    ) -> SampledGroup:
        if not self._state_lock.acquire(blocking=False):
            raise RuntimeError("one sampler instance admits only one group at a time")
        try:
            return self._generate_group_locked(
                task_id=task_id,
                prompt_id=prompt_id,
                sampling_seed=sampling_seed,
                prompt_ids=prompt_ids,
                group_size=group_size,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                expected_head_sha256=expected_head_sha256,
                prefill_chunk_size=prefill_chunk_size,
                cancel_event=cancel_event,
            )
        finally:
            self._state_lock.release()

    @torch.inference_mode()
    def _generate_group_locked(
        self,
        *,
        task_id: str,
        prompt_id: str,
        sampling_seed: int,
        prompt_ids: torch.Tensor,
        group_size: int,
        max_new_tokens: int,
        eos_token_id: int,
        expected_head_sha256: str,
        prefill_chunk_size: int = 128,
        cancel_event: threading.Event | None = None,
    ) -> SampledGroup:
        if (type(task_id) is not str or not task_id or len(task_id.encode()) > 256
                or type(prompt_id) is not str or not prompt_id or len(prompt_id.encode()) > 256):
            raise ValueError("task and prompt identities are required")
        if type(sampling_seed) is not int or not 0 <= sampling_seed < 2**63:
            raise ValueError("explicit immutable task sampling seed required")
        if self.head is None or expected_head_sha256 != self.head.digest:
            raise ValueError("task head differs from active canonical policy head")
        if cancel_event is not None and not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event")
        if cancel_event is not None and cancel_event.is_set():
            raise SamplerCancelled("sampler lease was lost before prefill")
        prompt_ids, prompt_tokens, kv_bytes = self._preflight(
            prompt_ids=prompt_ids,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            prefill_chunk_size=prefill_chunk_size,
        )

        self._busy = True
        try:
            # Recheck immediately before the first model/cache allocation.
            self._assert_model_snapshot()
            if prompt_ids.device != self.device:
                prompt_ids = prompt_ids.to(self.device)
            vocab_size = self.model.config.vocab_size
            if bool(((prompt_ids < 0) | (prompt_ids >= vocab_size)).any()):
                raise ValueError("prompt token outside model vocabulary")

            # Per-task generator gives same task/head/prompt/contract/seed the
            # same CPU fixture sequence on retry. CUDA exact determinism remains
            # kernel/backend qualification, not assumed by this code.
            generator = torch.Generator(device=self.device).manual_seed(sampling_seed)
            policy = CachedYuFormerPolicy(
                self.model, policy_version=self.head.policy_revision,
                compute_profile=self._compute_profile_snapshot,
                compute_view_max_bytes=self._compute_view_cap_snapshot,
            )
            batch_prompt = prompt_ids.unsqueeze(0).expand(group_size, -1).contiguous()
            logits, cache = policy.prefill(
                batch_prompt,
                chunk_size=prefill_chunk_size,
                max_tokens=prompt_tokens + max_new_tokens,
            )
            token_buffer = torch.zeros(
                (group_size, max_new_tokens), dtype=torch.int64, device=self.device
            )
            logprob_buffer = torch.zeros(
                (group_size, max_new_tokens), dtype=torch.float32, device=self.device
            )
            action_mask = torch.zeros(
                (group_size, max_new_tokens), dtype=torch.bool, device=self.device
            )
            lengths = torch.zeros(group_size, dtype=torch.int64, device=self.device)
            active = torch.ones(group_size, dtype=torch.bool, device=self.device)

            for step in range(max_new_tokens):
                if cancel_event is not None and cancel_event.is_set():
                    raise SamplerCancelled("sampler lease was lost; incomplete group discarded")
                logprobs = logits.log_softmax(dim=-1)
                # Explicit baseline safety check: one host decision per step.
                if not bool(torch.isfinite(logprobs).all()):
                    raise ValueError("nonfinite rollout distribution")
                sampled = torch.multinomial(
                    logprobs.exp(), 1, generator=generator
                ).squeeze(-1)
                # Cancellation arriving during sampling discards this group.
                if cancel_event is not None and cancel_event.is_set():
                    raise SamplerCancelled("sampler lease was lost during decode; group discarded")
                selected = logprobs.gather(1, sampled[:, None]).squeeze(1)
                was_active = active
                token_buffer[:, step].copy_(torch.where(was_active, sampled, 0))
                logprob_buffer[:, step].copy_(torch.where(was_active, selected, 0.0))
                action_mask[:, step].copy_(was_active)
                lengths.add_(was_active.to(torch.int64))
                active = was_active & sampled.ne(eos_token_id)
                # Exact early-stop and whole-batch RNG behavior are retained.
                if step + 1 == max_new_tokens or not bool(active.any()):
                    break
                logits = policy.forward_chunk(sampled[:, None], cache)
                if cancel_event is not None and cancel_event.is_set():
                    raise SamplerCancelled("sampler lease was lost; incomplete group discarded")

            # Catch mutation on the last decode step as well as between calls.
            self._assert_model_snapshot()
            cpu_tokens = token_buffer.to(device="cpu")
            cpu_logprobs = logprob_buffer.to(device="cpu")
            cpu_mask = action_mask.to(device="cpu")
            cpu_lengths = lengths.to(device="cpu")
            members = []
            for row in range(group_size):
                length = int(cpu_lengths[row])
                ids = tuple(int(x) for x in cpu_tokens[row, :length].tolist())
                scores = tuple(float(x) for x in cpu_logprobs[row, :length].tolist())
                mask = tuple(bool(x) for x in cpu_mask[row, :length].tolist())
                terminated = bool(ids and ids[-1] == eos_token_id)
                truncated = not terminated and length == max_new_tokens
                members.append(SampledMember(
                    member_index=row,
                    response_ids=ids,
                    behavior_logprobs=scores,
                    action_mask=mask,
                    terminated=terminated,
                    truncated=truncated,
                ))
            self._assert_model_snapshot()
            # Final cancellation linearization point before local group return.
            if cancel_event is not None and cancel_event.is_set():
                raise SamplerCancelled("sampler lease was lost before group return")
            return SampledGroup(
                task_id=task_id,
                prompt_id=prompt_id,
                sampling_seed=sampling_seed,
                policy_head=self.head,
                policy_head_sha256=self.head.digest,
                sampler_contract_sha256=self.head.sampler_contract_sha256,
                prompt_token_count=prompt_tokens,
                max_new_tokens=max_new_tokens,
                estimated_kv_bytes=kv_bytes,
                members=tuple(members),
            )
        finally:
            self._busy = False


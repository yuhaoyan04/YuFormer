"""Fail-fast distributed action-token update core candidate (isolated /opt)."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Callable, ContextManager, Mapping, Sequence

import torch
import torch.distributed as dist
from torch import Tensor

from yuformer_rl_ext.actor_input_validation import validate_actor_inputs
from yuformer_rl_ext.actor import global_token_denominator, policy_loss_sum


@dataclass(frozen=True)
class ActionMicrobatch:
    actor_inputs: Mapping[str, Tensor]
    behavior_logp: Tensor
    advantages: Tensor
    reference_logp: Tensor | None = None


SyncContextFactory = Callable[[torch.nn.Module, bool], ContextManager[Any]]
ContextFactory = Callable[[], ContextManager[Any]]
ClipGradFn = Callable[[Any, float], Tensor | float]
_REQUIRED_INPUTS = {"input_ids", "next_token_ids", "response_mask", "attention_mask"}
_OBJECTIVE_KEYS = {"clip_low", "clip_high", "kl_beta", "reduction"}


def _collective_min(value: bool, *, device: torch.device, process_group: Any) -> bool:
    """Every rank reaches this before any rank raises a local preflight error."""
    flag = torch.tensor([int(value)], dtype=torch.int32, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=process_group)
    return bool(flag.item())


def _collective_contract_equal(payload: bytes, *, device: torch.device,
                               process_group: Any) -> bool:
    """Compare SHA-256 as fixed int32 words using the update's DP group."""
    words = [int.from_bytes(hashlib.sha256(payload).digest()[i:i + 4], "big")
             for i in range(0, 32, 4)]
    local = torch.tensor(words, dtype=torch.int64, device=device)
    if dist.is_available() and dist.is_initialized():
        low, high = local.clone(), local.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN, group=process_group)
        dist.all_reduce(high, op=dist.ReduceOp.MAX, group=process_group)
        return bool(torch.equal(low, high))
    return True


def _canonical_contract(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _tensor_descriptor(value: Tensor) -> dict[str, Any]:
    return {"shape": list(value.shape), "dtype": str(value.dtype)}


def _validate_objective(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(kwargs, Mapping) or set(kwargs) - _OBJECTIVE_KEYS:
        raise ValueError("objective options contain unsupported fields")
    options = dict(kwargs)
    if options.get("reduction", "token_mean") != "token_mean":
        raise ValueError("distributed update requires token_mean objective")
    low, high, beta = (options.get("clip_low", .2), options.get("clip_high", .28),
                       options.get("kl_beta", 0.))
    numeric = (low, high, beta)
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) for v in numeric):
        raise ValueError("objective clipping/KL options must be finite numbers")
    if not (0 < low < 1 and high > 0 and beta >= 0):
        raise ValueError("objective clipping/KL options are outside supported bounds")
    options.update(clip_low=float(low), clip_high=float(high), kl_beta=float(beta),
                   reduction="token_mean")
    return options


def _validate_microbatch(batch: ActionMicrobatch, *, device: torch.device,
                         vocab_size: int, objective: Mapping[str, Any]) -> Tensor:
    if not isinstance(batch, ActionMicrobatch) or not isinstance(batch.actor_inputs, Mapping):
        raise ValueError("microbatch must be an ActionMicrobatch with actor input mapping")
    if set(batch.actor_inputs) != _REQUIRED_INPUTS:
        raise ValueError("microbatch must provide exactly the native actor inputs")
    validate_actor_inputs(**batch.actor_inputs, vocab_size=vocab_size, device=device)
    mask = batch.actor_inputs["response_mask"]
    shape = mask.shape
    for name, value in (("behavior_logp", batch.behavior_logp),
                        ("advantages", batch.advantages)):
        if not isinstance(value, Tensor) or not value.is_floating_point() or value.device != device:
            raise ValueError(f"{name} must be a floating tensor on the actor device")
    if batch.behavior_logp.shape != shape or batch.advantages.shape != (shape[0],):
        raise ValueError("behavior log probabilities/advantages do not align")
    if not bool(torch.isfinite(batch.advantages).all()):
        raise ValueError("advantages must be finite")
    if bool(mask.any()):
        valid_behavior = batch.behavior_logp[mask]
        if not bool(torch.isfinite(valid_behavior).all()):
            raise ValueError("behavior log probabilities must be finite on action tokens")
        if bool((valid_behavior > 0).any()):
            raise ValueError("discrete-token behavior log probabilities cannot be positive")
    if batch.reference_logp is not None:
        ref = batch.reference_logp
        if (not isinstance(ref, Tensor) or not ref.is_floating_point()
                or ref.shape != shape or ref.device != device):
            raise ValueError("reference log probabilities must be aligned floating values")
        if bool(mask.any()):
            valid_reference = ref[mask]
            if not bool(torch.isfinite(valid_reference).all()):
                raise ValueError("reference log probabilities must be finite on action tokens")
            if bool((valid_reference > 0).any()):
                raise ValueError("discrete-token reference log probabilities cannot be positive")
    if objective["kl_beta"] > 0 and batch.reference_logp is None:
        raise ValueError("positive KL coefficient requires reference log probabilities")
    return mask.sum(dtype=torch.int64)


def _local_contract(microbatches: Sequence[ActionMicrobatch], *, expected_microbatches: int,
                    gradient_reduction: str, max_grad_norm: float, vocab_size: int,
                    objective: Mapping[str, Any], contract_metadata: Mapping[str, Any],
                    optimizer_contract: str, scheduler_contract: str,
                    sync_contract: str, clip_contract: str, phase_hook_present: bool,
                    device: torch.device) -> bytes:
    if type(expected_microbatches) is not int or expected_microbatches < 1:
        raise ValueError("expected_microbatches must be a positive integer")
    if gradient_reduction not in {"mean", "sum"}:
        raise ValueError("gradient_reduction must be mean or sum")
    if (isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float))
            or not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("max_grad_norm must be a positive finite number")
    if not isinstance(microbatches, Sequence) or len(microbatches) != expected_microbatches:
        raise ValueError("microbatches must be the complete declared accumulation window")
    if type(vocab_size) is not int or vocab_size < 1:
        raise ValueError("vocab_size must be a positive integer")
    if not isinstance(contract_metadata, Mapping):
        raise ValueError("contract_metadata must be a canonical mapping")
    for name, value in (("optimizer_contract", optimizer_contract),
                        ("scheduler_contract", scheduler_contract),
                        ("sync_contract", sync_contract), ("clip_contract", clip_contract)):
        if not isinstance(value, str) or not value or len(value.encode("utf-8")) > 256:
            raise ValueError(f"{name} must be a nonempty identifier of at most 256 bytes")
    options = _validate_objective(objective)
    descriptors = []
    for batch in microbatches:
        _validate_microbatch(batch, device=device, vocab_size=vocab_size, objective=options)
        descriptors.append({
            "actor_inputs": {key: _tensor_descriptor(batch.actor_inputs[key])
                             for key in sorted(_REQUIRED_INPUTS)},
            "behavior_logp": _tensor_descriptor(batch.behavior_logp),
            "advantages": _tensor_descriptor(batch.advantages),
            "reference_logp": (None if batch.reference_logp is None
                               else _tensor_descriptor(batch.reference_logp)),
        })
    return _canonical_contract({
        "protocol": "native-action-update-v2",
        "microbatches": descriptors,
        "expected_microbatches": expected_microbatches,
        "gradient_reduction": gradient_reduction,
        "max_grad_norm": float(max_grad_norm),
        "vocab_size": vocab_size,
        "objective": options,
        "contract_metadata": dict(contract_metadata),
        "optimizer_contract": optimizer_contract,
        "scheduler_contract": scheduler_contract,
        "sync_contract": sync_contract,
        "clip_contract": clip_contract,
        "phase_hook_present": phase_hook_present,
        "device_type": device.type,
    })


def _distributed_action_update(
    actor: torch.nn.Module,
    optimizer: Any,
    scheduler_step: Callable[[], Any],
    microbatches: Sequence[ActionMicrobatch],
    *,
    expected_microbatches: int,
    gradient_reduction: str,
    vocab_size: int,
    clip_grad_fn: ClipGradFn,
    max_grad_norm: float,
    objective_kwargs: Mapping[str, Any] | None = None,
    contract_metadata: Mapping[str, Any],
    optimizer_contract: str,
    scheduler_contract: str,
    sync_contract: str,
    clip_contract: str,
    sync_context: SyncContextFactory | None = None,
    compute_context: ContextFactory | None = None,
    process_group: Any = None,
    phase_hook: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Run one agreed fixed-window update; never advances policy version.

    Model construction/device discovery failures are launcher-abort cases.
    All input/objective/update-contract failures after device discovery are
    negotiated across the data-parallel group before any model forward. A
    local model exception *inside* distributed model collectives still requires
    supervisor process-group abort. Objective exceptions/nonfinite loss after
    a completed forward are negotiated before any rank enters backward.
    """
    # A missing parameter or invalid device cannot safely enter a device
    # collective; the caller's distributed launcher must abort all ranks.
    try:
        parameter = next(iter(actor.parameters()))
        device = parameter.device
        if device.type == "meta":
            raise ValueError("meta actor parameters cannot be updated")
    except (StopIteration, AttributeError, RuntimeError) as exc:
        raise RuntimeError("actor construction/device failure requires launcher abort") from exc

    objective_input = {} if objective_kwargs is None else objective_kwargs
    local_error: Exception | None = None
    payload = b""
    options: dict[str, Any] = {}
    try:
        options = _validate_objective(objective_input)
        payload = _local_contract(
            microbatches, expected_microbatches=expected_microbatches,
            gradient_reduction=gradient_reduction, max_grad_norm=max_grad_norm,
            vocab_size=vocab_size, objective=options,
            contract_metadata=contract_metadata, optimizer_contract=optimizer_contract,
            scheduler_contract=scheduler_contract, sync_contract=sync_contract,
            clip_contract=clip_contract, phase_hook_present=phase_hook is not None, device=device)
        if not callable(clip_grad_fn) or not callable(scheduler_step):
            raise ValueError("clip and scheduler hooks must be callable")
    except Exception as exc:
        local_error = exc
    all_valid = _collective_min(local_error is None, device=device, process_group=process_group)
    if not all_valid:
        detail = f"; local preflight: {local_error}" if local_error is not None else ""
        raise ValueError("distributed update preflight rejected on at least one rank" + detail) from local_error
    if not _collective_contract_equal(payload, device=device, process_group=process_group):
        raise ValueError("canonical distributed update contract SHA differs across ranks")

    counts = [batch.actor_inputs["response_mask"].sum(dtype=torch.int64)
              for batch in microbatches]
    local_tokens = torch.stack(counts).sum(dtype=torch.int64)
    divisor, global_tokens = global_token_denominator(
        local_tokens, gradient_reduction=gradient_reduction, process_group=process_group)
    if global_tokens == 0:
        if phase_hook is not None:
            phase_hook("GLOBAL_ZERO_SKIPPED")
        return {"status": "SKIPPED_GLOBAL_ZERO_ACTIONS", "global_action_tokens": 0,
                "optimizer_stepped": False, "scheduler_stepped": False,
                "policy_version_advanced": False}
    if not math.isfinite(divisor) or divisor <= 0:
        # This should be impossible after the agreed count/reduction contract.
        raise RuntimeError("positive global action count has invalid denominator")

    sync_context = sync_context or (lambda _actor, _is_final: nullcontext())
    compute_context = compute_context or nullcontext
    if phase_hook is not None:
        phase_hook("BEFORE_ZERO_GRAD")
    optimizer.zero_grad(set_to_none=True)
    local_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    for index, batch in enumerate(microbatches):
        is_final = index == len(microbatches) - 1
        with sync_context(actor, is_final):
            with compute_context():
                # Any failure inside this forward may be an FSDP collective
                # failure; only the external supervisor can safely abort it.
                new_logp = actor(**batch.actor_inputs)
                local_loss: Tensor | None = None
                objective_error: Exception | None = None
                try:
                    local_loss, _metrics = policy_loss_sum(
                        new_logp, batch.behavior_logp, batch.advantages,
                        batch.actor_inputs["response_mask"],
                        reference_logp=batch.reference_logp, **options)
                    if (not isinstance(local_loss, Tensor) or local_loss.ndim != 0
                            or not bool(torch.isfinite(local_loss.detach()))):
                        raise ValueError("native objective must return a finite scalar token sum")
                except Exception as exc:
                    objective_error = exc
                objective_ok = _collective_min(
                    objective_error is None, device=device, process_group=process_group)
                if not objective_ok:
                    detail = f"; local objective: {objective_error}" if objective_error else ""
                    raise ValueError("distributed objective rejected before backward" + detail) from objective_error
            if phase_hook is not None:
                phase_hook(f"BEFORE_BACKWARD_{index}")
            assert local_loss is not None
            (local_loss / divisor).backward()
            local_loss_sum += local_loss.detach().to(torch.float64)
            if phase_hook is not None:
                phase_hook(f"AFTER_BACKWARD_{index}")

    if phase_hook is not None:
        phase_hook("BEFORE_GRAD_CLIP")
    grad_norm = clip_grad_fn(actor.parameters(), max_grad_norm)
    grad_norm_value = float(grad_norm.detach()) if isinstance(grad_norm, Tensor) else float(grad_norm)
    if not math.isfinite(grad_norm_value):
        raise ValueError("gradient clipping returned a nonfinite norm")
    if phase_hook is not None:
        phase_hook("AFTER_GRAD_CLIP")
    hook_error: Exception | None = None
    if phase_hook is not None:
        try:
            phase_hook("BEFORE_OPTIMIZER_STEP")
        except Exception as exc:
            hook_error = exc
    hook_ready = _collective_min(hook_error is None, device=device, process_group=process_group)
    if not hook_ready:
        detail = f"; local pre-optimizer hook: {hook_error}" if hook_error is not None else ""
        raise RuntimeError("distributed pre-optimizer hook rejected on at least one rank" + detail) from hook_error

    # Optimizer/scheduler operations are rank-local calls. Fence each mutable
    # boundary so one rank cannot throw while peers return UPDATED and enter
    # the Trainer's later metric collectives. A failed step may have mutated a
    # subset of rank-local state, so every rank must discard this Trainer.
    optimizer_error: Exception | None = None
    try:
        optimizer.step()
    except Exception as exc:
        optimizer_error = exc
    optimizer_ready = _collective_min(
        optimizer_error is None, device=device, process_group=process_group)
    if not optimizer_ready:
        detail = f"; local optimizer step: {optimizer_error}" if optimizer_error else ""
        raise RuntimeError(
            "distributed optimizer step failed; discard the partially updated Trainer" + detail
        ) from optimizer_error

    post_optimizer_hook_error: Exception | None = None
    if phase_hook is not None:
        try:
            phase_hook("AFTER_OPTIMIZER_STEP")
            phase_hook("BEFORE_SCHEDULER_STEP")
        except Exception as exc:
            post_optimizer_hook_error = exc
    hook_ready = _collective_min(
        post_optimizer_hook_error is None, device=device, process_group=process_group)
    if not hook_ready:
        detail = f"; local post-optimizer hook: {post_optimizer_hook_error}" if post_optimizer_hook_error else ""
        raise RuntimeError(
            "distributed post-optimizer hook failed; discard the partially updated Trainer" + detail
        ) from post_optimizer_hook_error

    scheduler_error: Exception | None = None
    try:
        scheduler_step()
    except Exception as exc:
        scheduler_error = exc
    scheduler_ready = _collective_min(
        scheduler_error is None, device=device, process_group=process_group)
    if not scheduler_ready:
        detail = f"; local scheduler step: {scheduler_error}" if scheduler_error else ""
        raise RuntimeError(
            "distributed scheduler step failed; discard the partially updated Trainer" + detail
        ) from scheduler_error

    post_scheduler_hook_error: Exception | None = None
    if phase_hook is not None:
        try:
            phase_hook("AFTER_SCHEDULER_STEP")
        except Exception as exc:
            post_scheduler_hook_error = exc
    hook_ready = _collective_min(
        post_scheduler_hook_error is None, device=device, process_group=process_group)
    if not hook_ready:
        detail = f"; local post-scheduler hook: {post_scheduler_hook_error}" if post_scheduler_hook_error else ""
        raise RuntimeError(
            "distributed post-scheduler hook failed; discard the partially updated Trainer" + detail
        ) from post_scheduler_hook_error
    return {"status": "UPDATED", "global_action_tokens": global_tokens,
            "local_action_tokens": local_tokens.detach(),
            "local_loss_token_sum": local_loss_sum.detach(),
            "preclip_grad_norm": grad_norm_value, "optimizer_stepped": True,
            "scheduler_stepped": True, "policy_version_advanced": False}

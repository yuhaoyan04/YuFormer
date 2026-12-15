"""Source-pinned rank-zero online sampler adapter for tiny replicated DP8.

This candidate uses the loader's existing legacy-callback coordinator path, but
one typed Schema4SamplerPool instance exists only in trainer rank zero. It
requires the companion `schema4-sampler-process-pool-replica8-v1` pool variant
from POOL_VARIANT_PATCH.diff. The pool's topology field truthfully records the
Trainer's DP8; worker processes remain independent CPU tiny-model samplers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading

_LOCK = threading.Lock()
_POOL = None
_POOL_RUN_ROOT = None
_LOCAL_TRAINER = None
_RUN_SHA = None
_INSTALL_EVENTS = []
_CANDIDATE_EVENTS = []
_GRPO_EVENTS = []
_CANDIDATE_SEQUENCE = 0

WORKER_ID = "rl-online-diagnostic-worker"
WORKER_MODULE = "yuformer_rl_ext.rl_online_gpu_rankzero_callbacks"
PROMPT = (1, 2)
_SAMPLER_MODEL_CONFIG = None
_SAMPLER_MODEL_SHA256 = None
WORKER_FACTORIES = {
    "journal_factory": "worker_journal_factory",
    "model_factory": "worker_model_factory",
    "prompt_resolver": "prompt_resolver",
    "reward_function": "reward_function",
}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def configure_sampler_model(model_config, expected_sha256):
    """Bind worker model construction to the same parsed learner config."""
    from types import SimpleNamespace
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig
    from yuformer_rl.tensor_cached_sampler import model_config_sha256
    global _SAMPLER_MODEL_CONFIG, _SAMPLER_MODEL_SHA256
    model_config = dict(model_config)
    # sampler.model_config_sha256 hashes model.config.to_dict(), not a raw
    # mapping and not the YAML byte identity stored in RLSourceAttestation.
    semantic_config = ModelConfig(**model_config)
    observed = model_config_sha256(SimpleNamespace(config=semantic_config))
    if observed != expected_sha256:
        raise ValueError("sampler model config differs from source attestation")
    if _SAMPLER_MODEL_CONFIG is not None and (
            _SAMPLER_MODEL_CONFIG != model_config or _SAMPLER_MODEL_SHA256 != observed):
        raise RuntimeError("one worker process cannot change its attested model config")
    _SAMPLER_MODEL_CONFIG = model_config
    _SAMPLER_MODEL_SHA256 = observed
    return observed


def _sampler_model_config():
    if _SAMPLER_MODEL_CONFIG is None or _SAMPLER_MODEL_SHA256 is None:
        raise RuntimeError("attested sampler model config was not installed")
    return dict(_SAMPLER_MODEL_CONFIG)


def _module_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def worker_journal_factory(config):
    from yuformer_rl.durable_rollouts import DispatchLimits, Limits, RolloutJournal
    payload = dict(config)
    directory = payload.pop("directory")
    payload["limits"] = Limits(**payload["limits"])
    payload["dispatch_limits"] = DispatchLimits(**payload["dispatch_limits"])
    payload["workers"] = tuple(payload["workers"])
    payload["coordinator"] = False
    return RolloutJournal(directory, **payload)


def worker_model_factory(config):
    from yuformer_model.config import ModelConfig
    from yuformer_model.model import YuFormerModel
    return YuFormerModel(ModelConfig(**config)).eval()


def prompt_resolver(prompt_id):
    if type(prompt_id) is not str or not prompt_id.startswith("tiny-prompt-"):
        raise ValueError("unrecognized synthetic diagnostic prompt identity")
    return PROMPT


def reward_function(task_spec, response_ids, terminated):
    # NativeRolloutWorker supplies the entire leased task spec, not prompt_id.
    prompt_id = task_spec.get("prompt_id") if hasattr(task_spec, "get") else None
    if (type(prompt_id) is not str or not prompt_id.startswith("tiny-prompt-")
            or not isinstance(response_ids, (tuple, list)) or not response_ids
            or any(type(x) is not int or not 0 <= x < 64 for x in response_ids)
            or type(terminated) is not bool):
        raise ValueError("invalid synthetic diagnostic task/response contract")
    return float(response_ids[0] & 1)


def prompt_provider(**_kwargs):
    return {"prompt_tokens": PROMPT, "license": "fixture-only-no-dataset"}


def diagnostic_verifier(*, response_ids):
    if not response_ids:
        raise ValueError("synthetic diagnostic verifier requires a sampled response")
    return {"status": "SYNTHETIC_DIAGNOSTIC", "correct": bool(int(response_ids[0]) & 1),
            "reward_truth": False}


def _runtime_rank(trainer, expected_rank=None):
    import torch.distributed as dist
    p = trainer.config.parallelism
    if (p.data_parallel_replicate_degree != 8 or p.data_parallel_shard_degree != 1
            or p.tensor_parallel_degree != 1 or p.context_parallel_degree != 1
            or p.pipeline_parallel_degree != 1 or p.expert_parallel_degree != 1
            or p.spmd_backend != "partial_dtensor"):
        raise ValueError("sampler callback refuses a non-replica8/shard1 typed Trainer")
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() != 8:
        raise ValueError("sampler callback requires the actual initialized eight-rank Trainer group")
    rank = dist.get_rank()
    if expected_rank is not None and rank != expected_rank:
        raise ValueError("callback rank differs from the initialized Trainer group")
    return rank


def _seed_identity(trainer):
    parent = json.loads(trainer.config.checkpoint.expected_parent_weight_sha256_by_rank_json)
    return _sha({"schema": "independent-diagnostic-parent-binding-v1",
                 "origin": trainer.config.run_origin_identity_sha256,
                 "parents": parent})


def _worker_journal_config(trainer):
    from yuformer_rl.durable_rollouts import DispatchLimits, Limits, digest
    from yuformer_rl.objectives import GROUPED_ADVANTAGES_FILTER_CONTRACT
    from yuformer_rl.tensor_cached_sampler import SAMPLER_CONTRACT_SHA256, model_config_sha256
    from yuformer_rl.online_training import reward_callable_identity

    model_config = _sampler_model_config()
    from types import SimpleNamespace
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig
    model_sha = model_config_sha256(SimpleNamespace(config=ModelConfig(**model_config)))
    if model_sha != _SAMPLER_MODEL_SHA256:
        raise RuntimeError("sampler model config changed after attestation")
    reward_sha = reward_callable_identity(reward_function)
    if not reward_sha:
        raise ValueError("source-pinned synthetic reward has no stable identity")
    checkpoint = trainer.config.checkpoint
    run_root = Path(checkpoint.folder).resolve().parent
    dcp_sha = checkpoint.dcp_checkpoint_contract_sha256
    dispatch = DispatchLimits(
        groups_per_window=8, max_scored_per_window=64,
        max_replacements_per_window=56, max_action_tokens_per_window=256,
        max_scored_groups_total=128, max_replacements_total=112,
        max_action_tokens_total=512, max_windows_total=2,
        max_dispatch_events=512,
    )
    limits = Limits(
        group_size=2, max_response_tokens=2, vocab_size=64, eos_token_id=0,
        max_live_groups=16, max_live_tokens=256,
        max_live_payload_bytes=8 << 20, max_blob_bytes=8 << 20,
        max_total_tasks=128, max_attempts=3,
    )
    return {
        "directory": str(run_root / "online-rollouts"),
        "run_sha256": trainer.config.rl_identity,
        "checkpoint_contract_sha256": dcp_sha,
        "workers": [WORKER_ID], "base_version": 0,
        "base_weight_sha256": _seed_identity(trainer),
        "limits": {name: getattr(limits, name) for name in limits.__dataclass_fields__},
        "sampler_contract_sha256": SAMPLER_CONTRACT_SHA256,
        "model_config_sha256": model_sha,
        "trainer_incarnation": trainer.config.run_origin_identity_sha256,
        "reward_contract_sha256": reward_sha,
        "dispatch_contract_sha256": digest(GROUPED_ADVANTAGES_FILTER_CONTRACT),
        "dispatch_limits": {name: getattr(dispatch, name) for name in dispatch.__dataclass_fields__},
        "dcp_checkpoint_contract_sha256": dcp_sha,
        "window_source_identity": trainer.config.window_source_identity,
    }


def journal_factory(*, trainer, dp_rank, dp_world_size, **_kwargs):
    from yuformer_rl.durable_rollouts import DispatchLimits, Limits, RolloutJournal
    rank = _runtime_rank(trainer, expected_rank=dp_rank)
    if dp_world_size != 8:
        raise ValueError("schema-v4 journal factory refuses non-DP8 construction")
    global _LOCAL_TRAINER, _RUN_SHA
    _LOCAL_TRAINER = trainer
    _RUN_SHA = trainer.config.rl_identity
    cfg = _worker_journal_config(trainer)
    path = cfg.pop("directory")
    cfg["limits"] = Limits(**cfg["limits"])
    cfg["dispatch_limits"] = DispatchLimits(**cfg["dispatch_limits"])
    cfg["workers"] = tuple(cfg["workers"])
    cfg["coordinator"] = (rank == 0)
    return RolloutJournal(path, **cfg)


def resume_context_factory(*, trainer, dp_rank, dp_world_size, **kwargs):
    """Use the same identity-bound journal factory before and after DCP load."""
    return journal_factory(trainer=trainer, dp_rank=dp_rank,
                           dp_world_size=dp_world_size, **kwargs)


def _pool_config(trainer, journal):
    from yuformer_rl.schema4_sampler_pool import (
        Schema4SamplerPoolConfig, WorkerFactoryPin,
    )
    worker_journal = _worker_journal_config(trainer)
    model_config = _sampler_model_config()
    if worker_journal["directory"] != str(journal.directory):
        raise ValueError("trainer and worker must share the exact schema-v4 journal path")
    pins = {
        name: WorkerFactoryPin(
            selector=f"{WORKER_MODULE}:{attribute}",
            module_file_sha256=_module_sha256(),
        ) for name, attribute in WORKER_FACTORIES.items()
    }
    return Schema4SamplerPoolConfig(
        worker_ids=(WORKER_ID,),
        journal_factory=pins["journal_factory"],
        model_factory=pins["model_factory"],
        prompt_resolver=pins["prompt_resolver"],
        reward_function=pins["reward_function"],
        worker_journal_config_json=_canonical(worker_journal).decode("utf-8"),
        model_config_json=_canonical(model_config).decode("utf-8"),
        group_size=2, max_new_tokens=2, eos_token_id=0,
        sampler_max_group_size=2, sampler_max_prompt_tokens=8,
        sampler_max_new_tokens=2, sampler_max_group_action_tokens=8,
        sampler_max_estimated_kv_bytes=1 << 20,
        sampler_max_output_buffer_bytes=1 << 20,
        trainer_dp_world_size=8,
        trainer_topology_variant="replica8_shard1_v1",
        lease_seconds=120, rpc_timeout_seconds=120.0,
        child_start_timeout_seconds=120.0, child_stop_timeout_seconds=20.0,
        max_install_state_bytes=64 << 20,
    )


def worker_incarnation_provider(*, journal, trainer):
    import torch.distributed as dist
    from yuformer_rl.schema4_sampler_pool import build_schema4_sampler_pool
    global _POOL, _POOL_RUN_ROOT
    rank = _runtime_rank(trainer)
    if journal.owner != (rank == 0):
        raise ValueError("journal coordinator role differs from the actual trainer rank")
    error = None
    result = None
    if rank == 0:
        try:
            run_root = str(Path(trainer.config.checkpoint.folder).resolve().parent)
            if _POOL is None:
                _POOL = build_schema4_sampler_pool(
                    _canonical(_pool_config(trainer, journal).identity_dict()).decode("utf-8"))
                _POOL_RUN_ROOT = run_root
            elif _POOL_RUN_ROOT != run_root:
                raise RuntimeError("one process cannot own sampler pools for multiple runs")
            result = _POOL.worker_incarnations(journal=journal, trainer=trainer)
        except BaseException as exc:
            error = exc
    packet = [None if error is None else type(error).__name__]
    dist.broadcast_object_list(packet, src=0)
    if packet[0] is not None:
        raise RuntimeError("rank-zero sampler startup failed: " + packet[0]) from error
    # This barrier makes rank-zero registration visible before the other
    # non-owner journal handles read the exact worker incarnation roster.
    dist.barrier()
    if rank == 0:
        return dict(result)
    return {worker: journal.worker_binding(worker)["incarnation"]
            for worker in journal.config["workers"]}


def checkpoint_installer(*, transaction_id, generation_path, manifest,
                          checkpoint_manifest_sha256):
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size() != 8 or dist.get_rank() != 0:
        raise RuntimeError("only the actual DP8 coordinator rank may install sampler weights")
    if _POOL is None:
        raise RuntimeError("rank-zero sampler pool was not initialized before DCP install")
    acknowledgements = _POOL.install_checkpoint(
        transaction_id=transaction_id, generation_path=generation_path,
        manifest=manifest, checkpoint_manifest_sha256=checkpoint_manifest_sha256,
    )
    _INSTALL_EVENTS.append({
        "transaction_id": transaction_id,
        "generation_id": manifest["generation_id"],
        "step": manifest["trainer_step"],
        "manifest_sha256": checkpoint_manifest_sha256,
        "acknowledged_workers": sorted(acknowledgements),
    })
    return acknowledgements


def install_events():
    return tuple(dict(event) for event in _INSTALL_EVENTS)


def candidate_provider(*, window_id, update_index, journal_epoch,
        policy_head_sha256, replacement_required, replacement_ordinal,
        accepted_groups, remaining_groups, remaining_seconds):
    from yuformer_rl.durable_rollouts import digest
    global _CANDIDATE_SEQUENCE
    phase = "replacement" if replacement_required else "initial"
    sequence = _CANDIDATE_SEQUENCE
    _CANDIDATE_SEQUENCE += 1
    seed = 41000 + update_index * 1000 + (500 if replacement_required else 0) + replacement_ordinal + sequence * 17
    task_id = digest({"run": _RUN_SHA, "window": window_id, "epoch": journal_epoch,
        "head": policy_head_sha256, "update": update_index, "phase": phase,
        "ordinal": replacement_ordinal, "sequence": sequence,
        "accepted_groups": accepted_groups, "remaining_groups": remaining_groups,
        "seed": seed})
    _CANDIDATE_EVENTS.append({"update_index": update_index,
        "policy_head_sha256": policy_head_sha256, "task_id": task_id})
    prompt_id = f"tiny-prompt-{update_index}-{phase}-{replacement_ordinal}-{sequence}"
    return {
        "task_id": task_id, "prompt_id": prompt_id,
        "prompt_token_sha256": hashlib.sha256(_canonical(list(PROMPT))).hexdigest(),
        "seed": seed, "max_new_tokens": 2, "group_size": 2,
        "source_cursor_sha256": digest({"source": "online-diagnostic-v2",
            "update": update_index, "phase": phase, "ordinal": replacement_ordinal,
            "sequence": sequence, "accepted_groups": accepted_groups,
            "remaining_groups": remaining_groups}),
    }


def candidate_events():
    return tuple(dict(event) for event in _CANDIDATE_EVENTS)


def grouped_advantage_events():
    return tuple(dict(event) for event in _GRPO_EVENTS)


def _score_response(actor, response_ids):
    import torch
    from torch.distributed.fsdp import FSDPModule
    full = torch.tensor([[*PROMPT, *response_ids]], dtype=torch.long, device=next(actor.parameters()).device)
    inputs = {
        "input_ids": full[:, :-1], "next_token_ids": full[:, 1:].clone(),
        "response_mask": torch.tensor([[False] + [True] * len(response_ids)],
                                       dtype=torch.bool, device=full.device),
        "attention_mask": torch.ones_like(full[:, :-1], dtype=torch.bool),
    }
    was_training = actor.training
    actor.eval()
    try:
        with torch.no_grad():
            logp = actor(**inputs)
            if (not isinstance(logp, torch.Tensor)
                    or logp.shape != inputs["response_mask"].shape):
                raise RuntimeError("native YuFormer actor must return masked [batch,sequence] logp")
            selected = logp[inputs["response_mask"]]
            if selected.numel() != len(response_ids):
                raise RuntimeError("actor response logp count differs from generated response")
            return tuple(float(value) for value in selected.float().cpu().tolist())
    finally:
        for module in actor.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
        actor.train(was_training)


def window_builder(*, groups, dp_rank, dp_world_size,
        gradient_accumulation_steps, local_batch_size, seq_len, **_kwargs):
    import torch
    from yuformer_rl_ext.native_distributed_update import ActionMicrobatch
    if dp_world_size != 8 or gradient_accumulation_steps != 1 or len(groups) != 1:
        raise ValueError("each DP8 rank must receive exactly one complete response group")
    if seq_len != 3 or local_batch_size != 2:
        raise ValueError("tiny online fixture geometry changed")
    rows = list(groups[0])
    if len(rows) != 2:
        raise ValueError("each dispatch group must contain exactly two sampled responses")
    actor = _LOCAL_TRAINER.model_parts[0]
    device = _LOCAL_TRAINER.device
    if _LOCAL_TRAINER.config.action_objective.kl_beta != 0.0:
        raise RuntimeError("this diagnostic explicitly disables reference KL (kl_beta=0)")
    for row in rows:
        expected = _score_response(actor, row.response_ids)
        torch.testing.assert_close(torch.tensor(row.behavior_logprobs),
            torch.tensor(expected), rtol=2e-4, atol=2e-4)
    rewards = torch.tensor([float(row.reward) for row in rows], dtype=torch.float32, device=device)
    if (not bool(torch.isfinite(rewards).all())
            or torch.unique(rewards).numel() < 2):
        raise RuntimeError("synthetic rollout group has zero reward variance")
    advantages = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-6)
    if (not bool(torch.isfinite(advantages).all())
            or int(torch.count_nonzero(advantages).item()) != 2):
        raise RuntimeError("actual group-relative advantages are not finite and nonzero")
    _GRPO_EVENTS.append({
        "dp_rank": dp_rank,
        "rewards": tuple(float(value) for value in rewards.tolist()),
        "advantages": tuple(float(value) for value in advantages.tolist()),
        "reward_variance": float(rewards.var(unbiased=False).item()),
        "nonzero_advantage_count": int(torch.count_nonzero(advantages).item()),
    })
    width = seq_len
    input_ids=[]; next_ids=[]; response_masks=[]; attention_masks=[]; behavior=[]
    for row in rows:
        response=tuple(row.response_ids)
        full=[*PROMPT,*response]
        if not response or len(response) > width - 1 or len(row.behavior_logprobs) != len(response):
            raise RuntimeError("sampled response violates the fixed causal sequence contract")
        current=full[:-1]; target=full[1:]
        pad=width-len(current)
        input_ids.append(current+[0]*pad); next_ids.append(target+[0]*pad)
        response_masks.append([False]+[True]*len(response)+[False]*pad)
        attention_masks.append([True]*len(current)+[False]*pad)
        behavior.append([0.0,*row.behavior_logprobs]+[0.0]*pad)
    actor_inputs={
        "input_ids":torch.tensor(input_ids,dtype=torch.long,device=device),
        "next_token_ids":torch.tensor(next_ids,dtype=torch.long,device=device),
        "response_mask":torch.tensor(response_masks,dtype=torch.bool,device=device),
        "attention_mask":torch.tensor(attention_masks,dtype=torch.bool,device=device),
    }
    behavior_logp=torch.tensor(behavior,dtype=torch.float32,device=device)
    return (ActionMicrobatch(actor_inputs=actor_inputs,behavior_logp=behavior_logp,
        advantages=advantages,reference_logp=behavior_logp.clone()),)


def actor_weight_digest_factory(*, trainer):
    # All learner ranks call this in the same sorted FQN order. DTensor's
    # local shard is not the policy identity; use the public full-tensor API.
    # This adapter is intentionally tiny-only, with a separate full-state cap.
    import torch
    from torch.distributed.tensor import DTensor
    from yuformer_rl.schema4_sampler_worker import _prefixed_weight_digest
    values = trainer.model_parts[0].state_dict()
    if not values or any(not isinstance(v, torch.Tensor) for v in values.values()):
        raise TypeError("actor digest requires nonempty tensor state")
    if sum(v.numel() * v.element_size() for v in values.values()) > 16 << 20:
        raise ValueError("tiny actor full-state digest exceeds 16MiB")
    full = {}
    for name, value in sorted(values.items()):
        tensor = value.detach()
        if isinstance(tensor, DTensor):
            tensor = tensor.full_tensor()
        full[name] = tensor.cpu().contiguous()
    # Reuse the worker's exact canonical name/dtype/shape/bytes contract.
    return _prefixed_weight_digest(full)


def close_rankzero_pool(*, trainer, journal):
    import torch.distributed as dist
    global _POOL, _POOL_RUN_ROOT
    rank = _runtime_rank(trainer)
    error = None
    if rank == 0 and _POOL is not None:
        try:
            _POOL.close()
        except BaseException as exc:
            error = exc
        else:
            _POOL = None
            _POOL_RUN_ROOT = None
    packet = [None if error is None else type(error).__name__]
    dist.broadcast_object_list(packet, src=0)
    dist.barrier()
    journal.close()
    if packet[0] is not None:
        raise RuntimeError("rank-zero sampler cleanup failed: " + packet[0]) from error


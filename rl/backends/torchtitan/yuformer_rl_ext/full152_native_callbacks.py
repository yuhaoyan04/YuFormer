"""Source-pinned spawned CUDA sampler callbacks for full152 HSDP2x4.

It uses the existing schema-4 journal callbacks and a deferred typed
`Schema4SamplerPool` that rank zero materializes after Trainer/journal binding.
The pool's explicit `cuda_full152_v1` profile creates one spawned CUDA sampler
child outside the learner's HSDP process group.
"""
from __future__ import annotations

import hashlib
import json
import math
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

WORKER_ID = "rl-online-diagnostic-worker"
WORKER_MODULE = "yuformer_rl_ext.full152_native_callbacks"
PROMPT = (1, 2, 3, 4, 5, 6, 7, 8)
GROUPS_PER_WINDOW = 8
_SAMPLER_MODEL_CONFIG = None
_SAMPLER_MODEL_SHA256 = None
_GPU_FACTORY_SPEC = None
_NODE_CONTEXT_CONTRACT = None
_MODEL_CONFIG_PATH = None
WORKER_FACTORIES = {
    "journal_factory": "worker_journal_factory",
    "model_factory": "worker_model_factory",
    "prompt_resolver": "prompt_resolver",
    "reward_function": "reward_function",
}


def callback_selectors():
    """Selectors consumed by the full-profile JournalActionWindowDataLoader."""
    base = "yuformer_rl_ext.full152_native_callbacks:"
    return {
        "journal_factory": base + "journal_factory",
        "window_builder": base + "window_builder",
        "candidate_provider": base + "candidate_provider",
        "resume_context_factory": base + "resume_context_factory",
        "actor_weight_digest_factory": base + "actor_weight_digest_factory",
        "sampler_pool_factory": base + "sampler_pool_factory",
    }


def sampler_pool_factory(config_json):
    body = json.loads(config_json)
    if (type(body) is not dict or set(body) != {"schema", "profile"}
            or body["schema"] != "full152-deferred-sampler-pool-v1"
            or body["profile"] != "FULL152_HSDP2X4_CUDA_CHILD_V1"
            or _canonical(body).decode("utf-8") != config_json):
        raise ValueError("E_FULL152_DEFERRED_POOL_PROFILE")
    from types import SimpleNamespace

    class DeferredPool:
        # The actual Pool recipe includes rl_identity and can only be formed
        # after the loader has bound the real Trainer and owner journal.
        config = SimpleNamespace(trainer_dp_world_size=8,
            trainer_topology_variant="hsdp2x4_cuda_child_v1",
            install_mode="cuda_full152_v1")

        def worker_incarnations(self, *, journal, trainer):
            return worker_incarnation_provider(journal=journal, trainer=trainer)

        def install_checkpoint(self, **kwargs):
            return checkpoint_installer(**kwargs)

        def close(self):
            # The profile worker performs one collective, ordered close.
            return None

    return DeferredPool()


def sampler_pool_config_json():
    return _canonical({"schema": "full152-deferred-sampler-pool-v1",
        "profile": "FULL152_HSDP2X4_CUDA_CHILD_V1"}).decode("utf-8")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def configure_sampler_model(model_config, expected_sha256, expected_actor_sha256,
        parent_checkpoint_path, *, preset, model_config_path, node_context_out_dir):
    """Bind JSON-only child construction inputs before worker spawn."""
    from types import SimpleNamespace
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig
    from yuformer_rl.tensor_cached_sampler import model_config_sha256
    from yuformer_rl_ext.full152_gpu_sampler import configure_gpu_sampler_model
    global _SAMPLER_MODEL_CONFIG, _SAMPLER_MODEL_SHA256
    global _GPU_FACTORY_SPEC, _NODE_CONTEXT_CONTRACT, _MODEL_CONFIG_PATH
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
    spec = configure_gpu_sampler_model(model_config, observed, expected_actor_sha256,
        parent_checkpoint_path, preset=preset, model_config_path=model_config_path)
    contract = {"out_dir": str(Path(node_context_out_dir).resolve(strict=True))}
    if not Path(contract["out_dir"]).is_dir():
        raise ValueError("E_FULL152_NODE_OUTPUT_DIR")
    if _SAMPLER_MODEL_CONFIG is not None and (
            _SAMPLER_MODEL_CONFIG != model_config or _SAMPLER_MODEL_SHA256 != observed
            or _GPU_FACTORY_SPEC != spec or _NODE_CONTEXT_CONTRACT != contract):
        raise RuntimeError("one worker process cannot change its full152 sampler recipe")
    _SAMPLER_MODEL_CONFIG = model_config
    _SAMPLER_MODEL_SHA256 = observed
    _GPU_FACTORY_SPEC = dict(spec)
    _NODE_CONTEXT_CONTRACT = contract
    _MODEL_CONFIG_PATH = str(Path(model_config_path).resolve(strict=True))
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


def worker_model_factory(config, *, factory_spec=None):
    if (type(config) is not dict or type(factory_spec) is not dict
            or factory_spec.get("schema") != "full152-gpu-sampler-factory-spec-v1"
            or factory_spec.get("model_config") != config):
        raise RuntimeError("full152 CUDA worker factory has no exact bootstrap-bound spec")
    from yuformer_rl_ext.full152_gpu_sampler import gpu_worker_model_factory
    return gpu_worker_model_factory(config, factory_spec=dict(factory_spec))


def prompt_resolver(prompt_id):
    if type(prompt_id) is not str or not prompt_id.startswith("full152-prompt-"):
        raise ValueError("unrecognized synthetic diagnostic prompt identity")
    return PROMPT


def reward_function(task_spec, response_ids, terminated):
    # NativeRolloutWorker supplies the entire leased task spec, not prompt_id.
    prompt_id = task_spec.get("prompt_id") if hasattr(task_spec, "get") else None
    if (type(prompt_id) is not str or not prompt_id.startswith("full152-prompt-")
            or not isinstance(response_ids, (tuple, list)) or not response_ids
            or any(type(x) is not int or not 0 <= x < 65536 for x in response_ids)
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
    if (p.data_parallel_replicate_degree != 2 or p.data_parallel_shard_degree != 4
            or p.tensor_parallel_degree != 1 or p.context_parallel_degree != 1
            or p.pipeline_parallel_degree != 1 or p.expert_parallel_degree != 1
            or p.spmd_backend != "partial_dtensor"):
        raise ValueError("full152 callback refuses a non-HSDP2x4 Trainer")
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() != 8:
        raise ValueError("full152 callback requires the actual initialized eight-rank Trainer group")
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
        max_replacements_per_window=56, max_action_tokens_per_window=1024,
        max_scored_groups_total=128, max_replacements_total=112,
        max_action_tokens_total=2048, max_windows_total=2,
        max_dispatch_events=512,
    )
    limits = Limits(
        group_size=2, max_response_tokens=8, vocab_size=65536, eos_token_id=0,
        max_live_groups=128, max_live_tokens=8192,
        max_live_payload_bytes=64 << 20, max_blob_bytes=64 << 20,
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


def _pool_config(trainer, journal=None):
    from yuformer_rl.schema4_sampler_pool import (
        Schema4SamplerPoolConfig, WorkerFactoryPin,
    )
    worker_journal = _worker_journal_config(trainer)
    model_config = _sampler_model_config()
    if journal is not None and worker_journal["directory"] != str(journal.directory):
        raise ValueError("trainer and worker must share the exact schema-v4 journal path")
    pins = {
        name: WorkerFactoryPin(
            selector=f"{WORKER_MODULE}:{attribute}",
            module_file_sha256=_module_sha256(),
        ) for name, attribute in WORKER_FACTORIES.items()
    }
    if _GPU_FACTORY_SPEC is None or _NODE_CONTEXT_CONTRACT is None:
        raise RuntimeError("full152 typed pool requires a configured GPU factory and NodeContext")
    cuda_profile = {
        "schema": "schema4-cuda-full152-profile-v1",
        "factory_spec": dict(_GPU_FACTORY_SPEC),
        "node_context_contract": dict(_NODE_CONTEXT_CONTRACT),
        "staging_root": str(Path(trainer.config.checkpoint.folder).resolve().parent / "sampler-stage"),
        "max_model_state_bytes": 8 << 30,
        "max_two_actor_resident_bytes": 16 << 30,
        "max_generation_bytes": 64 << 30,
        "chunk_bytes": 8 << 20,
        "lock_timeout_seconds": 300.0,
    }
    return Schema4SamplerPoolConfig(
        worker_ids=(WORKER_ID,),
        journal_factory=pins["journal_factory"],
        model_factory=pins["model_factory"],
        prompt_resolver=pins["prompt_resolver"],
        reward_function=pins["reward_function"],
        worker_journal_config_json=_canonical(worker_journal).decode("utf-8"),
        model_config_json=_canonical(model_config).decode("utf-8"),
        group_size=2, max_new_tokens=8, eos_token_id=0,
        sampler_max_group_size=2, sampler_max_prompt_tokens=8,
        sampler_max_new_tokens=8, sampler_max_group_action_tokens=16,
        sampler_max_estimated_kv_bytes=64 << 20,
        sampler_max_output_buffer_bytes=64 << 20,
        trainer_dp_world_size=8,
        trainer_topology_variant="hsdp2x4_cuda_child_v1",
        lease_seconds=120, rpc_timeout_seconds=300.0,
        child_start_timeout_seconds=300.0, child_stop_timeout_seconds=30.0,
        max_install_state_bytes=64 << 20,
        install_mode="cuda_full152_v1",
        shadow_staging_root=cuda_profile["staging_root"],
        shadow_max_model_state_bytes=cuda_profile["max_model_state_bytes"],
        shadow_max_two_actor_resident_bytes=cuda_profile["max_two_actor_resident_bytes"],
        shadow_max_generation_bytes=cuda_profile["max_generation_bytes"],
        shadow_chunk_bytes=cuda_profile["chunk_bytes"],
        shadow_lock_timeout_seconds=cuda_profile["lock_timeout_seconds"],
        cuda_full152_profile_json=_canonical(cuda_profile).decode("utf-8"),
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
    phase = "replacement" if replacement_required else "initial"
    dataloader = getattr(_LOCAL_TRAINER, "dataloader", None)
    journal = getattr(dataloader, "journal", None)
    if journal is None or not getattr(journal, "owner", False):
        raise RuntimeError("E_FULL152_CANDIDATE_SEED_OWNER")
    sequence = journal.allocate_dispatch_candidate_seed()
    seed = sequence
    cursor = digest({"schema": "full152-candidate-source-cursor-v1",
        "run": _RUN_SHA, "sequence": sequence, "window": window_id,
        "epoch": journal_epoch, "head": policy_head_sha256,
        "update": update_index, "phase": phase, "ordinal": replacement_ordinal,
        "accepted_groups": accepted_groups, "remaining_groups": remaining_groups})
    task_id = digest({"schema": "full152-candidate-task-v1",
        "run": _RUN_SHA, "window": window_id, "epoch": journal_epoch,
        "head": policy_head_sha256, "update": update_index, "phase": phase,
        "ordinal": replacement_ordinal, "sequence": sequence,
        "accepted_groups": accepted_groups, "remaining_groups": remaining_groups,
        "seed": seed, "source_cursor_sha256": cursor})
    _CANDIDATE_EVENTS.append({"update_index": update_index, "window_id": window_id,
        "phase": phase, "replacement_ordinal": replacement_ordinal,
        "policy_head_sha256": policy_head_sha256, "task_id": task_id})
    prompt_id = f"full152-prompt-{update_index}-{phase}-{replacement_ordinal}-{sequence}"
    return {
        "task_id": task_id, "prompt_id": prompt_id,
        "prompt_token_sha256": hashlib.sha256(_canonical(list(PROMPT))).hexdigest(),
        "seed": seed, "max_new_tokens": 8, "group_size": 2,
        "source_cursor_sha256": cursor,
    }


def candidate_events():
    return tuple(dict(event) for event in _CANDIDATE_EVENTS)


def dispatch_filter_summary(candidate_rows):
    """Verify the durable owner journal's exact scored/reserved task set."""
    if not candidate_rows or any(type(row) is not dict for row in candidate_rows):
        raise ValueError("E_FULL152_FILTER_RECEIPT_INPUT")
    journal = getattr(_LOCAL_TRAINER.dataloader, "journal", None)
    if journal is None or not journal.owner:
        raise RuntimeError("E_FULL152_FILTER_RECEIPT_OWNER")
    window_ids = {row.get("window_id") for row in candidate_rows}
    task_ids = [row.get("task_id") for row in candidate_rows]
    phases = [row.get("phase") for row in candidate_rows]
    if (len(window_ids) != 1 or any(type(x) is not str or not x for x in task_ids)
            or len(set(task_ids)) != len(task_ids)
            or any(phase not in ("initial", "replacement") for phase in phases)):
        raise ValueError("E_FULL152_FILTER_RECEIPT_IDENTITY")
    window_id = next(iter(window_ids))
    window = journal.db.execute(
        "SELECT state,required_groups,scored_groups,replacements,accepted_tasks "
        "FROM dispatch_windows WHERE window_id=?", (window_id,)).fetchone()
    if window is None:
        raise ValueError("E_FULL152_FILTER_RECEIPT_WINDOW")
    rows = journal.db.execute(
        "SELECT task_id,disposition FROM dispatch_groups WHERE window_id=?", (window_id,)).fetchall()
    if len(rows) != len(task_ids):
        raise ValueError("E_FULL152_FILTER_RECEIPT_CLASSIFIED_SET")
    disposition_by_task = {}
    dispositions = {}
    for item in rows:
        task_id, disposition = item["task_id"], item["disposition"]
        if (type(task_id) is not str or not task_id or type(disposition) is not str
                or not disposition or task_id in disposition_by_task):
            raise ValueError("E_FULL152_FILTER_RECEIPT_CLASSIFIED_SET")
        disposition_by_task[task_id] = disposition
        dispositions[disposition] = dispositions.get(disposition, 0) + 1
    allowed = {"WINDOW_RESERVED", "FILTERED_LOW_SPREAD", "NUMERIC_INVALID"}
    reserved_tasks = {task_id for task_id, disposition in disposition_by_task.items()
                      if disposition == "WINDOW_RESERVED"}
    replacements = sum(phase == "replacement" for phase in phases)
    accepted = json.loads(window["accepted_tasks"])
    if (window["state"] != "DURABLE_COMMITTED"
            or type(window["required_groups"]) is not int
            or window["required_groups"] != GROUPS_PER_WINDOW
            or type(window["scored_groups"]) is not int
            or type(window["replacements"]) is not int
            or type(accepted) is not list or len(accepted) != GROUPS_PER_WINDOW
            or any(type(task_id) is not str or not task_id for task_id in accepted)
            or len(set(accepted)) != GROUPS_PER_WINDOW
            or set(accepted) != reserved_tasks
            or set(disposition_by_task) != set(task_ids)
            or set(dispositions) - allowed
            or window["scored_groups"] != len(task_ids)
            or window["replacements"] != replacements
            or dispositions.get("WINDOW_RESERVED", 0) != GROUPS_PER_WINDOW
            or sum(dispositions.values()) != len(task_ids)
            or sum(n for name, n in dispositions.items() if name != "WINDOW_RESERVED") != replacements):
        raise ValueError("E_FULL152_FILTER_RECEIPT_INCOMPLETE")
    return {"window_id": window_id, "window_state": window["state"],
        "candidate_groups": len(task_ids), "accepted_groups": len(accepted),
        "replacement_requests": replacements,
        "filtered_low_spread": dispositions.get("FILTERED_LOW_SPREAD", 0),
        "numeric_invalid": dispositions.get("NUMERIC_INVALID", 0),
        "dispositions": dispositions, "counts_source": "schema4-dispatch_groups-and-window"}


def grouped_advantage_events():
    return tuple(dict(event) for event in _GRPO_EVENTS)


def _score_response(actor, response_ids):
    import torch
    from torch.distributed.fsdp import FSDPModule
    full = torch.tensor([[*PROMPT, *response_ids]], dtype=torch.long, device=next(actor.parameters()).device)
    inputs = {
        "input_ids": full[:, :-1], "next_token_ids": full[:, 1:].clone(),
        "response_mask": torch.tensor([[False] * (len(PROMPT) - 1)
                                        + [True] * len(response_ids)],
                                       dtype=torch.bool, device=full.device),
        "attention_mask": torch.ones_like(full[:, :-1], dtype=torch.bool),
    }
    was_training = actor.training
    actor.eval()
    try:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logp = actor(**inputs)
            if (not isinstance(logp, torch.Tensor)
                    or logp.shape != inputs["response_mask"].shape):
                return (float("inf"),)
            selected = logp[inputs["response_mask"]]
            if selected.numel() != len(response_ids):
                return (float("inf"),)
            return tuple(float(value) for value in selected.float().cpu().tolist())
    finally:
        for module in actor.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
        actor.train(was_training)


def _behavior_logp_abs_errors(observed, expected):
    """Finite tokenwise absolute errors for the fixed behavior/reference comparison."""
    import math
    if not isinstance(observed, (tuple, list)) or not isinstance(expected, (tuple, list)):
        return (float("inf"),)
    if len(observed) != len(expected) or not observed:
        return (float("inf"),)
    errors = []
    for left, right in zip(observed, expected):
        if type(left) not in (int, float) or type(right) not in (int, float):
            return (float("inf"),)
        if not math.isfinite(left) or not math.isfinite(right):
            return (float("inf"),)
        errors.append(abs(float(left) - float(right)))
    return tuple(errors)


def window_builder(*, groups, dp_rank, dp_world_size,
        gradient_accumulation_steps, local_batch_size, seq_len, **_kwargs):
    import torch
    from yuformer_rl_ext.native_distributed_update import ActionMicrobatch
    if dp_world_size != 8 or gradient_accumulation_steps != 1 or len(groups) != 1:
        raise ValueError("each DP8 rank must receive exactly one complete response group")
    if seq_len != 64 or local_batch_size != 2:
        raise ValueError("full152 diagnostic fixed geometry changed")
    rows = list(groups[0])
    if len(rows) != 2:
        raise ValueError("each dispatch group must contain exactly two sampled responses")
    actor = _LOCAL_TRAINER.model_parts[0]
    device = _LOCAL_TRAINER.device
    if _LOCAL_TRAINER.config.action_objective.kl_beta != 0.0:
        raise RuntimeError("this diagnostic explicitly disables reference KL (kl_beta=0)")
    response_errors = []
    scoring_exceptions = {}
    for row in rows:
        try:
            expected = _score_response(actor, row.response_ids)
            observed = tuple(float(value) for value in row.behavior_logprobs)
            response_errors.extend(_behavior_logp_abs_errors(observed, expected))
        except Exception as error:
            # Do not let one rank leave before its peers reach the shared vote.
            response_errors.append(float("inf"))
            kind = type(error).__name__
            if (not kind.isascii() or not kind.replace("_", "").isalnum()
                    or len(kind) > 64):
                kind = "UnknownError"
            scoring_exceptions[kind] = scoring_exceptions.get(kind, 0) + 1
    local_max_abs = max(response_errors, default=float("inf"))
    local_mean_abs = (sum(response_errors) / len(response_errors)
                      if response_errors else float("inf"))
    local_bad = (not math.isfinite(local_max_abs) or not math.isfinite(local_mean_abs)
                 or local_max_abs > 0.05 or local_mean_abs > 0.01)
    import torch.distributed as dist
    parity_vote = torch.tensor([int(local_bad)], dtype=torch.int32, device=device)
    dist.all_reduce(parity_vote, op=dist.ReduceOp.MAX)
    if int(parity_vote.item()) != 0:
        # Aggregate diagnostics only: never print response IDs, text, paths or
        # exception messages. A peer failure must retain this rank's evidence.
        print(json.dumps({
            "diagnostic": "behavior_learner_logp_parity_failure",
            "dp_rank": dp_rank,
            "local_failed": bool(local_bad),
            "comparison_error_count": len(response_errors),
            "scoring_attempt_count": len(rows),
            "nonfinite_error_count": sum(not math.isfinite(e) for e in response_errors),
            "max_abs_error": local_max_abs if math.isfinite(local_max_abs) else None,
            "mean_abs_error": local_mean_abs if math.isfinite(local_mean_abs) else None,
            "scoring_exception_counts": scoring_exceptions,
            "max_abs_limit": 0.05, "mean_abs_limit": 0.01,
        }, sort_keys=True, allow_nan=False), flush=True)
        raise RuntimeError("behavior/reference logp parity failed collectively")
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
        "behavior_logp_max_abs_error": local_max_abs,
        "behavior_logp_mean_abs_error": local_mean_abs,
        "behavior_logp_error_count": len(response_errors),
    })
    width = seq_len
    input_ids=[]; next_ids=[]; response_masks=[]; attention_masks=[]; behavior=[]
    for row in rows:
        response=tuple(row.response_ids)
        full=[*PROMPT,*response]
        if (not response or len(PROMPT) + len(response) - 1 > width
                or len(row.behavior_logprobs) != len(response)):
            raise RuntimeError("sampled response violates the fixed causal sequence contract")
        current=full[:-1]; target=full[1:]
        pad=width-len(current)
        input_ids.append(current+[0]*pad); next_ids.append(target+[0]*pad)
        response_masks.append([False]*(len(PROMPT)-1)+[True]*len(response)+[False]*pad)
        attention_masks.append([True]*len(current)+[False]*pad)
        behavior.append([0.0]*(len(PROMPT)-1)+list(row.behavior_logprobs)+[0.0]*pad)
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
    import torch
    values = trainer.model_parts[0].state_dict()
    if not values or any(not isinstance(v, torch.Tensor) for v in values.values()):
        raise TypeError("actor digest requires nonempty tensor state")
    from yuformer_rl_ext.actor_weight_digest import streaming_actor_weight_digest
    return streaming_actor_weight_digest(values, max_block_bytes=16 << 20)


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
    from yuformer_rl.schema4_sampler_pool import (
        pool_cleanup_diagnostic, validate_pool_cleanup_diagnostic,
    )
    try:
        packet = [None if error is None else pool_cleanup_diagnostic(error, _POOL)]
    except BaseException:
        # Invalid diagnostics still produce a collective failure, never a hang
        # before broadcasting and never a successful close.
        packet = [{'schema':'yuformer-sampler-pool-cleanup-diagnostic-v1',
            'reason_codes':['pool_close_unclassified'], 'error_types':['DiagnosticSchemaError'],
            'failed_exit_codes':[], 'surviving_children':0, 'stage_cleanup_error_count':0}]
    dist.broadcast_object_list(packet, src=0)
    dist.barrier()
    journal_close_error = None
    try:
        journal.close()
    except BaseException as exc:
        journal_close_error = exc
    if packet[0] is not None:
        diagnostic = validate_pool_cleanup_diagnostic(packet[0])
        failure = RuntimeError("rank-zero sampler cleanup failed: " + _canonical(diagnostic).decode())
        failure.cleanup_diagnostic = diagnostic
        if journal_close_error is not None:
            name = type(journal_close_error).__name__
            if not name.isascii() or not name.replace('_', '').isalnum() or len(name)>64:
                name = 'UnknownError'
            failure.add_note('journal close also raised ' + name)
        raise failure from (error if error is not None else journal_close_error)
    if journal_close_error is not None:
        raise journal_close_error


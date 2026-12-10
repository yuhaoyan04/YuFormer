"""Two-rank CPU method-shell runner for the B2 launcher qualification mode.

This is intentionally a fixed-response, synthetic-source integration canary.
It exercises the real RLActionTrainer.train_step, schema-v4 RolloutJournal,
K=1 synchronous native DCP manager, tiny DCP installer, and CPU DDP action
runtime. It does not build the full CUDA Trainer, run a rollout sampler, or
qualify FSDP/GPU/large-model transport.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path


_FIXTURE_WORKER = "cpu-tiny-fixture-worker"
_FIXTURE_WORKER_INCARNATION = "cpu-tiny-fixture-worker-v1"
_FIXTURE_SAMPLER_CONTRACT_SHA256 = "3" * 64
_FIXTURE_REWARD_CONTRACT_SHA256 = "2" * 64
_FIXTURE_RUNTIME = None
_FIXTURE_LOADER = None


def _sha_tensor_state(state) -> str:
    import torch
    from yuformer_rl.durable_rollouts import canonical

    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise TypeError("tiny CPU canary state must contain CPU tensors only")
        value = tensor.detach().contiguous()
        h.update(canonical({"name": name, "shape": list(value.shape), "dtype": str(value.dtype)}))
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _sha_nested_state(value) -> str:
    """Hash tiny optimizer/scheduler state without tensor repr formatting."""
    import torch
    from yuformer_rl.durable_rollouts import canonical

    def visit(item):
        if isinstance(item, torch.Tensor):
            if item.device.type != "cpu":
                raise TypeError("tiny CPU optimizer state contains a non-CPU tensor")
            value = item.detach().contiguous()
            return {"tensor_sha256": hashlib.sha256(
                value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
                "shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(item, dict):
            return {str(key): visit(item[key]) for key in sorted(item, key=lambda key: str(key))}
        if isinstance(item, (list, tuple)):
            return [visit(child) for child in item]
        if item is None or type(item) in (str, int, float, bool):
            return item
        raise TypeError(f"unsupported tiny-state summary value: {type(item).__qualname__}")

    return hashlib.sha256(canonical(visit(value))).hexdigest()


def _digest_actor(trainer) -> str:
    return _sha_tensor_state(trainer.model_parts[0].state_dict())


def _journal_factory(*, trainer, dp_rank, dp_world_size, **_ignored):
    from yuformer_rl.durable_rollouts import DispatchLimits, Limits, RolloutJournal, digest

    if dp_world_size != 2 or type(dp_rank) is not int or dp_rank not in (0, 1):
        raise ValueError("tiny canary journal supports exactly two CPU DDP ranks")
    config = trainer.config
    checkpoint_root = Path(config.checkpoint.folder)
    run_root = checkpoint_root.parent
    source = config.window_source_identity
    contract = config.checkpoint.dcp_checkpoint_contract_sha256
    sampler_contract = _FIXTURE_SAMPLER_CONTRACT_SHA256
    actor = trainer.model_parts[0].module
    model_config_path = Path(config.model_spec.model.config_path)
    model_config = hashlib.sha256(model_config_path.read_bytes()).hexdigest()
    vocab_size = actor.model_config.vocab_size
    from yuformer_rl.objectives import GROUPED_ADVANTAGES_FILTER_CONTRACT
    return RolloutJournal(
        run_root / "rollout-journal",
        run_sha256=config.rl_identity,
        checkpoint_contract_sha256=digest({"schema": "cpu-tiny-journal-v1", "run": config.rl_identity}),
        workers=[_FIXTURE_WORKER], base_version=0,
        base_weight_sha256=getattr(trainer, "_rl_cpu_initial_weight_sha256"),
        limits=Limits(group_size=2, max_response_tokens=2, vocab_size=vocab_size,
            eos_token_id=0, max_live_groups=8, max_live_tokens=64,
            max_live_payload_bytes=1 << 20, max_blob_bytes=1 << 20,
            max_total_tasks=16, max_attempts=2),
        coordinator=(dp_rank == 0), sampler_contract_sha256=sampler_contract,
        model_config_sha256=model_config,
        trainer_incarnation="cpu-tiny-trainer-v1",
        reward_contract_sha256=_FIXTURE_REWARD_CONTRACT_SHA256,
        dispatch_contract_sha256=digest(GROUPED_ADVANTAGES_FILTER_CONTRACT),
        dispatch_limits=DispatchLimits(groups_per_window=2, max_scored_per_window=2,
            max_replacements_per_window=0, max_action_tokens_per_window=16,
            max_scored_groups_total=8, max_replacements_total=1,
            max_action_tokens_total=64, max_windows_total=2, max_dispatch_events=256),
        dcp_checkpoint_contract_sha256=contract,
        window_source_identity=source,
    )


def _resume_context_factory(*, trainer, dp_rank, dp_world_size):
    return _journal_factory(trainer=trainer, dp_rank=dp_rank, dp_world_size=dp_world_size)


def _candidate_provider(**_kwargs):
    # This canary prepopulates its two fixed tasks after the durable baseline
    # ACK; an implicit/unbounded refill would obscure the bounded test source.
    return None


def _worker_incarnations(*, journal, trainer):
    del journal, trainer
    return {_FIXTURE_WORKER: _FIXTURE_WORKER_INCARNATION}


def _install_checkpoint(**kwargs):
    if _FIXTURE_LOADER is None:
        raise RuntimeError("tiny DCP worker model was not bound before manager load/save")
    from yuformer_rl_ext.tiny_cpu_dcp_installer import TinyCPUQualificationDCPInstaller

    journal = _FIXTURE_LOADER.journal or _FIXTURE_LOADER._resume_journal
    worker_models = _FIXTURE_RUNTIME[1]
    if journal is None:
        raise RuntimeError("DCP installer invoked before schema-v4 journal open")
    installer = TinyCPUQualificationDCPInstaller(
        journal=journal, worker_models=worker_models, max_parameter_bytes=64 << 20
    )
    return installer(**kwargs)


def _token_inputs(torch, rows):
    """Build prompt+two generated-token examples; EOS=0 remains an action."""
    tokens = torch.tensor([[1, 2, *response] for response in rows], dtype=torch.int64)
    keep = torch.ones_like(tokens, dtype=torch.bool)
    generated = torch.zeros_like(keep)
    generated[:, 2:] = True
    from yuformer_rl_ext.actor import shifted_actions
    return shifted_actions(tokens, keep, generated)


def _window_builder(*, groups, dp_rank, dp_world_size, gradient_accumulation_steps,
        seq_len, local_batch_size, **_kwargs):
    import torch
    from yuformer_rl.objectives import grouped_advantages
    from yuformer_rl_ext.native_distributed_update import ActionMicrobatch

    state = _FIXTURE_RUNTIME
    if state is None or dp_world_size != 2 or len(groups) != 1 or gradient_accumulation_steps != 1:
        raise ValueError("tiny window builder requires one complete group per rank and one microbatch")
    if type(seq_len) is not int or seq_len != 3 or type(local_batch_size) is not int or local_batch_size != 2:
        raise ValueError("typed tiny Trainer geometry must be local_batch=2, sequence width=3")
    raw_actor, reference_actor = state[2], state[3]
    group = groups[0]
    if len(group) != 2 or len({row.prompt_id for row in group}) != 1:
        raise ValueError("journal dispatch did not return one complete same-prompt group")
    if any(row.policy_version != group[0].policy_version or row.weight_sha256 != group[0].weight_sha256
           for row in group):
        raise ValueError("fixture group mixes policy versions or weight identities")
    if any(tuple(row.response_ids)[-1] != 0 for row in group):
        raise ValueError("fixture expects generated EOS=0 as a scored action")
    tokens = torch.tensor([[1, 2, *row.response_ids] for row in group], dtype=torch.int64)
    if tuple(tokens.shape) != (local_batch_size, seq_len + 1):
        raise ValueError("journal task tokens differ from typed Trainer batch/sequence geometry")
    token_keep = torch.ones_like(tokens, dtype=torch.bool)
    generated = torch.zeros_like(token_keep)
    generated[:, 2:] = True
    from yuformer_rl_ext.actor import shifted_actions
    inputs = shifted_actions(tokens, token_keep, generated)
    with torch.no_grad():
        behavior = raw_actor(**inputs)
        reference = reference_actor(**inputs)
    mask = inputs["response_mask"]
    expected_behavior = torch.tensor(
        [[0.0, *row.behavior_logprobs] for row in group], dtype=behavior.dtype
    )
    if tuple(inputs["input_ids"].shape) != (local_batch_size, seq_len):
        raise ValueError("shifted actor input geometry differs from the typed Trainer recipe")
    if expected_behavior.shape != behavior.shape or not torch.allclose(
            behavior[mask], expected_behavior[mask], atol=1e-5, rtol=1e-5):
        raise ValueError("stored behavior log probabilities do not match the generating actor")
    rewards = torch.tensor([row.reward for row in group], dtype=torch.float32)
    advantages, eligible = grouped_advantages(rewards, group_size=2)
    if not bool(eligible.all()) or not bool(torch.count_nonzero(advantages)):
        raise ValueError("fixture group is not eligible under the actual grouped-advantage objective")
    return (ActionMicrobatch(
        actor_inputs=inputs,
        behavior_logp=expected_behavior,
        advantages=advantages.to(dtype=behavior.dtype),
        reference_logp=reference,
    ),)


def _score_rollouts(actor, torch, response_tokens):
    inputs = _token_inputs(torch, response_tokens)
    with torch.no_grad():
        logp = actor(**inputs)
    values = logp[:, -2:].tolist()
    rows = []
    for index, (response, scores) in enumerate(zip(response_tokens, values)):
        rows.append((tuple(response), tuple(float(value) for value in scores), index))
    return rows


def _ensure_two_ready_groups(journal, trainer, actor, *, update_index):
    """Create one new synthetic task for each local DP rank, idempotently."""
    import torch
    from yuformer_rl.durable_rollouts import digest
    from yuformer_rl.policy_queue import Rollout

    if not journal.owner:
        raise ValueError("only the local coordinator creates fixture tasks")
    head = journal.sampler_policy_head()
    epoch = journal.meta("epoch")
    generated = _score_rollouts(actor, torch, ((4, 0), (5, 0)))
    for group_index in range(2):
        task_id = digest({"run": journal.config["run_sha256"], "epoch": epoch,
            "head": head["policy_head_sha256"], "update": update_index, "rank_group": group_index})
        prior = journal.db.execute("SELECT state FROM tasks WHERE id=?", (task_id,)).fetchone()
        if prior is not None:
            if prior["state"] != "READY":
                raise ValueError("deterministic fixture task already exists outside READY state")
            continue
        prompt_id = f"tiny-prompt-{update_index}-{group_index}"
        prompt_sha = digest({"prompt_tokens": [1, 2], "template": "fixture-v1"})
        seed = 7000 + update_index * 10 + group_index
        cursor_sha = digest({"cursor": [update_index, group_index], "source": trainer.config.window_source_identity})
        journal.enqueue(task_id, prompt_id=prompt_id, prompt_token_sha256=prompt_sha,
            seed=seed, max_new_tokens=2, group_size=2, source_cursor_sha256=cursor_sha)
        binding = journal.worker_binding(_FIXTURE_WORKER)
        lease = journal.claim(_FIXTURE_WORKER, version=journal.meta("version"),
            weights=journal.meta("weights"), worker_incarnation=binding["incarnation"],
            worker_sync_epoch=binding["sync_epoch"],
            policy_head_sha256=head["policy_head_sha256"],
            sampler_contract_sha256=head["sampler_contract_sha256"])
        if lease is None or lease["spec"]["task_id"] != task_id:
            raise RuntimeError("fixture sampler could not claim its exact seeded task")
        spec = lease["spec"]
        rollouts = []
        for member, reward in enumerate((0.0, 1.0)):
            response, scores, _unused = generated[member]
            rollouts.append(Rollout(prompt_id=prompt_id,
                rollout_id=f"{task_id}:{member}", policy_version=spec["policy_version"],
                weight_sha256=spec["weight_sha256"], response_ids=response,
                behavior_logprobs=scores, reward=reward, terminated=True))
        sampler_state = {
            "schema_version": 2, "task_id": spec["task_id"],
            "prompt_token_sha256": spec["prompt_token_sha256"],
            "sampling_seed": spec["seed"], "group_size": spec["group_size"],
            "max_new_tokens": spec["max_new_tokens"], "journal_epoch": spec["journal_epoch"],
            "policy_head_sha256": spec["policy_head_sha256"],
            "policy_version": spec["policy_version"], "weight_sha256": spec["weight_sha256"],
            "sampler_contract_sha256": spec["sampler_contract_sha256"],
            "model_config_sha256": spec["model_config_sha256"],
            "reward_contract_sha256": spec["reward_contract_sha256"],
            "trainer_incarnation": spec["trainer_incarnation"],
            "member_action_counts": [2, 2], "member_terminated": [True, True],
            "member_truncated": [False, False],
        }
        if not journal.complete(lease, rollouts, sampler_state=sampler_state):
            raise RuntimeError("fresh synthetic sampler completion unexpectedly became a duplicate ACK")


class _MetricsSink:
    def __init__(self):
        self.ntokens_since_last_log = 0
        self.data_loading_times = []

    def should_log(self, _step):
        return False

    def get_metrics(self):
        return {}

    def log(self, *_args, **_kwargs):
        raise AssertionError("logging is disabled in the bounded canary")


class _CPUQualificationRuntime:
    @classmethod
    def from_trainer(cls, trainer, *, objective):
        from yuformer_rl_ext.native_runtime import NativeActionUpdateRuntime as Runtime
        return Runtime.for_cpu_ddp_mean_qualification(
            trainer.model_parts[0], trainer.optimizers, trainer.lr_schedulers,
            expected_microbatches=trainer.gradient_accumulation_steps,
            optimizer_config=trainer.config.optimizer.to_dict(),
            scheduler_config=trainer.config.lr_scheduler.to_dict(),
            objective=objective, max_grad_norm=trainer.config.training.max_norm,
        )


def run_cpu_two_rank_dcp_trainstep(*, config, run_root, rank, world_size,
        launch_id, runner_args):
    """Run actual train_step plus K=1 native DCP on a CPU DDP method shell."""
    import datetime
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from yuformer_ext.optim import GuardedOptimizers
    from yuformer_rl_ext.actor import RLTitanActor
    from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager
    from yuformer_rl_ext.trainer import RLActionTrainer

    global _FIXTURE_RUNTIME, _FIXTURE_LOADER
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or world_size != 2
            or type(rank) is not int or rank not in (0, 1)):
        raise ValueError("runner requires the B2 two-rank CPU qualification boundary")
    if type(runner_args) is not dict or set(runner_args) != {"update_count"}:
        raise ValueError("runner args must contain only bounded update_count")
    update_count = runner_args["update_count"]
    if type(update_count) is not int or update_count not in (1, 2):
        raise ValueError("tiny canary admits one- or two-update runs")
    if not dist.is_initialized():
        dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=180))
    if dist.get_rank() != rank or dist.get_world_size() != world_size:
        raise ValueError("torchrun process group differs from the launcher roster")
    torch.set_num_threads(1)
    torch.manual_seed(config.debug.seed)

    actor = config.model_spec.model.build()
    if type(actor) is not RLTitanActor or any(p.device.type != "cpu" for p in actor.parameters()):
        raise ValueError("CPU qualification must construct the real tiny RLTitanActor on CPU")
    ddp = DistributedDataParallel(actor)
    optimizer = config.optimizer.build(model_parts=[actor])
    if not isinstance(optimizer, GuardedOptimizers):
        raise TypeError("tiny runtime requires the actual GuardedOptimizers container")
    scheduler = config.lr_scheduler.build(optimizers=optimizer, training_steps=config.training.steps)
    # Each journal worker is a separate ordinary module with the same DDP
    # checkpoint state-key prefix. Only the actual tiny DCP installer mutates it.
    worker_actor = copy.deepcopy(actor) if rank == 0 else None
    # DCP expects state_dict/load_state_dict; this named module wrapper keeps
    # DDP's `module.*` keys without invoking DDP.forward on the sampler path.
    class _WorkerKeyModel(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
    worker_model = _WorkerKeyModel(worker_actor) if worker_actor is not None else None
    reference_actor = copy.deepcopy(actor).eval()
    for parameter in reference_actor.parameters():
        parameter.requires_grad_(False)
    loader = config.dataloader.build(dp_world_size=world_size, dp_rank=rank,
        tokenizer=None, seq_len=config.training.seq_len,
        local_batch_size=config.training.local_batch_size)
    worker_models = {_FIXTURE_WORKER: worker_model} if rank == 0 else {}
    _FIXTURE_RUNTIME = (None, worker_models, actor, reference_actor)
    # Loader installs through a source-pinned callable. The callable resolves
    # this rank-zero-owned journal only after manager.load opens it.
    trainer = object.__new__(RLActionTrainer)
    trainer.config = config
    trainer.step = 0
    trainer.ntokens_seen = 0
    trainer._rl_terminal = False
    trainer._rl_action_tokens_seen_global = 0
    trainer._rl_prefetched_fetched = None
    trainer.model_parts = [ddp]
    trainer.optimizers = optimizer
    trainer.lr_schedulers = scheduler
    trainer.device = torch.device("cpu")
    trainer.gradient_accumulation_steps = config.dataloader.gradient_accumulation_steps
    trainer.dataloader = loader
    trainer.parallel_dims = None
    trainer.metrics_processor = _MetricsSink()
    trainer._rl_cpu_initial_weight_sha256 = _sha_tensor_state(ddp.state_dict())
    manager = RLActionDurableCheckpointManager(
        config=config.checkpoint, dataloader=loader, model_parts=[ddp],
        optimizers=optimizer, lr_schedulers=scheduler,
        states={"train_state": trainer}, sd_adapter=None,
        base_folder=str(Path(config.checkpoint.folder).parent))
    trainer.checkpointer = manager
    _FIXTURE_RUNTIME = (None, worker_models, actor, reference_actor)
    _FIXTURE_LOADER = loader
    loader.checkpoint_installer = _install_checkpoint
    module = __import__("yuformer_rl_ext.trainer", fromlist=["NativeActionUpdateRuntime"])
    old_runtime = module.NativeActionUpdateRuntime
    module.NativeActionUpdateRuntime = _CPUQualificationRuntime
    try:
        if not manager.load():
            raise RuntimeError("actual RL DCP manager did not load/bootstrap a complete baseline")
        _collective_verify_shared_state(
            trainer, loader, optimizer, scheduler, dist=dist, world_size=world_size,
        )
        _assert_ddp_actor_consensus(ddp, dist=dist, world_size=world_size)
        _assert_rank0_worker_matches_ddp(worker_model, ddp, rank=rank, dist=dist)
        _FIXTURE_RUNTIME = (loader.journal, worker_models, actor, reference_actor)
        if rank == 0:
            _run_rank0_action(
                lambda: _ensure_two_ready_groups(loader.journal, trainer, actor,
                    update_index=trainer.step), rank=rank, dist=dist,
                description="prepare first complete synthetic window",
            )
        else:
            _run_rank0_action(None, rank=rank, dist=dist,
                description="prepare first complete synthetic window")
        iterator = RLActionTrainer.batch_generator(trainer, loader)
        start_step = trainer.step
        initial_actor_sha256 = _sha_tensor_state(ddp.state_dict())
        if start_step + update_count > config.training.steps:
            raise ValueError("requested fixture updates exceed the typed Trainer step budget")
        action_tokens_per_update = []
        for local_update in range(update_count):
            if not trainer.should_continue_training():
                raise RuntimeError("actual RLActionTrainer refused a required positive fixture window")
            tokens_before = trainer._rl_action_tokens_seen_global
            trainer.step += 1
            RLActionTrainer.train_step(trainer, iterator)
            token_delta = trainer._rl_action_tokens_seen_global - tokens_before
            if token_delta != 8:
                raise RuntimeError(f"fixture update counted {token_delta} action tokens, expected 8")
            action_tokens_per_update.append(token_delta)
            if not manager.save(trainer.step, last_step=False):
                raise RuntimeError("K=1 RL DCP manager did not commit the completed train_step")
            _assert_rank0_worker_matches_ddp(worker_model, ddp, rank=rank, dist=dist)
            _assert_ddp_actor_consensus(ddp, dist=dist, world_size=world_size)
            _collective_verify_shared_state(
                trainer, loader, optimizer, scheduler, dist=dist, world_size=world_size,
            )
            # Do not enqueue the next update when this invocation intentionally
            # stops at a restart boundary. The resumed process will create its
            # next task against the newly re-ACKed journal epoch/head.
            if local_update + 1 < update_count:
                if rank == 0:
                    _run_rank0_action(
                        lambda: _ensure_two_ready_groups(loader.journal, trainer, actor,
                            update_index=trainer.step), rank=rank, dist=dist,
                        description="prepare next complete synthetic window",
                    )
                else:
                    _run_rank0_action(None, rank=rank, dist=dist,
                        description="prepare next complete synthetic window")
        head = _collective_verify_shared_state(
            trainer, loader, optimizer, scheduler, dist=dist, world_size=world_size,
        )
        final_actor_sha256 = _sha_tensor_state(ddp.state_dict())
        if trainer.step > start_step and final_actor_sha256 == initial_actor_sha256:
            raise RuntimeError("positive-LR train_step did not change the actor parameters")
        summary = {
            "schema": "rl-cpu-tiny-two-rank-canary-result-v1",
            "launch_id": launch_id, "run_identity": config.rl_identity,
            "start_step": start_step, "end_step": trainer.step,
            "initial_actor_state_sha256": initial_actor_sha256,
            "actor_state_sha256": final_actor_sha256,
            "optimizer_state_sha256": _sha_nested_state(
                [inner.state_dict() for inner in optimizer.optimizers]),
            "scheduler_state_sha256": _sha_nested_state(scheduler.state_dict()),
            "rng_sha256": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            "trainer_ntokens_seen": trainer.ntokens_seen,
            "action_tokens_seen_global": trainer._rl_action_tokens_seen_global,
            "action_tokens_per_update": action_tokens_per_update,
            "journal_dispatch_cursor": loader.journal.meta("dispatch_next_update"),
            "journal_head_sha256": head["policy_head_sha256"],
            "journal_weight_sha256": head["actor_weight_sha256"],
            "journal_policy_revision": head["policy_revision"],
            "journal_epoch": loader.journal.meta("epoch"),
            "worker_ack_epoch": loader.journal.meta("ack_epoch"),
            "worker_ack_current": (loader.journal.meta("ack_epoch") == loader.journal.meta("epoch")),
            "scope": "CPU_DDP_method_shell_fixed_teacher_forced_rollouts_tiny_native_DCP_only",
        }
        if rank == 0:
            def _write_summary():
                destination = Path(run_root) / f"cpu-canary-{start_step}-{trainer.step}.json"
                raw = json.dumps(summary, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
            _run_rank0_action(_write_summary, rank=rank, dist=dist,
                description="publish tiny canary summary")
        else:
            _run_rank0_action(None, rank=rank, dist=dist,
                description="publish tiny canary summary")
    finally:
        module.NativeActionUpdateRuntime = old_runtime
        try:
            manager.close()
        finally:
            if loader.journal is not None:
                loader.journal.close()
            elif loader._resume_journal is not None:
                loader._resume_journal.close()
            _FIXTURE_RUNTIME = None
            _FIXTURE_LOADER = None
            if dist.is_initialized():
                dist.destroy_process_group()


def _assert_rank0_worker_matches_ddp(worker_model, ddp, *, rank, dist):
    """Check the sole fixture sampler replica without asymmetric rank failure."""
    error = None
    if rank == 0:
        try:
            if worker_model is None:
                raise RuntimeError("rank-zero sampler worker model is missing")
            if _sha_tensor_state(worker_model.state_dict()) != _sha_tensor_state(ddp.state_dict()):
                raise RuntimeError("tiny worker-install ACK differs from learner checkpoint state")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    packet = [error]
    dist.broadcast_object_list(packet, src=0)
    if packet[0] is not None:
        raise RuntimeError(f"rank-zero worker install verification failed: {packet[0]}")


def _assert_ddp_actor_consensus(ddp, *, dist, world_size):
    digest = _sha_tensor_state(ddp.state_dict())
    gathered = [None] * world_size
    dist.all_gather_object(gathered, digest)
    if len(set(gathered)) != 1:
        raise RuntimeError("DDP actor state differs across ranks after a train_step")


def _run_rank0_action(action, *, rank, dist, description):
    """Make coordinator-only fixture work fail symmetrically across Gloo ranks."""
    error = None
    if rank == 0:
        try:
            if action is None:
                raise ValueError("rank zero did not provide the coordinator action")
            action()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    packet = [error]
    dist.broadcast_object_list(packet, src=0)
    if packet[0] is not None:
        raise RuntimeError(f"coordinator action failed ({description}): {packet[0]}")


def _collective_verify_shared_state(trainer, loader, optimizer, scheduler, *, dist, world_size):
    """Validate journal head/ACK/cursor and TT clocks on every DP rank."""
    head = None
    error = None
    try:
        journal = loader.journal
        if journal is None:
            raise RuntimeError("actual DCP manager did not bind the schema-v4 journal")
        head = journal.sampler_policy_head()
        bridge = journal.dcp_bridge_state()
        epoch = journal.meta("epoch")
        ack_epoch = journal.meta("ack_epoch")
        cursor = journal.meta("dispatch_next_update")
        if (bridge["state"] != "ACTIVE" or bridge["step"] != trainer.step
                or bridge["dispatch_next_update"] != trainer.step or cursor != trainer.step):
            raise RuntimeError("durable head, dispatch cursor, and Trainer step differ")
        if ack_epoch != epoch:
            raise RuntimeError("worker-install ACK is not current at the durable head")
        if scheduler.schedulers[0].last_epoch != trainer.step:
            raise RuntimeError("scheduler epoch differs from the Trainer step")
        optimizer.validate_rl_clock(trainer.step)
        if head["policy_revision"] != journal.meta("version"):
            raise RuntimeError("policy head version differs from the journal version")
        if head["actor_weight_sha256"] != journal.meta("weights"):
            raise RuntimeError("policy head actor digest differs from the journal weight digest")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    gathered = [None] * world_size
    dist.all_gather_object(gathered, error)
    failures = [item for item in gathered if item is not None]
    if failures:
        raise RuntimeError("rank-shared journal/clock validation failed: " + " | ".join(failures))
    return head



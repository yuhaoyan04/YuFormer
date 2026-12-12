"""Unrun CPU integration canary: real RLActionTrainer.train_step + schema-v4 DCP.

This is deliberately a method-shell test, not a TorchTitan Trainer constructor
qualification. It uses real RLTitanActor forward/log-prob scoring, the production
NativeActionUpdateRuntime/GRPO objective, GuardedAdamW/LR scheduling, the real
schema-v4 journal adapter and real RLActionDurableCheckpointManager. Synthetic
fixed response tokens/rewards replace an external rollout worker; no KV-cache
sampling, production verifier, or task-quality claim is covered.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import fields, replace
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import importlib.util
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torchtitan.components.optimizer import ParamGroupConfig, LRSchedulersContainer
from torchtitan.trainer import Trainer
from torchtitan.config.configs import DebugConfig

ROOT = Path(__file__).resolve().parents[2]
TT = Path(os.environ.get("TORCHTITAN_SOURCE", str(Path(importlib.util.find_spec("torchtitan").origin).resolve().parents[1]))).resolve()
if not (ROOT / "rl/src/yuformer_rl/durable_rollouts.py").is_file():
    raise RuntimeError("YUFORMER_REPO_ROOT does not identify the project")
if not (TT / "torchtitan/trainer.py").is_file():
    raise RuntimeError("TORCHTITAN_SOURCE does not identify pinned TorchTitan")
sys.path[:0] = [str(ROOT / "rl/backends/torchtitan"), str(ROOT / "rl/src"),
                str(ROOT / "pretrain/backends/torchtitan"), str(ROOT / "model/src"),
                str(ROOT / "sft/src"), str(TT)]

from yuformer_rl.durable_rollouts import (  # noqa: E402
    DispatchLimits, Limits, RolloutJournal, canonical, digest,
)
from yuformer_rl.objectives import GROUPED_ADVANTAGES_FILTER_CONTRACT  # noqa: E402
from yuformer_rl.policy_queue import Rollout  # noqa: E402
from yuformer_rl_ext.actor import RLTitanActor  # noqa: E402
from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader  # noqa: E402
from yuformer_rl_ext.model_registry import model_registry  # noqa: E402
from yuformer_rl_ext.native_distributed_update import ActionMicrobatch  # noqa: E402
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers  # noqa: E402
from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager  # noqa: E402
from yuformer_rl_ext.rl_origin_launcher import (  # noqa: E402
    bind_origin_to_config_factory, load_same_run_origin, make_fresh_origin,
    validate_origin_for_recipe, write_origin_once,
)
from yuformer_rl_ext.rl_production_launcher import _factory_identity  # noqa: E402
from yuformer_rl_ext.tiny_cpu_dcp_installer import TinyCPUQualificationDCPInstaller  # noqa: E402
from yuformer_rl_ext.trainer import RLActionTrainer  # noqa: E402

WORKER = "tiny-synthetic-worker"
RUN_SHA = digest({"test": "tiny-real-trainstep-dcp", "schema": 4})
CHECKPOINT_CONTRACT_SHA = digest({"test": "native-dcp-contract", "version": 1})
DCP_CONTRACT_SHA = digest({"test": "schema-v4-dcp-bridge", "version": 1})
SOURCE_SHA = digest({"test": "fixed-token-synthetic-source", "version": 1})
SAMPLER_SHA = digest({"test": "fixed-token-synthetic-sampler", "version": 1})
MODEL_CONFIG_SHA = digest({"test": "tiny-yuformer-config", "version": 1})
REWARD_SHA = digest({"test": "response-first-token-parity-reward", "version": 1})
ATTESTATION_SHA = digest({"test": "synthetic-fixture-attestation", "version": 1})
TRAINER_INCARNATION = "tiny-method-shell"
WORKER_INCARNATION = "tiny-fixture-worker"
BASE_WEIGHT_SHA = digest({"test": "external-tiny-seed"})
PROMPT_TOKEN_SHA = digest({"test": "fixed-prompt-1-2"})
PROMPT = (1, 2)
RESPONSES = ((4, 0), (7, 0))  # EOS id 0 is a scored response target.


def _model_config(tmp_path: Path) -> Path:
    path = tmp_path / "tiny-yuformer.json"
    # The model's checked-in registry loader accepts YAML/JSON-compatible text.
    path.write_text(json.dumps({"presets": {"tiny": {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_layers": 1, "num_heads": 4, "num_kv_heads": 2, "max_seq_len": 16,
        "window_size": 4, "attention_every": 1, "rope_percent": 0.5,
        "qk_norm": True, "attention_output_gate": True, "tie_word_embeddings": True,
    }}}), encoding="utf-8")
    return path


def _score_response(actor: RLTitanActor, response: tuple[int, ...]) -> tuple[float, ...]:
    full = torch.tensor([[*PROMPT, *response]], dtype=torch.long)
    inputs = {
        "input_ids": full[:, :-1],
        "next_token_ids": full[:, 1:].clone(),
        "response_mask": torch.tensor([[False, True, True]], dtype=torch.bool),
        "attention_mask": torch.ones((1, 3), dtype=torch.bool),
    }
    was_training = actor.training
    actor.eval()
    try:
        with torch.no_grad():
            scores = actor(**inputs)[0, 1:]
        return tuple(float(item) for item in scores.tolist())
    finally:
        actor.train(was_training)


def _open_journal(directory: Path, *, dp_rank: int) -> RolloutJournal:
    dispatch_limits = DispatchLimits(
        groups_per_window=1, max_scored_per_window=1, max_replacements_per_window=0,
        max_action_tokens_per_window=8, max_scored_groups_total=4,
        max_replacements_total=1, max_action_tokens_total=32, max_windows_total=4,
        max_dispatch_events=128,
    )
    return RolloutJournal(
        directory, run_sha256=RUN_SHA, checkpoint_contract_sha256=CHECKPOINT_CONTRACT_SHA,
        workers=[WORKER], base_version=0, base_weight_sha256=BASE_WEIGHT_SHA,
        limits=Limits(group_size=2, max_response_tokens=2, vocab_size=64,
            eos_token_id=0, max_live_groups=4, max_live_tokens=32,
            max_live_payload_bytes=1 << 20, max_blob_bytes=1 << 20,
            max_total_tasks=8, max_attempts=2),
        coordinator=(dp_rank == 0), sampler_contract_sha256=SAMPLER_SHA,
        model_config_sha256=MODEL_CONFIG_SHA, trainer_incarnation=TRAINER_INCARNATION,
        reward_contract_sha256=REWARD_SHA,
        dispatch_contract_sha256=digest(GROUPED_ADVANTAGES_FILTER_CONTRACT),
        dispatch_limits=dispatch_limits,
        dcp_checkpoint_contract_sha256=DCP_CONTRACT_SHA,
        window_source_identity=SOURCE_SHA,
    )


def _complete_group(loader, actor: RLTitanActor, *, update_index: int) -> None:
    journal = loader.journal
    assert journal is not None and journal.owner
    seed = 9000 + update_index
    task_id = digest({"run": RUN_SHA, "update": update_index, "seed": seed})
    journal.enqueue(task_id, prompt_id=f"tiny-prompt-{update_index}",
        prompt_token_sha256=PROMPT_TOKEN_SHA, seed=seed, max_new_tokens=2,
        group_size=2, source_cursor_sha256=digest({"cursor": update_index, "source": SOURCE_SHA}))
    binding = journal.worker_binding(WORKER)
    head = journal.sampler_policy_head()
    lease = journal.claim(WORKER, version=journal.meta("version"), weights=journal.meta("weights"),
        worker_incarnation=binding["incarnation"], worker_sync_epoch=binding["sync_epoch"],
        policy_head_sha256=head["policy_head_sha256"], sampler_contract_sha256=SAMPLER_SHA)
    assert lease is not None
    spec = lease["spec"]
    rollouts = []
    for index, response in enumerate(RESPONSES):
        # Synthetic fixed-token worker: reward is 1 for even first response id,
        # 0 for odd. Behavior log-probabilities are measured by the real actor
        # at the current journal policy, never hand-entered gradients/logps.
        reward = float(response[0] % 2 == 0)
        rollouts.append(Rollout(
            prompt_id=spec["prompt_id"], rollout_id=f"{task_id}:{index}",
            policy_version=spec["policy_version"], weight_sha256=spec["weight_sha256"],
            response_ids=response, behavior_logprobs=_score_response(actor, response),
            reward=reward, terminated=True,
        ))
    sampler_state = {
        "schema_version": 2, "task_id": spec["task_id"],
        "prompt_token_sha256": spec["prompt_token_sha256"], "sampling_seed": spec["seed"],
        "group_size": spec["group_size"], "max_new_tokens": spec["max_new_tokens"],
        "journal_epoch": spec["journal_epoch"], "policy_head_sha256": spec["policy_head_sha256"],
        "policy_version": spec["policy_version"], "weight_sha256": spec["weight_sha256"],
        "sampler_contract_sha256": spec["sampler_contract_sha256"],
        "model_config_sha256": spec["model_config_sha256"],
        "reward_contract_sha256": spec["reward_contract_sha256"],
        "trainer_incarnation": spec["trainer_incarnation"],
        "member_action_counts": [2, 2], "member_terminated": [True, True],
        "member_truncated": [False, False],
    }
    assert journal.complete(lease, rollouts, sampler_state=sampler_state)


def _window_builder(*, groups, **_kwargs):
    rows = [rollout for group in groups for rollout in group]
    if len(rows) != 2:
        raise ValueError("tiny fixture expects one complete two-response group")
    rewards = torch.tensor([float(row.reward) for row in rows], dtype=torch.float32)
    advantages = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-6)
    input_ids, next_ids, masks, old_logp = [], [], [], []
    for row in rows:
        full = [*PROMPT, *row.response_ids]
        input_ids.append(full[:-1]); next_ids.append(full[1:])
        masks.append([False, True, True])
        old_logp.append([0.0, *row.behavior_logprobs])
    actor_inputs = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "next_token_ids": torch.tensor(next_ids, dtype=torch.long),
        "response_mask": torch.tensor(masks, dtype=torch.bool),
        "attention_mask": torch.ones((2, 3), dtype=torch.bool),
    }
    behavior = torch.tensor(old_logp, dtype=torch.float32)
    return (ActionMicrobatch(actor_inputs=actor_inputs, behavior_logp=behavior,
        advantages=advantages, reference_logp=behavior.clone()),)


class _FixtureMetrics:
    """Only the logging sink is adapted; it never substitutes training math."""
    def __init__(self):
        self.ntokens_since_last_log = 0
        self.data_loading_times = []
    def should_log(self, _step):
        return False




_ACTIVE_FIXTURE = {}

def _journal_factory(*, trainer, dp_rank, dp_world_size, **_kwargs):
    if dp_world_size != 1:
        raise ValueError("tiny fixture is single-rank only")
    return _open_journal(Path(_ACTIVE_FIXTURE["root"]) / "journal", dp_rank=dp_rank)

def _candidate_provider(**_kwargs):
    return None

def _actor_weight_digest_factory(*, trainer):
    return _digest_model(trainer.model_parts[0])

def _worker_incarnation_provider(**_kwargs):
    return {WORKER: WORKER_INCARNATION}

def _checkpoint_installer(**kwargs):
    loader = _ACTIVE_FIXTURE["loader"]
    installer = TinyCPUQualificationDCPInstaller(
        journal=loader.journal, worker_models={WORKER: _ACTIVE_FIXTURE["worker_actor"]},
        max_parameter_bytes=64 << 20,
    )
    return installer(**kwargs)


def _fixture_run_origin(run_root: Path, *, model_config_path: Path, run_intent: str):
    """Use the producer/manifest API with explicitly synthetic test identities."""
    selector = f"{__name__}:_make_context"
    factory_identity = _factory_identity(selector, ())
    if run_intent == "new_run":
        origin = make_fresh_origin(
            model_config_path=model_config_path,
            source_attestation_sha256=SOURCE_SHA,
            training_seed=11037,
            initial_load_path=None,
            model_only=False,
            hf_load=False,
        )
        origin = bind_origin_to_config_factory(
            origin, selector=selector, identity_sha256=factory_identity)
        origin = validate_origin_for_recipe(origin.manifest,
            run_intent=run_intent,
            model_config_path=model_config_path,
            source_attestation_sha256=SOURCE_SHA,
            training_seed=11037,
            config_factory_selector=selector,
            config_factory_identity_sha256=factory_identity)
        write_origin_once(run_root, origin)
        return origin
    if run_intent == "same_run_resume":
        origin = load_same_run_origin(run_root,
            source_attestation_sha256=SOURCE_SHA,
            model_config_path=model_config_path)
        return validate_origin_for_recipe(origin.manifest,
            run_intent=run_intent,
            model_config_path=model_config_path,
            source_attestation_sha256=SOURCE_SHA,
            training_seed=11037,
            config_factory_selector=selector,
            config_factory_identity_sha256=factory_identity)
    raise ValueError("tiny DCP fixture requires explicit new_run or same_run_resume intent")


def _make_context(tmp_path: Path, *, run_intent: str):
    torch.manual_seed(11037)
    model_path = _model_config(tmp_path.parent)
    origin = _fixture_run_origin(tmp_path, model_config_path=model_path, run_intent=run_intent)
    spec = model_registry("tiny", str(model_path), logprob_chunk_tokens=3,
        checkpoint_projection=False)
    actor = RLTitanActor(spec.model)
    actor.train()
    worker_actor = copy.deepcopy(actor).eval()
    opt_config = RLClockedGuardedOptimizers.Config(
        implementation="for-loop",
        param_groups=[ParamGroupConfig(pattern=r".*", optimizer_name="AdamW",
            optimizer_kwargs={"lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8,
                              "weight_decay": 0.0})],
    )
    optimizers = RLClockedGuardedOptimizers(opt_config, model_parts=[actor])
    scheduler_config = LRSchedulersContainer.Config(
        warmup_steps=0, total_steps=4, decay_type="cosine", min_lr_factor=0.1,
    )
    schedulers = scheduler_config.build(optimizers=optimizers, training_steps=4)
    builder_sha = ATTESTATION_SHA
    checkpoint_folder = str((tmp_path / "checkpoints" / "rl-dcp").resolve())
    _ACTIVE_FIXTURE.clear()
    _ACTIVE_FIXTURE.update(root=tmp_path, worker_actor=worker_actor)
    loader_config = JournalActionWindowDataLoader.Config(
        sampler_mode="legacy_callbacks",
        window_source_identity=SOURCE_SHA,
        journal_factory=f"{__name__}:_journal_factory",
        window_builder=f"{__name__}:_window_builder",
        candidate_provider=f"{__name__}:_candidate_provider",
        groups_per_window=1, gradient_accumulation_steps=1,
        ready_timeout_seconds=2.0, poll_interval_seconds=0.01,
        resume_context_factory=f"{__name__}:_journal_factory",
        checkpoint_installer=f"{__name__}:_checkpoint_installer",
        actor_weight_digest_factory=f"{__name__}:_actor_weight_digest_factory",
        worker_incarnation_provider=f"{__name__}:_worker_incarnation_provider",
        builder_attestation_sha256=builder_sha,
        dcp_checkpoint_contract_sha256=DCP_CONTRACT_SHA,
        checkpoint_root=checkpoint_folder,
    )
    loader = loader_config.build(dp_world_size=1, dp_rank=0, seq_len=3, local_batch_size=2)
    _ACTIVE_FIXTURE["loader"] = loader
    checkpoint_config = RLActionDurableCheckpointManager.Config(
        enable=True, folder=checkpoint_folder, interval=1, initial_load_path=None,
        initial_load_model_only=False,
        enable_first_step_checkpoint=True, last_save_model_only=False,
        keep_latest_k=0, async_mode="disabled",
        dcp_checkpoint_contract_sha256=DCP_CONTRACT_SHA,
        builder_attestation_sha256=builder_sha, run_intent=run_intent,
        run_origin_kind=origin.manifest.origin_kind,
        run_origin_manifest_sha256=origin.manifest.sha256,
        expected_parent_weight_sha256_by_rank_json=json.dumps(
            origin.expected_parent_weights, sort_keys=True, separators=(",", ":"), allow_nan=False),
        load_step=-1,
    )
    base = Trainer.Config()
    values = {item.name: getattr(base, item.name) for item in fields(Trainer.Config)}
    values.update(
        model_spec=spec,
        dataloader=loader_config,
        optimizer=opt_config,
        lr_scheduler=scheduler_config,
        training=replace(base.training, steps=3, max_norm=1.0, local_batch_size=2,
                         disable_cuda_graphs=True),
        checkpoint=checkpoint_config,
        parallelism=replace(base.parallelism, data_parallel_replicate_degree=1,
                            data_parallel_shard_degree=1, tensor_parallel_degree=1,
                            context_parallel_degree=1, pipeline_parallel_degree=1,
                            expert_parallel_degree=1),
        hf_assets_path=str(tmp_path.parent),
        debug=DebugConfig(seed=11037),
    )
    config = RLActionTrainer.Config(**values,
        rl_identity=digest({"test": "tiny-rl-identity"}),
        window_source_identity=SOURCE_SHA,
        run_origin_identity_sha256=origin.attestation().sha256,
    )  # Empty builder seal is intentional: this is not a production constructor.
    trainer = object.__new__(RLActionTrainer)
    trainer.config = config
    trainer.step = 0
    trainer.ntokens_seen = 0
    trainer._rl_terminal = False
    trainer._rl_action_tokens_seen_global = 0
    trainer._rl_prefetched_fetched = None
    trainer.model_parts = [actor]
    trainer.optimizers = optimizers
    trainer.lr_schedulers = schedulers
    trainer.dataloader = loader
    trainer.device = torch.device("cpu")
    trainer.gradient_accumulation_steps = 1
    trainer.parallel_dims = SimpleNamespace(
        dp_enabled=False, tp_enabled=False, cp_enabled=False, pp_enabled=False,
        ep_enabled=False, non_data_parallel_size=1,
    )
    trainer.train_context = nullcontext
    trainer.metrics_processor = _FixtureMetrics()
    manager = RLActionDurableCheckpointManager(
        config=checkpoint_config, dataloader=loader, model_parts=[actor],
        optimizers=optimizers, lr_schedulers=schedulers,
        states={"train_state": trainer}, sd_adapter=None,
        base_folder="",
    )
    trainer.checkpointer = manager
    assert manager._rl_run_origin_kind == origin.manifest.origin_kind
    assert manager._rl_run_origin_manifest_sha256 == origin.manifest.sha256
    assert manager._rl_expected_parent_weight_sha256_by_rank == origin.expected_parent_weights == {}
    assert config.run_origin_identity_sha256 == origin.attestation().sha256
    return trainer, actor, worker_actor, optimizers, schedulers, loader, manager


def _digest_model(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().contiguous()
        h.update(canonical({"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)}))
        h.update(tensor.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _finish(manager, loader, active_contexts):
    # Remove the pair before attempting cleanup so a partially failing close
    # is not accidentally repeated from the outer finally block.
    active_contexts[:] = [item for item in active_contexts
        if not (item[0] is manager and item[1] is loader)]
    close_error = None
    try:
        manager.close()
    except BaseException as exc:
        close_error = exc
    journal = loader.journal or loader._resume_journal
    try:
        if journal is not None:
            journal.close()
    except BaseException as exc:
        if close_error is None:
            close_error = exc
        elif hasattr(close_error, "add_note"):
            close_error.add_note(f"journal cleanup also failed: {type(exc).__name__}: {exc}")
    finally:
        loader.journal = None
        loader._resume_journal = None
    if close_error is not None:
        raise close_error


def _cleanup_active_contexts(active_contexts):
    errors = []
    while active_contexts:
        manager, loader = active_contexts[-1]
        try:
            _finish(manager, loader, active_contexts)
        except BaseException as exc:
            errors.append(exc)
    if errors:
        primary = errors[0]
        for exc in errors[1:]:
            if hasattr(primary, "add_note"):
                primary.add_note(f"additional cleanup failure: {type(exc).__name__}: {exc}")
        raise primary


def _one_real_update(trainer, actor, worker_actor, loader, manager,
        *, update_index):
    _complete_group(loader, actor, update_index=update_index)
    assert trainer.should_continue_training()
    used_lrs = [float(group["lr"]) for inner in trainer.optimizers.optimizers
        for group in inner.param_groups]
    assert used_lrs and all(math.isclose(lr, _expected_lr(update_index), rel_tol=0, abs_tol=1e-12)
        for lr in used_lrs)
    # TorchTitan Trainer.train increments step after the loop guard and before
    # entering train_step. This explicit transition reproduces that ordering;
    # it does not call or claim the full Trainer.train constructor/loop.
    trainer.step += 1
    trainer.train_step(None)  # production RLActionTrainer method, real actor/loss/backward/optimizer
    assert manager.save(trainer.step, last_step=False)
    state = loader.journal.dcp_bridge_state()
    assert state["state"] == "ACTIVE" and state["dispatch_next_update"] == update_index + 1
    # Config.build resolves checkpoint_installer to a callable stored on the
    # loader; the concrete worker model belongs to this fixture context.
    assert _digest_model(worker_actor) == _digest_model(trainer.model_parts[0])
    assert trainer.step == trainer.lr_schedulers.schedulers[0].last_epoch
    next_lrs = [float(group["lr"]) for inner in trainer.optimizers.optimizers
        for group in inner.param_groups]
    assert next_lrs and all(math.isclose(lr, _expected_lr(update_index + 1), rel_tol=0, abs_tol=1e-12)
        for lr in next_lrs)


def _expected_lr(epoch: int) -> float:
    # Pinned TorchTitan v0.3 cosine: warmup=0, total=decay=4 gives one
    # virtual stable step, then progress=epoch/4, scaled to [0.1, 1].
    if epoch < 1:
        factor = 1.0
    else:
        factor = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * epoch / 4.0))
    return 1e-3 * factor


def _optimizer_snapshot(optimizer, model):
    names = {id(p): n for n, p in model.named_parameters()}
    rows = {}
    for inner in optimizer.optimizers:
        for group in inner.param_groups:
            for p in group["params"]:
                state = inner.state[p]
                rows[names[id(p)]] = {
                    key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
                    for key, value in state.items()
                }
    return rows


def _assert_snapshot_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for name in actual:
        assert actual[name].keys() == expected[name].keys()
        for key, value in actual[name].items():
            wanted = expected[name][key]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, wanted, rtol=0, atol=0)
            else:
                assert value == wanted


def test_real_train_step_schema4_dcp_resume_matches_uninterrupted_two_updates(tmp_path):
    """Actual actor/GRPO update -> baseline/step DCP -> fresh restore -> continuation."""
    assert not torch.cuda.is_available(), "CPU-only qualification; run with CUDA hidden"
    assert not dist.is_initialized()
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    active_contexts = []
    try:
        continuous = tmp_path / "continuous"
        resumed = tmp_path / "resumed"
        continuous.mkdir(); resumed.mkdir()

        trainer, actor, worker_actor, optim, sched, loader, manager = _make_context(continuous, run_intent="new_run")
        active_contexts.append((manager, loader))
        assert manager.load() is True  # real step-0 native DCP baseline and worker install ACK
        _one_real_update(trainer, actor, worker_actor, loader, manager, update_index=0)
        _one_real_update(trainer, actor, worker_actor, loader, manager, update_index=1)
        expected_model = {k: v.detach().clone() for k, v in actor.state_dict().items()}
        expected_optim = _optimizer_snapshot(optim, actor)
        expected_rng = torch.random.get_rng_state().clone()
        expected_cursor = loader.journal.dcp_bridge_state()
        expected_action_tokens = trainer._rl_action_tokens_seen_global
        expected_version = loader.journal.meta("version")
        expected_head = loader.journal.sampler_policy_head()
        _finish(manager, loader, active_contexts)

        trainer, actor, worker_actor, optim, sched, loader, manager = _make_context(resumed, run_intent="new_run")
        active_contexts.append((manager, loader))
        assert manager.load() is True
        _one_real_update(trainer, actor, worker_actor, loader, manager, update_index=0)
        _finish(manager, loader, active_contexts)

        trainer, actor, worker_actor, optim, sched, loader, manager = _make_context(resumed, run_intent="same_run_resume")
        active_contexts.append((manager, loader))
        assert manager.load() is True  # schema-v4 journal recovery + real DCP restore/install ACK
        assert trainer.step == 1 and loader.journal.meta("dispatch_next_update") == 1
        _one_real_update(trainer, actor, worker_actor, loader, manager, update_index=1)
        assert trainer.step == 2
        for key, value in actor.state_dict().items():
            torch.testing.assert_close(value, expected_model[key], rtol=0, atol=0)
        _assert_snapshot_equal(_optimizer_snapshot(optim, actor), expected_optim)
        assert sched.schedulers[0].last_epoch == 2
        assert trainer._rl_action_tokens_seen_global == expected_action_tokens
        final_cursor = loader.journal.dcp_bridge_state()
        assert final_cursor["state"] == expected_cursor["state"] == "ACTIVE"
        assert final_cursor["dispatch_next_update"] == expected_cursor["dispatch_next_update"] == 2
        assert loader.journal.meta("version") == expected_version
        actual_head = loader.journal.sampler_policy_head()
        assert actual_head["journal_epoch"] > expected_head["journal_epoch"]
        assert actual_head["policy_head_sha256"] != expected_head["policy_head_sha256"]
        assert loader.journal.meta("policy_head_sha256") == actual_head["policy_head_sha256"]
        for field in ("policy_revision", "actor_weight_sha256", "model_config_sha256", "sampler_contract_sha256"):
            assert actual_head[field] == expected_head[field]
        assert torch.equal(torch.random.get_rng_state(), expected_rng)
        _finish(manager, loader, active_contexts)
    finally:
        try:
            _cleanup_active_contexts(active_contexts)
        except BaseException as cleanup_error:
            # When cleanup runs during another exception's propagation, keep
            # that original failure and attach cleanup failure details.
            primary_error = cleanup_error.__context__
            if primary_error is None:
                raise
            if hasattr(primary_error, "add_note"):
                primary_error.add_note(
                    f"fixture cleanup failed: {type(cleanup_error).__name__}: {cleanup_error}"
                )
        finally:
            dist.destroy_process_group()

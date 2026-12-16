"""Unrun CPU method-shell canary: cached worker -> schema-4 ACK -> real GRPO.

This is deliberately a method-shell test, not a TorchTitan Trainer constructor
qualification. It uses real RLTitanActor forward/log-prob scoring, the production
NativeActionUpdateRuntime/GRPO objective, GuardedAdamW/LR scheduling, the real
schema-v4 journal adapter and real RLActionDurableCheckpointManager. A spawned
CPU worker uses the real cached sampler; its tiny reward remains synthetic and
is not a verifier-truth or task-quality claim.
"""
from __future__ import annotations

import asyncio
from contextlib import closing, nullcontext
from dataclasses import fields, replace
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import importlib.util
from types import SimpleNamespace

import torch
import torch.distributed as dist
import pytest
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
                str(ROOT / "sft/src"), str(ROOT / "rl/tests"), str(TT)]

from yuformer_rl.durable_rollouts import (  # noqa: E402
    DispatchLimits, Limits, RolloutAdmissionFenced, RolloutJournal, canonical, digest,
)
from yuformer_rl.objectives import GROUPED_ADVANTAGES_FILTER_CONTRACT  # noqa: E402
from yuformer_rl.online_training import (  # noqa: E402
    NativeRolloutWorker, StaleLease, reward_callable_identity, weight_digest,
)
from yuformer_rl.policy_queue import Rollout  # noqa: E402
from yuformer_rl.schema4_sampler_pool import Schema4SamplerPoolConfig, WorkerFactoryPin  # noqa: E402
from yuformer_rl.tensor_cached_sampler import (  # noqa: E402
    PolicyHead, SAMPLER_CONTRACT_SHA256, WorkerBinding, model_config_sha256,
)
from yuformer_rl.schema4_sampler_worker import (  # noqa: E402
    DCPInstallRefused, _ADMISSION_FENCED, _process_once_or_wait_for_install,
    _worker_service_mode,
)
import schema4_sampler_test_factories as sampler_factories  # noqa: E402
from yuformer_rl_ext.actor import RLTitanActor  # noqa: E402
from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader  # noqa: E402
from yuformer_rl_ext.model_registry import model_registry  # noqa: E402
from yuformer_rl_ext.native_distributed_update import ActionMicrobatch  # noqa: E402
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers  # noqa: E402
from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager  # noqa: E402
from yuformer_rl_ext.rl_dcp_checkpoint import _verify_generation  # noqa: E402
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
SAMPLER_SHA = SAMPLER_CONTRACT_SHA256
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
    path.write_text(json.dumps({"presets": {"tiny": _tiny_model_config_dict()}}), encoding="utf-8")
    return path


def _tiny_model_config_dict():
    return {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_layers": 1, "num_heads": 4, "num_kv_heads": 2, "max_seq_len": 16,
        "window_size": 4, "attention_every": 1, "rope_percent": 0.5,
        "qk_norm": True, "attention_output_gate": True, "tie_word_embeddings": True,
    }


def _score_response(actor: RLTitanActor, response: tuple[int, ...]) -> tuple[float, ...]:
    if not response:
        raise ValueError("generated response must contain at least one action token")
    full = torch.tensor([[*PROMPT, *response]], dtype=torch.long)
    input_width = len(full[0]) - 1
    response_width = len(response)
    inputs = {
        "input_ids": full[:, :-1],
        "next_token_ids": full[:, 1:].clone(),
        "response_mask": torch.tensor([[False] * (len(PROMPT) - 1)
            + [True] * response_width], dtype=torch.bool),
        "attention_mask": torch.ones((1, input_width), dtype=torch.bool),
    }
    was_training = actor.training
    actor.eval()
    try:
        with torch.no_grad():
            scores = actor(**inputs)[0, len(PROMPT) - 1:]
        return tuple(float(item) for item in scores.tolist())
    finally:
        actor.train(was_training)


def _open_journal(directory: Path, *, dp_rank: int) -> RolloutJournal:
    model_sha = _ACTIVE_FIXTURE.get("model_config_sha", MODEL_CONFIG_SHA)
    reward_sha = _ACTIVE_FIXTURE.get("reward_sha", REWARD_SHA)
    dispatch_limits = DispatchLimits(
        groups_per_window=1, max_scored_per_window=17, max_replacements_per_window=16,
        max_action_tokens_per_window=132, max_scored_groups_total=68,
        max_replacements_total=32, max_action_tokens_total=512, max_windows_total=4,
        max_dispatch_events=512,
    )
    return RolloutJournal(
        directory, run_sha256=RUN_SHA, checkpoint_contract_sha256=CHECKPOINT_CONTRACT_SHA,
        workers=[WORKER], base_version=0, base_weight_sha256=BASE_WEIGHT_SHA,
        limits=Limits(group_size=2, max_response_tokens=2, vocab_size=64,
            eos_token_id=0, max_live_groups=4, max_live_tokens=32,
            max_live_payload_bytes=1 << 20, max_blob_bytes=1 << 20,
            max_total_tasks=64, max_attempts=2),
        coordinator=(dp_rank == 0), sampler_contract_sha256=SAMPLER_SHA,
        model_config_sha256=model_sha, trainer_incarnation=TRAINER_INCARNATION,
        reward_contract_sha256=reward_sha,
        dispatch_contract_sha256=digest(GROUPED_ADVANTAGES_FILTER_CONTRACT),
        dispatch_limits=dispatch_limits,
        dcp_checkpoint_contract_sha256=DCP_CONTRACT_SHA,
        window_source_identity=SOURCE_SHA,
    )


def _pack_response_rows(rows):
    """Build right-padded next-token tensors; only generated tokens are actions."""
    if not rows or any(not row.response_ids for row in rows):
        raise ValueError("complete response rows must contain generated action tokens")
    response_width = max(len(row.response_ids) for row in rows)
    input_width = len(PROMPT) + response_width - 1
    input_ids, next_ids, action_masks, attention_masks, behavior = [], [], [], [], []
    for row in rows:
        response = tuple(row.response_ids)
        response_lp = tuple(row.behavior_logprobs)
        if len(response_lp) != len(response):
            raise ValueError("behavior log-probabilities must cover every generated token")
        full = [*PROMPT, *response]
        real_input = full[:-1]
        real_targets = full[1:]
        real_input_width = len(real_input)
        pad = input_width - real_input_width
        if pad < 0:
            raise AssertionError("right-padding budget underflow")
        input_ids.append(real_input + [0] * pad)
        next_ids.append(real_targets + [0] * pad)
        action_masks.append([False] * (len(PROMPT) - 1)
            + [True] * len(response) + [False] * pad)
        attention_masks.append([True] * real_input_width + [False] * pad)
        behavior.append([0.0] * (len(PROMPT) - 1) + list(response_lp) + [0.0] * pad)
    actor_inputs = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "next_token_ids": torch.tensor(next_ids, dtype=torch.long),
        "response_mask": torch.tensor(action_masks, dtype=torch.bool),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.bool),
    }
    return actor_inputs, torch.tensor(behavior, dtype=torch.float32)


def _window_builder(*, groups, **_kwargs):
    rows = [rollout for group in groups for rollout in group]
    if len(rows) != 2:
        raise ValueError("tiny fixture expects one complete two-response group")
    actor = _ACTIVE_FIXTURE["trainer"].model_parts[0]
    for row in rows:
        teacher_forced = _score_response(actor, row.response_ids)
        torch.testing.assert_close(torch.tensor(row.behavior_logprobs),
            torch.tensor(teacher_forced), rtol=2e-4, atol=2e-4)
    rewards = torch.tensor([float(row.reward) for row in rows], dtype=torch.float32)
    advantages = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-6)
    actor_inputs, behavior = _pack_response_rows(rows)
    return (ActionMicrobatch(actor_inputs=actor_inputs, behavior_logp=behavior,
        advantages=advantages, reference_logp=behavior.clone()),)


def test_variable_length_early_eos_is_action_and_right_padding_is_not():
    """EOS generated at one-token length is scored; same ID in pad is masked."""
    rows = [
        Rollout("p", "r0", 0, "a" * 64, (4, 0), (-0.5, -0.25), 1.0, True),
        Rollout("p", "r1", 0, "a" * 64, (0,), (-0.75,), 0.0, True),
    ]
    inputs, behavior = _pack_response_rows(rows)
    assert inputs["input_ids"].tolist() == [[1, 2, 4], [1, 2, 0]]
    assert inputs["next_token_ids"].tolist() == [[2, 4, 0], [2, 0, 0]]
    assert inputs["response_mask"].tolist() == [[False, True, True], [False, True, False]]
    assert inputs["attention_mask"].tolist() == [[True, True, True], [True, True, False]]
    assert behavior.tolist() == [[0.0, -0.5, -0.25], [0.0, -0.75, 0.0]]
    assert int(inputs["response_mask"].sum()) == 3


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
    """Deterministic fixture source with separate first-draw/refill domains.

    The phase bit belongs in every immutable retry identity component. The
    journal intentionally rejects reuse of one task ID for a changed request.
    """
    ordinal = _kwargs["replacement_ordinal"]
    update_index = _kwargs["update_index"]
    phase = "replacement" if _kwargs["replacement_required"] else "initial"
    phase_seed = 32 if phase == "replacement" else 0
    seed = 9000 + update_index * 100 + phase_seed + ordinal
    task_id = digest({"run": RUN_SHA, "update": update_index, "phase": phase,
        "ordinal": ordinal, "seed": seed})
    prompt_id = f"tiny-prompt-{update_index}-{phase}-{ordinal}"
    return {
        "task_id": task_id, "prompt_id": prompt_id,
        "prompt_token_sha256": hashlib.sha256(canonical(list(PROMPT))).hexdigest(),
        "seed": seed, "max_new_tokens": 2, "group_size": 2,
        "source_cursor_sha256": digest({"source": SOURCE_SHA, "update": update_index,
            "phase": phase, "ordinal": ordinal}),
    }


def test_initial_and_replacement_candidates_have_separate_retry_domains():
    common = {
        "window_id": "window-fixture", "update_index": 2,
        "journal_epoch": 1, "policy_head_sha256": "a" * 64,
        "replacement_ordinal": 0, "accepted_groups": 0,
        "remaining_groups": 1, "remaining_seconds": 1.0,
    }
    initial = _candidate_provider(**common, replacement_required=False)
    retry = _candidate_provider(**common, replacement_required=True)
    repeated_retry = _candidate_provider(**common, replacement_required=True)
    assert initial["task_id"] != retry["task_id"]
    assert initial["seed"] != retry["seed"]
    assert initial["source_cursor_sha256"] != retry["source_cursor_sha256"]
    assert initial["prompt_id"] != retry["prompt_id"]
    assert repeated_retry == retry

def _actor_weight_digest_factory(*, trainer):
    return _digest_model(trainer.model_parts[0])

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
    model_sha = model_config_sha256(actor.core)
    reward_sha = reward_callable_identity(sampler_factories.reward_function)
    assert reward_sha is not None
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
    _ACTIVE_FIXTURE.update(root=tmp_path, model_config_sha=model_sha, reward_sha=reward_sha)
    worker_journal_config = {
        "directory": str((tmp_path / "journal").resolve()),
        "run_sha256": RUN_SHA, "checkpoint_contract_sha256": CHECKPOINT_CONTRACT_SHA,
        "workers": [WORKER], "base_version": 0, "base_weight_sha256": BASE_WEIGHT_SHA,
        "limits": {"group_size": 2, "max_response_tokens": 2, "vocab_size": 64,
            "eos_token_id": 0, "max_live_groups": 4, "max_live_tokens": 32,
            "max_live_payload_bytes": 1 << 20, "max_blob_bytes": 1 << 20,
            "max_total_tasks": 64, "max_attempts": 2},
        "sampler_contract_sha256": SAMPLER_SHA, "model_config_sha256": model_sha,
        "trainer_incarnation": TRAINER_INCARNATION, "reward_contract_sha256": reward_sha,
        "dispatch_contract_sha256": digest(GROUPED_ADVANTAGES_FILTER_CONTRACT),
        "dispatch_limits": {"groups_per_window": 1, "max_scored_per_window": 17,
            "max_replacements_per_window": 16, "max_action_tokens_per_window": 132,
            "max_scored_groups_total": 68, "max_replacements_total": 32,
            "max_action_tokens_total": 512, "max_windows_total": 4,
            "max_dispatch_events": 512},
        "dcp_checkpoint_contract_sha256": DCP_CONTRACT_SHA,
        "window_source_identity": SOURCE_SHA,
    }
    factory_pin = WorkerFactoryPin(
        selector="schema4_sampler_test_factories:worker_journal_factory",
        module_file_sha256="3cb948ebc4517716de0ed1022cf3a52c72608450af36997801c11e2ecd110026")
    model_pin = WorkerFactoryPin(
        selector="schema4_sampler_test_factories:worker_model_factory",
        module_file_sha256="3cb948ebc4517716de0ed1022cf3a52c72608450af36997801c11e2ecd110026")
    prompt_pin = WorkerFactoryPin(
        selector="schema4_sampler_test_factories:prompt_resolver",
        module_file_sha256="3cb948ebc4517716de0ed1022cf3a52c72608450af36997801c11e2ecd110026")
    reward_pin = WorkerFactoryPin(
        selector="schema4_sampler_test_factories:reward_function",
        module_file_sha256="3cb948ebc4517716de0ed1022cf3a52c72608450af36997801c11e2ecd110026")
    pool_config = Schema4SamplerPoolConfig(
        worker_ids=(WORKER,), journal_factory=factory_pin, model_factory=model_pin,
        prompt_resolver=prompt_pin, reward_function=reward_pin,
        worker_journal_config_json=canonical(worker_journal_config).decode(),
        model_config_json=canonical(_tiny_model_config_dict()).decode(),
        group_size=2, max_new_tokens=2, eos_token_id=0,
        sampler_max_group_size=2, sampler_max_prompt_tokens=8,
        sampler_max_new_tokens=2, sampler_max_group_action_tokens=8,
        sampler_max_estimated_kv_bytes=1 << 20, sampler_max_output_buffer_bytes=1 << 20,
        lease_seconds=30, rpc_timeout_seconds=10.0, child_start_timeout_seconds=30.0,
        child_stop_timeout_seconds=10.0, max_install_state_bytes=64 << 20)
    pool_json = canonical(pool_config.identity_dict()).decode()
    loader_config = JournalActionWindowDataLoader.Config(
        sampler_mode="owned_pool",
        window_source_identity=SOURCE_SHA,
        journal_factory=f"{__name__}:_journal_factory",
        window_builder=f"{__name__}:_window_builder",
        candidate_provider=f"{__name__}:_candidate_provider",
        groups_per_window=1, gradient_accumulation_steps=1,
        ready_timeout_seconds=2.0, poll_interval_seconds=0.01,
        resume_context_factory=f"{__name__}:_journal_factory",
        actor_weight_digest_factory=f"{__name__}:_actor_weight_digest_factory",
        sampler_pool_factory="yuformer_rl.schema4_sampler_pool:build_schema4_sampler_pool",
        sampler_pool_config_json=pool_json,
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
    _ACTIVE_FIXTURE["trainer"] = trainer
    assert manager._rl_run_origin_kind == origin.manifest.origin_kind
    assert manager._rl_run_origin_manifest_sha256 == origin.manifest.sha256
    assert manager._rl_expected_parent_weight_sha256_by_rank == origin.expected_parent_weights == {}
    assert config.run_origin_identity_sha256 == origin.attestation().sha256
    return trainer, actor, optimizers, schedulers, loader, manager


def _digest_model(model: torch.nn.Module) -> str:
    # Use the same named-tensor digest contract as the live trainer/journal.
    # The former fixture-only canonical-JSON header was not production-compatible.
    return weight_digest(model)


def _adam_step_vector(trainer):
    steps = []
    for inner in trainer.optimizers.optimizers:
        for state in inner.state.values():
            value = state.get("step")
            if value is not None:
                steps.append(int(value.detach().cpu().item()) if torch.is_tensor(value) else int(value))
    return tuple(sorted(steps))


def _finish(manager, loader, active_contexts):
    # Remove the pair before attempting cleanup so a partially failing close
    # is not accidentally repeated from the outer finally block.
    active_contexts[:] = [item for item in active_contexts
        if not (item[0] is manager and item[1] is loader)]
    close_error = None
    try:
        loader.close_sampler_workers()
    except BaseException as exc:
        close_error = exc
    try:
        manager.close()
    except BaseException as exc:
        if close_error is None:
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


def _cleanup_active_contexts_preserving_primary(active_contexts):
    """Never replace a fixture's primary failure with a secondary child-close error."""
    primary = sys.exception()
    try:
        _cleanup_active_contexts(active_contexts)
    except BaseException as cleanup_error:
        if primary is None:
            raise
        if hasattr(primary, "add_note"):
            primary.add_note(
                f"fixture cleanup also failed: {type(cleanup_error).__name__}: {cleanup_error}"
            )


def _one_real_update(trainer, actor, loader, manager,
        *, update_index):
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
    # The independently spawned sampler must have consumed a real task and
    # ACKed the newly installed manifest/head before the next dispatch.
    binding = loader.journal.worker_binding(WORKER)
    assert binding['acknowledged_epoch'] == loader.journal.meta('epoch')
    assert binding['policy_head_sha'] == loader.journal.meta('policy_head_sha256')
    assert loader.journal.db.execute("SELECT count(*) FROM tasks WHERE payload_sha IS NOT NULL").fetchone()[0] >= update_index + 1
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


def test_pre_step_owner_preserves_dispatch_cause_without_exposing_it_in_packet():
    class JournalStub:
        config = {"run_sha256": RUN_SHA}

        @staticmethod
        def meta(key):
            return {"epoch": 9, "policy_head_sha256": "h" * 64,
                "dispatch_windows_total": 2}[key]

        @staticmethod
        def abort_dispatch_window(window_id, *, reason):
            assert len(window_id) == 64 and reason == "pre_step_prepare_failed"

    loader = object.__new__(JournalActionWindowDataLoader)
    loader.journal = JournalStub()
    loader.dp_rank = 0
    loader.dp_world_size = 1
    loader._prepared = None

    def fail_with_private_cause(update_index):
        assert update_index == 2
        raise ValueError("specific local dispatch cause")

    loader._coordinator_prepare = fail_with_private_cause
    with pytest.raises(RuntimeError, match="coordinator failed pre-step dispatch: ValueError") as caught:
        loader.prepare_window_before_step(2)
    assert isinstance(caught.value.__cause__, ValueError)
    assert str(caught.value.__cause__) == "specific local dispatch cause"
    assert "specific local dispatch cause" not in str(caught.value)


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


def test_real_cached_worker_schema4_dcp_and_grpo_three_updates(tmp_path):
    """Spawned cached generation -> schema-v4 DCP/ACK -> real actor GRPO updates."""
    assert not torch.cuda.is_available(), "CPU-only qualification; run with CUDA hidden"
    assert not dist.is_initialized()
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    active_contexts = []
    try:
        continuous = tmp_path / "continuous"
        continuous.mkdir()
        trainer, actor, optim, sched, loader, manager = _make_context(continuous, run_intent="new_run")
        active_contexts.append((manager, loader))
        before = _digest_model(actor)
        pool = loader.sampler_pool
        assert pool is not None and not pool._processes
        assert manager.load() is True  # baseline DCP -> spawned worker install -> exact ACK
        assert set(pool._processes) == {WORKER}
        assert loader.journal.dcp_bridge_state()['state'] == 'ACTIVE'

        # A worker with a stale local manifest is a terminal identity error,
        # never the retryable typed admission fence used during DCP save/install.
        journal = loader.journal
        fields = journal.sampler_policy_head()
        binding_row = journal.worker_binding(WORKER)
        wrong_head_worker = NativeRolloutWorker(WORKER, actor.core, seed=91,
            group_size=2, max_new_tokens=2, eos_token_id=0,
            worker_incarnation=binding_row['incarnation'])
        wrong_head_worker.journal_sampler = object()
        wrong_head_worker.journal_binding = WorkerBinding(WORKER,
            binding_row['incarnation'], binding_row['sync_epoch'])
        wrong_head_worker.journal_head = PolicyHead(
            run_id=fields['run_id'], trainer_incarnation=fields['trainer_incarnation'],
            journal_epoch=fields['journal_epoch'], policy_revision=fields['policy_revision'],
            actor_weight_sha256=fields['actor_weight_sha256'],
            model_config_sha256=fields['model_config_sha256'],
            sampler_contract_sha256=fields['sampler_contract_sha256'])
        wrong_head_worker.journal_dcp_transaction_id='f' * 64
        wrong_head_worker.journal_dcp_generation_id=journal.meta('dcp_durable_generation_id')
        wrong_head_worker.journal_dcp_manifest_sha256='0' * 64
        with pytest.raises(StaleLease, match='not installed on the active complete DCP head'):
            asyncio.run(_process_once_or_wait_for_install(wrong_head_worker, journal,
                prompt_resolver=sampler_factories.prompt_resolver,
                reward_function=sampler_factories.reward_function, lease_seconds=30))

        class RecoveringJournal:
            schema_version = 4

            def read_snapshot(self):
                return nullcontext()

            def meta(self, key):
                assert key == 'dcp_bridge_state'
                return 'RECOVERING'

        with pytest.raises(StaleLease, match='unsupported or recovering'):
            asyncio.run(wrong_head_worker.process_journal_once(RecoveringJournal(),
                prompt_resolver=sampler_factories.prompt_resolver,
                reward_function=sampler_factories.reward_function, lease_seconds=30))

        _one_real_update(trainer, actor, loader, manager, update_index=0)
        first = _digest_model(actor)
        assert first != before
        _one_real_update(trainer, actor, loader, manager, update_index=1)
        assert trainer.step == 2 and _digest_model(actor) != first
        bridge = loader.journal.dcp_bridge_state()
        assert bridge['state'] == 'ACTIVE' and bridge['dispatch_next_update'] == 2
        assert loader.journal.meta('dcp_durable_step') == 2
        assert loader.journal.meta('policy_head_sha256') == loader.journal.sampler_policy_head()['policy_head_sha256']
        # This third sample proves the same spawned process survived the
        # update-window fence, processed the install Pipe, ACKed the new head,
        # and returned to claim service only after activation.
        _one_real_update(trainer, actor, loader, manager, update_index=2)
        bridge = loader.journal.dcp_bridge_state()
        assert trainer.step == 3 and bridge['state'] == 'ACTIVE'
        assert bridge['dispatch_next_update'] == 3
        assert loader.journal.meta('dcp_durable_step') == 3
        third_window = loader.journal.db.execute(
            "SELECT window_id,state,replacements,scored_groups FROM dispatch_windows WHERE update_index=2"
        ).fetchone()
        assert third_window is not None and third_window['state'] == 'DURABLE_COMMITTED'
        assert third_window['replacements'] >= 1 and third_window['scored_groups'] >= 2
        third_dispositions = dict(loader.journal.db.execute(
            "SELECT disposition,count(*) FROM dispatch_groups WHERE window_id=? GROUP BY disposition",
            (third_window['window_id'],)).fetchall())
        assert third_dispositions.get('FILTERED_LOW_SPREAD', 0) >= 1
        assert third_dispositions.get('WINDOW_RESERVED', 0) >= 1
        assert pool._processes[WORKER].is_alive()
        replacement = pool.config.build()
        with pytest.raises(ValueError, match='EMPTY bootstrap|fenced durable restore'):
            replacement.worker_incarnations(journal=loader.journal, trainer=trainer)
        assert not replacement._processes  # replacement never reuses the active head/old ACK
        _finish(manager, loader, active_contexts)
        assert not pool._processes
    finally:
        try:
            _cleanup_active_contexts_preserving_primary(active_contexts)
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


def _window_semantic_rows(journal, update_index: int):
    window = journal.db.execute(
        "SELECT window_id,accepted_tasks,state FROM dispatch_windows WHERE update_index=?",
        (update_index,),
    ).fetchone()
    assert window is not None and window["state"] == "DURABLE_COMMITTED"
    task_ids = json.loads(window["accepted_tasks"])
    rows = []
    for task_id in task_ids:
        task = journal.db.execute("SELECT spec,payload FROM tasks WHERE id=?", (task_id,)).fetchone()
        source = journal.db.execute(
            "SELECT sampling_seed,source_cursor_sha FROM dispatch_task_inputs WHERE task_id=?", (task_id,)
        ).fetchone()
        assert task is not None and task["payload"] and source is not None
        spec = json.loads(task["spec"])
        payload = json.loads(bytes(task["payload"]))
        semantic_rollouts = tuple(
            (row["rollout_id"], tuple(row["response_ids"]), tuple(row["behavior_logprobs"]),
             row["reward"], row["terminated"])
            for row in payload["rollouts"]
        )
        # Deliberately exclude journal_epoch/policy_head and delivery
        # provenance: those fence a process incarnation, while seed/output/LP
        # are the semantic sample whose deterministic continuation is tested.
        rows.append((task_id, spec["seed"], source["source_cursor_sha"], semantic_rollouts))
    return tuple(sorted(rows))


def test_owned_pool_same_run_restore_reinstalls_exact_head_before_next_claim(tmp_path):
    """Fresh pool incarnation resumes the same durable cursor and semantic task seed."""
    assert not torch.cuda.is_available(), "CPU-only qualification; run with CUDA hidden"
    assert not dist.is_initialized()
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    active_contexts = []
    try:
        continuous_root = tmp_path / "continuous-reference"
        continuous_root.mkdir()
        c_trainer, c_actor, _, _, c_loader, c_manager = _make_context(
            continuous_root, run_intent="new_run")
        active_contexts.append((c_manager, c_loader))
        assert c_manager.load() is True
        _one_real_update(c_trainer, c_actor, c_loader, c_manager, update_index=0)
        _one_real_update(c_trainer, c_actor, c_loader, c_manager, update_index=1)
        continuous_actor = _digest_model(c_actor)
        continuous_rows = _window_semantic_rows(c_loader.journal, 1)
        _finish(c_manager, c_loader, active_contexts)

        resumed_root = tmp_path / "same-run-resume"
        resumed_root.mkdir()
        r_trainer, r_actor, _, _, r_loader, r_manager = _make_context(
            resumed_root, run_intent="new_run")
        active_contexts.append((r_manager, r_loader))
        assert r_manager.load() is True
        _one_real_update(r_trainer, r_actor, r_loader, r_manager, update_index=0)
        prior_binding = r_loader.journal.worker_binding(WORKER)
        old_incarnation = prior_binding["incarnation"]
        old_sync_epoch = prior_binding["sync_epoch"]
        old_active_context = r_loader.journal.active_dcp_resume_context()
        old_ack_row = r_loader.journal.db.execute(
            "SELECT * FROM dcp_install_acks WHERE transaction_id=? AND worker=?",
            (old_active_context["transaction_id"], WORKER),
        ).fetchone()
        assert old_ack_row is not None
        old_ack = {
            "worker_id": old_ack_row["worker"],
            "worker_incarnation": old_ack_row["incarnation"],
            "sync_epoch": old_ack_row["sync_epoch"],
            "policy_head_sha256": old_ack_row["policy_head_sha"],
            "checkpoint_manifest_sha256": old_ack_row["checkpoint_manifest_sha"],
            "observed_weight_sha256": old_ack_row["observed_weight_sha"],
            "sampler_contract_sha256": old_ack_row["sampler_contract_sha"],
        }
        preserved_cursor = r_loader.journal.meta("dispatch_next_update")
        preserved_seed_rows = _window_semantic_rows(r_loader.journal, 0)
        _finish(r_manager, r_loader, active_contexts)

        r_trainer, r_actor, _, _, r_loader, r_manager = _make_context(
            resumed_root, run_intent="same_run_resume")
        active_contexts.append((r_manager, r_loader))
        assert r_manager.load() is True  # verified active DCP -> new pool -> exact reinstall ACK -> activate
        assert r_trainer.step == preserved_cursor == 1
        assert r_loader.journal.meta("dispatch_next_update") == preserved_cursor
        assert r_loader.journal.dcp_bridge_state()["state"] == "ACTIVE"
        new_binding = r_loader.journal.worker_binding(WORKER)
        assert new_binding["incarnation"] != old_incarnation
        assert new_binding["sync_epoch"] > old_sync_epoch
        assert new_binding["acknowledged_epoch"] == r_loader.journal.meta("epoch")
        with pytest.raises(ValueError, match="install ACK has no pending durable checkpoint transaction"):
            r_loader.journal.acknowledge_dcp_install(old_active_context["transaction_id"], old_ack)
        assert _window_semantic_rows(r_loader.journal, 0) == preserved_seed_rows
        _one_real_update(r_trainer, r_actor, r_loader, r_manager, update_index=1)
        assert _digest_model(r_actor) == continuous_actor
        assert _window_semantic_rows(r_loader.journal, 1) == continuous_rows
    finally:
        try:
            _cleanup_active_contexts_preserving_primary(active_contexts)
        finally:
            dist.destroy_process_group()


def test_owned_pool_recovers_marker_complete_pending_update_and_refusal_stays_fenced(tmp_path):
    """An install refusal cannot advance the cursor; retry reinstalls pending DCP exactly."""
    assert not torch.cuda.is_available(), "CPU-only qualification; run with CUDA hidden"
    assert not dist.is_initialized()
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    active_contexts = []
    try:
        run_root = tmp_path / "pending-recovery"
        run_root.mkdir()
        trainer, actor, _, schedulers, loader, manager = _make_context(run_root, run_intent="new_run")
        active_contexts.append((manager, loader))
        assert manager.load() is True
        baseline_generation = loader.journal.db.execute(
            "SELECT generation_id FROM dcp_generation_history WHERE step=0"
        ).fetchone()[0]
        old_binding = loader.journal.worker_binding(WORKER)
        old_incarnation = old_binding["incarnation"]
        before_first_update = _digest_model(actor)

        # Execute exactly one optimizer step but fail after the real DCP marker
        # commit and before worker installation. This leaves an actual
        # INSTALL_PENDING generation and a still-unadvanced dispatch cursor.
        real_installer = loader.checkpoint_installer
        def stop_before_install(**_kwargs):
            raise RuntimeError("fixture stop at durable-marker/install boundary")
        loader.checkpoint_installer = stop_before_install
        assert trainer.should_continue_training()
        trainer.step += 1
        trainer.train_step(None)
        expected_restored_actor = _digest_model(actor)
        expected_adam_steps = _adam_step_vector(trainer)
        expected_scheduler_epoch = schedulers.schedulers[0].last_epoch
        assert expected_restored_actor != before_first_update
        with pytest.raises(RuntimeError, match="manifest-bound DCP worker install failed"):
            manager.save(trainer.step, last_step=False)
        pending = loader.journal.dcp_bridge_state()
        assert pending["state"] == "INSTALL_PENDING"
        assert pending["dispatch_next_update"] == 0 and pending["step"] == 1
        pending_context = loader.journal.active_dcp_resume_context()
        pending_tx = loader.journal.dcp_checkpoint_transaction(pending_context["transaction_id"])
        assert pending_tx is not None and pending_tx["state"] == "INSTALL_PENDING"
        assert loader.journal.worker_binding(WORKER)["incarnation"] == old_incarnation
        loader.checkpoint_installer = real_installer
        _finish(manager, loader, active_contexts)

        # On reopen, the journal owner fences the previously marker-complete
        # transaction as RECOVERING. A wrong-but-existing generation path makes
        # the real worker refuse the manifest before loading any DCP tensors.
        trainer, actor, _, schedulers, loader, manager = _make_context(
            run_root, run_intent="same_run_resume")
        active_contexts.append((manager, loader))
        original_provider = loader.worker_incarnation_provider
        def check_old_worker_is_fenced(*, journal, trainer):
            incarnations = original_provider(journal=journal, trainer=trainer)
            old_worker = NativeRolloutWorker(WORKER, actor.core, seed=17,
                group_size=2, max_new_tokens=2, eos_token_id=0,
                worker_incarnation=old_incarnation)
            with pytest.raises(StaleLease, match="differs from the registered durable incarnation"):
                _worker_service_mode(journal, old_worker)
            return incarnations
        loader.worker_incarnation_provider = check_old_worker_is_fenced
        pool_install = loader.checkpoint_installer
        wrong_existing_generation = Path(manager.folder) / f"generation-{baseline_generation}"
        def refuse_wrong_generation(*, transaction_id, generation_path, manifest,
                checkpoint_manifest_sha256):
            return pool_install(transaction_id=transaction_id,
                generation_path=str(wrong_existing_generation), manifest=manifest,
                checkpoint_manifest_sha256=checkpoint_manifest_sha256)
        loader.checkpoint_installer = refuse_wrong_generation
        with pytest.raises(RuntimeError, match="manifest-bound DCP worker install failed") as caught:
            manager.load()
        assert isinstance(caught.value.__cause__, DCPInstallRefused)
        assert trainer.step == 1 and _digest_model(actor) == expected_restored_actor
        assert _adam_step_vector(trainer) == expected_adam_steps
        assert schedulers.schedulers[0].last_epoch == expected_scheduler_epoch
        journal = loader.journal
        assert journal is not None
        assert journal.meta("dcp_bridge_state") == "RECOVERING"
        assert journal.meta("dispatch_next_update") == 0
        assert journal.meta("dcp_durable_step") == 1
        assert journal.worker_binding(WORKER)["acknowledged_epoch"] is None
        recovering_tx = journal.active_dcp_resume_context()["transaction_id"]
        assert journal.db.execute(
            "SELECT count(*) FROM dcp_install_acks WHERE transaction_id=?", (recovering_tx,)
        ).fetchone()[0] == 0
        assert journal.db.execute(
            "SELECT count(*) FROM dispatch_windows WHERE update_index=1"
        ).fetchone()[0] == 0
        _finish(manager, loader, active_contexts)

        # A new owner reopen gets another epoch/incarnation and can complete the
        # exact pending install; only then may the cursor advance and update 1
        # claim a new task.
        trainer, actor, _, _, loader, manager = _make_context(
            run_root, run_intent="same_run_resume")
        active_contexts.append((manager, loader))
        assert manager.load() is True
        assert trainer.step == 1
        assert loader.journal.dcp_bridge_state()["state"] == "ACTIVE"
        assert loader.journal.meta("dispatch_next_update") == 1
        assert loader.journal.worker_binding(WORKER)["incarnation"] != old_incarnation
        _one_real_update(trainer, actor, loader, manager, update_index=1)
    finally:
        try:
            _cleanup_active_contexts_preserving_primary(active_contexts)
        finally:
            dist.destroy_process_group()


def test_verified_bound_idle_reconcile_rejects_step_manifest_and_cursor_mismatch(tmp_path):
    """The actual schema-v4 journal rejects each corrupted restore binding without mutation."""
    assert not torch.cuda.is_available(), "CPU-only qualification; run with CUDA hidden"
    assert not dist.is_initialized()
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    active_contexts = []
    try:
        run_root = tmp_path / "mismatch-reconcile"
        run_root.mkdir()
        trainer, _, _, _, loader, manager = _make_context(run_root, run_intent="new_run")
        active_contexts.append((manager, loader))
        assert manager.load() is True
        journal = loader.journal
        resume = journal.active_dcp_resume_context()
        tx = journal.dcp_checkpoint_transaction(resume["transaction_id"])
        source_state = json.loads(tx["source_state"])
        generation = Path(manager.folder) / f"generation-{resume['generation_id']}"
        verified_manifest, marker_sha = _verify_generation(generation, {
            **resume, "journal_state": "ACTIVE",
        })
        verified = {
            **resume,
            "marker_verified": True,
            "manifest_sha256": verified_manifest["manifest_sha256"],
            "marker_sha256": marker_sha,
            "saved_journal_epoch": source_state["journal_epoch"],
            "window_source_identity": SOURCE_SHA,
        }
        assert journal.reconcile_dcp_source_state(source_state, trainer_step=trainer.step,
            verified_resume_context=verified) == "BOUND_IDLE"
        before = journal.dcp_bridge_state()

        bad_step = dict(source_state)
        bad_step["trainer_step"] = 1
        with pytest.raises(ValueError, match="step/resume cursor"):
            journal.reconcile_dcp_source_state(bad_step, trainer_step=1,
                verified_resume_context=verified)

        bad_manifest = dict(verified, manifest_sha256="0" * 64)
        with pytest.raises(ValueError, match="durable head/cursor"):
            journal.reconcile_dcp_source_state(source_state, trainer_step=trainer.step,
                verified_resume_context=bad_manifest)

        bad_cursor = dict(source_state)
        bad_cursor["committed_dispatch_cursor"] = 1
        with pytest.raises(ValueError, match="durable head/cursor"):
            journal.reconcile_dcp_source_state(bad_cursor, trainer_step=trainer.step,
                verified_resume_context=verified)

        assert journal.dcp_bridge_state() == before
        assert journal.meta("dispatch_next_update") == 0
        assert journal.meta("dcp_bridge_state") == "ACTIVE"
    finally:
        try:
            _cleanup_active_contexts_preserving_primary(active_contexts)
        finally:
            dist.destroy_process_group()


def test_claim_atomically_classifies_dcp_transition_after_active_service_snapshot(tmp_path):
    """A BEGIN IMMEDIATE DCP fence between service check and claim is retryable, not fatal."""
    assert not torch.cuda.is_available(), "CPU-only qualification; run with CUDA hidden"
    assert not dist.is_initialized()
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    active_contexts = []
    try:
        run_root = tmp_path / "claim-transition-race"
        run_root.mkdir()
        trainer, actor, _, _, loader, manager = _make_context(run_root, run_intent="new_run")
        active_contexts.append((manager, loader))
        assert manager.load() is True
        # The supervised child is stopped so the queued fixture task can only
        # be observed by this deterministic interleaving.
        loader.close_sampler_workers()
        journal = loader.journal
        assert journal is not None and journal.dcp_bridge_state()["state"] == "ACTIVE"
        fields = journal.sampler_policy_head()
        binding = journal.worker_binding(WORKER)
        resume = journal.active_dcp_resume_context()
        worker = NativeRolloutWorker(WORKER, actor.core, seed=31,
            group_size=2, max_new_tokens=2, eos_token_id=0,
            worker_incarnation=binding["incarnation"])
        worker.journal_sampler = object()
        worker.journal_binding = WorkerBinding(WORKER, binding["incarnation"], binding["sync_epoch"])
        worker.journal_head = PolicyHead(
            run_id=fields["run_id"], trainer_incarnation=fields["trainer_incarnation"],
            journal_epoch=fields["journal_epoch"], policy_revision=fields["policy_revision"],
            actor_weight_sha256=fields["actor_weight_sha256"],
            model_config_sha256=fields["model_config_sha256"],
            sampler_contract_sha256=fields["sampler_contract_sha256"],
        )
        worker.journal_dcp_transaction_id = resume["transaction_id"]
        worker.journal_dcp_generation_id = resume["generation_id"]
        worker.journal_dcp_manifest_sha256 = resume["manifest_sha256"]
        assert _worker_service_mode(journal, worker) == "ACTIVE"

        # Commit a normal DCP transition from a second SQLite connection after
        # the service has read ACTIVE but before it composes the remaining
        # head/ACK fields. Without one read transaction, that mixed view looks
        # like ACTIVE identity corruption and raises StaleLease.
        original_meta = journal.meta
        did_transition = False

        def transition_after_state_read(key):
            nonlocal did_transition
            value = original_meta(key)
            if key == "dcp_bridge_state" and not did_transition:
                did_transition = True
                with closing(sqlite3.connect(journal.directory / "journal.sqlite",
                        timeout=5, isolation_level=None)) as writer:
                    writer.execute("BEGIN IMMEDIATE")
                    writer.execute("UPDATE meta SET value=? WHERE key='dcp_bridge_state'",
                        (canonical("INSTALL_PENDING").decode(),))
                    writer.execute("UPDATE meta SET value=? WHERE key='policy_head_sha256'",
                        (canonical(None).decode(),))
                    writer.execute("UPDATE worker_bindings SET policy_head_sha=NULL,"
                        "acknowledged_epoch=NULL WHERE worker=?", (WORKER,))
                    writer.execute("COMMIT")
            return value

        journal.meta = transition_after_state_read
        try:
            assert _worker_service_mode(journal, worker) == "ACTIVE"
        finally:
            journal.meta = original_meta
        assert did_transition
        assert journal.meta("dcp_bridge_state") == "INSTALL_PENDING"
        assert _worker_service_mode(journal, worker) == "WAIT"
        # Restore the exact fixture head so the following claim-transition
        # test starts from a valid ACTIVE state.
        with journal.transaction():
            journal.setmeta("dcp_bridge_state", "ACTIVE")
            journal.setmeta("policy_head_sha256", fields["policy_head_sha256"])
            journal.db.execute("UPDATE worker_bindings SET policy_head_sha=?,"
                "acknowledged_epoch=? WHERE worker=?",
                (fields["policy_head_sha256"], binding["acknowledged_epoch"], WORKER))
        with journal.transaction():
            journal.setmeta("policy_head_sha256", "0" * 64)
        with pytest.raises(StaleLease, match="active durable head"):
            _worker_service_mode(journal, worker)
        with journal.transaction():
            journal.setmeta("policy_head_sha256", fields["policy_head_sha256"])

        # Exercise NativeRolloutWorker's own multi-query pre-claim check, not
        # only the service-mode check above. The transition commits after its
        # first ACTIVE read; the coherent precheck must finish against that
        # snapshot, release it, then let claim() classify the newer fence.
        with journal.transaction():
            journal.setmeta("policy_head_sha256", "0" * 64)
        with pytest.raises(StaleLease, match="not installed on the active complete DCP head"):
            asyncio.run(worker.process_journal_once(journal,
                prompt_resolver=sampler_factories.prompt_resolver,
                reward_function=sampler_factories.reward_function,
                lease_seconds=30))
        with journal.transaction():
            journal.setmeta("policy_head_sha256", fields["policy_head_sha256"])

        original_meta = journal.meta
        did_process_transition = False

        def process_transition_after_state_read(key):
            nonlocal did_process_transition
            value = original_meta(key)
            if key == "dcp_bridge_state" and not did_process_transition:
                did_process_transition = True
                with closing(sqlite3.connect(journal.directory / "journal.sqlite",
                        timeout=5, isolation_level=None)) as writer:
                    writer.execute("BEGIN IMMEDIATE")
                    writer.execute("UPDATE meta SET value=? WHERE key='dcp_bridge_state'",
                        (canonical("INSTALL_PENDING").decode(),))
                    writer.execute("UPDATE meta SET value=? WHERE key='policy_head_sha256'",
                        (canonical(None).decode(),))
                    writer.execute("UPDATE worker_bindings SET policy_head_sha=NULL,"
                        "acknowledged_epoch=NULL WHERE worker=?", (WORKER,))
                    writer.execute("COMMIT")
            return value

        journal.meta = process_transition_after_state_read
        try:
            result = asyncio.run(_process_once_or_wait_for_install(
                worker, journal,
                prompt_resolver=sampler_factories.prompt_resolver,
                reward_function=sampler_factories.reward_function,
                lease_seconds=30))
        finally:
            journal.meta = original_meta
        assert did_process_transition
        assert result is _ADMISSION_FENCED
        assert journal.meta("dcp_bridge_state") == "INSTALL_PENDING"
        with journal.transaction():
            journal.setmeta("dcp_bridge_state", "ACTIVE")
            journal.setmeta("policy_head_sha256", fields["policy_head_sha256"])
            journal.db.execute("UPDATE worker_bindings SET policy_head_sha=?,"
                "acknowledged_epoch=? WHERE worker=?",
                (fields["policy_head_sha256"], binding["acknowledged_epoch"], WORKER))

        candidate = _candidate_provider(window_id="race-window", update_index=91,
            journal_epoch=fields["journal_epoch"], policy_head_sha256=fields["policy_head_sha256"],
            replacement_required=False, replacement_ordinal=0, accepted_groups=0,
            remaining_groups=1, remaining_seconds=1.0)
        journal.enqueue(**candidate)

        class TransitionBetweenSnapshotAndClaim:
            """Inject one committed bridge-state write immediately before real claim()."""
            def __getattr__(self, name):
                return getattr(journal, name)

            def claim(self, worker_id, **kwargs):
                with journal.transaction():
                    assert journal.meta("dcp_bridge_state") == "ACTIVE"
                    journal.setmeta("dcp_bridge_state", "DCP_SAVING")
                # This is the production RolloutJournal.claim, in its own
                # BEGIN IMMEDIATE transaction after the service snapshot.
                return journal.claim(worker_id, **kwargs)

        result = asyncio.run(_process_once_or_wait_for_install(
            worker, TransitionBetweenSnapshotAndClaim(),
            prompt_resolver=sampler_factories.prompt_resolver,
            reward_function=sampler_factories.reward_function,
            lease_seconds=30,
        ))
        assert result is not None and not isinstance(result, dict)
        task = journal.db.execute("SELECT state,attempts,lease FROM tasks WHERE id=?",
            (candidate["task_id"],)).fetchone()
        assert task is not None and tuple(task) == ("QUEUED", 0, None)
        assert journal.meta("dcp_bridge_state") == "DCP_SAVING"
        with pytest.raises(RolloutAdmissionFenced, match="claim fenced"):
            journal.claim(WORKER, version=fields["policy_revision"],
                weights=fields["actor_weight_sha256"], worker_incarnation=binding["incarnation"],
                worker_sync_epoch=binding["sync_epoch"],
                policy_head_sha256=fields["policy_head_sha256"],
                sampler_contract_sha256=fields["sampler_contract_sha256"])
        assert tuple(journal.db.execute("SELECT state,attempts,lease FROM tasks WHERE id=?",
            (candidate["task_id"],)).fetchone()) == ("QUEUED", 0, None)
    finally:
        try:
            _cleanup_active_contexts_preserving_primary(active_contexts)
        finally:
            dist.destroy_process_group()

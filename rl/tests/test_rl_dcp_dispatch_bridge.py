"""Unrun integration qualification for the isolated RL DCP bridge candidate.

This uses a real RLActionTrainer instance allocated as a *method shell* with
object.__new__, not the CUDA-oriented TorchTitan Trainer constructor. It calls
actual RLActionTrainer.state_dict/load_state_dict for DCP state, but optimizer
updates are tiny synthetic CPU AdamW steps and do not call RLActionTrainer.train_step,
YuFormer forward, or NativeActionUpdateRuntime. It is only a journal/checkpointer
and native DCP integration test.
"""
from __future__ import annotations

import hashlib
import json
import importlib
import os
from pathlib import Path
import sys
import importlib.util
import time
from types import SimpleNamespace

import pytest

_REPO = Path(__file__).resolve().parents[2]
_CANDIDATE = _REPO
_TT_SOURCE = Path(os.environ.get("TORCHTITAN_SOURCE", str(Path(importlib.util.find_spec("torchtitan").origin).resolve().parents[1]))).resolve()
if not (_REPO / "rl/src/yuformer_rl/durable_rollouts.py").is_file():
    raise RuntimeError("YUFORMER_REPO_ROOT does not identify the project worktree")
if not (_CANDIDATE / "rl/backends/torchtitan/yuformer_rl_ext/rl_dcp_checkpoint.py").is_file():
    raise RuntimeError("YUFORMER_RL_CANDIDATE_ROOT does not identify the candidate source overlay")
if not (_TT_SOURCE / "torchtitan/trainer.py").is_file():
    raise RuntimeError("TORCHTITAN_SOURCE does not identify the pinned TorchTitan source")
sys.path[:0] = [
    str(_CANDIDATE / "rl/backends/torchtitan"),
    str(_CANDIDATE / "rl/src"),
    str(_REPO / "pretrain/backends/torchtitan"),
    str(_REPO / "model/src"),
    str(_TT_SOURCE),
]

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torchtitan.components.optimizer import ParamGroupConfig
from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer

from yuformer_rl.durable_rollouts import (
    DispatchLimits,
    Limits,
    RolloutJournal,
    digest,
)
from yuformer_rl.objectives import GROUPED_ADVANTAGES_FILTER_CONTRACT
from yuformer_rl.policy_queue import Rollout
from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader
from yuformer_rl_ext.native_distributed_update import ActionMicrobatch
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers
from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager
from yuformer_rl_ext.tiny_cpu_dcp_installer import TinyCPUQualificationDCPInstaller
from yuformer_rl_ext.trainer import RLActionTrainer


WORKER = "sampler-0"
RUN_SHA = digest({"fixture": "rl-dcp-run", "schema": 4})
CHECKPOINT_CONTRACT_SHA = digest({"fixture": "native-dcp-contract", "version": 1})
DCP_CONTRACT_SHA = digest({"fixture": "rl-dcp-k1", "version": 1})
SOURCE_SHA = digest({"fixture": "prompt-window-source", "version": 1})
SAMPLER_SHA = digest({"fixture": "same-prompt-sampler", "version": 1})
MODEL_CONFIG_SHA = digest({"fixture": "tiny-linear-model", "version": 1})
REWARD_SHA = digest({"fixture": "bounded-synthetic-reward", "version": 1})
TRAINER_INCARNATION = "tiny-trainer-incarnation"
WORKER_INCARNATION = "tiny-sampler-incarnation"
BASE_WEIGHT_SHA = digest({"fixture": "unused-before-step-zero-baseline"})
PROMPT_TOKEN_SHA = digest({"fixture": "synthetic-prompt-tokens"})

LIMITS = Limits(
    group_size=2,
    max_response_tokens=2,
    vocab_size=64,
    eos_token_id=0,
    max_live_groups=4,
    max_live_tokens=32,
    max_live_payload_bytes=1 << 20,
    max_blob_bytes=1 << 20,
    max_total_tasks=32,
    max_attempts=2,
)
def _digest_model(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            raise AssertionError("fixture actor state must be regular CPU tensors")
        tensor = value.detach().contiguous()
        from yuformer_rl.durable_rollouts import canonical
        h.update(canonical({"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)}))
        h.update(tensor.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _open_journal(directory: Path, *, dp_rank: int, groups_per_window: int = 1) -> RolloutJournal:
    dispatch_limits = DispatchLimits(
        groups_per_window=groups_per_window,
        max_scored_per_window=groups_per_window,
        max_replacements_per_window=0,
        max_action_tokens_per_window=16,
        max_scored_groups_total=4,
        max_replacements_total=1,
        max_action_tokens_total=64,
        max_windows_total=4,
        max_dispatch_events=128,
    )
    return RolloutJournal(
        directory,
        run_sha256=RUN_SHA,
        checkpoint_contract_sha256=CHECKPOINT_CONTRACT_SHA,
        workers=[WORKER],
        base_version=0,
        base_weight_sha256=BASE_WEIGHT_SHA,
        limits=LIMITS,
        coordinator=(dp_rank == 0),
        sampler_contract_sha256=SAMPLER_SHA,
        model_config_sha256=MODEL_CONFIG_SHA,
        trainer_incarnation=TRAINER_INCARNATION,
        reward_contract_sha256=REWARD_SHA,
        dispatch_contract_sha256=digest(GROUPED_ADVANTAGES_FILTER_CONTRACT),
        dispatch_limits=dispatch_limits,
        dcp_checkpoint_contract_sha256=DCP_CONTRACT_SHA,
        window_source_identity=SOURCE_SHA,
    )


class _LazyTinyInstaller:
    """Actual installer callback; source journal is bound during manager.load."""

    def __init__(self, loader, worker_models):
        self.loader = loader
        self.worker_models = worker_models
        self.failure = None

    def __call__(self, **kwargs):
        if self.failure is not None:
            failure, self.failure = self.failure, None
            raise failure
        installer = TinyCPUQualificationDCPInstaller(
            journal=self.loader.journal,
            worker_models=self.worker_models,
            max_parameter_bytes=64 << 20,
        )
        return installer(**kwargs)


def _make_batch() -> ActionMicrobatch:
    actor_inputs = {
        "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.int64),
        "next_token_ids": torch.tensor([[2, 3, 4]], dtype=torch.int64),
        "response_mask": torch.tensor([[False, True, True]], dtype=torch.bool),
        "attention_mask": torch.ones((1, 3), dtype=torch.bool),
    }
    return ActionMicrobatch(
        actor_inputs=actor_inputs,
        behavior_logp=torch.tensor([[0.0, -0.1, -0.2]], dtype=torch.float32),
        advantages=torch.tensor([1.0], dtype=torch.float32),
    )


def _make_context(tmp_path: Path, *, rank: int = 0, workers=None,
                  resume_open_gate=None, run_intent: str = "new_run"):
    if workers is not None and workers != [WORKER]:
        raise ValueError("this initial fixture is intentionally one sampler worker")
    torch.manual_seed(1729)
    model = torch.nn.Linear(4, 4, bias=True, device="cpu", dtype=torch.float32)
    optimizer = RLClockedGuardedOptimizers(
        RLClockedGuardedOptimizers.Config(
            implementation="for-loop",
            param_groups=[ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs={
                    "lr": 0.01,
                    "betas": (0.9, 0.95),
                    "eps": 1e-8,
                    "weight_decay": 0.0,
                },
            )],
        ),
        model_parts=[model],
    )
    scheduler = LRSchedulersContainer.Config(
        warmup_steps=0, total_steps=4, decay_type="cosine", min_lr_factor=1.0,
    ).build(optimizers=optimizer, training_steps=4)
    parallelism = SimpleNamespace(
        data_parallel_replicate_degree=1 if not dist.is_initialized() else 1,
        data_parallel_shard_degree=1 if not dist.is_initialized() else dist.get_world_size(),
        tensor_parallel_degree=1,
        context_parallel_degree=1,
        pipeline_parallel_degree=1,
        expert_parallel_degree=1,
    )
    config = SimpleNamespace(
        rl_identity=digest({"fixture": "rl-identity"}),
        window_source_identity=SOURCE_SHA,
        run_origin_identity_sha256=digest({"fixture": "run-origin"}),
        parallelism=parallelism,
    )
    # This is an actual RLActionTrainer method shell: its DCP state_dict and
    # load_state_dict execute the production methods, but __init__/train_step do not.
    trainer = object.__new__(RLActionTrainer)
    trainer.config = config
    trainer.step = 0
    trainer.ntokens_seen = 0
    trainer._rl_terminal = False
    trainer._rl_action_tokens_seen_global = 0
    trainer.model_parts = [model]
    trainer.optimizers = optimizer
    trainer.lr_schedulers = scheduler
    trainer.device = torch.device("cpu")
    trainer.gradient_accumulation_steps = 1

    loader_holder = {}
    dp_world = dist.get_world_size() if dist.is_initialized() else 1
    dp_rank = dist.get_rank() if dist.is_initialized() else rank

    def journal_factory(*, trainer, dp_rank, dp_world_size, **_kwargs):
        if dp_world_size != dp_world:
            raise ValueError("fixture dataloader world size changed")
        if dp_rank == 0 and resume_open_gate is not None:
            if not resume_open_gate.wait(timeout=5):
                raise TimeoutError("non-owner did not reach resume-open race gate")
            # In the former concurrent-open implementation, rank one would
            # enter its worker factory while rank zero is held here, before the
            # journal DB exists. The fixed implementation keeps rank one at
            # the owner-success broadcast until this factory has completed.
            time.sleep(0.2)
        return _open_journal(tmp_path / "journal", dp_rank=dp_rank,
            groups_per_window=dp_world_size)

    def window_builder(**_kwargs):
        return (_make_batch(),)

    loader = JournalActionWindowDataLoader(
        sampler_mode='legacy_callbacks',
        journal_factory=journal_factory,
        window_builder=window_builder,
        candidate_provider=lambda **_kwargs: None,
        resume_context_factory=lambda *, trainer, dp_rank, dp_world_size: journal_factory(
            trainer=trainer, dp_rank=dp_rank, dp_world_size=dp_world_size
        ),
        checkpoint_installer=None,
        actor_weight_digest_factory=lambda *, trainer: _digest_model(trainer.model_parts[0]),
        worker_incarnation_provider=lambda **_kwargs: {WORKER: WORKER_INCARNATION},
        builder_attestation_sha256=digest({"fixture": "source-attestation"}),
        dcp_checkpoint_contract_sha256=DCP_CONTRACT_SHA,
        window_source_identity=SOURCE_SHA,
        dp_rank=dp_rank,
        dp_world_size=dp_world,
        groups_per_window=dp_world,
        gradient_accumulation_steps=1,
        ready_timeout_seconds=2.0,
        poll_interval_seconds=0.01,
        tokenizer=None,
        seq_len=3,
        local_batch_size=1,
    )
    worker_model = torch.nn.Linear(4, 4, bias=True, device="cpu", dtype=torch.float32)
    installer = _LazyTinyInstaller(loader, {WORKER: worker_model})
    loader.checkpoint_installer = installer
    loader_holder["loader"] = loader

    manager_config = RLActionDurableCheckpointManager.Config(
        enable=True,
        folder="rl-dcp",
        interval=1,
        initial_load_path=None,
        initial_load_model_only=(run_intent == "new_run"),
        enable_first_step_checkpoint=True,
        last_save_model_only=False,
        keep_latest_k=0,
        async_mode="disabled",
        dcp_checkpoint_contract_sha256=DCP_CONTRACT_SHA,
        builder_attestation_sha256=loader.builder_attestation_sha256,
        run_intent=run_intent,
        run_origin_kind="fresh_initialization",
        run_origin_manifest_sha256=digest({"fixture": "run-origin-manifest"}),
        expected_parent_weight_sha256_by_rank_json="{}",
    )
    manager = RLActionDurableCheckpointManager(
        config=manager_config,
        dataloader=loader,
        model_parts=[model],
        optimizers=optimizer,
        lr_schedulers=scheduler,
        states={"train_state": trainer},
        sd_adapter=None,
        base_folder=str(tmp_path / "checkpoints"),
    )
    return trainer, model, optimizer, scheduler, loader, manager, worker_model


def _complete_one_group(loader, *, update_index: int, group_index: int = 0) -> None:
    journal = loader.journal
    assert journal is not None and journal.owner
    seed = 1000 + 100 * update_index + group_index
    task_id = digest({"run": RUN_SHA, "seed": seed})
    cursor_sha = digest({"cursor": [update_index, group_index], "source": SOURCE_SHA})
    journal.enqueue(
        task_id,
        prompt_id=f"synthetic-prompt-{update_index}-{group_index}",
        prompt_token_sha256=PROMPT_TOKEN_SHA,
        seed=seed,
        max_new_tokens=2,
        group_size=2,
        source_cursor_sha256=cursor_sha,
    )
    binding = journal.worker_binding(WORKER)
    head = journal.sampler_policy_head()
    lease = journal.claim(
        WORKER,
        version=journal.meta("version"),
        weights=journal.meta("weights"),
        worker_incarnation=binding["incarnation"],
        worker_sync_epoch=binding["sync_epoch"],
        policy_head_sha256=head["policy_head_sha256"],
        sampler_contract_sha256=SAMPLER_SHA,
    )
    assert lease is not None
    spec = lease["spec"]
    rollouts = [
        Rollout(
            prompt_id=spec["prompt_id"], rollout_id=f"{task_id}:0",
            policy_version=spec["policy_version"], weight_sha256=spec["weight_sha256"],
            response_ids=(0,), behavior_logprobs=(-0.1,), reward=0.0, terminated=True,
        ),
        Rollout(
            prompt_id=spec["prompt_id"], rollout_id=f"{task_id}:1",
            policy_version=spec["policy_version"], weight_sha256=spec["weight_sha256"],
            response_ids=(4, 5), behavior_logprobs=(-0.2, -0.3), reward=1.0, terminated=False,
        ),
    ]
    sampler_state = {
        "schema_version": 2,
        "task_id": spec["task_id"],
        "prompt_token_sha256": spec["prompt_token_sha256"],
        "sampling_seed": spec["seed"],
        "group_size": spec["group_size"],
        "max_new_tokens": spec["max_new_tokens"],
        "journal_epoch": spec["journal_epoch"],
        "policy_head_sha256": spec["policy_head_sha256"],
        "policy_version": spec["policy_version"],
        "weight_sha256": spec["weight_sha256"],
        "sampler_contract_sha256": spec["sampler_contract_sha256"],
        "model_config_sha256": spec["model_config_sha256"],
        "reward_contract_sha256": spec["reward_contract_sha256"],
        "trainer_incarnation": spec["trainer_incarnation"],
        "member_action_counts": [1, 2],
        "member_terminated": [True, False],
        "member_truncated": [False, True],
    }
    assert journal.complete(lease, rollouts, sampler_state=sampler_state)


def _perform_one_persistence_update(trainer, model, optimizer, scheduler, loader, manager, *, update_index):
    window = loader.prepare_window_before_step(update_index)
    assert window is not None
    assert window.update_index == update_index
    loader.mark_window_step_started(window.dispatch_window_id, update_index=update_index)
    # A real bounded CPU optimizer/scheduler mutation. This is intentionally not
    # the policy-gradient actor update or the full RLActionTrainer.train_step.
    optimizer.zero_grad()
    model(torch.ones((1, 4), dtype=torch.float32)).sum().backward()
    optimizer.step()
    scheduler.step()
    trainer.step += 1
    trainer.ntokens_seen += 4
    trainer._rl_action_tokens_seen_global += 3
    loader.mark_window_step_executed(window.dispatch_window_id, update_index=update_index)
    assert manager.save(trainer.step, last_step=False)


def _close_context(loader, manager):
    manager.close()
    if loader.journal is not None:
        loader.journal.close()
        loader.journal = None


def _assert_active(loader, trainer, optimizer, scheduler, *, step):
    journal = loader.journal
    assert journal is not None
    state = journal.dcp_bridge_state()
    assert state["state"] == "ACTIVE"
    assert state["step"] == step
    assert state["dispatch_next_update"] == step
    assert trainer.step == step
    assert scheduler.schedulers[0].last_epoch == step
    optimizer.validate_rl_clock(step)
    binding = journal.worker_binding(WORKER)
    assert binding["acknowledged_epoch"] == journal.meta("epoch")
    assert binding["policy_head_sha"] == journal.meta("policy_head_sha256")


def test_actual_manager_dcp_schema4_happy_path_and_restart_cursor_0_to_2(tmp_path):
    """Fresh baseline, one restored update, then a second positive update."""
    assert not torch.cuda.is_available(), "run this qualification with CUDA hidden"
    trainer, model, optimizer, scheduler, loader, manager, worker_model = _make_context(tmp_path)
    assert manager.load() is True  # includes the complete step-zero DCP baseline
    _assert_active(loader, trainer, optimizer, scheduler, step=0)
    assert list((tmp_path / "checkpoints/rl-dcp").glob("generation-*/.metadata"))
    assert _digest_model(worker_model) == _digest_model(model)
    baseline_model = {key: value.detach().clone() for key, value in model.state_dict().items()}
    _close_context(loader, manager)

    # The baseline omits its own manifest SHA to avoid a self-referential DCP
    # hash. A fresh object must still restore that exact step-zero generation,
    # reinstall/ACK it, and then admit the first update.
    trainer, model, optimizer, scheduler, loader, manager, worker_model = _make_context(
        tmp_path, run_intent="same_run_resume"
    )
    assert manager.load() is True
    _assert_active(loader, trainer, optimizer, scheduler, step=0)
    for key, expected in baseline_model.items():
        assert torch.equal(model.state_dict()[key], expected)
    assert _digest_model(worker_model) == _digest_model(model)

    _complete_one_group(loader, update_index=0)
    _perform_one_persistence_update(
        trainer, model, optimizer, scheduler, loader, manager, update_index=0
    )
    expected_model = {key: value.detach().clone() for key, value in model.state_dict().items()}
    _assert_active(loader, trainer, optimizer, scheduler, step=1)
    assert _digest_model(worker_model) == _digest_model(model)
    _close_context(loader, manager)

    # Fresh process-equivalent objects restore the step-1 full DCP state and
    # reinstall the worker under the new journal recovery epoch before dispatch.
    trainer, model, optimizer, scheduler, loader, manager, worker_model = _make_context(
        tmp_path, run_intent="same_run_resume"
    )
    assert manager.load() is True
    _assert_active(loader, trainer, optimizer, scheduler, step=1)
    for key, expected in expected_model.items():
        assert torch.equal(model.state_dict()[key], expected)
    assert _digest_model(worker_model) == _digest_model(model)

    _complete_one_group(loader, update_index=1)
    _perform_one_persistence_update(
        trainer, model, optimizer, scheduler, loader, manager, update_index=1
    )
    _assert_active(loader, trainer, optimizer, scheduler, step=2)
    assert _digest_model(worker_model) == _digest_model(model)
    _close_context(loader, manager)


def test_same_run_resume_requires_existing_journal_head_before_bootstrap(tmp_path):
    """An empty same-run folder cannot silently become a fresh step-zero run."""
    assert not torch.cuda.is_available(), "run this qualification with CUDA hidden"
    trainer, _model, _optimizer, _scheduler, loader, manager, _worker = _make_context(
        tmp_path, run_intent="same_run_resume"
    )
    with pytest.raises(ValueError, match="no journal-selected complete RL checkpoint"):
        manager.load()
    assert trainer._rl_terminal is True
    assert loader._resume_journal is not None
    assert loader._resume_journal.meta("dcp_bridge_state") == "EMPTY"
    assert not list(Path(manager.folder).glob("generation-*/.metadata"))
    resume_journal = loader._resume_journal
    _close_context(loader, manager)
    if resume_journal is not loader.journal:
        resume_journal.close()


def test_new_run_intent_refuses_an_existing_journal_head(tmp_path):
    """A fresh output intention cannot adopt a previous run's durable head."""
    assert not torch.cuda.is_available(), "run this qualification with CUDA hidden"
    _trainer, _model, _optimizer, _scheduler, loader, manager, _worker = _make_context(tmp_path)
    assert manager.load() is True
    _close_context(loader, manager)

    trainer, _model, _optimizer, _scheduler, loader, manager, _worker = _make_context(
        tmp_path, run_intent="new_run"
    )
    resume_journal = None
    try:
        with pytest.raises(ValueError, match="new-run intent found an existing"):
            manager.load()
        assert trainer._rl_terminal is True
        resume_journal = loader._resume_journal
        assert resume_journal is not None
        recovered = resume_journal.active_dcp_resume_context()
        bridge = resume_journal.dcp_bridge_state()
        assert bridge["state"] == "RECOVERING"
        assert bridge["dispatch_next_update"] == 0
        assert recovered is not None
        transaction = resume_journal.dcp_checkpoint_transaction(recovered["transaction_id"])
        assert transaction["state"] == "ACTIVE"
        assert bridge["generation_id"] == transaction["generation_id"]
        with pytest.raises(ValueError, match="admission is fenced"):
            resume_journal.ready()
    finally:
        manager.close()
        if resume_journal is None:
            resume_journal = loader._resume_journal
        if resume_journal is not None:
            resume_journal.close()
        loader._resume_journal = None


def test_equivalent_marker_rewrite_is_rejected_against_committed_byte_pin(tmp_path):
    """Semantic JSON equality cannot replace the marker bytes pinned in SQLite."""
    assert not torch.cuda.is_available(), "run this qualification with CUDA hidden"
    trainer, _model, _optimizer, _scheduler, loader, manager, _worker = _make_context(tmp_path)
    assert manager.load() is True
    state = loader.journal.dcp_bridge_state()
    generation = state["generation_id"]
    pinned_sha = loader.journal.active_dcp_resume_context()["marker_sha256"]
    _close_context(loader, manager)

    marker_path = tmp_path / "checkpoints/rl-dcp" / f"generation-{generation}" / "rl-dcp-complete.json"
    original = marker_path.read_bytes()
    decoded = json.loads(original)
    rewritten = (json.dumps(decoded, sort_keys=True, indent=2) + "\n").encode("utf-8")
    assert rewritten != original
    assert json.loads(rewritten) == decoded
    marker_path.write_bytes(rewritten)

    trainer, _model, _optimizer, _scheduler, loader, manager, _worker = _make_context(
        tmp_path, run_intent="same_run_resume"
    )
    with pytest.raises(RuntimeError, match="preflight failed"):
        manager.load()
    assert trainer._rl_terminal is True
    resumed = loader._resume_journal
    assert resumed is not None
    after = resumed.active_dcp_resume_context()
    assert after["state"] == "RECOVERING"
    assert resumed.dcp_checkpoint_transaction(after["transaction_id"])["state"] == "ACTIVE"
    with pytest.raises(ValueError, match="admission is fenced"):
        resumed.ready()
    assert after["generation_id"] == generation
    assert after["marker_sha256"] == pinned_sha
    assert hashlib.sha256(rewritten).hexdigest() != pinned_sha
    manager.close()
    resumed.close()
    loader._resume_journal = None


def test_same_run_resume_with_missing_complete_marker_is_poisoned(tmp_path):
    """A committed journal head without its exact completion marker cannot load."""
    assert not torch.cuda.is_available(), "run this qualification with CUDA hidden"
    trainer, _model, _optimizer, _scheduler, loader, manager, _worker = _make_context(tmp_path)
    assert manager.load() is True
    context = loader.journal.active_dcp_resume_context()
    generation = context["generation_id"]
    pinned_marker = context["marker_sha256"]
    marker = Path(manager.folder) / f"generation-{generation}" / "rl-dcp-complete.json"
    assert marker.is_file()
    _close_context(loader, manager)
    marker.unlink()

    trainer, _model, _optimizer, _scheduler, loader, manager, _worker = _make_context(
        tmp_path, run_intent="same_run_resume"
    )
    with pytest.raises(RuntimeError, match="preflight failed"):
        manager.load()
    assert trainer._rl_terminal is True
    resumed = loader._resume_journal
    assert resumed is not None
    after = resumed.active_dcp_resume_context()
    assert after["state"] == "RECOVERING"
    assert after["generation_id"] == generation
    assert after["marker_sha256"] == pinned_marker
    with pytest.raises(ValueError, match="admission is fenced"):
        resumed.ready()
    manager.close()
    resumed.close()
    loader._resume_journal = None


def _two_rank_worker(rank: int, world_size: int, root: str, resume_open_gate) -> None:
    torch.set_num_threads(1)
    init_file = Path(root) / "gloo-init"
    dist.init_process_group(
        backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        trainer, model, optimizer, scheduler, loader, manager, worker_model = _make_context(
            Path(root), rank=rank, resume_open_gate=resume_open_gate
        )
        if rank != 0:
            # Release the coordinator factory only after the worker is poised
            # to call manager.load/discover_resume_context.
            resume_open_gate.set()
        assert manager.load() is True
        if rank == 0:
            for group_index in range(world_size):
                _complete_one_group(loader, update_index=0, group_index=group_index)
        dist.barrier()
        _perform_one_persistence_update(
            trainer, model, optimizer, scheduler, loader, manager, update_index=0
        )
        _assert_active(loader, trainer, optimizer, scheduler, step=1)
        # The installer is called only on rank zero and performs local DCP load
        # with no_dist=True. Both trainer ranks must still return from the
        # manager's result broadcast without an unmatched DCP collective.
        if rank == 0:
            assert _digest_model(worker_model) == _digest_model(model)
        dist.barrier()
        _close_context(loader, manager)
    finally:
        dist.destroy_process_group()


def test_two_rank_manager_save_does_not_join_world_from_rank0_installer(tmp_path):
    """Actual native DCP manager path; two CPU ranks, one local tiny installer."""
    assert not torch.cuda.is_available(), "run this qualification with CUDA hidden"
    # Keep the DB absent: the owner-delay gate must exercise a genuinely fresh
    # journal and prove non-owner opening cannot race ahead of creation.
    assert not (tmp_path / "journal/journal.sqlite").exists()
    resume_open_gate = mp.get_context("spawn").Event()
    mp.spawn(_two_rank_worker, args=(2, str(tmp_path), resume_open_gate), nprocs=2, join=True)


def test_before_marker_failure_recovers_and_reinstalls_predecessor(tmp_path, monkeypatch):
    """Unmarked step 1 rolls back to the complete baseline and re-ACKs it."""
    assert not torch.cuda.is_available(), "run this qualification with CUDA hidden"
    trainer, model, optimizer, scheduler, loader, manager, _worker = _make_context(tmp_path)
    assert manager.load() is True
    _assert_active(loader, trainer, optimizer, scheduler, step=0)
    predecessor = loader.journal.dcp_bridge_state()["generation_id"]
    _complete_one_group(loader, update_index=0)
    window = loader.prepare_window_before_step(0)
    loader.mark_window_step_started(window.dispatch_window_id, update_index=0)
    optimizer.zero_grad()
    model(torch.ones((1, 4), dtype=torch.float32)).sum().backward()
    optimizer.step()
    scheduler.step()
    trainer.step = 1
    trainer.ntokens_seen = 4
    trainer._rl_action_tokens_seen_global = 3
    loader.mark_window_step_executed(window.dispatch_window_id, update_index=0)

    checkpoint_module = importlib.import_module("yuformer_rl_ext.rl_dcp_checkpoint")
    def fail_before_marker(_generation, _manifest):
        raise OSError("injected marker failure before publication")
    monkeypatch.setattr(checkpoint_module, "_publish_marker", fail_before_marker)
    with pytest.raises(RuntimeError, match="marker"):
        manager.save(1, last_step=False)
    assert trainer._rl_terminal is True
    _close_context(loader, manager)
    monkeypatch.undo()

    trainer, model, optimizer, scheduler, loader, manager, worker_model = _make_context(
        tmp_path, run_intent="same_run_resume"
    )
    assert manager.load() is True
    _assert_active(loader, trainer, optimizer, scheduler, step=0)
    assert loader.journal.dcp_bridge_state()["generation_id"] == predecessor
    history = loader.journal.db.execute(
        "SELECT state FROM dcp_generation_history WHERE generation_id=?", (predecessor,)
    ).fetchone()
    assert history["state"] == "ACTIVE"
    assert _digest_model(worker_model) == _digest_model(model)
    _close_context(loader, manager)


def test_marker_link_before_sidecar_unlink_is_recoverable(tmp_path, monkeypatch):
    """A crash after final marker link leaves only an external partial sidecar."""
    assert not torch.cuda.is_available(), "run this qualification with CUDA hidden"
    trainer, model, optimizer, scheduler, loader, manager, _worker = _make_context(tmp_path)
    assert manager.load() is True
    _complete_one_group(loader, update_index=0)
    window = loader.prepare_window_before_step(0)
    loader.mark_window_step_started(window.dispatch_window_id, update_index=0)
    optimizer.zero_grad()
    model(torch.ones((1, 4), dtype=torch.float32)).sum().backward()
    optimizer.step()
    scheduler.step()
    trainer.step = 1
    trainer.ntokens_seen = 4
    trainer._rl_action_tokens_seen_global = 3
    loader.mark_window_step_executed(window.dispatch_window_id, update_index=0)

    original_unlink = Path.unlink
    def fail_sidecar_unlink(path, *args, **kwargs):
        if path.name.endswith(".partial") and "rl-dcp-complete.json" in path.name:
            raise OSError("injected crash after marker link, before sidecar unlink")
        return original_unlink(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", fail_sidecar_unlink)
    with pytest.raises(RuntimeError, match="marker"):
        manager.save(1, last_step=False)
    generation = loader.journal.db.execute(
        "SELECT generation_id FROM dcp_transactions WHERE update_index=0 ORDER BY rowid DESC LIMIT 1"
    ).fetchone()["generation_id"]
    generation_path = Path(manager.folder) / f"generation-{generation}"
    assert (generation_path / "rl-dcp-complete.json").is_file()
    assert not list(generation_path.glob("*.partial"))
    sidecars = list(generation_path.parent.glob(f".{generation_path.name}.*.partial"))
    assert len(sidecars) == 1
    _close_context(loader, manager)

    # The fixture leaves the sidecar in the parent directory. Recovery verifies
    # the exact sealed generation and completes the DCP_SAVING journal transition.
    trainer, model, optimizer, scheduler, loader, manager, worker_model = _make_context(
        tmp_path, run_intent="same_run_resume"
    )
    assert manager.load() is True
    _assert_active(loader, trainer, optimizer, scheduler, step=1)
    assert _digest_model(worker_model) == _digest_model(model)
    assert sidecars[0].is_file()
    _close_context(loader, manager)


def test_durable_head_without_install_ack_reinstalls_before_cursor_advance(tmp_path):
    """A marker/journal commit is durable, but dispatch waits for install ACK."""
    assert not torch.cuda.is_available(), "run this qualification with CUDA hidden"
    trainer, model, optimizer, scheduler, loader, manager, _worker = _make_context(tmp_path)
    assert manager.load() is True
    _complete_one_group(loader, update_index=0)
    window = loader.prepare_window_before_step(0)
    loader.mark_window_step_started(window.dispatch_window_id, update_index=0)
    optimizer.zero_grad()
    model(torch.ones((1, 4), dtype=torch.float32)).sum().backward()
    optimizer.step()
    scheduler.step()
    trainer.step = 1
    trainer.ntokens_seen = 4
    trainer._rl_action_tokens_seen_global = 3
    loader.mark_window_step_executed(window.dispatch_window_id, update_index=0)
    loader.checkpoint_installer.failure = OSError("injected worker install interruption")
    with pytest.raises(RuntimeError, match="install"):
        manager.save(1, last_step=False)
    assert loader.journal.meta("dcp_bridge_state") == "INSTALL_PENDING"
    assert loader.journal.meta("dispatch_next_update") == 0
    assert trainer._rl_terminal is True
    _close_context(loader, manager)

    trainer, model, optimizer, scheduler, loader, manager, worker_model = _make_context(
        tmp_path, run_intent="same_run_resume"
    )
    assert manager.load() is True
    _assert_active(loader, trainer, optimizer, scheduler, step=1)
    assert _digest_model(worker_model) == _digest_model(model)
    _close_context(loader, manager)

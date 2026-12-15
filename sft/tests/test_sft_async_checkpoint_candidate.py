"""Unrun tiny SFT async checkpoint lifecycle fixtures.

Synthetic Future failures exercise manager wait hooks only. The standard CPU
module covers real ordinary ASYNC DCP save/load; pinned-memory/PROCESS mode is
isolated under sft/qualification and is not part of the standard CPU suite.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.stateful import Stateful
from torchtitan.components.checkpointer.dcp import AsyncMode

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / item) for item in (
    "sft/backends/torchtitan", "pretrain/backends/torchtitan", "model/src"
)]

from yuformer_sft_ext.checkpoint import SFTCheckpointManager
from yuformer_sft_ext.lr import SFTLRSchedulersContainer
from yuformer_sft_ext.sft_clocked_optim import SFTClockedGuardedOptimizers, sft_adamw_config
from yuformer_sft_ext.runtime import SFTTrainer
from torchtitan.trainer import Trainer


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(3)
        self.linear = torch.nn.Linear(3, 2)


class TinyTrainState(Stateful):
    def __init__(self):
        self.step = 0
        self._sft_terminal = False
        self._sft_checkpoint_poisoned = False

    def state_dict(self):
        return {"step": self.step}

    def load_state_dict(self, state):
        self.step = state["step"]


class TinyCursor(Stateful):
    def __init__(self):
        self.consumed = 0

    def state_dict(self):
        return {"consumed_global_packs": self.consumed}

    def load_state_dict(self, state):
        if set(state) != {"consumed_global_packs"}:
            raise ValueError("bad cursor state")
        self.consumed = state["consumed_global_packs"]


class ResultFuture:
    """Hook-only future double; never presented as an async DCP worker."""
    def __init__(self, exception=None):
        self.exception = exception

    def result(self):
        if self.exception is not None:
            raise self.exception
        return None


def _stack(root: Path, *, async_mode="disabled"):
    model = TinyNet()
    recipe = sft_adamw_config({
        "lr": 0.01, "adam_betas": (0.9, 0.95), "adam_eps": 1e-8, "weight_decay": 0.01,
    })
    optimizer = SFTClockedGuardedOptimizers.Config(
        param_groups=recipe.param_groups,
        implementation="for-loop",
        optimizer_factory_kwargs_by_name=recipe.optimizer_factory_kwargs_by_name,
    ).build(model_parts=[model])
    scheduler = SFTLRSchedulersContainer.Config(
        total_steps=3, warmup_steps=1, min_lr_factor=0.1, decay_type="cosine",
    ).build(optimizers=optimizer, training_steps=3)
    trainer_state = TinyTrainState()
    manager = SFTCheckpointManager.Config(
        enable=True, folder="ckpt", interval=1, keep_latest_k=0,
        async_mode=async_mode, last_save_model_only=False,
        initial_load_model_only=False,
    ).build(
        dataloader=TinyCursor(), model_parts=[model], optimizers=optimizer,
        lr_schedulers=scheduler, states={"train_state": trainer_state},
        sd_adapter=None, base_folder=str(root),
    )
    return model, optimizer, scheduler, trainer_state, manager


def _adam_steps(optimizer):
    return [
        int(state["step"].item())
        for inner in optimizer.optimizers
        for state in inner.state.values()
    ]


def _materialize_virgin(optimizer, scheduler, model):
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    optimizer.state_dict()  # SFT adapter materializes canonical step-zero state without stepping.
    steps = _adam_steps(optimizer)
    assert steps and all(step == 0 for step in steps)
    assert scheduler.state_dict()["last_epoch"] == 0
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
    return steps


def _apply_update(model, optimizer, scheduler, state):
    optimizer.zero_grad(set_to_none=True)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.125)
    optimizer.step()
    scheduler.step()
    state.step += 1


def _flat_equal(left, right):
    assert set(left) == set(right)
    for key in left:
        a, b = left[key], right[key]
        if isinstance(a, torch.Tensor):
            assert isinstance(b, torch.Tensor) and torch.equal(a, b), key
        else:
            assert a == b, key


def _rank_worker(rank, world, init_method, root):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    try:
        root = Path(root)
        # A single rank's asynchronous staging failure must block both ranks
        # before either can reach the actual optimizer step.
        model, optimizer, scheduler, state, manager = _stack(root / f"stage-{rank}")
        manager.async_mode = AsyncMode.ASYNC_WITH_PINNED_MEM
        virgin_steps = _materialize_virgin(optimizer, scheduler, model)
        before = [p.detach().clone() for p in model.parameters()]
        before_steps = _adam_steps(optimizer)
        assert before_steps == virgin_steps and all(step == 0 for step in before_steps)
        assert scheduler.state_dict()["last_epoch"] == 0 and state.step == 0
        manager.staging_future = (
            ResultFuture(CheckpointException("injected stage", {}))
            if rank == 0 else ResultFuture()
        )
        with pytest.raises(RuntimeError, match="async staging failed"):
            manager.maybe_wait_for_staging()
        assert manager._sft_poisoned and state._sft_terminal
        assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
        after_steps = _adam_steps(optimizer)
        assert before_steps == after_steps and all(step == 0 for step in after_steps)
        assert scheduler.state_dict()["last_epoch"] == 0 and state.step == 0
        manager.close()

        # Future-presence disagreement is caught before one rank waits alone.
        _, _, _, mismatch_state, mismatch = _stack(root / f"presence-{rank}")
        mismatch.async_mode = AsyncMode.ASYNC_WITH_PINNED_MEM
        mismatch.staging_future = None if rank == 0 else ResultFuture()
        with pytest.raises(RuntimeError, match="differs across ranks"):
            mismatch.maybe_wait_for_staging()
        assert mismatch._sft_poisoned and mismatch_state._sft_terminal
        mismatch.close()

        # A previously poisoned rank must not take a local early raise while its
        # peer enters save collectives. The common save preflight rejects both.
        poisoned_model, poisoned_optimizer, poisoned_scheduler, poisoned_state, poisoned = _stack(root / f"poisoned-save-{rank}")
        _materialize_virgin(poisoned_optimizer, poisoned_scheduler, poisoned_model)
        if rank == 0:
            poisoned._sft_poisoned = True
            poisoned_state._sft_terminal = True
        with pytest.raises(RuntimeError, match="save refused"):
            poisoned.save(1, last_step=False)
        assert poisoned._sft_poisoned and poisoned_state._sft_terminal
        poisoned.close()

        # CheckpointException is a BaseException; upload failure is fenced by
        # the explicit public upload wait, then all ranks become unusable.
        _, _, _, upload_state, upload = _stack(root / f"upload-{rank}")
        upload.async_mode = AsyncMode.ASYNC
        upload.save_future = (
            ResultFuture(CheckpointException("injected upload", {}))
            if rank == 0 else ResultFuture()
        )
        with pytest.raises(RuntimeError, match="async upload failed"):
            upload.maybe_wait_for_saving()
        assert upload._sft_poisoned and upload_state._sft_terminal
        upload.close()

        # Orderly all-rank finalize drains both synthetic future classes.
        _, _, _, finalize_state, finalize = _stack(root / f"finalize-{rank}")
        finalize.async_mode = AsyncMode.ASYNC_WITH_PINNED_MEM
        finalize.staging_future = ResultFuture()
        finalize.save_future = ResultFuture()
        finalize.finalize_async()
        assert finalize.staging_future is None and finalize.save_future is None
        assert not finalize._sft_poisoned and not finalize_state._sft_terminal
        finalize.close()
    finally:
        dist.destroy_process_group()


def test_two_rank_future_failures_and_presence_mismatch_are_fenced(tmp_path):
    init_file = tmp_path / "gloo-init"
    mp.spawn(
        _rank_worker,
        args=(2, f"file://{init_file}", str(tmp_path)),
        nprocs=2,
        join=True,
    )


def test_control_signal_is_preserved_without_collective(tmp_path):
    _, _, _, state, manager = _stack(tmp_path)
    manager.async_mode = AsyncMode.ASYNC_WITH_PINNED_MEM
    marker = KeyboardInterrupt("supervisor-owned stop")
    manager.staging_future = ResultFuture(marker)
    with pytest.raises(KeyboardInterrupt) as raised:
        manager.maybe_wait_for_staging()
    assert raised.value is marker
    assert manager._sft_poisoned and state._sft_terminal
    manager.close()


class FinalizeProbe:
    def __init__(self):
        self.calls = 0

    def finalize_async(self):
        self.calls += 1


class PackCursor:
    def __init__(self, consumed):
        self.consumed = consumed

    def state_dict(self):
        return {"consumed_global_packs": self.consumed}


def test_sft_train_method_wires_finalize_only_after_complete_budget(tmp_path, monkeypatch):
    """Method-only seam test; base Trainer loop and constructor are not qualified."""
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'train-method-gloo'}", rank=0, world_size=1)
    try:
        monkeypatch.setattr(Trainer, "train", lambda self: None)
        config = SimpleNamespace(
            training=SimpleNamespace(steps=2, global_batch_size=2),
            dump_folder=str(tmp_path), sft_identity="fixture-identity",
            sft_identity_payload_json="", sft_approval_sha256_json="{}",
            validator=SimpleNamespace(enable=False),
        )
        trainer = object.__new__(SFTTrainer)
        trainer.config = config
        trainer.step = 2
        trainer.dataloader = PackCursor(4)
        trainer.checkpointer = FinalizeProbe()
        trainer._assistant_targets = 5
        trainer._resumed_final = False
        SFTTrainer.train(trainer)
        assert trainer.checkpointer.calls == 1
        report = json.loads((tmp_path / "sft_training_accounting.json").read_text())
        assert report["status"] == "PASS_ACCOUNTING_NOT_CAPABILITY"

        incomplete = object.__new__(SFTTrainer)
        incomplete.config = config
        incomplete.step = 1
        incomplete.dataloader = PackCursor(2)
        incomplete.checkpointer = FinalizeProbe()
        with pytest.raises(RuntimeError, match="complete offline pack budget"):
            SFTTrainer.train(incomplete)
        assert incomplete.checkpointer.calls == 0
    finally:
        dist.destroy_process_group()


def test_real_cpu_async_dcp_upload_fresh_load_and_next_update_continuity(tmp_path):
    """Real ASYNC path is separate from ASYNC_WITH_PINNED_MEM qualification."""
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'async-gloo'}", rank=0, world_size=1)
    try:
        checkpoint_root = tmp_path / "async-dcp"
        model_a, optimizer_a, scheduler_a, state_a, manager_a = _stack(
            checkpoint_root, async_mode="async"
        )
        _apply_update(model_a, optimizer_a, scheduler_a, state_a)
        assert state_a.step == 1
        assert manager_a.save(1, last_step=False) is True
        assert manager_a.save_future is not None and manager_a.staging_future is None
        manager_a.finalize_async()
        assert manager_a.save_future is None
        assert (Path(manager_a._create_checkpoint_id(1)) / ".metadata").is_file()

        model_b, optimizer_b, scheduler_b, state_b, manager_b = _stack(
            checkpoint_root, async_mode="disabled"
        )
        assert manager_b.load(step=1) is True
        assert state_b.step == 1
        for key, value in model_a.state_dict().items():
            assert torch.equal(value, model_b.state_dict()[key]), key
        _flat_equal(optimizer_a.state_dict(), optimizer_b.state_dict())
        assert scheduler_a.state_dict()["last_epoch"] == scheduler_b.state_dict()["last_epoch"] == 1
        assert [g["lr"] for inner in optimizer_a.optimizers for g in inner.param_groups] == [g["lr"] for inner in optimizer_b.optimizers for g in inner.param_groups]

        # Continue the source and restored branches through the same real update.
        _apply_update(model_a, optimizer_a, scheduler_a, state_a)
        _apply_update(model_b, optimizer_b, scheduler_b, state_b)
        assert state_a.step == state_b.step == 2
        for key, value in model_a.state_dict().items():
            assert torch.equal(value, model_b.state_dict()[key]), key
        _flat_equal(optimizer_a.state_dict(), optimizer_b.state_dict())
        assert scheduler_a.state_dict()["last_epoch"] == scheduler_b.state_dict()["last_epoch"] == 2
        assert [g["lr"] for inner in optimizer_a.optimizers for g in inner.param_groups] == [g["lr"] for inner in optimizer_b.optimizers for g in inner.param_groups]
        manager_a.close()
        manager_b.close()
    finally:
        dist.destroy_process_group()

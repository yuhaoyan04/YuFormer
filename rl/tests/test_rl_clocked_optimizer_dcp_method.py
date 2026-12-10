"""Unrun CPU method-level DCP fixture for the RL Adam clock repair.

Scope is intentionally explicit: this uses the real TT CheckpointManager,
OptimizersContainer subclass, scheduler, and Trainer state methods, but creates
the RLActionTrainer state shell with object.__new__. It is not a Trainer
constructor, RLTitanActor, FSDP2, or production-GPU qualification.
"""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "model/src"),
    str(ROOT / "rl/src"),
    str(ROOT / "pretrain/backends/torchtitan"),
    str(ROOT / "rl/backends/torchtitan"),
]

from torchtitan.components.checkpointer.dcp import AsyncMode, CheckpointManager
from torchtitan.components.optimizer import LRSchedulersContainer, ParamGroupConfig
from torchtitan.trainer import Trainer
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers
from yuformer_rl_ext.trainer import RLActionTrainer


class _TinyStatefulLoader:
    def state_dict(self):
        return {"cursor": 0}

    def load_state_dict(self, value):
        if value != {"cursor": 0}:
            raise ValueError("unexpected tiny fixture cursor")


def _optimizer(model):
    return RLClockedGuardedOptimizers(
        RLClockedGuardedOptimizers.Config(
            implementation="for-loop",
            param_groups=[ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs={
                    "lr": 1e-3,
                    "betas": (0.9, 0.95),
                    "eps": 1e-8,
                    "weight_decay": 0.01,
                },
            )],
        ),
        model_parts=[model],
    )


def _trainer_state_shell(model, optimizer, scheduler, *, step=0):
    trainer = object.__new__(RLActionTrainer)
    trainer.config = SimpleNamespace(
        rl_identity="a" * 64,
        window_source_identity="b" * 64,
        run_origin_identity_sha256="c" * 64,
    )
    trainer.model_parts = [model]
    trainer.optimizers = optimizer
    trainer.lr_schedulers = scheduler
    trainer.step = step
    trainer.ntokens_seen = 0
    trainer._rl_action_tokens_seen_global = 0
    trainer._rl_terminal = False
    return trainer


def _manager(tmp_path, model, optimizer, scheduler, trainer, *, name):
    config = CheckpointManager.Config(
        enable=True,
        folder=name,
        interval=1,
        initial_load_model_only=False,
        last_save_model_only=False,
        keep_latest_k=0,
        async_mode="disabled",
    )
    return CheckpointManager(
        config,
        dataloader=_TinyStatefulLoader(),
        model_parts=[model],
        optimizers=optimizer,
        lr_schedulers=scheduler,
        states={"train_state": trainer},
        sd_adapter=None,
        base_folder=str(tmp_path),
    )


def _save(manager, path):
    state = manager._flattened_model_states_sd()
    manager.dcp_save(
        state,
        checkpoint_id=str(path),
        async_mode=AsyncMode.DISABLED,
    )


def _load(manager, path):
    target = manager._states_to_load(model_only=False)
    manager.dcp_load(
        target,
        checkpoint_id=str(path),
        from_hf=False,
        from_quantized=False,
    )


def _adam_steps(optimizer):
    return [int(state["step"].item()) for inner in optimizer.optimizers
            for state in inner.state.values()]


def _take_next_update(model, optimizer, scheduler, trainer):
    optimizer.zero_grad(set_to_none=True)
    model(torch.ones((2, 3))).square().sum().backward()
    optimizer.step()
    scheduler.step()
    trainer.step += 1


def _assert_same_optimizer_state(left, right):
    assert len(left.optimizers) == len(right.optimizers)
    for left_inner, right_inner in zip(left.optimizers, right.optimizers, strict=True):
        assert len(left_inner.param_groups) == len(right_inner.param_groups)
        left_by_name = {}
        right_by_name = {}
        for left_group, right_group in zip(
            left_inner.param_groups, right_inner.param_groups, strict=True
        ):
            assert left_group["param_names"] == right_group["param_names"]
            for key in left_group.keys() - {"params", "param_names"}:
                lhs, rhs = left_group[key], right_group[key]
                if isinstance(lhs, torch.Tensor) or isinstance(rhs, torch.Tensor):
                    torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
                else:
                    assert lhs == rhs, key
            left_by_name.update(zip(left_group["param_names"], left_group["params"], strict=True))
            right_by_name.update(zip(right_group["param_names"], right_group["params"], strict=True))
        assert left_by_name.keys() == right_by_name.keys()
        for name in left_by_name:
            left_state = left_inner.state[left_by_name[name]]
            right_state = right_inner.state[right_by_name[name]]
            assert left_state.keys() == right_state.keys()
            assert int(left_state["step"].item()) == int(right_state["step"].item())
            for key in left_state.keys() - {"step"}:
                torch.testing.assert_close(left_state[key], right_state[key], rtol=0, atol=0)


def test_real_optimizer_and_dcp_virgin_save_restore_then_positive_resume(tmp_path):
    torch.manual_seed(20261209)
    model = torch.nn.Linear(3, 2, bias=True)
    original = {key: value.detach().clone() for key, value in model.state_dict().items()}
    optimizer = _optimizer(model)
    scheduler = LRSchedulersContainer.Config(warmup_steps=1).build(
        optimizers=optimizer, training_steps=4)
    trainer = _trainer_state_shell(model, optimizer, scheduler)
    first = _manager(tmp_path, model, optimizer, scheduler, trainer, name="virgin")
    virgin_path = tmp_path / "step-virgin"

    _save(first, virgin_path)
    assert _adam_steps(optimizer) == [0, 0]
    assert scheduler.state_dict()["last_epoch"] == trainer.step == 0
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)
    for inner in optimizer.optimizers:
        for state in inner.state.values():
            assert torch.count_nonzero(state["exp_avg"]) == 0
            assert torch.count_nonzero(state["exp_avg_sq"]) == 0

    restored_model = torch.nn.Linear(3, 2, bias=True)
    restored_optimizer = _optimizer(restored_model)
    restored_scheduler = LRSchedulersContainer.Config(warmup_steps=1).build(
        optimizers=restored_optimizer, training_steps=4)
    restored_trainer = _trainer_state_shell(
        restored_model, restored_optimizer, restored_scheduler)
    second = _manager(
        tmp_path, restored_model, restored_optimizer, restored_scheduler,
        restored_trainer, name="restore-virgin")
    _load(second, virgin_path)
    assert _adam_steps(restored_optimizer) == [0, 0]
    assert restored_scheduler.state_dict()["last_epoch"] == restored_trainer.step == 0

    loss = restored_model(torch.ones((2, 3))).square().sum()
    loss.backward()
    restored_optimizer.step()
    restored_scheduler.step()
    restored_trainer.step += 1
    assert _adam_steps(restored_optimizer) == [1, 1]
    assert restored_scheduler.state_dict()["last_epoch"] == restored_trainer.step == 1
    positive_path = tmp_path / "step-positive"
    _save(second, positive_path)

    resumed_model = torch.nn.Linear(3, 2, bias=True)
    resumed_optimizer = _optimizer(resumed_model)
    resumed_scheduler = LRSchedulersContainer.Config(warmup_steps=1).build(
        optimizers=resumed_optimizer, training_steps=4)
    resumed_trainer = _trainer_state_shell(resumed_model, resumed_optimizer, resumed_scheduler)
    third = _manager(tmp_path, resumed_model, resumed_optimizer, resumed_scheduler,
                     resumed_trainer, name="resume-positive")
    _load(third, positive_path)
    assert _adam_steps(resumed_optimizer) == [1, 1]
    assert resumed_scheduler.state_dict()["last_epoch"] == resumed_trainer.step == 1
    for key, value in resumed_model.state_dict().items():
        torch.testing.assert_close(value, restored_model.state_dict()[key], rtol=0, atol=0)

    # Compare a true continuation from the pre-resume process with the DCP
    # restore branch. Both start from identical parameters, moments, clocks,
    # hyperparameters, and scheduler state, then take the same next update.
    _take_next_update(restored_model, restored_optimizer, restored_scheduler, restored_trainer)
    _take_next_update(resumed_model, resumed_optimizer, resumed_scheduler, resumed_trainer)
    assert restored_trainer.step == resumed_trainer.step == 2
    assert restored_scheduler.state_dict() == resumed_scheduler.state_dict()
    assert _adam_steps(restored_optimizer) == _adam_steps(resumed_optimizer) == [2, 2]
    for key, value in resumed_model.state_dict().items():
        torch.testing.assert_close(value, restored_model.state_dict()[key], rtol=0, atol=0)
    _assert_same_optimizer_state(restored_optimizer, resumed_optimizer)


def test_invalid_virtual_step_one_at_epoch_zero_is_rejected_after_restore_method():
    model = torch.nn.Linear(3, 2)
    optimizer = _optimizer(model)
    scheduler = LRSchedulersContainer.Config(warmup_steps=1).build(
        optimizers=optimizer, training_steps=4)
    trainer = _trainer_state_shell(model, optimizer, scheduler)
    optimizer.state_dict()  # canonical virgin state creation, no optimizer update
    for inner in optimizer.optimizers:
        for state in inner.state.values():
            state["step"].fill_(1)
    # Use the actual TorchTitan base state payload. The RL load method must
    # reject after restoring these trainer fields against live scheduler/Adam.
    bad = Trainer.state_dict(trainer)
    bad.update(
        rl_identity="a" * 64,
        window_source_identity="b" * 64,
        run_origin_identity_sha256="c" * 64,
        action_tokens_seen_schema="rl-action-count-global-total-v1",
        action_tokens_seen_global=0,
    )
    with pytest.raises(ValueError, match="AdamW step|update clock"):
        RLActionTrainer.load_state_dict(trainer, bad)


def test_partial_live_adam_state_is_refused_without_rewriting_it():
    model = torch.nn.Linear(3, 2)
    optimizer = _optimizer(model)
    optimizer.state_dict()
    first_param = next(model.parameters())
    optimizer.optimizers[0].state[first_param].clear()
    before_keys = [(id(inner), [id(param) for param in inner.state])
                   for inner in optimizer.optimizers]
    before_values = {
        (id(inner), id(param)): dict(state)
        for inner in optimizer.optimizers
        for param, state in inner.state.items()
    }
    with pytest.raises(ValueError, match="empty or malformed per-parameter mapping|partial AdamW state"):
        optimizer.state_dict()
    after_keys = [(id(inner), [id(param) for param in inner.state])
                  for inner in optimizer.optimizers]
    assert after_keys == before_keys
    after_values = {
        (id(inner), id(param)): dict(state)
        for inner in optimizer.optimizers
        for param, state in inner.state.items()
    }
    assert after_values.keys() == before_values.keys()
    for identity, old_state in before_values.items():
        new_state = after_values[identity]
        assert new_state.keys() == old_state.keys()
        assert all(new_state[key] is old_state[key] for key in old_state)

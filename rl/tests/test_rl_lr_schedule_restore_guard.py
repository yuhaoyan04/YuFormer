"""Unrun focused tests for the RL AdamW/LambdaLR resume integrity candidate.

These use the actual RL optimizer adapter and TorchTitan v0.3.0 schedule
container on tiny CPU modules. They do not construct RLActionTrainer, DCP,
DDP/FSDP, or a GPU Trainer.
"""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "model/src"),
    str(ROOT / "rl/src"),
    str(ROOT / "pretrain/backends/torchtitan"),
    str(ROOT / "rl/backends/torchtitan"),
]

from torchtitan.components.optimizer import LRSchedulersContainer, ParamGroupConfig
from yuformer_rl_ext.native_runtime import _validate_scheduler_group_lrs
from yuformer_rl_ext.trainer import RLActionTrainer, RLWindowContractError
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers


def _optimizer(model, *, lr=0.1):
    return RLClockedGuardedOptimizers(
        RLClockedGuardedOptimizers.Config(
            implementation="for-loop",
            param_groups=[ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs={
                    "lr": lr,
                    "betas": (0.9, 0.95),
                    "eps": 1e-8,
                    "weight_decay": 0.01,
                },
            )],
        ),
        model_parts=[model],
    )


def _lr_key(flat):
    return next(key for key in flat if key.startswith("param_groups.") and key.endswith(".lr"))


def _invalid_lr_checkpoint(value):
    model = torch.nn.Linear(2, 1)
    optimizer = _optimizer(model)
    flat = optimizer.state_dict()
    flat[_lr_key(flat)] = value
    with pytest.raises(ValueError, match="LR|real scalar|nonnegative"):
        optimizer.load_state_dict(flat)


@pytest.mark.parametrize("value", [
    -0.1,
    float("nan"),
    float("inf"),
    True,
    1 + 2j,
    torch.tensor(True),
    torch.tensor(1 + 2j),
    torch.tensor(float("nan")),
    torch.tensor(float("inf")),
    torch.tensor(-0.1),
])
def test_flat_restore_rejects_invalid_lr_scalars(value):
    _invalid_lr_checkpoint(value)


def test_zero_lr_is_a_valid_real_schedule_value():
    model = torch.nn.Linear(2, 1)
    optimizer = _optimizer(model, lr=0.0)
    scheduler = LRSchedulersContainer.Config(warmup_steps=2).build(
        optimizers=optimizer, training_steps=6)
    flat = optimizer.state_dict()
    optimizer.load_state_dict(flat)
    assert _validate_scheduler_group_lrs(scheduler, optimizer, epoch=0) == [0.0]


def test_live_lr_must_match_lambda_schedule_not_only_scheduler_cache():
    model = torch.nn.Linear(2, 1)
    optimizer = _optimizer(model)
    scheduler = LRSchedulersContainer.Config(warmup_steps=2).build(
        optimizers=optimizer, training_steps=6)
    assert _validate_scheduler_group_lrs(scheduler, optimizer, epoch=0)
    optimizer.optimizers[0].param_groups[0]["lr"] = 0.075
    with pytest.raises(ValueError, match="differs from TT schedule"):
        _validate_scheduler_group_lrs(scheduler, optimizer, epoch=0)


def test_trainer_state_guard_rejects_restored_group_lr_mismatch_and_poisons_shell():
    model = torch.nn.Linear(2, 1)
    optimizer = _optimizer(model)
    scheduler = LRSchedulersContainer.Config(warmup_steps=2).build(
        optimizers=optimizer, training_steps=6)
    trainer = object.__new__(RLActionTrainer)
    trainer.config = SimpleNamespace(
        rl_identity="a" * 64,
        window_source_identity="b" * 64,
        run_origin_identity_sha256="c" * 64,
    )
    trainer.model_parts = [model]
    trainer.optimizers = optimizer
    trainer.lr_schedulers = scheduler
    trainer.step = 0
    trainer.ntokens_seen = 0
    trainer._rl_action_tokens_seen_global = 0
    trainer._rl_terminal = False
    state = RLActionTrainer.state_dict(trainer)

    # Simulate an optimizer-group LR restored from an inconsistent checkpoint;
    # the scheduler epoch and cache remain valid, but this must fail closed.
    optimizer.optimizers[0].param_groups[0]["lr"] = -0.05
    with pytest.raises(ValueError, match="finite and nonnegative"):
        RLActionTrainer.load_state_dict(trainer, state)
    assert trainer._rl_terminal is True
    with pytest.raises(RLWindowContractError, match="failed/empty RL update"):
        RLActionTrainer.state_dict(trainer)


@pytest.mark.parametrize(("warmup", "decay_type"), [(0, "linear"), (2, "cosine")])
def test_valid_checkpoint_resume_matches_uninterrupted_next_update(warmup, decay_type):
    torch.manual_seed(20261209 + warmup)
    live_model = torch.nn.Linear(2, 1)
    live_optimizer = _optimizer(live_model, lr=0.03)
    live_scheduler = LRSchedulersContainer.Config(
        warmup_steps=warmup, decay_type=decay_type, min_lr_factor=0.05
    ).build(optimizers=live_optimizer, training_steps=8)

    # Advance to a positive update epoch and capture the same state surfaces
    # used by TorchTitan: flat Adam state plus the stateless scheduler epoch.
    for _ in range(3):
        live_optimizer.zero_grad(set_to_none=True)
        live_model(torch.ones((2, 2))).square().sum().backward()
        live_optimizer.step()
        live_scheduler.step()
    epoch = live_scheduler.state_dict()["last_epoch"]
    saved_flat = deepcopy(live_optimizer.state_dict())
    saved_schedule = deepcopy(live_scheduler.state_dict())

    resumed_model = torch.nn.Linear(2, 1)
    resumed_model.load_state_dict(live_model.state_dict())
    resumed_optimizer = _optimizer(resumed_model, lr=0.03)
    resumed_scheduler = LRSchedulersContainer.Config(
        warmup_steps=warmup, decay_type=decay_type, min_lr_factor=0.05
    ).build(optimizers=resumed_optimizer, training_steps=8)
    resumed_optimizer.load_state_dict(saved_flat)
    resumed_scheduler.load_state_dict(saved_schedule)
    assert _validate_scheduler_group_lrs(resumed_scheduler, resumed_optimizer, epoch) == \
        _validate_scheduler_group_lrs(live_scheduler, live_optimizer, epoch)

    for model, optimizer, scheduler in (
        (live_model, live_optimizer, live_scheduler),
        (resumed_model, resumed_optimizer, resumed_scheduler),
    ):
        optimizer.zero_grad(set_to_none=True)
        model(torch.full((2, 2), 0.75)).square().sum().backward()
        optimizer.step()
        scheduler.step()

    for key, value in live_model.state_dict().items():
        torch.testing.assert_close(value, resumed_model.state_dict()[key], rtol=0, atol=0)
    live_state = live_optimizer.state_dict()
    resumed_state = resumed_optimizer.state_dict()
    assert live_state.keys() == resumed_state.keys()
    for key in live_state:
        left, right = live_state[key], resumed_state[key]
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        else:
            assert left == right
    assert live_scheduler.state_dict() == resumed_scheduler.state_dict()


@pytest.mark.parametrize(("warmup", "decay_type", "advance_steps"), [
    (3, "linear", 1),
    (0, "cosine", 5),
])
def test_tensor_lr_uses_torch_dtype_rounding_through_resume(warmup, decay_type, advance_steps):
    torch.manual_seed(20261219 + advance_steps)
    lr = torch.tensor(0.1, dtype=torch.float32)
    live_model = torch.nn.Linear(2, 1)
    live_optimizer = _optimizer(live_model, lr=lr)
    live_scheduler = LRSchedulersContainer.Config(
        warmup_steps=warmup,
        decay_ratio=0.5 if decay_type == "cosine" else None,
        decay_type=decay_type,
        min_lr_factor=0.0,
    ).build(optimizers=live_optimizer, training_steps=8)

    for _ in range(advance_steps):
        live_optimizer.zero_grad(set_to_none=True)
        live_model(torch.ones((2, 2))).square().sum().backward()
        live_optimizer.step()
        live_scheduler.step()
    epoch = live_scheduler.state_dict()["last_epoch"]
    expected_tensor_lr = live_scheduler.schedulers[0].base_lrs[0] *         live_scheduler.schedulers[0].lr_lambdas[0](epoch)
    expected_lr = float(expected_tensor_lr.item())
    checked = _validate_scheduler_group_lrs(live_scheduler, live_optimizer, epoch)
    assert checked == [expected_lr]
    assert float(live_optimizer.optimizers[0].param_groups[0]["lr"].item()) == expected_lr

    saved_flat = deepcopy(live_optimizer.state_dict())
    saved_schedule = deepcopy(live_scheduler.state_dict())
    resumed_model = torch.nn.Linear(2, 1)
    resumed_model.load_state_dict(live_model.state_dict())
    resumed_optimizer = _optimizer(
        resumed_model, lr=torch.tensor(0.1, dtype=torch.float32))
    resumed_scheduler = LRSchedulersContainer.Config(
        warmup_steps=warmup,
        decay_ratio=0.5 if decay_type == "cosine" else None,
        decay_type=decay_type,
        min_lr_factor=0.0,
    ).build(optimizers=resumed_optimizer, training_steps=8)
    resumed_optimizer.load_state_dict(saved_flat)
    resumed_scheduler.load_state_dict(saved_schedule)
    assert _validate_scheduler_group_lrs(resumed_scheduler, resumed_optimizer, epoch) == checked

    for model, optimizer, scheduler in (
        (live_model, live_optimizer, live_scheduler),
        (resumed_model, resumed_optimizer, resumed_scheduler),
    ):
        optimizer.zero_grad(set_to_none=True)
        model(torch.full((2, 2), 0.75)).square().sum().backward()
        optimizer.step()
        scheduler.step()
    for key, value in live_model.state_dict().items():
        torch.testing.assert_close(value, resumed_model.state_dict()[key], rtol=0, atol=0)
    assert live_scheduler.state_dict() == resumed_scheduler.state_dict()
    live_state, resumed_state = live_optimizer.state_dict(), resumed_optimizer.state_dict()
    assert live_state.keys() == resumed_state.keys()
    for key in live_state:
        left, right = live_state[key], resumed_state[key]
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        else:
            assert left == right

"""Unrun finite-Adam-moment validation fixtures for the RL DCP adapter."""
from pathlib import Path
import copy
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

from torchtitan.components.optimizer import ParamGroupConfig
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers


def _model():
    return torch.nn.Linear(3, 2, bias=True)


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
                    "amsgrad": True,
                },
            )],
        ),
        model_parts=[model],
    )


def _copy_model_state(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _assert_model_state(model, before):
    assert model.state_dict().keys() == before.keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def _key(flat, field):
    return next(name for name in flat if name.startswith("state.") and name.endswith("." + field))


def _independent_flat(flat):
    return {key: value.detach().clone() if isinstance(value, torch.Tensor)
        else copy.deepcopy(value) for key, value in flat.items()}


def _moment_storage_ptrs(optimizer):
    return {
        state[field].untyped_storage().data_ptr()
        for inner in optimizer.optimizers
        for state in inner.state.values()
        for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
        if field in state
    }


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("exp_avg", float("nan")),
        ("exp_avg_sq", -1.0),
        ("max_exp_avg_sq", -1.0),
    ],
)
def test_invalid_incoming_moments_reject_before_virgin_state_materialization(field, bad_value):
    source = _optimizer(_model())
    incoming = source.state_dict()
    incoming[_key(incoming, field)] = torch.full_like(incoming[_key(incoming, field)], bad_value)

    target_model = _model()
    target = _optimizer(target_model)
    model_before = _copy_model_state(target_model)
    optimizer_lrs_before = [[group["lr"] for group in inner.param_groups]
        for inner in target.optimizers]
    assert all(not inner.state for inner in target.optimizers)

    with pytest.raises(ValueError, match="moments"):
        target.load_state_dict(incoming)

    assert all(not inner.state for inner in target.optimizers)
    assert [[group["lr"] for group in inner.param_groups]
        for inner in target.optimizers] == optimizer_lrs_before
    _assert_model_state(target_model, model_before)


def test_step_zero_incoming_state_requires_all_moments_zero_without_partial_load():
    source = _optimizer(_model())
    incoming = source.state_dict()
    key = _key(incoming, "exp_avg")
    incoming[key] = torch.ones_like(incoming[key])

    target_model = _model()
    target = _optimizer(target_model)
    model_before = _copy_model_state(target_model)
    with pytest.raises(ValueError, match="step zero"):
        target.load_state_dict(incoming)
    assert all(not inner.state for inner in target.optimizers)
    _assert_model_state(target_model, model_before)


def test_finite_positive_state_loads_and_next_adamw_step_matches():
    source_model = _model()
    source = _optimizer(source_model)
    for param in source_model.parameters():
        param.grad = torch.full_like(param, 0.25)
    source.step()
    assert all(int(state["step"].item()) == 1
        for inner in source.optimizers for state in inner.state.values())
    incoming = _independent_flat(source.state_dict())
    assert _moment_storage_ptrs(source).isdisjoint(
        value.untyped_storage().data_ptr() for key, value in incoming.items()
        if key.startswith("state.") and key.endswith((".exp_avg", ".exp_avg_sq", ".max_exp_avg_sq"))
    )

    restored_model = _model()
    restored_model.load_state_dict(source_model.state_dict())
    restored = _optimizer(restored_model)
    restored.load_state_dict(incoming)
    assert _moment_storage_ptrs(source).isdisjoint(_moment_storage_ptrs(restored))

    for left, right in zip(source_model.parameters(), restored_model.parameters(), strict=True):
        left.grad = torch.full_like(left, 0.125)
        right.grad = torch.full_like(right, 0.125)
    source.step()
    restored.step()

    for left, right in zip(source_model.parameters(), restored_model.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    source_state = source.state_dict()
    restored_state = restored.state_dict()
    assert source_state.keys() == restored_state.keys()
    for key in source_state:
        left, right = source_state[key], restored_state[key]
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        else:
            assert left == right


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("exp_avg", float("nan")),
        ("exp_avg", float("inf")),
        ("exp_avg_sq", -1.0),
        ("max_exp_avg_sq", -1.0),
    ],
)
def test_invalid_positive_step_incoming_moments_reject_without_mutation(field, bad_value):
    source_model = _model()
    source = _optimizer(source_model)
    for param in source_model.parameters():
        param.grad = torch.full_like(param, 0.25)
    source.step()
    incoming = _independent_flat(source.state_dict())
    assert all(int(value.item()) == 1 for key, value in incoming.items()
        if key.startswith("state.") and key.endswith(".step"))
    incoming_key = _key(incoming, field)
    incoming[incoming_key] = torch.full_like(incoming[incoming_key], bad_value)

    target_model = _model()
    target = _optimizer(target_model)
    model_before = _copy_model_state(target_model)
    optimizer_lrs_before = [[group["lr"] for group in inner.param_groups]
        for inner in target.optimizers]
    with pytest.raises(ValueError, match="moments"):
        target.load_state_dict(incoming)
    assert all(not inner.state for inner in target.optimizers)
    assert [[group["lr"] for group in inner.param_groups]
        for inner in target.optimizers] == optimizer_lrs_before
    _assert_model_state(target_model, model_before)


def test_flat_state_rejects_arbitrary_extra_key_before_virgin_mutation():
    source = _optimizer(_model())
    incoming = _independent_flat(source.state_dict())
    incoming["unrecognized_metadata"] = "not part of the pinned flat schema"

    target_model = _model()
    target = _optimizer(target_model)
    model_before = _copy_model_state(target_model)
    with pytest.raises(ValueError, match="unknown, missing, or stale"):
        target.load_state_dict(incoming)
    assert all(not inner.state for inner in target.optimizers)
    _assert_model_state(target_model, model_before)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("exp_avg", float("inf")),
        ("exp_avg_sq", -1.0),
        ("max_exp_avg_sq", -1.0),
        ("exp_avg", 1.0),  # initialized step zero must still have zero moments
    ],
)
def test_outbound_live_state_boundary_rejects_corrupt_moments(field, bad_value):
    model = _model()
    optimizer = _optimizer(model)
    optimizer.state_dict()  # supported virgin state materialization, no Adam step
    param = next(param for group in optimizer.optimizers[0].param_groups
        for param in group["params"] if field in optimizer.optimizers[0].state[param])
    optimizer.optimizers[0].state[param][field].fill_(bad_value)

    with pytest.raises(ValueError, match="moments"):
        optimizer.state_dict()

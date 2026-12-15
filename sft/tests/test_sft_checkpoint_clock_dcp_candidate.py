"""Unrun tiny CPU fixtures for SFT manager/optimizer candidate V6.

These construct the real SFT CheckpointManager and optimizer/scheduler classes,
but use a tiny test train-state object. They do not construct SFTTrainer or
qualify FSDP/GPU/full-model restore.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest
import torch
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.checkpoint.api import CheckpointException
from torchtitan.components.checkpointer.dcp import AsyncMode, OPTIMIZER
from torchtitan.components.optimizer import ParamGroupConfig

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / item) for item in (
    "sft/backends/torchtitan", "pretrain/backends/torchtitan", "model/src"
)]

from yuformer_sft_ext.checkpoint import SFTCheckpointManager
from yuformer_sft_ext.lr import SFTLRSchedulersContainer
from yuformer_sft_ext.sft_clocked_optim import SFTClockedGuardedOptimizers, sft_adamw_config
from yuformer_sft_ext.runtime import SFTTrainer


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(3)
        self.linear = torch.nn.Linear(3, 2)


class TinyTrainState(Stateful):
    def __init__(self, step=0):
        self.step = step

    def state_dict(self):
        return {"step": self.step}

    def load_state_dict(self, state):
        if set(state) != {"step"} or type(state["step"]) is not int:
            raise ValueError("bad tiny train-state payload")
        self.step = state["step"]


class TinyCursor(Stateful):
    def __init__(self, cursor=0):
        self.cursor = cursor

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        if set(state) != {"cursor"}:
            raise ValueError("bad tiny cursor payload")
        self.cursor = state["cursor"]


class FlatState(Stateful):
    """DCP input wrapper used only to author a deliberately corrupt fixture."""
    def __init__(self, payload):
        self.payload = payload

    def state_dict(self):
        return self.payload

    def load_state_dict(self, state):
        self.payload = state


def _inner_optimizer_for_parameter(container, parameter):
    owners = [
        inner for inner in container.optimizers
        if any(candidate is parameter for group in inner.param_groups for candidate in group["params"])
    ]
    assert len(owners) == 1
    return owners[0]


def _build(root, *, tensor_lr=False, folder="ckpt", initial_load_path=None,
           initial_load_model_only=False, require_initial_model_load=False,
           require_full_state_resume=False):
    model = TinyNet()
    if tensor_lr:
        group_lr = torch.tensor(0.1, dtype=torch.float32)
        config = SFTClockedGuardedOptimizers.Config(
            implementation="for-loop",
            param_groups=[
                ParamGroupConfig(pattern=r"norm.*\.weight$", optimizer_name="AdamW", optimizer_kwargs={
                    "lr": group_lr.clone(), "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0,
                }),
                ParamGroupConfig(pattern=r".*", optimizer_name="AdamW", optimizer_kwargs={
                    "lr": group_lr.clone(), "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01,
                }),
            ],
        )
    else:
        recipe = sft_adamw_config({
            "lr": 0.01, "adam_betas": (0.9, 0.95), "adam_eps": 1e-8, "weight_decay": 0.01,
        })
        config = SFTClockedGuardedOptimizers.Config(
            param_groups=recipe.param_groups,
            implementation="for-loop",
            optimizer_factory_kwargs_by_name=recipe.optimizer_factory_kwargs_by_name,
        )
    optimizers = config.build(model_parts=[model])
    schedulers = SFTLRSchedulersContainer.Config(
        total_steps=5, warmup_steps=3 if tensor_lr else 2, min_lr_factor=0.1,
        decay_type="cosine",
    ).build(optimizers=optimizers, training_steps=5)
    trainer_state = TinyTrainState()
    cursor = TinyCursor()
    manager_config = SFTCheckpointManager.Config(
        enable=True, folder=str(folder), interval=1, keep_latest_k=0,
        async_mode="disabled", last_save_model_only=False,
        initial_load_path=None if initial_load_path is None else str(initial_load_path),
        initial_load_model_only=initial_load_model_only,
        require_initial_model_load=require_initial_model_load,
        require_full_state_resume=require_full_state_resume,
    )
    manager = manager_config.build(
        dataloader=cursor, model_parts=[model], optimizers=optimizers,
        lr_schedulers=schedulers, states={"train_state": trainer_state},
        sd_adapter=None, base_folder=str(root),
    )
    return model, optimizers, schedulers, trainer_state, cursor, manager


def _adam_steps(flat):
    return [int(value.item()) for key, value in flat.items() if key.startswith("state.") and key.endswith(".step")]


def _update(model, optimizer, scheduler, trainer_state, cursor, grad=0.125):
    optimizer.zero_grad(set_to_none=True)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, grad)
    optimizer.step()
    scheduler.step()
    trainer_state.step += 1
    cursor.cursor = trainer_state.step


def test_real_manager_virgin_step_zero_full_dcp_and_public_model_only_step_zero(tmp_path):
    source = _build(tmp_path)
    model, optimizer, scheduler, trainer_state, cursor, manager = source
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    assert manager.save(0, last_step=True)
    flat = optimizer.state_dict()
    assert _adam_steps(flat) and set(_adam_steps(flat)) == {0}
    for key, value in flat.items():
        if key.endswith(".exp_avg") or key.endswith(".exp_avg_sq"):
            assert torch.count_nonzero(value) == 0

    # TT deliberately treats public load(step=0) as model-only. Separately use
    # the real manager's DCP method to inspect/restore the full step-zero payload.
    target = _build(tmp_path)
    target_model, target_opt, target_sched, target_state, target_cursor, target_manager = target
    target_states = target_manager._flattened_model_states_sd()
    target_manager.dcp_load(
        target_states, checkpoint_id=manager._create_checkpoint_id(0),
        from_hf=False, from_quantized=False,
    )
    target_manager._validate_sft_clock()
    assert target_state.step == 0 and _adam_steps(target_opt.state_dict())
    assert set(_adam_steps(target_opt.state_dict())) == {0}
    for key, expected in before.items():
        torch.testing.assert_close(target_model.state_dict()[key], expected, rtol=0, atol=0)

    model_only = _build(tmp_path)
    _, model_only_opt, _, model_only_state, _, model_only_manager = model_only
    assert model_only_manager.load(step=0)
    assert model_only_state.step == 0
    assert set(_adam_steps(model_only_opt.state_dict())) == {0}
    for item in (manager, target_manager, model_only_manager):
        item.close()


def test_real_manager_positive_checkpoint_restores_exact_next_update(tmp_path):
    model, optimizer, scheduler, state, cursor, manager = _build(tmp_path)
    _update(model, optimizer, scheduler, state, cursor, grad=0.25)
    manager._validate_sft_clock(checkpoint_step=1)
    assert manager.save(1, last_step=True)
    saved_model = {key: value.detach().clone() for key, value in model.state_dict().items()}

    _update(model, optimizer, scheduler, state, cursor, grad=0.375)
    expected_model = {key: value.detach().clone() for key, value in model.state_dict().items()}
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    expected_scheduler = copy.deepcopy(scheduler.state_dict())

    restored = _build(tmp_path)
    model2, optimizer2, scheduler2, state2, cursor2, manager2 = restored
    assert manager2.load(step=1)
    assert state2.step == 1 and cursor2.cursor == 1
    assert scheduler2._sft_defer_optimizer_lr_restore is False
    for key, value in saved_model.items():
        torch.testing.assert_close(model2.state_dict()[key], value, rtol=0, atol=0)
    _update(model2, optimizer2, scheduler2, state2, cursor2, grad=0.375)
    for key, value in expected_model.items():
        torch.testing.assert_close(model2.state_dict()[key], value, rtol=0, atol=0)
    actual_optimizer = optimizer2.state_dict()
    assert actual_optimizer.keys() == expected_optimizer.keys()
    for key, value in expected_optimizer.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(actual_optimizer[key], value, rtol=0, atol=0)
        else:
            assert actual_optimizer[key] == value
    assert scheduler2.state_dict() == expected_scheduler
    manager.close(); manager2.close()


def test_real_manager_corrupt_lr_and_counter_restore_poison_and_refuse_save(tmp_path):
    model, optimizer, scheduler, state, cursor, manager = _build(tmp_path)
    _update(model, optimizer, scheduler, state, cursor, grad=0.25)
    assert manager.save(1, last_step=True)

    for bad_step, bad_lr in ((2, -0.1), (3, 0.75)):
        payload = manager._flattened_model_states_sd()
        flat = copy.deepcopy(optimizer.state_dict())
        lr_key = next(key for key in flat if key.startswith("param_groups.") and key.endswith(".lr"))
        flat[lr_key] = bad_lr
        payload[OPTIMIZER] = FlatState(flat)
        manager.dcp_save(
            payload, checkpoint_id=manager._create_checkpoint_id(bad_step),
            async_mode=AsyncMode.DISABLED,
        )
        target = _build(tmp_path)
        _, _, target_scheduler, target_state, _, target_manager = target
        with pytest.raises(RuntimeError, match="restore failed"):
            target_manager.load(step=bad_step)
        assert target_manager._sft_poisoned and target_state._sft_checkpoint_poisoned
        assert target_scheduler._sft_defer_optimizer_lr_restore is False
        with pytest.raises(RuntimeError, match="poisoned"):
            target_manager.save(bad_step, last_step=True)
        target_manager.close()

    # A finite LR but stale Trainer counter is rejected after DCP state load;
    # the manager poisons both itself and the live test train-state object.
    payload = manager._flattened_model_states_sd()
    payload["train_state"] = FlatState({"step": 2})
    manager.dcp_save(
        payload, checkpoint_id=manager._create_checkpoint_id(4),
        async_mode=AsyncMode.DISABLED,
    )
    target = _build(tmp_path)
    _, _, target_scheduler, target_state, _, target_manager = target
    with pytest.raises(RuntimeError, match="restore failed"):
        target_manager.load(step=4)
    assert target_manager._sft_poisoned and target_state._sft_checkpoint_poisoned
    assert target_scheduler._sft_defer_optimizer_lr_restore is False
    with pytest.raises(RuntimeError, match="poisoned"):
        target_manager.save(4, last_step=True)
    target_manager.close()
    manager.close()


def test_missing_optimizer_dcp_entry_raises_checkpoint_exception_and_poisons(tmp_path):
    model, optimizer, scheduler, state, cursor, source_manager = _build(tmp_path)
    _update(model, optimizer, scheduler, state, cursor)
    payload = source_manager._flattened_model_states_sd()
    payload.pop(OPTIMIZER)
    source_manager.dcp_save(
        payload, checkpoint_id=source_manager._create_checkpoint_id(1),
        async_mode=AsyncMode.DISABLED,
    )

    restored = _build(tmp_path)
    _, _, target_scheduler, target_state, _, target_manager = restored
    with pytest.raises(CheckpointException):
        target_manager.load(step=1)
    assert target_manager._sft_poisoned and target_state._sft_checkpoint_poisoned
    assert target_scheduler._sft_defer_optimizer_lr_restore is False
    with pytest.raises(RuntimeError, match="poisoned"):
        target_manager.save(1, last_step=True)
    with pytest.raises(RuntimeError, match="terminal"):
        target_manager.load(step=1)
    target_state.device = torch.device("cpu")
    with pytest.raises(RuntimeError, match="pre-update LR/clock gate rejected"):
        SFTTrainer.train_step(target_state, iter(()))
    with pytest.raises(RuntimeError, match="terminal"):
        SFTTrainer.state_dict(target_state)
    source_manager.close()
    target_manager.close()


def test_clocked_optimizer_rejects_bad_moments_before_mutation(tmp_path):
    model, optimizer, scheduler, state, cursor, manager = _build(tmp_path)
    flat = optimizer.state_dict()  # canonical virgin state, all steps zero
    moment_key = next(key for key in flat if key.endswith(".exp_avg"))
    variance_key = next(key for key in flat if key.endswith(".exp_avg_sq"))
    cases = []
    nan_state = copy.deepcopy(flat); nan_state[moment_key].view(-1)[0] = float("nan"); cases.append(nan_state)
    inf_state = copy.deepcopy(flat); inf_state[moment_key].view(-1)[0] = float("inf"); cases.append(inf_state)
    negative_variance = copy.deepcopy(flat); negative_variance[variance_key].view(-1)[0] = -1; cases.append(negative_variance)
    nonzero_moment_zero = copy.deepcopy(flat); nonzero_moment_zero[moment_key].view(-1)[0] = 0.5; cases.append(nonzero_moment_zero)
    for bad in cases:
        fresh = _build(tmp_path / f"bad-{len(cases)}")
        _, fresh_opt, _, _, _, fresh_manager = fresh
        with pytest.raises(ValueError):
            fresh_opt.load_state_dict(bad)
        assert all(not inner.state for inner in fresh_opt.optimizers)
        fresh_manager.close()

    # Outbound DCP state refuses live nonfinite moments as well.
    parameter = next(model.parameters())
    optimizer.zero_grad(set_to_none=True)
    for item in model.parameters():
        item.grad = torch.ones_like(item)
    optimizer.step()
    _inner_optimizer_for_parameter(optimizer, parameter).state[parameter]["exp_avg"].view(-1)[0] = float("nan")
    with pytest.raises(ValueError, match="moments"):
        optimizer.state_dict()
    manager.close()


def test_float32_tensor_lr_warmup_uses_tensor_multiply_and_step_clock(tmp_path):
    model, optimizer, scheduler, state, cursor, manager = _build(tmp_path, tensor_lr=True)
    for epoch in range(3):
        optimizer.validate_sft_lrs(epoch, scheduler)
        _update(model, optimizer, scheduler, state, cursor, grad=0.125 + epoch)
        optimizer.validate_sft_clock(epoch + 1, scheduler)
    assert scheduler.state_dict()["last_epoch"] == 3
    manager.close()


def test_failed_restore_terminal_guards_real_sft_methods_without_claiming_ctor():
    trainer = SFTTrainer.__new__(SFTTrainer)
    trainer._sft_terminal = True
    with pytest.raises(RuntimeError, match="terminal"):
        trainer.state_dict()


def test_actual_sft_train_step_method_rejects_negative_lr_before_update_without_ctor(tmp_path):
    model, optimizer, scheduler, state, cursor, manager = _build(tmp_path)
    trainer = SFTTrainer.__new__(SFTTrainer)  # method-only; never label as Trainer construction
    trainer.step = 1  # TT increments before calling train_step
    trainer.device = torch.device("cpu")
    trainer.optimizers = optimizer
    trainer.lr_schedulers = scheduler
    trainer._sft_terminal = False
    trainer._sft_checkpoint_poisoned = False
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    optimizer.optimizers[0].param_groups[0]["lr"] = -0.1
    with pytest.raises(RuntimeError, match="pre-update LR/clock gate"):
        SFTTrainer.train_step(trainer, iter(()))
    assert trainer._sft_terminal
    for name, value in before.items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    manager.close()


def test_clocked_optimizer_rejects_negative_amsgrad_max_without_mutation():
    model = TinyNet()
    config = SFTClockedGuardedOptimizers.Config(
        implementation="for-loop",
        param_groups=[
            ParamGroupConfig(pattern=r"norm.*\.weight$", optimizer_name="AdamW", optimizer_kwargs={
                "lr": 0.01, "betas": (0.9, 0.95), "eps": 1e-8,
                "weight_decay": 0.0, "amsgrad": True,
            }),
            ParamGroupConfig(pattern=r".*", optimizer_name="AdamW", optimizer_kwargs={
                "lr": 0.01, "betas": (0.9, 0.95), "eps": 1e-8,
                "weight_decay": 0.01, "amsgrad": True,
            }),
        ],
    )
    optimizer = config.build(model_parts=[model])
    flat = optimizer.state_dict()
    max_key = next(key for key in flat if key.endswith(".max_exp_avg_sq"))
    flat[max_key].view(-1)[0] = -1
    target = config.build(model_parts=[TinyNet()])
    with pytest.raises(ValueError, match="moments"):
        target.load_state_dict(flat)
    assert all(not inner.state for inner in target.optimizers)


@pytest.mark.parametrize("field,value", [
    ("exp_avg", float("nan")),
    ("exp_avg", float("inf")),
    ("exp_avg_sq", -1.0),
])
def test_actual_dcp_restore_rejects_corrupt_moments_and_poisons(tmp_path, field, value):
    model, optimizer, scheduler, state, cursor, source_manager = _build(tmp_path)
    _update(model, optimizer, scheduler, state, cursor)
    payload = source_manager._flattened_model_states_sd()
    flat = copy.deepcopy(optimizer.state_dict())
    key = next(key for key in flat if key.endswith(f".{field}"))
    flat[key].view(-1)[0] = value
    payload[OPTIMIZER] = FlatState(flat)
    source_manager.dcp_save(
        payload, checkpoint_id=source_manager._create_checkpoint_id(1),
        async_mode=AsyncMode.DISABLED,
    )

    restored = _build(tmp_path)
    _, target_optimizer, _, target_state, _, target_manager = restored
    target_optimizer.state_dict()  # DCP asks Stateful targets for their shape before reading.
    with pytest.raises(RuntimeError, match="restore failed"):
        target_manager.load(step=1)
    assert target_manager._sft_poisoned and target_state._sft_checkpoint_poisoned
    # PyTorch DCP may populate tensors returned by Stateful.state_dict in place
    # before it invokes optimizer.load_state_dict. A failed whole-manager load
    # is therefore not an atomic rollback guarantee. The safety contract is to
    # poison the manager/Trainer and reject every attempted reuse.
    with pytest.raises(RuntimeError, match="poisoned"):
        target_manager.save(1, last_step=True)
    with pytest.raises(RuntimeError, match="terminal"):
        target_manager.load(step=1)
    target_state.device = torch.device("cpu")
    with pytest.raises(RuntimeError, match="pre-update LR/clock gate rejected"):
        SFTTrainer.train_step(target_state, iter(()))
    with pytest.raises(RuntimeError, match="terminal"):
        SFTTrainer.state_dict(target_state)
    source_manager.close()
    target_manager.close()


@pytest.mark.parametrize("field,value,step", [
    ("exp_avg", float("nan"), 1),
    ("exp_avg", float("inf"), 1),
    ("exp_avg_sq", -1.0, 1),
    ("exp_avg", 0.5, 0),  # step-zero moments must remain exactly zero
])
def test_checkpoint_save_rejects_corrupt_moments_and_poisons(tmp_path, field, value, step):
    model, optimizer, scheduler, state, cursor, manager = _build(tmp_path)
    if step:
        optimizer.zero_grad(set_to_none=True)
        for item in model.parameters():
            item.grad = torch.ones_like(item)
        optimizer.step()
        scheduler.step()
        state.step = 1
        cursor.cursor = 1
    else:
        optimizer.state_dict()  # canonical virgin step-zero state
    parameter = next(parameter for parameter in model.parameters() if parameter.requires_grad)
    owner = _inner_optimizer_for_parameter(optimizer, parameter)
    owner.state[parameter][field].view(-1)[0] = value
    with pytest.raises(RuntimeError, match="clock validation failed"):
        manager.save(step, last_step=True)
    assert manager._sft_poisoned and state._sft_checkpoint_poisoned
    manager.close()


def test_fresh_missing_parent_is_allowed_but_declared_parent_must_load(tmp_path):
    fresh = _build(tmp_path / "fresh")
    _, _, _, fresh_state, _, fresh_manager = fresh
    assert fresh_manager.load(step=-1) is False
    assert not fresh_manager._sft_poisoned
    assert not fresh_state._sft_checkpoint_poisoned
    fresh_manager.close()

    required = _build(tmp_path / "required", require_initial_model_load=True)
    _, _, _, required_state, _, required_manager = required
    with pytest.raises(RuntimeError, match="restore failed"):
        required_manager.load(step=-1)
    assert required_manager._sft_poisoned and required_state._sft_checkpoint_poisoned
    assert required_state._sft_terminal
    required_manager.close()


def test_real_tiny_initial_model_only_dcp_loads_declared_parent(tmp_path):
    source = _build(tmp_path / "parent")
    source_model, _, _, _, _, source_manager = source
    expected = {key: value.detach().clone() for key, value in source_model.state_dict().items()}
    assert source_manager.save(0, last_step=True)
    parent_path = source_manager._create_checkpoint_id(0)

    target = _build(tmp_path / "target", initial_load_path=parent_path,
        initial_load_model_only=True, require_initial_model_load=True)
    target_model, target_optimizer, _, target_state, target_cursor, target_manager = target
    assert target_manager.load(step=-1) is True
    assert target_state.step == 0 and target_cursor.cursor == 0
    assert set(_adam_steps(target_optimizer.state_dict())) == {0}
    for key, value in expected.items():
        torch.testing.assert_close(target_model.state_dict()[key], value, rtol=0, atol=0)
    source_manager.close(); target_manager.close()


def test_full_state_resume_rejects_empty_and_step_zero_but_restores_positive_step(tmp_path):
    empty = _build(tmp_path / "empty", require_full_state_resume=True)
    _, _, _, empty_state, _, empty_manager = empty
    with pytest.raises(RuntimeError, match="preflight failed"):
        empty_manager.load(step=-1)
    assert empty_manager._sft_poisoned and empty_state._sft_terminal
    empty_manager.close()

    zero_source = _build(tmp_path / "step-zero")
    assert zero_source[5].save(0, last_step=True)
    zero_target = _build(tmp_path / "step-zero", require_full_state_resume=True)
    with pytest.raises(RuntimeError, match="preflight failed"):
        zero_target[5].load(step=-1)
    assert zero_target[5]._sft_poisoned and zero_target[3]._sft_terminal
    zero_source[5].close(); zero_target[5].close()

    source = _build(tmp_path / "positive")
    _update(source[0], source[1], source[2], source[3], source[4], grad=0.25)
    assert source[5].save(1, last_step=True)
    expected_model = {key: value.detach().clone() for key, value in source[0].state_dict().items()}
    target = _build(tmp_path / "positive", require_full_state_resume=True)
    assert target[5].load(step=-1) is True
    assert target[3].step == 1 and target[4].cursor == 1
    assert set(_adam_steps(target[1].state_dict())) == {1}
    for key, value in expected_model.items():
        torch.testing.assert_close(target[0].state_dict()[key], value, rtol=0, atol=0)
    source[5].close(); target[5].close()


def test_resume_launcher_operational_flags_do_not_rewrite_contract_identity(tmp_path):
    import importlib.util
    from types import SimpleNamespace
    launcher_path = ROOT / "sft/scripts/launch_torchtitan_sft.py"
    spec = importlib.util.spec_from_file_location("sft_launcher_candidate", launcher_path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    checkpoint = SimpleNamespace(require_initial_model_load=True,
        require_full_state_resume=False, initial_load_path="/base/model",
        initial_load_model_only=True)
    config = SimpleNamespace(checkpoint=checkpoint, sft_identity="fixed-contract-sha")
    assert launcher._apply_resume_mode(config, True) is config
    assert config.sft_identity == "fixed-contract-sha"
    assert checkpoint.require_full_state_resume is True
    policy_after_resume = launcher.checkpoint_load_policy_sha256(config)
    fresh_checkpoint = SimpleNamespace(require_initial_model_load=True,
        require_full_state_resume=False, initial_load_path="/base/model",
        initial_load_model_only=True)
    fresh_config = SimpleNamespace(checkpoint=fresh_checkpoint,
        sft_identity="fixed-contract-sha")
    policy_before_resume = launcher.checkpoint_load_policy_sha256(fresh_config)
    assert policy_after_resume != policy_before_resume
    assert checkpoint.initial_load_path is None
    assert checkpoint.initial_load_model_only is False
    command = launcher._worker_command("launch.py", tmp_path / "config.json", 8, True)
    assert command[-1] == "--resume"
    assert launcher._worker_command("launch.py", tmp_path / "config.json", 8, False)[-1] == "--worker"



def test_load_policy_disagreement_rejects_before_native_dcp(tmp_path, monkeypatch):
    values = _build(tmp_path)
    manager = values[5]
    def disagree(policy):
        peer=list(policy); peer[2]=not peer[2]
        return [policy,tuple(peer)]
    monkeypatch.setattr(manager,"_all_gather",disagree)
    with pytest.raises(RuntimeError,match="load policy differs"):
        manager.load(step=-1)
    assert manager._sft_poisoned and values[3]._sft_terminal
    assert values[3].step == 0 and values[4].cursor == 0
    manager.close()


def test_resume_flags_are_typed_and_cannot_keep_parent_fallback(tmp_path):
    with pytest.raises(TypeError,match="explicit bools"):
        _build(tmp_path/"typed",require_initial_model_load="true")
    with pytest.raises(ValueError,match="cannot use an initial-model fallback"):
        _build(tmp_path/"fallback",initial_load_path=tmp_path/"parent",require_full_state_resume=True)

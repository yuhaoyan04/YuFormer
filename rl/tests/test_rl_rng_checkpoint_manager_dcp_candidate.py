"""Unrun two-rank Gloo fixtures for the RL RNG manager V6 candidate.

The TT checkpoint-manager constructor and DCP save/load are real. The
train_state is a tiny Stateful fixture, not RLActionTrainer; this test cannot
establish RL Trainer constructor, journal commit, CUDA RNG, or FSDP qualification.
"""
from __future__ import annotations

import random
import pickle
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.checkpoint.api import CheckpointException
from torchtitan.components.checkpointer.dcp import AsyncMode
from torchtitan.components.optimizer import LRSchedulersContainer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / item) for item in (
    "rl/backends/torchtitan", "pretrain/backends/torchtitan", "model/src"
)]

from yuformer_ext.checkpoint import YuFormerCheckpointManager
from yuformer_ext.optim import adamw_config
from yuformer_rl_ext.rl_rng_checkpoint import RLActionCheckpointManager


_RL_ID = "1" * 64
_SOURCE_ID = "2" * 64


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(3)
        self.linear = torch.nn.Linear(3, 2)

    def forward(self, value):
        return self.linear(self.norm(value))


class TinyConfig:
    def __init__(self, rl_identity=_RL_ID, source_identity=_SOURCE_ID, world=2):
        self.rl_identity = rl_identity
        self.window_source_identity = source_identity
        self.parallelism = type("Parallelism", (), {
            "data_parallel_replicate_degree": world,
            "data_parallel_shard_degree": 1,
            "tensor_parallel_degree": 1,
            "context_parallel_degree": 1,
            "pipeline_parallel_degree": 1,
            "expert_parallel_degree": 1,
        })()


class TinyTrainerState(Stateful):
    def __init__(self, model_parts, step=0, rl_identity=_RL_ID, source_identity=_SOURCE_ID, world=2):
        self.config = TinyConfig(rl_identity, source_identity, world)
        self.model_parts = model_parts
        self.step = step
        self._rl_terminal = False
        self.window_source_identity = source_identity

    def state_dict(self):
        return {"step": self.step, "rl_identity": self.config.rl_identity,
                "window_source_identity": self.config.window_source_identity}

    def load_state_dict(self, state):
        if (state.get("rl_identity") != self.config.rl_identity
                or state.get("window_source_identity") != self.config.window_source_identity
                or type(state.get("step")) is not int):
            raise ValueError("tiny RL train-state identity mismatch")
        self.step = state["step"]


class TinyCursor(Stateful):
    def __init__(self, cursor=0):
        self.cursor = cursor

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = state["cursor"]


class FlatState(Stateful):
    def __init__(self, payload):
        self.payload = payload

    def state_dict(self):
        return self.payload

    def load_state_dict(self, state):
        self.payload = state


def _manager(root, model, optimizer, scheduler, trainer_state, cursor, *, rl=True):
    owner = RLActionCheckpointManager if rl else YuFormerCheckpointManager
    config = owner.Config(
        enable=True, folder="ckpt", interval=1, keep_latest_k=0,
        async_mode="disabled", last_save_model_only=False, initial_load_model_only=False,
    )
    return config.build(
        dataloader=cursor, model_parts=[model], optimizers=optimizer,
        lr_schedulers=scheduler, states={"train_state": trainer_state},
        sd_adapter=None, base_folder=str(root),
    )


def _stack(root, rank, world, *, source_identity=_SOURCE_ID, rl=True):
    torch.manual_seed(1000 + rank)
    # Match the real adamw_config partition, which requires a norm.weight group.
    model = TinyNet()
    opt_config = adamw_config({"lr": 0.01, "adam_betas": (0.9, 0.95), "adam_eps": 1e-8, "weight_decay": 0.01})
    from yuformer_ext.optim import GuardedOptimizers
    opt_config = GuardedOptimizers.Config(
        param_groups=opt_config.param_groups, implementation="for-loop",
        optimizer_factory_kwargs_by_name=opt_config.optimizer_factory_kwargs_by_name,
    )
    optimizer = opt_config.build(model_parts=[model])
    scheduler = LRSchedulersContainer.Config(
        total_steps=4, warmup_steps=1, decay_type="cosine", min_lr_factor=0.1,
    ).build(optimizers=optimizer, training_steps=4)
    trainer_state = TinyTrainerState([model], step=0, source_identity=source_identity, world=world)
    cursor = TinyCursor()
    manager = _manager(root, model, optimizer, scheduler, trainer_state, cursor, rl=rl)
    return model, optimizer, scheduler, trainer_state, cursor, manager


def _expected_next(seed):
    py = random.Random(seed).random()
    numpy = float(np.random.RandomState(seed).random_sample())
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tensor = float(torch.rand((), generator=generator).item())
    return py, numpy, tensor


def _set_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _draw():
    return random.random(), float(np.random.random_sample()), float(torch.rand(()).item())


def _worker(rank, world, init_method, workdir):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    try:
        root = Path(workdir)
        positive_dir = root / "positive"
        src = _stack(positive_dir, rank, world)
        model, optimizer, scheduler, state, cursor, manager = src
        seed = 4000 + rank
        _set_rng(seed)
        expected = _expected_next(seed)
        optimizer.zero_grad(set_to_none=True)
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step(); scheduler.step(); state.step = 1; cursor.cursor = 1
        assert manager.save(1, last_step=True)

        target = _stack(positive_dir, rank, world)
        model2, optimizer2, scheduler2, state2, cursor2, manager2 = target
        # One full-state DCP resume. No second load/draw/restore is performed.
        assert manager2.load(step=1)
        assert state2.step == 1 and manager2._rl_rng_state._pending is None
        actual = _draw()
        assert actual == pytest.approx(expected, rel=0, abs=0)
        rows = [None] * world
        dist.all_gather_object(rows, actual)
        assert rows[0] != rows[1]

        # The real TT step-zero policy is model-only. It must not be represented
        # as exact RNG resume; the target RNG remains the explicit perturb seed.
        initial_dir = root / "initial"
        initial = _stack(initial_dir, rank, world)
        _, _, _, initial_state, _, initial_manager = initial
        _set_rng(6000 + rank)
        assert initial_manager.save(0, last_step=True)
        init_target = _stack(initial_dir, rank, world)
        _, _, _, init_state2, _, init_manager2 = init_target
        perturb_seed = 7000 + rank
        _set_rng(perturb_seed)
        assert init_manager2.load(step=0)
        assert init_state2.step == 0 and init_manager2._rl_rng_state._pending is None
        assert random.random() == random.Random(perturb_seed).random()

        # Corrupt only the ordered rank rows while preserving the actual manager
        # DCP envelope. Every rank sees the same bad checkpoint; post-load
        # refusal must poison the manager and terminalize the train-state.
        bundle = manager._rl_rng_state.state_dict()
        rows = pickle.loads(bundle["rank_states"])
        rows.reverse()
        bad_bundle = {**bundle, "rank_states": pickle.dumps(rows, protocol=4)}
        payload = manager._flattened_model_states_sd()
        payload["rl_rank_rng"] = FlatState(bad_bundle)
        manager.dcp_save(
            payload, checkpoint_id=manager._create_checkpoint_id(2),
            async_mode=AsyncMode.DISABLED,
        )
        bad_target = _stack(positive_dir, rank, world)
        _, _, _, bad_state, _, bad_manager = bad_target
        with pytest.raises(RuntimeError, match="failed"):
            bad_manager.load(step=2)
        assert bad_manager._poisoned and bad_state._rl_terminal
        with pytest.raises(RuntimeError, match="terminal"):
            bad_manager.save(2, last_step=True)

        # A checkpoint written by the previous manager without the RNG entry
        # is not silently treated as an exact RL resume.
        plain_dir = root / "missing-rng"
        plain = _stack(plain_dir, rank, world, rl=False)
        plain_model, plain_opt, plain_sched, plain_state, plain_cursor, plain_manager = plain
        plain_opt.zero_grad(set_to_none=True)
        for parameter in plain_model.parameters():
            parameter.grad = torch.ones_like(parameter)
        plain_opt.step(); plain_sched.step(); plain_state.step = 1; plain_cursor.cursor = 1
        assert plain_manager.save(1, last_step=True)
        missing_target = _stack(plain_dir, rank, world, rl=True)
        _, _, _, missing_state, _, missing_manager = missing_target
        with pytest.raises(CheckpointException):
            missing_manager.load(step=1)
        assert missing_manager._poisoned and missing_state._rl_terminal

        # Configured topology changes fail before a resumed window can be used.
        topology_target = _stack(positive_dir, rank, world)
        _, _, _, topology_state, _, topology_manager = topology_target
        topology_state.config.parallelism.data_parallel_replicate_degree = 1
        topology_state.config.parallelism.data_parallel_shard_degree = 1
        with pytest.raises(RuntimeError):
            topology_manager.load(step=1)
        assert topology_manager._poisoned and topology_state._rl_terminal

        # Source identity mismatch is rejected before any subsequent draw/save.
        mismatch = _stack(positive_dir, rank, world, source_identity="3" * 64)
        _, _, _, mismatch_state, _, mismatch_manager = mismatch
        with pytest.raises(RuntimeError):
            mismatch_manager.load(step=1)
        assert mismatch_manager._poisoned and mismatch_state._rl_terminal
        with pytest.raises(RuntimeError, match="terminal"):
            mismatch_manager.save(1, last_step=True)

        for item in (manager, manager2, initial_manager, init_manager2, bad_manager,
                     plain_manager, missing_manager, topology_manager, mismatch_manager):
            item.close()
    finally:
        dist.destroy_process_group()


def test_actual_manager_two_rank_gloo_rng_restore_and_failclosed_cases(tmp_path):
    init_file = tmp_path / "gloo-init"
    mp.spawn(
        _worker,
        args=(2, f"file://{init_file}", str(tmp_path)),
        nprocs=2,
        join=True,
    )


def _single_rank_worker(rank, init_method, workdir):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=1)
    try:
        root = Path(workdir)
        source = _stack(root, rank, 1)
        model, optimizer, scheduler, state, cursor, manager = source
        _set_rng(8100)
        expected = _expected_next(8100)
        optimizer.zero_grad(set_to_none=True)
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step(); scheduler.step(); state.step = 1; cursor.cursor = 1
        assert manager.save(1, last_step=True)
        target = _stack(root, rank, 1)
        _, _, _, target_state, _, target_manager = target
        assert target_manager.load(step=1)
        assert target_state.step == 1
        assert _draw() == pytest.approx(expected, rel=0, abs=0)
        manager.close(); target_manager.close()
    finally:
        dist.destroy_process_group()


def test_actual_manager_single_rank_gloo_rng_roundtrip(tmp_path):
    init_file = tmp_path / "single-gloo-init"
    mp.spawn(_single_rank_worker, args=(f"file://{init_file}", str(tmp_path)), nprocs=1, join=True)

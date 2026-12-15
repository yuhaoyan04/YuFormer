"""Bounded synchronous native DCP with real tiny GRPO/Adam continuation."""
from __future__ import annotations

import sys
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "model/src"),
    str(ROOT / "rl/src"),
    str(ROOT / "pretrain/backends/torchtitan"),
    str(ROOT / "rl/backends/torchtitan"),
    str(ROOT / "rl/tests"),
]

import yuformer_rl_ext.rl_dcp_checkpoint as rl_checkpoint
import test_tiny_actual_grpo_trainstep_dcp as tiny


def test_real_tiny_rl_dcp_per_item_sync_writer_roundtrip(tmp_path, monkeypatch):
    """Actual tiny actor+AdamW DCP continuation with writer option observed."""
    options = []
    real_writer = rl_checkpoint.DurableFileSystemWriter

    def observe_writer(path, **kwargs):
        options.append(kwargs.get("single_file_per_rank"))
        return real_writer(path, **kwargs)

    monkeypatch.setattr(rl_checkpoint, "DurableFileSystemWriter", observe_writer)
    # This existing test performs a real baseline save, real GRPO/AdamW updates,
    # native RL manifest/marker publication, cold full-state restore, worker
    # ACK, and bitwise continuation of model, optimizer moments, LR scheduler,
    # RNG, and action-window cursor. It owns/destroys its one-rank Gloo group.
    tiny.test_real_train_step_schema4_dcp_resume_matches_uninterrupted_two_updates(tmp_path)

    assert options
    assert all(value is False for value in options)


def test_sync_override_preserves_async_and_hf_super_paths(monkeypatch, tmp_path):
    """The real subclass delegates these paths to its parent implementation."""
    calls = []
    from torchtitan.components.checkpointer.dcp import AsyncMode
    from yuformer_rl_ext.rl_rng_checkpoint import RLActionCheckpointManager

    def parent_save(self, state, checkpoint_id, async_mode,
                    enable_garbage_collection=False, to_hf=False):
        calls.append((async_mode, to_hf, enable_garbage_collection))
        return "parent-path"

    monkeypatch.setattr(RLActionCheckpointManager, "dcp_save", parent_save, raising=False)
    manager = object.__new__(rl_checkpoint.RLActionDurableCheckpointManager)
    assert manager.dcp_save({}, str(tmp_path), AsyncMode.ASYNC,
                            enable_garbage_collection=True) == "parent-path"
    assert manager.dcp_save({}, str(tmp_path), AsyncMode.DISABLED,
                            enable_garbage_collection=True, to_hf=True) == "parent-path"
    assert calls == [(AsyncMode.ASYNC, False, True), (AsyncMode.DISABLED, True, True)]


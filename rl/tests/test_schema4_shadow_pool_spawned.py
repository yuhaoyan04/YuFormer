"""Unrun actual spawned shadow-pool CPU integration fixtures.

These reuse the repository's real tiny GRPO/DCP method-shell fixture. They do
not claim a complete GPU Trainer constructor, FSDP2, a large model, or service
throughput qualification.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import pytest
import torch.distributed as dist

ROOT = Path(os.environ.get("YUFORMER_REPO_ROOT",
    Path(__file__).resolve().parents[2])).resolve()
sys.path[:0] = [str(ROOT / "rl/src"), str(ROOT / "rl/backends/torchtitan"),
    str(ROOT / "model/src"), str(ROOT / "pretrain/backends/torchtitan"),
    str(ROOT / "sft/src"), str(ROOT / "rl/tests")]

import test_schema4_cached_sampler_grpo_dcp as base
from yuformer_rl.durable_rollouts import canonical
from yuformer_rl.schema4_sampler_pool import (
    ShadowDCPInstallRefused, _recv_pipe_bytes_until,
)
from yuformer_rl_ext import rl_dcp_checkpoint


def _shadow_context(monkeypatch, tmp_path, *, run_intent="new_run"):
    original = base.Schema4SamplerPoolConfig
    staging_root = str((tmp_path / "private-shadow-stage").resolve())

    def shadow_config(**kwargs):
        return original(**kwargs,
            install_mode="shadow_cpu_v2",
            shadow_staging_root=staging_root,
            shadow_max_model_state_bytes=256 << 20,
            shadow_max_two_actor_resident_bytes=512 << 20,
            shadow_max_generation_bytes=256 << 20,
            shadow_chunk_bytes=8 << 20,
            shadow_lock_timeout_seconds=10.0)

    monkeypatch.setattr(base, "Schema4SamplerPoolConfig", shadow_config)
    return base._make_context(tmp_path, run_intent=run_intent)


def _init_cpu_dist(tmp_path):
    assert not dist.is_initialized()
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}",
        rank=0, world_size=1)


def _pool(loader):
    result = loader.sampler_pool
    assert result is not None
    assert result.config.install_mode == "shadow_cpu_v2"
    return result


def test_spawned_shadow_pool_baseline_and_real_grpo_update_install_new_head(tmp_path, monkeypatch):
    _init_cpu_dist(tmp_path)
    active = []
    try:
        trainer, actor, _, _, loader, manager = _shadow_context(monkeypatch, tmp_path)
        active.append((manager, loader))
        assert manager.load() is True
        pool = _pool(loader)
        before = pool.worker_status(base.WORKER)
        before_head = loader.journal.sampler_policy_head()
        assert before["policy_head_sha256"] == before_head["policy_head_sha256"]
        assert before["actor_weight_sha256"] == before_head["actor_weight_sha256"]
        assert before["observed_actual_weight_sha256"] == before_head["actor_weight_sha256"]
        assert before["sampler_generation"] == 1 and not before["terminal"]
        assert pool._processes[base.WORKER].is_alive()

        base._one_real_update(trainer, actor, loader, manager, update_index=0)
        after = pool.worker_status(base.WORKER)
        after_head = loader.journal.sampler_policy_head()
        assert after["policy_head_sha256"] == after_head["policy_head_sha256"]
        assert after["policy_head_sha256"] != before["policy_head_sha256"]
        assert after["actor_weight_sha256"] == after_head["actor_weight_sha256"]
        assert after["observed_actual_weight_sha256"] == after_head["actor_weight_sha256"]
        assert after["sampler_generation"] == before["sampler_generation"] + 1
        assert after["rng_state_sha256"] == before["rng_state_sha256"]
        assert after["cursor"] >= before["cursor"]
        assert not after["terminal"] and pool._processes[base.WORKER].is_alive()
        assert loader.journal.dcp_bridge_state()["state"] == "ACTIVE"
        assert loader.journal.worker_binding(base.WORKER)["acknowledged_epoch"] == loader.journal.meta("epoch")
    finally:
        try:
            base._cleanup_active_contexts_preserving_primary(active)
        finally:
            dist.destroy_process_group()


def test_malformed_pipe_request_is_refused_without_killing_old_worker_before_valid_install(
        tmp_path, monkeypatch):
    _init_cpu_dist(tmp_path)
    active = []
    try:
        trainer, actor, _, _, loader, manager = _shadow_context(monkeypatch, tmp_path)
        active.append((manager, loader))
        assert manager.load() is True
        pool = _pool(loader)
        before = pool.worker_status(base.WORKER)
        real_install = loader.checkpoint_installer

        def malformed_then_install(**kwargs):
            connection = pool._connections[base.WORKER]
            raw = b"{"
            connection.send_bytes(raw)
            refused_raw = _recv_pipe_bytes_until(connection, max_bytes=4096,
                deadline=time.monotonic() + pool.config.rpc_timeout_seconds)
            refusal = json.loads(refused_raw)
            assert canonical(refusal) == refused_raw
            assert refusal["status"] == "REFUSED"
            assert refusal["worker_id"] == base.WORKER
            assert refusal["request_sha256"] == hashlib.sha256(raw).hexdigest()
            assert refusal["stage"] == "request_decode"
            assert refusal["reason_code"] == "invalid_install_request"
            assert pool._processes[base.WORKER].is_alive()
            pending = loader.journal.dcp_bridge_state()
            assert pending["state"] == "INSTALL_PENDING"
            assert pending["dispatch_next_update"] == 0
            pending_txid = loader.journal.active_dcp_resume_context()["transaction_id"]
            assert loader.journal.db.execute(
                "SELECT count(*) FROM dcp_install_acks WHERE transaction_id=?",
                (pending_txid,),
            ).fetchone()[0] == 0
            assert loader.journal.db.execute(
                "SELECT count(*) FROM dispatch_windows WHERE update_index=1"
            ).fetchone()[0] == 0
            still_old = pool.worker_status(base.WORKER)
            assert still_old["policy_head_sha256"] == before["policy_head_sha256"]
            assert still_old["cursor"] == before["cursor"]
            assert not still_old["terminal"]
            return real_install(**kwargs)

        loader.checkpoint_installer = malformed_then_install
        base._one_real_update(trainer, actor, loader, manager, update_index=0)
        after = pool.worker_status(base.WORKER)
        assert after["policy_head_sha256"] != before["policy_head_sha256"]
        assert after["sampler_generation"] == before["sampler_generation"] + 1
        assert pool._processes[base.WORKER].is_alive()
    finally:
        try:
            base._cleanup_active_contexts_preserving_primary(active)
        finally:
            dist.destroy_process_group()


def test_real_dcp_payload_refusal_keeps_old_worker_head_and_no_ack(tmp_path, monkeypatch):
    _init_cpu_dist(tmp_path)
    active = []
    try:
        trainer, actor, _, _, loader, manager = _shadow_context(monkeypatch, tmp_path)
        active.append((manager, loader))
        assert manager.load() is True
        pool = _pool(loader)
        before = pool.worker_status(base.WORKER)
        original_manifest = rl_dcp_checkpoint._manifest
        changed = {"done": False}

        def corrupt_shard_then_manifest(generation, *, generation_id, step):
            if step == 1 and not changed["done"]:
                shards = sorted(path for path in generation.iterdir()
                    if path.is_file() and path.name.endswith(".distcp"))
                assert shards
                # Make the bytes invalid for DCP itself, then generate the
                # matching manifest over those deliberately truncated shards.
                # This proves the shadow model's actual load fails after
                # staging/manifest verification, instead of relying on a
                # possibly ignored first-byte mutation.
                for shard in shards:
                    with shard.open("wb") as stream:
                        stream.write(b"bad")
                        stream.flush()
                changed["done"] = True
            return original_manifest(generation, generation_id=generation_id, step=step)

        monkeypatch.setattr(rl_dcp_checkpoint, "_manifest", corrupt_shard_then_manifest)
        assert trainer.should_continue_training()
        trainer.step += 1
        trainer.train_step(None)
        with pytest.raises(RuntimeError, match="manifest-bound DCP worker install failed") as caught:
            manager.save(trainer.step, last_step=False)
        refusal = caught.value.__cause__
        assert isinstance(refusal, ShadowDCPInstallRefused)
        assert refusal.refusals
        assert all(row["stage"] == "dcp_load_shadow" for row in refusal.refusals)
        assert all(row["reason_code"] == "dcp_load_failed" for row in refusal.refusals)
        assert changed["done"]
        pending = loader.journal.dcp_bridge_state()
        assert pending["state"] == "INSTALL_PENDING"
        assert pending["dispatch_next_update"] == 0
        txid = loader.journal.active_dcp_resume_context()["transaction_id"]
        assert loader.journal.db.execute(
            "SELECT count(*) FROM dcp_install_acks WHERE transaction_id=?", (txid,)
        ).fetchone()[0] == 0
        assert loader.journal.db.execute(
            "SELECT count(*) FROM dispatch_windows WHERE update_index=1"
        ).fetchone()[0] == 0

        after = pool.worker_status(base.WORKER)
        assert after["policy_head_sha256"] == before["policy_head_sha256"]
        assert after["actor_weight_sha256"] == before["actor_weight_sha256"]
        assert after["observed_actual_weight_sha256"] == before["actor_weight_sha256"]
        assert after["sync_epoch"] == before["sync_epoch"]
        assert after["rng_state_sha256"] == before["rng_state_sha256"]
        assert after["cursor"] == before["cursor"]
        assert after["sampler_generation"] == before["sampler_generation"]
        assert not after["terminal"] and pool._processes[base.WORKER].is_alive()
        assert loader.journal.worker_binding(base.WORKER)["acknowledged_epoch"] is None
    finally:
        try:
            base._cleanup_active_contexts_preserving_primary(active)
        finally:
            dist.destroy_process_group()

"""Synthetic weak-reference coverage for bootstrap model lifetime; not run here."""
from __future__ import annotations

import gc
from pathlib import Path
import os
import sys
import importlib.util
import weakref

ROOT = Path(os.environ.get("YUFORMER_REPO_ROOT", Path(__file__).resolve().parents[2])).resolve()
TT = Path(os.environ.get("TORCHTITAN_SOURCE", str(Path(importlib.util.find_spec("torchtitan").origin).resolve().parents[1]))).resolve()
sys.path[:0] = [str(ROOT / "rl/backends/torchtitan"), str(ROOT / "rl/src"),
    str(ROOT / "pretrain/backends/torchtitan"), str(ROOT / "model/src"),
    str(ROOT / "sft/src"), str(ROOT / "rl/tests"), str(TT)]

from yuformer_rl.online_training import weight_digest
from yuformer_rl.schema4_sampler_pool import _build_worker_from_bootstrap_model
from yuformer_rl.tensor_cached_sampler import (
    PolicyHead, SAMPLER_CONTRACT_SHA256, SamplerLimits, TensorCachedSampler,
    WorkerBinding, model_config_sha256,
)
from schema4_sampler_test_factories import worker_model_factory


def _tiny_model_config():
    return {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_layers": 1, "num_heads": 4, "num_kv_heads": 2, "max_seq_len": 16,
        "window_size": 4, "attention_every": 1, "rope_percent": 0.5,
        "qk_norm": True, "attention_output_gate": True, "tie_word_embeddings": True,
    }


def test_bootstrap_model_is_gone_before_worker_serve_entry():
    config = _tiny_model_config()
    probe = worker_model_factory(config)
    expected_config_sha = model_config_sha256(probe)
    del probe
    gc.collect()

    created = {}

    def tracked_factory(model_config):
        model = worker_model_factory(model_config)
        created["model"] = weakref.ref(model)
        created["parameters"] = tuple(weakref.ref(p) for p in model.parameters())
        return model

    worker, ready_model_sha = _build_worker_from_bootstrap_model(
        tracked_factory, config,
        expected_model_config_sha256=expected_config_sha,
        worker_id="tiny-bootstrap-lifetime", incarnation="a" * 64,
        seed=17, group_size=2, max_new_tokens=2, eos_token_id=0)

    # This is the _worker_process_main boundary immediately before READY and
    # serve_schema4_sampler_worker: only the worker-owned copy may remain.
    gc.collect()
    assert created["model"]() is None
    assert all(reference() is None for reference in created["parameters"])
    assert ready_model_sha == expected_config_sha == model_config_sha256(worker.model)

    initial_binding = WorkerBinding(worker.name, worker.worker_incarnation, 0)
    active_binding = WorkerBinding(worker.name, worker.worker_incarnation, 1)
    limits = SamplerLimits(max_group_size=2, max_prompt_tokens=8,
        max_new_tokens=2, max_group_action_tokens=4,
        max_estimated_kv_bytes=1 << 20, max_output_buffer_bytes=1 << 20)
    sampler = TensorCachedSampler(worker.model, binding=initial_binding, limits=limits)
    weight_sha = weight_digest(worker.model)
    head = PolicyHead(run_id="tiny-run", trainer_incarnation="tiny-trainer",
        journal_epoch=0, policy_revision=0, actor_weight_sha256=weight_sha,
        model_config_sha256=ready_model_sha,
        sampler_contract_sha256=SAMPLER_CONTRACT_SHA256)
    sampler.activate_after_install(head, worker_binding=active_binding,
        observed_weight_sha256=weight_sha)
    worker.journal_sampler = sampler
    worker.journal_binding = active_binding
    worker.journal_head = head
    worker.version = head.policy_revision
    worker.sha = weight_sha

    assert worker.version == 0 and worker.sha == weight_sha
    assert worker.model is sampler.model
    assert {id(p) for p in worker.model.parameters()} == {id(p) for p in sampler.model.parameters()}
    assert created["model"]() is None
    assert all(reference() is None for reference in created["parameters"])

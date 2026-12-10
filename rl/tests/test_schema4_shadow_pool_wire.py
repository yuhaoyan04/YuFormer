"""Prepare-only typed wire tests for the opt-in spawned shadow-v2 pool."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(os.environ.get("YUFORMER_REPO_ROOT",
    Path(__file__).resolve().parents[2])).resolve()
sys.path[:0] = [str(ROOT / "rl/src"), str(ROOT / "model/src")]
sys.path.insert(0, str(ROOT / "rl/tests"))

from yuformer_rl.durable_rollouts import canonical
from yuformer_rl.online_training import weight_digest
from yuformer_rl.online_training import NativeRolloutWorker, StaleLease
from yuformer_rl.schema4_sampler_pool import (
    Schema4SamplerPoolConfig, ShadowDCPInstallRefused, WorkerFactoryPin, _decode_worker_bootstrap,
    _encode_worker_bootstrap, build_schema4_sampler_pool,
)
from yuformer_rl.schema4_sampler_worker import (
    _live_actor_weight_digest, _prefixed_weight_digest, _shadow_refusal,
)
from yuformer_rl.schema4_shadow_dcp_installer import ShadowStateBudgetError
from yuformer_rl.schema4_shadow_dcp_installer import _verify_repeated_ack_live_weights
from yuformer_rl.tensor_cached_sampler import (
    PolicyHead, SAMPLER_CONTRACT_SHA256, SamplerLimits, TensorCachedSampler,
    WorkerBinding, model_config_sha256,
)
from schema4_sampler_test_factories import worker_model_factory


def _pool_config(staging_root: str, *, mode: str):
    source_sha = "1" * 64
    pin = WorkerFactoryPin("schema4_sampler_test_factories:worker_model_factory", source_sha)
    journal_pin = WorkerFactoryPin("schema4_sampler_test_factories:worker_journal_factory", source_sha)
    prompt_pin = WorkerFactoryPin("schema4_sampler_test_factories:prompt_resolver", source_sha)
    reward_pin = WorkerFactoryPin("schema4_sampler_test_factories:reward_function", source_sha)
    journal = {"directory": str(Path(staging_root).parent / "journal"),
        "run_sha256": "2" * 64, "checkpoint_contract_sha256": "3" * 64,
        "workers": ["worker-0"]}
    model = {"vocab_size": 64, "hidden_size": 16, "intermediate_size": 32,
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
        "max_seq_len": 24, "window_size": 3, "attention_every": 2,
        "rope_percent": 0.5, "qk_norm": True, "attention_output_gate": True,
        "tie_word_embeddings": True}
    values = dict(worker_ids=("worker-0",), journal_factory=journal_pin,
        model_factory=pin, prompt_resolver=prompt_pin, reward_function=reward_pin,
        worker_journal_config_json=canonical(journal).decode(),
        model_config_json=canonical(model).decode(), group_size=2, max_new_tokens=2,
        eos_token_id=0, sampler_max_group_size=2, sampler_max_prompt_tokens=8,
        sampler_max_new_tokens=2, sampler_max_group_action_tokens=8,
        sampler_max_estimated_kv_bytes=1 << 20, sampler_max_output_buffer_bytes=1 << 20)
    if mode == "shadow_cpu_v2":
        values.update(install_mode=mode, shadow_staging_root=staging_root,
            shadow_max_model_state_bytes=1 << 20,
            shadow_max_two_actor_resident_bytes=2 << 20,
            shadow_max_generation_bytes=4 << 20, shadow_chunk_bytes=1 << 20,
            shadow_lock_timeout_seconds=5.0)
    return Schema4SamplerPoolConfig(**values)


def test_legacy_default_keeps_v1_pool_identity_and_shadow_v2_round_trips(tmp_path):
    legacy = _pool_config(str(tmp_path / "staging"), mode="tiny_inplace_v1")
    legacy_body = legacy.identity_dict()
    assert legacy_body["schema"] == "schema4-sampler-process-pool-config-v1"
    assert "shadow_profile" not in legacy_body
    legacy_rebuilt = build_schema4_sampler_pool(canonical(legacy_body).decode())
    assert legacy_rebuilt.config.identity_dict() == legacy_body

    shadow = _pool_config(str(tmp_path / "staging"), mode="shadow_cpu_v2")
    shadow_body = shadow.identity_dict()
    assert shadow_body["schema"] == "schema4-sampler-process-pool-shadow-v2"
    rebuilt = build_schema4_sampler_pool(canonical(shadow_body).decode())
    assert rebuilt.config.identity_dict() == shadow_body
    assert rebuilt.config.sha256 == shadow.sha256
    assert rebuilt.config.install_mode == "shadow_cpu_v2"

    expected_journal = {"schema_version": 4, "workers": ["worker-0"]}
    packet = _encode_worker_bootstrap(shadow, expected_journal_config=expected_journal,
        worker_id="worker-0", worker_incarnation="a" * 64)
    decoded = _decode_worker_bootstrap(packet)
    assert decoded["shadow_profile"] == shadow_body["shadow_profile"]
    assert decoded["recipe_sha256"] == shadow.sha256


def test_profile_fields_cannot_be_mixed_or_implicitly_inferred(tmp_path):
    legacy = _pool_config(str(tmp_path / "staging"), mode="tiny_inplace_v1")
    with pytest.raises(ValueError, match="legacy install mode rejects shadow"):
        replace(legacy, shadow_staging_root=str(tmp_path / "staging"))

    shadow = _pool_config(str(tmp_path / "staging"), mode="shadow_cpu_v2")
    with pytest.raises(ValueError, match="limited to one worker process"):
        replace(shadow, worker_ids=("worker-0", "worker-1"))
    body = shadow.identity_dict()
    body["schema"] = "schema4-sampler-process-pool-config-v1"
    with pytest.raises(ValueError, match="schema mismatch"):
        build_schema4_sampler_pool(canonical(body).decode())

    body = shadow.identity_dict()
    body["shadow_profile"]["chunk_bytes"] = 0
    with pytest.raises(ValueError, match="positive integer"):
        build_schema4_sampler_pool(canonical(body).decode())


def test_shadow_weight_digest_uses_the_wrapped_core_namespace(tmp_path):
    config = _pool_config(str(tmp_path / "staging"), mode="shadow_cpu_v2")
    model = worker_model_factory(json.loads(config.model_config_json))
    state = model.state_dict()
    wrapped = {"core." + name: value for name, value in state.items()}
    class CoreNamespace(torch.nn.Module):
        def __init__(self, core):
            super().__init__()
            self.core = core

    expected = weight_digest(CoreNamespace(model))
    assert _prefixed_weight_digest(wrapped) == expected
    assert _prefixed_weight_digest(state) != expected
    assert _live_actor_weight_digest(model) == expected


def test_live_actor_digest_detects_storage_mutation_without_version_metadata():
    config = _pool_config("/tmp/rl-shadow-digest-test", mode="shadow_cpu_v2")
    model = worker_model_factory(json.loads(config.model_config_json))
    before = _live_actor_weight_digest(model)
    parameter = next(model.parameters())
    # A .data write can evade ordinary tensor version checks. The durable ACK
    # retry path must still hash live bytes before repeating the ACK.
    with torch.no_grad():
        parameter.data.view(-1)[0].add_(1)
    after = _live_actor_weight_digest(model)
    assert after != before


def test_duplicate_ack_rechecks_current_tensor_bytes_after_data_mutation(tmp_path):
    config = _pool_config(str(tmp_path / "staging"), mode="shadow_cpu_v2")
    model = worker_model_factory(json.loads(config.model_config_json))
    incarnation = "a" * 64
    worker = NativeRolloutWorker("worker-0", model, seed=7,
        group_size=2, max_new_tokens=2, eos_token_id=0,
        worker_incarnation=incarnation)
    # NativeRolloutWorker owns a deepcopy. Bind the sampler to the exact live
    # model the worker serves, rather than mutating the discarded constructor
    # input and accidentally testing the wrong object.
    model = worker.model
    old_binding = WorkerBinding("worker-0", incarnation, 0)
    active_binding = WorkerBinding("worker-0", incarnation, 1)
    limits = SamplerLimits(max_group_size=2, max_prompt_tokens=8,
        max_new_tokens=2, max_group_action_tokens=8,
        max_estimated_kv_bytes=1 << 20, max_output_buffer_bytes=1 << 20)
    sampler = TensorCachedSampler(model, binding=old_binding, limits=limits)
    live_sha = _live_actor_weight_digest(model)
    head = PolicyHead(run_id="2" * 64, trainer_incarnation="3" * 64,
        journal_epoch=1, policy_revision=0, actor_weight_sha256=live_sha,
        model_config_sha256=model_config_sha256(model),
        sampler_contract_sha256=SAMPLER_CONTRACT_SHA256)
    sampler.activate_after_install(head, worker_binding=active_binding,
        observed_weight_sha256=live_sha)
    worker.journal_sampler = sampler
    worker.sha = live_sha
    assert _verify_repeated_ack_live_weights(worker, head) == live_sha
    assert sampler.model is worker.model

    # Direct NumPy storage mutation deliberately bypasses Tensor._version.
    first_parameter = next(model.parameters())
    first_parameter.detach().numpy().reshape(-1)[0] += 1
    with pytest.raises(StaleLease, match="tensor bytes differ"):
        _verify_repeated_ack_live_weights(worker, head)


def test_shadow_refusals_preserve_phase_reason_and_safe_error_type_only():
    worker = SimpleNamespace(name="worker-0", worker_incarnation="a" * 64)
    raw = b"bounded request bytes"
    cases = (
        ("factory_source", RuntimeError("secret path detail"), "factory_source_rejected"),
        ("model_factory", RuntimeError("private constructor detail"), "model_factory_rejected"),
        ("state_budget", ShadowStateBudgetError("internal size detail"), "state_budget_rejected"),
        ("weight_digest", ValueError("private digest detail"), "weight_digest_mismatch"),
        ("sampler_activation", ValueError("private activation detail"), "sampler_activation_rejected"),
    )
    for stage, error, reason in cases:
        refusal = _shadow_refusal(raw, worker=worker, stage=stage, exc=error)
        assert refusal["stage"] == stage
        assert refusal["reason_code"] == reason
        assert refusal["error_type"] == type(error).__name__
        assert "detail" not in canonical(refusal).decode()
    error = ShadowDCPInstallRefused([{
        "worker_id": "worker-0", "stage": "sampler_activation",
        "reason_code": "sampler_activation_rejected", "error_type": "ValueError",
    }])
    assert "sampler_activation_rejected" in str(error)
    assert "ValueError" in str(error)
    assert "private" not in str(error)

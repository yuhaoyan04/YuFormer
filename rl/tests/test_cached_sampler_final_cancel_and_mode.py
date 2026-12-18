"""CPU regressions for cache-mode, terminal state and final cancellation."""
from __future__ import annotations

import threading
from unittest.mock import patch

import torch
import pytest

from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.cached_policy import CachedYuFormerPolicy
from yuformer_rl.tensor_cached_sampler import (
    PolicyHead, SamplerCancelled, SamplerLimits, TensorCachedSampler,
    WorkerBinding, model_config_sha256,
)


def _model():
    torch.manual_seed(14)
    return YuFormerModel(ModelConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_layers=3, num_heads=4, num_kv_heads=2, max_seq_len=32,
        window_size=3, attention_every=2, rope_percent=0.5,
        qk_norm=True, attention_output_gate=True, tie_word_embeddings=True,
    )).eval()


def _sampler(model):
    initial = WorkerBinding("synthetic-worker", "incarnation-1", 0)
    limits = SamplerLimits(
        max_group_size=2, max_prompt_tokens=8, max_new_tokens=2,
        max_group_action_tokens=4, max_estimated_kv_bytes=1 << 20,
        max_output_buffer_bytes=1 << 20,
    )
    sampler = TensorCachedSampler(model, binding=initial, limits=limits)
    head = PolicyHead("synthetic-run", "tiny-trainer", 0, 0, "a" * 64,
                      model_config_sha256(model))
    active = WorkerBinding("synthetic-worker", "incarnation-1", 1)
    sampler.activate_after_install(head, worker_binding=active,
                                   observed_weight_sha256="a" * 64)
    return sampler, head


def _generate_one(sampler, head, *, event=None):
    return sampler.generate_group(
        task_id="synthetic-task", prompt_id="synthetic-prompt",
        sampling_seed=7, prompt_ids=torch.tensor([1, 2]), group_size=2,
        max_new_tokens=1, eos_token_id=0,
        expected_head_sha256=head.digest, cancel_event=event,
    )


def test_cancel_set_inside_final_multinomial_discards_group():
    model = _model()
    sampler, head = _sampler(model)
    event = threading.Event()
    real_multinomial = torch.multinomial

    def sample_then_cancel(probabilities, count, *, generator=None):
        result = real_multinomial(probabilities, count, generator=generator)
        event.set()
        return result

    with patch("torch.multinomial", side_effect=sample_then_cancel):
        with pytest.raises(SamplerCancelled, match="lost during decode"):
            _generate_one(sampler, head, event=event)
    assert event.is_set()


def test_cancel_at_last_snapshot_is_final_return_linearization_point():
    model = _model()
    sampler, head = _sampler(model)
    event = threading.Event()
    original_snapshot = sampler._assert_model_snapshot
    calls = 0

    def snapshot_then_cancel_on_final_check():
        nonlocal calls
        original_snapshot()
        calls += 1
        # Calls are preflight, pre-allocation, post-decode, and final pre-return.
        if calls == 4:
            event.set()

    sampler._assert_model_snapshot = snapshot_then_cancel_on_final_check
    with pytest.raises(SamplerCancelled, match="before group return"):
        _generate_one(sampler, head, event=event)
    assert calls == 4 and event.is_set()


def test_child_only_train_mode_drift_is_rejected_without_cache_mutation():
    model = _model()
    child = model.layers[0]
    child.train()
    assert model.training is False and child.training is True
    with pytest.raises(ValueError, match="cached policy requires eval mode"):
        CachedYuFormerPolicy(model)



def test_child_only_mode_drift_after_policy_creation_rejects_without_cache_mutation():
    model = _model()
    child = model.layers[0]
    policy = CachedYuFormerPolicy(model, policy_version=5)
    cache = policy.new_cache(1, max_tokens=4)
    child.train()
    with pytest.raises(ValueError, match="cached policy requires eval mode"):
        policy.forward_chunk(torch.tensor([[1, 2]]), cache)
    assert model.training is False
    assert cache.cursor == 0 and all(layer is None for layer in cache.layers)

    child.eval()
    prompt = torch.tensor([[1, 2]])
    logits = policy.forward_chunk(prompt, cache)
    with torch.no_grad():
        expected = model(prompt)[:, -1]
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=2e-6)


def test_real_tiny_sampler_keeps_eos_zero_teacher_forced_logprob():
    model = _model()
    sampler, head = _sampler(model)
    prompt = torch.tensor([[1, 2]])
    with torch.no_grad():
        expected_logp = float(model(prompt)[:, -1].log_softmax(-1)[0, 0])

    def choose_eos(probabilities, count, *, generator=None):
        return torch.zeros((probabilities.shape[0], count), dtype=torch.long,
                           device=probabilities.device)

    with patch("torch.multinomial", side_effect=choose_eos):
        group = _generate_one(sampler, head)
    assert len(group.members) == 2
    for member in group.members:
        assert member.response_ids == (0,)
        assert member.action_mask == (True,)
        assert member.terminated is True and member.truncated is False
        assert member.behavior_logprobs[0] == pytest.approx(expected_logp, abs=2e-6)


def test_root_train_mode_after_policy_creation_rejects_before_cache_mutation():
    model = _model()
    policy = CachedYuFormerPolicy(model, policy_version=6)
    cache = policy.new_cache(1, max_tokens=4)
    model.train()
    with pytest.raises(ValueError, match="cached policy requires eval mode"):
        policy.forward_chunk(torch.tensor([[1, 2]]), cache)
    assert cache.cursor == 0 and all(layer is None for layer in cache.layers)
    model.eval()
    logits = policy.forward_chunk(torch.tensor([[1, 2]]), cache)
    with torch.no_grad():
        expected = model(torch.tensor([[1, 2]]))[:, -1]
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=2e-6)


def test_saved_callable_rejects_terminal_without_parameter_mutation():
    model = _model()
    sampler, head = _sampler(model)
    saved = sampler.generate_group
    # Real generation succeeds before the DCP failure marker is set.
    _generate_one(sampler, head)
    versions = tuple(parameter._version for parameter in model.parameters())
    model._yuformer_sampler_install_terminal = True
    assert versions == tuple(parameter._version for parameter in model.parameters())
    with pytest.raises(RuntimeError, match="terminal"):
        saved(task_id="synthetic-task", prompt_id="synthetic-prompt",
              sampling_seed=7, prompt_ids=torch.tensor([1, 2]), group_size=2,
              max_new_tokens=1, eos_token_id=0,
              expected_head_sha256=head.digest)
    with pytest.raises(RuntimeError, match="terminal"):
        sampler.activate_after_install(head, worker_binding=sampler.binding,
                                       observed_weight_sha256=head.actor_weight_sha256)
    with pytest.raises(RuntimeError, match="terminal"):
        sampler._assert_model_snapshot()

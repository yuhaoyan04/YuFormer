"""CPU tiny tests for the opt-in BF16 cached compute view; not run in this task."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import sys

import pytest
import torch

# Install this file as rl/tests/test_bf16_compute_view.py before invoking pytest.
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "model/src"), str(ROOT / "rl/src")]
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.cached_policy import (
    BF16_GPU_CACHED_VIEW_V1, CachedYuFormerPolicy, build_bf16_compute_view,
)
from yuformer_rl.tensor_cached_sampler import (
    PolicyHead, SamplerLimits, TensorCachedSampler, WorkerBinding,
    model_config_sha256,
)


def tiny_model():
    torch.manual_seed(16012)
    return YuFormerModel(ModelConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=3,
        num_heads=4, num_kv_heads=2, max_seq_len=32, window_size=3,
        attention_every=2, rope_percent=.5, qk_norm=True,
        attention_output_gate=True, tie_word_embeddings=True,
    )).eval()


def parameter_bytes_sha(model):
    digest = hashlib.sha256()
    try:
        named = model.named_parameters(remove_duplicate=False)
    except TypeError:
        named = model.named_parameters()
    for name, parameter in named:
        digest.update(name.encode() + b"\0")
        digest.update(str(parameter.dtype).encode() + b"\0")
        digest.update(parameter.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def named_objects(model, method):
    fn = getattr(model, method)
    try:
        return dict(fn(remove_duplicate=False))
    except TypeError:
        return dict(fn())


def test_inference_mode_view_preserves_fp32_master_bytes_objects_buffers_and_aliases():
    master = tiny_model()
    before_params = named_objects(master, "named_parameters")
    before_param_state = {name: (id(p), p.data_ptr(), p._version, str(p.dtype))
                          for name, p in before_params.items()}
    before_sha = parameter_bytes_sha(master)
    before_buffers = named_objects(master, "named_buffers")
    before_buffer_state = {name: (id(b), b.data_ptr(), b._version, str(b.dtype))
                           for name, b in before_buffers.items()}
    with torch.inference_mode():
        view, allocated = build_bf16_compute_view(master, max_parameter_bytes=1 << 20)
        policy = CachedYuFormerPolicy(
            master, compute_profile=BF16_GPU_CACHED_VIEW_V1,
            compute_view_max_bytes=1 << 20,
        )
        assert all(type(parameter._version) is int for parameter in policy.compute_model.parameters())
        cached_logits, _cache = policy.prefill(torch.tensor([[1, 2, 3]]), max_tokens=7)
    after_params = named_objects(master, "named_parameters")
    assert {name: (id(p), p.data_ptr(), p._version, str(p.dtype))
            for name, p in after_params.items()} == before_param_state
    assert parameter_bytes_sha(master) == before_sha
    assert all(p.dtype == torch.float32 for p in master.parameters())
    assert all(p.dtype == torch.bfloat16 and not p.requires_grad for p in view.parameters())
    assert view.embed_tokens.weight is view.lm_head.weight
    assert view.embed_tokens.weight is not master.embed_tokens.weight
    view_buffers = named_objects(view, "named_buffers")
    assert before_buffers.keys() == view_buffers.keys()
    assert all(view_buffers[name] is before_buffers[name] for name in before_buffers)
    assert {name: (id(b), b.data_ptr(), b._version, str(b.dtype))
            for name, b in named_objects(master, "named_buffers").items()} == before_buffer_state
    assert all(view_buffers[name].dtype == before_buffers[name].dtype for name in before_buffers)
    rope_buffers = [buffer for name, buffer in view_buffers.items() if "rope" in name]
    assert rope_buffers and all(buffer.dtype == torch.float32 for buffer in rope_buffers)
    unique = {id(p): p for p in master.parameters()}
    assert allocated == sum(p.numel() * 2 for p in unique.values())
    assert torch.isfinite(cached_logits).all()


def test_cached_compute_matches_parameter_only_bf16_copy_not_full_module_dtype_cast():
    master = tiny_model()
    reference = copy.deepcopy(master)
    try:
        named = reference.named_parameters(remove_duplicate=False)
    except TypeError:
        named = reference.named_parameters()
    for _name, parameter in named:
        parameter.data = parameter.data.to(dtype=torch.bfloat16)
    assert all(buffer.dtype == torch.float32 for buffer in reference.buffers())
    with torch.inference_mode():
        policy = CachedYuFormerPolicy(
            master, compute_profile=BF16_GPU_CACHED_VIEW_V1,
            compute_view_max_bytes=1 << 20,
        )
        cached, _ = policy.prefill(torch.tensor([[1, 2, 3, 4]]), max_tokens=8)
        expected = reference(torch.tensor([[1, 2, 3, 4]]))[:, -1].float()
    torch.testing.assert_close(cached, expected, rtol=3e-3, atol=3e-3)
    assert policy.model is master
    assert policy.compute_model is not master
    assert all(parameter.dtype == torch.float32 for parameter in master.parameters())


def test_cpu_default_uses_original_model_and_compute_view_cap_is_bounded():
    master = tiny_model()
    assert CachedYuFormerPolicy(master).compute_model is master
    with pytest.raises(ValueError, match="cap"):
        build_bf16_compute_view(master, max_parameter_bytes=1)
    master._yuformer_sampler_compute_profile = BF16_GPU_CACHED_VIEW_V1
    master._yuformer_sampler_compute_view_max_bytes = 1 << 20
    with pytest.raises(ValueError, match="exceeds the sampler model marker"):
        CachedYuFormerPolicy(master, compute_view_max_bytes=2 << 20)


def test_master_parameter_change_invalidates_existing_cache_at_decode_boundary():
    master = tiny_model()
    with torch.inference_mode():
        policy = CachedYuFormerPolicy(
            master, compute_profile=BF16_GPU_CACHED_VIEW_V1,
            compute_view_max_bytes=1 << 20,
        )
        _logits, cache = policy.prefill(torch.tensor([[1, 2, 3]]), max_tokens=8)
    with torch.no_grad():
        next(master.parameters()).add_(0.01)
    with pytest.raises(ValueError, match="master parameters"):
        policy.forward_chunk(torch.tensor([[4]]), cache)


def test_master_mode_change_invalidates_existing_cache():
    master = tiny_model()
    policy = CachedYuFormerPolicy(master)
    _logits, cache = policy.prefill(torch.tensor([[1, 2, 3]]), max_tokens=8)
    master.train()
    with pytest.raises(ValueError, match="eval mode"):
        policy.forward_chunk(torch.tensor([[4]]), cache)


def test_cache_owner_prevents_cross_policy_or_cross_head_reuse():
    master = tiny_model()
    first = CachedYuFormerPolicy(master, policy_version=4)
    _logits, cache = first.prefill(torch.tensor([[1, 2, 3]]), max_tokens=8)
    second = CachedYuFormerPolicy(master, policy_version=4)
    with pytest.raises(ValueError, match="another policy head"):
        second.forward_chunk(torch.tensor([[4]]), cache)


def test_tensor_sampler_rejects_profile_mutation_after_activation():
    master = tiny_model()
    master._yuformer_sampler_compute_profile = BF16_GPU_CACHED_VIEW_V1
    master._yuformer_sampler_compute_view_max_bytes = 1 << 20
    old_binding = WorkerBinding("cpu-view-test", "local", 0)
    sampler = TensorCachedSampler(
        master, binding=old_binding,
        limits=SamplerLimits(2, 4, 3, 6, 1 << 20, 4096),
    )
    digest = "a" * 64  # synthetic fixture only; no production ACK claim
    head = PolicyHead("synthetic", "local", 0, 0, digest, model_config_sha256(master))
    sampler.activate_after_install(
        head, worker_binding=WorkerBinding("cpu-view-test", "local", 1),
        observed_weight_sha256=digest,
    )
    sampler._assert_model_snapshot()
    assert sampler.model is master
    master._yuformer_sampler_compute_profile = None
    with pytest.raises(RuntimeError, match="parameters/config changed"):
        sampler._assert_model_snapshot()


def test_tensor_sampler_rejects_compute_view_cap_mutation_after_activation():
    master = tiny_model()
    master._yuformer_sampler_compute_profile = BF16_GPU_CACHED_VIEW_V1
    master._yuformer_sampler_compute_view_max_bytes = 1 << 20
    sampler = TensorCachedSampler(
        master, binding=WorkerBinding("cpu-view-test", "local", 0),
        limits=SamplerLimits(2, 4, 3, 6, 1 << 20, 4096),
    )
    digest = "b" * 64
    sampler.activate_after_install(
        PolicyHead("synthetic", "local", 0, 0, digest, model_config_sha256(master)),
        worker_binding=WorkerBinding("cpu-view-test", "local", 1),
        observed_weight_sha256=digest,
    )
    master._yuformer_sampler_compute_view_max_bytes *= 2
    with pytest.raises(RuntimeError, match="parameters/config changed"):
        sampler._assert_model_snapshot()

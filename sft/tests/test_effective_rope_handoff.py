"""Tiny CPU RoPE/weight/DCP/packed contracts, using only synthetic models.

No exporter, actual checkpoint, admission gate or model release is produced.
Requires the project's pinned Torch/TorchTitan environment for the packed case.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch
import torch.distributed.checkpoint as dcp
import yaml

# Resolve only this checkout, so collection needs no environment-specific root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
for relative in ('model/src', 'sft/src', 'pretrain/backends/torchtitan',
                 'sft/backends/torchtitan'):
    directory = str(PROJECT_ROOT / relative)
    if directory not in sys.path:
        sys.path.insert(0, directory)

from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel


@pytest.fixture(autouse=True)
def preserve_cpu_rng():
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        yield


def tiny(**changes):
    config = ModelConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_layers=2,
        num_heads=4, num_kv_heads=2, max_seq_len=256, window_size=8,
        attention_every=2, rope_every=1, rope_base=10000.0, rope_percent=1.0,
        attention_output_gate=False, qk_norm=False, attn_impl='sdpa',
        tie_word_embeddings=False,
    )
    return replace(config, **changes)


def semantic(config):
    # This is a local declared-config digest, never an observed-parent identity.
    payload = json.dumps(config.to_dict(), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def assert_equal_parameter_state(left, right):
    first, second = left.state_dict(), right.state_dict()
    assert first.keys() == second.keys()
    assert all(torch.equal(value, second[name]) for name, value in first.items())
    for model in (left, right):
        assert not any('rope_cos' in name or 'rope_sin' in name
                       for name in model.state_dict())
        assert {'rope_cos', 'rope_sin'} <= model._non_persistent_buffers_set


def input_fixture():
    tokens = (torch.arange(32, dtype=torch.long)[None, :] % 63) + 1
    # Non-unit spacing makes RoPE effects visible while staying below capacity.
    positions = torch.arange(32, dtype=torch.long)[None, :] * 7
    return tokens, positions


@pytest.mark.parametrize('change', [
    {'rope_base': 1e8}, {'rope_percent': .5}, {'max_seq_len': 512},
    {'window_size': 4}, {'attention_every': 1}, {'rope_every': 2},
], ids=['rope-base', 'rotary-fraction', 'capacity', 'window',
        'full-attention-period', 'rope-period'])
def test_equal_weights_do_not_authenticate_effective_semantics(change, tmp_path):
    torch.manual_seed(123)
    parent = YuFormerModel(tiny()).eval()
    same = YuFormerModel(tiny()).eval()
    changed = YuFormerModel(tiny(**change)).eval()
    weight_file = tmp_path / 'synthetic-weights.pt'
    torch.save(parent.state_dict(), weight_file)
    restored = torch.load(weight_file, map_location='cpu', weights_only=True)
    assert not any('rope_cos' in name or 'rope_sin' in name for name in restored)
    before_cos, before_sin = changed.rope_cos.clone(), changed.rope_sin.clone()
    same.load_state_dict(restored, strict=True)
    changed.load_state_dict(restored, strict=True)
    torch.testing.assert_close(changed.rope_cos, before_cos, rtol=0, atol=0)
    torch.testing.assert_close(changed.rope_sin, before_sin, rtol=0, atol=0)
    assert_equal_parameter_state(parent, same)
    assert_equal_parameter_state(parent, changed)
    assert semantic(parent.config) == semantic(same.config)
    assert semantic(parent.config) != semantic(changed.config)

    tokens, positions = input_fixture()
    with torch.inference_mode():
        expected = parent(tokens, position_ids=positions)
        same_logits = same(tokens, position_ids=positions)
        changed_logits = changed(tokens, position_ids=positions)
    torch.testing.assert_close(expected, same_logits, rtol=0, atol=0)
    assert torch.isfinite(changed_logits).all()

    key = next(iter(change))
    if key == 'max_seq_len':
        # More capacity does not change the same-position math; its cache extent
        # and actual long-input acceptance change. Do not demand false logit drift.
        assert changed.rope_cos.shape[0] == changed.config.max_seq_len == 512
        assert parent.rope_cos.shape[0] == parent.config.max_seq_len == 256
        torch.testing.assert_close(changed.rope_cos[:256], parent.rope_cos, rtol=0, atol=0)
        torch.testing.assert_close(changed.rope_sin[:256], parent.rope_sin, rtol=0, atol=0)
        torch.testing.assert_close(expected, changed_logits, rtol=0, atol=0)
        longer = torch.arange(257, dtype=torch.long)[None, :] % 64
        with pytest.raises(ValueError, match='exceeds max_seq_len'):
            parent(longer)
        with torch.inference_mode():
            extended = changed(longer)
        assert extended.shape == (1, 257, 64) and torch.isfinite(extended).all()
    else:
        # Genuine forward math must expose the changed active semantic switch.
        assert not torch.equal(expected, changed_logits)
        if key == 'rope_base':
            assert parent.rope_cos.shape == changed.rope_cos.shape
            assert not torch.equal(parent.rope_cos, changed.rope_cos)
        elif key == 'rope_percent':
            assert parent.config.rotary_dim != changed.config.rotary_dim
            assert parent.rope_cos.shape[-1] != changed.rope_cos.shape[-1]
        else:
            torch.testing.assert_close(parent.rope_cos, changed.rope_cos, rtol=0, atol=0)
            torch.testing.assert_close(parent.rope_sin, changed.rope_sin, rtol=0, atol=0)
            attribute = {'window_size': 'window_size', 'attention_every': 'is_full',
                         'rope_every': 'use_rope'}[key]
            assert any(getattr(a.self_attn, attribute) != getattr(b.self_attn, attribute)
                       for a, b in zip(parent.layers, changed.layers))


def test_real_dcp_roundtrip_preserves_constructed_nonpersistent_rope(tmp_path):
    torch.manual_seed(456)
    parent = YuFormerModel(tiny()).eval()
    same = YuFormerModel(tiny()).eval()
    changed = YuFormerModel(tiny(rope_base=1e8)).eval()
    changed_cos, changed_sin = changed.rope_cos.clone(), changed.rope_sin.clone()
    checkpoint = tmp_path / 'synthetic-native-dcp'
    dcp.save({'model': parent.state_dict()}, checkpoint_id=checkpoint)
    assert (checkpoint / '.metadata').is_file()
    dcp.load({'model': same.state_dict()}, checkpoint_id=checkpoint)
    dcp.load({'model': changed.state_dict()}, checkpoint_id=checkpoint)
    assert_equal_parameter_state(parent, same)
    assert_equal_parameter_state(parent, changed)
    torch.testing.assert_close(changed.rope_cos, changed_cos, rtol=0, atol=0)
    torch.testing.assert_close(changed.rope_sin, changed_sin, rtol=0, atol=0)
    assert not torch.equal(parent.rope_cos, changed.rope_cos)
    tokens, positions = input_fixture()
    with torch.inference_mode():
        expected = parent(tokens, position_ids=positions)
        actual_same = same(tokens, position_ids=positions)
        actual_changed = changed(tokens, position_ids=positions)
    torch.testing.assert_close(expected, actual_same, rtol=0, atol=0)
    assert not torch.equal(expected, actual_changed)


def test_real_sft_packed_wrapper_preserves_rope_window_full_and_segments(tmp_path):
    # Import the real wrapper lazily: raw-model/DCP cases do not require Titan.
    from yuformer_sft_ext.model import SFTTitanModel
    from yuformer_sft.packed_attention import PackedGQAAttention, packed_layout

    config = tiny(rope_every=2)
    model_yaml = tmp_path / 'synthetic-model.yaml'
    model_yaml.write_text(yaml.safe_dump({'presets': {'tiny': config.to_dict()}}))
    torch.manual_seed(789)
    original = YuFormerModel(config).eval()
    packed = SFTTitanModel(SFTTitanModel.Config(
        preset='tiny', config_path=str(model_yaml), packed_backend='sdpa')).eval()
    packed.core.load_state_dict(original.state_dict(), strict=True)
    assert_equal_parameter_state(original, packed.core)
    assert packed.model_config.to_dict() == config.to_dict()
    torch.testing.assert_close(packed.core.rope_cos, original.rope_cos, rtol=0, atol=0)
    for index, layer in enumerate(packed.core.layers):
        assert isinstance(layer.self_attn, PackedGQAAttention)
        assert layer.self_attn.use_rope == config.use_rope(index)
        assert layer.self_attn.is_full == config.is_full_attn(index)
        assert layer.self_attn.window_size == config.window_size

    # Each document exceeds window8, unlike the previous four-token draft.
    tokens = torch.arange(1, 33, dtype=torch.long)[None, :]
    segments = torch.tensor([[0] * 16 + [1] * 16], dtype=torch.long)
    positions = torch.arange(16, dtype=torch.long)[None, :].repeat(1, 2)
    layout = packed_layout(segments, window_size=8, backend='sdpa')
    query = torch.arange(32)[:, None]
    key = torch.arange(32)[None, :]
    keep = (query >= key) & (segments[0, :, None] == segments[0, None, :])
    torch.testing.assert_close(layout.global_mask, keep[None, None], rtol=0, atol=0)
    torch.testing.assert_close(layout.window_mask, (keep & ((query-key) < 8))[None, None], rtol=0, atol=0)
    assert layout.global_mask[0, 0, 15, 0]
    assert layout.window_mask[0, 0, 15, 8]
    assert not layout.window_mask[0, 0, 15, 7]  # q-k == window is excluded
    assert not layout.global_mask[0, 0, 16, 15]  # no prior-document key

    changed_tokens = tokens.clone()
    changed_tokens[:, :16] = (tokens[:, :16] + 17) % 64
    spaced_positions = positions.clone()
    spaced_positions[:, 16:] *= 7
    with torch.inference_mode():
        actual = packed(tokens, segment_ids=segments, position_ids=positions)
        other_doc_changed = packed(changed_tokens, segment_ids=segments, position_ids=positions)
        isolated_first = original(tokens[:, :16], position_ids=positions[:, :16])
        isolated_second = original(tokens[:, 16:], position_ids=positions[:, 16:])
        spaced = packed(tokens, segment_ids=segments, position_ids=spaced_positions)
        isolated_spaced = original(tokens[:, 16:], position_ids=spaced_positions[:, 16:])
    torch.testing.assert_close(actual[:, :16], isolated_first, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual[:, 16:], isolated_second, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual[:, 16:], other_doc_changed[:, 16:], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(spaced[:, 16:], isolated_spaced, rtol=1e-5, atol=1e-6)
    # Nonuniform relative spacing catches silently ignored position_ids; a mere
    # constant document offset could cancel in relative RoPE attention.
    assert not torch.equal(actual[:, 16:], spaced[:, 16:])

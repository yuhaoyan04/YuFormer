"""Synthetic CPU-only native DCP adapter bridge qualification.

This covers only model-state transport across the three adapters. It does not
qualify a production checkpoint, trusted parent, Trainer, FSDP, GPU or release.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
TORCHTITAN_ROOT = ROOT / "data/posttrain-backends/torchtitan-v0.3.0-sft-padding-v1"
# These are the already-reviewed source roots for the three adapters.
for _path in (
    TORCHTITAN_ROOT,
    ROOT / "pretrain/backends/torchtitan",
    ROOT / "sft/backends/torchtitan",
    ROOT / "sft/src",
    ROOT / "model/src",
    ROOT / "rl/backends/torchtitan",
):
    sys.path.insert(0, str(_path))

from torchtitan.components.checkpointer.base import ModelWrapper
from yuformer_ext.model import YuFormerTitanModel
from yuformer_sft_ext.model import SFTTitanModel
from yuformer_rl_ext.actor import RLTitanActor


TINY_CONFIG = """\
presets:
  tiny-native-bridge:
    vocab_size: 64
    hidden_size: 32
    intermediate_size: 64
    num_layers: 2
    num_heads: 4
    num_kv_heads: 2
    max_seq_len: 16
    window_size: 4
    attention_every: 2
    rope_every: 1
    rope_base: 5000000.0
    rope_percent: 0.5
    qk_norm: true
    attention_output_gate: true
    tie_word_embeddings: true
    pad_token_id: 0
    eos_token_id: 0
"""


def _make_models(tmp_path: Path):
    config_file = tmp_path / "tiny-model-config.yaml"
    config_file.write_text(TINY_CONFIG, encoding="utf-8")
    common = dict(preset="tiny-native-bridge", config_path=str(config_file), sdpa_backend="auto")
    pt = YuFormerTitanModel(YuFormerTitanModel.Config(**common)).cpu().eval()
    sft = SFTTitanModel(SFTTitanModel.Config(**common, packed_backend="sdpa")).cpu().eval()
    rl = RLTitanActor(RLTitanActor.Config(
        **common, logprob_chunk_tokens=8, checkpoint_projection=False
    )).cpu().eval()
    for model in (pt, sft, rl):
        assert sum(parameter.numel() for parameter in model.parameters()) < 1_000_000
        assert all(parameter.device.type == "cpu" for parameter in model.parameters())
        assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    return pt, sft, rl


def _assert_tied(model):
    assert model.core.embed_tokens.weight is model.core.lm_head.weight


def _assert_same_state(expected, actual):
    left, right = expected.state_dict(), actual.state_dict()
    assert set(left) == set(right)
    for key in sorted(left):
        assert left[key].shape == right[key].shape, key
        assert left[key].dtype == right[key].dtype, key
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0, msg=key)


def _save_model(model, directory: Path):
    dcp.save({"model": ModelWrapper([model])}, checkpoint_id=str(directory))


def _load_model(model, directory: Path):
    dcp.load({"model": ModelWrapper([model])}, checkpoint_id=str(directory))


def test_native_dcp_pt_to_sft_to_rl_roundtrip_and_model_semantics(tmp_path):
    torch.manual_seed(20261213)
    pt, sft, rl = _make_models(tmp_path)
    pt_initial = {key: value.detach().clone() for key, value in pt.state_dict().items()}
    _assert_tied(pt)
    _assert_tied(sft)
    _assert_tied(rl)

    pt_checkpoint = tmp_path / "synthetic-pt-dcp"
    sft_checkpoint = tmp_path / "synthetic-sft-dcp"
    _save_model(pt, pt_checkpoint)
    _load_model(sft, pt_checkpoint)
    _assert_same_state(pt, sft)
    _save_model(sft, sft_checkpoint)
    _load_model(rl, sft_checkpoint)
    _assert_same_state(sft, rl)
    for key, original in pt_initial.items():
        torch.testing.assert_close(original, rl.state_dict()[key], rtol=0, atol=0, msg=key)
    _assert_tied(pt)
    _assert_tied(sft)
    _assert_tied(rl)

    # A single unpadded segment should preserve causal PT/SFT logits.
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    positions = torch.arange(ids.shape[1], dtype=torch.long).unsqueeze(0)
    segments = torch.zeros_like(ids)
    with torch.no_grad():
        pt_logits = pt(ids)
        sft_logits = sft(ids, segment_ids=segments, position_ids=positions)
        torch.testing.assert_close(sft_logits, pt_logits, rtol=1e-5, atol=1e-6)

        # RL's contract is selected action log-probability, not hidden states or
        # logits. Compare it with the corresponding full-softmax PT reference.
        rl_inputs = ids[:, :-1]
        next_tokens = ids[:, 1:]
        response_mask = torch.tensor([[False, True, True]], dtype=torch.bool)
        attention_mask = torch.ones_like(rl_inputs, dtype=torch.bool)
        actual_logp = rl(
            rl_inputs,
            next_token_ids=next_tokens,
            response_mask=response_mask,
            attention_mask=attention_mask,
        )
        reference = F.log_softmax(pt(rl_inputs, attention_mask=attention_mask), dim=-1)
        reference = reference.gather(-1, next_tokens.unsqueeze(-1)).squeeze(-1)
        reference = torch.where(response_mask, reference, 0.0)
        torch.testing.assert_close(actual_logp, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("corruption", ["missing_key", "wrong_namespace"])
def test_native_dcp_rejects_malformed_model_namespace(tmp_path, corruption):
    torch.manual_seed(20261213)
    source, target, _ = _make_models(tmp_path)
    state = {key: value.detach().clone() for key, value in ModelWrapper([source]).state_dict().items()}
    if corruption == "missing_key":
        state.pop(sorted(state)[0])
    else:
        state = {f"unexpected.{key}": value for key, value in state.items()}
    malformed = tmp_path / f"synthetic-malformed-{corruption}"
    # Save through native DCP with a plain state mapping, then ask the real
    # ModelWrapper target to load it. No fake manager or custom loader is used.
    dcp.save({"model": state}, checkpoint_id=str(malformed))
    with pytest.raises(dcp.CheckpointException, match="Missing key in checkpoint state_dict"):
        _load_model(target, malformed)

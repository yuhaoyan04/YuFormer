"""Synthetic tiny CPU objective references for packed SFT and clipped GRPO."""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
TORCHTITAN_ROOT = ROOT / "data/posttrain-backends/torchtitan-v0.3.0-sft-padding-v1"
for _path in (
    TORCHTITAN_ROOT,
    ROOT / "model/src",
    ROOT / "pretrain/backends/torchtitan",
    ROOT / "sft/src",
    ROOT / "sft/backends/torchtitan",
    ROOT / "rl/src",
    ROOT / "rl/backends/torchtitan",
):
    sys.path.insert(0, str(_path))

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from yuformer_ext.model import YuFormerTitanModel
from yuformer_sft_ext.model import SFTTitanModel
from yuformer_rl.objectives import grouped_advantages, clipped_policy_loss
from yuformer_rl_ext.actor import RLTitanActor, shifted_actions


TINY_YAML = """\
presets:
  tiny-objective:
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


def _preset(tmp_path):
    path = tmp_path / "tiny-objective.yaml"
    path.write_text(TINY_YAML, encoding="utf-8")
    return path


def _common(path):
    return dict(preset="tiny-objective", config_path=str(path), sdpa_backend="auto")


def _assert_tiny_cpu(model):
    assert sum(parameter.numel() for parameter in model.parameters()) < 1_000_000
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())


def test_sft_packed_segment_boundary_assistant_targets_loss_and_gradients_match_serial_reference(tmp_path):
    torch.manual_seed(31017)
    path = _preset(tmp_path)
    common = _common(path)
    packed = SFTTitanModel(SFTTitanModel.Config(**common, packed_backend="sdpa")).cpu()
    serial = copy.deepcopy(packed).cpu()
    _assert_tiny_cpu(packed)

    # Two independent packed conversations and a right-padding tail:
    # segment 0 = [user,user,assistant,assistant]; segment 1 = [user,assistant].
    # Labels predict the NEXT assistant token: positions1/2 predict3/4,
    # position4 predicts6. Cross-segment and padding next targets are ignored.
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]], dtype=torch.long)
    segment_ids = torch.tensor([[0, 0, 0, 0, 1, 1, -1, -1]], dtype=torch.long)
    position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 0, 0]], dtype=torch.long)
    labels = torch.tensor([[-100, 3, 4, -100, 6, -100, -100, -100]], dtype=torch.long)
    target_count = (labels != -100).sum()
    assert int(target_count) == 3
    assert torch.equal(labels[labels != -100], torch.tensor([3, 4, 6]))
    assert torch.equal(labels[:, :-1][labels[:, :-1] != -100],
                       input_ids[:, 1:][labels[:, :-1] != -100])
    assert labels[0, 3] == -100  # never supervise next segment first token
    assert labels[0, 5:].eq(-100).all()

    packed._skip_lm_head = True
    packed_hidden = packed(input_ids, segment_ids=segment_ids, position_ids=position_ids)
    loss_fn = ChunkedLossWrapper.Config(
        num_chunks=4, loss_fn=CrossEntropyLoss.Config(global_vocab_size=64)
    ).build()
    loss_fn.set_lm_head(packed.core.lm_head)
    packed_loss, _ = loss_fn(packed_hidden, labels, target_count)
    packed_loss.backward()

    # Independent serial reference: each conversation is evaluated alone with
    # reset positions, so no attention can cross the packed boundary.
    ids_a, ids_b = input_ids[:, :4], input_ids[:, 4:6]
    seg_a, seg_b = torch.zeros_like(ids_a), torch.zeros_like(ids_b)
    pos_a = torch.arange(ids_a.shape[1], dtype=torch.long).unsqueeze(0)
    pos_b = torch.arange(ids_b.shape[1], dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        expected_a = serial(ids_a, segment_ids=seg_a, position_ids=pos_a)
        expected_b = serial(ids_b, segment_ids=seg_b, position_ids=pos_b)
        packed_logits = packed.core.lm_head(packed_hidden).float()
        torch.testing.assert_close(packed_logits[:, :4], expected_a, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(packed_logits[:, 4:6], expected_b, rtol=1e-5, atol=1e-6)

    labels_a, labels_b = labels[:, :4], labels[:, 4:6]
    reference_sum = F.cross_entropy(
        expected_a.flatten(0, 1), labels_a.flatten(), ignore_index=-100, reduction="sum"
    ) + F.cross_entropy(
        expected_b.flatten(0, 1), labels_b.flatten(), ignore_index=-100, reduction="sum"
    )
    reference_loss = reference_sum / target_count
    # Recompute with gradients on the independent serial model.
    serial_a = serial(ids_a, segment_ids=seg_a, position_ids=pos_a)
    serial_b = serial(ids_b, segment_ids=seg_b, position_ids=pos_b)
    serial_loss = (
        F.cross_entropy(serial_a.flatten(0, 1), labels_a.flatten(), ignore_index=-100, reduction="sum")
        + F.cross_entropy(serial_b.flatten(0, 1), labels_b.flatten(), ignore_index=-100, reduction="sum")
    ) / target_count
    torch.testing.assert_close(packed_loss.detach(), reference_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(serial_loss.detach(), reference_loss, rtol=1e-5, atol=1e-6)
    serial_loss.backward()
    assert sum(float(p.grad.abs().sum()) for p in packed.parameters() if p.grad is not None) > 0
    packed_params = dict(packed.named_parameters())
    serial_params = dict(serial.named_parameters())
    assert packed_params.keys() == serial_params.keys()
    for name in packed_params:
        assert packed_params[name].grad is not None, name
        assert serial_params[name].grad is not None, name
        torch.testing.assert_close(packed_params[name].grad, serial_params[name].grad,
                                   rtol=5e-4, atol=3e-6, msg=name)


def _manual_scalar_grpo(new_logp, behavior_logp, advantages, response_mask,
                        reference_logp, *, clip_low, clip_high, kl_beta):
    """Independent row/token-loop oracle; intentionally does not call the loss implementation."""
    terms = []
    for row in range(new_logp.shape[0]):
        for column in range(new_logp.shape[1]):
            if not bool(response_mask[row, column]):
                continue
            current = new_logp[row, column]
            old = behavior_logp[row, column]
            ratio = torch.exp(current - old)
            bounded = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
            policy = -torch.minimum(ratio * advantages[row], bounded * advantages[row])
            reference_delta = reference_logp[row, column] - current
            kl = torch.exp(reference_delta) - reference_delta - 1.0
            terms.append(policy + kl_beta * kl)
    assert terms
    return torch.stack(terms).sum() / len(terms)


def test_rl_actor_clipped_grpo_reference_kl_loss_and_parameter_gradients_match_full_logits_oracle(tmp_path):
    torch.manual_seed(31018)
    path = _preset(tmp_path)
    common = _common(path)
    actor = RLTitanActor(RLTitanActor.Config(
        **common, logprob_chunk_tokens=3, checkpoint_projection=False
    )).cpu()
    full_logits = YuFormerTitanModel(YuFormerTitanModel.Config(**common)).cpu()
    full_logits.load_state_dict(actor.state_dict(), strict=True)
    reference_actor = RLTitanActor(RLTitanActor.Config(
        **common, logprob_chunk_tokens=3, checkpoint_projection=False
    )).cpu()
    reference_actor.load_state_dict(actor.state_dict(), strict=True)
    with torch.no_grad():
        reference_actor.core.final_norm.weight.add_(0.02)
    for model in (actor, full_logits, reference_actor):
        _assert_tiny_cpu(model)

    # Prompt tokens are present but not scored; rows have different response
    # lengths and right padding. This exercises the real mask/shift contract.
    tokens = torch.tensor([
        [1, 2, 3, 4, 0],
        [5, 6, 7, 8, 9],
        [10, 11, 12, 13, 0],
        [14, 15, 16, 17, 0],
    ], dtype=torch.long)
    keep = torch.tensor([
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 0],
    ], dtype=torch.bool)
    response = torch.tensor([
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 0],
    ], dtype=torch.bool)
    batch = shifted_actions(tokens, keep, response)
    mask = batch["response_mask"]
    assert mask.sum().item() == 7
    assert (~mask).any()  # user/prompt and padding positions are not scored

    actor_logp = actor(**batch)
    logits = full_logits(batch["input_ids"], attention_mask=batch["attention_mask"]).float()
    full_logp = F.log_softmax(logits, dim=-1).gather(
        -1, batch["next_token_ids"].unsqueeze(-1)
    ).squeeze(-1)
    full_logp = torch.where(mask, full_logp, 0.0)
    torch.testing.assert_close(actor_logp, full_logp, rtol=2e-5, atol=4e-6)
    reference_logp = reference_actor(**batch).detach()
    assert torch.count_nonzero((reference_logp - full_logp.detach())[mask]) > 0

    # One nonconstant four-response group. Its population-normalized advantages
    # have both signs and are all nonzero. Ratios exercise lower clipping,
    # upper clipping, and two in-range policy-gradient branches.
    rewards = torch.tensor([0.0, 4.0, 1.0, 3.0], dtype=torch.float32)
    advantages, eligible = grouped_advantages(rewards, group_size=4)
    assert bool(eligible.all()) and torch.count_nonzero(advantages) == 4
    expected_advantages = torch.tensor([-2.0, 2.0, -1.0, 1.0]) / (math.sqrt(2.5) + 1e-8)
    torch.testing.assert_close(advantages, expected_advantages, rtol=1e-6, atol=1e-7)
    row_ratios = torch.tensor([0.5, 1.6, 1.1, 1.1], dtype=actor_logp.dtype)
    behavior_logp = actor_logp.detach() - row_ratios.log().unsqueeze(1)
    clip_low, clip_high, kl_beta = 0.2, 0.28, 0.07
    ratio = torch.exp(actor_logp.detach() - behavior_logp)
    assert bool((advantages[0] < 0) & (ratio[0][mask[0]] < 1 - clip_low).all())
    assert bool((advantages[1] > 0) & (ratio[1][mask[1]] > 1 + clip_high).all())
    assert bool((ratio[2][mask[2]] > 1 - clip_low).all() & (ratio[2][mask[2]] < 1 + clip_high).all())
    assert bool((ratio[3][mask[3]] > 1 - clip_low).all() & (ratio[3][mask[3]] < 1 + clip_high).all())

    actual_loss, metrics = clipped_policy_loss(
        actor_logp, behavior_logp, advantages, mask,
        clip_low=clip_low, clip_high=clip_high,
        reference_logp=reference_logp, kl_beta=kl_beta, reduction="token_mean",
    )
    assert metrics["scored_tokens"] == 7
    oracle_loss = _manual_scalar_grpo(
        full_logp, behavior_logp, advantages, mask, reference_logp,
        clip_low=clip_low, clip_high=clip_high, kl_beta=kl_beta,
    )
    torch.testing.assert_close(actual_loss.detach(), oracle_loss.detach(), rtol=1e-6, atol=1e-7)
    assert metrics["kl_estimate"] > 0
    actual_loss.backward()
    oracle_loss.backward()
    actor_params = dict(actor.named_parameters())
    reference_params = dict(full_logits.named_parameters())
    assert actor_params.keys() == reference_params.keys()
    total_grad = 0.0
    for name in actor_params:
        left, right = actor_params[name].grad, reference_params[name].grad
        assert left is not None and right is not None, name
        torch.testing.assert_close(left, right, rtol=3e-4, atol=5e-6, msg=name)
        total_grad += float(left.detach().abs().sum())
    assert total_grad > 0.0

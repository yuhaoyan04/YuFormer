"""CPU parity controls for native discontiguous action scoring."""
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'model/src'), str(ROOT/'rl/src'),
               str(ROOT/'pretrain/backends/torchtitan'), str(ROOT/'rl/backends/torchtitan')]
from yuformer_ext.model import YuFormerTitanModel
from yuformer_rl_ext.actor import (
    RLTitanActor, global_token_denominator, policy_loss_sum, shifted_actions,
)
from yuformer_rl_ext.agentic_masks import flattened_action_inputs


def tiny_config(tmp_path):
    path = tmp_path/'model.yaml'
    path.write_text(yaml.safe_dump({'presets': {'tiny': {
        'vocab_size': 64, 'hidden_size': 32, 'intermediate_size': 64,
        'num_layers': 2, 'num_heads': 4, 'num_kv_heads': 2, 'max_seq_len': 32,
        'window_size': 4, 'attention_every': 2, 'rope_percent': .5,
        'qk_norm': True, 'attention_output_gate': True, 'tie_word_embeddings': True}}}))
    return path


def interleaved_fixture():
    # Row 0: prompt, assistant action + generated stop, inserted template,
    # tool observation (including the same token ID as the generated stop),
    # inserted template, assistant action + generated terminal EOS=0.
    tokens = torch.tensor([
        [1, 2, 5, 3, 14, 6, 3, 15, 8, 0],
        [1, 4, 9, 3, 14, 6, 8, 0, 0, 0],
    ], dtype=torch.long)
    keep = torch.tensor([
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    ], dtype=torch.bool)
    action = torch.tensor([
        [0, 0, 1, 1, 0, 0, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 0, 1, 0, 0, 0],
    ], dtype=torch.bool)
    return tokens, keep, action


def test_discontiguous_actions_match_manual_full_prefix_gather_loss_grad_and_denominator(tmp_path):
    torch.manual_seed(20261209)
    config_path = tiny_config(tmp_path)
    actor = RLTitanActor(RLTitanActor.Config(
        preset='tiny', config_path=str(config_path), logprob_chunk_tokens=3)).train()
    reference_model = YuFormerTitanModel(YuFormerTitanModel.Config(
        preset='tiny', config_path=str(config_path))).train()
    reference_model.load_state_dict(actor.state_dict(), strict=True)

    tokens, keep, action_tokens = interleaved_fixture()
    values = flattened_action_inputs(tokens, keep, action_tokens)
    assert values['response_mask'].shape == values['input_ids'].shape == (2, 9)
    assert int(values['response_mask'].sum()) == 7
    # Action target j is selected at predictor slot j-1. Generated stop and
    # EOS=0 count; inserted template and tool tokens do not, even if IDs match.
    assert values['response_mask'][0, 1] and values['next_token_ids'][0, 1] == 5
    assert values['response_mask'][0, 2] and values['next_token_ids'][0, 2] == 3
    assert values['response_mask'][0, 8] and values['next_token_ids'][0, 8] == 0
    assert not values['response_mask'][0, 3:7].any()
    assert values['next_token_ids'][0, 5] == 3 and not values['response_mask'][0, 5]
    assert not values['response_mask'][1, 3:5].any()
    assert torch.count_nonzero(values['next_token_ids'][~values['response_mask']]) > 0

    native_logp = actor(**values)
    logits = reference_model(values['input_ids'], attention_mask=values['attention_mask']).float()
    manual_logp = F.log_softmax(logits, dim=-1).gather(
        -1, values['next_token_ids'].unsqueeze(-1)).squeeze(-1)
    mask = values['response_mask']
    assert torch.count_nonzero(native_logp[~mask]) == 0
    torch.testing.assert_close(native_logp[mask], manual_logp[mask], rtol=2e-6, atol=1e-6)

    divisor, global_count = global_token_denominator(
        mask.sum(dtype=torch.int64), gradient_reduction='sum')
    assert (divisor, global_count) == (7., 7)
    old = manual_logp.detach() + torch.linspace(-.6, .6, manual_logp.numel()).view_as(manual_logp)
    ref = manual_logp.detach() - .025
    advantages = torch.tensor([.7, -.4])
    native_sum, metrics = policy_loss_sum(
        native_logp, old, advantages, mask, reference_logp=ref, kl_beta=.03)
    # Independent per-token clipped GRPO/DAPO-style surrogate plus the
    # configured nonnegative reverse-KL estimator used by the native objective.
    ratio = (manual_logp - old.detach()).exp()
    clipped_ratio = ratio.clamp(1. - .2, 1. + .28)
    advantage_by_token = advantages.detach()[:, None]
    surrogate = -torch.minimum(ratio * advantage_by_token,
                                clipped_ratio * advantage_by_token)
    ref_delta = ref.detach() - manual_logp
    kl = ref_delta.exp() - ref_delta - 1.
    manual_mean = (surrogate + .03 * kl)[mask].mean()
    native_loss = native_sum / divisor
    torch.testing.assert_close(native_loss, manual_mean, rtol=2e-6, atol=1e-6)
    assert metrics['scored_tokens'] == global_count
    native_loss.backward()
    manual_mean.backward()
    for (name, native), (_, manual) in zip(actor.named_parameters(), reference_model.named_parameters()):
        assert native.grad is not None, name
        torch.testing.assert_close(native.grad, manual.grad, rtol=2e-4, atol=4e-6)


def test_first_token_action_is_rejected_and_legacy_suffix_helper_rejects_interleaving():
    tokens, keep, actions = interleaved_fixture()
    actions[0, 0] = True
    with pytest.raises(ValueError, match='visible prefix'):
        flattened_action_inputs(tokens, keep, actions)

    tokens, keep, actions = interleaved_fixture()
    with pytest.raises(ValueError, match='response suffix'):
        shifted_actions(tokens, keep, actions)


def test_all_masked_dummy_batch_keeps_graph_connected_zero(tmp_path):
    actor = RLTitanActor(RLTitanActor.Config(
        preset='tiny', config_path=str(tiny_config(tmp_path)), logprob_chunk_tokens=3))
    tokens, keep, actions = interleaved_fixture()
    actions.zero_()
    values = flattened_action_inputs(tokens, keep, actions)
    actual = actor(**values)
    assert torch.count_nonzero(actual) == 0
    loss, metrics = policy_loss_sum(
        actual, torch.full_like(actual, float('nan')), torch.zeros(2),
        values['response_mask'], reference_logp=torch.full_like(actual, float('nan')),
        kl_beta=.01)
    assert float(loss.detach()) == 0.
    assert metrics['scored_tokens'] == 0
    loss.backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0
               for p in actor.parameters())


@pytest.mark.parametrize('damage', ['shape', 'mask_dtype', 'device', 'left_pad', 'hole', 'action_on_pad'])
def test_discontiguous_adapter_rejects_invalid_layouts(damage):
    tokens, keep, action = interleaved_fixture()
    if damage == 'shape': action = action[:, :-1]
    elif damage == 'mask_dtype': action = action.to(torch.long)
    elif damage == 'device': action = action.to('meta')
    elif damage == 'left_pad': keep[0, 0] = False
    elif damage == 'hole': keep[0, 4] = False
    elif damage == 'action_on_pad': action[1, 8] = True
    with pytest.raises(ValueError):
        flattened_action_inputs(tokens, keep, action)


def test_actor_fail_closes_on_bad_input_shape_and_scored_vocabulary(tmp_path):
    actor = RLTitanActor(RLTitanActor.Config(
        preset='tiny', config_path=str(tiny_config(tmp_path)), logprob_chunk_tokens=3))
    values = flattened_action_inputs(*interleaved_fixture())
    malformed = dict(values)
    malformed['next_token_ids'] = values['next_token_ids'][:, :-1]
    with pytest.raises(ValueError, match='shape/device'):
        actor(**malformed)
    malformed = dict(values)
    malformed['next_token_ids'] = values['next_token_ids'].clone()
    malformed['next_token_ids'][values['response_mask']] = 64
    with pytest.raises(ValueError, match='outside vocabulary'):
        actor(**malformed)
    malformed = dict(values)
    malformed['input_ids'] = values['input_ids'].clone()
    malformed['input_ids'][0, 0] = 64
    with pytest.raises(ValueError, match='outside vocabulary'):
        actor(**malformed)

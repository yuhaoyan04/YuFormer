import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'model/src'), str(ROOT/'pretrain/backends/torchtitan'),
               str(ROOT/'rl/backends/torchtitan')]
from yuformer_ext.model import YuFormerTitanModel
from yuformer_rl_ext.actor import RLTitanActor, shifted_actions, policy_loss_sum, global_token_denominator
from yuformer_rl.objectives import clipped_policy_loss


def model_config(tmp_path, tied=True):
    path = tmp_path/'model.yaml'
    path.write_text(yaml.safe_dump({'presets': {'tiny': {
        'vocab_size': 64, 'hidden_size': 32, 'intermediate_size': 64,
        'num_layers': 2, 'num_heads': 4, 'num_kv_heads': 2, 'max_seq_len': 32,
        'window_size': 4, 'attention_every': 2, 'rope_percent': .5,
        'qk_norm': True, 'attention_output_gate': True, 'tie_word_embeddings': tied}}}))
    return path


def batch():
    tokens = torch.tensor([[4, 5, 6, 0, 0, 0], [7, 8, 9, 10, 11, 0]])
    keep = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    response = torch.tensor([[0, 0, 1, 1, 0, 0], [0, 0, 0, 1, 1, 1]], dtype=torch.bool)
    return shifted_actions(tokens, keep, response)


@pytest.mark.parametrize('tied', [True, False])
@pytest.mark.parametrize('chunk', [1, 3, 128])
def test_native_weight_keys_logprobs_and_all_gradients_match_full_logits(tmp_path, tied, chunk):
    path = model_config(tmp_path, tied)
    torch.manual_seed(20261205)
    actor = RLTitanActor(RLTitanActor.Config(preset='tiny', config_path=str(path), logprob_chunk_tokens=chunk))
    full = YuFormerTitanModel(YuFormerTitanModel.Config(preset='tiny', config_path=str(path)))
    full.load_state_dict(actor.state_dict(), strict=True)
    assert actor.state_dict().keys() == full.state_dict().keys()
    if tied:
        assert actor.core.lm_head.weight is actor.core.embed_tokens.weight
    values = batch();mask = values['response_mask']
    logits = full(values['input_ids'], attention_mask=values['attention_mask']).float()
    expected = logits.log_softmax(-1).gather(-1, values['next_token_ids'][..., None]).squeeze(-1)
    actual = actor(**values)
    assert actual.shape == mask.shape and torch.count_nonzero(actual[~mask]) == 0
    torch.testing.assert_close(actual[mask], expected[mask], rtol=2e-6, atol=1e-6)
    weights = torch.arange(mask.numel()).view_as(actual)+1
    (actual*weights).sum().backward()
    (expected*weights*mask).sum().backward()
    for (name, a), (_, b) in zip(actor.named_parameters(), full.named_parameters()):
        assert a.grad is not None, name
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=4e-6)


def test_shift_keeps_real_eos_zero_and_masks_prompt_and_padding():
    values = batch()
    assert values['response_mask'].sum().item() == 5
    assert (values['response_mask'] & (values['next_token_ids'] == 0)).sum().item() == 2
    assert not values['response_mask'][:, 0].any()


@pytest.mark.parametrize('damage', ['left_pad', 'prompt_scored', 'response_hole', 'pad_scored'])
def test_shift_rejects_ambiguous_masks(damage):
    tokens = torch.tensor([[1, 2, 3, 0, 0]])
    keep = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)
    response = torch.tensor([[0, 0, 1, 1, 0]], dtype=torch.bool)
    if damage == 'left_pad':keep[0, 0] = False
    if damage == 'prompt_scored':response[0, 0] = True
    if damage == 'response_hole':response[0, 3] = False
    if damage == 'pad_scored':response[0, 4] = True
    with pytest.raises(ValueError):shifted_actions(tokens, keep, response)


def test_projection_is_recomputed_and_logits_width_is_bounded(tmp_path):
    actor = RLTitanActor(RLTitanActor.Config(preset='tiny', config_path=str(model_config(tmp_path)), logprob_chunk_tokens=3))
    widths = []
    hook = actor.core.lm_head.register_forward_pre_hook(lambda module, args: widths.append(args[0].shape[0]))
    values = batch();actor(**values).sum().backward();hook.remove()
    assert max(widths) <= 3 and len(widths) == 2*((values['input_ids'].numel()+2)//3)


def test_dummy_rank_connects_all_parameters_and_masks_nonfinite_pad_values(tmp_path):
    actor = RLTitanActor(RLTitanActor.Config(preset='tiny', config_path=str(model_config(tmp_path)), logprob_chunk_tokens=3))
    values = batch();values['response_mask'].zero_()
    logp = actor(**values)
    loss, metrics = policy_loss_sum(logp, torch.full_like(logp, float('nan')), torch.zeros(2), values['response_mask'],
                                   reference_logp=torch.full_like(logp, float('nan')), kl_beta=.01)
    assert float(loss.detach()) == 0 and metrics['scored_tokens'] == 0
    loss.backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in actor.parameters())


def test_token_sum_matches_existing_clipped_kl_reference():
    mask = batch()['response_mask'];torch.manual_seed(31)
    new = (-torch.rand(mask.shape)*3).requires_grad_()
    old = new.detach()+torch.linspace(-.8, .8, mask.numel()).view_as(new)
    reference = new.detach()+.15;adv = torch.tensor([1., -.5])
    loss, metrics = policy_loss_sum(new, old, adv, mask, reference_logp=reference, kl_beta=.05)
    mean, _ = clipped_policy_loss(new, old, adv, mask, reference_logp=reference, kl_beta=.05)
    torch.testing.assert_close(loss, mean*mask.sum())
    assert metrics['scored_tokens'] == 5


def test_masked_target_sentinel_allowed_but_scored_out_of_vocabulary_rejected(tmp_path):
    actor = RLTitanActor(RLTitanActor.Config(preset='tiny', config_path=str(model_config(tmp_path))))
    values = batch();mask = values['response_mask'];values['next_token_ids'][~mask] = -100
    assert torch.isfinite(actor(**values)).all()
    values['next_token_ids'][mask] = 64
    with pytest.raises(ValueError, match='outside vocabulary'):actor(**values)


def test_shifted_target_mutation_never_changes_overlapping_input_tokens():
    values = batch();inputs = values['input_ids'].clone()
    values['next_token_ids'].fill_(-100)
    assert torch.equal(values['input_ids'], inputs)


@pytest.mark.parametrize('invalid', [0, -1, True, 8193])
def test_projection_chunk_budget_rejected(tmp_path, invalid):
    with pytest.raises(ValueError, match='chunk_tokens'):
        RLTitanActor(RLTitanActor.Config(preset='tiny', config_path=str(model_config(tmp_path)), logprob_chunk_tokens=invalid))


def test_global_reduction_choice_is_explicit_and_zero_has_no_divisor():
    assert global_token_denominator(torch.tensor(0), gradient_reduction='mean') == (0., 0)
    assert global_token_denominator(torch.tensor(5), gradient_reduction='sum') == (5., 5)
    with pytest.raises(ValueError):global_token_denominator(torch.tensor(5), gradient_reduction='implicit')
    with pytest.raises(ValueError):global_token_denominator(torch.tensor(-1), gradient_reduction='sum')


def test_two_actual_cpu_ranks_action_update_zero_rank_accumulation_and_native_dcp(tmp_path):
    path = model_config(tmp_path)
    out = tmp_path/'qualification'
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
        str(ROOT/'rl/scripts/qualify_torchtitan_actor_cpu.py'), '--model-config', str(path), '--out', str(out)],
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
        capture_output=True, text=True, timeout=100)
    assert result.returncode == 0, result.stdout[-3000:]+result.stderr[-5000:]
    report = json.loads((out/'qualification.json').read_text())
    assert report['status'] == 'PASS_NATIVE_RL_ACTOR_TWO_RANK_CPU_ONLY'
    assert all(row['dcp_next_update_parameter_delta'] == 0 for row in report['ranks'])
    assert all(row['all_zero_did_not_step'] for row in report['ranks'])

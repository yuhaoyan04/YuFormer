"""Pure tests for observational durable sampling summaries."""
import copy
import gc
from pathlib import Path
import sys
import weakref

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from yuformer_rl.diagnostics import SamplingDistributionAccumulator, summarize_sampled_groups
from yuformer_rl.policy_queue import Rollout


def make_group(prompt_id, prefix, rewards, lengths, terminated):
    rows = []
    for index, (reward, length, ends_eos) in enumerate(zip(rewards, lengths, terminated)):
        response = tuple([index + 1] * (length - 1) + [0]) if ends_eos else tuple([index + 1] * length)
        rows.append(Rollout(prompt_id, f'{prefix}:{index}', 1, 'a' * 64,
            response, tuple(-.25 for _ in response), reward, ends_eos))
    return rows


def test_sampling_summary_reconciles_raw_accepted_zero_buckets_and_token_weights():
    zero_reward = make_group('p-a', 'a-zero', [0., 0., 0., 0.], [2, 2, 3, 3], [True, True, False, False])
    accepted_a = make_group('p-a', 'a-mixed', [0., 1., 0., 1.], [2, 3, 3, 2], [True, True, False, True])
    zero_one = make_group('p-b', 'b-one', [1., 1., 1., 1.], [1, 2, 3, 3], [True, True, False, False])
    zero_constant = make_group('p-c', 'c-constant', [.5, .5, .5, .5], [2, 2, 2, 2], [True] * 4)
    accepted_d = make_group('p-d', 'd-mixed', [1., 0., 1., 0.], [2, 3, 2, 3], [True, False, True, False])
    sampled = [zero_reward, accepted_a, zero_one, zero_constant, accepted_d]
    accepted = [accepted_a, accepted_d]
    zero = [zero_reward, zero_one, zero_constant]
    before = copy.deepcopy((sampled, accepted, zero))

    summary = summarize_sampled_groups(sampled, accepted, zero,
        max_new_tokens=3, eos_token_id=0)

    assert (summary['raw_groups'], summary['accepted_groups'], summary['zero_variance_groups']) == (5, 2, 3)
    assert summary['raw_groups'] == summary['accepted_groups'] + summary['zero_variance_groups']
    assert (summary['zero_variance_reward_zero_groups'], summary['zero_variance_reward_one_groups'],
            summary['zero_variance_other_constant_groups'], summary['zero_variance_low_variance_groups']) == (1, 1, 1, 0)
    assert (summary['raw_rollouts'], summary['accepted_rollouts']) == (20, 8)
    assert (summary['eos_terminated_rollouts'], summary['budget_exhausted_rollouts']) == (13, 7)
    assert (summary['accepted_eos_terminated_rollouts'], summary['accepted_budget_exhausted_rollouts']) == (5, 3)
    assert summary['accepted_action_tokens'] == 20
    assert summary['accepted_action_token_weight_by_prompt'] == {'p-a': .5, 'p-b': 0., 'p-c': 0., 'p-d': .5}
    assert summary['by_prompt']['p-a']['raw_groups'] == 2
    assert summary['by_prompt']['p-a']['accepted_groups'] == 1
    assert summary['by_prompt']['p-a']['zero_variance_groups'] == 1
    assert summary['by_prompt']['p-b']['zero_variance_reward_one_groups'] == 1
    assert summary['by_prompt']['p-c']['zero_variance_other_constant_groups'] == 1
    assert (sampled, accepted, zero) == before


def test_sampling_summary_rejects_unpartitioned_or_misclassified_terminal_groups():
    accepted = make_group('p', 'accepted', [0., 1.], [1, 2], [True, True])
    zero = make_group('q', 'zero', [0., 0.], [1, 2], [True, True])
    with pytest.raises(ValueError, match='partition'):
        summarize_sampled_groups([accepted, zero], [accepted], [], max_new_tokens=3)
    malformed = make_group('p', 'truncated-short', [0., 1.], [1, 2], [False, True])
    with pytest.raises(ValueError, match='consume its cap'):
        summarize_sampled_groups([malformed], [malformed], [], max_new_tokens=3)


def test_streaming_and_list_wrapper_have_identical_summary_without_retaining_zero_payloads():
    zero = make_group('p-a', 'zero', [0., 0.], [4096, 4096], [False, False])
    accepted = make_group('p-b', 'accepted', [0., 1.], [2, 3], [True, True])
    raw = [zero, accepted]
    wrapper = summarize_sampled_groups(raw, [accepted], [zero], max_new_tokens=4096)

    accumulator = SamplingDistributionAccumulator(max_new_tokens=4096)
    row_refs = [weakref.ref(row) for row in zero]
    accumulator.observe(zero, accepted=False)
    accumulator.observe(accepted, accepted=True)
    streamed = accumulator.finalize(expected_raw_groups=2,
        expected_accepted_groups=1, expected_zero_variance_groups=1)
    assert streamed == wrapper

    del zero
    gc.collect()
    assert all(reference() is not None for reference in row_refs)  # still held by the raw fixture
    raw.clear()
    gc.collect()
    assert all(reference() is None for reference in row_refs)


def test_sampling_partition_does_not_silently_deduplicate_groups():
    group = make_group('p', 'g', [0., 1.], [1, 2], [True, True])
    with pytest.raises(ValueError, match='duplicate groups'):
        summarize_sampled_groups([group], [group, group], [], max_new_tokens=3)


def test_terminated_action_length_still_obeys_generation_cap():
    group = make_group('p', 'g', [0., 1.], [4, 4], [True, True])
    accumulator = SamplingDistributionAccumulator(max_new_tokens=3)
    with pytest.raises(ValueError, match='invalid reward, terminal state, or tokens'):
        accumulator.observe(group, accepted=True)

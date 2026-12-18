import pytest

from yuformer_rl_ext.full152_native_callbacks import (
    callback_selectors, prompt_resolver, reward_function,
)


def test_full_vocab_synthetic_reward_and_prompt_identity():
    assert reward_function({"prompt_id": "full152-prompt-1-initial-0-0"},
                           (65535,), False) == 1.0
    assert reward_function({"prompt_id": "full152-prompt-1-initial-0-1"},
                           (65534,), True) == 0.0
    assert prompt_resolver("full152-prompt-1-initial-0-0") == tuple(range(1, 9))


def test_full_profile_rejects_tiny_protocol_and_out_of_vocab_ids():
    with pytest.raises(ValueError):
        prompt_resolver("tiny-prompt-1")
    with pytest.raises(ValueError):
        reward_function({"prompt_id": "full152-prompt-1-initial-0-0"},
                        (65536,), False)


def test_loader_uses_only_the_deferred_owned_pool_contract():
    selectors = callback_selectors()
    assert set(selectors) == {
        "journal_factory", "window_builder", "candidate_provider",
        "resume_context_factory", "actor_weight_digest_factory",
        "sampler_pool_factory",
    }
    assert all(value.startswith("yuformer_rl_ext.full152_native_callbacks:")
               for value in selectors.values())


def test_dispatch_filter_receipt_requires_eight_accepted_and_complete_replacements():
    from yuformer_rl_ext.full152_native_phases import _valid_dispatch_filter_counts
    good = {
        "window_id": "synthetic-window",
        "window_state": "DURABLE_COMMITTED",
        "candidate_groups": 10,
        "accepted_groups": 8,
        "replacement_requests": 2,
        "filtered_low_spread": 1,
        "numeric_invalid": 1,
        "dispositions": {"WINDOW_RESERVED": 8, "FILTERED_LOW_SPREAD": 1,
                        "NUMERIC_INVALID": 1},
        "counts_source": "schema4-dispatch_groups-and-window",
    }
    assert _valid_dispatch_filter_counts(good)
    bad = dict(good, candidate_groups=9)
    assert not _valid_dispatch_filter_counts(bad)
    bad = dict(good, accepted_groups=7)
    assert not _valid_dispatch_filter_counts(bad)

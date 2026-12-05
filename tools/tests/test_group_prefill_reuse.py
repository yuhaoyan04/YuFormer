import importlib.util
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'model/src'), str(ROOT/'rl/src')]
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.cached_policy import CachedYuFormerPolicy

spec = importlib.util.spec_from_file_location('group_prefill_reuse_test', ROOT/'rl/experiments/group_prefill_reuse_v1.py')
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)


def policies(window=4):
    torch.set_num_threads(1);torch.manual_seed(20261205)
    model = YuFormerModel(ModelConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
        num_layers=3, num_heads=4, num_kv_heads=2, max_seq_len=64, window_size=window,
        attention_every=2, rope_percent=.5, qk_norm=True, attention_output_gate=True,
        tie_word_embeddings=True)).eval()
    return model, CachedYuFormerPolicy(model, policy_version=7), candidate.GroupPrefillReusePolicy(model, policy_version=7)


@pytest.mark.parametrize('window', [1, 4])
@pytest.mark.parametrize('chunk', [1, 3, 128])
def test_prefill_decode_matches_private_batched_cache(window, chunk):
    model, baseline, reuse = policies(window)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]]).expand(8, -1).contiguous()
    a, ac = baseline.prefill(ids, chunk_size=chunk)
    b, bc = reuse.prefill(ids, chunk_size=chunk)
    assert reuse.last_prefill_reused is True and bc.batch_size == 8 and bc.cursor == 6
    torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
    # Different next tokens must not mutate/alias another response's KV.
    for i in range(5):
        token = (torch.arange(8)[:, None]+10+i) % 64
        a, b = baseline.forward_chunk(token, ac), reuse.forward_chunk(token, bc)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
    assert bc.cursor == ac.cursor == 11


def test_actual_forwarded_prompt_token_work_is_one_sequence():
    model, baseline, reuse = policies()
    seen = []
    handle = model.embed_tokens.register_forward_pre_hook(lambda module, args: seen.append(args[0].numel()))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]]).expand(8, -1).contiguous()
    baseline.prefill(ids, chunk_size=2);assert sum(seen) == 48
    seen.clear();reuse.prefill(ids, chunk_size=2);assert sum(seen) == 6
    handle.remove()


def test_full_and_window_cache_storage_cannot_alias_response_rows():
    _, _, reuse = policies()
    _, cache = reuse.prefill(torch.tensor([[1, 2, 3, 4, 5]]).expand(8, -1))
    for stored in cache.layers:
        if stored is not None:
            for value in stored:
                assert value.stride(0) > 0
                with torch.inference_mode():
                    before = value[1, :, :1].clone()
                    value[0, :, :1].add_(1)
                    assert torch.equal(value[1, :, :1], before)


@pytest.mark.parametrize('batch', [1, 4])
def test_distinct_or_single_prompts_fall_back_to_normal_batch(batch):
    _, baseline, reuse = policies()
    ids = torch.arange(batch*5).reshape(batch, 5) % 64
    a, _ = baseline.prefill(ids);b, _ = reuse.prefill(ids)
    assert reuse.last_prefill_reused is False
    assert torch.equal(a, b)


def test_seeded_generation_tokens_and_behavior_logprobs_match():
    _, baseline, reuse = policies()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]]).expand(8, -1).contiguous()
    a = baseline.generate(ids, max_new_tokens=12, eos_token_id=63, generator=torch.Generator().manual_seed(31))
    b = reuse.generate(ids, max_new_tokens=12, eos_token_id=63, generator=torch.Generator().manual_seed(31))
    for x, y in zip(a, b):
        assert x['response_ids'] == y['response_ids'] and x['terminated'] == y['terminated']
        torch.testing.assert_close(torch.tensor(x['behavior_logprobs']), torch.tensor(y['behavior_logprobs']), rtol=1e-5, atol=2e-6)


def test_weight_change_refuses_existing_promoted_cache():
    model, _, reuse = policies()
    _, cache = reuse.prefill(torch.tensor([[1, 2, 3]]).expand(8, -1))
    with torch.no_grad():model.embed_tokens.weight.add_(.01)
    with pytest.raises(ValueError, match='weights changed'):
        reuse.forward_chunk(torch.ones((8, 1), dtype=torch.long), cache)


@pytest.mark.parametrize('ids', [torch.tensor([], dtype=torch.long), torch.empty((2, 0), dtype=torch.long)])
def test_empty_or_invalid_prompt_rejected(ids):
    _, _, reuse = policies()
    with pytest.raises(ValueError, match='rank-two'):
        reuse.prefill(ids)

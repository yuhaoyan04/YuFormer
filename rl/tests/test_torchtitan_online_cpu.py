import asyncio
import copy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'model/src'), str(ROOT/'rl/src'),
               str(ROOT/'pretrain/backends/torchtitan'), str(ROOT/'rl/backends/torchtitan')]
from yuformer_rl.cached_policy import CachedYuFormerPolicy
from yuformer_rl.online_training import AsyncReferenceGRPO, response_logprobs, weight_digest
from yuformer_rl.online_checkpoint import save_quiescent, load_quiescent
from yuformer_rl.policy_queue import Rollout
from yuformer_rl_ext.actor import RLTitanActor
from yuformer_rl_ext.online_cpu import NativeOnlineCPUActor, NativeCPUOnlineGRPO, response_actions

spec = importlib.util.spec_from_file_location('native_online_durable_driver', ROOT/'rl/scripts/durable_cpu_online.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
KW = {'reward_identity': 'a'*64, 'reference_identity': 'b'*64}


def reward(prompt, response, terminated):
    return float(response[0] % 2 == prompt['gold'])


def actor(tmp_path, *, tied=True, chunk=3):
    path = tmp_path/'model.yaml'
    if not path.exists():
        path.write_text(yaml.safe_dump({'presets': {'tiny': {
            'vocab_size': 64, 'hidden_size': 32, 'intermediate_size': 64,
            'num_layers': 2, 'num_heads': 4, 'num_kv_heads': 2, 'max_seq_len': 32,
            'window_size': 4, 'attention_every': 2, 'rope_percent': .5,
            'qk_norm': True, 'attention_output_gate': True, 'tie_word_embeddings': tied}}}))
    torch.manual_seed(20261205)
    return NativeOnlineCPUActor(RLTitanActor.Config(
        preset='tiny', config_path=str(path), logprob_chunk_tokens=chunk))


def engine(tmp_path, *, chunk=3):
    model = actor(tmp_path, chunk=chunk)
    return NativeCPUOnlineGRPO(model, torch.optim.AdamW(model.parameters(), lr=.001),
        [{'id': 'p0', 'input_ids': [1, 2, 3], 'gold': 0},
         {'id': 'p1', 'input_ids': [4, 5], 'gold': 1}], reward,
        workers=2, groups_per_update=2, group_size=4, max_new_tokens=3, seed=71)


@pytest.mark.parametrize('tied', [True, False])
@pytest.mark.parametrize('prefill_chunk', [1, 3])
def test_native_keys_cached_decode_and_chunked_action_scores_match_full_core(tmp_path, tied, prefill_chunk):
    model = actor(tmp_path, tied=tied).eval()
    assert model.state_dict().keys() == RLTitanActor(model.titan_config).state_dict().keys()
    assert all(name.startswith('core.') for name in model.state_dict())
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    cached, _ = CachedYuFormerPolicy(model).prefill(ids, chunk_size=prefill_chunk)
    torch.testing.assert_close(cached, model.core(ids)[:, -1].float(), rtol=2e-6, atol=1e-6)
    responses = [(5, 0), (6, 7, 0)]
    actual, mask = response_actions(model, (1, 2), responses)
    expected, expected_mask = response_logprobs(model.core, (1, 2), responses)
    assert torch.equal(mask, expected_mask) and int(mask.sum()) == 5
    torch.testing.assert_close(actual[mask], expected[mask], rtol=2e-6, atol=1e-6)


def fixed_groups(learner):
    result = []
    sha = weight_digest(learner.model)
    for prompt in learner.prompts:
        responses = [(5, 0), (6,), (7, 8, 0), (9, 10)]
        with torch.no_grad():
            if isinstance(learner, NativeCPUOnlineGRPO):
                logp, _ = response_actions(learner.model, prompt['input_ids'], responses)
            else:
                logp, _ = response_logprobs(learner.model, prompt['input_ids'], responses)
        result.append([Rollout(prompt['id'], prompt['id']+':'+str(i), learner.version, sha,
            row, tuple(map(float, logp[i, :len(row)])), float(i % 2), row[-1] == 0)
            for i, row in enumerate(responses)])
    return result


def test_native_update_matches_full_logits_baseline_with_unequal_prompt_response_lengths(tmp_path):
    native = engine(tmp_path)
    core = copy.deepcopy(native.model.core)
    baseline = AsyncReferenceGRPO(core, torch.optim.AdamW(core.parameters(), lr=.001),
        [dict(p) for p in native.prompts], reward, workers=2,
        groups_per_update=2, group_size=4, max_new_tokens=3, seed=71)
    asyncio.run(native.publish(generation_budget=0))
    asyncio.run(baseline.publish(generation_budget=0))
    first = native.update(fixed_groups(native)); second = baseline.update(fixed_groups(baseline))
    assert first['response_tokens'] == second['response_tokens'] == 16
    assert abs(first['loss']-second['loss']) < 1e-6
    for p, q in zip(native.model.core.parameters(), baseline.model.parameters()):
        torch.testing.assert_close(p, q, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize('damage', ['behavior', 'weights', 'version', 'duplicate', 'zero_variance'])
def test_bad_or_unusable_group_never_changes_native_parameters_or_adam(tmp_path, damage):
    learner = engine(tmp_path)
    asyncio.run(learner.publish(generation_budget=0))
    groups = fixed_groups(learner)
    row = groups[0][0]
    if damage == 'behavior':groups[0][0] = replace(row, behavior_logprobs=tuple(x+.01 for x in row.behavior_logprobs))
    if damage == 'weights':groups[0][0] = replace(row, weight_sha256='f'*64)
    if damage == 'version':groups[0][0] = replace(row, policy_version=1)
    if damage == 'duplicate':groups[0][1] = replace(groups[0][1], rollout_id=row.rollout_id)
    if damage == 'zero_variance':groups[0] = [replace(r, reward=0.) for r in groups[0]]
    before = weight_digest(learner.model)
    with pytest.raises(ValueError):learner.update(groups)
    assert weight_digest(learner.model) == before and not learner.optimizer.state
    assert learner.version == learner.total_optimizer_updates == 0


@pytest.mark.parametrize('prefill_reuse', [False, True])
def test_real_native_actor_rollout_journal_checkpoint_and_next_update_resume_exactly(tmp_path, prefill_reuse):
    async def check():
        first = driver.DurableCPUOnline(engine(tmp_path), KW, tmp_path/'run', prefill_compute_reuse=prefill_reuse)
        await first.initialize()
        update_metrics = await first.run_updates(2)
        for metrics in update_metrics:
            sampling = metrics['sampling_distribution']
            assert sampling['raw_groups'] == metrics['durable_tasks_consumed']
            assert sampling['raw_groups'] == sampling['accepted_groups'] + sampling['zero_variance_groups']
            assert sampling['accepted_groups'] == metrics['groups']
            assert sampling['accepted_action_tokens'] == metrics['response_tokens']
            assert sum(row['raw_groups'] for row in sampling['by_prompt'].values()) == sampling['raw_groups']
            assert sum(row['accepted_groups'] for row in sampling['by_prompt'].values()) == sampling['accepted_groups']
            assert sum(row['accepted_action_tokens'] for row in sampling['by_prompt'].values()) == metrics['response_tokens']
            assert abs(sum(sampling['accepted_action_token_weight_by_prompt'].values())-1.) < 1e-12
        pointer = json.loads((tmp_path/'run/latest.json').read_text())
        state = torch.load(tmp_path/'run'/pointer['checkpoint']/'state.pt', weights_only=True)
        assert state['actor'] and all(k.startswith('core.') for k in state['actor'])
        clone = tmp_path/'restarted'
        import shutil
        shutil.copytree(tmp_path/'run', clone)
        resumed = driver.DurableCPUOnline(engine(tmp_path), KW, clone, prefill_compute_reuse=prefill_reuse)
        try:
            await resumed.resume()
            original_result = await first.run_updates(1)
            resumed_result = await resumed.run_updates(1)
            assert original_result[0]['loss'] == resumed_result[0]['loss']
            assert original_result[0]['sampling_distribution'] == resumed_result[0]['sampling_distribution']
            assert first.engine.version == resumed.engine.version == 4
            assert weight_digest(first.engine.model) == weight_digest(resumed.engine.model)
            assert first.journal.state()['policy_version'] == resumed.journal.state()['policy_version']
            for a, b in zip(first.engine.optimizer.state.values(), resumed.engine.optimizer.state.values()):
                for key in a:
                    if isinstance(a[key], torch.Tensor):assert torch.equal(a[key], b[key])
                    else:assert a[key] == b[key]
            for a, b in zip(first.engine.workers, resumed.engine.workers):
                assert a.cursor == b.cursor and a.sha == b.sha
                assert torch.equal(a.generator.get_state(), b.generator.get_state())
        finally:
            first.close();resumed.close()
    asyncio.run(check())


def test_native_projection_configuration_is_checkpoint_identity(tmp_path):
    original = engine(tmp_path)
    asyncio.run(original.run(1))
    save_quiescent(original, tmp_path/'checkpoint', **KW)
    with pytest.raises(ValueError, match='contract mismatch'):
        load_quiescent(engine(tmp_path, chunk=7), tmp_path/'checkpoint', **KW)
    original.model.titan_config.logprob_chunk_tokens = 9
    with pytest.raises(ValueError, match='configuration changed'):
        original.check_runtime('test')


def test_native_bridge_rejects_unhidden_cuda_without_initializing_any_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(ValueError, match='single-process CPU'):
        engine(tmp_path)


@pytest.mark.parametrize('change', ['cuda_visibility', 'process_group'])
def test_runtime_cannot_escape_cpu_isolation_after_construction(tmp_path, monkeypatch, change):
    learner = engine(tmp_path)
    if change == 'cuda_visibility':monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    else:monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    with pytest.raises(ValueError, match='CPU isolation changed'):
        learner.check_runtime('test')

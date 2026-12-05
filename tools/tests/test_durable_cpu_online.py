import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


d = module('durable_cpu_runner_tests', ROOT/'rl/scripts/durable_cpu_online.py')
recipe = module('durable_cpu_runner_recipe_tests', ROOT/'rl/scripts/qualify_cpu_online_recovery.py')


def runner(path, **kwargs):
    engine, contract = recipe.build()
    return d.DurableCPUOnline(engine, contract, path, **kwargs)


@pytest.mark.parametrize('limit', [True, 0, -1, 513, 1.5])
def test_invalid_resampling_budget_refused(tmp_path, limit):
    with pytest.raises(ValueError, match='bounded resampling'):
        runner(tmp_path/'run', max_zero_groups=limit)


def test_explicit_hidden_cuda_required_without_gpu_access(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(ValueError, match='CPU-only'):
        runner(tmp_path/'run')


def test_task_ids_and_seeds_bind_run_version_cursor_and_ordinal(tmp_path):
    r = runner(tmp_path/'run')
    r.journal = SimpleNamespace(config={'run_sha256': 'a'*64})
    virtual = {w.name: {'cursor': 0, 'generated_tokens': 0, 'terminated_responses': 0} for w in r.engine.workers}
    a = r.plan(0, virtual)
    assert r.plan(0, virtual) == a and 0 <= a['seed'] < 2**63
    assert r.plan(1, virtual)['task_id'] != a['task_id']
    virtual['worker0']['cursor'] += 1
    assert r.plan(0, virtual)['task_id'] != a['task_id']
    virtual['worker0']['cursor'] = 0
    r.engine.version += 1
    assert r.plan(0, virtual)['seed'] != a['seed']
    r.journal.config['run_sha256'] = 'b'*64
    assert r.plan(0, virtual)['task_id'] != a['task_id']


@pytest.mark.parametrize('path', ['../other', '/tmp/other', 'journal/elsewhere', 'checkpoints/../outside'])
def test_checkpoint_pointer_cannot_escape_qualified_checkpoints(tmp_path, path):
    r = runner(tmp_path/'run');r.directory.mkdir()
    (r.directory/'latest.json').write_text(json.dumps({'checkpoint': path, 'rollout_binding': None}))
    with pytest.raises(ValueError, match='unsafe native checkpoint pointer'):
        r.checkpoint_from_pointer()


def test_task_rng_is_independent_and_native_sampler_rng_stays_dormant(tmp_path):
    async def check():
        r = runner(tmp_path/'run')
        try:
            await r.initialize()
            before = [w.generator.get_state().clone() for w in r.engine.workers]
            result = await r.run_updates(1)
            assert len(result) == 1 and r.engine.version == 2
            assert all(torch.equal(state, w.generator.get_state()) for state, w in zip(before, r.engine.workers))
            assert r.journal.state()['updates'] == {'COMMITTED': 1}
        finally:
            r.close()
    asyncio.run(check())


def test_resume_different_resampling_contract_refused_before_update(tmp_path):
    async def check():
        r = runner(tmp_path/'run')
        await r.initialize();r.close()
        incompatible = runner(tmp_path/'run', max_zero_groups=32)
        with pytest.raises(ValueError, match='driver/configuration mismatch'):
            await incompatible.resume()
        assert incompatible.engine.total_optimizer_updates == 0
    asyncio.run(check())


def test_optional_prefill_reuse_is_real_and_bound_to_native_resume(tmp_path):
    async def check():
        r = runner(tmp_path/'run', prefill_compute_reuse=True)
        try:
            await r.initialize()
            work = []
            hooks = [w.model.embed_tokens.register_forward_pre_hook(
                lambda module, args: work.append(args[0].numel()) if args[0].shape[1] > 1 else None)
                for w in r.engine.workers]
            rows = await r.run_updates(1)
            for hook in hooks:hook.remove()
            assert sum(work) == rows[0]['durable_tasks_consumed']*3
        finally:
            r.close()
        wrong = runner(tmp_path/'run', prefill_compute_reuse=False)
        with pytest.raises(ValueError, match='driver/configuration mismatch'):
            await wrong.resume()
        restored = runner(tmp_path/'run', prefill_compute_reuse=True)
        try:
            await restored.resume()
            assert restored.engine.version == 2
            assert (await restored.run_updates(1))[0]['policy_version'] == 3
        finally:
            restored.close()
    asyncio.run(check())


def test_driver_options_cannot_change_before_initialization(tmp_path):
    r = runner(tmp_path/'run')
    r.prefill_compute_reuse = True
    with pytest.raises(ValueError, match='driver configuration changed'):
        asyncio.run(r.initialize())
    assert not r.directory.exists()


@pytest.mark.parametrize('seed', [True, -1, 2**63, 1.5])
def test_sampling_seed_requires_explicit_bounded_integer(tmp_path, seed):
    with pytest.raises(ValueError, match='sampling_seed'):
        runner(tmp_path/'run', sampling_seed=seed)


def test_run_container_identity_fences_ids_without_changing_explicit_draws(tmp_path):
    r = runner(tmp_path/'run', sampling_seed=31)
    r.journal = SimpleNamespace(config={'run_sha256': 'a'*64})
    virtual = {w.name: {'cursor': 0, 'generated_tokens': 0, 'terminated_responses': 0} for w in r.engine.workers}
    a = r.plan(0, virtual)
    r.journal.config['run_sha256'] = 'b'*64
    b = r.plan(0, virtual)
    assert a['seed'] == b['seed'] and a['task_id'] != b['task_id']
    other = runner(tmp_path/'other', sampling_seed=32)
    other.journal = SimpleNamespace(config={'run_sha256': 'b'*64})
    assert other.plan(0, virtual)['seed'] != a['seed']


def test_resume_different_sampling_seed_refused_before_update(tmp_path):
    async def check():
        r = runner(tmp_path/'run', sampling_seed=31)
        await r.initialize();r.close()
        different = runner(tmp_path/'run', sampling_seed=32)
        with pytest.raises(ValueError, match='driver/configuration mismatch'):
            await different.resume()
        assert different.engine.total_optimizer_updates == 0
    asyncio.run(check())

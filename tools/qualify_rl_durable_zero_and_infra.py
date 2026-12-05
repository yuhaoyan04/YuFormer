#!/usr/bin/env python3
"""Directed actual CPU controls for zero-variance resampling and verifier errors."""
import argparse
import asyncio
import copy
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


controls = module('qualified_online_controls', ROOT/'tools/qualify_rl_durable_online.py')
driver, recipe, torch = controls.driver, controls.recipe, controls.torch


def zero_reward(prompt, response, terminated):
    return 0.0 if prompt['force_zero'] else float(response[0] % 4 == prompt['gold'])


def infrastructure_reward(prompt, response, terminated):
    return None if prompt['force_zero'] else float(response[0] % 4 == prompt['gold'])


def runner(path, *, mode='zero', maximum=64, hook=None):
    template, _ = recipe.build()
    # First two prompts reproduce the already controlled bootstrap. Every
    # following odd sampler cursor deliberately selects a zero/infra task.
    positives = [{**dict(p), 'force_zero': False} for p in template.prompts[:2]]
    prompts = positives + [{**dict(p), 'id': p['id']+'-directed-zero', 'force_zero': True} for p in positives]
    reward = zero_reward if mode == 'zero' else infrastructure_reward
    engine = recipe.AsyncReferenceGRPO(template.model, torch.optim.AdamW(template.model.parameters(), lr=.003),
        prompts, reward, workers=2, group_size=8, max_new_tokens=3, eos_token_id=63, seed=20261204)
    kwargs = {'reward_identity': driver.digest({'directed_fixture': 'persistent-zero-infra-v1', 'mode': mode}),
        'reference_identity': driver.weight_digest(engine.reference)}
    return driver.DurableCPUOnline(engine, kwargs, path, max_zero_groups=maximum, boundary_hook=hook)


async def resume_to(path, target=5, hook=None):
    result = runner(path, hook=hook)
    try:
        await result.resume()
        trace = await result.run_updates(target-result.engine.version)
        return result, trace
    except BaseException:
        result.close()
        raise


def child(args):
    def stop(boundary, owner):
        if boundary == args.boundary:
            controls.write(args.out.with_name(args.out.name+'.ready.json'), {'boundary': boundary,
                'policy_version_in_memory': owner.engine.version, 'journal': owner.journal.state()})
            signal.pause()
    owner, _ = asyncio.run(resume_to(args.out, hook=stop))
    owner.close()
    raise RuntimeError('directed CPU child missed crash boundary')


def kill_child(path, boundary):
    ready = path.with_name(path.name+'.ready.json')
    command = [sys.executable, str(Path(__file__).resolve()), '--out', str(path), '--child', '--boundary', boundary]
    with path.with_name(path.name+'.log').open('x') as log:
        process = subprocess.Popen(command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '',
            'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
    ticks = int((Path('/proc')/str(process.pid)/'stat').read_text().rsplit(')', 1)[1].split()[19])
    deadline = time.monotonic()+45
    try:
        while not ready.exists():
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('directed CPU child failed before declared boundary')
            time.sleep(.02)
        current = (Path('/proc')/str(process.pid)/'stat').read_text().rsplit(')', 1)[1].split()
        if (int(current[19]) != ticks
                or str(Path(__file__).resolve()).encode() not in (Path('/proc')/str(process.pid)/'cmdline').read_bytes()):
            raise ValueError('owned CPU child identity changed; refusing signal')
        process.kill()
        process.wait(timeout=10)
        if process.returncode != -signal.SIGKILL:
            raise ValueError('directed child did not terminate by SIGKILL')
        return {'pid': process.pid, 'process_start_ticks': ticks, 'returncode': process.returncode,
            **json.loads(ready.read_text())}
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


async def expected_stop(path, mode, maximum):
    r = runner(path, mode=mode, maximum=maximum)
    try:
        await r.initialize()
        before, optimizer = driver.weight_digest(r.engine.model), copy.deepcopy(r.engine.optimizer.state_dict())
        cursors = [(w.cursor, w.generated_tokens, w.terminated_responses) for w in r.engine.workers]
        try:
            await r.run_updates(1)
        except RuntimeError as exc:
            expected = ('bounded zero-variance resampling exhausted' if mode == 'zero' else 'task retry budget exhausted')
            if expected not in str(exc):
                raise
        else:
            raise ValueError('negative control unexpectedly executed an optimizer update')
        state = r.journal.state()
        desired = {'READY': 2} if mode == 'zero' else {'FAILED': 2}
        if (r.engine.version != 1 or r.engine.total_optimizer_updates != 1 or before != driver.weight_digest(r.engine.model)
                or not recipe.equal(optimizer, r.engine.optimizer.state_dict()) or state['updates']
                or state['tasks'] != desired
                or cursors != [(w.cursor, w.generated_tokens, w.terminated_responses) for w in r.engine.workers]):
            raise ValueError('negative zero/infra control mutated optimizer/counters or fabricated scored results')
        return {'case': mode, 'status': 'EXPECTED_BOUNDED_STOP_NO_OPTIMIZER_STEP',
            'model_optimizer_and_sampler_counters_unchanged': True, 'journal': state,
            'policy_version': r.engine.version, 'max_zero_groups': maximum,
            'scope': 'Deliberately untrainable/verifier-unscorable fixture; expected rejection is not a production failure.'}
    finally:
        r.close()


async def qualification(args, admission):
    if args.out.exists():
        raise ValueError('immutable directed online qualification attempt exists')
    driver.require_local_storage(args.out)
    args.out.mkdir(parents=True)
    begin = time.monotonic()
    pins = {str(path.relative_to(ROOT)): driver.file_sha(path) for path in (
        Path(__file__).resolve(), ROOT/'tools/qualify_rl_durable_online.py',
        ROOT/'rl/scripts/durable_cpu_online.py', ROOT/'rl/scripts/qualify_cpu_online_recovery.py',
        *sorted((ROOT/'rl/src').rglob('*.py')), *sorted((ROOT/'model/src').rglob('*.py')))}
    seed = runner(args.out/'seed')
    await seed.initialize()
    baseline_zero = seed.engine.total_zero_variance_groups
    seed.close()
    shutil.copytree(args.out/'seed', args.out/'control')
    control, trace = await resume_to(args.out/'control')
    cases = []
    try:
        actual_zero = sum(row['zero_variance_groups'] for row in trace)
        if actual_zero < 8 or control.engine.total_zero_variance_groups != baseline_zero+actual_zero:
            raise ValueError('directed resampling branch was not actually exercised/reconciled')
        for boundary in ('RESULT_COMMITTED', 'OPTIMIZER_UPDATED_BEFORE_CHECKPOINT'):
            path = args.out/boundary.lower()
            shutil.copytree(args.out/'seed', path)
            killed = await asyncio.to_thread(kill_child, path, boundary)
            recovered, recovered_trace = await resume_to(path)
            try:
                cases.append({'case': boundary, 'actual_own_child_sigkill': killed,
                    'actual_zero_variance_groups_after_bootstrap': actual_zero,
                    'replayed_online_updates': len(recovered_trace), **controls.comparison(control, recovered)})
            finally:
                recovered.close()
        negatives = [await expected_stop(args.out/'zero_budget_stop', 'zero', 1),
            await expected_stop(args.out/'verifier_infra_stop', 'infra', 64)]
        if any(driver.file_sha(ROOT/path) != value for path, value in pins.items()):
            raise ValueError('directed fixture/runner source changed')
        proof = {'status': 'PASS_CPU_DIRECTED_ZERO_VARIANCE_RECOVERY_AND_VERIFIER_INFRA_CONTROLS_NOT_GPU_RELEASE',
            'checked_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic()-begin,
            'source_pins': pins, 'memory_admission': admission, 'actual_sigkills': 2,
            'durable_optimizer_updates_per_positive_case': 4,
            'actual_zero_variance_groups_after_bootstrap': actual_zero,
            'cases': cases, 'negative_controls': negatives, 'control_trace': trace,
            'scope': 'Directed actual tiny native CPU synthetic zero/infra fixtures, GRPO/Adam and persistent task replay. '
                'Two owned-process SIGKILLs; zero-variance budget and three-attempt verifier rejection leave Adam unchanged. '
                'Separate from standard eight-update controls/main tests; not natural-language capability, GPU, RPC or long-load qualification.'}
        controls.write(args.out/'qualification.json', proof)
        return proof
    finally:
        control.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--child', action='store_true')
    p.add_argument('--boundary')
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('explicit hidden CUDA required')
    if args.child:
        child(args)
        return
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    policy = module('directed_online_memory_policy', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    admission = policy.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not admission['admitted']:
        raise RuntimeError('original raw16/effective32GiB guard rejected directed control')
    proof = asyncio.run(qualification(args, admission))
    print(json.dumps({k: proof[k] for k in ('status', 'elapsed_seconds', 'actual_sigkills', 'actual_zero_variance_groups_after_bootstrap')}), flush=True)


if __name__ == '__main__':
    main()

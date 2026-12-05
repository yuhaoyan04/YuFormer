#!/usr/bin/env python3
"""Actual multistep CPU online runner, restart and owned-process kill controls."""
import argparse
import asyncio
from datetime import datetime, timezone
import importlib.util
import json
import os
import random
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'model/src'), str(ROOT/'rl/src')]
import torch


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


driver = module('durable_online_driver', ROOT/'rl/scripts/durable_cpu_online.py')
recipe = module('durable_online_recipe', ROOT/'rl/scripts/qualify_cpu_online_recovery.py')


def service(path, hook=None, prefill_compute_reuse=False):
    engine, kwargs = recipe.build()
    return driver.DurableCPUOnline(engine, kwargs, path, boundary_hook=hook, prefill_compute_reuse=prefill_compute_reuse)


def write(path, value):
    with path.open('x') as f:
        f.write(json.dumps(value, sort_keys=True, indent=2)+'\n')
        f.flush()
        os.fsync(f.fileno())


async def exercise(path, target, hook=None, prefill_compute_reuse=False):
    runner = service(path, hook, prefill_compute_reuse)
    try:
        await runner.resume()
        missing = target-runner.engine.version
        trace = await runner.run_updates(missing) if missing else []
        return runner, trace
    except BaseException:
        runner.close()
        raise


def child(args):
    def stop(boundary, runner):
        if boundary == args.boundary:
            write(args.out.with_name(args.out.name+'.ready.json'), {
                'boundary': boundary, 'policy_version_in_memory': runner.engine.version,
                'checkpoint_pointer': json.loads((args.out/'latest.json').read_text()),
                'journal': runner.journal.state()})
            signal.pause()
    runner, trace = asyncio.run(exercise(args.out, args.target, stop, args.prefill_compute_reuse))
    runner.close()
    raise RuntimeError('diagnostic child did not reach requested crash boundary')


def kill_child(path, boundary, target, prefill_compute_reuse=False):
    ready = path.with_name(path.name+'.ready.json')
    command = [sys.executable, str(Path(__file__).resolve()), '--out', str(path), '--child',
        '--boundary', boundary, '--target', str(target)]
    if prefill_compute_reuse:
        command.append('--prefill-compute-reuse')
    with path.with_name(path.name+'.log').open('x') as log:
        p = subprocess.Popen(command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '',
            'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
    ticks = int((Path('/proc')/str(p.pid)/'stat').read_text().rsplit(')', 1)[1].split()[19])
    deadline = time.monotonic()+45
    try:
        while not ready.exists():
            if p.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('own CPU runner child failed to reach crash boundary')
            time.sleep(.02)
        fields = (Path('/proc')/str(p.pid)/'stat').read_text().rsplit(')', 1)[1].split()
        if (int(fields[19]) != ticks
                or str(Path(__file__).resolve()).encode() not in (Path('/proc')/str(p.pid)/'cmdline').read_bytes()):
            raise ValueError('owned child identity changed; refusing signal')
        p.kill()
        p.wait(timeout=10)
        if p.returncode != -signal.SIGKILL:
            raise ValueError('owned child was not killed at declared boundary')
        return {'pid': p.pid, 'process_start_ticks': ticks, 'returncode': p.returncode,
            **json.loads(ready.read_text())}
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=10)


def comparison(control, candidate):
    a, b = control.engine, candidate.engine
    maximum = max(float((x-b.model.state_dict()[name]).abs().max()) for name, x in a.model.state_dict().items())
    optimizer = recipe.equal(a.optimizer.state_dict(), b.optimizer.state_dict())
    counters = (a.version, a.total_optimizer_updates, a.total_updated_response_tokens, a.total_zero_variance_groups,
        [(w.cursor, w.generated_tokens, w.terminated_responses, w.generator.get_state()) for w in a.workers])
    other = (b.version, b.total_optimizer_updates, b.total_updated_response_tokens, b.total_zero_variance_groups,
        [(w.cursor, w.generated_tokens, w.terminated_responses, w.generator.get_state()) for w in b.workers])
    state = candidate.journal.state()
    if maximum != 0 or not optimizer or not recipe.equal(counters, other):
        raise ValueError('persistent online recovery differs from uninterrupted actual model/Adam/counters')
    if set(state['tasks']) != {'DONE'} or state['updates'] != {'COMMITTED': a.version-1}:
        raise ValueError('online runner left unresolved/discarded tasks or duplicate/missing updates')
    return {'parameter_max_delta': maximum, 'optimizer_state_exact_match': optimizer,
        'sampler_and_update_counters_exact_match': True, 'journal': state,
        'policy_version': b.version, 'zero_variance_groups_including_bootstrap': b.total_zero_variance_groups,
        'task_seed_rng_mode': 'STATELESS_TASK_SEED_V1_NATIVE_WORKER_GENERATORS_DORMANT'}


async def qualification(args, admission):
    if args.out.exists():
        raise ValueError('immutable durable online qualification attempt exists')
    driver.require_local_storage(args.out)
    args.out.mkdir(parents=True)
    started = time.monotonic()
    pins = {str(p.relative_to(ROOT)): driver.file_sha(p) for p in (
        Path(__file__).resolve(), ROOT/'rl/scripts/durable_cpu_online.py',
        ROOT/'rl/experiments/group_prefill_reuse_v1.py',
        ROOT/'rl/scripts/qualify_cpu_online_recovery.py',
        *sorted((ROOT/'rl/src').rglob('*.py')), *sorted((ROOT/'model/src').rglob('*.py')))}
    random.seed(11);recipe.np.random.seed(11)
    base = service(args.out/'seed', prefill_compute_reuse=args.prefill_compute_reuse)
    base_configuration = await base.initialize()
    base.close()
    target = 9  # one bootstrap plus eight durable online updates
    shutil.copytree(args.out/'seed', args.out/'control')
    control, control_trace = await exercise(args.out/'control', target, prefill_compute_reuse=args.prefill_compute_reuse)
    records = []
    try:
        shutil.copytree(args.out/'seed', args.out/'graceful')
        first, _ = await exercise(args.out/'graceful', 4, prefill_compute_reuse=args.prefill_compute_reuse)
        first.close()
        graceful, _ = await exercise(args.out/'graceful', target, prefill_compute_reuse=args.prefill_compute_reuse)
        try:
            records.append({'case': 'GRACEFUL_RESTART_AFTER_THREE_DURABLE_UPDATES', **comparison(control, graceful)})
        finally:
            graceful.close()
        # Unused global Python/NumPy RNG changes the complete base container
        # SHA. Explicit task draws must still reproduce with the same actor,
        # logical prompt/cursors and configured sampling seed.
        random.seed(22);recipe.np.random.seed(22)
        fresh = service(args.out/'fresh-unrelated-global-rng', prefill_compute_reuse=args.prefill_compute_reuse)
        try:
            fresh_configuration = await fresh.initialize()
            if (fresh_configuration['journal']['base_weight_sha256'] != base_configuration['journal']['base_weight_sha256']
                    or fresh_configuration['journal']['run_sha256'] == base_configuration['journal']['run_sha256']):
                raise ValueError('fresh-run seed control did not isolate different containers with equal base actors')
            await fresh.run_updates(target-1)
            records.append({'case': 'FRESH_RUN_DIFFERENT_UNUSED_PYTHON_NUMPY_RNG_CONTAINER',
                'base_actor_sha256_equal': True, 'journal_run_sha256_differs': True,
                'explicit_sampling_seed': fresh.sampling_seed, **comparison(control, fresh)})
        finally:
            fresh.close()
        for boundary in ('RESULT_COMMITTED', 'OPTIMIZER_UPDATED_BEFORE_CHECKPOINT',
                'COMPLETE_CHECKPOINT_BEFORE_POINTER', 'POINTER_PUBLISHED_BEFORE_JOURNAL_COMMIT'):
            path = args.out/boundary.lower()
            shutil.copytree(args.out/'seed', path)
            killed = await asyncio.to_thread(kill_child, path, boundary, target, args.prefill_compute_reuse)
            resumed, trace = await exercise(path, target, prefill_compute_reuse=args.prefill_compute_reuse)
            try:
                records.append({'case': boundary, 'actual_own_child_sigkill': killed,
                    'resume_updates_executed': len(trace), **comparison(control, resumed)})
            finally:
                resumed.close()
        if any(driver.file_sha(ROOT/p) != digest for p, digest in pins.items()):
            raise ValueError('persistent online qualification implementation changed')
        result = {'status': 'PASS_MULTISTEP_CPU_JOURNALED_ONLINE_RESTART_CONTROLS_NOT_GPU_RELEASE',
            'checked_at': datetime.now(timezone.utc).isoformat(), 'source_pins': pins,
            'memory_admission': admission, 'elapsed_seconds': time.monotonic()-started,
            'durable_optimizer_updates_per_case': 8, 'final_policy_version': target,
            'prefill_compute_reuse': args.prefill_compute_reuse,
            'explicit_sampling_seed': control.sampling_seed,
            'fresh_run_container_independence_verified': True,
            'actual_sigkills': 4, 'cases': records, 'control_trace': control_trace,
            'scope': 'Real tiny native cached CPU online groups, bounded dynamic resampling, actual GRPO/Adam '
                'and checkpoint-coupled consumption over eight consecutive updates. Deterministic task seeds, '
                'single-host local SQLite and strict lag0 waves. Not GPU/FSDP/DCP/RPC/multi-node/power-loss, '
                'nonzero lag, long-duration load or capability qualification.'}
        write(args.out/'qualification.json', result)
        return result
    finally:
        control.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--child', action='store_true')
    p.add_argument('--boundary')
    p.add_argument('--target', type=int, default=9)
    p.add_argument('--prefill-compute-reuse', action='store_true')
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('explicit hidden CUDA required')
    if args.child:
        child(args)
        return
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    policy = module('durable_online_memory_policy', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    admission = policy.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not admission['admitted']:
        raise RuntimeError('original raw16/effective32GiB guard refused online qualification')
    result = asyncio.run(qualification(args, admission))
    print(json.dumps({k: result[k] for k in ('status', 'actual_sigkills', 'elapsed_seconds', 'final_policy_version')}), flush=True)


if __name__ == '__main__':
    main()

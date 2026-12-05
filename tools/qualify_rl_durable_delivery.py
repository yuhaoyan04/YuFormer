#!/usr/bin/env python3
"""CPU cached rollout delivery and actual optimizer/checkpoint crash controls."""
import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'model/src'), str(ROOT/'rl/src')]
from yuformer_rl.cached_policy import CachedYuFormerPolicy
from yuformer_rl.durable_rollouts import RolloutJournal, Limits, digest, file_sha, require_local_storage
from yuformer_rl.online_checkpoint import save_quiescent, load_quiescent
from yuformer_rl.online_training import weight_digest
from yuformer_rl.policy_queue import Rollout

spec = importlib.util.spec_from_file_location('qualified_cpu_recipe', ROOT/'rl/scripts/qualify_cpu_online_recovery.py')
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


def write(path, value):
    with path.open('x') as handle:
        handle.write(json.dumps(value, sort_keys=True, indent=2)+'\n')
        handle.flush()
        os.fsync(handle.fileno())


def store(directory, config, coordinator=True):
    return RolloutJournal(directory, **{**config, 'limits': Limits(**config['limits']), 'coordinator': coordinator})


def acknowledgements(engine):
    return {w.name: (w.version, w.sha) for w in engine.workers}


def load_engine(checkpoint, binding=None):
    engine, kwargs = recipe.build()
    load_quiescent(engine, checkpoint, **kwargs, rollout_journal=binding)
    return engine, kwargs


def generate(engine, payload, logical_worker, prompt, task_id):
    sampler = next(w for w in payload['samplers'] if w['name'] == logical_worker)
    generator = torch.Generator(device='cpu')
    generator.set_state(sampler['generator_state'])
    worker = next(w for w in engine.workers if w.name == logical_worker)
    worker.model.load_state_dict(engine.model.state_dict(), strict=True)
    actual_sha = weight_digest(worker.model)
    if actual_sha != weight_digest(engine.model):
        raise ValueError('rollout replica did not load the actor weights')
    policy = CachedYuFormerPolicy(worker.model, policy_version=engine.version)
    tokens = torch.tensor(prompt['input_ids'], dtype=torch.long)[None].expand(worker.group_size, -1).contiguous()
    replies = policy.generate(tokens, max_new_tokens=worker.max_new_tokens, eos_token_id=worker.eos, generator=generator)
    rows = [Rollout(prompt['id'], f'{task_id}:{i}', engine.version, actual_sha,
        r['response_ids'], r['behavior_logprobs'], float(engine.reward_function(prompt, r['response_ids'], r['terminated'])),
        r['terminated']) for i, r in enumerate(replies)]
    state = {'name': logical_worker, 'cursor': sampler['cursor']+1,
        'generated_tokens': sampler['generated_tokens']+sum(len(r.response_ids) for r in rows),
        'terminated_responses': sampler['terminated_responses']+sum(r.terminated for r in rows),
        'generator_state': generator.get_state().tolist()}
    return rows, state


async def apply_durable_batch(engine, journal, binding, *, already_acknowledged=False):
    if already_acknowledged:
        if engine.credits or not engine._checkpoint_safe:
            raise ValueError('reaffirmed policy must be a quiescent zero-credit boundary')
        engine.queue.reaffirm_quiescent(engine.version,weight_digest(engine.model),acknowledgements(engine))
    else:
        await engine.publish(resume=True, generation_budget=0)
    groups, samplers = [], []
    for task_id in sorted(binding['tasks']):
        rows, sampler = journal.result(task_id)
        await engine.queue.put(rows)
        groups.append(await engine.queue.get())
        samplers.append(sampler)
    if len({s['name'] for s in samplers}) != len(engine.workers):
        raise ValueError('control requires exactly one complete group per logical sampler')
    engine.queue.begin_batch_update(groups)
    metrics = engine.update(groups)
    engine.queue.finish_batch_update(groups)
    for state in samplers:
        worker = next(w for w in engine.workers if w.name == state['name'])
        worker.cursor = state['cursor']
        worker.generated_tokens = state['generated_tokens']
        worker.terminated_responses = state['terminated_responses']
        worker.generator.set_state(torch.tensor(state['generator_state'], dtype=torch.uint8))
    engine.total_optimizer_updates += 1
    engine.total_updated_response_tokens += metrics['response_tokens']
    await engine.publish(generation_budget=0)
    return metrics


def child(args):
    config = json.loads((args.case/'config.json').read_text())
    engine, kwargs = load_engine(args.case/'baseline')
    journal = store(args.case/'journal', config['journal'], coordinator=args.phase.startswith('actor_'))
    if args.phase.startswith('worker_'):
        lease = journal.claim(args.worker, version=engine.version, weights=weight_digest(engine.model),
            lease_seconds=1 if args.phase=='worker_before_result' else 30)
        if lease is None:
            raise ValueError('child did not obtain the expected complete generation request')
        if args.phase == 'worker_before_result':
            write(args.ready, {'boundary': 'LEASED_BEFORE_GENERATION', 'lease': lease})
            signal.pause()
        task = config['tasks'][lease['task_id']]
        payload = torch.load(args.case/'baseline/state.pt', map_location='cpu', weights_only=True)
        saved = next(s for s in payload['samplers'] if s['name']==task['logical_worker'])
        generator = torch.Generator(device='cpu').set_state(saved['generator_state'])
        if (generator.initial_seed()!=lease['spec']['seed']
                or hashlib.sha256(saved['generator_state'].numpy().tobytes()).hexdigest()!=task['rng_anchor_sha256']):
            raise ValueError('generation request differs from frozen sampler RNG anchor')
        rows, sampler = generate(engine, payload, task['logical_worker'], engine.by_id[task['prompt_id']], lease['task_id'])
        journal.complete(lease, rows, sampler_state=sampler)
        if args.phase == 'worker_after_result':
            write(args.ready, {'boundary': 'RESULT_COMMITTED_BEFORE_ACK', 'lease': lease})
            signal.pause()
        journal.close()
        return
    binding = journal.pending_update()
    if binding is None:
        raise ValueError('actor child requires a durable prepared transaction')
    metrics = asyncio.run(apply_durable_batch(engine, journal, binding))
    if args.phase == 'actor_before_checkpoint':
        write(args.ready, {'boundary': 'OPTIMIZER_UPDATED_NO_CHECKPOINT', 'binding': binding, 'metrics': metrics})
        signal.pause()
    save_quiescent(engine, args.case/'interrupted-checkpoint', **kwargs, rollout_journal=binding)
    write(args.ready, {'boundary': 'CHECKPOINT_FSYNCED_JOURNAL_STILL_PREPARED', 'binding': binding, 'metrics': metrics})
    signal.pause()


def spawn(case, phase, worker='worker0', stop=True):
    ready = case/(phase+'.ready.json')
    log_path = case/(phase+'.log')
    command = [sys.executable, str(Path(__file__).resolve()), '--case', str(case), '--phase', phase,
        '--worker', worker, '--ready', str(ready)]
    with log_path.open('x') as log:
        process = subprocess.Popen(command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '',
            'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
    start_ticks = int((Path('/proc')/str(process.pid)/'stat').read_text().rsplit(')', 1)[1].split()[19])
    deadline = time.monotonic()+45
    try:
        while time.monotonic() < deadline:
            if stop and ready.exists():
                fields = (Path('/proc')/str(process.pid)/'stat').read_text().rsplit(')', 1)[1].split()
                cmdline = (Path('/proc')/str(process.pid)/'cmdline').read_bytes()
                if int(fields[19]) != start_ticks or str(Path(__file__).resolve()).encode() not in cmdline:
                    raise ValueError('own-child identity changed; refusing signal')
                value = json.loads(ready.read_text())
                process.kill()
                process.wait(timeout=10)
                if process.returncode != -signal.SIGKILL:
                    raise ValueError('own-child SIGKILL was not observed')
                return {'pid': process.pid, 'process_start_ticks': start_ticks,
                    'returncode': process.returncode, **value}
            code = process.poll()
            if code is not None:
                if code or stop:
                    raise RuntimeError('CPU protocol child failed; inspect '+str(log_path))
                return {'pid': process.pid, 'returncode': code}
            time.sleep(.02)
        raise TimeoutError('own CPU child boundary timed out')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def parameter_delta(left, right):
    return max(float((a.detach()-b.detach()).abs().max()) for a, b in zip(left.parameters(), right.parameters()))


def run_case(out, phase):
    out.mkdir()
    engine, kwargs = recipe.build()
    asyncio.run(engine.run(1))
    baseline = save_quiescent(engine, out/'baseline', **kwargs)
    payload = torch.load(out/'baseline/state.pt', map_location='cpu', weights_only=True)
    weights = baseline['actor_sha256']
    tasks, controls = {}, {}
    for worker in engine.workers:
        task_id = digest({'case': phase, 'sampler': worker.name})
        for prompt in engine.prompts:
            rows, sampler = generate(engine, payload, worker.name, prompt, task_id)
            if len({r.reward for r in rows}) > 1:
                saved = next(s for s in payload['samplers'] if s['name']==worker.name)
                tasks[task_id] = {'logical_worker': worker.name, 'prompt_id': prompt['id'],
                    'rng_anchor_sha256': hashlib.sha256(saved['generator_state'].numpy().tobytes()).hexdigest()}
                controls[task_id] = (rows, sampler)
                break
        else:
            raise ValueError('no eligible frozen control prompt for sampler')
    limits = Limits(group_size=8, max_response_tokens=3, vocab_size=64, eos_token_id=63,
        max_live_groups=4, max_live_tokens=96, max_live_payload_bytes=8 << 20,
        max_blob_bytes=1 << 20, max_total_tasks=16, max_attempts=3)
    config = {'run_sha256': digest({'baseline_marker_sha256': file_sha(out/'baseline/checkpoint.json'), 'tasks': tasks}),
        'checkpoint_contract_sha256': digest(baseline['contract']), 'workers': [w.name for w in engine.workers],
        'base_version': 1, 'base_weight_sha256': weights, 'limits': asdict(limits)}
    write(out/'config.json', {'journal': config, 'tasks': tasks})
    journal = store(out/'journal', config)
    journal.acknowledge_policy(1, weights, acknowledgements(engine))
    kills = []
    for i, task_id in enumerate(sorted(tasks)):
        task = tasks[task_id]
        saved = next(s for s in payload['samplers'] if s['name']==task['logical_worker'])
        seed = torch.Generator(device='cpu').set_state(saved['generator_state']).initial_seed()
        journal.enqueue(task_id, prompt_id=task['prompt_id'], prompt_sha256=digest(dict(engine.by_id[task['prompt_id']])), seed=seed)
        if i == 0:
            killed = spawn(out, 'worker_before_result')
            kills.append(killed)
            delay = (killed['lease']['deadline_ns']-time.monotonic_ns())/1e9
            if delay > 0:
                time.sleep(min(delay+.05, 1.1))
            spawn(out, 'worker_finish', worker='worker1', stop=False)
        else:
            kills.append(spawn(out, 'worker_after_result'))
        actual = journal.result(task_id)
        if actual != controls[task_id]:
            raise ValueError('retry/cached result differs from deterministic frozen control')
    binding = journal.begin_update(sorted(tasks))
    control, control_kwargs = load_engine(out/'baseline')
    metrics = asyncio.run(apply_durable_batch(control, journal, binding))
    save_quiescent(control, out/'control-checkpoint', **control_kwargs, rollout_journal=binding)
    journal.close()
    kills.append(spawn(out, phase))
    journal = store(out/'journal', config)
    if phase == 'actor_before_checkpoint':
        recovered, recovered_kwargs = load_engine(out/'baseline')
        # The actual native loader has restored actor+Adam+all RNG/cursors here.
        journal.abort_update_after_restore(binding['update_id'], out/'baseline')
        asyncio.run(recovered.publish(resume=True, generation_budget=0))
        journal.acknowledge_policy(1, weights, acknowledgements(recovered))
        replay_binding = journal.begin_update(sorted(tasks))
        if replay_binding != binding:
            raise ValueError('replayed optimizer transaction identity changed')
        asyncio.run(apply_durable_batch(recovered, journal, binding, already_acknowledged=True))
        target = out/'recovered-checkpoint'
        save_quiescent(recovered, target, **recovered_kwargs, rollout_journal=binding)
        replayed = 1
    else:
        target = out/'interrupted-checkpoint'
        recovered, _ = load_engine(target, binding)
        asyncio.run(recovered.publish(resume=True, generation_budget=0))
        replayed = 0
    journal.finalize_update(binding['update_id'], target, acknowledgements(recovered))
    if journal.finalize_update(binding['update_id'], target, acknowledgements(recovered)):
        raise ValueError('duplicate commit consumed groups twice')
    delta = parameter_delta(control.model, recovered.model)
    if delta != 0 or recovered.total_optimizer_updates != 2 or not recipe.equal(control.optimizer.state_dict(), recovered.optimizer.state_dict()):
        raise ValueError('durable optimizer recovery differs from uninterrupted control')
    state = journal.state()
    if state['tasks'] != {'DONE': 2} or state['updates'] != {'COMMITTED': 1} or state['policy_version'] != 2:
        raise ValueError('persistent group/update/policy accounting mismatch')
    journal.close()
    return {'case': phase, 'actual_own_child_sigkills': kills, 'optimizer_updates_replayed_after_restore': replayed,
        'final_optimizer_updates': recovered.total_optimizer_updates, 'control_parameter_max_delta': delta,
        'optimizer_state_exact_match': True, 'deterministic_cached_rollouts_match': True,
        'response_tokens_in_update': metrics['response_tokens'], 'ledger_state': state,
        'checkpoint_sha256': file_sha(target/'checkpoint.json')}


def main(args):
    if args.phase:
        child(args)
        return
    if args.out.exists():
        raise ValueError('immutable qualification attempt exists')
    require_local_storage(args.out)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU qualification requires explicitly hidden CUDA')
    torch.set_num_threads(1)
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    policy_path = ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
    memory_spec = importlib.util.spec_from_file_location('qualification_memory', policy_path)
    policy = importlib.util.module_from_spec(memory_spec)
    memory_spec.loader.exec_module(policy)
    admission = policy.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not admission['admitted']:
        raise RuntimeError('original CPU memory admission rejected durable delivery qualification')
    pins = {str(p.relative_to(ROOT)): file_sha(p) for p in [Path(__file__), ROOT/'rl/scripts/qualify_cpu_online_recovery.py',
        *sorted((ROOT/'rl/src').rglob('*.py')), *sorted((ROOT/'model/src').rglob('*.py'))]}
    args.out.mkdir(parents=True)
    start = time.perf_counter()
    cases = [run_case(args.out/name, name) for name in ('actor_before_checkpoint', 'actor_after_checkpoint')]
    if any(file_sha(ROOT/p) != h for p, h in pins.items()) or torch.cuda.is_initialized():
        raise ValueError('qualification source changed or CUDA initialized')
    report = {'status': 'PASS_CPU_DURABLE_DELIVERY_AND_ACTOR_TRANSACTION_CONTROLS_NOT_GPU_RELEASE',
        'checked_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.perf_counter()-start,
        'memory_admission': admission, 'source_pins': pins, 'cases': cases,
        'scope': 'Tiny actual native cached CPU rollout groups plus GRPO/Adam and full native CPU checkpoint controls. '
            'Eligibility-screened frozen prompts, not capability measurement. Worker killed before result and after commit; '
            'actor killed before checkpoint and after completion marker. Not full online journaled producer integration, '
            'GPU/FSDP/DCP, multi-node transport, nonzero policy lag or power-loss qualification.'}
    write(args.out/'qualification.json', report)
    print(json.dumps({'status': report['status'], 'cases': len(cases), 'elapsed_seconds': report['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--case', type=Path)
    parser.add_argument('--phase', choices=('worker_before_result', 'worker_after_result', 'worker_finish',
        'actor_before_checkpoint', 'actor_after_checkpoint'))
    parser.add_argument('--worker', default='worker0')
    parser.add_argument('--ready', type=Path)
    main(parser.parse_args())

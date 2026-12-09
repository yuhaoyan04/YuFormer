#!/usr/bin/env python3
"""Single-host CPU journaled online runner; GPU and service RPC are unqualified."""
import asyncio
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'model/src'), str(ROOT/'rl/src')]
import torch

from yuformer_rl.cached_policy import CachedYuFormerPolicy
from yuformer_rl.diagnostics import SamplingDistributionAccumulator
from yuformer_rl.durable_rollouts import Limits, RolloutJournal, digest, file_sha, require_local_storage
from yuformer_rl.objectives import grouped_advantages
from yuformer_rl.online_checkpoint import load_quiescent, save_quiescent
from yuformer_rl.online_training import settled_thread, weight_digest
from yuformer_rl.policy_queue import Rollout


class VerifierInfrastructureError(ValueError):
    pass


def write_atomic(path, value):
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('x') as f:
        f.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class DurableCPUOnline:
    """Strict-lag0 waves, persistent results, bounded resampling and native restore.

    Sampling uses a separate RNG initialized from each immutable task seed.
    Native worker generators remain dormant; their original state is retained
    in the native checkpoint. Durable task seeds are the active sampling RNG.
    """
    def __init__(self, engine, checkpoint_kwargs, directory, *, max_zero_groups=64, boundary_hook=None,
            prefill_compute_reuse=False, sampling_seed=20261205):
        if (os.environ.get('CUDA_VISIBLE_DEVICES') != ''
                or any(p.device.type != 'cpu' for p in engine.model.parameters())
                or type(max_zero_groups) is not int or not 1 <= max_zero_groups <= 512
                or engine.queue.max_policy_lag != 0
                or type(prefill_compute_reuse) is not bool
                or engine.groups_per_update < len(engine.workers)):
            raise ValueError('CPU-only strict-lag0 runner requires bounded resampling and enough groups per wave')
        if type(sampling_seed) is not int or not 0 <= sampling_seed < 2**63:
            raise ValueError('sampling_seed must be an explicit integer in [0,2**63)')
        self.engine, self.directory = engine, Path(directory)
        require_local_storage(self.directory)
        if self.directory.is_symlink():
            raise ValueError('run directory cannot be a symlink')
        self.max_zero_groups, self.boundary_hook = max_zero_groups, boundary_hook
        self.driver_sha = file_sha(Path(__file__))
        self.prefill_compute_reuse = prefill_compute_reuse
        self.sampling_seed = sampling_seed
        self.policy_class, self.policy_path = CachedYuFormerPolicy, ROOT/'rl/src/yuformer_rl/cached_policy.py'
        if prefill_compute_reuse:
            self.policy_path = ROOT/'rl/experiments/group_prefill_reuse_v1.py'
            spec = importlib.util.spec_from_file_location('durable_group_prefill_policy', self.policy_path)
            policy_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(policy_module)
            self.policy_class = policy_module.GroupPrefillReusePolicy
        self.policy_sha = file_sha(self.policy_path)
        self.kwargs = {**checkpoint_kwargs, 'reward_identity': digest({
            'grader_release': checkpoint_kwargs['reward_identity'], 'driver_sha256': self.driver_sha,
            'rng_mode': 'STATELESS_TASK_SEED_V1', 'max_zero_groups': max_zero_groups,
            'prefill_compute_reuse': prefill_compute_reuse, 'policy_source_sha256': self.policy_sha,
            'sampling_seed': sampling_seed})}
        self._driver_configuration = (self.max_zero_groups, self.prefill_compute_reuse,
            self.policy_class, self.policy_path, self.policy_sha, self.driver_sha, digest(self.kwargs), self.sampling_seed)
        self.journal, self.current_checkpoint = None, None

    def hook(self, boundary):
        if self.boundary_hook is not None:
            self.boundary_hook(boundary, self)

    def acks(self):
        return {w.name: (w.version, w.sha) for w in self.engine.workers}

    def check_driver(self):
        if (self.max_zero_groups, self.prefill_compute_reuse, self.policy_class,
                self.policy_path, self.policy_sha, self.driver_sha, digest(self.kwargs), self.sampling_seed) != self._driver_configuration:
            raise ValueError('durable online driver configuration changed')
        if file_sha(Path(__file__)) != self.driver_sha or file_sha(self.policy_path) != self.policy_sha:
            raise ValueError('durable online driver source changed')
        self.engine.check_runtime('durable online boundary')

    def open_journal(self, manifest):
        self.journal = RolloutJournal(self.directory/'journal', **{
            **manifest['journal'], 'limits': Limits(**manifest['journal']['limits']), 'coordinator': True})

    def pointer(self, checkpoint, binding):
        relative = checkpoint.relative_to(self.directory)
        write_atomic(self.directory/'latest.json', {'checkpoint': str(relative),
            'checkpoint_marker_sha256': file_sha(checkpoint/'checkpoint.json'), 'rollout_binding': binding})
        self.current_checkpoint = checkpoint

    def checkpoint_from_pointer(self):
        pointer = json.loads((self.directory/'latest.json').read_text())
        relative = Path(pointer['checkpoint'])
        if (relative.is_absolute() or '..' in relative.parts or not relative.parts
                or relative.parts[0] != 'checkpoints'
                or any((self.directory/Path(*relative.parts[:i])).is_symlink()
                    for i in range(1, len(relative.parts)+1))):
            raise ValueError('unsafe native checkpoint pointer')
        checkpoint = self.directory/relative
        if file_sha(checkpoint/'checkpoint.json') != pointer['checkpoint_marker_sha256']:
            raise ValueError('native checkpoint pointer SHA changed')
        return checkpoint, pointer['rollout_binding']

    async def initialize(self):
        self.check_driver()
        if self.directory.exists():
            raise ValueError('immutable initialization attempt exists; use resume for a complete run')
        self.directory.mkdir(parents=True)
        # One ordinary qualified CPU update establishes Adam state and a
        # nonzero native checkpoint. Initialization failures are not resumes.
        await self.engine.run(1)
        self.check_driver()
        base = self.directory/'checkpoints/base'
        save_quiescent(self.engine, base, **self.kwargs)
        marker = json.loads((base/'checkpoint.json').read_text())
        live = self.engine.groups_per_update+self.max_zero_groups
        limits = Limits(group_size=self.engine.queue.group_size,
            max_response_tokens=self.engine.queue.max_response_tokens,
            vocab_size=self.engine.model.config.vocab_size, eos_token_id=self.engine.workers[0].eos,
            max_live_groups=live,
            max_live_tokens=live*self.engine.queue.group_size*self.engine.queue.max_response_tokens)
        configuration = {'driver_sha256': self.driver_sha, 'rng_mode': 'STATELESS_TASK_SEED_V1',
            'prefill_compute_reuse': self.prefill_compute_reuse, 'policy_source_sha256': self.policy_sha,
            'sampling_seed': self.sampling_seed,
            'max_zero_groups': self.max_zero_groups, 'base_checkpoint_sha256': file_sha(base/'checkpoint.json'),
            'journal': {'run_sha256': digest({'driver_sha256': self.driver_sha,
                'base_marker_sha256': file_sha(base/'checkpoint.json'), 'limits': asdict(limits)}),
                'checkpoint_contract_sha256': digest(marker['contract']),
                'base_version': self.engine.version, 'base_weight_sha256': weight_digest(self.engine.model),
                'workers': sorted(w.name for w in self.engine.workers), 'limits': asdict(limits)},
            'scope': 'Single-host local CPU strict-lag0 task-seeded online mechanism. Not GPU/RPC/multi-node/power-loss qualification.'}
        write_atomic(self.directory/'run.json', configuration)
        self.pointer(base, None)
        self.open_journal(configuration)
        self.journal.acknowledge_policy(self.engine.version, weight_digest(self.engine.model), self.acks())
        return configuration

    async def resume(self):
        self.check_driver()
        manifest = json.loads((self.directory/'run.json').read_text())
        if (manifest['driver_sha256'] != self.driver_sha or manifest['max_zero_groups'] != self.max_zero_groups
                or manifest.get('prefill_compute_reuse') != self.prefill_compute_reuse
                or manifest.get('policy_source_sha256') != self.policy_sha
                or manifest.get('sampling_seed') != self.sampling_seed
                or manifest['rng_mode'] != 'STATELESS_TASK_SEED_V1'):
            raise ValueError('durable online driver/configuration mismatch')
        self.open_journal(manifest)
        try:
            checkpoint, binding = self.checkpoint_from_pointer()
            load_quiescent(self.engine, checkpoint, **self.kwargs, rollout_journal=binding)
            await self.engine.publish(resume=True, generation_budget=0)
            self.current_checkpoint = checkpoint
            pending = self.journal.pending_update()
            if pending is not None:
                if self.engine.version == pending['policy_version_after'] and binding == pending:
                    self.journal.finalize_update(pending['update_id'], checkpoint, self.acks())
                elif self.engine.version == pending['policy_version_before']:
                    # The native loader above restored actual actor/Adam/RNG;
                    # a complete but unpublished orphan checkpoint is retained.
                    self.journal.abort_update_after_restore(pending['update_id'], checkpoint)
                else:
                    raise ValueError('checkpoint pointer cannot resolve the uncertain optimizer update')
            self.journal.acknowledge_policy(self.engine.version, weight_digest(self.engine.model), self.acks())
            return self.journal.state()
        except BaseException:
            self.close()
            raise

    def plan(self, ordinal, virtual):
        e = self.engine
        worker = e.workers[ordinal % len(e.workers)]
        previous = virtual[worker.name]
        prompt = e.prompts[(ordinal % len(e.workers)+previous['cursor']*len(e.workers)) % len(e.prompts)]
        prompt_sha = digest(dict(prompt))
        # Run IDs retain full byte/source identity for fencing; the random
        # stream comes from explicit sampling seed and logical task context.
        # Unrelated Python/NumPy RNG or checkpoint serialization changes must
        # not perturb these draws when actor/prompt/task inputs are equal.
        seed = int(digest({'sampling_seed': self.sampling_seed, 'version': e.version,
            'ordinal': ordinal, 'worker': worker.name, 'cursor': previous['cursor'],
            'prompt_sha256': prompt_sha})[:16], 16) % 2**63
        task = digest({'run': self.journal.config['run_sha256'], 'version': e.version,
            'ordinal': ordinal, 'worker': worker.name, 'cursor': previous['cursor'],
            'prompt_sha256': prompt_sha, 'seed': seed})
        return {'task_id': task, 'worker': worker.name, 'ordinal': ordinal, 'seed': seed,
            'prompt': prompt, 'prompt_sha256': prompt_sha, 'previous': dict(previous)}

    def sample(self, physical_worker, lease, plan):
        e = self.engine
        if (lease['task_id'] != plan['task_id'] or lease['spec']['seed'] != plan['seed']
                or lease['spec']['prompt_sha256'] != plan['prompt_sha256']
                or physical_worker.version != e.version or physical_worker.sha != weight_digest(physical_worker.model)):
            raise ValueError('task or native rollout replica identity changed')
        generator = torch.Generator(device='cpu').manual_seed(plan['seed'])
        policy = self.policy_class(physical_worker.model, policy_version=e.version)
        tokens = torch.tensor(plan['prompt']['input_ids'], dtype=torch.long)[None].expand(e.queue.group_size, -1).contiguous()
        replies = policy.generate(tokens, max_new_tokens=physical_worker.max_new_tokens,
            eos_token_id=physical_worker.eos, generator=generator)
        rows = []
        for i, reply in enumerate(replies):
            reward = e.reward_function(plan['prompt'], reply['response_ids'], reply['terminated'])
            if type(reward) not in (int, float) or not math.isfinite(reward):
                raise VerifierInfrastructureError('unscorable verifier result, never reward zero')
            rows.append(Rollout(plan['prompt']['id'], f'{plan["task_id"]}:{i}', e.version,
                physical_worker.sha, reply['response_ids'], reply['behavior_logprobs'], float(reward), reply['terminated']))
        previous = plan['previous']
        sampler = {**previous, 'name': plan['worker'], 'ordinal': plan['ordinal'], 'task_seed': plan['seed'],
            'rng_mode': 'STATELESS_TASK_SEED_V1', 'cursor': previous['cursor']+1,
            'generated_tokens': previous['generated_tokens']+sum(len(r.response_ids) for r in rows),
            'terminated_responses': previous['terminated_responses']+sum(r.terminated for r in rows)}
        return rows, sampler

    async def complete_wave(self, plans):
        e, known, missing = self.engine, {}, {}
        for plan in plans:
            self.journal.enqueue(plan['task_id'], prompt_id=plan['prompt']['id'],
                prompt_sha256=plan['prompt_sha256'], seed=plan['seed'])
            try:
                known[plan['task_id']] = self.journal.result(plan['task_id'])
            except ValueError as exc:
                if str(exc) != 'no retained complete result for task':
                    raise
                missing[plan['task_id']] = plan
        while missing:
            work = []
            for worker in e.workers[:len(missing)]:
                lease = self.journal.claim(worker.name, version=e.version, weights=weight_digest(e.model), lease_seconds=120)
                if lease is None or lease['task_id'] not in missing:
                    raise RuntimeError('task retry budget exhausted or unexpected generation assignment')
                work.append((worker, lease, missing[lease['task_id']]))
            # Independent replicas and explicit per-task generators; no actor
            # update overlaps these threads in the strict-lag0 baseline.
            results = await asyncio.gather(*(settled_thread(self.sample, *job) for job in work), return_exceptions=True)
            for (worker, lease, plan), result in zip(work, results):
                if isinstance(result, BaseException):
                    self.journal.fail_lease(lease, 'VERIFIER_INFRA_ERROR' if isinstance(result, VerifierInfrastructureError) else 'WORKER_ERROR')
                    continue
                rows, sampler = result
                self.journal.complete(lease, rows, sampler_state=sampler)
                known[plan['task_id']] = self.journal.result(plan['task_id'])
                del missing[plan['task_id']]
                self.hook('RESULT_COMMITTED')
        return [known[plan['task_id']] for plan in plans]

    async def one_update(self):
        self.check_driver()
        e = self.engine
        if not e._checkpoint_safe or e.credits:
            raise ValueError('durable planning requires a quiescent zero-credit actor')
        virtual = {w.name: {'cursor': w.cursor, 'generated_tokens': w.generated_tokens,
            'terminated_responses': w.terminated_responses} for w in e.workers}
        accepted, all_tasks, zero, ordinal = [], [], 0, 0
        sampling = SamplingDistributionAccumulator(max_new_tokens=e.workers[0].max_new_tokens,
            eos_token_id=e.workers[0].eos)
        while len(accepted) < e.groups_per_update:
            plans = [self.plan(ordinal+i, virtual) for i in range(min(len(e.workers), e.groups_per_update-len(accepted))) ]
            results = await self.complete_wave(plans)
            for plan, (rows, sampler) in zip(plans, results):
                previous = plan['previous']
                expected = {**previous, 'name': plan['worker'], 'ordinal': plan['ordinal'],
                    'task_seed': plan['seed'], 'rng_mode': 'STATELESS_TASK_SEED_V1',
                    'cursor': previous['cursor']+1,
                    'generated_tokens': previous['generated_tokens']+sum(len(r.response_ids) for r in rows),
                    'terminated_responses': previous['terminated_responses']+sum(r.terminated for r in rows)}
                if sampler != expected:
                    raise ValueError('durable sampler cursor/accounting differs from deterministic task plan')
                virtual[plan['worker']] = {key: sampler[key] for key in previous}
                all_tasks.append(plan['task_id'])
                _, eligible = grouped_advantages(torch.tensor([r.reward for r in rows]), group_size=len(rows))
                group_accepted = bool(eligible.any())
                sampling.observe(rows, accepted=group_accepted)
                if group_accepted:
                    accepted.append(rows)
                else:
                    zero += 1
                    if zero >= self.max_zero_groups:
                        raise RuntimeError('bounded zero-variance resampling exhausted; no optimizer step')
            ordinal += len(plans)
        sampling_distribution = sampling.finalize(expected_raw_groups=len(all_tasks),
            expected_accepted_groups=len(accepted), expected_zero_variance_groups=zero)
        binding = self.journal.begin_update(all_tasks)
        self.hook('UPDATE_PREPARED')
        delivered = []
        for group in accepted:
            await e.queue.put(group)
            delivered.append(await e.queue.get())
        e.queue.begin_batch_update(delivered)
        metrics = e.update(delivered)
        e.queue.finish_batch_update(delivered)
        for worker in e.workers:
            for key, value in virtual[worker.name].items():
                setattr(worker, key, value)
        e.total_zero_variance_groups += zero
        e.total_optimizer_updates += 1
        e.total_updated_response_tokens += metrics['response_tokens']
        await e.publish(generation_budget=0)
        self.hook('OPTIMIZER_UPDATED_BEFORE_CHECKPOINT')
        checkpoint = self.directory/'checkpoints'/f'update-{e.version}-{uuid.uuid4().hex}'
        save_quiescent(e, checkpoint, **self.kwargs, rollout_journal=binding)
        self.hook('COMPLETE_CHECKPOINT_BEFORE_POINTER')
        self.pointer(checkpoint, binding)
        self.hook('POINTER_PUBLISHED_BEFORE_JOURNAL_COMMIT')
        self.journal.finalize_update(binding['update_id'], checkpoint, self.acks())
        self.hook('UPDATE_COMMITTED')
        self.check_driver()
        return {**metrics, 'policy_version': e.version, 'zero_variance_groups': zero,
            'durable_tasks_consumed': len(all_tasks), 'sampling_distribution': sampling_distribution,
            'checkpoint': str(checkpoint.relative_to(self.directory))}

    async def run_updates(self, updates):
        if type(updates) is not int or not 1 <= updates <= 100000:
            raise ValueError('positive bounded update count required')
        return [await self.one_update() for _ in range(updates)]

    def close(self):
        if self.journal is not None:
            self.journal.close()
            self.journal = None

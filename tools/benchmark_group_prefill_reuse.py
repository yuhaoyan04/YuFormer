#!/usr/bin/env python3
"""Bounded CPU paired benchmark of experimental duplicate-group prefill reuse."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'model/src'), str(ROOT/'rl/src')]
import torch
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.cached_policy import CachedYuFormerPolicy


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


candidate = module('group_prefill_reuse_benchmark', ROOT/'rl/experiments/group_prefill_reuse_v1.py')


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_timing(baseline, reuse, repetitions):
    timings = {'baseline': [], 'reuse': []}
    for i in range(repetitions):
        order = [('baseline', baseline), ('reuse', reuse)]
        if i % 2:
            order.reverse()
        for label, function in order:
            start = time.perf_counter()
            value = function()
            elapsed = time.perf_counter()-start
            del value
            timings[label].append(elapsed)
    return {name: {'seconds': values, 'median_seconds': statistics.median(values),
        'min_seconds': min(values), 'max_seconds': max(values)} for name, values in timings.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.out.exists():
        raise ValueError('hidden CUDA and immutable new benchmark output required')
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    policy = module('group_prefill_memory_policy', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    admission = policy.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not admission['admitted']:
        raise RuntimeError('original CPU memory admission guard refused benchmark')
    pins = {str(path.relative_to(ROOT)): sha(path) for path in (
        Path(__file__).resolve(), ROOT/'rl/experiments/group_prefill_reuse_v1.py',
        *sorted((ROOT/'model/src').rglob('*.py')), *sorted((ROOT/'rl/src').rglob('*.py')))}
    torch.set_num_threads(1);torch.manual_seed(20261205)
    model = YuFormerModel(ModelConfig(vocab_size=256, hidden_size=128, intermediate_size=384,
        num_layers=4, num_heads=8, num_kv_heads=2, max_seq_len=640, window_size=32,
        attention_every=2, rope_percent=.5, qk_norm=True, attention_output_gate=True,
        tie_word_embeddings=True)).eval()
    baseline = CachedYuFormerPolicy(model, policy_version=1)
    reuse = candidate.GroupPrefillReusePolicy(model, policy_version=1)
    args.out.mkdir(parents=True)
    started = time.monotonic()
    result = {'status': 'BENCHMARKING_CPU_GROUP_PREFILL_NOT_RUNTIME_RELEASE',
        'started_at': datetime.now(timezone.utc).isoformat(), 'source_pins': pins,
        'memory_admission': admission, 'parameter_count': sum(x.numel() for x in model.parameters()),
        'dtype': 'float32', 'torch_threads': torch.get_num_threads(), 'cases': [],
        'scope': 'Paired single-thread CPU experimental identical-group prefill compute reuse including '
            'private KV promotion/copy. No paged or shared KV memory, cross-request prefix cache, runtime '
            'integration, GPU throughput, full-size scaling or capability qualification.'}
    for group, prefix in ((8, 32), (8, 128), (8, 512), (16, 128), (16, 512)):
        generator = torch.Generator().manual_seed(20261205+prefix)
        ids = torch.randint(0, 255, (1, prefix), generator=generator).expand(group, -1).contiguous()
        work = []
        hook = model.embed_tokens.register_forward_pre_hook(lambda layer, args: work.append(args[0].numel()))
        a, ac = baseline.prefill(ids);baseline_work = sum(work);work.clear()
        b, bc = reuse.prefill(ids);reuse_work = sum(work);hook.remove()
        if baseline_work != group*prefix or reuse_work != prefix:
            raise ValueError('actual forwarded prefill work does not match declared reuse')
        max_logits_delta = float((a-b).abs().max())
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
        for step in range(4):
            token = (torch.arange(group)[:, None]+step+13) % 256
            a, b = baseline.forward_chunk(token, ac), reuse.forward_chunk(token, bc)
            max_logits_delta = max(max_logits_delta, float((a-b).abs().max()))
            torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
        del a, b, ac, bc
        sample = lambda engine: engine.generate(ids, max_new_tokens=32, eos_token_id=255,
            generator=torch.Generator().manual_seed(20261205))
        old, new = sample(baseline), sample(reuse)
        behavior_delta = 0.0
        for x, y in zip(old, new):
            if x['response_ids'] != y['response_ids'] or x['terminated'] != y['terminated']:
                raise ValueError('seeded sample changed under experimental prefill reuse')
            left, right = torch.tensor(x['behavior_logprobs']), torch.tensor(y['behavior_logprobs'])
            behavior_delta = max(behavior_delta, float((left-right).abs().max()))
            torch.testing.assert_close(left, right, rtol=1e-5, atol=2e-6)
        # Warm both paths before alternating measured order. Allocation and
        # duplicate detection remain inside the measured calls.
        baseline.prefill(ids);reuse.prefill(ids)
        timing = paired_timing(lambda: baseline.prefill(ids), lambda: reuse.prefill(ids), 5)
        generation = paired_timing(lambda: sample(baseline), lambda: sample(reuse), 3)
        row = {'group_size': group, 'prompt_length': prefix, 'max_new_tokens': 32,
            'actual_baseline_prefill_forwarded_tokens': baseline_work,
            'actual_reused_prefill_forwarded_tokens': reuse_work,
            'max_prefill_or_decode_logit_delta': max_logits_delta,
            'seeded_response_tokens_equal': True, 'max_behavior_logprob_delta': behavior_delta,
            'prefill': timing, 'whole_generation': generation,
            'prefill_speed_ratio_baseline_over_reuse': timing['baseline']['median_seconds']/timing['reuse']['median_seconds'],
            'whole_generation_speed_ratio_baseline_over_reuse': generation['baseline']['median_seconds']/generation['reuse']['median_seconds'],
            'generated_response_tokens': sum(len(x['response_ids']) for x in old)}
        result['cases'].append(row)
        (args.out/'benchmark_status.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:') and int(line.split()[1]) > 2*1024**2:
                raise MemoryError('experimental prefill benchmark exceeds2GiB RSS')
        if any(sha(ROOT/path) != value for path, value in pins.items()):
            raise ValueError('experimental benchmark implementation changed')
    result.update(status='MEASURED_CPU_GROUP_PREFILL_REUSE_NOT_GPU_OR_RUNTIME_RELEASE',
        checked_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
    (args.out/'benchmark_status.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    print(json.dumps({'status': result['status'], 'elapsed_seconds': result['elapsed_seconds'],
        'cases': [{k: row[k] for k in ('group_size', 'prompt_length', 'prefill_speed_ratio_baseline_over_reuse',
            'whole_generation_speed_ratio_baseline_over_reuse')} for row in result['cases']]}), flush=True)


if __name__ == '__main__':
    main()

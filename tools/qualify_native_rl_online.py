#!/usr/bin/env python3
"""Actual native-key CPU online updates and four owned-child crash boundaries.

Use an isolated instance of the established diagnostic harness. Its subprocess
entry is this wrapper, so parent and killed children build the same native actor.
Existing runtime and harness files are not modified. This is not GPU/native DCP.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'model/src'), str(ROOT/'rl/src'),
               str(ROOT/'pretrain/backends/torchtitan'), str(ROOT/'rl/backends/torchtitan')]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def reward(prompt, response, terminated):
    return float(response[0] % 4 == prompt['gold'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--child', action='store_true')
    p.add_argument('--boundary')
    p.add_argument('--target', type=int, default=9)
    p.add_argument('--prefill-compute-reuse', action='store_true')
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('explicit hidden CUDA required')
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    admission = None
    if not args.child:
        memory = module('native_online_actual_memory_policy', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
        admission = memory.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
        if not admission['admitted']:
            raise RuntimeError('original raw16/effective32GiB guard refused native online qualification')
    import torch
    from yuformer_rl.online_training import weight_digest
    from yuformer_rl_ext.actor import RLTitanActor
    from yuformer_rl_ext.online_cpu import NativeOnlineCPUActor, NativeCPUOnlineGRPO
    harness_path = ROOT/'tools/qualify_rl_durable_online.py'
    harness = module('isolated_native_online_diagnostic_harness', harness_path)
    # Only this imported module's namespace changes. Bind both this wrapper and
    # the original harness bytes below; no pre-existing process/module is patched.
    harness.__file__ = str(Path(__file__).resolve())

    def service(path, hook=None, prefill_compute_reuse=False):
        torch.set_num_threads(1)
        torch.manual_seed(20261205)
        actor = NativeOnlineCPUActor(RLTitanActor.Config(preset='native-online-cpu',
            config_path=str(ROOT/'rl/configs/native_online_cpu_tiny.yaml'), logprob_chunk_tokens=3))
        prompts = [{'id': f'{a}+{b}', 'input_ids': [1+a, 12+b, 19], 'gold': (a+b) % 4}
                   for a in range(4) for b in range(4)]
        engine = NativeCPUOnlineGRPO(actor, torch.optim.AdamW(actor.parameters(), lr=.003),
            prompts, reward, workers=2, group_size=8, max_new_tokens=3,
            eos_token_id=0, seed=20261205)
        return harness.driver.DurableCPUOnline(engine,
            {'reward_identity': harness.driver.digest({'verifier': 'SYNTHETIC_MOD4_PROTOCOL_ONLY_V1'}),
             'reference_identity': weight_digest(engine.reference)}, path,
            boundary_hook=hook, prefill_compute_reuse=prefill_compute_reuse)

    harness.service = service
    if args.child:
        harness.child(args)
        return
    files = [Path(__file__).resolve(), harness_path, ROOT/'rl/configs/native_online_cpu_tiny.yaml',
             ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py', ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json',
             ROOT/'rl/scripts/durable_cpu_online.py', ROOT/'rl/scripts/qualify_cpu_online_recovery.py',
             ROOT/'rl/experiments/group_prefill_reuse_v1.py',
             *sorted((ROOT/'rl/backends/torchtitan').rglob('*.py')),
             *sorted((ROOT/'pretrain/backends/torchtitan/yuformer_ext').rglob('*.py')),
             *sorted((ROOT/'rl/src').rglob('*.py')), *sorted((ROOT/'model/src').rglob('*.py'))]
    pins = {str(p.relative_to(ROOT)): harness.driver.file_sha(p) for p in files}
    result = asyncio.run(harness.qualification(args, admission))
    if any(harness.driver.file_sha(ROOT/p) != h for p, h in pins.items()):
        raise ValueError('native online diagnostic source changed')
    value = {**result, 'status': 'PASS_NATIVE_KEY_CPU_JOURNALED_ONLINE_RESTART_NOT_GPU_RELEASE',
             'native_checked_at': datetime.now(timezone.utc).isoformat(), 'source_pins': pins,
             'inner_harness_receipt_sha256': harness.driver.file_sha(args.out/'qualification.json'),
             'native_state_dict_prefix': 'core.', 'eos_token_id': 0,
             'checkpoint_kind': 'CPU_REFERENCE_TORCH_SAVE_WITH_NATIVE_KEYS_NOT_DCP',
             'scope': 'Tiny native core.* actor, chunked selected-action backward, existing cached decoder and '
                      'strict-lag0 journal: eight actual durable updates, graceful/fresh-container controls and '
                      'four owned CPU SIGKILL boundaries. No GPU/FSDP/NCCL/native DCP/RPC/power-loss or capability release.'}
    harness.write(args.out/'native_qualification.json', value)
    print(json.dumps({k: value[k] for k in ('status', 'actual_sigkills', 'elapsed_seconds', 'final_policy_version')}), flush=True)


if __name__ == '__main__':
    main()

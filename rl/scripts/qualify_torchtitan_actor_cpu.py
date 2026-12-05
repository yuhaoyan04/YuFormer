#!/usr/bin/env python3
"""Two tiny CPU/Gloo ranks: native action scoring, global objective and DCP.

Run only after the original CPU memory admission guard, under nice15 with CUDA
hidden. No rollout service, GPU/FSDP/NCCL, asynchronous DCP or crash claim.
"""
import argparse
import copy
from contextlib import nullcontext
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def main(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU qualification requires CUDA explicitly hidden')
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    sys.path[:0] = [str(ROOT/'model/src'), str(ROOT/'rl/src'),
                   str(ROOT/'pretrain/backends/torchtitan'), str(ROOT/'rl/backends/torchtitan')]
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    from yuformer_model.config import ModelConfig
    from yuformer_rl_ext.actor import RLTitanActor, shifted_actions, policy_loss_sum, global_token_denominator
    from yuformer_ext.checkpoint import DurableFileSystemWriter
    shape = ModelConfig.from_preset('tiny', args.model_config)
    if shape.hidden_size > 128 or shape.num_layers > 4 or shape.max_seq_len > 128 or shape.vocab_size > 1024:
        raise ValueError('tiny CPU model bounds exceeded')
    if args.out.exists():
        raise ValueError('immutable qualification output already exists')
    files = [Path(__file__).resolve(), args.model_config.resolve(),
             *sorted((ROOT/'model/src').rglob('*.py')), *sorted((ROOT/'rl/src').rglob('*.py')),
             *sorted((ROOT/'rl/backends/torchtitan').rglob('*.py')),
             *sorted((ROOT/'pretrain/backends/torchtitan/yuformer_ext').rglob('*.py'))]
    pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(seconds=90))
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        if world != 2:
            raise ValueError('exactly two CPU ranks required')
        torch.manual_seed(20261205)
        actor = RLTitanActor(RLTitanActor.Config(preset='tiny', config_path=str(args.model_config), logprob_chunk_tokens=3))
        if sum(p.numel() for p in actor.parameters()) > 1000000:
            raise ValueError('CPU parameter budget exceeded')
        ddp = torch.nn.parallel.DistributedDataParallel(actor)
        accumulated = torch.nn.parallel.DistributedDataParallel(copy.deepcopy(actor))
        serial = copy.deepcopy(actor)
        optimizer = torch.optim.AdamW(ddp.parameters(), lr=.001)
        accumulated_opt = torch.optim.AdamW(accumulated.parameters(), lr=.001)
        serial_opt = torch.optim.AdamW(serial.parameters(), lr=.001)
        tokens = torch.tensor([[4, 5, 6, 0, 0, 0], [7, 8, 9, 10, 11, 0]])+rank
        # EOS=0 remains real even on rank1; padding is represented by masks.
        tokens[0, 3:] = 0;tokens[1, 5] = 0
        keep = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
        response = torch.tensor([[0, 0, 1, 1, 0, 0], [0, 0, 0, 1, 1, 1]], dtype=torch.bool)
        values = shifted_actions(tokens, keep, response)
        with torch.no_grad():
            behavior = actor(**values)+.04
        reference = behavior-.08
        advantages = torch.tensor([1., -.5])

        def data(case):
            iv = {k: v.clone() for k, v in values.items()}
            if case == 'all_zero' or (case == 'zero_rank' and rank == 1):
                iv['response_mask'].zero_()
            elif rank == 1:
                iv['response_mask'][0].zero_()
                iv['response_mask'][1, 3:] = False
            return iv, behavior, reference, advantages

        def update(model, opt, datum, *, micro_size):
            iv, old, ref, adv = datum
            local_count = iv['response_mask'].sum()
            divisor, total = global_token_denominator(local_count, gradient_reduction='mean')
            # Exercise the SUM contract independently without using it for DDP.
            summed_divisor, summed_count = global_token_denominator(local_count, gradient_reduction='sum')
            if summed_count != total or summed_divisor != divisor*world:
                raise ValueError('explicit SUM/MEAN denominator relationship differs')
            if not total:
                return False, total
            opt.zero_grad(set_to_none=True)
            for start in range(0, len(adv), micro_size):
                end = start+micro_size
                context = model.no_sync() if end < len(adv) else nullcontext()
                with context:
                    part = {k: v[start:end] for k, v in iv.items()}
                    logp = model(**part)
                    loss, _ = policy_loss_sum(logp, old[start:end], adv[start:end], part['response_mask'],
                                              reference_logp=ref[start:end], kl_beta=.03)
                    (loss/divisor).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            return True, total

        def max_delta(a, b):
            return max(float((p-q).detach().abs().max()) for p, q in zip(a.parameters(), b.parameters()))

        serial_delta = accumulation_delta = 0.
        control = {'updates': torch.tensor(0), 'updated_action_tokens': torch.tensor(0)}
        for case in ('zero_rank', 'unequal_lengths'):
            datum = data(case)
            examples = [None]*world
            dist.all_gather_object(examples, datum)
            stepped, count = update(ddp, optimizer, datum, micro_size=2)
            update(accumulated, accumulated_opt, datum, micro_size=1)
            serial_opt.zero_grad(set_to_none=True)
            objective = 0
            for iv, old, ref, adv in examples:
                loss, _ = policy_loss_sum(serial(**iv), old, adv, iv['response_mask'], reference_logp=ref, kl_beta=.03)
                objective = objective+loss
            (objective/count).backward()
            torch.nn.utils.clip_grad_norm_(serial.parameters(), 1., error_if_nonfinite=True)
            serial_opt.step()
            serial_delta = max(serial_delta, max_delta(ddp.module, serial))
            accumulation_delta = max(accumulation_delta, max_delta(ddp.module, accumulated.module))
            control['updates'] += int(stepped);control['updated_action_tokens'] += count
        if serial_delta > 2e-6 or accumulation_delta > 2e-6:
            raise ValueError('global action-token update differs across serial/DDP/accumulation')

        def state_equal(a, b):
            if isinstance(a, torch.Tensor):
                return isinstance(b, torch.Tensor) and torch.equal(a, b)
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(state_equal(a[k], b[k]) for k in a)
            if isinstance(a, (tuple, list)):
                return len(a) == len(b) and all(state_equal(x, y) for x, y in zip(a, b))
            return a == b

        before = copy.deepcopy((ddp.module.state_dict(), optimizer.state_dict(), control))
        stepped, count = update(ddp, optimizer, data('all_zero'), micro_size=1)
        all_zero_exact = not stepped and count == 0 and state_equal(before, (ddp.module.state_dict(), optimizer.state_dict(), control))
        if not all_zero_exact:
            raise ValueError('all-zero group advanced optimizer or state')
        checkpoint = args.out/'checkpoint'
        m, o = get_state_dict(ddp, optimizer)
        dcp.save({'model': m, 'optimizer': o, 'control': control}, checkpoint_id=checkpoint,
                 storage_writer=DurableFileSystemWriter(checkpoint))
        update(ddp, optimizer, data('unequal_lengths'), micro_size=1)
        restored = torch.nn.parallel.DistributedDataParallel(RLTitanActor(RLTitanActor.Config(
            preset='tiny', config_path=str(args.model_config), logprob_chunk_tokens=3)))
        restored_opt = torch.optim.AdamW(restored.parameters(), lr=.001)
        m, o = get_state_dict(restored, restored_opt)
        state = {'model': m, 'optimizer': o, 'control': {k: torch.tensor(0) for k in control}}
        dcp.load(state, checkpoint_id=checkpoint)
        set_state_dict(restored, restored_opt, model_state_dict=state['model'], optim_state_dict=state['optimizer'])
        if not state_equal(control, state['control']):
            raise ValueError('native actor control counters not restored')
        update(restored, restored_opt, data('unequal_lengths'), micro_size=1)
        delta = max_delta(ddp, restored)
        adam_exact = state_equal(optimizer.state_dict(), restored_opt.state_dict())
        if delta != 0 or not adam_exact:
            raise ValueError('native DCP next actor update or Adam state differs')
        if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest for p, digest in pins.items()):
            raise ValueError('actor qualification source changed')
        receipts = [None]*world
        dist.all_gather_object(receipts, {'rank': rank, 'serial_max_parameter_delta': serial_delta,
            'accumulation_max_parameter_delta': accumulation_delta, 'dcp_next_update_parameter_delta': delta,
            'adam_exact': adam_exact, 'all_zero_did_not_step': all_zero_exact,
            'restored_updates': int(state['control']['updates']),
            'restored_updated_action_tokens': int(state['control']['updated_action_tokens'])})
        if rank == 0:
            result = {'status': 'PASS_NATIVE_RL_ACTOR_TWO_RANK_CPU_ONLY',
                'checked_at': datetime.now(timezone.utc).isoformat(), 'ranks': receipts, 'source_pins': pins,
                'torch_version': str(torch.__version__), 'world_size': world, 'gradient_reduction': 'DDP_MEAN',
                'scope': 'Actual native actor FP32 two-rank Gloo/DDP, unequal response lengths, one dummy-only rank, '
                    'global action-token normalization, accumulation parity and synchronous native DCP model/Adam/counters '
                    'with exact next update. No production admission, RNG/rollout cursor integration, FSDP2/NCCL/GPU, '
                    'asynchronous DCP, SIGKILL, full-size throughput or capability claim.'}
            (args.out/'qualification.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
            print(json.dumps({'status': result['status'], 'ranks': receipts}), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())

#!/usr/bin/env python3
"""Real native autoregressive async rollout/GRPO CPU protocol qualification."""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'rl/src'),str(ROOT/'model/src')]
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.online_training import AsyncReferenceGRPO, weight_digest


def main(args):
    if args.out.exists():raise ValueError('immutable CPU qualification already exists')
    torch.set_num_threads(1);torch.manual_seed(20261204)
    cfg=ModelConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_layers=2,num_heads=4,
        num_kv_heads=2,max_seq_len=16,window_size=4,attention_every=2,rope_percent=.5,
        qk_norm=True,attention_output_gate=True,tie_word_embeddings=True)
    model=YuFormerModel(cfg);optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    prompts=[{'id':f'{a}+{b}','input_ids':[10+a,20+b,30],'gold':(a+b)%4} for a in range(4) for b in range(4)]
    def measure():
        with torch.no_grad():
            probabilities=model(torch.tensor([p['input_ids'] for p in prompts]))[:,-1].softmax(-1)
            mass=torch.stack([probabilities[:,i::4].sum(-1) for i in range(4)],dim=-1)
            gold=torch.tensor([p['gold'] for p in prompts])
            return {'training_task_mod4_class_accuracy':float((mass.argmax(-1)==gold).float().mean()),
                'training_task_correct_class_probability':float(mass.gather(1,gold[:,None]).mean())}
    before=weight_digest(model);initial=measure()
    engine=AsyncReferenceGRPO(model,optimizer,prompts,lambda p,r,t:float(r[0]%4==p['gold']),
        workers=2,group_size=8,capacity_groups=4,max_new_tokens=3,eos_token_id=63,seed=20261204)
    result=asyncio.run(engine.run(args.updates));final=measure()
    if before==weight_digest(model) or any(w.version!=args.updates for w in engine.workers):raise ValueError('online weights were not updated/acknowledged')
    result.update(checked_at=datetime.now(timezone.utc).isoformat(),parameters=model.num_parameters(),
        initial_weight_sha256=before,initial_diagnostic=initial,final_diagnostic=final,
        source_pins={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).resolve(),
            ROOT/'rl/src/yuformer_rl/online_training.py',ROOT/'rl/src/yuformer_rl/policy_queue.py',ROOT/'rl/src/yuformer_rl/cached_policy.py',ROOT/'rl/src/yuformer_rl/objectives.py']},
        scope='Two real concurrent CPU native-KV rollout workers; unrestricted64token categorical autoregression, G8, up to3tokens, exact model-weight ACK, strict lag0, actual GRPO backward/AdamW. Synthetic first-token mod4 reward accepts length-capped responses for this protocol diagnostic only. Same training-task measurements; not natural-language math, heldout accuracy, GPU throughput or durable distributed resume.')
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('trace','source_pins')},sort_keys=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--updates',type=int,default=60);p.add_argument('--out',type=Path,required=True);main(p.parse_args())

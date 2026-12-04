#!/usr/bin/env python3
"""A learnable constant-reward-class control for the real online CPU loop."""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'rl/src'),str(ROOT/'model/src')]
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.online_training import AsyncReferenceGRPO, weight_digest


def main(args):
    if args.out.exists():raise ValueError('immutable positive control already exists')
    torch.set_num_threads(1);torch.manual_seed(20261204)
    model=YuFormerModel(ModelConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_layers=2,
        num_heads=4,num_kv_heads=2,max_seq_len=16,window_size=4,attention_every=2,rope_percent=.5,
        qk_norm=True,attention_output_gate=True,tie_word_embeddings=True))
    prompt={'id':'constant_reward_positive_control','input_ids':[10,20,30]}
    def probability():
        with torch.no_grad():return float(model(torch.tensor([prompt['input_ids']]))[0,-1].softmax(-1)[::4].sum())
    initial=probability();before=weight_digest(model)
    engine=AsyncReferenceGRPO(model,torch.optim.AdamW(model.parameters(),lr=.002),[prompt],
        lambda p,r,t:float(r[0]%4==0),workers=2,group_size=8,capacity_groups=4,
        max_new_tokens=3,eos_token_id=63,seed=20261204)
    result=asyncio.run(engine.run(args.updates));final=probability()
    passed=final>initial+.2
    result.update(status='PASS_CPU_ONLINE_LEARNING_POSITIVE_CONTROL' if passed else 'FAIL_CPU_ONLINE_LEARNING_POSITIVE_CONTROL',
        checked_at=datetime.now(timezone.utc).isoformat(),initial_reward_class_probability=initial,
        final_reward_class_probability=final,initial_weight_sha256=before,
        qualifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='One fixed prompt, reward for first token modulo4=0, full64-token autoregressive sampling, actual two-worker cached online GRPO. A learnable optimizer/protocol control, not math reasoning or heldout capability; truncated synthetic responses allowed for this control only.')
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='trace'}),flush=True)
    if not passed:raise ValueError('online positive control did not improve the known reward class')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--updates',type=int,default=60);p.add_argument('--out',type=Path,required=True);main(p.parse_args())

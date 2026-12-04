#!/usr/bin/env python3
"""Actual tiny YuFormer GRPO updates on a controlled finite arithmetic task.

This is an algorithm/mechanics smoke, with constrained single-token actions and
training-set diagnostics. It is NOT a natural-language or downstream score and
does not qualify the production inference backend.
"""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'model/src'),str(ROOT/'rl/src')]
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.objectives import grouped_advantages,clipped_policy_loss


def digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main(args):
    torch.set_num_threads(2);torch.manual_seed(20261204)
    config=ModelConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_layers=2,
        num_heads=4,num_kv_heads=2,max_seq_len=16,window_size=4,attention_every=2,
        rope_percent=.5,qk_norm=True,attention_output_gate=True)
    model=YuFormerModel(config)
    reference=copy.deepcopy(model).eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    prompts=torch.tensor([[10+a,20+b,30] for a in range(4) for b in range(4)])
    gold=torch.tensor([(a+b)%4 for a in range(4) for b in range(4)])
    def distribution(m):return m(prompts)[:,-1,4:8].log_softmax(-1)
    with torch.no_grad():
        initial=distribution(model);initial_accuracy=float((initial.argmax(-1)==gold).float().mean())
        initial_probability=float(initial.exp().gather(1,gold[:,None]).mean())
        ref=distribution(reference)
    start=digest(model);trace=[];updated=0
    for version in range(args.updates):
        with torch.no_grad():
            behavior=distribution(model)
            actions=torch.multinomial(behavior.exp(),8,replacement=True)
            rewards=(actions==gold[:,None]).float().flatten()
            old=behavior.gather(1,actions).flatten()[:,None]
        advantage,eligible=grouped_advantages(rewards,group_size=8)
        if not bool(eligible.any()):
            trace.append({'version':version,'status':'NO_ELIGIBLE_GROUPS_NO_OPTIMIZER_STEP'});continue
        current=distribution(model).gather(1,actions).flatten()[:,None]
        ref_selected=ref.gather(1,actions).flatten()[:,None]
        loss,metrics=clipped_policy_loss(current,old,advantage,eligible[:,None],
            clip_low=.2,clip_high=.28,reference_logp=ref_selected,kl_beta=.001,reduction='token_mean')
        if not torch.isfinite(loss):raise ValueError('nonfinite GRPO objective')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step();updated+=1
        trace.append({'version':version,'loss':float(loss.detach()),'sample_reward':float(rewards.mean()),
            'eligible_responses':int(eligible.sum()),'preclip_gradient_norm':float(norm),**metrics})
    with torch.no_grad():
        final=distribution(model);accuracy=float((final.argmax(-1)==gold).float().mean())
        probability=float(final.exp().gather(1,gold[:,None]).mean())
    end=digest(model)
    if updated==0 or start==end or not probability>initial_probability:
        raise ValueError('actual policy failed update/probability smoke criterion')
    result={'status':'PASS_ACTUAL_TINY_YUFORMER_GRPO_CPU_MECHANICS',
        'checked_at':datetime.now(timezone.utc).isoformat(),'model_parameters':model.num_parameters(),
        'optimizer_updates':updated,'initial_weight_sha256':start,'final_weight_sha256':end,
        'initial_training_task_accuracy':initial_accuracy,'final_training_task_accuracy':accuracy,
        'initial_correct_action_probability':initial_probability,'final_correct_action_probability':probability,
        'scope':'16 synthetic prompts; constrained4choice single-token actions;8fresh on-policy samples/group; actual YuFormer forward/backward/AdamW, same training-task diagnostics, NOT heldout capability, NOT natural-language rollout throughput or production GPU qualification.',
        'trace':trace}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as handle:handle.write(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='trace'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--updates',type=int,default=80);p.add_argument('--out',type=Path,required=True);main(p.parse_args())

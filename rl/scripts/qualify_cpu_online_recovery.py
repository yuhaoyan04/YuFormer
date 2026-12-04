#!/usr/bin/env python3
"""Actual CPU GRPO checkpoint/restore and own-child SIGKILL publication tests."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
from datetime import datetime,timezone

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'model/src'),str(ROOT/'rl/src')]
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.online_training import AsyncReferenceGRPO,weight_digest,runtime_source_identity
from yuformer_rl.online_checkpoint import save_quiescent,load_quiescent

REWARD=hashlib.sha256(b'synthetic-mod4-first-token-capped-response-protocol-control-v1').hexdigest()


def build():
    torch.set_num_threads(1);torch.manual_seed(20261204)
    model=YuFormerModel(ModelConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_layers=2,
        num_heads=4,num_kv_heads=2,max_seq_len=32,window_size=4,attention_every=2,rope_percent=.5,
        qk_norm=True,attention_output_gate=True,tie_word_embeddings=True))
    prompts=[{'id':f'{a}+{b}','input_ids':[1+a,12+b,19],'gold':(a+b)%4} for a in range(4) for b in range(4)]
    learner=AsyncReferenceGRPO(model,torch.optim.AdamW(model.parameters(),lr=.003),prompts,
        lambda p,r,t:float(r[0]%4==p['gold']),workers=2,group_size=8,max_new_tokens=3,eos_token_id=63,seed=20261204)
    return learner,{'reward_identity':REWARD,'reference_identity':weight_digest(learner.reference)}


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return isinstance(b,(tuple,list)) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


async def ordered_batch(learner):
    state={k:v.detach().clone() for k,v in learner.model.state_dict().items()};sha=weight_digest(learner.model);groups=[]
    for index,worker in enumerate(learner.workers):
        await worker.install(learner.version,sha,state)
        for _ in range(64):
            prompt=learner.prompts[(index+worker.cursor*len(learner.workers))%len(learner.prompts)]
            group=await worker.generate(prompt,learner.reward_function)
            if len({r.reward for r in group})>1:groups.append(group);break
        else:raise ValueError('controlled parity resampling budget exhausted')
    return groups


def child(args):
    learner,kwargs=build();asyncio.run(learner.run(4));ready=args.out.with_name(args.out.name+'.ready')
    if args.phase=='partial':
        import yuformer_rl.online_checkpoint as checkpoint
        replace=checkpoint.os.replace
        def stop_before_manifest(source,target):
            replace(source,target)
            if Path(source).name=='state.pt.partial' and Path(target).name=='state.pt':
                ready.write_text('STATE_FSYNCED_NO_COMPLETION_MARKER\n');os.kill(os.getpid(),signal.SIGSTOP)
        checkpoint.os.replace=stop_before_manifest
    save_quiescent(learner,args.out,**kwargs)
    ready.write_text('COMPLETE_DURABLE_BOUNDARY\n');os.kill(os.getpid(),signal.SIGSTOP)


def kill_at_boundary(out,phase):
    ready=out.with_name(out.name+'.ready')
    command=[sys.executable,str(Path(__file__).resolve()),'--out',str(out),'--phase',phase]
    process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
        stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    deadline=time.monotonic()+40
    try:
        while not ready.exists():
            if process.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError('CPU qualification child did not reach its declared checkpoint boundary')
            time.sleep(.02)
        os.kill(process.pid,signal.SIGKILL);stdout,stderr=process.communicate(timeout=10)
        if process.returncode!=-signal.SIGKILL:raise ValueError('child did not terminate by SIGKILL')
        return {'phase':phase,'pid':process.pid,'returncode':process.returncode,'boundary':ready.read_text().strip(),
            'complete_marker_exists':(out/'checkpoint.json').exists(),'state_file_exists':(out/'state.pt').exists()}
    finally:
        if process.poll() is None:process.kill();process.communicate(timeout=10)


def main(args):
    if args.phase!='main':child(args);return
    if args.out.exists():raise ValueError('immutable qualification output already exists')
    args.out.mkdir(parents=True);start=time.perf_counter();learner,kwargs=build();saved=[]
    def checkpoint(owner):
        path=args.out/f'step-{owner.total_optimizer_updates}';save_quiescent(owner,path,**kwargs);saved.append(path)
    asyncio.run(learner.run(4,checkpoint_every=2,checkpoint_callback=checkpoint))
    expected_rng=(torch.get_rng_state(),random.getstate(),np.random.get_state())
    resumed,resume_kwargs=build();torch.rand(11);random.random();np.random.random(7)
    load_quiescent(resumed,saved[-1],**resume_kwargs)
    exact=(weight_digest(learner.model)==weight_digest(resumed.model) and weight_digest(learner.reference)==weight_digest(resumed.reference)
        and equal(learner.optimizer.state_dict(),resumed.optimizer.state_dict())
        and all(a.cursor==b.cursor and a.generated_tokens==b.generated_tokens and a.terminated_responses==b.terminated_responses
            and torch.equal(a.generator.get_state(),b.generator.get_state()) for a,b in zip(learner.workers,resumed.workers)))
    rng_exact=equal(expected_rng,(torch.get_rng_state(),random.getstate(),np.random.get_state()))
    first=asyncio.run(ordered_batch(learner));second=asyncio.run(ordered_batch(resumed))
    if first!=second:raise ValueError('restored sampler/cursor does not reproduce the controlled next groups')
    learner.update(first);resumed.update(second)
    delta=max(float((a.detach()-b.detach()).abs().max()) for a,b in zip(learner.model.parameters(),resumed.model.parameters()))
    if not exact or not rng_exact or delta!=0 or not equal(learner.optimizer.state_dict(),resumed.optimizer.state_dict()):
        raise ValueError('CPU checkpoint controlled next update did not resume exactly')
    partial=kill_at_boundary(args.out/'killed-before-marker','partial');fresh,fresh_kwargs=build();before=weight_digest(fresh.model)
    try:load_quiescent(fresh,args.out/'killed-before-marker',**fresh_kwargs)
    except ValueError:partial_rejected=True
    else:partial_rejected=False
    if not partial_rejected or partial['complete_marker_exists'] or weight_digest(fresh.model)!=before:
        raise ValueError('partial checkpoint was admitted after process death')
    complete=kill_at_boundary(args.out/'killed-after-marker','complete');fresh,fresh_kwargs=build()
    load_quiescent(fresh,args.out/'killed-after-marker',**fresh_kwargs);result=asyncio.run(fresh.run(2))
    if result['total_optimizer_updates']!=6 or result['policy_version']!=6 or result['all_worker_versions']!=[6,6]:
        raise ValueError('completed killed checkpoint did not continue its optimizer/publication counters')
    final=save_quiescent(fresh,args.out/'resumed-step-6',**fresh_kwargs)
    receipt={'status':'PASS_CPU_QUIESCENT_ONLINE_RL_RESTORE_AND_SIGKILL_PUBLICATION','checked_at':datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds':time.perf_counter()-start,'source_pins':runtime_source_identity(),
        'qualifier_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'actor_optimizer_reference_sampler_cursors_restored':exact,'torch_python_numpy_rng_exact':rng_exact,
        'controlled_next_groups_exact':True,'controlled_next_update_max_parameter_delta':delta,
        'periodic_saved_update_numbers':[2,4],'partial_sigkill':partial,'partial_checkpoint_rejected':partial_rejected,
        'complete_sigkill':complete,'resumed_policy_version':result['policy_version'],'resumed_total_optimizer_updates':result['total_optimizer_updates'],
        'resumed_worker_versions':result['all_worker_versions'],'resumed_total_prompt_groups':final['total_prompt_groups'],
        'resumed_generated_response_tokens':final['total_generated_response_tokens'],
        'resumed_updated_response_tokens':final['total_updated_response_tokens'],
        'scope':'Actual own CPU child SIGKILL before/after durable completion marker; exact controlled next groups/update and state/RNG restoration, actual concurrent continuation. Fixed-LR tiny synthetic GRPO protocol only; concurrent scheduling is not promised bitwise identical. Not GPU, native DCP/FSDP, in-flight queue replay or downstream capability qualification.'}
    (args.out/'qualification.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='source_pins'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--phase',choices=['main','partial','complete'],default='main');main(p.parse_args())

#!/usr/bin/env python3
"""Two real Gloo/DDP ranks: token normalization and native DCP/RNG/cursor resume.

Run with torch.distributed.run --standalone --nproc_per_node=2. This does not
qualify FSDP2/NCCL, CUDA streams, asynchronous GPU DCP or SIGKILL recovery.
"""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import random
import sys

os.environ['CUDA_VISIBLE_DEVICES']=''


def main(args):
    c=json.loads(args.contract.read_text());sys.path[:0]=c['source_roots']
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    from yuformer_sft_ext.config import build_config
    from yuformer_sft_ext.runtime import SFTTrainer
    from yuformer_ext.checkpoint import DurableFileSystemWriter
    from yuformer_model.config import ModelConfig
    if c['mode']!='qualification':raise ValueError('CPU mechanism qualification only')
    shape=ModelConfig.from_preset(c['model']['preset'],c['model']['configs'])
    if shape.hidden_size>128 or shape.num_layers>4 or shape.max_seq_len>128:raise ValueError('CPU qualifier requires a tiny bounded model')
    torch.set_num_threads(1);dist.init_process_group('gloo',timeout=timedelta(seconds=120))
    rank,world=dist.get_rank(),dist.get_world_size()
    try:
        if world!=2 or c['parallel']['world_size']!=2:raise ValueError('qualifier requires exactly two ranks')
        if args.out.exists():raise ValueError('immutable distributed qualification directory already exists')
        torch.manual_seed(17+rank);np.random.seed(17+rank);random.seed(17+rank)
        config=build_config(c)
        def construct():
            model=config.model_spec.model.build()
            if sum(p.numel() for p in model.parameters())>5000000:raise ValueError('CPU parameter budget exceeded')
            ddp=torch.nn.parallel.DistributedDataParallel(model)
            optimizer=torch.optim.AdamW(ddp.parameters(),lr=.001)
            loader=config.dataloader.build(dp_world_size=2,dp_rank=rank,tokenizer=None,seq_len=config.training.seq_len,local_batch_size=1)
            control=object.__new__(SFTTrainer);control.config=config;control.dataloader=loader
            control.step=0;control.ntokens_seen=0;control._assistant_targets=0
            control.lr_schedulers=config.lr_scheduler.build(optimizers=[optimizer],training_steps=config.training.steps)
            return ddp,optimizer,loader,control
        model,optimizer,loader,control=construct()
        import copy
        reference=copy.deepcopy(model.module);reference_opt=torch.optim.AdamW(reference.parameters(),lr=.001)
        def update(model,optimizer,loader,control,compare=False):
            values,labels=next(iter(loader))
            if rank==1:labels=labels.clone();labels[:,::2]=-100
            examples=[None]*2
            if compare:dist.all_gather_object(examples,(values,labels))
            count=(labels!=-100).sum();dist.all_reduce(count)
            if int(count)<=0:raise ValueError('empty distributed target group')
            inputs=values.pop('input');pred=model(inputs,**values)
            loss=torch.nn.functional.cross_entropy(pred.flatten(0,1),labels.flatten(),ignore_index=-100,reduction='sum')
            optimizer.zero_grad(set_to_none=True);(loss*(world/float(count))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            control.lr_schedulers.step()
            control.step+=1;control.ntokens_seen+=labels.numel();control._assistant_targets+=int((labels!=-100).sum())
            delta=0.
            if compare:
                reference_opt.zero_grad(set_to_none=True);summed=0
                for iv,il in examples:
                    iv=dict(iv);ip=iv.pop('input');output=reference(ip,**iv)
                    summed=summed+torch.nn.functional.cross_entropy(output.flatten(0,1),il.flatten(),ignore_index=-100,reduction='sum')
                (summed/float(count)).backward();torch.nn.utils.clip_grad_norm_(reference.parameters(),1.,error_if_nonfinite=True);reference_opt.step()
                delta=max(float((a-b).detach().abs().max()) for a,b in zip(model.module.parameters(),reference.parameters()))
                if delta>1e-6:raise ValueError('DDP global-token update differs from direct serial objective')
            return delta
        parity=update(model,optimizer,loader,control,compare=True);update(model,optimizer,loader,control)
        checkpoint=args.out/'checkpoint'
        mstate,ostate=get_state_dict(model,optimizer)
        state={'model':mstate,'optimizer':ostate,'trainer':control,'dataloader':loader,'lr_scheduler':control.lr_schedulers}
        dcp.save(state,checkpoint_id=checkpoint,storage_writer=DurableFileSystemWriter(checkpoint))
        expected_lr=optimizer.param_groups[0]['lr']
        expected_probe=(torch.rand(3),random.random(),np.random.rand(3))
        update(model,optimizer,loader,control)
        restored,opt2,loader2,control2=construct();m2,o2=get_state_dict(restored,opt2)
        state2={'model':m2,'optimizer':o2,'trainer':control2,'dataloader':loader2,'lr_scheduler':control2.lr_schedulers}
        dcp.load(state2,checkpoint_id=checkpoint)
        set_state_dict(restored,opt2,model_state_dict=state2['model'],optim_state_dict=state2['optimizer'])
        if control2.step!=2 or loader2.state_dict()['consumed_global_packs']!=control2._restored_cursor:raise ValueError('native control/data restore mismatch')
        if opt2.param_groups[0]['lr']!=expected_lr or control2.lr_schedulers.state_dict()['last_epoch']!=2:raise ValueError('actual optimizer LR/scheduler restore mismatch')
        actual_probe=(torch.rand(3),random.random(),np.random.rand(3))
        if not torch.equal(expected_probe[0],actual_probe[0]) or expected_probe[1]!=actual_probe[1] or not np.array_equal(expected_probe[2],actual_probe[2]):raise ValueError('rank RNG was not restored exactly')
        update(restored,opt2,loader2,control2)
        delta=max(float((a-b).detach().abs().max()) for a,b in zip(model.parameters(),restored.parameters()))
        if delta!=0:raise ValueError('native DCP resumed next optimizer update differs')
        receipts=[None]*world
        dist.all_gather_object(receipts,{'rank':rank,'serial_objective_max_parameter_delta':parity,
            'native_resume_next_update_max_parameter_delta':delta,'restored_step':2,'next_step':control2.step,
            'next_global_pack_cursor':loader2.state_dict()['consumed_global_packs'],'torch_python_numpy_rng_exact':True})
        for receipt in receipts:receipt['lr_scheduler_and_actual_optimizer_lr_restored']=True
        if rank==0:
            result={'status':'PASS_TWO_RANK_GLOO_DDP_SFT_AND_NATIVE_DCP_CPU_RESUME',
                'checked_at':datetime.now(timezone.utc).isoformat(),'runtime_identity':config.sft_identity,'ranks':receipts,
                'scope':'Two real CPU processes, actual SFTTitanModel/packed loader, unequal assistant masks, DDP global-token normalization, durable synchronous native DCP with AdamW/actual TorchTitan LR scheduler/control/data/per-rank RNG and exact next update. Not FSDP2/NCCL, GPU async save or SIGKILL qualification.'}
            (args.out/'qualification.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n');print(json.dumps(result),flush=True)
    finally:dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--contract',required=True,type=Path);p.add_argument('--out',required=True,type=Path);main(p.parse_args())

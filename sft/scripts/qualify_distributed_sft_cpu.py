#!/usr/bin/env python3
"""Two Gloo/DDP ranks: TT ChunkedLossWrapper normalization and native resume.

Run with torch.distributed.run --standalone --nproc_per_node=2. The harness
uses explicit control flow, not Trainer.train_step; it does not qualify FSDP2,
NCCL, GPU async DCP or SIGKILL recovery.
"""
import argparse
import copy
from datetime import datetime, timezone, timedelta
import hashlib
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
        qualifier_path=Path(__file__).resolve()
        qualifier_sha256=hashlib.sha256(qualifier_path.read_bytes()).hexdigest()
        def cpu_optimizer_config():
            optimizer_config=copy.deepcopy(config.optimizer)
            # Preserve the exact GuardedOptimizers parameter groups and AdamW
            # kwargs while selecting its CPU-supported native implementation.
            optimizer_config.implementation='for-loop'
            return optimizer_config
        def construct():
            model=config.model_spec.model.build()
            if sum(p.numel() for p in model.parameters())>5000000:raise ValueError('CPU parameter budget exceeded')
            optimizer=cpu_optimizer_config().build(model_parts=[model])
            scheduler=config.lr_scheduler.build(optimizers=optimizer,training_steps=config.training.steps)
            ddp=torch.nn.parallel.DistributedDataParallel(model)
            loss_wrapper=config.loss.build();loss_wrapper.set_lm_head(model.core.lm_head)
            model._skip_lm_head=True
            loader=config.dataloader.build(dp_world_size=2,dp_rank=rank,tokenizer=None,seq_len=config.training.seq_len,local_batch_size=1)
            control=object.__new__(SFTTrainer);control.config=config;control.dataloader=loader
            control.step=0;control.ntokens_seen=0;control._assistant_targets=0;control.lr_schedulers=scheduler
            return ddp,optimizer,loader,control,loss_wrapper
        model,optimizer,loader,control,loss_wrapper=construct()
        reference=copy.deepcopy(model.module);reference._skip_lm_head=False
        reference_opt=cpu_optimizer_config().build(model_parts=[reference])
        reference_scheduler=config.lr_scheduler.build(optimizers=reference_opt,training_steps=config.training.steps)
        def group_lrs(optimizer_container):
            return [[float(group['lr']) for group in optim.param_groups]
                for optim in optimizer_container.optimizers]
        def optimizer_contract(optimizer_container):
            return [{'parameter_count':len(group['params']),'lr':float(group['lr']),
                'betas':list(group['betas']),'eps':float(group['eps']),'weight_decay':float(group['weight_decay'])}
                for optim in optimizer_container.optimizers for group in optim.param_groups]
        if group_lrs(optimizer)!=group_lrs(reference_opt):raise ValueError('reference optimizer did not receive the same scheduled initial LR')
        optimizer_groups=optimizer_contract(optimizer)
        accumulation_steps=config.training.global_batch_size//(config.training.local_batch_size*world)
        if accumulation_steps<2:raise ValueError('native objective proof requires at least two microbatches per rank')
        target_fractions=(1.,.75,.5,.25)
        gradient_rtol=5e-4;gradient_atol=3e-6
        if world*accumulation_steps!=len(target_fractions):raise ValueError('native objective fixture expects 2 ranks x 2 microbatches')
        def update(model,optimizer,loader,control,loss_wrapper,compare=False):
            microbatches=[];local_counts=[];local_eos_counts=[];local_ignored_counts=[]
            for micro_idx in range(accumulation_steps):
                values,labels=next(iter(loader))
                labels=labels.clone()
                slot=rank*accumulation_steps+micro_idx
                valid_positions=torch.nonzero(labels.reshape(-1)!=-100,as_tuple=False).reshape(-1)
                keep_count=max(1,int(round(len(valid_positions)*target_fractions[slot])))
                if keep_count<len(valid_positions):
                    keep=torch.zeros(labels.numel(),dtype=torch.bool)
                    keep[valid_positions[:keep_count]]=True
                    labels.reshape(-1)[~keep]=-100
                local_counts.append(int((labels!=-100).sum()))
                local_eos_counts.append(int(((labels==0)&(labels!=-100)).sum()))
                local_ignored_counts.append(int((labels==-100).sum()))
                microbatches.append((values,labels))
            if not any(local_eos_counts):raise ValueError('EOS ID 0 was not retained as an assistant target in this rank group')
            count=torch.tensor(sum(local_counts),dtype=torch.int64);dist.all_reduce(count)
            if int(count)<=0:raise ValueError('empty distributed target group')
            gathered_batches=[None]*world
            if compare:dist.all_gather_object(gathered_batches,microbatches)
            optimizer.zero_grad(set_to_none=True);local_losses=[];used_group_lrs=group_lrs(optimizer)
            for values,labels in microbatches:
                values=dict(values);inputs=values.pop('input')
                # Match FSDP's non-divided gradient sum while retaining a real
                # DDP-wrapped model: accumulate local grads, then explicitly
                # SUM them once after all local microbatches.
                with model.no_sync():
                    hidden=model(inputs,**values)
                    loss,_=loss_wrapper(hidden,labels,count)
                    local_losses.append(float(loss.detach()))
                    loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None:dist.all_reduce(parameter.grad,op=dist.ReduceOp.SUM)
            train_preclip_gradients=None
            if compare:
                train_preclip_gradients={name:parameter.grad.detach().clone()
                    for name,parameter in model.module.named_parameters() if parameter.requires_grad}
                if any(parameter.grad is None for parameter in model.module.parameters() if parameter.requires_grad):
                    raise ValueError('training-side preclip gradient snapshot is incomplete')
            torch.nn.utils.clip_grad_norm_(model.parameters(),config.training.max_norm,error_if_nonfinite=True);optimizer.step()
            control.lr_schedulers.step()
            control.step+=1;control.ntokens_seen+=sum(labels.numel() for _,labels in microbatches)
            control._assistant_targets+=sum(local_counts)
            if loader.state_dict()['consumed_global_packs']!=control.step*config.training.global_batch_size:
                raise ValueError('accumulated native loader cursor differs from complete update geometry')
            delta=0.;objective_loss_delta=None;global_wrapper_loss=None;serial_loss_value=None
            gradient_delta=None;gradient_allclose=None;gradient_bad_names=[];half_scale_delta=None;half_scale_bad_names=[]
            if compare:
                serial_values={key:torch.cat([rank_batches[mi][0][key] for rank_batches in gathered_batches
                    for mi in range(accumulation_steps)],dim=0) for key in microbatches[0][0]}
                serial_labels=torch.cat([rank_batches[mi][1] for rank_batches in gathered_batches
                    for mi in range(accumulation_steps)],dim=0)
                reference_opt.zero_grad(set_to_none=True)
                serial_inputs=serial_values.pop('input');serial_logits=reference(serial_inputs,**serial_values)
                serial_nll=torch.nn.functional.cross_entropy(serial_logits.flatten(0,1),serial_labels.flatten(),
                    ignore_index=-100,reduction='sum')
                serial_loss=serial_nll/float(count);serial_loss_value=float(serial_loss.detach())
                serial_loss.backward()
                if any(parameter.grad is None for parameter in reference.parameters() if parameter.requires_grad):
                    raise ValueError('serial-reference preclip gradient snapshot is incomplete')
                reference_preclip_gradients={name:parameter.grad.detach()
                    for name,parameter in reference.named_parameters() if parameter.requires_grad}
                if set(train_preclip_gradients)!=set(reference_preclip_gradients):
                    raise ValueError('training and serial-reference gradient parameter rosters differ')
                gradient_deltas={name:float((train_preclip_gradients[name]-reference_preclip_gradients[name]).abs().max())
                    for name in train_preclip_gradients}
                gradient_delta=max(gradient_deltas.values())
                gradient_bad_names=[name for name in train_preclip_gradients
                    if not torch.allclose(train_preclip_gradients[name],reference_preclip_gradients[name],
                        rtol=gradient_rtol,atol=gradient_atol)]
                gradient_allclose=not gradient_bad_names
                half_scale_bad_names=[name for name in train_preclip_gradients
                    if not torch.allclose(.5*train_preclip_gradients[name],reference_preclip_gradients[name],
                        rtol=gradient_rtol,atol=gradient_atol)]
                half_scale_delta=max(float((.5*train_preclip_gradients[name]-reference_preclip_gradients[name]).abs().max())
                    for name in train_preclip_gradients)
                if not gradient_allclose:raise ValueError('unclipped distributed gradients differ from serial global CE')
                if not half_scale_bad_names:raise ValueError('half-scale sensitivity probe failed to detect a scaled-gradient mismatch')
                torch.nn.utils.clip_grad_norm_(reference.parameters(),config.training.max_norm,error_if_nonfinite=True);reference_opt.step()
                delta=max(float((a-b).detach().abs().max()) for a,b in zip(model.module.parameters(),reference.parameters()))
                rank_losses=[None]*world;dist.all_gather_object(rank_losses,local_losses)
                global_wrapper_loss=sum(sum(values) for values in rank_losses)
                objective_loss_delta=abs(global_wrapper_loss-serial_loss_value)
                if group_lrs(reference_opt)!=used_group_lrs:
                    raise ValueError('reference optimizer initial scheduled LR differs from SFT optimizer')
                if delta>1e-6 or objective_loss_delta>1e-6:
                    raise ValueError('TorchTitan chunked distributed objective differs from serial global CE/AdamW update')
            local_summary={'target_counts':local_counts,'eos_target_counts':local_eos_counts,
                'ignored_positions':local_ignored_counts}
            rank_summaries=[None]*world;dist.all_gather_object(rank_summaries,local_summary)
            all_target_counts=[value for summary in rank_summaries for value in summary['target_counts']]
            rank_totals=[sum(summary['target_counts']) for summary in rank_summaries]
            if (len(set(all_target_counts))<world*accumulation_steps or rank_totals[0]==rank_totals[1]
                    or any(summary['target_counts'][0]==summary['target_counts'][1] for summary in rank_summaries)):
                raise ValueError('fixture failed to produce unequal target counts by rank and microbatch')
            return {'delta':delta,'objective_loss_delta':objective_loss_delta,'global_wrapper_loss':global_wrapper_loss,
                'serial_loss':serial_loss_value,'global_targets':int(count),'rank_summaries':rank_summaries,
                'preclip_gradient_max_abs_delta':gradient_delta,'preclip_gradient_allclose':gradient_allclose,
                'preclip_gradient_mismatch_names':gradient_bad_names,'half_scale_probe_max_abs_delta':half_scale_delta,
                'half_scale_probe_mismatch_names':half_scale_bad_names,'half_scale_probe_detected':bool(half_scale_bad_names),
                'gradient_rtol':gradient_rtol,'gradient_atol':gradient_atol,
                'accumulation_steps':accumulation_steps,'used_group_lrs':used_group_lrs}
        parity=update(model,optimizer,loader,control,loss_wrapper,compare=True);update(model,optimizer,loader,control,loss_wrapper)
        checkpoint=args.out/'checkpoint'
        mstate,ostate=get_state_dict(model,optimizer.optimizers)
        state={'model':mstate,'optimizer':ostate,'trainer':control,'dataloader':loader,'lr_scheduler':control.lr_schedulers}
        dcp.save(state,checkpoint_id=checkpoint,storage_writer=DurableFileSystemWriter(checkpoint))
        expected_lr=group_lrs(optimizer)
        expected_probe=(torch.rand(3),random.random(),np.random.rand(3))
        update(model,optimizer,loader,control,loss_wrapper)
        restored,opt2,loader2,control2,loss_wrapper2=construct();m2,o2=get_state_dict(restored,opt2.optimizers)
        state2={'model':m2,'optimizer':o2,'trainer':control2,'dataloader':loader2,'lr_scheduler':control2.lr_schedulers}
        dcp.load(state2,checkpoint_id=checkpoint)
        set_state_dict(restored,opt2.optimizers,model_state_dict=state2['model'],optim_state_dict=state2['optimizer'])
        if control2.step!=2 or loader2.state_dict()['consumed_global_packs']!=control2._restored_cursor:raise ValueError('native control/data restore mismatch')
        if group_lrs(opt2)!=expected_lr or control2.lr_schedulers.state_dict()['last_epoch']!=2:raise ValueError('actual optimizer LR/scheduler restore mismatch')
        actual_probe=(torch.rand(3),random.random(),np.random.rand(3))
        if not torch.equal(expected_probe[0],actual_probe[0]) or expected_probe[1]!=actual_probe[1] or not np.array_equal(expected_probe[2],actual_probe[2]):raise ValueError('rank RNG was not restored exactly')
        update(restored,opt2,loader2,control2,loss_wrapper2)
        delta=max(float((a-b).detach().abs().max()) for a,b in zip(model.parameters(),restored.parameters()))
        if delta!=0:raise ValueError('native DCP resumed next optimizer update differs')
        receipts=[None]*world
        dist.all_gather_object(receipts,{'rank':rank,'serial_objective_max_parameter_delta':parity['delta'],
            'chunked_wrapper_vs_serial_global_loss_abs_delta':parity['objective_loss_delta'],
            'chunked_wrapper_global_objective_loss':parity['global_wrapper_loss'],
            'serial_global_objective_loss':parity['serial_loss'],'global_assistant_target_count':parity['global_targets'],
            'preclip_gradient_max_abs_delta':parity['preclip_gradient_max_abs_delta'],
            'preclip_gradient_allclose':parity['preclip_gradient_allclose'],
            'preclip_gradient_mismatch_names':parity['preclip_gradient_mismatch_names'],
            'half_scale_probe_max_abs_delta':parity['half_scale_probe_max_abs_delta'],
            'half_scale_probe_mismatch_names':parity['half_scale_probe_mismatch_names'],
            'half_scale_probe_detected':parity['half_scale_probe_detected'],
            'gradient_rtol':parity['gradient_rtol'],'gradient_atol':parity['gradient_atol'],
            'rank_microbatch_target_counts':[r['target_counts'] for r in parity['rank_summaries']],
            'rank_microbatch_eos_target_counts':[r['eos_target_counts'] for r in parity['rank_summaries']],
            'rank_microbatch_ignored_positions':[r['ignored_positions'] for r in parity['rank_summaries']],
            'gradient_accumulation_microbatches_per_rank':parity['accumulation_steps'],'first_update_optimizer_group_lrs':parity['used_group_lrs'],
            'qualifier_source_sha256':qualifier_sha256,
            'native_resume_next_update_max_parameter_delta':delta,'restored_step':2,'next_step':control2.step,
            'next_global_pack_cursor':loader2.state_dict()['consumed_global_packs'],'torch_python_numpy_rng_exact':True})
        for receipt in receipts:receipt['lr_scheduler_and_actual_optimizer_lr_restored']=True
        if rank==0:
            result={'status':'PASS_TWO_RANK_GLOO_DDP_SFT_AND_NATIVE_DCP_CPU_RESUME',
                'checked_at':datetime.now(timezone.utc).isoformat(),'runtime_identity':config.sft_identity,'ranks':receipts,
                'qualifier_source':str(qualifier_path),'qualifier_source_sha256':qualifier_sha256,
                'optimizer_implementation':'for-loop CPU compatibility; config AdamW param-group contract retained',
                'optimizer_groups':optimizer_groups,'clip_grad_max_norm':config.training.max_norm,
                'scope':'Two real CPU processes, actual SFTTitanModel/packed loader and TorchTitan ChunkedLossWrapper, 2 local microbatches per rank, unequal assistant-target counts by rank and microbatch, one all-reduced global denominator, DDP no_sync local accumulation plus explicit SUM all-reduce (to model gradient_divide_factor=1), serial concatenated global CE/AdamW update comparison, durable synchronous native DCP with LR/control/data/per-rank RNG and exact next update. Harness does not invoke TorchTitan Trainer.train_step and does not qualify FSDP2/NCCL, GPU async save or SIGKILL recovery.'}
            (args.out/'qualification.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n');print(json.dumps(result),flush=True)
    finally:dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--contract',required=True,type=Path);p.add_argument('--out',required=True,type=Path);main(p.parse_args())

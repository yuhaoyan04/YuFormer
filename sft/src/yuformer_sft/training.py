"""Reference packed SFT semantics, token normalization and exact CPU resume.

These primitives are deliberately separate from the live pretrain closure.
Full-size GPU/TorchTitan integration requires its own qualification.
"""
import hashlib
import json
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F


def batch_from_pack(pack, device='cpu'):
    tokens, targets, boundaries = pack['tokens'],pack['targets'],pack['cu_seqlens']
    if (len(tokens)!=len(targets) or len(tokens)<2 or boundaries[0]!=0 or boundaries[-1]!=len(tokens)
            or any(a>=b for a,b in zip(boundaries,boundaries[1:]))):
        raise ValueError('invalid packed SFT geometry')
    n=len(tokens)-1
    segments=torch.empty(len(tokens),dtype=torch.long,device=device)
    positions=torch.empty_like(segments)
    for i,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
        segments[a:b]=i;positions[a:b]=torch.arange(b-a,device=device)
    # Exactly one causal shift. The final token of a conversation must never
    # predict the first token of the next one, even if an input pack is corrupt.
    labels=torch.tensor(targets[1:],dtype=torch.long,device=device).unsqueeze(0)
    cross=segments[:-1]!=segments[1:]
    labels[0,cross]=-100
    ids=torch.tensor(tokens[:-1],dtype=torch.long,device=device).unsqueeze(0)
    indices=torch.arange(n,device=device)
    mask=(segments[:n,None]==segments[None,:n]) & (indices[:,None]>=indices[None,:])
    return ids,labels,mask[None,None],positions[:n].unsqueeze(0)


def token_normalized_update(model, optimizer, packs, *, device='cpu', clip=1.0):
    if not packs or clip<=0:raise ValueError('nonempty accumulation group and positive clip required')
    batches=[batch_from_pack(pack,device) for pack in packs]
    total=sum(int((labels!=-100).sum()) for _,labels,_,_ in batches)
    count=torch.tensor(total,dtype=torch.int64,device=device)
    world=dist.get_world_size() if dist.is_initialized() else 1
    if world>1 and not isinstance(model,torch.nn.parallel.DistributedDataParallel):
        raise ValueError('distributed reference updates require an actual DDP wrapper')
    if world>1:dist.all_reduce(count)
    if int(count)<=0:raise ValueError('no global assistant targets')
    optimizer.zero_grad(set_to_none=True)
    nll_total=0.0
    for inputs,labels,mask,positions in batches:
        logits=model(inputs,attention_mask=mask,position_ids=positions)
        summed=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),labels.reshape(-1),
                              ignore_index=-100,reduction='sum')
        if not torch.isfinite(summed):raise ValueError('nonfinite SFT NLL')
        # DDP averages gradients; compensate to obtain a global token sum.
        (summed*(world/float(count))).backward()
        nll_total+=float(summed.detach())
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
    optimizer.step()
    return {'local_nll_sum':nll_total,'global_assistant_targets':int(count),
            'preclip_grad_norm':float(norm)}


def save_reference_checkpoint(path, model, optimizer, *, step, cursor, identity):
    if dist.is_initialized() and dist.get_world_size()>1:
        raise ValueError('reference checkpoint is single-process; distributed native save must be qualified separately')
    if any(p.device.type!='cpu' for p in model.parameters()):
        raise ValueError('reference checkpoint qualifies CPU RNG only; use qualified native GPU checkpointing')
    path=Path(path)
    if path.exists():raise ValueError('immutable checkpoint already exists')
    value={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'cursor':cursor,
        'identity':identity,'torch_rng':torch.get_rng_state(),'python_rng':random.getstate()}
    temp=path.with_name(path.name+'.tmp')
    with temp.open('xb') as handle:
        torch.save(value,handle);handle.flush();os.fsync(handle.fileno())
    os.replace(temp,path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore_reference_checkpoint(path,model,optimizer,*,identity):
    # Only locally generated, identity-bound reference artifacts are accepted;
    # never deserialize arbitrary downloaded checkpoints with weights_only=False.
    value=torch.load(path,map_location='cpu',weights_only=False)
    if value['identity']!=identity:raise ValueError('checkpoint model/data/order identity mismatch')
    model.load_state_dict(value['model'],strict=True);optimizer.load_state_dict(value['optimizer'])
    torch.set_rng_state(value['torch_rng']);random.setstate(value['python_rng'])
    return value['step'],value['cursor']

"""CPU reference for concurrent native rollout, online GRPO and weight ACKs.

This is a real forward/backward loop and concurrency protocol, not a qualified
GPU inference service. Dense teacher forcing and checkpoint durability remain
separate production gates.
"""
import asyncio
import copy
import hashlib
import math
import time

import torch

from .cached_policy import CachedYuFormerPolicy
from .objectives import clipped_policy_loss, grouped_advantages
from .policy_queue import Rollout, VersionedGroupQueue


def weight_digest(model):
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        tensor=value.detach().cpu().contiguous()
        digest.update(repr((name,str(tensor.dtype),tuple(tensor.shape))).encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def response_logprobs(model,prompt_ids,responses):
    if not prompt_ids or not responses or any(not r for r in responses):raise ValueError('empty prompt/response')
    device=next(model.parameters()).device;prefix=len(prompt_ids);width=max(map(len,responses))
    if prefix+width>model.config.max_seq_len:raise ValueError('teacher-forced context budget exceeded')
    tokens=torch.zeros((len(responses),prefix+width),dtype=torch.int64,device=device)
    keep=torch.zeros_like(tokens,dtype=torch.bool);mask=torch.zeros((len(responses),width),dtype=torch.bool,device=device)
    targets=torch.zeros((len(responses),width),dtype=torch.int64,device=device)
    for i,response in enumerate(responses):
        n=len(response);tokens[i,:prefix]=torch.tensor(prompt_ids,device=device)
        tokens[i,prefix:prefix+n]=torch.tensor(response,device=device);keep[i,:prefix+n]=True
        mask[i,:n]=True;targets[i,:n]=torch.tensor(response,device=device)
    logits=model(tokens[:,:-1],attention_mask=keep[:,:-1])[:,prefix-1:prefix+width-1]
    logp=logits.log_softmax(-1).gather(-1,targets[:,:,None]).squeeze(-1)
    return logp,mask


async def settled_thread(function,*args):
    """Cancellation must not release a model lock while its thread still runs."""
    task=asyncio.create_task(asyncio.to_thread(function,*args))
    try:return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


class NativeRolloutWorker:
    def __init__(self,name,model,*,seed,group_size,max_new_tokens,eos_token_id):
        self.name=name;self.model=copy.deepcopy(model).eval();self.lock=asyncio.Lock()
        self.generator=torch.Generator(device='cpu').manual_seed(seed);self.version=-1;self.sha=None
        self.group_size=group_size;self.max_new_tokens=max_new_tokens;self.eos=eos_token_id;self.cursor=0

    async def install(self,version,sha,state):
        async with self.lock:
            def load():
                self.model.load_state_dict(state,strict=True)
                if weight_digest(self.model)!=sha:raise ValueError('worker did not load exact actor weights')
            await settled_thread(load)
            self.version=version;self.sha=sha
            return version,sha

    async def generate(self,prompt,reward_function):
        async with self.lock:
            version,sha,cursor=self.version,self.sha,self.cursor
            if version<0:raise ValueError('worker has no acknowledged policy')
            self.cursor+=1
            def sample():
                policy=CachedYuFormerPolicy(self.model,policy_version=version)
                ids=torch.tensor(prompt['input_ids'],dtype=torch.long)[None].expand(self.group_size,-1).contiguous()
                responses=policy.generate(ids,max_new_tokens=self.max_new_tokens,eos_token_id=self.eos,generator=self.generator)
                result=[]
                for i,response in enumerate(responses):
                    reward=reward_function(prompt,response['response_ids'],response['terminated'])
                    if reward is None or not math.isfinite(reward):raise ValueError('reward infrastructure/verification failure; do not train')
                    result.append(Rollout(prompt['id'],f'{self.name}:{cursor}:{i}',version,sha,
                        response['response_ids'],response['behavior_logprobs'],float(reward),response['terminated']))
                return result
            return await settled_thread(sample)


class AsyncReferenceGRPO:
    def __init__(self,model,optimizer,prompts,reward_function,*,group_size=8,workers=2,
                 capacity_groups=4,max_new_tokens=4,eos_token_id=0,seed=17,kl_beta=.001,groups_per_update=2):
        if any(p.device.type!='cpu' for p in model.parameters()):raise ValueError('reference online trainer qualifies CPU only; GPU adapter/throughput not qualified')
        geometry=(group_size,workers,capacity_groups,max_new_tokens,groups_per_update)
        if any(type(value) is not int or value<1 for value in geometry):raise ValueError('rollout geometry must contain positive integers')
        if workers<1 or not prompts or len({p['id'] for p in prompts})!=len(prompts):raise ValueError('invalid prompt/worker roster')
        if group_size<2 or max_new_tokens<1 or groups_per_update<1:raise ValueError('invalid rollout group geometry')
        self.model=model;self.optimizer=optimizer;self.reference=copy.deepcopy(model).eval().requires_grad_(False)
        self.prompts=prompts;self.by_id={p['id']:p for p in prompts};self.reward_function=reward_function
        self.workers=[NativeRolloutWorker(f'worker{i}',model,seed=seed+i,group_size=group_size,
            max_new_tokens=max_new_tokens,eos_token_id=eos_token_id) for i in range(workers)]
        self.queue=VersionedGroupQueue(group_size=group_size,capacity_groups=capacity_groups,
            workers=[w.name for w in self.workers],max_policy_lag=0,max_response_tokens=max_new_tokens,
            max_outstanding_tokens=group_size*max_new_tokens*groups_per_update)
        self.ready=asyncio.Event();self.version=-1;self.trace=[];self.kl_beta=kl_beta;self._ran=False
        self.groups_per_update=groups_per_update;self.credits=0;self.credit_condition=asyncio.Condition()

    async def publish(self,*,generation_budget=None):
        self.ready.clear()
        version=self.version+1;sha=weight_digest(self.model)
        state={k:v.detach().clone() for k,v in self.model.state_dict().items()}
        acknowledgements=await asyncio.gather(*(w.install(version,sha,state) for w in self.workers),return_exceptions=True)
        errors=[value for value in acknowledgements if isinstance(value,BaseException)]
        if errors:raise RuntimeError('worker policy installation failed before activation') from errors[0]
        self.queue.activate(version,sha,dict(zip((w.name for w in self.workers),acknowledgements)))
        self.version=version
        async with self.credit_condition:
            self.credits=self.groups_per_update if generation_budget is None else generation_budget
            self.ready.set();self.credit_condition.notify_all()

    async def producer(self,index):
        worker=self.workers[index];cursor=index
        while True:
            async with self.credit_condition:
                await self.credit_condition.wait_for(lambda:self.ready.is_set() and self.credits>0)
                self.credits-=1
            prompt=self.prompts[cursor%len(self.prompts)];cursor+=len(self.workers)
            group=await worker.generate(prompt,self.reward_function)
            await self.ready.wait()
            await self.queue.put(group)

    def update(self,groups):
        total_tokens=sum(len(r.response_ids) for group in groups for r in group)
        self.optimizer.zero_grad(set_to_none=True);delta=0.;loss_value=0.;metrics={'mean_importance_ratio':0.,'kl_estimate':0.};reward_sum=0.
        for group in groups:
            rewards=torch.tensor([r.reward for r in group]);advantage,eligible=grouped_advantages(rewards,group_size=len(group))
            if not bool(eligible.all()):raise ValueError('zero-variance group entered the optimizer batch')
            prompt=self.by_id[group[0].prompt_id];responses=[r.response_ids for r in group]
            current,mask=response_logprobs(self.model,prompt['input_ids'],responses)
            old=torch.zeros_like(current)
            for i,r in enumerate(group):old[i,:len(r.behavior_logprobs)]=torch.tensor(r.behavior_logprobs)
            delta=max(delta,float((current.detach()[mask]-old[mask]).abs().max()))
            if delta>2e-5:raise ValueError('fresh actor/rollout logprob mismatch; refuse an off-policy update')
            with torch.no_grad():reference,_=response_logprobs(self.reference,prompt['input_ids'],responses)
            loss,part=clipped_policy_loss(current,old,advantage,mask,clip_low=.2,clip_high=.28,
                reference_logp=reference,kl_beta=self.kl_beta,reduction='token_mean')
            fraction=int(mask.sum())/total_tokens;(loss*fraction).backward();loss_value+=float(loss.detach())*fraction
            for name in metrics:metrics[name]+=part[name]*fraction
            reward_sum+=float(rewards.mean())
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
        self.optimizer.step()
        return {'status':'OPTIMIZER_UPDATED','reward':reward_sum/len(groups),'loss':loss_value,
            'fresh_behavior_logprob_max_delta':delta,'preclip_gradient_norm':float(norm),
            'response_tokens':total_tokens,'prompt_ids':[group[0].prompt_id for group in groups],
            'groups':len(groups),**metrics}

    async def run(self,updates,*,max_zero_variance_groups=64):
        if self._ran or updates<1 or max_zero_variance_groups<1:raise ValueError('one immutable run and positive budget required')
        self._ran=True;await self.publish();producers=[asyncio.create_task(self.producer(i)) for i in range(len(self.workers))]
        updated=0;zero=0;start=time.perf_counter();collected=[];delivery=None
        try:
            while updated<updates:
                delivery=asyncio.create_task(self.queue.get())
                # A failed verifier/worker must wake the learner even when no
                # complete group can ever arrive. Never wait forever on get().
                done,_=await asyncio.wait([delivery,*producers],return_when=asyncio.FIRST_COMPLETED)
                failures=[task for task in producers if task in done]
                if failures:
                    if delivery.done() and not delivery.cancelled():
                        delivered=delivery.result();self.queue.acknowledge(delivered)
                    delivery.cancel();await asyncio.gather(delivery,return_exceptions=True)
                    delivery=None
                    await failures[0]
                    raise RuntimeError('rollout producer stopped unexpectedly')
                group=delivery.result()
                delivery=None
                rewards=torch.tensor([r.reward for r in group]);_,eligible=grouped_advantages(rewards,group_size=len(group))
                if not bool(eligible.any()):
                    self.queue.acknowledge(group)
                    self.trace.append({'status':'ZERO_VARIANCE_NO_OPTIMIZER_STEP','policy_version':self.version,'reward':float(rewards.mean())})
                    zero+=1
                    if zero>=max_zero_variance_groups:raise RuntimeError('zero-variance resampling budget exhausted')
                    async with self.credit_condition:self.credits+=1;self.credit_condition.notify_all()
                    continue
                collected.append(group)
                if len(collected)<self.groups_per_update:continue
                self.queue.begin_batch_update(collected)
                metrics=await settled_thread(self.update,collected)
                self.queue.finish_batch_update(collected);collected=[]
                metrics.update(policy_version=self.version,optimizer_update=updated);self.trace.append(metrics)
                zero=0;updated+=1;await self.publish(generation_budget=self.groups_per_update if updated<updates else 0)
        finally:
            if delivery is not None:
                if delivery.done() and not delivery.cancelled():
                    delivered=delivery.result()
                    if self.queue.updating_group is None:self.queue.acknowledge(delivered)
                delivery.cancel();await asyncio.gather(delivery,return_exceptions=True)
            for task in producers:task.cancel()
            await asyncio.gather(*producers,return_exceptions=True)
            if self.queue.updating_group is None:
                for group in collected:self.queue.acknowledge(group)
            if self.queue.updating_group is None:self.queue.discard_pending()
        return {'status':'PASS_CPU_ONLINE_GRPO_PROTOCOL','optimizer_updates':updated,'policy_version':self.version,
            'all_worker_versions':[w.version for w in self.workers],'weight_sha256':self.queue.weight_sha,
            'groups_per_update':self.groups_per_update,
            'discarded_stale_groups':self.queue.discarded_stale,'elapsed_seconds':time.perf_counter()-start,
            'trace':self.trace,'scope':'Native CPU cached full-distribution autoregressive groups and actual GRPO updates; not GPU efficiency, durable distributed recovery or downstream capability.'}

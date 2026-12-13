"""CPU reference for concurrent native rollout, online GRPO and weight ACKs.

This is a real forward/backward loop and concurrency protocol, not a qualified
GPU inference service. Dense teacher forcing and checkpoint durability remain
separate production gates.
"""
import asyncio
import copy
import contextvars
import hashlib
import json
import math
import marshal
from pathlib import Path
import threading
import time
from types import CodeType,FunctionType,MappingProxyType

import torch

from .cached_policy import CachedYuFormerPolicy
from .durable_rollouts import (
    DCP_ADMISSION_WAIT_STATES, RolloutAdmissionFenced, StaleLease, canonical,
)
from .objectives import clipped_policy_loss, grouped_advantages
from .policy_queue import Rollout, VersionedGroupQueue
from .tensor_cached_sampler import (
    PolicyHead, SAMPLER_CONTRACT_SHA256, SamplerCancelled, SamplerLimits, TensorCachedSampler,
    WorkerBinding, model_config_sha256,
)


def runtime_source_identity():
    root=Path(__file__).resolve().parents[3]
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in [root/'model/src',root/'rl/src'] for p in sorted(directory.rglob('*.py'))}


def reward_callable_identity(function):
    if not isinstance(function,FunctionType):return None
    code=getattr(function,'__code__',None)
    if code is None:return None
    def normalized(value):
        return value.replace(co_filename='<reward-callable>',co_consts=tuple(normalized(c) if isinstance(c,CodeType) else c for c in value.co_consts))
    source=Path(code.co_filename)
    value={'code_sha256':hashlib.sha256(marshal.dumps(normalized(code))).hexdigest(),
        'source_file_sha256':hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None,
        'defaults':function.__defaults__,'keyword_defaults':function.__kwdefaults__,
        'closure':[cell.cell_contents for cell in function.__closure__ or ()],
        'referenced_globals':{name:function.__globals__[name] for name in code.co_names if name in function.__globals__}}
    try:body=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    except (TypeError,ValueError):return None
    return hashlib.sha256(body).hexdigest()


def immutable_json(value):
    if isinstance(value,dict):return MappingProxyType({k:immutable_json(v) for k,v in value.items()})
    if isinstance(value,list):return tuple(immutable_json(v) for v in value)
    return value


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
    """Drain executor work before propagating caller cancellation.

    The executor Future is shielded again after every cancellation. Unlike a
    Task wrapping ``to_thread``, it cannot be cancelled by a repeated caller
    cancellation while the underlying function still owns model state. The
    copied Context preserves ``asyncio.to_thread`` context-variable behavior.
    If both caller cancellation and worker failure occur, the worker failure
    wins; a normal worker result is followed by the caller cancellation.
    """
    loop=asyncio.get_running_loop()
    context=contextvars.copy_context()
    work=loop.run_in_executor(None,context.run,function,*args)
    caller_cancel=None
    while not work.done():
        try:
            await asyncio.shield(work)
        except asyncio.CancelledError as exc:
            if caller_cancel is None:
                caller_cancel=exc
    result=work.result()
    if caller_cancel is not None:
        raise caller_cancel
    return result


class VerifierInfrastructureUnavailable(RuntimeError):
    """Explicit unavailable verifier outcome; never a numeric reward."""


class NativeRolloutWorker:
    def __init__(self,name,model,*,seed,group_size,max_new_tokens,eos_token_id,
            worker_incarnation=None):
        self.name=name;self.model=copy.deepcopy(model).eval();self.lock=asyncio.Lock()
        self.generator=torch.Generator(device='cpu').manual_seed(seed);self.version=-1;self.sha=None
        self.group_size=group_size;self.max_new_tokens=max_new_tokens;self.eos=eos_token_id;self.cursor=0
        self.generated_tokens=0;self.terminated_responses=0
        self.worker_incarnation=worker_incarnation
        self.journal_sampler=None;self.journal_binding=None;self.journal_head=None
        self.journal_dcp_transaction_id=None
        self.journal_dcp_generation_id=None
        self.journal_dcp_manifest_sha256=None
        self._journal_install_terminal=False
        self._journal_install_in_progress=False

    async def install(self,version,sha,state):
        if self._journal_install_terminal or self._journal_install_in_progress or self.journal_dcp_generation_id:
            raise RuntimeError('legacy whole-state install is forbidden for a schema-v4 DCP worker')
        async with self.lock:
            if self.journal_sampler is not None:
                raise ValueError('legacy (version, weight SHA) install is forbidden after sampler-journal binding')
            def load():
                self.model.load_state_dict(state,strict=True)
                if weight_digest(self.model)!=sha:raise ValueError('worker did not load exact actor weights')
            await settled_thread(load)
            self.version=version;self.sha=sha
            return version,sha

    async def install_for_journal(self,journal,*,state,sampler_limits:SamplerLimits):
        """Install and ACK one exact structured schema-v2/v3 journal head.

        The caller must register this worker incarnation/sync epoch with the
        coordinator before installation. This still accepts a complete local
        state mapping; sharded DCP transport is a separate unqualified gate.
        """
        if getattr(journal,'schema_version',None) not in (2, 3):
            raise ValueError('sampler worker refuses legacy journal schema/ACK mode; schema-v4 requires manifest-bound DCP install')
        if self._journal_install_terminal or self._journal_install_in_progress or self.journal_dcp_generation_id:
            raise RuntimeError('legacy journal install is forbidden for a schema-v4 DCP worker')
        if not self.worker_incarnation:
            raise ValueError('journal sampler worker requires an explicit process incarnation')
        async with self.lock:
            registered=journal.worker_binding(self.name)
            if registered['incarnation']!=self.worker_incarnation:
                raise ValueError('worker process incarnation differs from journal registration')
            if (self.group_size!=journal.limits.group_size
                    or self.eos!=journal.limits.eos_token_id
                    or self.max_new_tokens<journal.limits.max_response_tokens
                    or sampler_limits.max_group_size<journal.limits.group_size
                    or sampler_limits.max_new_tokens<journal.limits.max_response_tokens):
                raise ValueError('worker/sampler limits differ from immutable journal contract')
            sync_epoch=registered['sync_epoch']
            fields=journal.sampler_policy_head()
            if fields['sampler_contract_sha256']!=SAMPLER_CONTRACT_SHA256:
                raise ValueError('journal sampler contract differs from the installed sampler source')
            head=PolicyHead(
                run_id=fields['run_id'],
                trainer_incarnation=fields['trainer_incarnation'],
                journal_epoch=fields['journal_epoch'],
                policy_revision=fields['policy_revision'],
                actor_weight_sha256=fields['actor_weight_sha256'],
                model_config_sha256=fields['model_config_sha256'],
                sampler_contract_sha256=fields['sampler_contract_sha256'],
            )
            if head.digest!=fields['policy_head_sha256']:
                raise ValueError('sampler and journal canonical head digests disagree')
            if model_config_sha256(self.model)!=head.model_config_sha256:
                raise ValueError('worker model config differs from journal head')
            if (self.journal_binding is not None
                    and self.journal_binding.worker_incarnation!=self.worker_incarnation):
                raise ValueError('worker incarnation replacement requires a new worker process object')
            def load_and_hash():
                self.model.load_state_dict(state,strict=True)
                return weight_digest(self.model)
            observed=await settled_thread(load_and_hash)
            if observed!=head.actor_weight_sha256:
                raise ValueError('installed worker state differs from exact journal actor SHA')
            if self.journal_sampler is None:
                if sync_epoch<1:
                    raise ValueError('first sampler install sync epoch must be positive')
                initial=WorkerBinding(self.name,self.worker_incarnation,sync_epoch-1)
                sampler=TensorCachedSampler(self.model,binding=initial,limits=sampler_limits)
            else:
                sampler=self.journal_sampler
            binding=WorkerBinding(self.name,self.worker_incarnation,sync_epoch)
            ack=sampler.activate_after_install(
                head,worker_binding=binding,observed_weight_sha256=observed)
            self.journal_sampler=sampler;self.journal_binding=binding;self.journal_head=head
            self.version=head.policy_revision;self.sha=observed
            return {
                'worker_id':binding.worker_id,
                'worker_incarnation':binding.worker_incarnation,
                'sync_epoch':binding.sync_epoch,
                'policy_head_sha256':ack.policy_head_sha256,
                'observed_weight_sha256':ack.observed_weight_sha256,
                'sampler_contract_sha256':head.sampler_contract_sha256,
            }

    def _sample_journal_lease(self,journal,lease,prompt_resolver,reward_function,*,cancel_event=None):
        spec=lease['spec'];head=self.journal_head;sampler=self.journal_sampler
        if head is None or sampler is None or self.journal_binding is None:
            raise ValueError('worker has no structured journal sampler ACK')
        prompt_tokens=prompt_resolver(spec['prompt_id'])
        if (not isinstance(prompt_tokens,(tuple,list)) or not prompt_tokens
                or any(type(token) is not int for token in prompt_tokens)):
            raise ValueError('prompt resolver must return immutable integer token IDs')
        prompt_sha=hashlib.sha256(canonical(list(prompt_tokens))).hexdigest()
        if prompt_sha!=spec['prompt_token_sha256']:
            raise ValueError('resolved prompt token content differs from leased task digest')
        if (spec['policy_head_sha256']!=head.digest
                or spec['policy_version']!=head.policy_revision
                or spec['weight_sha256']!=head.actor_weight_sha256
                or spec['journal_epoch']!=head.journal_epoch
                or spec['sampler_contract_sha256']!=head.sampler_contract_sha256
                or (journal.schema_version >= 3 and spec.get('dispatch_contract_sha256')
                    != journal.config.get('dispatch_contract_sha256'))
                or spec['group_size']!=self.group_size
                or spec['max_new_tokens']>self.max_new_tokens
                or spec['action_token_budget']!=spec['group_size']*spec['max_new_tokens']):
            raise ValueError('leased task differs from acknowledged head or worker budget')
        group=sampler.generate_group(
            task_id=spec['task_id'],prompt_id=spec['prompt_id'],sampling_seed=spec['seed'],
            prompt_ids=torch.tensor(prompt_tokens,dtype=torch.int64),
            group_size=spec['group_size'],max_new_tokens=spec['max_new_tokens'],
            eos_token_id=self.eos,expected_head_sha256=head.digest,cancel_event=cancel_event)
        rollouts=[];terminated=[];truncated=[];action_counts=[]
        for member in group.members:
            if cancel_event is not None and cancel_event.is_set():
                raise SamplerCancelled('sampler lease was lost before verifier scoring')
            if (member.action_mask!=(True,)*len(member.response_ids)
                    or len(member.behavior_logprobs)!=len(member.response_ids)):
                raise ValueError('sampler produced a non-action token or behavior-LP length mismatch')
            if member.terminated!=(bool(member.response_ids and member.response_ids[-1]==self.eos)):
                raise ValueError('sampler terminal flag does not match generated EOS')
            if member.truncated!=(not member.terminated and len(member.response_ids)==spec['max_new_tokens']):
                raise ValueError('sampler truncation flag does not match fixed output cap')
            reward=reward_function(spec,member.response_ids,member.terminated)
            if cancel_event is not None and cancel_event.is_set():
                raise SamplerCancelled('sampler lease was lost during verifier scoring')
            if reward is None:
                raise VerifierInfrastructureUnavailable('verifier returned unavailable')
            if isinstance(reward,bool) or not isinstance(reward,(int,float)) or not math.isfinite(reward):
                raise ValueError('verifier returned invalid reward value')
            rollouts.append(Rollout(
                prompt_id=spec['prompt_id'],rollout_id=f'{spec["task_id"]}:{member.member_index}',
                policy_version=head.policy_revision,weight_sha256=head.actor_weight_sha256,
                response_ids=member.response_ids,behavior_logprobs=member.behavior_logprobs,
                reward=float(reward),terminated=member.terminated))
            terminated.append(member.terminated);truncated.append(member.truncated)
            action_counts.append(len(member.response_ids))
        semantic_state={
            'schema_version':2,'task_id':spec['task_id'],
            'prompt_token_sha256':prompt_sha,'sampling_seed':spec['seed'],
            'group_size':spec['group_size'],'max_new_tokens':spec['max_new_tokens'],
            'journal_epoch':head.journal_epoch,'policy_head_sha256':head.digest,
            'policy_version':head.policy_revision,'weight_sha256':head.actor_weight_sha256,
            'sampler_contract_sha256':head.sampler_contract_sha256,
            'model_config_sha256':head.model_config_sha256,
            'reward_contract_sha256':journal.config['reward_contract_sha256'],
            'trainer_incarnation':head.trainer_incarnation,
            'member_action_counts':action_counts,'member_terminated':terminated,
            'member_truncated':truncated,
        }
        return rollouts,semantic_state

    async def _sample_with_lease_renewal(self,journal,lease,*,prompt_resolver,
            reward_function,lease_seconds):
        cancel_event=threading.Event()
        def sample():
            return self._sample_journal_lease(journal,lease,prompt_resolver,reward_function,
                cancel_event=cancel_event)
        task=asyncio.create_task(settled_thread(sample))
        interval=max(0.1,min(lease_seconds/3,15.0))
        try:
            while not task.done():
                done,_=await asyncio.wait((task,),timeout=interval)
                if done:
                    break
                # Production uses the journal's real monotonic clock. The worker
                # entrypoint has no caller-supplied now_ns escape hatch.
                journal.renew_lease(lease,lease_seconds=lease_seconds)
            return await task
        except BaseException:
            # Lost/failed renewal fences delivery immediately and asks the
            # sampler to stop at its next safe decode boundary. The settled
            # thread is joined before returning so it cannot continue touching
            # this worker model after the caller handles the stale lease.
            cancel_event.set()
            if not task.done():
                try:await task
                except BaseException:pass
            raise

    async def process_journal_once(self,journal,*,prompt_resolver,reward_function,
            lease_seconds=30):
        """Claim, sample and complete one durable task through the real journal."""
        schema = getattr(journal, 'schema_version', None)
        if self._journal_install_terminal:
            raise RuntimeError('sampler worker is terminal after a failed DCP installation')
        if self._journal_install_in_progress:
            raise RuntimeError('sampler worker is paused during DCP installation')
        if schema not in (2, 3, 4) or self.journal_sampler is None:
            raise ValueError('journal sampling requires schema v2/v3 ACK or schema-v4 DCP installation')
        if self.journal_binding is None or self.journal_head is None:
            raise ValueError('worker lacks a current sampler binding/head')
        if schema == 4:
            # This is a synchronous, bounded metadata read. Keep the bridge
            # state, durable generation/manifest and policy head in one SQLite
            # view, then release the snapshot before any await or claim. A
            # transition after this view is pinned is classified atomically by
            # RolloutJournal.claim()'s own BEGIN IMMEDIATE fence.
            with journal.read_snapshot():
                bridge_state = journal.meta('dcp_bridge_state')
                if bridge_state in DCP_ADMISSION_WAIT_STATES:
                    # A DCP writer/installer temporarily closes rollout admission.
                    # Let the service poll its Pipe for the exact install request;
                    # only this typed state is retryable by that loop.
                    raise RolloutAdmissionFenced('schema-v4 DCP head is temporarily fenced for durable install')
                if bridge_state != 'ACTIVE':
                    raise StaleLease('schema-v4 journal has an unsupported or recovering DCP bridge state')
                if (not self.journal_dcp_transaction_id or not self.journal_dcp_generation_id
                        or not self.journal_dcp_manifest_sha256
                        or journal.meta('dcp_durable_generation_id') != self.journal_dcp_generation_id
                        or journal.meta('dcp_durable_manifest_sha256') != self.journal_dcp_manifest_sha256
                        or journal.meta('policy_head_sha256') != self.journal_head.digest):
                    raise StaleLease('schema-v4 sampler is not installed on the active complete DCP head')
        reward_sha=reward_callable_identity(reward_function)
        if reward_sha is None or reward_sha!=journal.config.get('reward_contract_sha256'):
            raise ValueError('verifier callable identity differs from immutable journal contract')
        async with self.lock:
            lease=journal.claim(
                self.name,version=self.journal_head.policy_revision,
                weights=self.journal_head.actor_weight_sha256,lease_seconds=lease_seconds,
                worker_incarnation=self.journal_binding.worker_incarnation,
                worker_sync_epoch=self.journal_binding.sync_epoch,
                policy_head_sha256=self.journal_head.digest,
                sampler_contract_sha256=self.journal_head.sampler_contract_sha256)
            if lease is None:
                return None
            try:
                rollouts,state=await self._sample_with_lease_renewal(
                    journal,lease,prompt_resolver=prompt_resolver,
                    reward_function=reward_function,lease_seconds=lease_seconds)
            except VerifierInfrastructureUnavailable:
                journal.fail_lease(lease,'VERIFIER_INFRA_ERROR',retryable=True)
                return {'status':'VERIFIER_INFRA_RETRY','task_id':lease['task_id']}
            except asyncio.CancelledError:
                try:journal.fail_lease(lease,'GENERATION_CANCELLED',retryable=True)
                except StaleLease:pass
                raise
            except Exception:
                try:journal.fail_lease(lease,'WORKER_ERROR',retryable=False)
                except StaleLease:pass
                raise
            completed=journal.complete(lease,rollouts,sampler_state=state)
            return {'status':'GROUP_COMPLETED' if completed else 'IDEMPOTENT_DUPLICATE',
                'task_id':lease['task_id'],'payload_sha256':journal.delivery_provenance(lease['task_id'])['payload_sha']}

    async def generate(self,prompt,reward_function):
        if self._journal_install_terminal or self._journal_install_in_progress or self.journal_dcp_generation_id:
            raise RuntimeError('legacy generation is forbidden for a schema-v4 DCP worker')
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
                self.generated_tokens+=sum(len(r.response_ids) for r in result)
                self.terminated_responses+=sum(r.terminated for r in result)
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
        if type(eos_token_id) is not int or not 0<=eos_token_id<model.config.vocab_size:raise ValueError('invalid EOS token')
        for prompt in prompts:
            tokens=prompt['input_ids']
            if (not isinstance(prompt['id'],str) or not prompt['id'] or not tokens or len(tokens)+max_new_tokens>model.config.max_seq_len
                    or any(type(t) is not int or not 0<=t<model.config.vocab_size for t in tokens)):
                raise ValueError('prompt roster contains invalid IDs/token/context geometry')
        prompt_json=json.dumps(prompts,sort_keys=True,separators=(',',':'),allow_nan=False)
        self.model=model;self.optimizer=optimizer;self.reference=copy.deepcopy(model).eval().requires_grad_(False)
        self.prompts=immutable_json(json.loads(prompt_json));self.by_id=MappingProxyType({p['id']:p for p in self.prompts})
        self._frozen_prompts=self.prompts;self._frozen_by_id=self.by_id
        self.prompt_roster_sha256=hashlib.sha256(prompt_json.encode()).hexdigest();self.reward_function=reward_function
        self.workers=[NativeRolloutWorker(f'worker{i}',model,seed=seed+i,group_size=group_size,
            max_new_tokens=max_new_tokens,eos_token_id=eos_token_id) for i in range(workers)]
        self.queue=VersionedGroupQueue(group_size=group_size,capacity_groups=capacity_groups,
            workers=[w.name for w in self.workers],max_policy_lag=0,max_response_tokens=max_new_tokens,
            max_outstanding_tokens=group_size*max_new_tokens*groups_per_update)
        self.ready=asyncio.Event();self.version=-1;self.trace=[];self.kl_beta=kl_beta;self._ran=False
        self.groups_per_update=groups_per_update;self.credits=0;self.credit_condition=asyncio.Condition()
        self.total_optimizer_updates=0;self._checkpoint_safe=False;self._restored=False
        self.source_pins=runtime_source_identity()
        self.total_updated_response_tokens=0;self.total_zero_variance_groups=0
        self._reward_object=reward_function;self.reward_signature=reward_callable_identity(reward_function)
        self._reference_sha=weight_digest(self.reference)
        self._frozen_configuration=json.dumps(self.runtime_configuration(),sort_keys=True,separators=(',',':'),allow_nan=False)

    def runtime_configuration(self):
        names={id(p):name for name,p in self.model.named_parameters()}
        groups=[{**{k:v for k,v in group.items() if k!='params'},'parameter_names':[names[id(p)] for p in group['params']]}
            for group in self.optimizer.param_groups]
        return {'model':self.model.config.to_dict(),'actor_training':self.model.training,
            'parameter_dtypes':{n:str(p.dtype) for n,p in self.model.named_parameters()},
            'parameter_requires_grad':{n:p.requires_grad for n,p in self.model.named_parameters()},
            'reference_model':self.reference.config.to_dict(),'reference_training':self.reference.training,
            'optimizer_class':type(self.optimizer).__module__+'.'+type(self.optimizer).__qualname__,'optimizer_groups':groups,
            'prompts_sha256':self.prompt_roster_sha256,'group_size':self.queue.group_size,'capacity_groups':self.queue.queue.maxsize,
            'groups_per_update':self.groups_per_update,'max_policy_lag':self.queue.max_policy_lag,'kl_beta':self.kl_beta,
            'max_response_tokens':self.queue.max_response_tokens,'max_outstanding_tokens':self.queue.max_outstanding_tokens,
            'workers':[{'name':w.name,'seed':w.generator.initial_seed(),'eos':w.eos,'max_new_tokens':w.max_new_tokens,'group_size':w.group_size,
                'model':w.model.config.to_dict(),'training':w.model.training} for w in self.workers]}

    def check_runtime(self,context):
        if runtime_source_identity()!=self.source_pins:raise ValueError('online runtime source changed '+context)
        if (self.prompts is not self._frozen_prompts or self.by_id is not self._frozen_by_id
                or json.dumps(self.runtime_configuration(),sort_keys=True,separators=(',',':'),allow_nan=False)!=self._frozen_configuration):
            raise ValueError('online configuration changed '+context)
        if weight_digest(self.reference)!=self._reference_sha:raise ValueError('frozen reference weights changed '+context)
        if self.reward_function is not self._reward_object or reward_callable_identity(self.reward_function)!=self.reward_signature:
            raise ValueError('reward callable changed '+context)

    async def publish(self,*,generation_budget=None,resume=False):
        self.check_runtime('before publication')
        self._checkpoint_safe=False
        self.ready.clear()
        if resume and not self._restored:raise ValueError('no durable policy restoration pending')
        version=self.version if resume else self.version+1;sha=weight_digest(self.model)
        state={k:v.detach().clone() for k,v in self.model.state_dict().items()}
        acknowledgements=await asyncio.gather(*(w.install(version,sha,state) for w in self.workers),return_exceptions=True)
        errors=[value for value in acknowledgements if isinstance(value,BaseException)]
        if errors:raise RuntimeError('worker policy installation failed before activation') from errors[0]
        ack=dict(zip((w.name for w in self.workers),acknowledgements))
        if resume:self.queue.reaffirm_quiescent(version,sha,ack)
        else:self.queue.activate(version,sha,ack)
        self._restored=False
        self.version=version
        async with self.credit_condition:
            self.credits=self.groups_per_update if generation_budget is None else generation_budget
            self.ready.set();self.credit_condition.notify_all()
        self._checkpoint_safe=self.credits==0

    async def producer(self,index):
        worker=self.workers[index];cursor=index+worker.cursor*len(self.workers)
        while True:
            async with self.credit_condition:
                await self.credit_condition.wait_for(lambda:self.ready.is_set() and self.credits>0)
                self.credits-=1
            self.check_runtime('before rollout assignment')
            prompt=self.prompts[cursor%len(self.prompts)];cursor+=len(self.workers)
            group=await worker.generate(prompt,self.reward_function)
            await self.ready.wait()
            await self.queue.put(group)

    def update(self,groups):
        self._checkpoint_safe=False
        self.check_runtime('before optimizer update')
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
        self.check_runtime('during optimizer batch')
        self.optimizer.step()
        return {'status':'OPTIMIZER_UPDATED','reward':reward_sum/len(groups),'loss':loss_value,
            'fresh_behavior_logprob_max_delta':delta,'preclip_gradient_norm':float(norm),
            'response_tokens':total_tokens,'prompt_ids':[group[0].prompt_id for group in groups],
            'groups':len(groups),**metrics}

    async def run(self,updates,*,max_zero_variance_groups=64,checkpoint_every=None,checkpoint_callback=None):
        if (self._ran or type(updates) is not int or updates<1 or type(max_zero_variance_groups) is not int
                or max_zero_variance_groups<1 or (self.version!=-1 and not self._restored)):
            raise ValueError('one immutable run requires a fresh/restored engine and positive budget')
        if ((checkpoint_every is None)!=(checkpoint_callback is None)
                or (checkpoint_every is not None and (type(checkpoint_every) is not int or checkpoint_every<1))):
            raise ValueError('periodic checkpoints require a callback and positive integer interval')
        self._ran=True;await self.publish(resume=self._restored);producers=[asyncio.create_task(self.producer(i)) for i in range(len(self.workers))]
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
                    self.total_zero_variance_groups+=1
                    if zero>=max_zero_variance_groups:raise RuntimeError('zero-variance resampling budget exhausted')
                    async with self.credit_condition:self.credits+=1;self.credit_condition.notify_all()
                    continue
                collected.append(group)
                if len(collected)<self.groups_per_update:continue
                self.queue.begin_batch_update(collected)
                metrics=await settled_thread(self.update,collected)
                self.queue.finish_batch_update(collected);collected=[]
                metrics.update(policy_version=self.version,optimizer_update=updated,global_optimizer_update=self.total_optimizer_updates);self.trace.append(metrics)
                zero=0;updated+=1;self.total_optimizer_updates+=1
                self.total_updated_response_tokens+=metrics['response_tokens']
                due=checkpoint_callback is not None and (self.total_optimizer_updates%checkpoint_every==0 or updated==updates)
                await self.publish(generation_budget=0 if due or updated==updates else self.groups_per_update)
                if due:
                    await settled_thread(checkpoint_callback,self)
                    if updated<updates:
                        self._checkpoint_safe=False
                        async with self.credit_condition:
                            self.credits=self.groups_per_update;self.credit_condition.notify_all()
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
            'total_optimizer_updates':self.total_optimizer_updates,
            'total_updated_response_tokens':self.total_updated_response_tokens,
            'total_generated_response_tokens':sum(w.generated_tokens for w in self.workers),
            'total_zero_variance_groups':self.total_zero_variance_groups,
            'all_worker_versions':[w.version for w in self.workers],'weight_sha256':self.queue.weight_sha,
            'groups_per_update':self.groups_per_update,
            'discarded_stale_groups':self.queue.discarded_stale,'elapsed_seconds':time.perf_counter()-start,
            'trace':self.trace,'scope':'Native CPU cached full-distribution autoregressive groups and actual GRPO updates; not GPU efficiency, durable distributed recovery or downstream capability.'}

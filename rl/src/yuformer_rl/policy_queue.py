"""Bounded asynchronous group queue with explicit online policy-version fences."""
import asyncio
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Rollout:
    prompt_id: str
    rollout_id: str
    policy_version: int
    weight_sha256: str
    response_ids: tuple[int,...]
    behavior_logprobs: tuple[float,...]
    reward: float
    terminated: bool


class VersionedGroupQueue:
    def __init__(self,*,group_size,capacity_groups,workers,max_policy_lag=0,max_response_tokens=8192,max_outstanding_tokens=1000000):
        if group_size<2 or capacity_groups<1 or not workers or max_policy_lag<0 or min(max_response_tokens,max_outstanding_tokens)<1:
            raise ValueError('invalid bounded queue policy')
        self.group_size=group_size;self.workers=set(workers);self.max_policy_lag=max_policy_lag
        self.queue=asyncio.Queue(maxsize=capacity_groups)
        self.version=-1;self.weight_sha=None;self.seen={};self.history={};self.discarded_stale=0
        self.max_response_tokens=max_response_tokens;self.max_outstanding_tokens=max_outstanding_tokens;self.outstanding_tokens=0
        self.accepted_groups={}
        self.leased_groups=set();self.updating_group=None;self._updating_keys=set()

    def activate(self,version,weight_sha256,acknowledgements):
        if self.updating_group is not None:raise ValueError('cannot publish policy while an optimizer transaction is active')
        if version!=self.version+1 or len(weight_sha256)!=64 or any(c not in '0123456789abcdef' for c in weight_sha256):
            raise ValueError('invalid monotonic version/weight identity')
        if set(acknowledgements)!=self.workers or any(v!=(version,weight_sha256) for v in acknowledgements.values()):
            raise ValueError('every rollout worker must acknowledge exact model version and weights')
        self.version=version;self.weight_sha=weight_sha256
        self.history[version]=weight_sha256
        self.history={k:v for k,v in self.history.items() if version-k<=self.max_policy_lag}
        self.seen={k:v for k,v in self.seen.items() if version-v<=self.max_policy_lag}

    async def put(self,group):
        if len(group)!=self.group_size or len({r.prompt_id for r in group})!=1:
            raise ValueError('incomplete/mixed prompt group')
        if len({(r.policy_version,r.weight_sha256) for r in group})!=1:
            raise ValueError('group mixes policy weights')
        ids={r.rollout_id for r in group}
        if len(ids)!=len(group) or ids&self.seen.keys():raise ValueError('duplicate rollout id')
        for r in group:
            if (not r.prompt_id or not r.rollout_id or type(r.policy_version) is not int or r.policy_version<0
                    or type(r.terminated) is not bool or len(r.response_ids)>self.max_response_tokens
                    or any(type(t) is not int or t<0 for t in r.response_ids)
                    or len(r.response_ids)!=len(r.behavior_logprobs) or not r.response_ids
                    or not all(math.isfinite(x) for x in (*r.behavior_logprobs,r.reward))
                    or any(x>1e-6 for x in r.behavior_logprobs)):
                raise ValueError('invalid response/logprob/reward record')
            if r.policy_version>self.version:raise ValueError('future policy version')
            if self.version-r.policy_version<=self.max_policy_lag and self.history.get(r.policy_version)!=r.weight_sha256:
                raise ValueError('wrong weight identity for policy version')
        if self.version-group[0].policy_version>self.max_policy_lag:
            self.discarded_stale+=1;return False
        if len(self.seen)+len(ids)>1000000:raise ValueError('per-version rollout id budget exceeded; checkpoint/rotate explicitly')
        tokens=sum(len(r.response_ids) for r in group)
        if self.outstanding_tokens+tokens>self.max_outstanding_tokens:
            raise ValueError('outstanding response-token budget exhausted; caller must apply backpressure')
        self.outstanding_tokens+=tokens
        key=tuple(sorted(ids));self.accepted_groups[key]=tokens
        self.seen.update({identity:group[0].policy_version for identity in ids})
        try:await self.queue.put(tuple(group))
        except BaseException:
            for identity in ids:self.seen.pop(identity,None)
            self.outstanding_tokens-=self.accepted_groups.pop(key)
            raise
        return True

    def reaffirm_quiescent(self,version,weight_sha256,acknowledgements):
        if (self.updating_group is not None or self.accepted_groups or self.leased_groups
                or not self.queue.empty() or self.outstanding_tokens):
            raise ValueError('resume acknowledgement requires a quiescent queue')
        if version!=self.version or weight_sha256!=self.weight_sha or self.history!={version:weight_sha256}:
            raise ValueError('resume policy identity differs from the durable boundary')
        if set(acknowledgements)!=self.workers or any(v!=(version,weight_sha256) for v in acknowledgements.values()):
            raise ValueError('every worker must acknowledge the resumed exact policy')

    async def get(self):
        while True:
            group=await self.queue.get()
            self.leased_groups.add(tuple(sorted(r.rollout_id for r in group)))
            if self.version-group[0].policy_version>self.max_policy_lag:
                self.discarded_stale+=1;self.acknowledge(group);continue
            return group

    def acknowledge(self,group):
        key=tuple(sorted(r.rollout_id for r in group))
        if key not in self.leased_groups or key in self._updating_keys:
            raise ValueError('group is not delivered, already acknowledged or has an active update')
        self.leased_groups.remove(key)
        self.outstanding_tokens-=self.accepted_groups.pop(key);self.queue.task_done()

    def begin_update(self,group):
        self.begin_batch_update([group])

    def begin_batch_update(self,groups):
        keys=[tuple(sorted(r.rollout_id for r in group)) for group in groups]
        if not groups or len(set(keys))!=len(keys) or self.updating_group is not None or not set(keys)<=self.leased_groups:
            raise ValueError('optimizer transaction requires distinct delivered groups')
        if any(self.version-group[0].policy_version>self.max_policy_lag for group in groups):
            raise ValueError('group became stale after dequeue')
        self._updating_keys=set(keys);self.updating_group=keys[0] if len(keys)==1 else ('BATCH',tuple(keys))

    def discard_pending(self):
        if self.updating_group is not None or self.leased_groups:
            raise ValueError('finish or resolve delivered groups before draining pending work')
        discarded=0
        while not self.queue.empty():
            group=self.queue.get_nowait()
            key=tuple(sorted(r.rollout_id for r in group))
            self.leased_groups.add(key);self.acknowledge(group);discarded+=1
        return discarded

    def finish_update(self,group):
        self.finish_batch_update([group])

    def finish_batch_update(self,groups):
        keys={tuple(sorted(r.rollout_id for r in group)) for group in groups}
        if not keys or len(keys)!=len(groups) or keys!=self._updating_keys:raise ValueError('optimizer transaction identity mismatch')
        self.updating_group=None;self._updating_keys.clear()
        for group in groups:self.acknowledge(group)

    def state(self):
        return {'policy_version':self.version,'weight_sha256':self.weight_sha,
                'queued_groups':self.queue.qsize(),'discarded_stale_groups':self.discarded_stale,
                'max_policy_lag':self.max_policy_lag,
                'outstanding_response_tokens':self.outstanding_tokens,
                'scope':'Queue fencing only; GPU weight transport, rollout logprob parity and optimizer publication require integration tests.'}

import asyncio
import unittest

import torch

from yuformer_rl.objectives import grouped_advantages,clipped_policy_loss
from yuformer_rl.policy_queue import Rollout,VersionedGroupQueue


class ObjectiveTests(unittest.TestCase):
    def test_nonfinite_hyperparameters_rejected(self):
        with self.assertRaises(ValueError):grouped_advantages(torch.tensor([0.,1.]),group_size=2,epsilon=float('nan'))
        with self.assertRaises(ValueError):
            clipped_policy_loss(torch.zeros(1,1),torch.zeros(1,1),torch.ones(1),torch.ones(1,1,dtype=torch.bool),kl_beta=float('nan'))
    def test_zero_variance_groups_excluded_and_advantages_centered(self):
        advantage,eligible=grouped_advantages(torch.tensor([0.,1.,1.,1.]),group_size=2)
        torch.testing.assert_close(advantage,torch.tensor([-1.,1.,0.,0.]))
        self.assertEqual(eligible.tolist(),[True,True,False,False])

    def test_finite_float64_rewards_that_overflow_float32_fail_closed(self):
        rewards=torch.tensor([1e100,1e100+1.],dtype=torch.float64)
        with self.assertRaisesRegex(ValueError,'float32'):
            grouped_advantages(rewards,group_size=2)

    def test_unclipped_update_increases_rewarded_action_probability(self):
        theta=torch.tensor([0.,0.],requires_grad=True)
        old=theta.log_softmax(-1).detach()[None]
        new=theta.log_softmax(-1)[None]
        loss,_=clipped_policy_loss(new,old,torch.tensor([1.]),torch.tensor([[True,False]]))
        loss.backward()
        updated=theta.detach()-.1*theta.grad
        self.assertGreater(float(updated.softmax(-1)[0]),.5)

    def test_asymmetric_clipping_stops_positive_and_negative_extremes(self):
        new=torch.tensor([[.5],[-.5]],requires_grad=True)
        loss,_=clipped_policy_loss(new,torch.zeros_like(new),torch.tensor([1.,-1.]),torch.ones_like(new,dtype=torch.bool))
        loss.backward();torch.testing.assert_close(new.grad,torch.zeros_like(new))

    def test_pad_does_not_affect_loss_or_gradient(self):
        new=torch.tensor([[0.,float('nan')]],requires_grad=True)
        loss,_=clipped_policy_loss(new,torch.zeros_like(new),torch.tensor([1.]),torch.tensor([[True,False]]))
        loss.backward();self.assertTrue(torch.isfinite(new.grad).all())


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_batch_transaction_fences_every_group_until_one_atomic_finish(self):
        q=VersionedGroupQueue(group_size=2,capacity_groups=2,workers=['a']);q.activate(0,'a'*64,{'a':(0,'a'*64)})
        await q.put(self.group(0,'a'*64,'first'));await q.put(self.group(0,'a'*64,'second'))
        groups=[await q.get(),await q.get()];q.begin_batch_update(groups)
        with self.assertRaises(ValueError):q.acknowledge(groups[1])
        with self.assertRaises(ValueError):q.finish_update(groups[0])
        with self.assertRaises(ValueError):q.activate(1,'b'*64,{'a':(1,'b'*64)})
        q.finish_batch_update(groups);self.assertEqual(q.outstanding_tokens,0)

    async def test_dequeued_group_revalidated_before_update_and_publication_fenced(self):
        q=VersionedGroupQueue(group_size=2,capacity_groups=2,workers=['a'])
        q.activate(0,'a'*64,{'a':(0,'a'*64)})
        await q.put(self.group(0,'a'*64,'x'));group=await q.get()
        q.begin_update(group)
        with self.assertRaises(ValueError):q.activate(1,'b'*64,{'a':(1,'b'*64)})
        q.finish_update(group);q.activate(1,'b'*64,{'a':(1,'b'*64)})
        await q.put(self.group(1,'b'*64,'y'));late=await q.get()
        q.activate(2,'c'*64,{'a':(2,'c'*64)})
        with self.assertRaises(ValueError):q.begin_update(late)
        q.acknowledge(late)

    async def test_token_budget_is_released_only_after_acknowledgement(self):
        q=VersionedGroupQueue(group_size=2,capacity_groups=2,workers=['a'],max_outstanding_tokens=4)
        q.activate(0,'a'*64,{'a':(0,'a'*64)})
        await q.put(self.group(0,'a'*64,'first'));group=await q.get()
        with self.assertRaises(ValueError):await q.put(self.group(0,'a'*64,'second'))
        q.acknowledge(group)
        self.assertTrue(await q.put(self.group(0,'a'*64,'second')))

    def group(self,version,sha,tag):
        return [Rollout('p',tag+str(i),version,sha,(2,3),(-.3,-.4),float(i),True) for i in range(2)]

    async def test_strict_online_mode_discards_inflight_old_groups(self):
        q=VersionedGroupQueue(group_size=2,capacity_groups=2,workers=['a'])
        q.activate(0,'a'*64,{'a':(0,'a'*64)})
        await q.put(self.group(0,'a'*64,'old'))
        q.activate(1,'b'*64,{'a':(1,'b'*64)})
        await q.put(self.group(1,'b'*64,'new'))
        group=await asyncio.wait_for(q.get(),1)
        self.assertEqual(group[0].policy_version,1);self.assertEqual(q.discarded_stale,1)

    async def test_no_activation_before_all_workers_ack(self):
        q=VersionedGroupQueue(group_size=2,capacity_groups=2,workers=['a','b'])
        with self.assertRaises(ValueError):q.activate(0,'a'*64,{'a':(0,'a'*64)})

    async def test_mixed_policy_group_rejected(self):
        q=VersionedGroupQueue(group_size=2,capacity_groups=2,workers=['a']);q.activate(0,'a'*64,{'a':(0,'a'*64)})
        group=self.group(0,'a'*64,'x');group[1]=self.group(0,'b'*64,'y')[1]
        with self.assertRaises(ValueError):await q.put(group)

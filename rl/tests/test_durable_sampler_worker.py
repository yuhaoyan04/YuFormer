"""Unexecuted tiny CPU tests for the candidate's real journal/worker entrypoints.

No source/data/GPU fixtures are substituted. Run only after root reviews the
candidate and grants a bounded CPU/model ticket. This file is a fixture source,
not evidence that the bridge or its SQLite contract has passed.
"""
from __future__ import annotations

import hashlib
import inspect
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rl/src"))
sys.path.insert(0, str(ROOT / "model/src"))

import torch
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.durable_rollouts import Limits, RolloutJournal, StaleLease, canonical, digest
from yuformer_rl.online_training import NativeRolloutWorker, reward_callable_identity
from yuformer_rl.tensor_cached_sampler import (
    SAMPLER_CONTRACT_SHA256, SamplerCancelled, SamplerLimits, model_config_sha256,
)


def fixed_reward(spec, response_ids, terminated):
    # Synthetic scalar only for delivery/serialization fixtures. It is not a
    # verifier, task truth source, or training-quality signal.
    return float(sum(response_ids) % 2)


def unavailable_reward(spec, response_ids, terminated):
    return None


def delayed_reward(spec, response_ids, terminated):
    __import__('time').sleep(0.65)
    return float(sum(response_ids) % 2)


def tiny_model():
    torch.manual_seed(731)
    return YuFormerModel(ModelConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=24,
        window_size=3,
        attention_every=2,
        rope_percent=0.5,
        qk_norm=True,
        attention_output_gate=True,
        tie_word_embeddings=True,
    )).eval()


def prompt_sha(token_ids):
    return hashlib.sha256(canonical(list(token_ids))).hexdigest()


class DurableSamplerWorkerCandidateTests(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        if getattr(self,"journal",None) is not None:
            self.journal.close()
        self.tmp.cleanup()

    def _new_journal(self,directory,reward,coordinator=True):
        return RolloutJournal(
            directory,
            run_sha256=self.run_sha,
            checkpoint_contract_sha256=self.checkpoint_contract_sha,
            workers=[self.worker_id],
            base_version=0,
            base_weight_sha256=self.weight_sha,
            limits=Limits(group_size=2,max_response_tokens=3,vocab_size=64,eos_token_id=0,
                max_live_groups=8,max_live_tokens=128,max_live_payload_bytes=1<<20,
                max_blob_bytes=1<<18,max_total_tasks=32,max_attempts=3),
            coordinator=coordinator,
            sampler_contract_sha256=self.contract_sha,
            model_config_sha256=self.model_sha,
            trainer_incarnation="trainer-incarnation-0",
            reward_contract_sha256=reward_callable_identity(reward),
        )

    def _new_legacy_journal(self,directory):
        return RolloutJournal(
            directory,
            run_sha256=self.run_sha,
            checkpoint_contract_sha256=self.checkpoint_contract_sha,
            workers=[self.worker_id],base_version=0,base_weight_sha256=self.weight_sha,
            limits=Limits(group_size=2,max_response_tokens=3,vocab_size=64,eos_token_id=0,
                max_live_groups=8,max_live_tokens=128,max_live_payload_bytes=1<<20,
                max_blob_bytes=1<<18,max_total_tasks=32,max_attempts=3),
            coordinator=True,
        )

    def _new_worker(self,incarnation):
        return NativeRolloutWorker(
            self.worker_id,self.actor,seed=17,group_size=2,max_new_tokens=3,
            eos_token_id=0,worker_incarnation=incarnation)

    def _sampler_limits(self):
        return SamplerLimits(max_group_size=2,max_prompt_tokens=8,max_new_tokens=3,
            max_group_action_tokens=6,max_estimated_kv_bytes=1<<20,
            max_output_buffer_bytes=1<<16)

    def _enqueue(self,journal,task_id,seed,tokens):
        return journal.enqueue(task_id,prompt_id=self.prompt_id,
            prompt_token_sha256=prompt_sha(tokens),seed=seed,max_new_tokens=self.cap,
            group_size=journal.limits.group_size)

    def _resolver(self,token_ids=None):
        ids=list(self.prompt_tokens if token_ids is None else token_ids)
        return lambda prompt_id: ids

    async def asyncSetUp(self):
        # Build and ACK the real tiny CPU worker entirely inside the async fixture.
        self.tmp=tempfile.TemporaryDirectory(prefix="durable-sampler-v2-")
        self.actor=tiny_model()
        self.actor_state={name:value.detach().clone() for name,value in self.actor.state_dict().items()}
        self.weight_sha=_weight_digest(self.actor)
        self.reward=fixed_reward
        self.reward_sha=reward_callable_identity(self.reward)
        self.model_sha=model_config_sha256(self.actor)
        self.contract_sha=SAMPLER_CONTRACT_SHA256
        self.worker_id="cpu-worker-0";self.incarnation="incarnation-A"
        self.run_sha="1"*64;self.checkpoint_contract_sha="2"*64
        self.journal=self._new_journal(Path(self.tmp.name)/"v2",self.reward)
        self.journal.register_sampler_worker(self.worker_id,incarnation=self.incarnation,sync_epoch=1)
        self.worker=self._new_worker(self.incarnation)
        self.install_ack=await self.worker.install_for_journal(
            self.journal,state=self.actor_state,sampler_limits=self._sampler_limits())
        self.journal.acknowledge_sampler_policy(self.journal.sampler_policy_head(),
            {self.worker_id:self.install_ack})
        self.prompt_id="prompt-cpu-0";self.prompt_tokens=[1,7,3]
        self.task_id=hashlib.sha256(b"immutable sample task").hexdigest()
        self.seed=9127;self.cap=3
        self._enqueue(self.journal,self.task_id,self.seed,self.prompt_tokens)

    async def test_real_worker_entrypoint_claims_samples_and_completes_one_group(self):
        result=await self.worker.process_journal_once(
            self.journal,prompt_resolver=self._resolver(),reward_function=self.reward)
        self.assertEqual(result["status"],"GROUP_COMPLETED")
        rollouts,state=self.journal.result(self.task_id)
        self.assertEqual(len(rollouts),2)
        self.assertEqual([r.rollout_id for r in rollouts],[f"{self.task_id}:0",f"{self.task_id}:1"])
        self.assertEqual(state["prompt_token_sha256"],prompt_sha(self.prompt_tokens))
        self.assertEqual(state["sampling_seed"],self.seed)
        self.assertEqual(state["reward_contract_sha256"],self.reward_sha)
        self.assertEqual(state["policy_head_sha256"],self.journal.sampler_policy_head()["policy_head_sha256"])
        self.assertNotIn("worker_incarnation",state)
        delivery=self.journal.delivery_provenance(self.task_id)
        self.assertEqual(delivery["completion_incarnation"],self.incarnation)
        self.assertNotEqual(delivery["delivery_provenance_sha"],state["policy_head_sha256"])
        self.assertEqual(self.journal.meta("version"),0)
        self.assertIsNone(self.journal.pending_update())
        self.assertNotIn("now_ns",inspect.signature(self.worker.process_journal_once).parameters)
        with self.assertRaisesRegex(ValueError,"delivery-only"):
            self.journal.begin_update([self.task_id])

    async def test_v1_ack_is_incompatible_and_v2_rejects_legacy_tuple(self):
        legacy=self._new_legacy_journal(Path(self.tmp.name)/"v1")
        try:
            legacy.acknowledge_policy(0,self.weight_sha,{self.worker_id:(0,self.weight_sha)})
            with self.assertRaisesRegex(ValueError,"legacy journal schema/ACK"):
                await self.worker.install_for_journal(
                    legacy,state=self.actor_state,sampler_limits=self._sampler_limits())
        finally:
            legacy.close()
        with self.assertRaisesRegex(ValueError,"schema mismatch; v1/v2 migration is not in place"):
            RolloutJournal(Path(self.tmp.name)/"v1",run_sha256=self.run_sha,
                checkpoint_contract_sha256=self.checkpoint_contract_sha,workers=[self.worker_id],
                base_version=0,base_weight_sha256=self.weight_sha,
                limits=Limits(group_size=2,max_response_tokens=3,vocab_size=64,eos_token_id=0,
                    max_live_groups=8,max_live_tokens=128,max_live_payload_bytes=1<<20,
                    max_blob_bytes=1<<18,max_total_tasks=32,max_attempts=3),
                coordinator=True,sampler_contract_sha256=self.contract_sha,
                model_config_sha256=self.model_sha,trainer_incarnation="trainer-incarnation-0",
                reward_contract_sha256=self.reward_sha)
        with self.assertRaisesRegex(ValueError,"legacy .* ACK is forbidden"):
            self.journal.acknowledge_policy(0,self.weight_sha,{self.worker_id:(0,self.weight_sha)})

    async def test_task_identity_is_immutable_and_prompt_drift_fails_before_sampling(self):
        self.assertFalse(self._enqueue(self.journal,self.task_id,self.seed,self.prompt_tokens))
        with self.assertRaisesRegex(ValueError,"task ID reused"):
            self._enqueue(self.journal,self.task_id,self.seed+1,self.prompt_tokens)
        with self.assertRaisesRegex(ValueError,"prompt token content differs"):
            await self.worker.process_journal_once(
                self.journal,prompt_resolver=self._resolver([1,7,4]),reward_function=self.reward)
        row=self.journal.db.execute("SELECT state,reason,payload,payload_sha FROM tasks WHERE id=?",
            (self.task_id,)).fetchone()
        self.assertEqual(row["state"],"FAILED")
        self.assertIsNone(row["payload"])
        self.assertIsNone(row["payload_sha"])

    async def test_worker_renews_long_generation_with_real_clock(self):
        journal=self._new_journal(Path(self.tmp.name)/"slow",delayed_reward)
        try:
            journal.register_sampler_worker(self.worker_id,incarnation="slow-worker",sync_epoch=1)
            worker=self._new_worker("slow-worker")
            ack=await worker.install_for_journal(journal,state=self.actor_state,
                sampler_limits=self._sampler_limits())
            journal.acknowledge_sampler_policy(journal.sampler_policy_head(),{self.worker_id:ack})
            task=hashlib.sha256(b"slow lease task").hexdigest()
            journal.enqueue(task,prompt_id=self.prompt_id,prompt_token_sha256=prompt_sha(self.prompt_tokens),
                seed=444,max_new_tokens=self.cap,group_size=2)
            result=await worker.process_journal_once(journal,prompt_resolver=self._resolver(),
                reward_function=delayed_reward,lease_seconds=1)
            self.assertEqual(result["status"],"GROUP_COMPLETED")
            self.assertIsNotNone(journal.delivery_provenance(task))
            self.assertNotIn("now_ns",inspect.signature(worker.process_journal_once).parameters)
        finally:
            journal.close()

    async def test_verifier_unavailable_is_infrastructure_not_reward_zero(self):
        journal=self._new_journal(Path(self.tmp.name)/"infra",unavailable_reward)
        try:
            journal.register_sampler_worker(self.worker_id,incarnation="infra-worker",sync_epoch=1)
            worker=self._new_worker("infra-worker")
            ack=await worker.install_for_journal(journal,state=self.actor_state,
                sampler_limits=self._sampler_limits())
            journal.acknowledge_sampler_policy(journal.sampler_policy_head(),{self.worker_id:ack})
            task=hashlib.sha256(b"infra task").hexdigest()
            journal.enqueue(task,prompt_id=self.prompt_id,prompt_token_sha256=prompt_sha(self.prompt_tokens),
                seed=123,max_new_tokens=self.cap,group_size=2)
            result=await worker.process_journal_once(journal,prompt_resolver=self._resolver(),
                reward_function=unavailable_reward)
            self.assertEqual(result["status"],"VERIFIER_INFRA_RETRY")
            row=journal.db.execute("SELECT state,reason,payload,payload_sha FROM tasks WHERE id=?",(task,)).fetchone()
            self.assertEqual(row["state"],"QUEUED")
            self.assertEqual(row["reason"],"VERIFIER_INFRA_ERROR")
            self.assertIsNone(row["payload"])
            self.assertIsNone(row["payload_sha"])
        finally:
            journal.close()

    async def test_incarnation_retry_preserves_semantic_digest_but_fences_old_lease(self):
        lease_a=self.journal.claim(self.worker_id,version=0,weights=self.weight_sha,
            lease_seconds=30,worker_incarnation=self.incarnation,worker_sync_epoch=1,
            policy_head_sha256=self.journal.sampler_policy_head()["policy_head_sha256"],
            sampler_contract_sha256=self.contract_sha)
        rollouts_a,state_a=self.worker._sample_journal_lease(
            self.journal,lease_a,self._resolver(),self.reward)
        spec=lease_a["spec"]
        semantic_sha_a=hashlib.sha256(self.journal.result_body(spec,rollouts_a,state_a)).hexdigest()
        self.journal.register_sampler_worker(self.worker_id,incarnation="incarnation-B",sync_epoch=2)
        worker_b=self._new_worker("incarnation-B")
        ack_b=await worker_b.install_for_journal(self.journal,state=self.actor_state,
            sampler_limits=self._sampler_limits())
        self.journal.acknowledge_sampler_policy(self.journal.sampler_policy_head(),
            {self.worker_id:ack_b})
        lease_b=self.journal.claim(self.worker_id,version=0,weights=self.weight_sha,
            lease_seconds=30,worker_incarnation="incarnation-B",worker_sync_epoch=2,
            policy_head_sha256=self.journal.sampler_policy_head()["policy_head_sha256"],
            sampler_contract_sha256=self.contract_sha)
        rollouts_b,state_b=worker_b._sample_journal_lease(
            self.journal,lease_b,self._resolver(),self.reward)
        semantic_sha_b=hashlib.sha256(self.journal.result_body(lease_b["spec"],rollouts_b,state_b)).hexdigest()
        self.assertEqual(semantic_sha_a,semantic_sha_b)
        self.assertEqual(rollouts_a,rollouts_b)
        with self.assertRaises(StaleLease):
            self.journal.complete(lease_a,rollouts_a,sampler_state=state_a)
        self.assertTrue(self.journal.complete(lease_b,rollouts_b,sampler_state=state_b))
        delivery_b=self.journal.delivery_provenance(self.task_id)
        self.assertEqual(delivery_b["completion_incarnation"],"incarnation-B")
        self.assertEqual(delivery_b["payload_sha"],semantic_sha_a)
        self.assertNotEqual(delivery_b["delivery_provenance_sha"],digest({
            'task_id':self.task_id,
            'lease_token_sha256':hashlib.sha256(lease_a['token'].encode()).hexdigest(),
            'attempt':lease_a['attempt'],'journal_epoch':lease_a['epoch'],
            'worker_id':lease_a['worker'],'worker_incarnation':lease_a['worker_incarnation'],
            'worker_sync_epoch':lease_a['worker_sync_epoch'],
            'policy_head_sha256':lease_a['policy_head_sha256'],
            'semantic_result_sha256':semantic_sha_a,
        }))
        self.assertFalse(self.journal.complete(lease_b,rollouts_b,sampler_state=state_b))
        self.journal.register_sampler_worker(self.worker_id,incarnation="incarnation-C",sync_epoch=3)
        with self.assertRaises(StaleLease):
            self.journal.complete(lease_b,rollouts_b,sampler_state=state_b)
        with self.assertRaises(StaleLease):
            self.journal.complete(lease_a,rollouts_a,sampler_state=state_a)

    async def test_duplicate_completion_requires_live_coordinator(self):
        client=self._new_journal(Path(self.tmp.name)/"v2",self.reward,coordinator=False)
        try:
            lease=client.claim(self.worker_id,version=0,weights=self.weight_sha,
                lease_seconds=30,worker_incarnation=self.incarnation,worker_sync_epoch=1,
                policy_head_sha256=self.journal.sampler_policy_head()["policy_head_sha256"],
                sampler_contract_sha256=self.contract_sha)
            rollouts,state=self.worker._sample_journal_lease(
                client,lease,self._resolver(),self.reward)
            self.assertTrue(client.complete(lease,rollouts,sampler_state=state))
            self.journal.close()
            self.journal=None
            with self.assertRaises(StaleLease):
                client.complete(lease,rollouts,sampler_state=state)
        finally:
            client.close()

    async def test_lease_renewal_rejects_expired_or_replaced_incarnation(self):
        clock=[100_000_000_000]
        self.journal._monotonic_ns=lambda:clock[0]
        lease=self.journal.claim(self.worker_id,version=0,weights=self.weight_sha,
            lease_seconds=2,worker_incarnation=self.incarnation,
            worker_sync_epoch=1,policy_head_sha256=self.journal.sampler_policy_head()["policy_head_sha256"],
            sampler_contract_sha256=self.contract_sha)
        clock[0]=101_999_999_999
        renewed=self.journal.renew_lease(lease,lease_seconds=3)
        self.assertEqual(renewed["deadline_ns"],104_999_999_999)
        self.assertNotIn("now_ns",inspect.signature(self.journal.claim).parameters)
        self.assertNotIn("now_ns",inspect.signature(self.journal.renew_lease).parameters)
        self.assertNotIn("now_ns",inspect.signature(self.journal.complete).parameters)
        self.assertNotIn("now_ns",inspect.signature(self.journal.fail_lease).parameters)
        clock[0]=104_999_999_999
        with self.assertRaises(StaleLease):
            self.journal.renew_lease(lease,lease_seconds=3)
        self.journal.register_sampler_worker(self.worker_id,incarnation="incarnation-B",sync_epoch=2)
        clock[0]=102_000_000_000
        with self.assertRaises(StaleLease):
            self.journal.renew_lease(lease,lease_seconds=3)

    async def test_expired_generation_cannot_be_delivered_after_computation(self):
        clock=[200_000_000_000]
        self.journal._monotonic_ns=lambda:clock[0]
        lease=self.journal.claim(self.worker_id,version=0,weights=self.weight_sha,
            lease_seconds=1,worker_incarnation=self.incarnation,worker_sync_epoch=1,
            policy_head_sha256=self.journal.sampler_policy_head()["policy_head_sha256"],
            sampler_contract_sha256=self.contract_sha)
        rollouts,state=self.worker._sample_journal_lease(
            self.journal,lease,self._resolver(),self.reward)
        clock[0]=lease["deadline_ns"]
        with self.assertRaises(StaleLease):
            self.journal.complete(lease,rollouts,sampler_state=state)
        row=self.journal.db.execute("SELECT state,payload,payload_sha FROM tasks WHERE id=?",
            (self.task_id,)).fetchone()
        self.assertEqual(row["state"],"LEASED")
        self.assertIsNone(row["payload"])
        self.assertIsNone(row["payload_sha"])

    async def test_lost_lease_cancellation_discards_partial_group(self):
        lease=self.journal.claim(self.worker_id,version=0,weights=self.weight_sha,
            lease_seconds=30,worker_incarnation=self.incarnation,worker_sync_epoch=1,
            policy_head_sha256=self.journal.sampler_policy_head()["policy_head_sha256"],
            sampler_contract_sha256=self.contract_sha)
        self.assertEqual(lease["task_id"],self.task_id)
        cancelled=threading.Event();cancelled.set()
        with self.assertRaises(SamplerCancelled):
            self.worker.journal_sampler.generate_group(
                task_id=self.task_id,prompt_id=self.prompt_id,sampling_seed=self.seed,
                prompt_ids=torch.tensor(self.prompt_tokens,dtype=torch.int64),group_size=2,
                max_new_tokens=self.cap,eos_token_id=0,
                expected_head_sha256=self.worker.journal_head.digest,cancel_event=cancelled)
        row=self.journal.db.execute("SELECT state,payload,payload_sha FROM tasks WHERE id=?",
            (self.task_id,)).fetchone()
        self.assertEqual(row["state"],"LEASED")
        self.assertIsNone(row["payload"])
        self.assertIsNone(row["payload_sha"])


def _weight_digest(model):
    # Use the exact implementation called by NativeRolloutWorker.install.
    from yuformer_rl.online_training import weight_digest
    return weight_digest(model)


if __name__ == "__main__":
    unittest.main()

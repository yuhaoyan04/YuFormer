"""Deterministic real-worker barrier regressions; source-only draft, NOT_RUN."""
from __future__ import annotations

import asyncio
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import test_durable_sampler_worker as worker_fixtures
from yuformer_rl.online_training import response_logprobs


_BARRIER_REGISTRY_KEY = "_yuformer_private_barrier_test_control"


def _module_level_barrier_reward(spec, response_ids, terminated):
    # The import is local on purpose: reward_callable_identity must see a
    # closure-free function and no non-JSON module object in referenced globals.
    import builtins

    controls = builtins.__dict__.get(_BARRIER_REGISTRY_KEY)
    if not isinstance(controls, dict):
        raise RuntimeError("test reward barrier registry is unavailable")
    controls["entered"].set()
    try:
        if not controls["release"].wait(timeout=8):
            raise TimeoutError("test-owned reward barrier was not released")
        return float(sum(response_ids) % 2)
    finally:
        controls["returned"].set()


class DurableWorkerBarrierTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Call the exact existing setup factory without importing/aliasing its
        # TestCase class into this module's collection namespace.
        self.fx = worker_fixtures.DurableSamplerWorkerCandidateTests(
            "test_real_worker_entrypoint_claims_samples_and_completes_one_group"
        )
        await self.fx.asyncSetUp()

    async def asyncTearDown(self):
        self.fx.tearDown()

    async def test_reclaim_at_complete_boundary_fences_old_worker(self):
        journal = self.fx.journal
        real_complete = journal.complete
        race = {"calls": 0, "old": None, "replacement": None}

        def expire_and_reclaim_then_delegate(lease, rollouts, sampler_state=None):
            race["calls"] += 1
            race["old"] = lease
            self.assertEqual(len(rollouts), journal.limits.group_size)
            # The actual NativeRolloutWorker has finished sampling. At the
            # exact next call boundary, expire/reclaim via the real journal.
            journal._monotonic_ns = lambda: 10**18
            head = journal.sampler_policy_head()
            current = journal.claim(
                self.fx.worker_id,
                version=0,
                weights=self.fx.weight_sha,
                worker_incarnation=self.fx.incarnation,
                worker_sync_epoch=1,
                policy_head_sha256=head["policy_head_sha256"],
                sampler_contract_sha256=self.fx.contract_sha,
                lease_seconds=30,
            )
            race["replacement"] = current
            self.assertIsNotNone(current)
            self.assertEqual(current["task_id"], self.fx.task_id)
            self.assertNotEqual(current["token"], lease["token"])
            self.assertNotEqual(current["attempt"], lease["attempt"])
            # No fake completion path: invoke the actual journal method with the
            # old lease token and let its fence decide.
            return real_complete(lease, rollouts, sampler_state=sampler_state)

        journal.complete = expire_and_reclaim_then_delegate
        try:
            with self.assertRaises(worker_fixtures.StaleLease):
                await self.fx.worker.process_journal_once(
                    journal,
                    prompt_resolver=self.fx._resolver(),
                    reward_function=self.fx.reward,
                    lease_seconds=30,
                )
            self.assertEqual(race["calls"], 1)
            self.assertIsNotNone(race["replacement"])
            row = journal.db.execute(
                "SELECT state,payload,payload_sha FROM tasks WHERE id=?",
                (self.fx.task_id,),
            ).fetchone()
            self.assertEqual(row["state"], "LEASED")
            self.assertIsNone(row["payload"])
            self.assertIsNone(row["payload_sha"])

            # Prove the replacement token is the current durable lease by
            # settling it through the real failure path, never publishing READY.
            failed = journal.fail_lease(
                race["replacement"], "GENERATION_CANCELLED", retryable=True
            )
            self.assertIn(failed, {"QUEUED", "FAILED"})
            row = journal.db.execute(
                "SELECT state,payload,payload_sha FROM tasks WHERE id=?",
                (self.fx.task_id,),
            ).fetchone()
            self.assertNotEqual(row["state"], "READY")
            self.assertIsNone(row["payload"])
            self.assertIsNone(row["payload_sha"])
        finally:
            # If setup failed before the explicit settlement, do not leave a
            # live task in the temporary journal.
            if race["replacement"] is not None:
                row = journal.db.execute(
                    "SELECT state FROM tasks WHERE id=?", (self.fx.task_id,)
                ).fetchone()
                if row is not None and row["state"] == "LEASED":
                    try:
                        journal.fail_lease(
                            race["replacement"], "GENERATION_CANCELLED", retryable=True
                        )
                    except worker_fixtures.StaleLease:
                        pass

    async def test_cancel_blocked_real_reward_joins_before_fail_and_unlock(self):
        import builtins

        entered, release, returned = threading.Event(), threading.Event(), threading.Event()
        sentinel = object()
        previous = builtins.__dict__.get(_BARRIER_REGISTRY_KEY, sentinel)
        builtins.__dict__[_BARRIER_REGISTRY_KEY] = {
            "entered": entered,
            "release": release,
            "returned": returned,
        }
        journal = None
        task = None
        fail_calls = []
        captured_cancel = {}
        worker = None
        try:
            # Fail early if this fixture cannot be bound to the immutable
            # journal contract; do not relax the production identity check.
            self.assertIsNotNone(
                worker_fixtures.reward_callable_identity(_module_level_barrier_reward)
            )
            journal = self.fx._new_journal(
                Path(self.fx.tmp.name) / "cancel-barrier",
                _module_level_barrier_reward,
            )
            journal.register_sampler_worker(
                self.fx.worker_id, incarnation="cancel-worker", sync_epoch=1
            )
            worker = self.fx._new_worker("cancel-worker")
            ack = await worker.install_for_journal(
                journal,
                state=self.fx.actor_state,
                sampler_limits=self.fx._sampler_limits(),
            )
            journal.acknowledge_sampler_policy(
                journal.sampler_policy_head(), {self.fx.worker_id: ack}
            )
            task_id = "c" * 64
            self.fx._enqueue(journal, task_id, 314159, self.fx.prompt_tokens)

            # Observe the cancel event passed into the real sampler method and
            # delegate unchanged. This creates a deterministic cancellation
            # handshake without sleeps or a replacement sampler.
            real_sample = worker._sample_journal_lease

            def observe_cancel(*args, **kwargs):
                event = kwargs.get("cancel_event")
                if event is None and len(args) >= 5:
                    event = args[4]
                captured_cancel["event"] = event
                return real_sample(*args, **kwargs)

            worker._sample_journal_lease = observe_cancel
            real_fail = journal.fail_lease

            def fail_after_real_callback_settled(lease, reason, retryable=False):
                self.assertTrue(returned.is_set(), "reward callback still running at fail_lease")
                fail_calls.append(reason)
                return real_fail(lease, reason, retryable=retryable)

            journal.fail_lease = fail_after_real_callback_settled
            task = asyncio.create_task(
                worker.process_journal_once(
                    journal,
                    prompt_resolver=self.fx._resolver(),
                    reward_function=_module_level_barrier_reward,
                    lease_seconds=30,
                )
            )
            self.assertTrue(await asyncio.to_thread(entered.wait, 6))
            self.assertIn("event", captured_cancel)
            self.assertIsNotNone(captured_cancel["event"])

            task.cancel()
            self.assertTrue(
                await asyncio.to_thread(captured_cancel["event"].wait, 6),
                "worker did not signal its actual sampler cancellation event",
            )
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task

            self.assertTrue(returned.is_set())
            self.assertEqual(fail_calls, ["GENERATION_CANCELLED"])
            self.assertFalse(worker.lock.locked(), "worker lock must be released after thread settlement")
            row = journal.db.execute(
                "SELECT state,payload,payload_sha FROM tasks WHERE id=?", (task_id,)
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertNotEqual(row["state"], "READY")
            self.assertIsNone(row["payload"])
            self.assertIsNone(row["payload_sha"])
        finally:
            release.set()
            if task is not None and not task.done():
                task.cancel()
            if task is not None:
                try:
                    await task  # drain the settled thread before restoring controls/closing SQLite
                except BaseException:
                    pass
            # Restore the test-owned registry only after the sampler task has
            # settled, so no worker thread can observe a removed control object.
            if previous is sentinel:
                builtins.__dict__.pop(_BARRIER_REGISTRY_KEY, None)
            else:
                builtins.__dict__[_BARRIER_REGISTRY_KEY] = previous
            if journal is not None:
                journal.close()

    async def test_real_worker_eos_and_teacher_forced_logprobs(self):
        # Force only the sampled token choice to EOS; retain genuine model
        # probabilities and the real sampler's logsoftmax/rollout construction.
        def choose_eos(probs, num_samples, replacement=False, *, generator=None, out=None):
            shape = (num_samples,) if probs.dim() == 1 else (probs.shape[0], num_samples)
            selected = torch.zeros(shape, dtype=torch.int64, device=probs.device)
            if out is not None:
                out.copy_(selected)
                return out
            return selected

        with patch("torch.multinomial", side_effect=choose_eos):
            result = await self.fx.worker.process_journal_once(
                self.fx.journal,
                prompt_resolver=self.fx._resolver(),
                reward_function=self.fx.reward,
            )
        self.assertEqual(result["status"], "GROUP_COMPLETED")
        rollouts, _state = self.fx.journal.result(self.fx.task_id)
        self.assertEqual(len(rollouts), 2)
        self.assertTrue(all(row.terminated for row in rollouts))
        self.assertTrue(all(row.response_ids == (0,) for row in rollouts))
        for row in rollouts:
            self.assertEqual(len(row.behavior_logprobs), 1)
            self.assertTrue(torch.isfinite(torch.tensor(row.behavior_logprobs)).all())
            self.assertLessEqual(row.behavior_logprobs[0], 0.0)

        expected, mask = response_logprobs(
            self.fx.worker.model,
            self.fx.prompt_tokens,
            [list(row.response_ids) for row in rollouts],
        )
        self.assertTrue(bool(mask.all()))
        for index, row in enumerate(rollouts):
            observed = torch.tensor(row.behavior_logprobs, dtype=expected.dtype)
            torch.testing.assert_close(
                expected[index, :1].cpu(), observed, rtol=1e-5, atol=1e-6
            )

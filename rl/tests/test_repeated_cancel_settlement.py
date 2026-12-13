"""Repeated cancellation regressions for settled_thread; NOT_RUN."""
from __future__ import annotations

import asyncio
import contextvars
import threading
import unittest
from unittest.mock import patch
from pathlib import Path

import test_durable_worker_barriers as v2_fixtures
import yuformer_rl.online_training as online_training
from yuformer_rl.online_training import settled_thread


class RepeatedCancelSettlementTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_cancels_do_not_finish_until_executor_function_returns(self):
        entered, release, returned = threading.Event(), threading.Event(), threading.Event()
        first_cancel_processed = asyncio.Event()
        first_shield_entered = asyncio.Event()
        third_shield_entered = asyncio.Event()
        target_done = asyncio.Event()
        target = None
        shield_calls = 0
        loop = asyncio.get_running_loop()
        real_shield = asyncio.shield

        def blocking_function():
            entered.set()
            try:
                if not release.wait(timeout=8):
                    raise TimeoutError("owned executor barrier was not released")
                return "settled-result"
            finally:
                returned.set()

        def observe_shield(awaitable):
            nonlocal shield_calls
            if asyncio.current_task() is target:
                shield_calls += 1
                wrapper = real_shield(awaitable)
                if shield_calls == 1:
                    first_shield_entered.set()
                    def first_cancel_done(future):
                        if future.cancelled():
                            # Task's wakeup callback was registered first; this
                            # loop callback runs after settled_thread handled
                            # the first cancellation and reached its join path.
                            loop.call_soon(first_cancel_processed.set)
                    wrapper.add_done_callback(first_cancel_done)
                if shield_calls == 3:
                    third_shield_entered.set()
                return wrapper
            return real_shield(awaitable)

        with patch("asyncio.shield", new=observe_shield):
            target = asyncio.create_task(settled_thread(blocking_function))
            target.add_done_callback(lambda _task: target_done.set())
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 6))
                await asyncio.wait_for(first_shield_entered.wait(), timeout=6)
                target.cancel()
                await asyncio.wait_for(first_cancel_processed.wait(), timeout=6)
                target.cancel()

                waiters = [
                    asyncio.create_task(third_shield_entered.wait()),
                    asyncio.create_task(target_done.wait()),
                ]
                done, pending = await asyncio.wait(
                    waiters, timeout=6, return_when=asyncio.FIRST_COMPLETED
                )
                for waiter in pending:
                    waiter.cancel()
                await asyncio.gather(*waiters, return_exceptions=True)
                self.assertTrue(done, "settlement task neither re-shielded nor completed")
                self.assertTrue(
                    third_shield_entered.is_set(),
                    "second cancellation completed the awaiter before executor work settled",
                )
                self.assertFalse(target.done())
                self.assertFalse(returned.is_set(), "worker must still be blocked at this barrier")

                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await target
                self.assertTrue(returned.is_set())
            finally:
                release.set()
                if not target.done():
                    target.cancel()
                try:
                    await target
                except BaseException:
                    pass
                self.assertTrue(await asyncio.to_thread(returned.wait, 8))

    async def test_contextvars_and_worker_error_precedence_after_cancel(self):
        marker = contextvars.ContextVar("settled-thread-marker")
        marker.set("copied-context")
        self.assertEqual(await settled_thread(lambda: marker.get()), "copied-context")

        entered, release, returned = threading.Event(), threading.Event(), threading.Event()
        first_cancel_processed = asyncio.Event()
        target = None
        loop = asyncio.get_running_loop()
        real_shield = asyncio.shield

        def raise_after_release():
            entered.set()
            try:
                if not release.wait(timeout=8):
                    raise TimeoutError("owned exception barrier was not released")
                raise ValueError("executor-worker-error")
            finally:
                returned.set()

        def observe_shield(awaitable):
            if asyncio.current_task() is target:
                wrapper = real_shield(awaitable)
                def processed(future):
                    if future.cancelled():
                        loop.call_soon(first_cancel_processed.set)
                wrapper.add_done_callback(processed)
                return wrapper
            return real_shield(awaitable)

        with patch("asyncio.shield", new=observe_shield):
            target = asyncio.create_task(settled_thread(raise_after_release))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 6))
                target.cancel()
                await asyncio.wait_for(first_cancel_processed.wait(), timeout=6)
                release.set()
                with self.assertRaisesRegex(ValueError, "executor-worker-error"):
                    await target
                self.assertTrue(returned.is_set())
            finally:
                release.set()
                if not target.done():
                    target.cancel()
                try:
                    await target
                except BaseException:
                    pass
                self.assertTrue(await asyncio.to_thread(returned.wait, 8))

    async def test_real_journal_worker_three_cancels_join_before_fail_lease(self):
        import builtins

        fixture = v2_fixtures.worker_fixtures.DurableSamplerWorkerCandidateTests(
            "test_real_worker_entrypoint_claims_samples_and_completes_one_group"
        )
        await fixture.asyncSetUp()
        entered, release, reward_returned, sample_done, sample_started = (
            threading.Event(), threading.Event(), threading.Event(), threading.Event(), threading.Event()
        )
        sentinel = object()
        previous_registry = builtins.__dict__.get(
            v2_fixtures._BARRIER_REGISTRY_KEY, sentinel
        )
        builtins.__dict__[v2_fixtures._BARRIER_REGISTRY_KEY] = {
            "entered": entered,
            "release": release,
            "returned": reward_returned,
        }
        journal = None
        outer = None
        worker = None
        fail_calls = []
        cancel_event_ref = {}
        settled_task_ref = {}
        child_done = asyncio.Event()
        child_cancel_processed = asyncio.Event()
        first_child_shield_entered = asyncio.Event()
        third_shield_entered = asyncio.Event()
        shield_calls = 0
        loop = asyncio.get_running_loop()
        real_shield = asyncio.shield
        real_settled = online_training.settled_thread

        try:
            reward = v2_fixtures._module_level_barrier_reward
            self.assertIsNotNone(
                v2_fixtures.worker_fixtures.reward_callable_identity(reward),
                "module-level reward must satisfy the immutable callable identity",
            )
            journal = fixture._new_journal(
                Path(fixture.tmp.name) / "triple-cancel", reward
            )
            journal.register_sampler_worker(
                fixture.worker_id, incarnation="triple-cancel-worker", sync_epoch=1
            )
            worker = fixture._new_worker("triple-cancel-worker")
            ack = await worker.install_for_journal(
                journal, state=fixture.actor_state,
                sampler_limits=fixture._sampler_limits(),
            )
            journal.acknowledge_sampler_policy(
                journal.sampler_policy_head(), {fixture.worker_id: ack}
            )
            task_id = "e" * 64
            fixture._enqueue(journal, task_id, 271828, fixture.prompt_tokens)

            real_sample = worker._sample_journal_lease
            def observe_real_sample(*args, **kwargs):
                sample_started.set()
                cancel_event_ref["event"] = kwargs.get("cancel_event")
                try:
                    return real_sample(*args, **kwargs)
                finally:
                    sample_done.set()
            worker._sample_journal_lease = observe_real_sample

            real_fail = journal.fail_lease
            def fail_only_after_settlement(lease, reason, retryable=False):
                self.assertTrue(reward_returned.is_set(), "fail_lease while reward thread blocked")
                self.assertTrue(sample_done.is_set(), "fail_lease before sampler thread returned")
                fail_calls.append(reason)
                return real_fail(lease, reason, retryable=retryable)
            journal.fail_lease = fail_only_after_settlement

            async def capture_real_settled_task(function, *args):
                task = asyncio.current_task()
                settled_task_ref["task"] = task
                task.add_done_callback(lambda _task: child_done.set())
                return await real_settled(function, *args)

            def observe_worker_shield(awaitable):
                nonlocal shield_calls
                if asyncio.current_task() is settled_task_ref.get("task"):
                    shield_calls += 1
                    wrapper = real_shield(awaitable)
                    if shield_calls == 1:
                        first_child_shield_entered.set()
                        def first_child_cancel(future):
                            if future.cancelled():
                                loop.call_soon(child_cancel_processed.set)
                        wrapper.add_done_callback(first_child_cancel)
                    if shield_calls == 3:
                        third_shield_entered.set()
                    return wrapper
                return real_shield(awaitable)

            with patch.object(online_training, "settled_thread", capture_real_settled_task), \
                    patch("asyncio.shield", new=observe_worker_shield):
                outer = asyncio.create_task(
                    worker.process_journal_once(
                        journal, prompt_resolver=fixture._resolver(),
                        reward_function=reward, lease_seconds=30,
                    )
                )
                self.assertTrue(await asyncio.to_thread(entered.wait, 6))
                self.assertTrue(worker.lock.locked())
                child = settled_task_ref.get("task")
                self.assertIsNotNone(child)
                await asyncio.wait_for(first_child_shield_entered.wait(), timeout=6)

                outer.cancel()  # first: _sample_with_lease_renewal sets cancel_event
                self.assertIn("event", cancel_event_ref)
                self.assertTrue(await asyncio.to_thread(cancel_event_ref["event"].wait, 6))
                self.assertTrue(worker.lock.locked())
                self.assertEqual(fail_calls, [])
                self.assertFalse(reward_returned.is_set())

                outer.cancel()  # second: cancel the settled child while it shields work
                await asyncio.wait_for(child_cancel_processed.wait(), timeout=6)
                self.assertTrue(worker.lock.locked())
                self.assertEqual(fail_calls, [])
                outer.cancel()  # third: must re-shield, not cancel the executor worker

                waiters = [
                    asyncio.create_task(third_shield_entered.wait()),
                    asyncio.create_task(child_done.wait()),
                ]
                done, pending = await asyncio.wait(
                    waiters, timeout=6, return_when=asyncio.FIRST_COMPLETED
                )
                for waiter in pending:
                    waiter.cancel()
                await asyncio.gather(*waiters, return_exceptions=True)
                self.assertTrue(done, "settled task neither re-shielded nor completed")
                self.assertTrue(
                    third_shield_entered.is_set(),
                    "third cancellation ended the settled task before its worker returned",
                )
                self.assertFalse(child.done())
                self.assertTrue(worker.lock.locked())
                self.assertEqual(fail_calls, [])
                self.assertFalse(reward_returned.is_set())

                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await outer
                self.assertTrue(reward_returned.is_set())
                self.assertTrue(sample_done.is_set())
                self.assertEqual(fail_calls, ["GENERATION_CANCELLED"])
                self.assertFalse(worker.lock.locked())
                row = journal.db.execute(
                    "SELECT state,payload,payload_sha FROM tasks WHERE id=?", (task_id,)
                ).fetchone()
                self.assertIsNotNone(row)
                self.assertNotEqual(row["state"], "READY")
                self.assertIsNone(row["payload"])
                self.assertIsNone(row["payload_sha"])
        finally:
            release.set()
            if outer is not None and not outer.done():
                outer.cancel()
            if outer is not None:
                try:
                    await outer
                except BaseException:
                    pass
            child = settled_task_ref.get("task")
            if child is not None and not child.done():
                try:
                    await child
                except BaseException:
                    pass
            if sample_started.is_set() and not sample_done.is_set():
                self.assertTrue(await asyncio.to_thread(sample_done.wait, 8),
                                'owned sampler thread did not settle after release')
            if previous_registry is sentinel:
                builtins.__dict__.pop(v2_fixtures._BARRIER_REGISTRY_KEY, None)
            else:
                builtins.__dict__[v2_fixtures._BARRIER_REGISTRY_KEY] = previous_registry
            if journal is not None:
                journal.close()
            fixture.tearDown()

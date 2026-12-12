"""Two-rank Gloo regression for synchronous unilateral step/hook failures.

Candidate test source only. Run in an isolated checkout after applying the
reviewed corrected fence patch. It does not claim coverage of CUDA/NCCL faults.
"""
from datetime import timedelta
import multiprocessing
from queue import Empty
import tempfile
import time
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from yuformer_rl_ext.native_distributed_update import (
    ActionMicrobatch,
    _distributed_action_update,
)


SCENARIOS = (
    "optimizer",
    "scheduler",
    "AFTER_OPTIMIZER_STEP",
    "BEFORE_SCHEDULER_STEP",
    "AFTER_SCHEDULER_STEP",
)


class TinyActionActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.logp = nn.Parameter(torch.tensor(0.1))

    def forward(self, *, input_ids, next_token_ids, response_mask, attention_mask):
        return self.logp.expand(response_mask.shape)


class CountingOptimizer:
    def __init__(self, actor, *, fail):
        self.actor = actor
        self.fail = fail
        self.calls = 0

    def zero_grad(self, *, set_to_none=True):
        self.actor.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("injected rank-local optimizer failure")
        with torch.no_grad():
            self.actor.logp.add_(self.actor.logp.grad, alpha=-0.01)


def _rank_worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        for scenario in SCENARIOS:
            actor = TinyActionActor()
            initial_value = float(actor.logp.detach())
            optimizer = CountingOptimizer(
                actor, fail=(scenario == "optimizer" and rank == 0)
            )
            scheduler_calls = 0
            phase_calls = []
            batch = ActionMicrobatch(
                actor_inputs={
                    "input_ids": torch.tensor([[1, 1]], dtype=torch.long),
                    "next_token_ids": torch.tensor([[2, 2]], dtype=torch.long),
                    "response_mask": torch.tensor([[True, True]], dtype=torch.bool),
                    "attention_mask": torch.tensor([[True, True]], dtype=torch.bool),
                },
                behavior_logp=torch.zeros((1, 2)),
                advantages=torch.ones((1,)),
            )

            def scheduler_step():
                nonlocal scheduler_calls
                scheduler_calls += 1
                if scenario == "scheduler" and rank == 0:
                    raise RuntimeError("injected rank-local scheduler failure")

            def phase_hook(phase):
                phase_calls.append(phase)
                if phase == scenario and rank == 0 and scenario in {
                    "AFTER_OPTIMIZER_STEP",
                    "BEFORE_SCHEDULER_STEP",
                    "AFTER_SCHEDULER_STEP",
                }:
                    raise RuntimeError("injected rank-local phase hook failure: " + phase)

            try:
                result = _distributed_action_update(
                    actor,
                    optimizer,
                    scheduler_step,
                    (batch,),
                    expected_microbatches=1,
                    gradient_reduction="mean",
                    vocab_size=8,
                    clip_grad_fn=lambda _parameters, _limit: torch.tensor(0.0),
                    max_grad_norm=1.0,
                    objective_kwargs=None,
                    contract_metadata={"test": "sync_failure_fence"},
                    optimizer_contract="synthetic",
                    scheduler_contract="synthetic",
                    sync_contract="synthetic",
                    clip_contract="synthetic",
                    phase_hook=phase_hook,
                )
                outcome = {
                    "scenario": scenario,
                    "rank": rank,
                    "result": "RETURNED",
                    "status": result.get("status"),
                    "optimizer_calls": optimizer.calls,
                    "scheduler_calls": scheduler_calls,
                    "phase_calls": phase_calls,
                    "parameter_changed": float(actor.logp.detach()) != initial_value,
                }
            except Exception as exc:
                outcome = {
                    "scenario": scenario,
                    "rank": rank,
                    "result": "RAISED",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "optimizer_calls": optimizer.calls,
                    "scheduler_calls": scheduler_calls,
                    "phase_calls": phase_calls,
                    "parameter_changed": float(actor.logp.detach()) != initial_value,
                }
            output.put(outcome)
    finally:
        dist.destroy_process_group()


class DistributedStepFailureFenceTests(unittest.TestCase):
    def test_rank_local_mutation_failures_are_agreed_at_each_boundary(self):
        context = mp.get_context("spawn")
        output = context.Queue()
        processes = []
        rows = []
        with tempfile.TemporaryDirectory() as temp:
            rendezvous = str(Path(temp) / "gloo-init")
            try:
                processes = [
                    context.Process(target=_rank_worker, args=(rank, rendezvous, output))
                    for rank in range(2)
                ]
                for process in processes:
                    process.start()

                deadline = time.monotonic() + 55.0
                expected_rows = 2 * len(SCENARIOS)
                while len(rows) < expected_rows and time.monotonic() < deadline:
                    remaining = deadline - time.monotonic()
                    try:
                        rows.append(output.get(timeout=max(0.001, min(0.5, remaining))))
                    except Empty:
                        # Drain while workers are live: joining first can block
                        # a child whose Queue feeder is waiting for pipe space.
                        if not any(process.is_alive() for process in processes):
                            break

                missing = expected_rows - len(rows)
                for process in processes:
                    process.join(max(0.0, deadline - time.monotonic()))
                alive = [process for process in processes if process.is_alive()]
                if alive:
                    for process in alive:
                        process.terminate()
                    for process in alive:
                        process.join(5.0)
                self.assertFalse(alive, "Gloo workers exceeded 55-second process deadline")
                self.assertEqual([process.exitcode for process in processes], [0, 0])
                self.assertEqual(missing, 0, f"missing {missing} rank outcomes: {rows!r}")
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                    process.join(5.0)
                output.close()
                output.join_thread()

        for scenario in SCENARIOS:
            pair = [row for row in rows if row["scenario"] == scenario]
            self.assertEqual({row["rank"] for row in pair}, {0, 1}, pair)
            self.assertTrue(all(row["result"] == "RAISED" for row in pair), pair)
            self.assertTrue(all(row["error_type"] == "RuntimeError" for row in pair), pair)
            self.assertTrue(all("discard" in row["error"].lower() for row in pair), pair)
            self.assertEqual([row["optimizer_calls"] for row in pair], [1, 1], pair)

            expected_scheduler_calls = (
                0 if scenario in ("optimizer", "AFTER_OPTIMIZER_STEP", "BEFORE_SCHEDULER_STEP") else 1
            )
            self.assertEqual(
                [row["scheduler_calls"] for row in pair],
                [expected_scheduler_calls, expected_scheduler_calls],
                pair,
            )
            self.assertTrue(all(row["parameter_changed"] for row in pair if scenario != "optimizer"), pair)
            if scenario == "optimizer":
                self.assertEqual(
                    {row["parameter_changed"] for row in pair},
                    {False, True},
                    pair,
                )


if __name__ == "__main__":
    unittest.main()

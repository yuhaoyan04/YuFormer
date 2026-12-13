"""Source-only test draft for TT Trainer.train + schema-v4 DCP flow.

NOT RUN. Synthetic CPU fixture only. It reuses the existing real JournalActionWindowDataLoader,
RLActionDurableCheckpointManager, schema-v4 RolloutJournal, DCP backend, installer,
RLTitanActor and RLActionTrainer methods. No mocked manager/checkpointer or fabricated ACK.
The fixture uses a manual Trainer method shell from the existing integration helper;
therefore this is loop/protocol coverage, not Trainer.__init__ or GPU qualification.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

import test_tiny_actual_grpo_trainstep_dcp as fx
from yuformer_rl.policy_queue import Rollout


def _claim_and_complete_one_synthetic_task(journal, actor, *, update_index: int) -> None:
    deadline = time.monotonic() + 10.0
    lease = None
    while time.monotonic() < deadline:
        binding = journal.worker_binding(fx.WORKER)
        head = journal.sampler_policy_head()
        lease = journal.claim(
            fx.WORKER, version=journal.meta("version"), weights=journal.meta("weights"),
            worker_incarnation=binding["incarnation"], worker_sync_epoch=binding["sync_epoch"],
            policy_head_sha256=head["policy_head_sha256"], sampler_contract_sha256=fx.SAMPLER_SHA,
        )
        if lease is not None:
            break
        time.sleep(0.005)
    if lease is None:
        raise TimeoutError("synthetic worker did not observe the journal-enqueued task")
    spec = lease["spec"]
    rollouts = []
    for index, response in enumerate(fx.RESPONSES):
        rollouts.append(Rollout(
            prompt_id=spec["prompt_id"], rollout_id=f"{spec['task_id']}:{index}",
            policy_version=spec["policy_version"], weight_sha256=spec["weight_sha256"],
            response_ids=response, behavior_logprobs=fx._score_response(actor, response),
            reward=float(response[0] % 2 == 0), terminated=True,
        ))
    sampler_state = {
        "schema_version": 2, "task_id": spec["task_id"],
        "prompt_token_sha256": spec["prompt_token_sha256"], "sampling_seed": spec["seed"],
        "group_size": spec["group_size"], "max_new_tokens": spec["max_new_tokens"],
        "journal_epoch": spec["journal_epoch"], "policy_head_sha256": spec["policy_head_sha256"],
        "policy_version": spec["policy_version"], "weight_sha256": spec["weight_sha256"],
        "sampler_contract_sha256": spec["sampler_contract_sha256"],
        "model_config_sha256": spec["model_config_sha256"],
        "reward_contract_sha256": spec["reward_contract_sha256"],
        "trainer_incarnation": spec["trainer_incarnation"],
        "member_action_counts": [2, 2], "member_terminated": [True, True],
        "member_truncated": [False, False],
    }
    assert journal.complete(lease, rollouts, sampler_state=sampler_state)


def _configure_one_candidate(loader, actor):
    threads = []
    errors = []
    def provider(**kwargs):
        update = kwargs["update_index"]
        if update != 0 or threads:
            return None
        journal = loader.journal
        assert journal is not None and journal.owner
        def worker_entry():
            try:
                _claim_and_complete_one_synthetic_task(
                    journal, actor, update_index=update,
                )
            except BaseException as exc:
                errors.append(exc)
        thread = threading.Thread(target=worker_entry, daemon=True)
        threads.append(thread)
        thread.start()
        return {
            "task_id": fx.digest({"run": fx.RUN_SHA, "update": update, "seed": 9000}),
            "prompt_id": f"v3-full-trainer-{update}",
            "prompt_token_sha256": fx.PROMPT_TOKEN_SHA,
            "seed": 9000, "max_new_tokens": 2, "group_size": 2,
            "source_cursor_sha256": fx.digest({"v3": update, "source": fx.SOURCE_SHA}),
        }
    loader.candidate_provider = provider
    return threads, errors


def _run_one(*, tmp_path, provider_enabled, monkeypatch):
    assert not torch.cuda.is_available()
    assert not dist.is_initialized()
    tmp_path.mkdir(parents=True)
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    trainer = loader = manager = None
    worker_threads, worker_errors = [], []
    try:
        run_root = tmp_path / "run"
        run_root.mkdir(parents=True)
        trainer, actor, _worker_actor, _optim, _sched, loader, manager = fx._make_context(
            run_root, run_intent="new_run"
        )
        trainer.config.training.steps = 1
        # _make_context is an intentional CPU method shell; keep the actual
        # TorchTitan train loop and actual checkpointer/model/update methods.
        trainer.gc_handler = SimpleNamespace(run=lambda _step: None)
        # TT's stock timeout helper hardcodes a CUDA device barrier. This
        # method-shell test is CPU/Gloo only: retain a real bounded Gloo
        # synchronization and apply the new timeout to the world process group.
        # No CUDA device query, fake process group, or skipped barrier is used.
        import torchtitan.trainer as tt_trainer
        tt_dist_utils = tt_trainer.dist_utils
        def gloo_timeout_adapter(timeout, parallel_dims):
            if dist.get_backend() != "gloo" or dist.get_world_size() != 1:
                raise RuntimeError("CPU fixture requires its exact single-rank Gloo group")
            dist.monitored_barrier(timeout=timeout)
            dist.set_timeout(timeout, None)
        monkeypatch.setattr(tt_dist_utils, "set_pg_timeouts", gloo_timeout_adapter)
        if provider_enabled:
            worker_threads, worker_errors = _configure_one_candidate(loader, actor)
        else:
            loader.candidate_provider = lambda **_kwargs: None
            loader.ready_timeout_seconds = 0.05
        trainer.train()
        for thread in worker_threads:
            thread.join(timeout=10)
            assert not thread.is_alive(), "synthetic worker thread did not terminate"
        assert not worker_errors, f"synthetic worker failed: {worker_errors!r}"
        state = loader.journal.dcp_bridge_state()
        binding = loader.journal.worker_binding(fx.WORKER)
        generations = list(Path(manager.folder).glob("generation-*/.metadata"))
        result = {
            "step": trainer.step,
            "scheduler_epoch": trainer.lr_schedulers.schedulers[0].last_epoch,
            "state": state,
            "ack_epoch": binding["acknowledged_epoch"],
            "journal_epoch": loader.journal.meta("epoch"),
            "ack_head": binding["policy_head_sha"],
            "journal_head": loader.journal.meta("policy_head_sha256"),
            "generation_count": len(generations),
        }
        return result
    except BaseException:
        raise
    finally:
        try:
            if manager is not None:
                manager.close()
            if loader is not None and loader.journal is not None:
                loader.journal.close()
                loader.journal = None
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def test_actual_trainer_train_step_save_ack_activation(tmp_path, monkeypatch):
    result = _run_one(tmp_path=tmp_path / "positive", provider_enabled=True,
        monkeypatch=monkeypatch)
    assert result["step"] == result["scheduler_epoch"] == 1
    assert result["state"]["state"] == "ACTIVE"
    assert result["state"]["step"] == result["state"]["dispatch_next_update"] == 1
    assert result["ack_epoch"] == result["journal_epoch"]
    assert result["ack_head"] == result["journal_head"]
    assert result["generation_count"] == 2


def test_empty_synthetic_source_never_advances_or_saves_update(tmp_path, monkeypatch):
    result = _run_one(tmp_path=tmp_path / "negative", provider_enabled=False,
        monkeypatch=monkeypatch)
    assert result["step"] == result["scheduler_epoch"] == 0
    assert result["state"]["state"] == "ACTIVE"
    assert result["state"]["step"] == result["state"]["dispatch_next_update"] == 0
    assert result["generation_count"] == 1

"""Actual tiny native DCP import with a keyword-only actor digest callback.

This exercises the manager API with the existing synthetic method-shell
fixture. It does not issue a verified production parent origin.
"""
from dataclasses import replace
import json

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from test_tiny_actual_grpo_trainstep_dcp import _digest_model, _finish, _make_context
from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager


@pytest.mark.parametrize("wrong_expected_digest", [False, True])
def test_real_model_only_import_calls_keyword_digest_and_rejects_wrong_parent(
        tmp_path, wrong_expected_digest):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'gloo'}",
                            rank=0, world_size=1)
    active = []
    manager = loader = None
    try:
        run = tmp_path / "run"
        run.mkdir()
        trainer, actor, worker, optimizers, schedulers, loader, old_manager = _make_context(
            run, run_intent="new_run")
        old_manager.close()
        parent = tmp_path / "external-parent"
        expected = _digest_model(actor)
        dcp.save(actor.state_dict(), checkpoint_id=str(parent))
        with torch.no_grad():
            for parameter in actor.parameters():
                parameter.add_(0.25)
        assert _digest_model(actor) != expected
        cfg = replace(trainer.config.checkpoint,
            initial_load_path=str(parent), initial_load_model_only=True,
            run_origin_kind="weight_only_new_run",
            expected_parent_weight_sha256_by_rank_json=json.dumps(
                {"0": "0" * 64 if wrong_expected_digest else expected},
                sort_keys=True, separators=(",", ":")))
        trainer.config.checkpoint = cfg
        calls = []
        def keyword_only_digest(*, trainer):
            calls.append(trainer)
            return _digest_model(trainer.model_parts[0])
        loader.actor_weight_digest_factory = keyword_only_digest
        manager = RLActionDurableCheckpointManager(config=cfg, dataloader=loader,
            model_parts=[actor], optimizers=optimizers, lr_schedulers=schedulers,
            states={"train_state": trainer}, sd_adapter=None, base_folder="")
        active.append((manager, loader))
        if wrong_expected_digest:
            with pytest.raises(RuntimeError, match="RL DCP bridge preflight failed"):
                manager.load()
            assert trainer._rl_terminal
            assert loader.journal is None
        else:
            assert manager.load()
            assert _digest_model(actor) == expected
            assert _digest_model(worker) == expected
            assert trainer.step == 0
            state = loader.journal.dcp_bridge_state()
            assert state["state"] == "ACTIVE"
            assert loader.journal.meta("dcp_durable_step") == 0
            assert loader.journal.meta("weights") == expected
        assert calls and all(value is trainer for value in calls)
    finally:
        if manager is not None and loader is not None:
            _finish(manager, loader, active)
        dist.destroy_process_group()

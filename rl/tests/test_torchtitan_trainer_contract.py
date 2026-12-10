"""Small API/state contract regressions for the isolated RL TorchTitan seam.

The only constructor call is an unsealed Config that must be refused before
the TorchTitan parent builds runtime components. The two-rank method-only
canary provides those separate runtime observations.
"""
from dataclasses import fields
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Protocol, get_type_hints

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "model/src"),
    str(ROOT / "rl/src"),
    str(ROOT / "pretrain/backends/torchtitan"),
    str(ROOT / "sft/backends/torchtitan"),
    str(ROOT / "rl/backends/torchtitan"),
]

# Import the real entry modules. In particular this fails at import time if
# ActionWindowDataLoader's Protocol is imported from a nonexistent namespace.
from yuformer_rl_ext.actor import RLTitanActor
from yuformer_rl_ext.config import build_rl_trainer_config
from yuformer_rl_ext.model_registry import model_registry
from yuformer_rl_ext.native_distributed_update import ActionMicrobatch
from yuformer_rl_ext.native_runtime import ActionObjectiveConfig, NativeActionUpdateRuntime
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers
from torchtitan.components.optimizer import LRSchedulersContainer, ParamGroupConfig
from yuformer_rl_ext.trainer import (
    ActionUpdateWindow,
    ActionWindowDataLoader,
    RLActionTrainer,
    RLWindowContractError,
)


def _bare_trainer():
    class OneParameterModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    model = OneParameterModel()
    optimizer = RLClockedGuardedOptimizers(
        RLClockedGuardedOptimizers.Config(
            implementation="for-loop",
            param_groups=[ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs={"lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01},
            )],
        ),
        model_parts=[model],
    )
    scheduler = LRSchedulersContainer.Config(warmup_steps=1).build(
        optimizers=optimizer, training_steps=8
    )
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        model.weight.square().backward()
        optimizer.step()
        scheduler.step()

    trainer = object.__new__(RLActionTrainer)
    trainer.config = SimpleNamespace(
        rl_identity="a" * 64,
        window_source_identity="b" * 64,
        run_origin_identity_sha256="c" * 64,
    )
    trainer.model_parts = [model]
    trainer.optimizers = optimizer
    trainer.lr_schedulers = scheduler
    trainer.step = 4
    trainer.ntokens_seen = 27
    trainer._rl_terminal = False
    trainer._rl_action_tokens_seen_global = 18
    return trainer


def test_real_rl_modules_import_and_window_protocol_is_structural():
    assert issubclass(ActionWindowDataLoader, Protocol)
    assert callable(build_rl_trainer_config)
    assert callable(model_registry)
    assert callable(NativeActionUpdateRuntime.from_trainer)
    assert ActionObjectiveConfig().options()["reduction"] == "token_mean"
    assert [field.name for field in fields(ActionMicrobatch)] == [
        "actor_inputs", "behavior_logp", "advantages", "reference_logp"
    ]
    assert list(get_type_hints(ActionUpdateWindow)) == [
        "source_identity", "update_index", "microbatches",
        "dispatch_window_id", "dispatch_manifest_sha256",
    ]

    class StatefulWindows:
        def __iter__(self):
            return iter(())

        def state_dict(self):
            return {"cursor": 0}

        def load_state_dict(self, state):
            self.cursor = state["cursor"]

        def prepare_window_before_step(self, update_index):
            return None

        def abort_prepared_window(self, dispatch_window_id, *, reason):
            return None

        def mark_window_step_started(self, dispatch_window_id, *, update_index):
            return None

        def mark_window_step_executed(self, dispatch_window_id, *, update_index):
            return None

    assert isinstance(StatefulWindows(), ActionWindowDataLoader)
    assert not isinstance(object(), ActionWindowDataLoader)


def test_rl_trainer_config_requires_explicit_stable_run_origin():
    with pytest.raises(TypeError):
        RLActionTrainer.Config(rl_identity="a" * 64, window_source_identity="b" * 64)
    with pytest.raises(ValueError, match="run-origin"):
        RLActionTrainer.Config(
            rl_identity="a" * 64,
            window_source_identity="b" * 64,
            run_origin_identity_sha256="not-a-sha",
        )
    with pytest.raises(TypeError, match="run_origin_identity_sha256"):
        build_rl_trainer_config(
            None, preset="tiny", config_path="unused", rl_identity="a" * 64,
            window_source_identity="b" * 64,
        )


def test_runtime_constructor_rejects_unsealed_legacy_config_before_parent_init():
    config = RLActionTrainer.Config(
        rl_identity="a" * 64,
        window_source_identity="b" * 64,
        run_origin_identity_sha256="c" * 64,
    )
    with pytest.raises(ValueError, match="builder-issued full-config seal"):
        RLActionTrainer(config)


def test_model_registry_returns_rl_actor_config_without_constructing_model(tmp_path):
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(yaml.safe_dump({"presets": {"tiny": {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "max_seq_len": 32,
        "window_size": 4,
        "attention_every": 2,
        "rope_percent": 0.5,
        "qk_norm": True,
        "attention_output_gate": True,
        "tie_word_embeddings": True,
    }}}))

    spec = model_registry(
        "tiny", str(config_path), logprob_chunk_tokens=3, checkpoint_projection=False
    )
    assert spec.name == "yuformer_rl_action"
    assert isinstance(spec.model, RLTitanActor.Config)
    assert spec.model.logprob_chunk_tokens == 3
    assert spec.model.checkpoint_projection is False


def test_state_dict_persists_only_replicated_global_action_count():
    state = RLActionTrainer.state_dict(_bare_trainer())
    assert state["action_tokens_seen_schema"] == "rl-action-count-global-total-v1"
    assert state["action_tokens_seen_global"] == 18
    assert "action_tokens_seen_local" not in state
    assert state["rl_identity"] == "a" * 64
    assert state["window_source_identity"] == "b" * 64
    assert state["run_origin_identity_sha256"] == "c" * 64


def test_load_state_restores_global_count_and_rejects_identity_schema_or_bad_count():
    source = _bare_trainer()
    state = RLActionTrainer.state_dict(source)

    restored = _bare_trainer()
    restored._rl_action_tokens_seen_global = 0
    restored._rl_terminal = True
    RLActionTrainer.load_state_dict(restored, state)
    assert restored.step == 4
    assert restored.ntokens_seen == 27
    assert restored._rl_action_tokens_seen_global == 18
    assert restored._rl_terminal is False

    invalid_states = []
    bad_source = dict(state, window_source_identity="c" * 64)
    invalid_states.append((bad_source, "source identity"))
    bad_origin = dict(state, run_origin_identity_sha256="d" * 64)
    invalid_states.append((bad_origin, "run-origin identity"))
    bad_schema = dict(state, action_tokens_seen_schema="rank-local-v0")
    invalid_states.append((bad_schema, "schema"))
    bool_count = dict(state, action_tokens_seen_global=True)
    invalid_states.append((bool_count, "counter"))
    negative_count = dict(state, action_tokens_seen_global=-1)
    invalid_states.append((negative_count, "counter"))
    for candidate, expected in invalid_states:
        with pytest.raises(ValueError, match=expected):
            RLActionTrainer.load_state_dict(_bare_trainer(), candidate)


def test_terminal_trainer_cannot_export_resume_state():
    trainer = _bare_trainer()
    trainer._rl_terminal = True
    with pytest.raises(RLWindowContractError, match="failed/empty RL update"):
        RLActionTrainer.state_dict(trainer)

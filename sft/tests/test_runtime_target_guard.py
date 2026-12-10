"""Guard boundaries; the separate two-rank canary covers real TT arithmetic."""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / path) for path in (
    'model/src', 'pretrain/backends/torchtitan', 'sft/backends/torchtitan',
)]
from torchtitan.trainer import Trainer
from torchtitan.components.optimizer import ParamGroupConfig
from yuformer_sft_ext.runtime import SFTTrainer
from yuformer_sft_ext.lr import SFTLRSchedulersContainer
from yuformer_sft_ext.sft_clocked_optim import SFTClockedGuardedOptimizers


@pytest.mark.parametrize('count', [
    torch.tensor(0, dtype=torch.int64),
    torch.tensor(-1, dtype=torch.int64),
    torch.tensor(False),
    torch.tensor(0.0),
    torch.tensor(1.0),
    torch.tensor([1], dtype=torch.int64),
    torch.tensor([], dtype=torch.int64),
])
def test_invalid_global_target_count_refused_before_model_access(count):
    # Deliberately no model/optimizer: a guard bypass must fail this test.
    trainer = object.__new__(SFTTrainer)
    with pytest.raises(RuntimeError, match='positive global assistant targets'):
        trainer.forward_backward_step(
            input_dict={}, labels=torch.empty(0, dtype=torch.int64),
            global_valid_tokens=count,
        )
    assert not getattr(trainer, '_sft_global_target_guard_checked', False)


def test_next_update_cannot_reuse_previous_positive_target_guard(monkeypatch):
    trainer = object.__new__(SFTTrainer)
    trainer._sft_global_target_guard_checked = True
    model = torch.nn.Sequential(torch.nn.LayerNorm(2), torch.nn.Linear(2, 1))
    optimizer = SFTClockedGuardedOptimizers.Config(
        implementation="for-loop",
        param_groups=[ParamGroupConfig(
            pattern=r".*", optimizer_name="AdamW",
            optimizer_kwargs={"lr": 0.01, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01},
        )],
    ).build(model_parts=[model])
    scheduler = SFTLRSchedulersContainer.Config(
        total_steps=2, warmup_steps=1, min_lr_factor=0.1,
    ).build(optimizers=optimizer, training_steps=2)
    # TT increments self.step before train_step. This is the valid first-update
    # Trainer/scheduler clock that must pass the production LR preflight.
    trainer.step = 1
    trainer.device = torch.device("cpu")
    trainer.optimizers = optimizer
    trainer.lr_schedulers = scheduler
    trainer._sft_terminal = False
    trainer._sft_checkpoint_poisoned = False
    calls = []

    def stock_step_fixture(self, iterator):
        calls.append(iterator)
        return self.forward_backward_step(
            input_dict={}, labels=torch.empty(0, dtype=torch.int64),
            global_valid_tokens=torch.tensor(0, dtype=torch.int64),
        )

    # Lifecycle unit control only; no numerical/Trainer parity claim here.
    monkeypatch.setattr(Trainer, 'train_step', stock_step_fixture)
    batches = iter(())
    with pytest.raises(RuntimeError, match='positive global assistant targets'):
        trainer.train_step(batches)
    assert calls == [batches]
    assert not trainer._sft_global_target_guard_checked
    assert trainer._sft_terminal

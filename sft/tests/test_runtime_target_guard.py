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
from yuformer_sft_ext.runtime import SFTTrainer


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

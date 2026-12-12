"""Source-only regression for the native TT train_step zero-local-target metric case.

Run only in the isolated, identity-pinned SFT TorchTitan fork after applying the
single-branch candidate patch. This invokes native Trainer.train_step and the
SFTTrainer.forward_backward_step override, but bypasses the heavy constructor,
model/FSDP construction, real dataloader, and process group. Two-rank reductions
are deterministic monkeypatches; this is not NCCL or full-constructor coverage.
"""
import torch
import pytest

import torchtitan.trainer as tt
from torchtitan.trainer import Trainer
from yuformer_sft_ext.runtime import SFTTrainer


class _ParallelDims:
    dp_enabled = True
    dp_cp_enabled = True
    pp_enabled = False
    cp_enabled = False
    ep_enabled = False

    def get_mesh(self, name):
        assert name == "batch"
        return object()

    def get_optional_mesh(self, name):
        assert name in ("pp", "loss")
        return object()


class _Optimizer:
    def __init__(self):
        self.zero_calls = self.step_calls = 0

    def zero_grad(self, **kwargs):
        self.zero_calls += 1

    def step(self):
        self.step_calls += 1


class _Scheduler:
    def __init__(self):
        self.step_calls = 0

    def get_metrics(self):
        return {}

    def step(self):
        self.step_calls += 1


class _Metrics:
    def __init__(self):
        self.logged = None

    def should_log(self, step):
        return True

    def log(self, *args, **kwargs):
        self.logged = (args, kwargs)


class _Checkpointer:
    def maybe_wait_for_staging(self):
        pass


class _Model:
    def parameters(self):
        return iter(())


class _Config:
    class training:
        disable_cuda_graphs = True
        max_norm = 1.0

    class parallelism:
        spmd_backend = "partial_dtensor"


def _bare_sft_trainer():
    trainer = object.__new__(SFTTrainer)
    trainer.step = 1
    trainer.device = torch.device("cpu")
    trainer.model_parts = [_Model()]
    trainer.parallel_dims = _ParallelDims()
    trainer.gradient_accumulation_steps = 2
    trainer.num_pipeline_parallel_microbatches = 1
    trainer.ntokens_seen = 4
    trainer.config = _Config()
    trainer.optimizers = _Optimizer()
    trainer.lr_schedulers = _Scheduler()
    trainer.metrics_processor = _Metrics()
    trainer.checkpointer = _Checkpointer()
    trainer.model_config = None
    trainer._sft_global_target_guard_checked = False
    # Rank 0's two local microbatches have no assistant targets. The fake
    # forward/backward returns local CE sum / global target count, as TT expects.
    trainer.fwd_bwd_fn = lambda inputs, labels, global_n, extra: (
        torch.tensor(float((labels != -100).sum()) * 2.0,
                     requires_grad=True) / global_n
    )
    return trainer


def test_native_train_step_zero_local_targets_is_max_neutral(monkeypatch):
    trainer = _bare_sft_trainer()
    reductions = {"max_inputs": []}

    def sum_tensor(value, mesh):
        # The other rank contributes two valid targets.
        return torch.tensor(2, dtype=value.dtype, device=value.device)

    def dist_sum(value, mesh):
        # local accumulated loss is 0; remote summed loss is 2 / global 2 = 1
        return value + 1.0 if value.dtype.is_floating_point else value + 4

    def dist_max(value, mesh):
        reductions["max_inputs"].append(value.detach().clone())
        return torch.maximum(value, torch.tensor(2.0, device=value.device))

    monkeypatch.setattr(tt.dist_utils, "dist_sum_tensor", sum_tensor)
    monkeypatch.setattr(tt.dist_utils, "dist_sum", dist_sum)
    monkeypatch.setattr(tt.dist_utils, "dist_max", dist_max)
    monkeypatch.setattr(tt.dist_utils, "clip_grad_norm_",
                        lambda *a, **k: torch.tensor(0.5))
    monkeypatch.setattr(tt.sl, "log_trace_span", lambda *a, **k: _NullContext())
    monkeypatch.setattr(tt.sl, "log_trace_scalar", lambda *a, **k: None)

    ignored = torch.full((1, 2), -100, dtype=torch.long)
    batch = ({"input": torch.zeros((1, 2), dtype=torch.long)}, ignored)
    Trainer.train_step(trainer, iter((batch, batch)))

    assert trainer.metrics_processor.logged is not None
    args, _ = trainer.metrics_processor.logged
    assert args[1] == pytest.approx(1.0)  # globally summed CE / global targets
    assert args[2] == pytest.approx(2.0)  # max(remote rank mean, local neutral zero)
    assert len(reductions["max_inputs"]) == 1
    assert torch.isfinite(reductions["max_inputs"][0])
    assert reductions["max_inputs"][0].item() == 0.0
    assert trainer.optimizers.step_calls == trainer.lr_schedulers.step_calls == 1


def test_sft_global_zero_target_guard_stops_before_forward(monkeypatch):
    trainer = _bare_sft_trainer()
    called = []
    trainer.fwd_bwd_fn = lambda *a: called.append(True)
    with pytest.raises(RuntimeError, match="positive global assistant targets"):
        SFTTrainer.forward_backward_step(
            trainer,
            input_dict={"input": torch.zeros((1, 2), dtype=torch.long)},
            labels=torch.full((1, 2), -100, dtype=torch.long),
            global_valid_tokens=torch.tensor(0, dtype=torch.int64),
        )
    assert called == []


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

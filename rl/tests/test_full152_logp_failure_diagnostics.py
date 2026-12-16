import json
from types import SimpleNamespace

import pytest
import torch

from yuformer_rl_ext import full152_native_callbacks as callbacks


@pytest.mark.parametrize("failure", ["numeric", "scoring_exception", "peer"])
def test_actual_window_failure_retains_safe_rank_diagnostics(monkeypatch, capsys, failure):
    trainer = SimpleNamespace(
        device=torch.device("cpu"), model_parts=[object()],
        config=SimpleNamespace(action_objective=SimpleNamespace(kl_beta=0.0)),
    )
    monkeypatch.setattr(callbacks, "_LOCAL_TRAINER", trainer)
    calls = []

    def score(actor, response_ids):
        calls.append(actor)
        if failure == "scoring_exception":
            raise ValueError("private sample text must never appear in diagnostics")
        return (-1.2,) if failure == "numeric" else (-1.0,)

    monkeypatch.setattr(callbacks, "_score_response", score)

    def vote(tensor, *, op):
        tensor.fill_(1)

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    row = SimpleNamespace(response_ids=(42,), behavior_logprobs=(-1.0,))
    with pytest.raises(RuntimeError, match="parity failed collectively"):
        callbacks.window_builder(groups=[(row, row)], dp_rank=3, dp_world_size=8,
            gradient_accumulation_steps=1, local_batch_size=2, seq_len=64)
    raw = capsys.readouterr().out
    report = json.loads(raw)
    assert len(calls) == 2
    assert report["dp_rank"] == 3 and report["comparison_error_count"] == 2
    assert report["scoring_attempt_count"] == 2
    assert report["max_abs_limit"] == 0.05 and report["mean_abs_limit"] == 0.01
    assert "private sample text" not in raw and "response_ids" not in raw
    if failure == "scoring_exception":
        assert report["scoring_exception_counts"] == {"ValueError": 2}
        assert report["max_abs_error"] is None and report["nonfinite_error_count"] == 2
    else:
        assert report["scoring_exception_counts"] == {}
        assert report["max_abs_error"] == pytest.approx(0.2 if failure == "numeric" else 0.0)
        assert report["local_failed"] is (failure == "numeric")

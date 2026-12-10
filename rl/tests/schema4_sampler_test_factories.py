"""Tiny CPU-only source-bound factories used by the C2 unrun integration canary."""
from __future__ import annotations

from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.durable_rollouts import DispatchLimits, Limits, RolloutJournal


def worker_journal_factory(config: dict) -> RolloutJournal:
    """Open the existing schema-v4 journal as a non-coordinator worker."""
    payload = dict(config)
    directory = payload.pop("directory")
    payload["limits"] = Limits(**payload["limits"])
    payload["dispatch_limits"] = DispatchLimits(**payload["dispatch_limits"])
    payload["workers"] = tuple(payload["workers"])
    payload["coordinator"] = False
    return RolloutJournal(directory, **payload)


def worker_model_factory(config: dict) -> YuFormerModel:
    return YuFormerModel(ModelConfig(**config)).eval()


def prompt_resolver(prompt_id: str):
    if not prompt_id.startswith("tiny-prompt-"):
        raise ValueError("unregistered synthetic prompt ID")
    return (1, 2)


def reward_function(prompt_id: str, response_ids, terminated: bool) -> float:
    # Synthetic action-derived fixture reward only; this is not STEM truth.
    return float(int(response_ids[0]) & 1)

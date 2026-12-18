"""Narrow full-size live-model checks for the diagnostic profile."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PARAMETER_COUNT = 1_516_600_064
PRESET = "supported-16k"


def _semantic_sha(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def check_full152_live_model(trainer, model_config_path: str, *,
        expected_effective_model_config_sha256: str) -> int:
    """Check actual Trainer parts; never instantiate a full model on CPU."""
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig
    import torch

    config = ModelConfig.from_preset(PRESET, Path(model_config_path))
    if _semantic_sha(config.to_dict()) != expected_effective_model_config_sha256:
        raise RuntimeError("E_FULL152_EFFECTIVE_MODEL_CONFIG")
    parts = getattr(trainer, "model_parts", None)
    if type(parts) is not list or not parts:
        raise RuntimeError("E_FULL152_MODEL_PARTS")
    count = 0
    for part in parts:
        for parameter in part.parameters():
            n = parameter.numel()
            if type(n) is not int or n < 0:
                raise RuntimeError("E_FULL152_PARAMETER_SHAPE")
            count += n
            if parameter.dtype is not torch.float32:
                raise RuntimeError("E_FULL152_PARAMETER_DTYPE")
    if count != PARAMETER_COUNT:
        raise RuntimeError("E_FULL152_PARAMETER_COUNT")
    return count


def assert_full152_trainer_config(config, *, run_intent: str) -> None:
    """Enforce fixed dtype, HSDP, and phase-aware load policy."""
    p = getattr(config, "parallelism", None)
    training = getattr(config, "training", None)
    checkpoint = getattr(config, "checkpoint", None)
    objective = getattr(config, "action_objective", None)
    scheduler = getattr(config, "lr_scheduler", None)
    if run_intent not in {"new_run", "same_run_resume"}:
        raise ValueError("E_FULL152_RUN_INTENT")
    if (training is None or training.steps != 2 or training.seq_len != 64
            or training.local_batch_size != 2 or training.global_batch_size != 16
            or training.max_norm != 1.0 or training.dtype != "float32"
            or training.mixed_precision_param != "bfloat16"
            or training.mixed_precision_reduce != "float32"
            or p is None or p.data_parallel_replicate_degree != 2
            or p.data_parallel_shard_degree != 4 or p.tensor_parallel_degree != 1
            or p.context_parallel_degree != 1 or p.pipeline_parallel_degree != 1
            or p.expert_parallel_degree != 1 or p.spmd_backend != "partial_dtensor"
            or checkpoint is None
            or checkpoint.initial_load_model_only is not (run_intent == "new_run")
            or (run_intent == "same_run_resume" and checkpoint.initial_load_path is not None)
            or (run_intent == "new_run" and (type(checkpoint.initial_load_path) is not str
                or not Path(checkpoint.initial_load_path).is_absolute()))
            or checkpoint.last_save_model_only is not False
            or checkpoint.interval != 1 or checkpoint.async_mode != "disabled"
            or scheduler is None or scheduler.total_steps != 2
            or objective is None or objective.kl_beta != 0.0):
        raise ValueError("E_FULL152_PROFILE_POLICY")

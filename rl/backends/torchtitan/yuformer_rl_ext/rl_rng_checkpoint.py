"""Rank-owned RNG checkpoint state for the pinned TorchTitan DCP manager.

This adapter is intentionally separate from RLActionTrainer: it registers a
Stateful entry in the real CheckpointManager state map and restores RNG only
after the manager has completed the full DCP load.
"""
from __future__ import annotations

from dataclasses import dataclass
import pickle
import re
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.api import CheckpointException

from yuformer_ext.checkpoint import YuFormerCheckpointManager
from yuformer_ext.runtime import capture_rng, restore_rng

_RNG_SCHEMA = "yuformer-rl-rank-rng-v1"
_RNG_KEY = "rl_rank_rng"
_RNG_FIELDS = {"python", "numpy", "torch_cpu", "torch_cuda"}
_MAX_RANK_PAYLOAD = 4 * 1024 * 1024
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _topology(trainer) -> dict[str, int]:
    parallel = trainer.config.parallelism
    names = (
        "data_parallel_replicate_degree",
        "data_parallel_shard_degree",
        "tensor_parallel_degree",
        "context_parallel_degree",
        "pipeline_parallel_degree",
        "expert_parallel_degree",
    )
    result = {name: getattr(parallel, name, 1) for name in names}
    if any(type(value) is not int or value < 1 for value in result.values()):
        raise ValueError("RL RNG checkpoint topology must contain positive integer degrees")
    result["world_size"] = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    if result["world_size"] != result["data_parallel_replicate_degree"] * result["data_parallel_shard_degree"]:
        raise ValueError("RL RNG checkpoint world size differs from the configured DP topology")
    if any(result[name] != 1 for name in (
        "tensor_parallel_degree", "context_parallel_degree",
        "pipeline_parallel_degree", "expert_parallel_degree",
    )):
        raise ValueError("RL RNG checkpoint supports only the qualified DP/FSDP2 topology")
    return result


def _identity(trainer) -> dict[str, Any]:
    config = trainer.config
    rl_id = config.rl_identity
    source_id = config.window_source_identity
    if (not isinstance(rl_id, str) or not _SHA256.fullmatch(rl_id)
            or not isinstance(source_id, str) or not _SHA256.fullmatch(source_id)):
        raise ValueError("RL RNG checkpoint identities are malformed")
    return {
        "rl_identity": rl_id,
        "window_source_identity": source_id,
        "topology": _topology(trainer),
    }


def _validate_rng_mapping(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != _RNG_FIELDS:
        raise ValueError("RL checkpoint RNG fields are missing or unknown")
    # The library restore functions perform detailed implementation-specific
    # validation. Reject obviously malformed entries before attempting restore.
    if not isinstance(value["python"], tuple):
        raise ValueError("Python RNG state is malformed")
    numpy_state = value["numpy"]
    if (not isinstance(numpy_state, tuple) or len(numpy_state) != 5
            or not isinstance(numpy_state[1], np.ndarray)
            or numpy_state[1].dtype != np.dtype("uint32") or numpy_state[1].ndim != 1):
        raise ValueError("NumPy RNG state is malformed")
    for key in ("torch_cpu", "torch_cuda"):
        state = value[key]
        if state is not None and (not isinstance(state, torch.Tensor) or state.dtype != torch.uint8 or state.ndim != 1):
            raise ValueError(f"{key} RNG state is malformed")
    if value["torch_cpu"] is None:
        raise ValueError("Torch CPU RNG state is required")


def _validate_identity(value: dict[str, Any]) -> None:
    if set(value) != {"rl_identity", "window_source_identity", "topology"}:
        raise ValueError("RL RNG checkpoint identity fields are malformed")
    if (not isinstance(value["rl_identity"], str) or not _SHA256.fullmatch(value["rl_identity"])
            or not isinstance(value["window_source_identity"], str)
            or not _SHA256.fullmatch(value["window_source_identity"])):
        raise ValueError("RL RNG checkpoint source identities are malformed")
    topology = value["topology"]
    expected = {
        "data_parallel_replicate_degree", "data_parallel_shard_degree",
        "tensor_parallel_degree", "context_parallel_degree",
        "pipeline_parallel_degree", "expert_parallel_degree", "world_size",
    }
    if not isinstance(topology, dict) or set(topology) != expected:
        raise ValueError("RL RNG checkpoint topology fields are malformed")
    if any(type(topology[key]) is not int or topology[key] < 1 for key in expected):
        raise ValueError("RL RNG checkpoint topology values are malformed")
    if topology["world_size"] != topology["data_parallel_replicate_degree"] * topology["data_parallel_shard_degree"]:
        raise ValueError("RL RNG checkpoint topology/world size is inconsistent")


class _RankRNGState:
    """One identical DCP payload containing every rank's own RNG state."""

    def __init__(self, trainer):
        self.trainer = trainer
        self._pending: dict[str, Any] | None = None
        self._pending_error: str | None = None

    def state_dict(self) -> dict[str, Any]:
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        local = None
        local_error = None
        try:
            cuda_device = torch.cuda.current_device() if torch.cuda.is_available() else None
            if cuda_device is not None:
                model_cuda_devices = {
                    parameter.device.index
                    for part in self.trainer.model_parts
                    for parameter in part.parameters()
                    if parameter.device.type == "cuda"
                }
                if model_cuda_devices and model_cuda_devices != {cuda_device}:
                    raise ValueError("RL Trainer parameters span devices beyond the rank-local CUDA RNG")
            local = {
                "rank": rank,
                "identity": _identity(self.trainer),
                "trainer_step": self.trainer.step,
                "cuda_device": cuda_device,
                "rng": capture_rng(),
            }
            _validate_rng_mapping(local["rng"])
        except Exception as exc:
            local_error = type(exc).__name__
        envelope = {"rank": rank, "error": local_error, "row": local}
        envelopes: list[Any] = [None] * world
        if world == 1:
            envelopes[0] = envelope
        else:
            dist.all_gather_object(envelopes, envelope)
        if any(not isinstance(item, dict) or item.get("error") is not None for item in envelopes):
            raise RuntimeError("rank-local RNG capture failed on at least one rank")
        rows = [item["row"] for item in envelopes]
        if len(rows) != world:
            raise ValueError("RL RNG all-gather returned an invalid world size")
        identity = rows[0]["identity"]
        step = rows[0]["trainer_step"]
        for expected_rank, row in enumerate(rows):
            if (type(row["rank"]) is not int or row["rank"] != expected_rank
                    or row["identity"] != identity or type(row["trainer_step"]) is not int
                    or row["trainer_step"] != step
                    or (row["cuda_device"] is not None and type(row["cuda_device"]) is not int)
                    or ((row["cuda_device"] is None) != (row["rng"]["torch_cuda"] is None))):
                raise ValueError("RL RNG rank identity, Trainer step, or CUDA state differs across ranks")
        return {
            "schema": _RNG_SCHEMA,
            "identity": identity,
            "rank_states": pickle.dumps(rows, protocol=4),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        # DCP invokes each Stateful.load_state_dict as part of the global load.
        # Defer rank-local errors until the manager's post-load collective fence.
        self._pending = None
        self._pending_error = None
        try:
            if not isinstance(state, dict) or set(state) != {"schema", "identity", "rank_states"}:
                raise ValueError("RL RNG checkpoint envelope is malformed")
            current_identity = _identity(self.trainer)
            saved_identity = state["identity"]
            if (state["schema"] != _RNG_SCHEMA or not isinstance(saved_identity, dict)
                    or set(saved_identity) != set(current_identity)):
                raise ValueError("RL RNG checkpoint schema is invalid")
            _validate_identity(saved_identity)
            # Trainer.step may not yet have been restored by DCP. Compare only
            # stable config/topology fields here; validate step after super._load.
            if {k: saved_identity.get(k) for k in current_identity} != current_identity:
                raise ValueError("RL RNG checkpoint source identity or topology differs")
            payload = state["rank_states"]
            if not isinstance(payload, bytes) or len(payload) > _MAX_RANK_PAYLOAD:
                raise ValueError("RL RNG checkpoint payload is malformed or exceeds its size bound")
            rows = pickle.loads(payload)
            world = current_identity["topology"]["world_size"]
            if not isinstance(rows, list) or len(rows) != world:
                raise ValueError("RL RNG checkpoint world size differs; reshard is not supported")
            for expected_rank, row in enumerate(rows):
                if (not isinstance(row, dict)
                        or set(row) != {"rank", "identity", "trainer_step", "cuda_device", "rng"}
                        or type(row["rank"]) is not int or row["rank"] != expected_rank
                        or row["identity"] != saved_identity
                        or type(row["trainer_step"]) is not int or row["trainer_step"] < 0
                        or (row["cuda_device"] is not None and type(row["cuda_device"]) is not int)):
                    raise ValueError("RL RNG checkpoint rank rows are missing, reordered, or stale")
                _validate_identity(row["identity"])
                _validate_rng_mapping(row["rng"])
                if (row["cuda_device"] is None) != (row["rng"]["torch_cuda"] is None):
                    raise ValueError("RL checkpoint CUDA device and RNG state are inconsistent")
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            self._pending = {"row": rows[rank], "identity": saved_identity}
        except Exception as exc:
            self._pending_error = type(exc).__name__

    def restore_after_dcp(self) -> None:
        local_error = self._pending_error
        if local_error is None:
            try:
                if self._pending is None:
                    raise ValueError("MissingRNGState")
                row = self._pending["row"]
                current_cuda = torch.cuda.current_device() if torch.cuda.is_available() else None
                if (type(self.trainer.step) is not int or row["trainer_step"] != self.trainer.step
                        or row["identity"] != _identity(self.trainer) or row["cuda_device"] != current_cuda):
                    raise ValueError("TrainerIdentityStepOrDeviceMismatch")
                restore_rng(row["rng"])
            except Exception as exc:
                local_error = type(exc).__name__
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        errors = [None] * world
        if world == 1:
            errors[0] = local_error
        else:
            dist.all_gather_object(errors, local_error)
        self._pending = None
        self._pending_error = None
        if any(error is not None for error in errors):
            raise RuntimeError("rank-local RNG restore failed; discard this Trainer and restore prior checkpoint")


class RLActionCheckpointManager(YuFormerCheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(YuFormerCheckpointManager.Config):
        pass

    def __init__(self, config, *, states, **kwargs):
        trainer = states.get("train_state")
        if trainer is None or not hasattr(trainer, "config"):
            raise TypeError("RL checkpoint manager requires an RL trainer train_state/config")
        self._rl_rng_state = _RankRNGState(trainer)
        self._rl_rng_model_only = False
        self._poisoned = False
        if _RNG_KEY in states:
            raise ValueError("checkpoint state key rl_rank_rng is reserved")
        states[_RNG_KEY] = self._rl_rng_state
        super().__init__(config=config, states=states, **kwargs)

    def _states_to_load(self, model_only: bool):
        self._rl_rng_model_only = bool(model_only)
        return super()._states_to_load(model_only)

    def _save(self, curr_step: int, last_step: bool = False) -> bool:
        trainer = self.states.get("train_state")
        if self._poisoned or (trainer is not None and getattr(trainer, "_rl_terminal", False)):
            raise RuntimeError("RL checkpoint manager/Trainer is terminal after a failed update or restore")
        try:
            return super()._save(curr_step, last_step=last_step)
        except (KeyboardInterrupt, SystemExit):
            self._poison()
            raise
        except BaseException:
            self._poison()
            raise

    def _poison(self) -> None:
        self._poisoned = True
        trainer = self.states.get("train_state")
        if trainer is not None and hasattr(trainer, "_rl_terminal"):
            trainer._rl_terminal = True

    def _load(self, step: int = -1) -> bool:
        trainer = self.states.get("train_state")
        if self._poisoned or (trainer is not None and getattr(trainer, "_rl_terminal", False)):
            raise RuntimeError("RL checkpoint manager/Trainer is terminal; construct a fresh process/Trainer")
        self._rl_rng_state._pending = None
        self._rl_rng_state._pending_error = None
        self._rl_rng_model_only = False
        local_exception = None
        local_error = None
        loaded = False
        try:
            loaded = super()._load(step)
        except (KeyboardInterrupt, SystemExit):
            self._poison()
            raise
        except BaseException as exc:
            local_exception = exc
            local_error = type(exc).__name__

        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        outcomes = [None] * world
        local_outcome = (local_error, loaded)
        if world == 1:
            outcomes[0] = local_outcome
        else:
            dist.all_gather_object(outcomes, local_outcome)
        if any(item[0] is not None for item in outcomes) or any(item[1] != outcomes[0][1] for item in outcomes):
            self._poison()
            if isinstance(local_exception, CheckpointException):
                raise local_exception
            raise RuntimeError("RL DCP restore failed or differed across ranks") from local_exception

        try:
            if loaded and not self._rl_rng_model_only:
                self._rl_rng_state.restore_after_dcp()
            return loaded
        except (KeyboardInterrupt, SystemExit):
            self._poison()
            raise
        except BaseException:
            self._poison()
            raise

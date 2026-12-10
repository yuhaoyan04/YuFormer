"""RL-only TorchTitan optimizer state handling for resumable AdamW clocks.

This adapter avoids a zero-LR optimizer step when materializing virgin AdamW
state for DCP. It supports the pinned TorchTitan v0.3.0/PyTorch 2.14 schema.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torchtitan.components.optimizer.utils import (
    get_flat_optim_state_dict,
    load_flat_optim_state_dict,
)
from yuformer_ext.optim import GuardedOptimizers


class RLClockedGuardedOptimizers(GuardedOptimizers):
    """Guarded AdamW container whose virgin DCP materialization is step zero."""

    @dataclass(kw_only=True, slots=True)
    class Config(GuardedOptimizers.Config):
        pass

    def __init__(self, config: Config, *, model_parts: list[torch.nn.Module]):
        self._rl_bf16_moments = config.implementation == "fused_opt_states_bf16"
        super().__init__(config, model_parts=model_parts)

    def _named_params_by_optimizer(self):
        expected: dict[int, tuple[torch.optim.Optimizer, str, torch.nn.Parameter, dict]] = {}
        names_seen: set[str] = set()
        for inner in self.optimizers:
            if not isinstance(inner, torch.optim.AdamW):
                raise TypeError("RL checkpoint adapter only supports AdamW inner optimizers")
            for group in inner.param_groups:
                names = group.get("param_names")
                params = group["params"]
                if not isinstance(names, list) or len(names) != len(params):
                    raise ValueError("AdamW param_names are required for FQN checkpoint state")
                for name, param in zip(names, params, strict=True):
                    if (not isinstance(name, str) or not name or name in names_seen
                            or not param.requires_grad or id(param) in expected):
                        raise ValueError("AdamW parameter ownership is frozen, duplicated, or invalid")
                    names_seen.add(name)
                    expected[id(param)] = (inner, name, param, group)
        model_expected = {
            id(param)
            for part in self.model_parts
            for param in part.parameters()
            if param.requires_grad
        }
        if set(expected) != model_expected:
            raise ValueError("AdamW state adapter does not cover every trainable model parameter")
        return expected

    def _classify_state(self, expected):
        owners = {parameter_id: inner for parameter_id, (inner, _name, _param, _group) in expected.items()}
        for inner in self.optimizers:
            for param, state in inner.state.items():
                owner = owners.get(id(param))
                if owner is not inner:
                    raise ValueError("AdamW state contains a foreign or stale parameter key")
                if not isinstance(state, dict) or not state:
                    raise ValueError("AdamW state contains an empty or malformed per-parameter mapping")
        flags = [param in inner.state
                 for inner, _name, param, _group in expected.values()]
        if not flags or not any(flags):
            return "virgin"
        if all(flags):
            return "complete"
        raise ValueError("partial AdamW state cannot be checkpointed or restored")

    def _materialize_virgin_state(self, expected) -> None:
        # This code creates the AdamW state tensors directly. It never invokes
        # optimizer.step(), so model parameters and their version counters are
        # untouched; zero moments are established by torch.zeros_like.
        if any(param.grad is not None for _inner, _name, param, _group in expected.values()):
            raise RuntimeError("cannot materialize checkpoint state while gradients are pending")
        parameter_versions = {id(param): param._version for _inner, _name, param, _group in expected.values()}
        expected_hooks = 1 if self._rl_bf16_moments else 0
        for inner in self.optimizers:
            hooks = getattr(inner, "_optimizer_step_pre_hooks", {})
            if len(hooks) != expected_hooks:
                raise RuntimeError("unexpected AdamW step hook prevents canonical virgin state")
            for hook in hooks.values():
                if (getattr(hook, "__name__", None) != "_bf16_state_init_hook"
                        or getattr(hook, "__module__", None) != "torchtitan.components.optimizer.optimizer"):
                    raise RuntimeError("unknown AdamW step hook prevents canonical virgin state")

        for inner, _name, param, group in expected.values():
            state = inner.state.get(param)
            if state:
                raise ValueError("refusing to rewrite an already initialized AdamW state")
            step_device = param.device if (group.get("capturable", False) or group.get("fused", False)) else torch.device("cpu")
            moment_dtype = torch.bfloat16 if self._rl_bf16_moments else param.dtype
            state = inner.state[param]
            scalar_dtype = (
                torch.float32
                if self._rl_bf16_moments or group.get("fused", False)
                else (torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32)
            )
            state["step"] = torch.zeros((), dtype=scalar_dtype, device=step_device)
            state["exp_avg"] = torch.zeros_like(param, dtype=moment_dtype, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(param, dtype=moment_dtype, memory_format=torch.preserve_format)
            if group.get("amsgrad", False):
                state["max_exp_avg_sq"] = torch.zeros_like(param, dtype=moment_dtype, memory_format=torch.preserve_format)
        if any(param._version != parameter_versions[id(param)]
               for _inner, _name, param, _group in expected.values()):
            raise RuntimeError("virgin state materialization unexpectedly modified model parameters")
        # Verify generated moment tensors are exactly zero. This scans the
        # newly allocated state once at virgin checkpoint creation; no optimizer
        # step or model-parameter copy is used.
        zero_counts = []
        for inner, _name, param, group in expected.values():
            state = inner.state[param]
            zero_counts.extend(torch.count_nonzero(state[key]) for key in (
                "exp_avg", "exp_avg_sq", *(["max_exp_avg_sq"] if group.get("amsgrad", False) else [])
            ))
        if zero_counts and bool(torch.stack(zero_counts).sum().item()):
            raise RuntimeError("virgin AdamW moments were not materialized as zero tensors")

    @staticmethod
    def _step_as_int(value: Any, label: str) -> int:
        if isinstance(value, torch.Tensor):
            if value.ndim != 0 or value.dtype == torch.bool or value.dtype.is_complex:
                raise ValueError(f"{label} must be a real scalar Adam step")
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must be a numeric Adam step")
        if not math.isfinite(float(value)) or int(value) != value or value < 0:
            raise ValueError(f"{label} must be a finite nonnegative integer Adam step")
        return int(value)

    @staticmethod
    def _local_moment_tensor(value: torch.Tensor) -> torch.Tensor:
        """Inspect only the local DTensor shard; never gather a full moment."""
        if type(value) is torch.Tensor:
            return value
        from torch.distributed.tensor import DTensor
        if not isinstance(value, DTensor):
            raise ValueError("AdamW moments must be regular tensors or DTensor shards")
        local = value.to_local()
        if not isinstance(local, torch.Tensor) or local.dtype.is_complex:
            raise ValueError("AdamW moments must be real local tensors")
        return local

    @classmethod
    def _validate_moment_values(cls, moments) -> None:
        """Check a checkpoint/live-state boundary with one host sync per device."""
        checks_by_device: dict[torch.device, list[torch.Tensor]] = {}
        with torch.no_grad():
            for _name, field, value, step in moments:
                local = cls._local_moment_tensor(value)
                checks = checks_by_device.setdefault(local.device, [])
                checks.append(torch.isfinite(local).all())
                if field in {"exp_avg_sq", "max_exp_avg_sq"}:
                    checks.append((local >= 0).all())
                if step == 0:
                    checks.append((local == 0).all())
            for checks in checks_by_device.values():
                if checks and not bool(torch.stack(checks).all().item()):
                    raise ValueError(
                        "AdamW moments must be finite, squared moments nonnegative, "
                        "and all moments zero at step zero"
                    )

    def _validate_live_state(self, expected, *, expected_epoch: int | None = None,
            validate_moments: bool = True) -> None:
        if expected_epoch is not None and (type(expected_epoch) is not int or expected_epoch < 0):
            raise ValueError("expected AdamW epoch must be a nonnegative integer")
        self._classify_state(expected)
        all_steps: set[int] = set()
        moments = []
        for inner, name, param, group in expected.values():
            state = inner.state.get(param)
            if not state:
                continue
            required = {"step", "exp_avg", "exp_avg_sq"}
            if group.get("amsgrad", False):
                required.add("max_exp_avg_sq")
            if set(state) != required:
                raise ValueError(f"AdamW state fields differ from the supported schema for {name}")
            moment_dtype = torch.bfloat16 if self._rl_bf16_moments else param.dtype
            step_tensor = state["step"]
            expected_step_dtype = (
                torch.float32
                if self._rl_bf16_moments or group.get("fused", False)
                else (torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32)
            )
            expected_step_device = (
                param.device
                if group.get("capturable", False) or group.get("fused", False)
                else torch.device("cpu")
            )
            if (not isinstance(step_tensor, torch.Tensor) or step_tensor.dtype != expected_step_dtype
                    or step_tensor.device != expected_step_device):
                raise ValueError(f"AdamW step dtype/device differs from the supported schema for {name}")
            step = self._step_as_int(state["step"], f"AdamW step for {name}")
            all_steps.add(step)
            if expected_epoch is not None and step != expected_epoch:
                raise ValueError(f"AdamW step for {name} differs from scheduler epoch")
            for field in required - {"step"}:
                value = state[field]
                if (not isinstance(value, torch.Tensor) or value.shape != param.shape
                        or value.dtype != moment_dtype or value.device != param.device):
                    raise ValueError(f"AdamW moment shape or dtype differs from the supported schema for {name}")
                if validate_moments:
                    moments.append((name, field, value, step))
        if len(all_steps) > 1:
            raise ValueError("AdamW parameter step clocks disagree")
        if expected_epoch is not None and not all_steps and expected_epoch != 0:
            raise ValueError("empty AdamW state is valid only at scheduler epoch zero")
        if validate_moments:
            self._validate_moment_values(moments)

    def validate_rl_clock(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("expected AdamW epoch must be a nonnegative integer")
        expected = self._named_params_by_optimizer()
        self._validate_live_state(expected, expected_epoch=epoch)

    def _validate_flat_state(self, state_dict, expected) -> None:
        owned_keys: set[str] = set()
        moments = []
        for _inner, name, param, group in expected.values():
            required = {"step", "exp_avg", "exp_avg_sq"}
            if group.get("amsgrad", False):
                required.add("max_exp_avg_sq")
            for field in required:
                key = f"state.{name}.{field}"
                if key not in state_dict:
                    raise ValueError(f"checkpoint misses required AdamW state {key}")
                owned_keys.add(key)
                value = state_dict[key]
                if field == "step":
                    step_dtype = (
                        torch.float32
                        if self._rl_bf16_moments or group.get("fused", False)
                        else (torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32)
                    )
                    step_device = (
                        param.device
                        if group.get("capturable", False) or group.get("fused", False)
                        else torch.device("cpu")
                    )
                    if (not isinstance(value, torch.Tensor) or value.ndim != 0
                            or value.dtype != step_dtype or value.device != step_device):
                        raise ValueError(f"serialized AdamW step dtype/device/schema is invalid for {name}")
                    self._step_as_int(value, key)
                else:
                    moment_dtype = torch.bfloat16 if self._rl_bf16_moments else param.dtype
                    if (not isinstance(value, torch.Tensor) or value.shape != param.shape
                            or value.dtype != moment_dtype or value.device != param.device):
                        raise ValueError(f"serialized AdamW moment dtype/device/shape is invalid for {name}")

            for field, current in group.items():
                if field in {"params", "param_names"}:
                    continue
                key = f"param_groups.{name}.{field}"
                if key not in state_dict:
                    raise ValueError(f"checkpoint misses optimizer group field {key}")
                owned_keys.add(key)
                loaded = state_dict[key]
                if field == "lr":
                    if isinstance(loaded, torch.Tensor):
                        if (loaded.ndim != 0 or loaded.dtype == torch.bool
                                or loaded.dtype.is_complex):
                            raise ValueError(f"serialized optimizer LR must be a real scalar for {name}")
                        lr_value = float(loaded.item())
                    elif (isinstance(loaded, bool)
                          or not isinstance(loaded, (int, float))):
                        raise ValueError(f"serialized optimizer LR must be a real scalar for {name}")
                    else:
                        lr_value = float(loaded)
                    if not math.isfinite(lr_value) or lr_value < 0:
                        raise ValueError(f"serialized optimizer LR must be finite and nonnegative for {name}")
                elif loaded != current:
                    raise ValueError(f"serialized optimizer recipe field {field} differs for {name}")
            step_key = f"state.{name}.step"
            step = self._step_as_int(state_dict[step_key], step_key)
            for field in required - {"step"}:
                moments.append((name, field, state_dict[f"state.{name}.{field}"], step))
        if set(state_dict) != owned_keys:
            raise ValueError("checkpoint contains unknown, missing, or stale flattened AdamW state keys")
        self._validate_moment_values(moments)

    def state_dict(self) -> dict[str, Any]:
        expected = self._named_params_by_optimizer()
        state_kind = self._classify_state(expected)
        if state_kind == "virgin":
            self._materialize_virgin_state(expected)
        # Validate structure/clocks here; the flattened outbound snapshot is
        # scanned once below, avoiding a second full moment pass per save.
        self._validate_live_state(expected, validate_moments=False)
        flat: dict[str, Any] = {}
        for inner in self.optimizers:
            flat.update(get_flat_optim_state_dict(inner))
        self._validate_flat_state(flat, expected)
        # The virgin values and live tensors above are constructed independently
        # of flat-dict aliasing. Verify that flat serialization exposes step 0.
        if state_kind == "virgin":
            for _inner, name, _param, _group in expected.values():
                key = f"state.{name}.step"
                if key not in flat or self._step_as_int(flat[key], key) != 0:
                    raise ValueError("flat DCP state did not retain canonical virgin step zero")
        return flat

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        expected = self._named_params_by_optimizer()
        state_kind = self._classify_state(expected)
        # Validate every owned flat entry before mutating any inner optimizer.
        self._validate_flat_state(state_dict, expected)
        if state_kind == "virgin":
            self._materialize_virgin_state(expected)
        for inner in self.optimizers:
            load_flat_optim_state_dict(inner, state_dict)
        self._validate_live_state(expected)

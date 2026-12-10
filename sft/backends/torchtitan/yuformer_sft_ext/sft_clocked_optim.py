"""SFT-only TorchTitan optimizer state handling for resumable AdamW clocks.

This adapter avoids a zero-LR optimizer step when materializing virgin AdamW
state for DCP. It supports the pinned TorchTitan v0.3.0/PyTorch 2.14 schema.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from torchtitan.components.optimizer.utils import (
    get_flat_optim_state_dict,
    load_flat_optim_state_dict,
)
from yuformer_ext.optim import GuardedOptimizers
from yuformer_sft_ext.lr import actual_update_factor


class SFTClockedGuardedOptimizers(GuardedOptimizers):
    """Guarded AdamW container whose virgin DCP materialization is step zero."""

    @dataclass(kw_only=True, slots=True)
    class Config(GuardedOptimizers.Config):
        pass

    def __init__(self, config: Config, *, model_parts: list[torch.nn.Module]):
        self._sft_bf16_moments = config.implementation == "fused_opt_states_bf16"
        super().__init__(config, model_parts=model_parts)

    def _named_params_by_optimizer(self):
        expected: dict[int, tuple[torch.optim.Optimizer, str, torch.nn.Parameter, dict]] = {}
        names_seen: set[str] = set()
        for inner in self.optimizers:
            if not isinstance(inner, torch.optim.AdamW):
                raise TypeError("SFT checkpoint adapter only supports AdamW inner optimizers")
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
        expected_hooks = 1 if self._sft_bf16_moments else 0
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
            moment_dtype = torch.bfloat16 if self._sft_bf16_moments else param.dtype
            state = inner.state[param]
            scalar_dtype = (
                torch.float32
                if self._sft_bf16_moments or group.get("fused", False)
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
    def _local_tensor(value, label: str) -> torch.Tensor:
        if isinstance(value, DTensor):
            value = value.to_local()
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{label} must be a Tensor or DTensor")
        return value

    @staticmethod
    def _record_moment_integrity(checks, value: torch.Tensor, *, field: str, step: int) -> None:
        local = SFTClockedGuardedOptimizers._local_tensor(value, field)
        valid = torch.isfinite(local).all()
        if field in {"exp_avg_sq", "max_exp_avg_sq"}:
            valid = valid & (local >= 0).all()
        if step == 0:
            valid = valid & (local == 0).all()
        checks.setdefault(local.device, []).append(valid)

    @staticmethod
    def _finish_moment_integrity(checks) -> None:
        # Aggregate device-local scalar flags and synchronize once per device,
        # rather than calling .item() for every model parameter or gathering a
        # full DTensor across ranks.
        for flags in checks.values():
            if flags and not bool(torch.stack(flags).all().item()):
                raise ValueError("AdamW moments are nonfinite, negative variance, or nonzero at step zero")

    def _validate_live_state(self, expected, *, expected_epoch: int | None = None) -> None:
        if expected_epoch is not None and (type(expected_epoch) is not int or expected_epoch < 0):
            raise ValueError("expected AdamW epoch must be a nonnegative integer")
        self._classify_state(expected)
        all_steps: set[int] = set()
        moment_checks = {}
        for inner, name, param, group in expected.values():
            state = inner.state.get(param)
            if not state:
                continue
            required = {"step", "exp_avg", "exp_avg_sq"}
            if group.get("amsgrad", False):
                required.add("max_exp_avg_sq")
            if set(state) != required:
                raise ValueError(f"AdamW state fields differ from the supported schema for {name}")
            param_local = self._local_tensor(param, f"parameter {name}")
            moment_dtype = torch.bfloat16 if self._sft_bf16_moments else param_local.dtype
            for field in required - {"step"}:
                value = state[field]
                moment = self._local_tensor(value, f"AdamW moment {name}.{field}")
                if (moment.shape != param_local.shape or moment.dtype != moment_dtype
                        or moment.device != param_local.device):
                    raise ValueError(f"AdamW moment shape or dtype differs from the supported schema for {name}")
                self._record_moment_integrity(moment_checks, moment, field=field,
                                              step=self._step_as_int(state["step"], f"AdamW step for {name}"))
            step_tensor = state["step"]
            expected_step_dtype = (
                torch.float32
                if self._sft_bf16_moments or group.get("fused", False)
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
        self._finish_moment_integrity(moment_checks)
        if len(all_steps) > 1:
            raise ValueError("AdamW parameter step clocks disagree")
        if expected_epoch is not None and not all_steps and expected_epoch != 0:
            raise ValueError("empty AdamW state is valid only at scheduler epoch zero")

    @staticmethod
    def _scalar_number(value, label: str) -> float:
        if isinstance(value, torch.Tensor):
            if value.ndim != 0 or value.dtype == torch.bool or value.dtype.is_complex:
                raise ValueError(f"{label} must be a real scalar")
            number = float(value.detach().item())
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must be a real scalar")
        else:
            number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{label} must be finite")
        return number

    @staticmethod
    def _same_lr(actual, expected, label: str) -> None:
        # Keep the schedule multiplication in the original scalar/tensor dtype;
        # in particular, do not convert a float32 Tensor base LR to Python float
        # before multiplying by a non-binary warmup factor.
        if isinstance(expected, torch.Tensor):
            if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
                    or actual.dtype != expected.dtype or actual.device != expected.device
                    or not torch.equal(actual, expected)):
                raise ValueError(f"{label} differs from the exact SFT scheduled LR")
        elif isinstance(actual, torch.Tensor):
            raise ValueError(f"{label} scalar representation differs from SFT schedule")
        elif isinstance(actual, bool) or not isinstance(actual, (int, float)):
            raise ValueError(f"{label} must be a real scalar")
        elif float(actual) != float(expected):
            raise ValueError(f"{label} differs from the exact SFT scheduled LR")

    def validate_sft_lrs(self, epoch: int, scheduler_container) -> None:
        """Cheap per-update check of the real SFT LambdaLR and all live group LRs."""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("expected SFT schedule epoch must be a nonnegative integer")
        scheduler_state = scheduler_container.state_dict()
        if type(scheduler_state.get("last_epoch")) is not int or scheduler_state["last_epoch"] != epoch:
            raise ValueError("SFT Trainer and scheduler clocks disagree")
        contract = getattr(scheduler_container, "_sft_lr_contract", None)
        if not isinstance(contract, dict):
            raise ValueError("SFT scheduler lacks its explicit actual-update schedule contract")
        if len(scheduler_container.schedulers) != len(self.optimizers):
            raise ValueError("SFT scheduler/optimizer cardinality differs")
        factor = actual_update_factor(epoch, contract=contract)
        for inner, scheduler in zip(self.optimizers, scheduler_container.schedulers, strict=True):
            if scheduler.optimizer is not inner:
                raise ValueError("SFT scheduler is bound to a different AdamW object")
            lambdas = getattr(scheduler, "lr_lambdas", None)
            if not isinstance(lambdas, list) or len(lambdas) != len(inner.param_groups):
                raise ValueError("SFT scheduler has an unexpected per-group lambda layout")
            if any(not isinstance(fn, partial) or fn.func is not actual_update_factor
                   or fn.args or fn.keywords != {"contract": contract} for fn in lambdas):
                raise ValueError("SFT scheduler lambda differs from the actual-update policy")
            if len(scheduler.base_lrs) != len(inner.param_groups):
                raise ValueError("SFT scheduler LR group count differs")
            for group, base_lr in zip(inner.param_groups, scheduler.base_lrs, strict=True):
                if "initial_lr" not in group:
                    raise ValueError("SFT optimizer group lost its schedule base LR")
                self._same_lr(group["initial_lr"], base_lr, "SFT optimizer initial_lr")
                current_lr = group.get("lr")
                current_number = self._scalar_number(current_lr, "SFT live optimizer LR")
                expected_lr = base_lr * factor
                expected_number = self._scalar_number(expected_lr, "SFT expected optimizer LR")
                if current_number < 0 or expected_number < 0:
                    raise ValueError("SFT optimizer LR must be nonnegative")
                self._same_lr(current_lr, expected_lr, "SFT live optimizer LR")

    def validate_sft_clock(self, epoch: int, scheduler_container) -> None:
        """Full checkpoint-boundary Adam clock plus the cheap actual LR check."""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("expected AdamW epoch must be a nonnegative integer")
        expected = self._named_params_by_optimizer()
        self._validate_live_state(expected, expected_epoch=epoch)
        self.validate_sft_lrs(epoch, scheduler_container)

    def _validate_flat_state(self, state_dict, expected) -> None:
        owned_keys: set[str] = set()
        moment_checks = {}
        for _inner, name, param, group in expected.values():
            required = {"step", "exp_avg", "exp_avg_sq"}
            if group.get("amsgrad", False):
                required.add("max_exp_avg_sq")
            for field in required:
                key = f"state.{name}.{field}"
                if key not in state_dict:
                    raise ValueError(f"checkpoint misses required AdamW state {key}")
            checkpoint_step = self._step_as_int(state_dict[f"state.{name}.step"],
                                                 f"state.{name}.step")
            for field in required:
                key = f"state.{name}.{field}"
                owned_keys.add(key)
                value = state_dict[key]
                if field == "step":
                    step_dtype = (
                        torch.float32
                        if self._sft_bf16_moments or group.get("fused", False)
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
                    param_local = self._local_tensor(param, f"parameter {name}")
                    moment = self._local_tensor(value, f"serialized AdamW moment {name}.{field}")
                    moment_dtype = torch.bfloat16 if self._sft_bf16_moments else param_local.dtype
                    if (moment.shape != param_local.shape or moment.dtype != moment_dtype
                            or moment.device != param_local.device):
                        raise ValueError(f"serialized AdamW moment dtype/device/shape is invalid for {name}")
                    self._record_moment_integrity(moment_checks, moment, field=field, step=checkpoint_step)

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
        if set(state_dict) != owned_keys:
            raise ValueError("checkpoint contains unknown, stale, or non-optimizer flattened state keys")
        self._finish_moment_integrity(moment_checks)

    def state_dict(self) -> dict[str, Any]:
        expected = self._named_params_by_optimizer()
        state_kind = self._classify_state(expected)
        if state_kind == "virgin":
            self._materialize_virgin_state(expected)
        self._validate_live_state(expected)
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
        # Validate every owned flat entry before creating or mutating live state.
        self._validate_flat_state(state_dict, expected)
        if state_kind == "virgin":
            self._materialize_virgin_state(expected)
        for inner in self.optimizers:
            load_flat_optim_state_dict(inner, state_dict)
        self._validate_live_state(expected)


def sft_adamw_config(optim: dict) -> SFTClockedGuardedOptimizers.Config:
    """Preserve the reviewed AdamW recipe and groups with SFT clock semantics."""
    from yuformer_ext.optim import adamw_config

    base = adamw_config(optim)
    return SFTClockedGuardedOptimizers.Config(
        param_groups=base.param_groups,
        implementation=base.implementation,
        optimizer_factory_kwargs_by_name=base.optimizer_factory_kwargs_by_name,
    )

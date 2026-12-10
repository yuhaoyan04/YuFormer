"""Proposed object-bound adapter for the native TorchTitan action-update core.

The production factory requires a future RL model registry/Trainer seam that
constructs RLTitanActor. This module does not provide that training-loop seam.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, fields
from functools import partial
import hashlib
import inspect
import json
import math
import marshal
from types import MappingProxyType
from weakref import WeakKeyDictionary
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR
from torch.distributed._composable.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_init import _apply_to_module as _fsdp_apply_to_module
from torch.nn.parallel import DistributedDataParallel
from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
from torchtitan.distributed import utils as titan_dist_utils
from torchtitan.trainer import Trainer

from yuformer_ext.optim import GuardedOptimizers
from yuformer_ext.parallelize import parallelize_yuformer
from yuformer_rl_ext.actor import RLTitanActor
from yuformer_rl_ext.actor_input_validation import validate_actor_inputs
from yuformer_rl_ext.native_distributed_update import _distributed_action_update
from yuformer_rl_ext.rl_config_seal import canonical_config_snapshot


# The pinned source contains the FSDP gradient-division disable call. The
# runtime has not independently measured the effective FSDP reducer semantics.
YUFORMER_PARALLELIZE_SHA256 = '00f29ab04bb880db76d8b2e340bf0189176d9226be07718335f3eacd23727d1d'
TORCH_FSDP_CLASS_SHA256 = '4536abc84dc343d83fb6f9c73272589772c17bacf340e83a5e071e24ff7b1c5e'
TORCH_FSDP_APPLY_SHA256 = '5cecbc04b165dcefba6679b4c9e5fdef8f31906a3fd834c97dee107179480918'
TORCH_FSDP_INIT_EXPORT_SHA256 = '3bf55cf91e5c858dc81f97fdf93100e89b067aa428bc2261148c2ff9a6ed8643'
TORCH_FSDP_COMPAT_SHA256 = '3c01345621af8c73bae576c87be08ce41811c7d28db152f8c54ed0454caa2fd3'
TORCH_FSDP_COMPAT_IMPL_SHA256 = '2e08324c4c434be2d79a665e0a84a9f86be530a3a646e956bfa93868fc98b163'
_CPU_DDP_SUM_HOOKS: WeakKeyDictionary[Any, str] = WeakKeyDictionary()


def _ddp_sum_comm_hook(process_group, bucket):
    future = dist.all_reduce(bucket.buffer(), group=process_group, async_op=True).get_future()
    return future.then(lambda result: result.value()[0])


def _install_cpu_ddp_sum_hook(actor: DistributedDataParallel) -> str:
    digest = hashlib.sha256(marshal.dumps(_ddp_sum_comm_hook.__code__)).hexdigest()
    actor.register_comm_hook(actor.process_group, _ddp_sum_comm_hook)
    _CPU_DDP_SUM_HOOKS[actor] = digest
    return digest


@dataclass(frozen=True)
class ActionObjectiveConfig:
    clip_low: float = .2
    clip_high: float = .28
    kl_beta: float = .03

    def options(self) -> dict[str, Any]:
        values = (self.clip_low, self.clip_high, self.kl_beta)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) for value in values):
            raise ValueError('action objective options must be finite numbers')
        if not (0 < self.clip_low < 1 and self.clip_high > 0 and self.kl_beta >= 0):
            raise ValueError('action objective options are out of range')
        return {'clip_low': float(self.clip_low), 'clip_high': float(self.clip_high),
                'kl_beta': float(self.kl_beta), 'reduction': 'token_mean'}


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_thaw(item) for item in value)
    return value


def _without_scheduled_lr(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    data = _thaw(snapshot)
    for group in data.get('groups', []):
        group.get('options', {}).pop('lr', None)
    return data


def _source_identity(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    return {'path': str(resolved), 'sha256': hashlib.sha256(resolved.read_bytes()).hexdigest()}


def _type_id(value: Any) -> str:
    cls = value if isinstance(value, type) else type(value)
    return f'{cls.__module__}.{cls.__qualname__}'


def _digest_json(value: Any) -> str:
    payload = json.dumps(_json_value(value), sort_keys=True, separators=(',', ':'),
                         ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _collective_binding_agreement(metadata: Mapping[str, Any] | None, local_error: Exception | None,
                                  *, device: torch.device, process_group: Any) -> None:
    payload = None
    if local_error is None:
        try:
            payload = json.dumps(_json_value(metadata), sort_keys=True, separators=(',', ':'),
                                 ensure_ascii=True, allow_nan=False).encode()
        except Exception as exc:
            local_error = exc
    valid = torch.tensor([int(local_error is None)], dtype=torch.int32, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=process_group)
    if not bool(valid.item()):
        detail = f'; local binding error: {local_error}' if local_error is not None else ''
        raise ValueError('TorchTitan action runtime binding rejected by a rank' + detail) from local_error
    assert payload is not None
    words = [int.from_bytes(hashlib.sha256(payload).digest()[i:i+4], 'big')
             for i in range(0, 32, 4)]
    digest = torch.tensor(words, dtype=torch.int64, device=device)
    if dist.is_available() and dist.is_initialized():
        low, high = digest.clone(), digest.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN, group=process_group)
        dist.all_reduce(high, op=dist.ReduceOp.MAX, group=process_group)
        if not torch.equal(low, high):
            raise ValueError('TorchTitan runtime object/config contract differs across DP ranks')


def _json_value(value: Any) -> Any:
    if value is None or type(value) in (str, int, float, bool):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('nonfinite configuration value')
        return value
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, Tensor) and value.ndim == 0:
        return _json_value(value.detach().cpu().item())
    raise TypeError(f'configuration contains unsupported value type {_type_id(value)}')


def _typed_runtime_config(config: Any) -> dict[str, Any]:
    """Normalize an actual TorchTitan Config.to_dict() value for bind/live use."""
    to_dict = getattr(config, 'to_dict', None)
    if not callable(to_dict):
        raise TypeError('runtime configuration must provide TorchTitan Config.to_dict()')
    value = _json_value(to_dict())
    if not isinstance(value, dict):
        raise TypeError('TorchTitan config snapshot must be a mapping')
    return value


def _validate_live_typed_runtime_config(config: Any, bound: Mapping[str, Any], *,
                                        label: str) -> dict[str, Any]:
    """Compare the same canonical shape used when the runtime was bound."""
    live = _typed_runtime_config(config)
    if live != _thaw(bound):
        raise ValueError(f'Trainer {label} configuration changed after binding')
    return live


def _optimizer_snapshot(optimizer: GuardedOptimizers, model_parts: Sequence[torch.nn.Module],
                        config: Mapping[str, Any]) -> dict[str, Any]:
    actual_parts = getattr(optimizer, 'model_parts', None)
    if (not isinstance(actual_parts, Sequence) or len(actual_parts) != len(model_parts)
            or any(actual is not expected for actual, expected in zip(actual_parts, model_parts))):
        raise ValueError('GuardedOptimizers model_parts must be the exact bound actor parts')
    names = {}
    expected_parameters = {}
    for part in model_parts:
        for name, parameter in part.named_parameters():
            if parameter.requires_grad:
                expected_parameters.setdefault(id(parameter), (parameter, name))
                names.setdefault(id(parameter), name)
    actual_parameters = []
    groups = []
    for inner in optimizer.optimizers:
        for group in inner.param_groups:
            parameters = group['params']
            actual_parameters.extend(parameters)
            parameter_names = [names.get(id(parameter)) for parameter in parameters]
            if any(name is None for name in parameter_names):
                raise ValueError('live optimizer group contains a parameter outside actor model_parts')
            values = {key: _json_value(value) for key, value in group.items()
                      if key not in {'params', 'param_names'}}
            groups.append({'optimizer_type': _type_id(inner),
                           'parameter_names': list(parameter_names), 'options': values})
    if not groups:
        raise ValueError('live GuardedOptimizers has no parameter groups')
    actual_ids = [id(parameter) for parameter in actual_parameters]
    if (len(actual_ids) != len(set(actual_ids))
            or set(actual_ids) != set(expected_parameters)):
        raise ValueError('optimizer groups must cover every trainable actor parameter exactly once')
    return {'container_type': _type_id(optimizer), 'config': _json_value(config), 'groups': groups}


def _scheduler_snapshot(scheduler: LRSchedulersContainer, optimizer: GuardedOptimizers,
                        config: Mapping[str, Any]) -> dict[str, Any]:
    actual_optimizers = getattr(optimizer, 'optimizers', None)
    schedulers = getattr(scheduler, 'schedulers', None)
    if (not isinstance(actual_optimizers, Sequence) or not isinstance(schedulers, Sequence)
            or len(actual_optimizers) != len(schedulers)
            or any(getattr(lr_scheduler, 'optimizer', None) is not inner_optimizer
                   for lr_scheduler, inner_optimizer in zip(schedulers, actual_optimizers))):
        raise ValueError('scheduler inner optimizers must match the bound optimizer objects in order')
    state = scheduler.state_dict()
    return {'container_type': _type_id(scheduler), 'config': _json_value(config),
            'live_state': _json_value(state),
            'scheduler_types': [_type_id(item) for item in schedulers],
            'optimizer_types': [_type_id(item) for item in actual_optimizers]}


def _scheduler_epoch(scheduler: LRSchedulersContainer) -> int:
    state = _json_value(scheduler.state_dict())
    epoch = state.get('last_epoch')
    if type(epoch) is not int or epoch < 0:
        raise ValueError('live scheduler has an invalid update counter')
    return epoch


def _nonnegative_real_scalar(value: Any, label: str) -> float:
    if isinstance(value, Tensor):
        if value.ndim != 0 or value.dtype == torch.bool or value.dtype.is_complex:
            raise ValueError(f'{label} must be a real scalar')
        number = float(value.detach().item())
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a real scalar')
    else:
        number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f'{label} must be finite and nonnegative')
    return number


def _validate_scheduler_group_lrs(scheduler: LRSchedulersContainer,
                                  optimizer: GuardedOptimizers, epoch: int) -> list[float]:
    """Recompute TT's next-update LR from its pinned pure LambdaLR schedule.

    TorchTitan v0.3.0 stores only ``last_epoch`` in its container state and
    reconstructs each scheduler's ``_last_lr`` on load. This check does not
    assume that cache is stale: it independently evaluates the live TT lambda
    at the current epoch, then checks the restored optimizer groups against
    that value before any update or checkpoint operation.
    """
    if type(epoch) is not int or epoch < 0:
        raise ValueError('scheduler epoch must be a nonnegative integer')
    inners = getattr(optimizer, 'optimizers', None)
    schedulers = getattr(scheduler, 'schedulers', None)
    if (not isinstance(inners, Sequence) or not isinstance(schedulers, Sequence)
            or not inners or len(inners) != len(schedulers)):
        raise ValueError('scheduler/optimizer cardinality is invalid')

    expected_lrs: list[float] = []
    canonical_schedule_args = None
    for inner, item in zip(inners, schedulers, strict=True):
        if type(item) is not LambdaLR or item.optimizer is not inner:
            raise ValueError('LR schedule must be the bound TorchTitan LambdaLR for each optimizer')
        if type(item.last_epoch) is not int or item.last_epoch != epoch:
            raise ValueError('LambdaLR epoch differs from the trainer update clock')
        if len(item.base_lrs) != len(inner.param_groups) or len(item.lr_lambdas) != len(inner.param_groups):
            raise ValueError('LambdaLR base rates/groups do not match the bound optimizer')
        for group_index, (group, base_lr, lr_lambda) in enumerate(
                zip(inner.param_groups, item.base_lrs, item.lr_lambdas, strict=True)):
            if (not isinstance(lr_lambda, partial)
                    or getattr(lr_lambda.func, '__module__', None)
                    != 'torchtitan.components.optimizer.lr_scheduler'
                    or getattr(lr_lambda.func, '__name__', None)
                    != 'linear_warmup_stable_decay'
                    or lr_lambda.args):
                raise ValueError('unsupported or rebound LR schedule function')
            args = lr_lambda.keywords
            required = {'warmup_steps', 'stable_steps', 'decay_steps',
                        'lr_decay_type', 'min_lr_factor'}
            if not isinstance(args, dict) or set(args) != required:
                raise ValueError('TT LR schedule parameters do not match the supported schema')
            for key in ('warmup_steps', 'stable_steps', 'decay_steps'):
                if type(args[key]) is not int or args[key] < 0:
                    raise ValueError(f'TT LR schedule {key} is invalid')
            if args['lr_decay_type'] not in {'linear', 'sqrt', 'cosine'}:
                raise ValueError('TT LR decay type is unsupported')
            min_factor = args['min_lr_factor']
            if (isinstance(min_factor, bool) or not isinstance(min_factor, (int, float))
                    or not math.isfinite(float(min_factor)) or not 0 <= float(min_factor) <= 1):
                raise ValueError('TT minimum LR factor is invalid')
            schedule_args = tuple((key, args[key]) for key in sorted(args))
            if canonical_schedule_args is None:
                canonical_schedule_args = schedule_args
            elif schedule_args != canonical_schedule_args:
                raise ValueError('optimizer groups do not share the configured TT LR schedule')

            base = _nonnegative_real_scalar(base_lr, 'LambdaLR base LR')
            if 'initial_lr' in group:
                initial = _nonnegative_real_scalar(group['initial_lr'], 'optimizer initial_lr')
                if not math.isclose(initial, base, rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError('optimizer initial_lr differs from LambdaLR base_lr')
            factor = _nonnegative_real_scalar(lr_lambda(epoch), 'TT scheduled LR factor')
            # Match LambdaLR.get_lr's operation order and dtype: a Tensor
            # base_lr must multiply the Python factor before scalar conversion.
            # Converting base_lr to Python float first loses float32 rounding.
            expected = _nonnegative_real_scalar(base_lr * factor, 'TT scheduled LR')
            actual = _nonnegative_real_scalar(group.get('lr'), 'live optimizer LR')
            if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(
                    f'live optimizer LR differs from TT schedule at epoch {epoch} '
                    f'(optimizer {len(expected_lrs)})'
                )
            expected_lrs.append(expected)
    return expected_lrs


def _validate_adamw_clock(optimizer: GuardedOptimizers,
                          model_parts: Sequence[torch.nn.Module], epoch: int) -> dict[str, Any]:
    """Require AdamW per-parameter steps to match the scheduler update epoch.

    An untouched optimizer is valid only at epoch zero. This deliberately reads
    each inner optimizer's live state mapping; GuardedOptimizers.state_dict()
    may initialize state by taking a zero-LR step and is not a read-only probe.
    """
    if type(epoch) is not int or epoch < 0:
        raise ValueError('AdamW/scheduler epoch must be a nonnegative integer')
    expected = {id(parameter): name for part in model_parts
                for name, parameter in part.named_parameters() if parameter.requires_grad}
    if not expected:
        raise ValueError('AdamW clock requires trainable actor parameters')
    seen: dict[int, tuple[torch.optim.Optimizer, Any]] = {}
    for inner in optimizer.optimizers:
        if not isinstance(inner, torch.optim.AdamW):
            raise TypeError(f'unsupported inner optimizer for action updates: {_type_id(inner)}')
        for group in inner.param_groups:
            for parameter in group['params']:
                if id(parameter) not in expected or id(parameter) in seen:
                    raise ValueError('AdamW clock parameter ownership is incomplete or duplicated')
                seen[id(parameter)] = (inner, parameter)
        for parameter in inner.state:
            owner = seen.get(id(parameter))
            if owner is None or owner[0] is not inner:
                raise ValueError('AdamW state contains a parameter outside its bound groups')
    if set(seen) != set(expected):
        raise ValueError('AdamW clock does not cover every trainable actor parameter')

    steps_by_tensor: dict[tuple[torch.device, torch.dtype], list[tuple[str, Tensor]]] = {}
    initialized_names: set[str] = set()
    initialized_ids: set[int] = set()
    for parameter_id, (inner, parameter) in seen.items():
        state = inner.state.get(parameter)
        if not state:
            continue
        if not isinstance(state, Mapping) or 'step' not in state:
            raise ValueError(f'AdamW state for {expected[parameter_id]} lacks a step counter')
        raw_step = state['step']
        if isinstance(raw_step, Tensor):
            if raw_step.ndim != 0 or raw_step.dtype == torch.bool:
                raise ValueError(f'AdamW step for {expected[parameter_id]} must be a scalar number')
            if raw_step.dtype.is_complex:
                raise ValueError(f'AdamW step for {expected[parameter_id]} must be real-valued')
            key = (raw_step.device, raw_step.dtype)
            steps_by_tensor.setdefault(key, []).append((expected[parameter_id], raw_step.detach()))
            initialized_ids.add(parameter_id)
            initialized_names.add(expected[parameter_id])
            continue
        if isinstance(raw_step, bool) or not isinstance(raw_step, (int, float)):
            raise ValueError(f'AdamW step for {expected[parameter_id]} must be numeric')
        if not math.isfinite(float(raw_step)) or int(raw_step) != raw_step:
            raise ValueError(f'AdamW step for {expected[parameter_id]} must be a finite integer')
        step = int(raw_step)
        if step != epoch:
            raise ValueError(f'AdamW step {step} for {expected[parameter_id]} differs from scheduler epoch {epoch}')
        initialized_ids.add(parameter_id)
        initialized_names.add(expected[parameter_id])

    # Validate all tensor clocks in a single operation per device/dtype bucket.
    # In particular, avoid per-parameter .item() calls on CUDA Adam state.
    for (device, _dtype), named_tensors in steps_by_tensor.items():
        values = torch.stack([value for _name, value in named_tensors])
        valid = values == epoch
        if values.is_floating_point():
            valid = valid & torch.isfinite(values)
        if not bool(valid.all().item()):
            raise ValueError(f'AdamW step tensors on {device} differ from scheduler epoch {epoch}')

    if not initialized_ids:
        if epoch != 0:
            raise ValueError('empty AdamW state is valid only at scheduler epoch zero')
        return {'epoch': epoch, 'initialized_parameters': 0, 'all_steps': []}
    if initialized_ids != set(expected):
        missing = sorted(expected[parameter_id] for parameter_id in set(expected) - initialized_ids)
        raise ValueError(f'AdamW state is missing trainable parameters at epoch {epoch}: {missing[:3]}')
    return {'epoch': epoch, 'initialized_parameters': len(initialized_ids),
            'step_values_equal_epoch': True}


def _trainer_update_epoch(trainer: Trainer, scheduler: LRSchedulersContainer) -> int:
    step = getattr(trainer, 'step', None)
    if type(step) is not int or step < 1:
        raise ValueError('TorchTitan Trainer.step must be a positive integer before an RL update')
    epoch = _scheduler_epoch(scheduler)
    if step - 1 != epoch:
        raise ValueError(f'Trainer step {step} is inconsistent with scheduler epoch {epoch}')
    return epoch


def _trainer_config_snapshot(trainer: Trainer) -> dict[str, Any]:
    # `Config.to_dict()` uses dataclasses.asdict for ModelSpec and leaves
    # parallelize_fn as a Python function, which is not JSON serializable.
    # Use the same typed canonicalization as the entry seal, omitting only its
    # process-local HMAC field. Every other config value remains rank-bound.
    return canonical_config_snapshot(trainer.config)


def _model_backend_snapshot(trainer: Trainer, actor: RLTitanActor) -> dict[str, Any]:
    spec = trainer.config.model_spec
    parallelizer = spec.parallelize_fn
    if parallelizer is not parallelize_yuformer:
        raise ValueError('runtime requires the configured YuFormer DP/FSDP2 parallelizer')
    source_path = Path(parallelize_yuformer.__code__.co_filename).resolve()
    source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if source_sha != YUFORMER_PARALLELIZE_SHA256:
        raise ValueError('YuFormer parallelizer source changed; gradient-reduction proof is stale')
    dims = trainer.parallel_dims
    unsupported = {name: bool(getattr(dims, name))
                   for name in ('tp_enabled', 'cp_enabled', 'pp_enabled', 'ep_enabled')}
    if any(unsupported.values()):
        raise ValueError(f'action update currently supports YuFormer DP/FSDP2 only: {unsupported}')
    fsdp_modules = [module for module in actor.modules() if isinstance(module, FSDPModule)]
    actor_module = __import__(RLTitanActor.__module__, fromlist=['__file__'])
    fsdp_class_module = __import__('torch.distributed.fsdp._fully_shard._fully_shard', fromlist=['__file__'])
    fsdp_class_path = Path(fsdp_class_module.__file__).resolve()
    fsdp_apply_path = Path(inspect.getsourcefile(_fsdp_apply_to_module)).resolve()
    fsdp_export_path = Path(__import__('torch.distributed.fsdp', fromlist=['__file__']).__file__).resolve()
    fsdp_compat_module = __import__('torch.distributed._composable.fsdp', fromlist=['__file__'])
    fsdp_compat_path = Path(fsdp_compat_module.__file__).resolve()
    fsdp_compat_impl = __import__('torch.distributed._composable.fsdp.fully_shard', fromlist=['__file__'])
    fsdp_compat_impl_path = Path(fsdp_compat_impl.__file__).resolve()
    fsdp_sources = {
        'class': _source_identity(fsdp_class_path),
        'apply_to_module': _source_identity(fsdp_apply_path),
        'package_export': _source_identity(fsdp_export_path),
        'compatibility_export': _source_identity(fsdp_compat_path),
        'compatibility_implementation': _source_identity(fsdp_compat_impl_path),
    }
    if (fsdp_sources['class']['sha256'] != TORCH_FSDP_CLASS_SHA256
            or fsdp_sources['apply_to_module']['sha256'] != TORCH_FSDP_APPLY_SHA256
            or fsdp_sources['package_export']['sha256'] != TORCH_FSDP_INIT_EXPORT_SHA256
            or fsdp_sources['compatibility_export']['sha256'] != TORCH_FSDP_COMPAT_SHA256
            or fsdp_sources['compatibility_implementation']['sha256'] != TORCH_FSDP_COMPAT_IMPL_SHA256):
        raise ValueError('Torch FSDP wrapper source changed; dynamic class/source binding requires re-audit')
    effective_wrapper = {'type': _type_id(actor),
        'mro': [_type_id(cls) for cls in type(actor).__mro__],
        'base_actor_type': _type_id(RLTitanActor),
        'fsdp_module_type': _type_id(FSDPModule)}
    dp_enabled = bool(dims.dp_enabled)
    if dp_enabled and not fsdp_modules:
        raise ValueError('DP model lacks the FSDP2 modules used by YuFormer parallelize_yuformer')
    model_config = actor.model_config
    source_modules = {
        'actor_base': _source_identity(Path(actor_module.__file__)),
        'actor_input_validation': _source_identity(Path(validate_actor_inputs.__code__.co_filename)),
        'native_update_core': _source_identity(Path(_distributed_action_update.__code__.co_filename)),
        'native_runtime': _source_identity(Path(__file__)),
        'yuformer_parallelizer': _source_identity(source_path),
        'torch_fsdp_class': fsdp_sources['class'],
        'torch_fsdp_apply_to_module': fsdp_sources['apply_to_module'],
        'torch_fsdp_package_export': fsdp_sources['package_export'],
        'torch_fsdp_compatibility_export': fsdp_sources['compatibility_export'],
        'torch_fsdp_compatibility_implementation': fsdp_sources['compatibility_implementation'],
    }
    return {'parallelizer_type': _type_id(parallelizer), 'parallelizer_source_sha256': source_sha,
            'adapter_source_identities': source_modules,
            'model_spec_name': spec.name, 'model_spec_flavor': spec.flavor,
            'model_config': _json_value(model_config.to_dict()),
            'actor_type': _type_id(RLTitanActor), 'effective_wrapper': effective_wrapper,
            'actor_vocab_size': int(model_config.vocab_size),
            'dp_enabled': dp_enabled, 'dp_mesh_size': int(dims.get_mesh('batch').size()) if dp_enabled else 1,
            'fsdp_module_count': len(fsdp_modules), 'unsupported_parallelism': unsupported,
            'gradient_division_contract': 'source-inferred-sum; effective-FSDP-reducer-unverified'}


@dataclass(frozen=True, init=False)
class NativeActionUpdateRuntime:
    """Bound actual runtime objects and canonical update metadata."""

    actor: torch.nn.Module
    optimizer: GuardedOptimizers
    scheduler: LRSchedulersContainer
    expected_microbatches: int
    gradient_reduction: str
    process_group: Any
    vocab_size: int
    max_grad_norm: float
    objective: Mapping[str, Any]
    contract_metadata: Mapping[str, Any]
    optimizer_contract: str
    scheduler_contract: str
    sync_contract: str
    clip_contract: str
    sync_context: Any
    compute_context: Any
    clip_grad_fn: Any
    device: torch.device
    _trainer: Trainer | None
    _bound_static: Mapping[str, Any]
    _optimizer_config: Mapping[str, Any]
    _scheduler_config: Mapping[str, Any]

    def __init__(self, *args, **kwargs):
        raise TypeError('construct NativeActionUpdateRuntime with from_trainer or a CPU qualification factory')

    @classmethod
    def _construct(cls, **kwargs):
        allowed = {field.name for field in fields(cls)}
        if set(kwargs) != allowed:
            raise TypeError('runtime factory supplied an incomplete/unknown binding field set')
        value = object.__new__(cls)
        for field in fields(cls):
            item = kwargs[field.name]
            if field.name in {'objective', 'contract_metadata', '_bound_static',
                              '_optimizer_config', '_scheduler_config'}:
                item = _freeze(item)
            object.__setattr__(value, field.name, item)
        return value

    @classmethod
    def for_cpu_ddp_mean_qualification(cls, actor, optimizer, scheduler, *,
                                       expected_microbatches: int,
                                       optimizer_config: Mapping[str, Any],
                                       scheduler_config: Mapping[str, Any],
                                       objective: ActionObjectiveConfig,
                                       max_grad_norm: float):
        """Explicit test adapter for actual CPU DDP's default mean reducer."""
        return cls._for_cpu_ddp(actor, optimizer, scheduler,
            expected_microbatches=expected_microbatches,
            optimizer_config=optimizer_config, scheduler_config=scheduler_config,
            objective=objective, max_grad_norm=max_grad_norm, install_sum_hook=False)

    @classmethod
    def for_cpu_ddp_sum_qualification(cls, actor, optimizer, scheduler, *,
                                      expected_microbatches: int,
                                      optimizer_config: Mapping[str, Any],
                                      scheduler_config: Mapping[str, Any],
                                      objective: ActionObjectiveConfig,
                                      max_grad_norm: float):
        """Test adapter that installs its own real SUM communication hook."""
        return cls._for_cpu_ddp(actor, optimizer, scheduler,
            expected_microbatches=expected_microbatches,
            optimizer_config=optimizer_config, scheduler_config=scheduler_config,
            objective=objective, max_grad_norm=max_grad_norm, install_sum_hook=True)

    @classmethod
    def _for_cpu_ddp(cls, actor, optimizer, scheduler, *, expected_microbatches,
                     optimizer_config, scheduler_config, objective, max_grad_norm,
                     install_sum_hook):
        if not isinstance(actor, DistributedDataParallel):
            raise TypeError('CPU qualification binding requires actual DistributedDataParallel')
        device = next(actor.parameters()).device
        runtime, local_error = None, None
        try:
            runtime = cls._build_cpu_ddp_local(actor, optimizer, scheduler,
                expected_microbatches=expected_microbatches,
                optimizer_config=optimizer_config, scheduler_config=scheduler_config,
                objective=objective, max_grad_norm=max_grad_norm,
                install_sum_hook=install_sum_hook)
        except Exception as exc:
            local_error = exc
        _collective_binding_agreement(
            None if runtime is None else runtime.contract_metadata, local_error,
            device=device, process_group=actor.process_group)
        assert runtime is not None
        if install_sum_hook:
            hook_error = None
            hook_digest = None
            try:
                hook_digest = _install_cpu_ddp_sum_hook(actor)
            except Exception as exc:
                hook_error = exc
            try:
                _collective_binding_agreement({'installed_sum_hook_sha256': hook_digest}, hook_error,
                    device=device, process_group=actor.process_group)
            except Exception as exc:
                raise RuntimeError('SUM hook installation failed after agreement; discard this DDP actor and abort the update group') from exc
        return runtime

    @classmethod
    def _build_cpu_ddp_local(cls, actor, optimizer, scheduler, *, expected_microbatches,
                             optimizer_config, scheduler_config, objective, max_grad_norm,
                             install_sum_hook):
        if not isinstance(actor, DistributedDataParallel):
            raise TypeError('CPU qualification binding requires actual DistributedDataParallel')
        if not isinstance(optimizer, GuardedOptimizers) or not isinstance(scheduler, LRSchedulersContainer):
            raise TypeError('CPU qualification uses the real GuardedOptimizers and TorchTitan scheduler containers')
        if type(expected_microbatches) is not int or expected_microbatches < 1:
            raise ValueError('qualification accumulation window must be positive')
        if isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float)) or not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError('qualification clip norm must be positive and finite')
        if getattr(actor, '_comm_hooks', None) or actor in _CPU_DDP_SUM_HOOKS:
            raise ValueError('qualification DDP must be a fresh actor with no preinstalled candidate communication hook')
        try:
            device = next(actor.parameters()).device
        except StopIteration as exc:
            raise ValueError('qualification DDP actor has no parameters') from exc
        module = actor.module
        if not isinstance(module, RLTitanActor):
            raise TypeError('qualification DDP module must be the real RLTitanActor')
        objective_options = objective.options()
        if install_sum_hook:
            reduction = 'sum'
            communication = {'hook_code_sha256': hashlib.sha256(marshal.dumps(_ddp_sum_comm_hook.__code__)).hexdigest(),
                             'hook_type': _type_id(_ddp_sum_comm_hook), 'effective_reduction': 'sum'}
        else:
            reduction = 'mean'
            communication = {'hook_type': 'pytorch-default-ddp-mean',
                             'effective_reduction': 'mean'}
        model_snapshot = _json_value(module.model_config.to_dict())
        optimizer_snapshot = _optimizer_snapshot(optimizer, [module], optimizer_config)
        scheduler_snapshot = _scheduler_snapshot(scheduler, optimizer, scheduler_config)
        update_epoch = _scheduler_epoch(scheduler)
        adam_clock = _validate_adamw_clock(optimizer, [module], update_epoch)
        _validate_scheduler_group_lrs(scheduler, optimizer, update_epoch)
        group_size = dist.get_world_size(actor.process_group) if dist.is_initialized() else 1
        metadata = {'protocol': 'cpu-ddp-qualification-binding-v1',
            'actor_type': _type_id(module), 'model_config': model_snapshot,
            'optimizer': optimizer_snapshot, 'scheduler': scheduler_snapshot,
            'communication': communication, 'dp_group_size': group_size,
            'objective': objective_options, 'max_grad_norm': float(max_grad_norm),
            'adam_scheduler_clock': adam_clock}
        digest = _digest_json(metadata)
        def clip(parameters, limit):
            return torch.nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=True)
        return cls._construct(actor=actor, optimizer=optimizer, scheduler=scheduler,
            expected_microbatches=expected_microbatches, gradient_reduction=reduction,
            process_group=actor.process_group, vocab_size=module.model_config.vocab_size,
            max_grad_norm=float(max_grad_norm), objective=objective_options,
            contract_metadata=metadata, optimizer_contract=_digest_json(optimizer_snapshot),
            scheduler_contract=_digest_json(scheduler_snapshot),
            sync_contract=f'cpu-ddp-qualification:{communication["effective_reduction"]}:{digest}',
            clip_contract=f'cpu-ddp-test-clip:{digest}',
            sync_context=lambda model, final: nullcontext() if final else model.no_sync(),
            compute_context=nullcontext, clip_grad_fn=clip, device=device, _trainer=None,
            _bound_static={'model_config': model_snapshot, 'communication': communication,
                           'optimizer_shape': _without_scheduled_lr(optimizer_snapshot),
                           'scheduler_types': scheduler_snapshot['scheduler_types']},
            _optimizer_config=_thaw(optimizer_config), _scheduler_config=_thaw(scheduler_config))

    @classmethod
    def from_trainer(cls, trainer: Trainer, *, objective: ActionObjectiveConfig):
        """Bind a Trainer after an RL registry has constructed the RL actor."""
        device = trainer.device
        # Use WORLD for binding preflight: under the supported DP-only policy
        # it equals the eventual batch group, and it also fails closed if a
        # rank has inconsistent mesh flags before that group can be trusted.
        process_group = None
        runtime, local_error = None, None
        try:
            runtime = cls._build_from_trainer_local(trainer, objective=objective)
        except Exception as exc:
            local_error = exc
        _collective_binding_agreement(
            None if runtime is None else runtime.contract_metadata, local_error,
            device=device, process_group=process_group)
        assert runtime is not None
        return runtime

    @classmethod
    def _build_from_trainer_local(cls, trainer: Trainer, *, objective: ActionObjectiveConfig):
        if not isinstance(trainer, Trainer):
            raise TypeError('runtime binding requires the actual TorchTitan Trainer type')
        if len(trainer.model_parts) != 1 or not isinstance(trainer.model_parts[0], RLTitanActor):
            raise ValueError('action runtime requires one RLTitanActor model part')
        actor = trainer.model_parts[0]
        try:
            actor_device = next(actor.parameters()).device
        except StopIteration as exc:
            raise ValueError('RL actor has no parameters to bind') from exc
        if actor_device != trainer.device:
            raise ValueError('Trainer device differs from the actual RL actor parameter device')
        optimizer = trainer.optimizers
        scheduler = trainer.lr_schedulers
        if not isinstance(optimizer, GuardedOptimizers):
            raise TypeError('action runtime requires YuFormer GuardedOptimizers')
        if not isinstance(scheduler, LRSchedulersContainer):
            raise TypeError('action runtime requires the configured TorchTitan LRSchedulersContainer')
        if type(trainer.gradient_accumulation_steps) is not int or trainer.gradient_accumulation_steps < 1:
            raise ValueError('Trainer has an invalid full accumulation window')

        backend = _model_backend_snapshot(trainer, actor)
        if backend['dp_enabled']:
            batch_mesh = trainer.parallel_dims.get_mesh('batch')
            process_group = batch_mesh.get_group()
            group_size = dist.get_world_size(process_group)
            if group_size != backend['dp_mesh_size']:
                raise ValueError('Trainer batch mesh and action-count process group differ')
        else:
            process_group, group_size = None, 1
        # Infer SUM from the pinned parallelizer source. Effective FSDP reducer
        # semantics remain an explicit runtime/GPU qualification gate.
        reduction = 'sum'
        max_norm = trainer.config.training.max_norm
        if (isinstance(max_norm, bool) or not isinstance(max_norm, (int, float))
                or not math.isfinite(max_norm) or max_norm <= 0):
            raise ValueError('Trainer max_norm must be a positive finite value')
        objective_options = objective.options()
        trainer_config = _trainer_config_snapshot(trainer)
        # TorchTitan dataclass serialization preserves tuple-valued optimizer
        # kwargs (notably AdamW betas). Store the JSON-normalized shape that
        # `_freeze`/`_thaw` and subsequent live checks use.
        optimizer_config = _typed_runtime_config(trainer.config.optimizer)
        scheduler_config = _typed_runtime_config(trainer.config.lr_scheduler)
        optimizer_snapshot = _optimizer_snapshot(optimizer, trainer.model_parts, optimizer_config)
        scheduler_snapshot = _scheduler_snapshot(scheduler, optimizer, scheduler_config)
        update_epoch = _trainer_update_epoch(trainer, scheduler)
        adam_clock = _validate_adamw_clock(optimizer, trainer.model_parts, update_epoch)
        _validate_scheduler_group_lrs(scheduler, optimizer, update_epoch)
        metadata = {'protocol': 'torchtitan-native-action-update-v1',
            'trainer_type': _type_id(trainer), 'trainer_config': trainer_config,
            'backend': backend, 'optimizer': optimizer_snapshot,
            'scheduler': scheduler_snapshot, 'objective': objective_options,
            'gradient_reduction': reduction, 'dp_group_size': group_size,
            'max_grad_norm': float(max_norm), 'train_context_type': _type_id(trainer.train_context),
            'clip_callable': f'{titan_dist_utils.clip_grad_norm_.__module__}.{titan_dist_utils.clip_grad_norm_.__qualname__}',
            'adam_scheduler_clock': adam_clock}
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(',', ':'),
            ensure_ascii=True, allow_nan=False).encode()).hexdigest()

        def sync_context(_module, _is_final):
            # Composable FSDP2 does not use DDP.no_sync here. The pinned
            # YuFormer path synchronizes each backward; denominator is fixed.
            return nullcontext()

        def clip(parameters, max_grad_norm):
            return titan_dist_utils.clip_grad_norm_(parameters, max_grad_norm,
                foreach=True, pp_mesh=None, ep_enabled=False)

        return cls._construct(actor=actor, optimizer=optimizer, scheduler=scheduler,
            expected_microbatches=trainer.gradient_accumulation_steps,
            gradient_reduction=reduction, process_group=process_group,
            vocab_size=actor.model_config.vocab_size, max_grad_norm=float(max_norm),
            objective=objective_options, contract_metadata=metadata,
            optimizer_contract=_digest_json(optimizer_snapshot),
            scheduler_contract=_digest_json(scheduler_snapshot),
            sync_contract=f'torchtitan-fsdp2-each-backward-sync:{digest}',
            clip_contract=f'torchtitan-distributed-clip:{digest}',
            sync_context=sync_context, compute_context=trainer.train_context,
            clip_grad_fn=clip, device=trainer.device, _trainer=trainer,
            _bound_static={'trainer_config': trainer_config, 'backend': backend,
                           'optimizer_shape': _without_scheduled_lr(optimizer_snapshot),
                           'scheduler_types': scheduler_snapshot['scheduler_types'],
                           'optimizer_config': optimizer_config, 'scheduler_config': scheduler_config},
            _optimizer_config=optimizer_config, _scheduler_config=scheduler_config)

    def _live_update_contract(self) -> dict[str, Any]:
        try:
            actual_device = next(self.actor.parameters()).device
        except StopIteration as exc:
            raise ValueError('bound actor no longer has model parameters') from exc
        if actual_device != self.device:
            raise ValueError('bound actor parameter device changed after runtime creation')
        if self._trainer is not None:
            trainer = self._trainer
            if (len(trainer.model_parts) != 1 or trainer.model_parts[0] is not self.actor
                    or trainer.optimizers is not self.optimizer or trainer.lr_schedulers is not self.scheduler
                    or trainer.train_context is not self.compute_context):
                raise ValueError('Trainer model/optimizer/scheduler/context identity changed after binding')
            if _trainer_config_snapshot(trainer) != _thaw(self._bound_static['trainer_config']):
                raise ValueError('Trainer configuration changed after runtime binding')
            backend = _model_backend_snapshot(trainer, self.actor)
            if backend != _thaw(self._bound_static['backend']):
                raise ValueError('model/backend/source/reduction binding changed after runtime construction')
            if trainer.gradient_accumulation_steps != self.expected_microbatches:
                raise ValueError('Trainer accumulation window changed after binding')
            if trainer.config.training.max_norm != self.max_grad_norm:
                raise ValueError('Trainer clipping bound changed after binding')
            optimizer_config = _validate_live_typed_runtime_config(
                trainer.config.optimizer, self._optimizer_config, label='optimizer')
            scheduler_config = _validate_live_typed_runtime_config(
                trainer.config.lr_scheduler, self._scheduler_config, label='scheduler')
            mesh = trainer.parallel_dims.get_mesh('batch') if self.process_group is not None else None
            if mesh is not None and mesh.get_group() is not self.process_group:
                raise ValueError('Trainer batch process group changed after binding')
            parts = trainer.model_parts
        else:
            if not isinstance(self.actor, DistributedDataParallel) or not isinstance(self.actor.module, RLTitanActor):
                raise ValueError('CPU qualification actor identity/type changed')
            if self.actor.process_group is not self.process_group:
                raise ValueError('CPU qualification process group changed')
            registered = _CPU_DDP_SUM_HOOKS.get(self.actor)
            if self.gradient_reduction == 'sum' and registered != self._bound_static['communication'].get('hook_code_sha256'):
                raise ValueError('CPU qualification SUM reducer hook no longer matches its bound contract')
            if self.gradient_reduction == 'mean' and registered is not None:
                raise ValueError('CPU qualification mean reducer gained a SUM hook after binding')
            if _json_value(self.actor.module.model_config.to_dict()) != _thaw(self._bound_static['model_config']):
                raise ValueError('CPU qualification model config changed after binding')
            parts = [self.actor.module]
            optimizer_config = _thaw(self._optimizer_config)
            scheduler_config = _thaw(self._scheduler_config)
        live_optimizer = _optimizer_snapshot(self.optimizer, parts, optimizer_config)
        if _without_scheduled_lr(live_optimizer) != _thaw(self._bound_static['optimizer_shape']):
            raise ValueError('live optimizer groups/type/options changed after binding')
        live_scheduler = _scheduler_snapshot(self.scheduler, self.optimizer, scheduler_config)
        if live_scheduler['scheduler_types'] != _thaw(self._bound_static['scheduler_types']):
            raise ValueError('live scheduler object types changed after binding')
        state = _json_value(self.scheduler.state_dict())
        epoch = _scheduler_epoch(self.scheduler)
        if self._trainer is not None and _trainer_update_epoch(self._trainer, self.scheduler) != epoch:
            raise ValueError('Trainer update ordinal differs from scheduler epoch')
        adam_clock = _validate_adamw_clock(self.optimizer, parts, epoch)
        _validate_scheduler_group_lrs(self.scheduler, self.optimizer, epoch)
        return {'live_optimizer': live_optimizer, 'live_scheduler_state': state,
                'live_adam_scheduler_clock': adam_clock}

    def update(self, microbatches, *, phase_hook=None):
        # All fallible live-object snapshots are negotiated on the update group
        # before any rank enters the lower-level action/update collectives.
        live, local_error = None, None
        try:
            live = self._live_update_contract()
        except Exception as exc:
            local_error = exc
        _collective_binding_agreement(live, local_error, device=self.device,
                                      process_group=self.process_group)
        metadata = _thaw(self.contract_metadata)
        metadata.update(live)
        return _distributed_action_update(self.actor, self.optimizer, self.scheduler.step,
            microbatches, expected_microbatches=self.expected_microbatches,
            gradient_reduction=self.gradient_reduction, vocab_size=self.vocab_size,
            clip_grad_fn=self.clip_grad_fn, max_grad_norm=self.max_grad_norm,
            objective_kwargs=_thaw(self.objective), contract_metadata=metadata,
            optimizer_contract=self.optimizer_contract, scheduler_contract=self.scheduler_contract,
            sync_contract=self.sync_contract, clip_contract=self.clip_contract,
            sync_context=self.sync_context, compute_context=self.compute_context,
            process_group=self.process_group, phase_hook=phase_hook)


def update_action_window(runtime: NativeActionUpdateRuntime, microbatches, *, phase_hook=None):
    if not isinstance(runtime, NativeActionUpdateRuntime):
        raise TypeError('update_action_window requires an object-bound NativeActionUpdateRuntime')
    return runtime.update(microbatches, phase_hook=phase_hook)

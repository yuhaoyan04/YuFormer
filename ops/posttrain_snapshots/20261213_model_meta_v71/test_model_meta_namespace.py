"""Unrun source-only candidate: 1.5166B-class model metadata on meta device.

Never materializes model weights, runs forward/init_states/to()/cpu(), hashes
weights, opens checkpoints, or reads a parent artifact. Imports are intended for
an isolated future test runner only; this file was not imported or executed.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

# A runner may override this explicit source root; it is code/config only.
_ROOT = Path.cwd().resolve()
if not (_ROOT / "model/configs/pretrain_final_model_configs.yaml").is_file():
    raise RuntimeError("run the meta source qualification from the repository root")
sys.path[:0] = [
    str(_ROOT / "pretrain/backends/torchtitan"),
    str(_ROOT / "sft/backends/torchtitan"),
    str(_ROOT / "sft/src"),
    str(_ROOT / "model/src"),
    str(_ROOT / "rl/backends/torchtitan"),
]

from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_ext.model import YuFormerTitanModel
from yuformer_sft_ext.model import SFTTitanModel
from yuformer_rl_ext.actor import RLTitanActor

_MODEL_CONFIG = _ROOT / "model/configs/pretrain_final_model_configs.yaml"
_PRESET = "pretrain-final"
_MIN_GUARDED_NUMEL = 1 << 20


def _shape_numel(value):
    if type(value) is int:
        return value
    if isinstance(value, (tuple, list, torch.Size)):
        return math.prod(int(dim) for dim in value)
    return None


def _schema_arg(func, args, kwargs, name, default=None):
    if name in kwargs:
        return kwargs[name]
    schema = getattr(func, "_schema", None)
    if schema is None:
        return default
    for index, argument in enumerate(schema.arguments):
        if argument.name == name:
            if index < len(args):
                return args[index]
            return default
    return default


def _factory_numel(func, args, kwargs):
    schema = getattr(func, "_schema", None)
    name = schema.name.rsplit("::", 1)[-1] if schema is not None else ""
    if name == "randperm":
        return _schema_arg(func, args, kwargs, "n", None)
    if name == "eye":
        n = _schema_arg(func, args, kwargs, "n", None)
        m = _schema_arg(func, args, kwargs, "m", None)
        if n is None:
            return None
        return int(n) * int(n if m is None else m)
    if name in {"linspace", "logspace"}:
        return _schema_arg(func, args, kwargs, "steps", None)
    if name in {"tril_indices", "triu_indices"}:
        row = _schema_arg(func, args, kwargs, "row", None)
        col = _schema_arg(func, args, kwargs, "col", None)
        if row is None or col is None:
            return None
        return 2 * int(row) * int(col)
    if name == "arange":
        start = _schema_arg(func, args, kwargs, "start", None)
        end = _schema_arg(func, args, kwargs, "end", None)
        step = _schema_arg(func, args, kwargs, "step", 1)
        if start is None:  # end-only overload: arange(end)
            start = 0
        if end is None:  # one-argument schema may bind only `end`
            end, start = start, 0
        if start is None or end is None or step == 0:
            return None
        try:
            return max(0, math.ceil((end - start) / step))
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    return _shape_numel(_schema_arg(func, args, kwargs, "size", None))


class LargeFactoryDispatchGuard(TorchDispatchMode):
    """Pre-dispatch gate for large ATen allocation factories.

    Unlike a Python factory wrapper, this leaves torch.empty identity intact,
    so torch.device('meta') can resolve an explicit device=None normally. The
    mode checks the resolved ATen device before delegating to its allocator.
    """
    _FACTORIES = {"empty", "empty_strided", "empty_permuted", "zeros", "ones",
        "full", "rand", "randn", "randint", "randperm", "arange", "eye",
        "linspace", "logspace", "tril_indices", "triu_indices"}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        schema = getattr(func, "_schema", None)
        name = schema.name.rsplit("::", 1)[-1] if schema is not None else ""
        count = _factory_numel(func, args, kwargs) if name in self._FACTORIES else None
        if count is not None and count >= _MIN_GUARDED_NUMEL:
            device = _schema_arg(func, args, kwargs, "device", None)
            if device is None:
                raise AssertionError(f"large ATen factory {name} has unresolved device")
            if torch.device(device).type != "meta":
                raise AssertionError(
                    f"blocked non-meta large ATen factory before allocation: {name} {count}"
                )
        result = func(*args, **kwargs)
        if count is not None and count >= _MIN_GUARDED_NUMEL:
            if not isinstance(result, torch.Tensor) or result.device.type != "meta":
                raise AssertionError("large factory result escaped the pre-dispatch meta contract")
        return result


@contextmanager
def _large_factory_guard():
    with LargeFactoryDispatchGuard():
        yield


@contextmanager
def _no_weight_init_guard(monkeypatch):
    """Replace initializer entrypoints by meta-only assertions/no-ops."""
    def skip_initializer(tensor, *args, **kwargs):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "meta":
            raise AssertionError("initializer was offered a materialized tensor")
        return tensor
    with monkeypatch.context() as patch:
        for name in ("normal_", "uniform_", "kaiming_uniform_", "kaiming_normal_",
                     "xavier_uniform_", "xavier_normal_", "zeros_", "ones_"):
            if hasattr(torch.nn.init, name):
                patch.setattr(torch.nn.init, name, skip_initializer)
        def skip_model_init(self):
            if any(parameter.device.type != "meta" for parameter in self.parameters()):
                raise AssertionError("YuFormerModel init hook saw materialized parameters")
            return None
        patch.setattr(YuFormerModel, "_init_parameters", skip_model_init)
        yield


def _descriptors(module):
    return {
        key: (tuple(value.shape), value.dtype)
        for key, value in module.state_dict().items()
        if isinstance(value, torch.Tensor)
    }


def _assert_meta_only(module):
    offenders = [name for name, value in module.named_parameters()
        if value.device.type != "meta"]
    offenders += [name for name, value in module.named_buffers()
        if value.device.type != "meta"]
    assert not offenders, f"constructor materialized parameter/buffer tensors: {offenders[:8]}"


def _build_three(monkeypatch):
    cfg = ModelConfig.from_preset(_PRESET, _MODEL_CONFIG)
    assert cfg.tie_word_embeddings is True
    # The meta device context ensures every default factory is metadata-only;
    # the guard rejects explicit large CPU/CUDA allocations before factory call.
    with (_large_factory_guard(), _no_weight_init_guard(monkeypatch),
            torch.device("meta")):
        pt = YuFormerTitanModel(YuFormerTitanModel.Config(
            preset=_PRESET, config_path=str(_MODEL_CONFIG), sdpa_backend="auto",
        ))
        sft = SFTTitanModel(SFTTitanModel.Config(
            preset=_PRESET, config_path=str(_MODEL_CONFIG), sdpa_backend="auto",
        ))
        rl = RLTitanActor(RLTitanActor.Config(
            preset=_PRESET, config_path=str(_MODEL_CONFIG), sdpa_backend="auto",
        ))
    for module in (pt, sft, rl):
        _assert_meta_only(module)
    return cfg, pt, sft, rl


def test_pt_sft_rl_state_namespace_shapes_dtypes_and_tied_aliases(monkeypatch):
    cfg, pt, sft, rl = _build_three(monkeypatch)
    rows = [_descriptors(module) for module in (pt, sft, rl)]
    assert rows[0] == rows[1] == rows[2]
    assert len(rows[0]) == 165
    assert rows[0] and all(key.startswith("core.") for key in rows[0])
    assert not any(key.startswith("model.") for key in rows[0])
    assert cfg.vocab_size == 65536 and cfg.hidden_size == 2560
    counts = [sum(parameter.numel() for parameter in module.parameters())
        for module in (pt, sft, rl)]
    assert counts[0] == counts[1] == counts[2] == 1_516_600_064
    for module in (pt, sft, rl):
        assert module.core.embed_tokens.weight is module.core.lm_head.weight


def test_large_explicit_cpu_factory_is_rejected_before_allocation():
    with _large_factory_guard():
        with pytest.raises(AssertionError, match="blocked non-meta large ATen factory"):
            torch.empty((_MIN_GUARDED_NUMEL,), device="cpu")


def test_none_device_is_resolved_to_meta_without_factory_replacement():
    empty_factory = torch.empty
    with _large_factory_guard(), torch.device("meta"):
        assert torch.empty is empty_factory
        tensor = torch.empty((_MIN_GUARDED_NUMEL,), device=None)
    assert torch.empty is empty_factory
    assert tensor.device.type == "meta"

"""Builder-issued, process-local seal for a complete RL Trainer Config.

This is a startup drift guard, not a persisted run identity or a security
boundary against arbitrary code already running in the process. The stable
recipe identity remains separate and intentionally omits operational paths.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib
import hmac
import inspect
import json
import math
import os
from pathlib import Path
import secrets
import stat
import sys
import types
from typing import Any

_SEAL_KEY = secrets.token_bytes(32)
_MAX_SOURCE_BYTES = 16 << 20
_MAX_CANONICAL_BYTES = 8 << 20
_MAX_NODES = 100_000
_SEAL_FIELD = "entry_config_seal_sha256"


def _sha_file(path: str | Path) -> str:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_SOURCE_BYTES:
            raise ValueError("entry-seal source must be a bounded regular file")
        digest = hashlib.sha256()
        total = 0
        while True:
            block = os.read(fd, min(1 << 20, _MAX_SOURCE_BYTES + 1 - total))
            if not block:
                break
            total += len(block)
            if total > _MAX_SOURCE_BYTES:
                raise ValueError("entry-seal source grew beyond its byte limit")
            digest.update(block)
        after = os.fstat(fd)
        before_identity = (before.st_dev, before.st_ino, before.st_size,
                           before.st_mtime_ns, before.st_ctime_ns)
        after_identity = (after.st_dev, after.st_ino, after.st_size,
                          after.st_mtime_ns, after.st_ctime_ns)
        if total != before.st_size or before_identity != after_identity:
            raise ValueError("entry-seal source changed while hashing")
        return digest.hexdigest()
    finally:
        os.close(fd)


def _callable_value(value: Any) -> dict[str, str]:
    if not (isinstance(value, types.FunctionType) or isinstance(value, type)):
        raise TypeError("entry-sealed configs may contain only source-inspectable functions/classes")
    module_name = getattr(value, "__module__", None)
    qualname = getattr(value, "__qualname__", None)
    module = sys.modules.get(module_name) if isinstance(module_name, str) else None
    module_path = getattr(module, "__file__", None)
    source_path = inspect.getsourcefile(value)
    if (not isinstance(module_name, str) or not module_name
            or not isinstance(qualname, str) or not qualname
            or not isinstance(module_path, str) or not isinstance(source_path, str)):
        raise ValueError("entry-sealed callable has no loaded, inspectable source identity")
    return {
        "kind": "class" if isinstance(value, type) else "function",
        "module": module_name,
        "qualname": qualname,
        "module_source_sha256": _sha_file(module_path),
        "callable_source_sha256": _sha_file(source_path),
    }


def _canonical_value(value: Any, *, active: set[int], budget: list[int],
                     root_config: Any) -> Any:
    budget[0] += 1
    if budget[0] > _MAX_NODES:
        raise ValueError("entry-sealed config exceeds its node budget")
    if value is root_config and is_dataclass(value) and not isinstance(value, type):
        object_id = id(value)
        if object_id in active:
            raise ValueError("cycle in entry-sealed config")
        active.add(object_id)
        try:
            pairs = {}
            for item in fields(value):
                if item.name == _SEAL_FIELD:
                    continue
                pairs[item.name] = _canonical_value(getattr(value, item.name),
                    active=active, budget=budget, root_config=root_config)
            return {"kind": "dataclass", "type": f"{type(value).__module__}.{type(value).__qualname__}",
                    "fields": pairs}
        finally:
            active.remove(object_id)
    if is_dataclass(value) and not isinstance(value, type):
        object_id = id(value)
        if object_id in active:
            raise ValueError("cycle in entry-sealed config")
        active.add(object_id)
        try:
            return {"kind": "dataclass", "type": f"{type(value).__module__}.{type(value).__qualname__}",
                    "fields": {item.name: _canonical_value(getattr(value, item.name),
                        active=active, budget=budget, root_config=root_config)
                        for item in fields(value)}}
        finally:
            active.remove(object_id)
    if isinstance(value, Enum):
        return {"kind": "enum", "type": f"{type(value).__module__}.{type(value).__qualname__}",
                "value": _canonical_value(value.value, active=active, budget=budget,
                                          root_config=root_config)}
    if isinstance(value, Path):
        return {"kind": "path", "value": str(value)}
    if isinstance(value, Mapping):
        object_id = id(value)
        if object_id in active:
            raise ValueError("cycle in entry-sealed config")
        if any(type(key) is not str for key in value):
            raise TypeError("entry-sealed config mappings require string keys")
        active.add(object_id)
        try:
            return {key: _canonical_value(value[key], active=active, budget=budget,
                        root_config=root_config) for key in sorted(value)}
        finally:
            active.remove(object_id)
    if isinstance(value, (list, tuple)):
        object_id = id(value)
        if object_id in active:
            raise ValueError("cycle in entry-sealed config")
        active.add(object_id)
        try:
            return [_canonical_value(item, active=active, budget=budget,
                        root_config=root_config) for item in value]
        finally:
            active.remove(object_id)
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite float in entry-sealed config")
        return value
    if value is None or type(value) in (str, bool, int):
        return value
    if callable(value) or isinstance(value, type):
        return {"kind": "callable", **_callable_value(value)}
    raise TypeError(f"unsupported entry-sealed config value: {type(value).__module__}.{type(value).__qualname__}")


def _canonical_config_bytes(config: Any) -> bytes:
    if not is_dataclass(config) or isinstance(config, type):
        raise TypeError("entry seal requires a typed Trainer.Config dataclass")
    values = _canonical_value(config, active=set(), budget=[0], root_config=config)
    raw = json.dumps(values, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(raw) > _MAX_CANONICAL_BYTES:
        raise ValueError("entry-sealed config exceeds its canonical byte limit")
    return raw


def canonical_config_snapshot(config: Any) -> Any:
    """Return deterministic JSON-compatible semantics for runtime comparison.

    The process-local seal field is deliberately omitted, while all other
    typed fields and callable source identities remain present. This is for
    same-run/rank agreement only; it is not a persisted recipe identity.
    """
    return json.loads(_canonical_config_bytes(config).decode("utf-8"))


def issue_builder_entry_seal(config: Any) -> str:
    """Issue an ephemeral seal after the full production config is assembled."""
    return hmac.new(_SEAL_KEY, _canonical_config_bytes(config), hashlib.sha256).hexdigest()


def verify_builder_entry_seal(config: Any) -> bool:
    """Verify the entire typed config immediately before TorchTitan construction."""
    observed = getattr(config, _SEAL_FIELD, None)
    if type(observed) is not str or len(observed) != 64:
        return False
    try:
        expected = issue_builder_entry_seal(config)
    except Exception:
        # A post-builder mutation to unsupported/unbounded data is a refusal,
        # not an opportunity to reach the TorchTitan constructor.
        return False
    return hmac.compare_digest(observed, expected)

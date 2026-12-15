"""Bounded worker-compatible logical actor weight digest."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from typing import Any, Callable, Iterator

MAX_LOGICAL_TENSOR_BYTES = 1 << 30
MAX_LOGICAL_STATE_BYTES = 8 << 30
MAX_CPU_HASH_BLOCK_BYTES = 16 << 20


def _canonical_name(name: str, canonicalize_name: Callable[[str], str] | None) -> str:
    if type(name) is not str or not name:
        raise ValueError("actor state names must be nonempty strings")
    if canonicalize_name is None:
        from yuformer_rl.schema4_sampler_worker import _canonical_actor_weight_name
        canonicalize_name = _canonical_actor_weight_name
    result = canonicalize_name(name)
    if type(result) is not str or not result:
        raise ValueError("canonical actor state name must be a nonempty string")
    return result


def _rank_tuple(value):
    if type(value) in (list, tuple):
        return tuple(_rank_tuple(item) for item in value)
    if type(value) is int:
        return value
    raise TypeError("DeviceMesh.mesh must contain only global integer ranks")


def _layout_descriptor(value, *, torch, DTensor):
    if not isinstance(value, DTensor):
        if value.device.type == "meta":
            raise ValueError("meta tensors do not have digestible actor bytes")
        local = value
        descriptor = (False, value.device.type, None, None, value.device.type)
    else:
        mesh = value.device_mesh
        local = value.to_local()
        if not isinstance(local, torch.Tensor):
            raise TypeError("DTensor.to_local() must return a local Tensor")
        if (local.device.type == "meta" or local.layout != torch.strided
                or local.dtype != value.dtype or local.device.type != mesh.device_type
                or local.numel() > value.numel()):
            raise ValueError("DTensor has invalid non-meta local tensor metadata")
        mesh_descriptor = (
            mesh.device_type,
            tuple(int(dim) for dim in mesh.shape),
            None if mesh.mesh_dim_names is None else tuple(mesh.mesh_dim_names),
            _rank_tuple(mesh.mesh.tolist()),
        )
        placements = tuple(
            (type(item).__module__, type(item).__qualname__, repr(item))
            for item in value.placements
        )
        descriptor = (True, value.device.type, mesh_descriptor, placements,
                      local.device.type)
    local_descriptor = (str(local.dtype), local.device.type, str(local.layout))
    return descriptor, local_descriptor


def _state_metadata(state: Mapping[str, Any], canonicalize_name):
    import torch
    from torch.distributed.tensor import DTensor

    if not isinstance(state, Mapping):
        raise TypeError("actor state must be a mapping")
    items = list(state.items())
    if not items:
        raise ValueError("actor state must be nonempty")
    rows = []
    seen = set()
    total_bytes = 0
    for name, value in items:
        canonical = _canonical_name(name, canonicalize_name)
        if canonical in seen:
            raise ValueError("actor state names collide after canonicalization")
        seen.add(canonical)
        if not isinstance(value, torch.Tensor):
            raise TypeError("actor state values must be dense tensors")
        if value.layout != torch.strided or value.is_quantized:
            raise TypeError("actor state values must use dense strided tensor storage")
        layout, local = _layout_descriptor(value, torch=torch, DTensor=DTensor)
        shape = tuple(int(dim) for dim in value.shape)
        elements = math.prod(shape) if shape else 1
        nbytes = elements * int(value.element_size())
        if nbytes > MAX_LOGICAL_TENSOR_BYTES:
            raise ValueError("logical actor tensor exceeds the 1 GiB streaming bound")
        total_bytes += nbytes
        if total_bytes > MAX_LOGICAL_STATE_BYTES:
            raise ValueError("logical actor state exceeds the 8 GiB streaming bound")
        # Worker sorts by original state-dict name; canonical name is in header.
        rows.append((name, canonical, value, str(value.dtype), shape, nbytes))
        # The local metadata is validated locally but omitted from cross-rank
        # equality because uneven sharding can produce different local shapes.
        rows[-1] += (layout, local)
    rows.sort(key=lambda row: row[0])
    metadata = tuple((row[0], row[1], row[3], row[4], row[5], row[6], row[7])
                     for row in rows)
    return rows, metadata


def _collective_packet(packet: dict[str, Any], *, process_group=None):
    import torch.distributed as dist
    if not dist.is_available() or not dist.is_initialized():
        return [packet]
    world = dist.get_world_size(process_group)
    gathered = [None] * world
    dist.all_gather_object(gathered, packet, group=process_group)
    return gathered


def _require_preflight_consensus(packets, *, local_exception=None):
    errors = [packet.get("error") for packet in packets if packet.get("error") is not None]
    if errors:
        detail = "; ".join(str(item) for item in errors)
        raise ValueError("actor digest preflight failed on at least one rank: " + detail) from local_exception
    metadata = [packet.get("metadata") for packet in packets]
    if metadata and any(item != metadata[0] for item in metadata[1:]):
        raise ValueError("actor digest names/shapes/dtypes/layouts differ across ranks")


def _chunk_contiguous_logical(tensor, *, max_block_bytes: int) -> Iterator[Any]:
    """Yield row-major chunks without flatten-copying a noncontiguous tensor."""
    elements_per_chunk = max(1, max_block_bytes // int(tensor.element_size()))
    if tensor.is_contiguous():
        flat = tensor.reshape(-1)
        for start in range(0, flat.numel(), elements_per_chunk):
            yield flat[start:start + elements_per_chunk]
        return
    if tensor.ndim == 0:
        yield tensor.reshape(1)
        return
    if tensor.ndim == 1:
        for start in range(0, tensor.numel(), elements_per_chunk):
            yield tensor[start:start + elements_per_chunk].contiguous()
        return
    for index in range(tensor.shape[0]):
        yield from _chunk_contiguous_logical(tensor[index], max_block_bytes=max_block_bytes)


def _hash_tensor_bytes(hashers, tensor, *, max_block_bytes: int) -> None:
    import torch
    for chunk in _chunk_contiguous_logical(tensor, max_block_bytes=max_block_bytes):
        # Singleton strided slices can report contiguous while retaining
        # stride!=1; dtype reinterpretation requires a real dense destination.
        cpu_chunk = torch.empty(chunk.numel(), dtype=chunk.dtype, device="cpu")
        cpu_chunk.copy_(chunk.detach().reshape(-1))
        cpu_bytes = cpu_chunk.view(torch.uint8)
        raw_view = memoryview(cpu_bytes.numpy())
        if raw_view.nbytes > max_block_bytes:
            raise RuntimeError("CPU digest block exceeded its configured byte bound")
        for hasher in hashers:
            hasher.update(raw_view)
        # memoryview/NumPy share the bounded uint8 tensor buffer; no bytes copy.
        raw_view.release()
        del raw_view, cpu_bytes, cpu_chunk, chunk


def streaming_actor_weight_digest(state: Mapping[str, Any], *,
        canonicalize_name: Callable[[str], str] | None = None,
        process_group=None, max_block_bytes: int = MAX_CPU_HASH_BLOCK_BYTES) -> str:
    """Hash logical state exactly like worker reference, using bounded copies.

    DTensor parameters are gathered one at a time, capped at 1 GiB each. CPU
    transfer/hash blocks are at most 16 MiB and total logical state at most 8
    GiB. Preflight compares DTensor-vs-Tensor type, device type, mesh shape,
    dimension names, global rank mesh and placement representations on all
    ranks before any full_tensor collective.
    """
    import torch
    from torch.distributed.tensor import DTensor

    rows = metadata = None
    local_exception = None
    local_error = None
    try:
        if (type(max_block_bytes) is not int or max_block_bytes < 1
                or max_block_bytes > MAX_CPU_HASH_BLOCK_BYTES):
            raise ValueError("max_block_bytes must be in [1, 16 MiB]")
        rows, metadata = _state_metadata(state, canonicalize_name)
        if rows and max_block_bytes < max(int(row[2].element_size()) for row in rows):
            raise ValueError("CPU hash block must fit at least one tensor element")
    except Exception as exc:
        local_exception = exc
        local_error = f"{type(exc).__name__}:{exc}"
    packets = _collective_packet({"error": local_error, "metadata": metadata},
                                 process_group=process_group)
    _require_preflight_consensus(packets, local_exception=local_exception)
    assert rows is not None

    global_hasher = hashlib.sha256()
    for (_original_name, canonical, value, dtype_name, shape, _nbytes,
         _layout, _local_metadata) in rows:
        header = repr((canonical, dtype_name, shape)).encode()
        tensor_hasher = hashlib.sha256()
        local_exception = None
        local_error = None
        try:
            logical = value.detach()
            if isinstance(logical, DTensor):
                logical = logical.full_tensor()
            if (tuple(logical.shape) != shape or str(logical.dtype) != dtype_name
                    or logical.layout != torch.strided):
                raise ValueError("gathered logical tensor metadata changed")
            global_hasher.update(header)
            tensor_hasher.update(header)
            _hash_tensor_bytes((global_hasher, tensor_hasher), logical,
                               max_block_bytes=max_block_bytes)
        except Exception as exc:
            local_exception = exc
            local_error = f"{type(exc).__name__}:{exc}"
        packets = _collective_packet({
            "error": local_error,
            "tensor_sha256": None if local_error else tensor_hasher.hexdigest(),
        }, process_group=process_group)
        errors = [packet.get("error") for packet in packets if packet.get("error") is not None]
        if errors:
            detail = "; ".join(str(item) for item in errors)
            raise RuntimeError("actor digest tensor failed on at least one rank: " + detail) from local_exception
        tensor_digests = [packet.get("tensor_sha256") for packet in packets]
        if len(set(tensor_digests)) != 1:
            raise ValueError("logical actor tensor bytes differ across ranks")
        del logical

    digest = global_hasher.hexdigest()
    packets = _collective_packet({"error": None, "digest": digest},
                                 process_group=process_group)
    if any(packet.get("digest") != digest for packet in packets):
        raise ValueError("complete actor digest differs across ranks")
    return digest


def actor_weight_digest_factory(*, trainer) -> str:
    """Drop-in callback shape for JournalActionWindowDataLoader configs."""
    import torch.distributed as dist
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("actor digest requires an initialized Trainer DP group")
    process_group = trainer.parallel_dims.get_mesh("batch").get_group()
    try:
        if len(trainer.model_parts) != 1:
            raise ValueError("actor digest requires exactly one actor model part")
        state = trainer.model_parts[0].state_dict()
    except Exception:
        # All ranks still enter digest preflight; peers do not wait forever at
        # a later DTensor gather when this rank cannot produce its state map.
        state = {}
    return streaming_actor_weight_digest(state, process_group=process_group)

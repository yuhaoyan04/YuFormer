"""Lazy owned CUDA child model factory for the existing TensorCachedSampler.

This candidate only builds/installs the raw YuFormerModel used by
TensorCachedSampler. It does not replace the sampler, worker, journal, or ACK.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

_DEVICE = "cuda:0"
_MAX_BLOCK_BYTES = 16 << 20
_ALLOWED_DCP_SIDE_ROOTS = frozenset({"optimizer", "lr_scheduler", "train_state", "dataloader", "rl_rank_rng"})
_MAX_CUDA_RL_DCP_FILES = 8192
_MAX_CUDA_RL_DCP_BYTES = 64 << 30
_MAX_RANK_RNG_PAYLOAD = 4 << 20
_RL_RNG_METADATA_FIELDS = frozenset(['rl_rank_rng.schema', 'rl_rank_rng.rank_states', 'rl_rank_rng.identity.rl_identity', 'rl_rank_rng.identity.window_source_identity', 'rl_rank_rng.identity.topology.data_parallel_replicate_degree', 'rl_rank_rng.identity.topology.data_parallel_shard_degree', 'rl_rank_rng.identity.topology.tensor_parallel_degree', 'rl_rank_rng.identity.topology.context_parallel_degree', 'rl_rank_rng.identity.topology.pipeline_parallel_degree', 'rl_rank_rng.identity.topology.expert_parallel_degree', 'rl_rank_rng.identity.topology.world_size'])
_MODEL_STATE_ROOTS = frozenset({"embed_tokens", "layers", "final_norm", "lm_head"})


def _sha256(value: Any, label: str) -> str:
    import re
    if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def configure_gpu_sampler_model(model_config_dict, semantic_sha256,
        expected_actor_sha256, parent_checkpoint_path, *, preset, model_config_path):
    """Return an explicit serializable factory spec; allocate no model/GPU state."""
    if not isinstance(model_config_dict, Mapping) or not model_config_dict:
        raise TypeError("resolved ModelConfig mapping is required")
    config = dict(model_config_dict)
    if any(type(key) is not str for key in config):
        raise ValueError("resolved model config keys must be strings")
    import json
    config = json.loads(json.dumps(config, sort_keys=True, allow_nan=False))
    semantic = _sha256(semantic_sha256, "semantic model config SHA")
    actor = _sha256(expected_actor_sha256, "initial actor weight SHA")
    if type(preset) is not str or not preset:
        raise ValueError("sealed model preset is required")
    config_path = Path(model_config_path)
    if not config_path.is_absolute() or config_path.is_symlink():
        raise ValueError("model config path must be absolute and non-symlink")
    parent = Path(parent_checkpoint_path)
    if (not parent.is_absolute() or parent.is_symlink()
            or parent.resolve(strict=False) != parent):
        raise ValueError("parent DCP path must be absolute, normalized and non-symlink")
    from types import SimpleNamespace
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig as RLModelConfig
    from yuformer_rl.tensor_cached_sampler import model_config_sha256
    observed = model_config_sha256(SimpleNamespace(config=RLModelConfig(**config)))
    if observed != semantic:
        raise ValueError("sampler model config differs from the sealed semantic identity")
    return {
        "schema": "full152-gpu-sampler-factory-spec-v1",
        "model_config": config,
        "semantic_sha256": semantic,
        "initial_actor_sha256": actor,
        "parent_checkpoint_path": str(parent),
        "preset": preset,
        "model_config_path": str(config_path),
    }


def _validate_factory_spec(spec: Mapping[str, Any]) -> tuple[dict[str, Any], str, str, str, str, str]:
    required = {"schema", "model_config", "semantic_sha256", "initial_actor_sha256",
                "parent_checkpoint_path", "preset", "model_config_path"}
    if (not isinstance(spec, Mapping)
            or set(spec) != required
            or spec.get("schema") != "full152-gpu-sampler-factory-spec-v1"):
        raise ValueError("exact full-profile factory spec is required in spawned child")
    config = spec.get("model_config")
    if not isinstance(config, Mapping) or not config:
        raise ValueError("factory spec lacks resolved model config")
    semantic = _sha256(spec.get("semantic_sha256"), "semantic model config SHA")
    actor = _sha256(spec.get("initial_actor_sha256"), "initial actor weight SHA")
    parent = spec.get("parent_checkpoint_path")
    preset = spec.get("preset")
    config_path = spec.get("model_config_path")
    if type(parent) is not str or type(preset) is not str or type(config_path) is not str:
        raise ValueError("factory spec path/preset fields are malformed")
    parent_path = Path(parent)
    yaml_path = Path(config_path)
    if (not parent_path.is_absolute() or parent_path.is_symlink()
            or parent_path.resolve(strict=False) != parent_path
            or not yaml_path.is_absolute() or yaml_path.is_symlink()
            or yaml_path.resolve(strict=False) != yaml_path):
        raise ValueError("factory spec paths must be normalized absolute non-symlinks")
    from types import SimpleNamespace
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig as RLModelConfig
    from yuformer_rl.tensor_cached_sampler import model_config_sha256
    observed = model_config_sha256(SimpleNamespace(config=RLModelConfig(**dict(config))))
    if observed != semantic:
        raise ValueError("serialized model config does not match its semantic identity")
    if type(preset) is not str or not preset:
        raise ValueError("factory spec preset is invalid")
    return dict(config), semantic, actor, parent, preset, config_path


def _require_gpu_child(device: str) -> None:
    import torch
    import torch.distributed as dist
    if device != _DEVICE:
        raise ValueError("full-profile sampler device is fixed to visible cuda:0")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("full-profile sampler requires an owned CUDA child")
    if torch.cuda.current_device() != 0:
        raise RuntimeError("managed sampler child did not bind visible cuda:0")
    if dist.is_available() and dist.is_initialized():
        raise RuntimeError("sampler child must stay outside the learner NCCL process group")


def build_gpu_sampler_model(model_config, *, factory_spec, device="cuda:0",
        param_dtype=None, compute_dtype=None):
    """Build raw YuFormerModel for TensorCachedSampler, directly on CUDA.

    The supervisor passes the serialized spec into its spawned child. This
    method is called lazily after that child validates its managed NodeContext.
    """
    import torch
    _require_gpu_child(device)
    sealed_config, semantic, actor, _parent, preset, config_path = _validate_factory_spec(factory_spec)
    if not isinstance(model_config, Mapping) or dict(model_config) != sealed_config:
        raise ValueError("child model config differs from serialized factory spec")
    if param_dtype is None:
        param_dtype = torch.float32
    if compute_dtype is None:
        compute_dtype = torch.bfloat16
    if param_dtype != torch.float32 or compute_dtype != torch.bfloat16:
        raise ValueError("sampler stores FP32 weights and uses BF16 compute only")

    from yuformer_model.config import ModelConfig
    config = ModelConfig.from_preset(preset, Path(config_path))
    from yuformer_rl.tensor_cached_sampler import model_config_sha256
    config_view = type("ConfigView", (), {"config": config})()
    if model_config_sha256(config_view) != semantic:
        raise ValueError("preset/YAML resolved config differs from the sealed sampler SHA")

    from yuformer_model.attention import precompute_rope_freqs
    from yuformer_model.model import YuFormerModel
    cuda_device = torch.device(device)
    with torch.device("meta"):
        model = YuFormerModel(config)
    model.to_empty(device=cuda_device)
    if config.tie_word_embeddings:
        model.lm_head = model.embed_tokens
    model._init_parameters()
    # Raw YuFormerModel registers these as nonpersistent buffers, so DCP
    # does not carry them; recreate the small RoPE tables on this device.
    cos, sin = precompute_rope_freqs(
        config.head_dim, config.max_seq_len, config.rope_base, config.rope_percent,
    )
    model.rope_cos = cos.to(device=cuda_device)
    model.rope_sin = sin.to(device=cuda_device)
    if config.tie_word_embeddings and model.lm_head.weight is not model.embed_tokens.weight:
        raise RuntimeError("raw YuFormerModel tied weights lost object identity")
    model.eval()
    # Explicit inference dtype profile: retain FP32 master/object/digest while
    # the cache builder creates a separately capped BF16 parameter view.
    from yuformer_rl.cached_policy import (BF16_GPU_CACHED_VIEW_V1,
        MAX_BF16_GPU_CACHED_VIEW_BYTES)
    model._yuformer_sampler_compute_profile = BF16_GPU_CACHED_VIEW_V1
    model._yuformer_sampler_compute_view_max_bytes = MAX_BF16_GPU_CACHED_VIEW_BYTES
    for parameter in model.parameters():
        if parameter.dtype != torch.float32 or parameter.device != cuda_device:
            raise RuntimeError("sampler parameters must be FP32 on owned CUDA child")
        parameter.requires_grad_(False)
    setattr(model, "_yuformer_sampler_factory_spec_sha256", hashlib.sha256(
        __import__("json").dumps(dict(factory_spec), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest())
    return model


def _model_namespace(model_state: Mapping[str, Any], metadata, prefix: str) -> dict[str, Any]:
    import torch
    entries = getattr(metadata, "state_dict_metadata", None)
    if (not isinstance(entries, Mapping) or not entries
            or any(type(name) is not str for name in entries)):
        raise ValueError("DCP metadata has no typed string key map")
    expected = {prefix + name for name in model_state}
    names = set(entries)
    if not expected.issubset(names):
        raise ValueError("DCP model namespace is incomplete")
    for name, tensor in model_state.items():
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
            raise ValueError("sampler destination state must contain FP32 tensors")
        item = entries[prefix + name]
        size = getattr(item, "size", None)
        props = getattr(item, "properties", None)
        if (tuple(size or ()) != tuple(tensor.shape)
                or getattr(props, "dtype", None) != torch.float32):
            raise ValueError(f"DCP tensor geometry/dtype mismatch: {name}")
    for name in names - expected:
        if prefix and name.startswith(prefix):
            remainder = name[len(prefix):]
            if remainder.split(".", 1)[0] in _MODEL_STATE_ROOTS:
                raise ValueError("DCP contains an unrecognized extra actor model key")
        elif not prefix and name.split(".", 1)[0] in _MODEL_STATE_ROOTS:
            raise ValueError("DCP contains an unrecognized extra actor model key")
        root = name.split(".", 1)[0]
        if root not in _ALLOWED_DCP_SIDE_ROOTS:
            raise ValueError("DCP contains an unknown root outside model/optimizer/trainer state")
    return {prefix + name: tensor for name, tensor in model_state.items()}


def _worker_compatible_local_digest(state: Mapping[str, Any], *, max_block_bytes=_MAX_BLOCK_BYTES,
        require_cuda=False) -> str:
    """Exact worker digest over ordinary tensors, with bounded host hash blocks."""
    import torch
    from torch.distributed.tensor import DTensor
    from yuformer_rl_ext.actor_weight_digest import (
        MAX_CPU_HASH_BLOCK_BYTES, _hash_tensor_bytes, _state_metadata,
    )
    if type(max_block_bytes) is not int or not 1 <= max_block_bytes <= MAX_CPU_HASH_BLOCK_BYTES:
        raise ValueError("max_block_bytes must be in [1, 16 MiB]")
    if not isinstance(state, Mapping) or not state or any(isinstance(value, DTensor) for value in state.values()):
        raise TypeError("rank-zero sampler digest requires nonempty ordinary tensors, not DTensor")
    def core_name(name: str) -> str:
        return name if name.startswith("core.") else "core." + name
    rows, _metadata = _state_metadata(state, canonicalize_name=core_name)
    hasher = hashlib.sha256()
    for _original, canonical, tensor, dtype_name, shape, _nbytes, _layout, _local in rows:
        if (not isinstance(tensor, torch.Tensor)
                or (require_cuda and tensor.device.type != "cuda")):
            raise ValueError("sampler digest tensor has the wrong device")
        hasher.update(repr((canonical, dtype_name, shape)).encode())
        _hash_tensor_bytes((hasher,), tensor, max_block_bytes=max_block_bytes)
    return hasher.hexdigest()


def _project_rl_checkpoint_metadata(metadata, file_sizes, storage_data):
    """Validate and omit the exact RL rank-RNG side envelope without reading it."""
    from pathlib import PurePosixPath
    from types import SimpleNamespace
    from collections.abc import Mapping as ABCMapping
    from torch.distributed.checkpoint.metadata import BytesStorageMetadata

    state_meta = getattr(metadata, "state_dict_metadata", None)
    if (not isinstance(state_meta, ABCMapping) or not isinstance(storage_data, ABCMapping)
            or len(state_meta) > 65536 or len(storage_data) > 65536):
        raise ValueError("RL DCP metadata mappings exceed the bounded schema")
    present_rng = {key for key in state_meta if type(key) is str and key.startswith("rl_rank_rng.")}
    if not present_rng:
        # Native SFT has no RL RNG envelope; the unchanged strict SFT
        # validator below still checks every state root and model chunk.
        return metadata, ()
    if present_rng != _RL_RNG_METADATA_FIELDS:
        raise ValueError("RL checkpoint rank-RNG metadata fields differ from the known schema")
    by_fqn = {}
    for index, info in storage_data.items():
        fqn = getattr(index, "fqn", None)
        if type(fqn) is not str or fqn not in state_meta:
            raise ValueError("DCP storage metadata has an unknown state key")
        by_fqn.setdefault(fqn, []).append((index, info))
    allowed_roots = {"core", *_MODEL_STATE_ROOTS, *_ALLOWED_DCP_SIDE_ROOTS, "rl_rank_rng"}
    for fqn in state_meta:
        if type(fqn) is not str or fqn.split(".", 1)[0] not in allowed_roots:
            raise ValueError("DCP metadata contains an unknown state root")

    def checked_range(fqn, index, info, *, max_length):
        rel = getattr(info, "relative_path", None)
        path = PurePosixPath(rel) if type(rel) is str else None
        off, length = getattr(info, "offset", None), getattr(info, "length", None)
        if (path is None or not rel or path.is_absolute() or path.as_posix() != rel
                or any(part in ("", ".", "..") for part in path.parts)
                or rel not in file_sizes or type(off) is not int or off < 0
                or type(length) is not int or not 0 < length <= max_length
                or off + length > file_sizes[rel]):
            raise ValueError("DCP storage range is outside the bounded file census")
        return rel, off, off + length, fqn

    rng_ranges = []
    # DCP flattens the identity/topology mapping into eleven byte leaves.
    # Caps apply to serialized storage extents, not Python string lengths.
    caps = {key: 16 << 10 for key in _RL_RNG_METADATA_FIELDS}
    caps["rl_rank_rng.rank_states"] = _MAX_RANK_RNG_PAYLOAD
    for fqn in sorted(_RL_RNG_METADATA_FIELDS):
        item = state_meta[fqn]
        entries = by_fqn.get(fqn, ())
        if (not isinstance(item, BytesStorageMetadata) or len(entries) != 1
                or getattr(entries[0][0], "offset", None) is not None):
            raise ValueError("RL rank-RNG metadata is not a single bounded byte field")
        rng_ranges.append(checked_range(fqn, entries[0][0], entries[0][1], max_length=caps[fqn]))
    rng_ranges.sort()
    for left, right in zip(rng_ranges, rng_ranges[1:]):
        if left[0] == right[0] and right[1] < left[2]:
            raise ValueError("RL rank-RNG metadata storage ranges overlap")

    model_ranges = []
    for fqn, entries in by_fqn.items():
        root = fqn.split(".", 1)[0]
        if fqn.startswith("core.") or root in _MODEL_STATE_ROOTS:
            for index, info in entries:
                model_ranges.append(checked_range(fqn, index, info, max_length=_MAX_CUDA_RL_DCP_BYTES))
    for rng_rel, rng_start, rng_end, _ in rng_ranges:
        for model_rel, model_start, model_end, _ in model_ranges:
            if rng_rel == model_rel and max(rng_start, model_start) < min(rng_end, model_end):
                raise ValueError("RL rank-RNG bytes overlap actor model tensor storage")

    projected_state = {key: value for key, value in state_meta.items()
        if not key.startswith("rl_rank_rng.")}
    projected_storage = {index: info for index, info in storage_data.items()
        if not index.fqn.startswith("rl_rank_rng.")}
    return SimpleNamespace(state_dict_metadata=projected_state,
        storage_data=projected_storage), tuple(sorted(_RL_RNG_METADATA_FIELDS))


def preflight_gpu_sampler_policy_checkpoint_metadata(model, checkpoint_path, *,
        expected_model_config_sha256):
    """Metadata-only preflight; no DCP payload (including rank RNG) is read."""
    import torch.distributed.checkpoint as dcp
    from yuformer_rl.tensor_cached_sampler import model_config_sha256
    if model_config_sha256(model) != expected_model_config_sha256:
        raise ValueError("sampler model config differs before metadata preflight")
    path = Path(checkpoint_path)
    if (not path.is_absolute() or path.is_symlink() or not path.is_dir()
            or path.resolve(strict=True) != path):
        raise ValueError("DCP folder must be absolute, normalized, and non-symlink")
    from yuformer_rl_ext.native_sft_checkpoint_reader import (
        MAX_FILE_BYTES, MAX_METADATA_BYTES, MAX_MODEL_STATE_BYTES,
        _census, _validate_tensor_chunks,
    )
    before = _census(path)
    if len(before) > _MAX_CUDA_RL_DCP_FILES:
        raise ValueError("RL DCP file roster exceeds the bounded CUDA full152 cap")
    sizes = {rel: ident[3] for rel, ident in before.items()}
    if (sum(sizes.values()) > _MAX_CUDA_RL_DCP_BYTES
            or any(size > MAX_FILE_BYTES for size in sizes.values())):
        raise ValueError("RL DCP files exceed the bounded generation/per-file cap")
    metadata_size = sizes.get(".metadata", -1)
    if metadata_size < 0 or metadata_size > MAX_METADATA_BYTES:
        raise ValueError("DCP metadata exceeds native reader cap")
    metadata = dcp.FileSystemReader(str(path)).read_metadata()
    projection, rng_fields = _project_rl_checkpoint_metadata(
        metadata, sizes, metadata.storage_data)
    _validate_tensor_chunks(projection, sizes, projection.storage_data)
    state = model.state_dict()
    model_keys = set(state)
    metadata_keys = set(metadata.state_dict_metadata)
    prefixed = {"core." + key for key in model_keys}
    if prefixed.issubset(metadata_keys):
        prefix = "core."
    elif model_keys.issubset(metadata_keys):
        prefix = ""
    else:
        raise ValueError("DCP model key namespace is incomplete")
    target = _model_namespace(state, metadata, prefix)
    selected_payload_bytes = sum(int(info.length) for index, info in metadata.storage_data.items()
        if index.fqn.startswith(prefix) and index.fqn[len(prefix):] in model_keys)
    if selected_payload_bytes <= 0 or selected_payload_bytes > min(MAX_MODEL_STATE_BYTES, 8 << 30):
        raise ValueError("selected actor model payload exceeds the explicit CUDA cap")
    if _census(path) != before:
        raise ValueError("DCP file identities changed during metadata preflight")
    return {"before": before, "target": target,
        "selected_payload_bytes": selected_payload_bytes,
        "rl_rank_rng_metadata_fields": rng_fields, "payload_read": False}


def install_gpu_sampler_policy_checkpoint(model, *, checkpoint_path,
        expected_model_config_sha256, expected_actor_weight_sha256, device="cuda:0"):
    """Load one exact model-only DCP namespace in-place; outer journal owns ACK."""
    import torch
    import torch.distributed.checkpoint as dcp
    if getattr(model, "_yuformer_sampler_install_terminal", False):
        raise RuntimeError("sampler model is terminal after a previous failed DCP mutation")
    _require_gpu_child(device)
    if type(expected_model_config_sha256) is not str:
        raise ValueError("DCP model config SHA is required")
    expected_actor = _sha256(expected_actor_weight_sha256, "expected actor weight SHA")
    from yuformer_rl.tensor_cached_sampler import model_config_sha256
    if model_config_sha256(model) != expected_model_config_sha256:
        raise ValueError("sampler model config changed before DCP install")
    state = model.state_dict()
    if (not state or any(not isinstance(value, torch.Tensor)
            or value.device.type != "cuda" or value.dtype != torch.float32
            for value in state.values())):
        raise ValueError("DCP destination must be complete FP32 CUDA model state")
    from yuformer_rl_ext.native_sft_checkpoint_reader import _census
    path = Path(checkpoint_path)
    preflight = preflight_gpu_sampler_policy_checkpoint_metadata(model, path,
        expected_model_config_sha256=expected_model_config_sha256)
    before, target = preflight["before"], preflight["target"]
    selected_payload_bytes = preflight["selected_payload_bytes"]
    with torch.no_grad():
        try:
            dcp.load(target, checkpoint_id=str(path), no_dist=True)
            if _census(path) != before:
                raise RuntimeError("DCP file identities changed during model load")
            if (model.config.tie_word_embeddings
                    and model.lm_head.weight is not model.embed_tokens.weight):
                raise RuntimeError("DCP load broke tied embedding/output-head alias")
            observed = _worker_compatible_local_digest(model.state_dict(), require_cuda=True)
            if observed != expected_actor:
                raise ValueError("installed actor digest differs from Root/journal policy identity")
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            return observed
        except BaseException:
            setattr(model, "_yuformer_sampler_install_terminal", True)
            raise


def gpu_worker_model_factory(model_config, *, factory_spec):
    """Spawn-child factory; returns fresh, unactivated raw CUDA model only.

    The caller must validate the managed-child NodeContext before invocation,
    then install a DCP policy into a separate staged model before activating it.
    """
    _validate_factory_spec(factory_spec)
    import torch
    return build_gpu_sampler_model(
        model_config, factory_spec=factory_spec, device=_DEVICE,
        param_dtype=torch.float32, compute_dtype=torch.bfloat16,
    )


def stage_gpu_sampler_policy_checkpoint(model_config, *, factory_spec,
        checkpoint_path, expected_model_config_sha256,
        expected_actor_weight_sha256, device="cuda:0"):
    """Build and install into a new model; caller swaps only after full success.

    The current active sampler is never mutated. On any DCP or digest failure,
    this function raises and the caller must keep its old model and policy head.
    """
    staged = build_gpu_sampler_model(
        model_config, factory_spec=factory_spec, device=device,
    )
    observed = install_gpu_sampler_policy_checkpoint(
        staged, checkpoint_path=checkpoint_path,
        expected_model_config_sha256=expected_model_config_sha256,
        expected_actor_weight_sha256=expected_actor_weight_sha256,
        device=device,
    )
    return staged, observed


def bf16_generation_callable(sampler, original_generate_group, *, context_guard=None):
    """Return a nonrecursive wrapper around a captured bound sampler method.

    Capture `original = sampler.generate_group` before installing this wrapper.
    An optional guard is called immediately before and after generation, on the
    same thread as the wrapped call, to preserve the child's NodeContext fence.
    """
    import torch
    from yuformer_rl.tensor_cached_sampler import TensorCachedSampler
    if not isinstance(sampler, TensorCachedSampler):
        raise TypeError("existing TensorCachedSampler instance required")
    if (not callable(original_generate_group)
            or getattr(original_generate_group, "__self__", None) is not sampler):
        raise TypeError("original bound TensorCachedSampler.generate_group is required")
    model = getattr(sampler, "model", None)
    if model is None or not any(True for _ in model.parameters()):
        raise ValueError("BF16 GPU wrapper requires an installed CUDA TensorCachedSampler")
    if any(parameter.device != torch.device("cuda:0") for parameter in model.parameters()):
        raise ValueError("GPU sampler parameters must remain on owned visible cuda:0")
    from yuformer_rl.cached_policy import BF16_GPU_CACHED_VIEW_V1
    if getattr(model, "_yuformer_sampler_compute_profile", None) != BF16_GPU_CACHED_VIEW_V1:
        raise ValueError("full GPU sampler requires the explicit BF16 cached compute profile")
    cap = getattr(model, "_yuformer_sampler_compute_view_max_bytes", None)
    from yuformer_rl.cached_policy import MAX_BF16_GPU_CACHED_VIEW_BYTES
    if type(cap) is not int or not 1 <= cap <= MAX_BF16_GPU_CACHED_VIEW_BYTES:
        raise ValueError("full GPU sampler requires a bounded BF16 compute-view cap")
    parameters = list(model.parameters())
    if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters):
        raise ValueError("FP32 master parameters are required by the BF16 compute view")
    if getattr(model, "_yuformer_sampler_install_terminal", False):
        raise RuntimeError("sampler is terminal after a failed DCP mutation")
    if context_guard is not None and not callable(context_guard):
        raise TypeError("context_guard must be callable")

    def wrapped(*args, **kwargs):
        if context_guard is not None:
            context_guard()
        try:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return original_generate_group(*args, **kwargs)
        finally:
            if context_guard is not None:
                context_guard()
    return wrapped


def generate_group_with_bf16_autocast(sampler, **kwargs):
    """Convenience call through the existing sampler's original bound method."""
    original = sampler.generate_group
    return bf16_generation_callable(sampler, original)(**kwargs)


def gpu_callback_selectors():
    """Attestation selector set; never pass this mapping as loader config kwargs."""
    module = "yuformer_rl_ext.full152_gpu_sampler"
    return {
        "configure_model": f"{module}:configure_gpu_sampler_model",
        "model_factory": f"{module}:gpu_worker_model_factory",
        "model_installer": f"{module}:install_gpu_sampler_policy_checkpoint",
        "staged_model_installer": f"{module}:stage_gpu_sampler_policy_checkpoint",
        "group_generation_wrapper": f"{module}:bf16_generation_callable",
    }

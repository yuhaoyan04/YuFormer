import copy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata, TensorProperties, TensorStorageMetadata,
)

from yuformer_rl_ext.full152_gpu_sampler import (
    _project_rl_checkpoint_metadata,
    preflight_gpu_sampler_policy_checkpoint_metadata,
)
from yuformer_rl_ext.native_sft_checkpoint_reader import _census
from yuformer_rl.tensor_cached_sampler import model_config_sha256
from test_native_sft_parent_enrolment import _save_real_tiny_sft_manager, _tiny_contract
from test_tiny_actual_grpo_trainstep_dcp import _finish, _make_context


@pytest.fixture
def real_rl_metadata(tmp_path):
    assert not dist.is_initialized() and not torch.cuda.is_available()
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'gloo'}", rank=0, world_size=1)
    active = []
    try:
        root = tmp_path / "run"
        root.mkdir()
        _trainer, actor, _worker, _optim, _sched, loader, manager = _make_context(root, run_intent="new_run")
        active.append((manager, loader))
        assert manager.load()
        generation = loader.journal.dcp_bridge_state()["generation_id"]
        checkpoint = Path(manager.folder) / ("generation-" + generation)
        metadata = dcp.FileSystemReader(str(checkpoint)).read_metadata()
        sizes = {name: identity[3] for name, identity in _census(checkpoint).items()}
        yield metadata, sizes
    finally:
        if active:
            _finish(manager, loader, active)
        if dist.is_initialized():
            dist.destroy_process_group()


def test_real_sft_checkpoint_without_rl_rng_remains_compatible(tmp_path):
    contract = _tiny_contract(tmp_path)
    cfg, checkpoint, _weight = _save_real_tiny_sft_manager(contract, tmp_path)
    model = cfg.model_spec.model.build().core  # only the tiny fixture
    with patch.object(dcp, "load", side_effect=AssertionError("payload forbidden")), \
         patch.object(dcp.FileSystemReader, "read_data", side_effect=AssertionError("payload forbidden")):
        result = preflight_gpu_sampler_policy_checkpoint_metadata(
            model, checkpoint, expected_model_config_sha256=model_config_sha256(model))
    assert result["payload_read"] is False
    assert result["rl_rank_rng_metadata_fields"] == ()
    assert result["selected_payload_bytes"] > 0


def test_missing_flattened_rng_identity_is_rejected(real_rl_metadata):
    metadata, sizes = real_rl_metadata
    metadata = copy.deepcopy(metadata)
    del metadata.state_dict_metadata["rl_rank_rng.identity.topology.world_size"]
    with pytest.raises(ValueError, match="metadata fields"):
        _project_rl_checkpoint_metadata(metadata, sizes, metadata.storage_data)


def test_unknown_rng_leaf_is_rejected(real_rl_metadata):
    metadata, sizes = real_rl_metadata
    metadata = copy.deepcopy(metadata)
    metadata.state_dict_metadata["rl_rank_rng.extra"] = metadata.state_dict_metadata["rl_rank_rng.schema"]
    with pytest.raises(ValueError, match="metadata fields"):
        _project_rl_checkpoint_metadata(metadata, sizes, metadata.storage_data)


def test_rng_tensor_cannot_substitute_for_byte_envelope(real_rl_metadata):
    metadata, sizes = real_rl_metadata
    metadata = copy.deepcopy(metadata)
    metadata.state_dict_metadata["rl_rank_rng.schema"] = TensorStorageMetadata(
        properties=TensorProperties(dtype=torch.float32), size=torch.Size([1]),
        chunks=[ChunkStorageMetadata(offsets=torch.Size([0]), sizes=torch.Size([1]))])
    with pytest.raises(ValueError, match="single bounded byte field"):
        _project_rl_checkpoint_metadata(metadata, sizes, metadata.storage_data)


def test_rng_storage_cannot_alias_model_tensor_bytes(real_rl_metadata):
    metadata, sizes = real_rl_metadata
    metadata = copy.deepcopy(metadata)
    rng_index = next(index for index in metadata.storage_data if index.fqn == "rl_rank_rng.schema")
    actor_info = next(info for index, info in metadata.storage_data.items() if index.fqn.startswith("core."))
    metadata.storage_data[rng_index] = replace(metadata.storage_data[rng_index],
        relative_path=actor_info.relative_path, offset=actor_info.offset, length=1)
    with pytest.raises(ValueError, match="overlap"):
        _project_rl_checkpoint_metadata(metadata, sizes, metadata.storage_data)


def test_rng_schema_serialized_extent_cap_is_enforced(real_rl_metadata):
    metadata, sizes = real_rl_metadata
    metadata = copy.deepcopy(metadata)
    sizes = dict(sizes)
    rng_index = next(index for index in metadata.storage_data if index.fqn == "rl_rank_rng.schema")
    info = metadata.storage_data[rng_index]
    oversized = (16 << 10) + 1
    metadata.storage_data[rng_index] = replace(info, length=oversized)
    sizes[info.relative_path] = max(sizes[info.relative_path], info.offset + oversized)
    with pytest.raises(ValueError, match="bounded file census"):
        _project_rl_checkpoint_metadata(metadata, sizes, metadata.storage_data)

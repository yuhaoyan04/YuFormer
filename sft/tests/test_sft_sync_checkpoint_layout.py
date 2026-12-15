"""Real DCP interoperability for the SFT synchronous bounded-staging layout."""
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torchtitan.components.checkpointer.dcp import AsyncMode
from yuformer_ext.checkpoint import YuFormerCheckpointManager
from yuformer_sft_ext.checkpoint import SFTCheckpointManager


def _state():
    torch.manual_seed(231)
    return {
        "model": {"weight": torch.arange(24, dtype=torch.float32).reshape(6, 4)},
        "optimizer": {
            "state": {
                "layer.weight": {
                    "step": torch.tensor(3),
                    "exp_avg": torch.arange(24, dtype=torch.float32).reshape(6, 4) / 7,
                    "exp_avg_sq": torch.arange(24, dtype=torch.float32).reshape(6, 4) / 11,
                }
            },
            "param_groups": [{"lr": 0.0003, "betas": (0.9, 0.98)}],
        },
        "trainer": {
            "step": torch.tensor(3),
            "samples_consumed": torch.tensor(12),
            "global_tokens_seen": torch.tensor(48),
            "cursor": torch.tensor([2, 1, 0]),
        },
        "rng": {
            "torch_cpu": torch.get_rng_state().clone(),
        },
    }


def _clone_template(value):
    if isinstance(value, torch.Tensor):
        return torch.empty_like(value)
    if isinstance(value, dict):
        return {key: _clone_template(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_template(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_template(item) for item in value)
    return value


def _assert_same(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _assert_same(a, b)
    else:
        assert left == right


def test_file_per_item_layout_roundtrips_full_tiny_sft_state(tmp_path: Path):
    source = _state()
    old_dir = tmp_path / "rank-file"
    new_dir = tmp_path / "item-files"

    # These methods only need dcp_save's sync branch; no model/trainer is built.
    old_manager = object.__new__(YuFormerCheckpointManager)
    new_manager = object.__new__(SFTCheckpointManager)
    YuFormerCheckpointManager.dcp_save(
        old_manager, source, old_dir, AsyncMode.DISABLED
    )
    SFTCheckpointManager.dcp_save(
        new_manager, source, new_dir, AsyncMode.DISABLED
    )

    old_files = list(old_dir.glob("*.distcp"))
    new_files = list(new_dir.glob("*.distcp"))
    assert len(old_files) == 1
    assert len(new_files) > len(old_files)

    for checkpoint_dir in (old_dir, new_dir):
        restored = _clone_template(source)
        dcp.load(restored, storage_reader=FileSystemReader(checkpoint_dir))
        _assert_same(source, restored)

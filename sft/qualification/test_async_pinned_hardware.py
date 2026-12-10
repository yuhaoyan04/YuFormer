"""Separate pinned-memory/PROCESS async-DCP qualification; not standard suite."""
from pathlib import Path
import sys

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sft/tests"))
from test_sft_async_checkpoint_candidate import _stack


def test_tiny_sft_async_with_pinned_mem_waits_for_stage_and_upload(tmp_path):
    """Run separately; preserve CPU allocator failure as blocked/failure."""
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pinned-gloo'}", rank=0, world_size=1)
    manager = None
    try:
        model, optimizer, scheduler, state, manager = _stack(
            tmp_path / "pinned-dcp", async_mode="async_with_pinned_mem"
        )
        optimizer.zero_grad(set_to_none=True)
        for parameter in model.parameters():
            parameter.grad = torch.full_like(parameter, 0.125)
        optimizer.step()
        scheduler.step()
        state.step = 1
        assert manager.save(1, last_step=False) is True
        assert manager.staging_future is not None
        assert manager.save_future is not None
        manager.finalize_async()
        assert manager.staging_future is None and manager.save_future is None
        checkpoint = Path(manager._create_checkpoint_id(1))
        assert (checkpoint / ".metadata").is_file()
    finally:
        if manager is not None:
            manager.close()
        dist.destroy_process_group()

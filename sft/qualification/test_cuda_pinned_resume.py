"""Real CUDA TinyNet/SFT optimizer/scheduler/pinned PROCESS DCP continuity."""
import sys
from pathlib import Path
from unittest.mock import patch
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torchtitan.components.checkpointer.dcp import DATALOADER
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sft/tests"))
import test_sft_async_checkpoint_candidate as fixture

def _update(model, optimizer, scheduler, state, manager):
    inputs = torch.tensor([[0.5, -0.2, 0.7], [0.3, 0.9, -0.4]], device="cuda")
    labels = torch.tensor([0, 1], device="cuda")
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model.linear(model.norm(inputs)), labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    scheduler.step()
    state.step += 1
    manager.states[DATALOADER].consumed += 2
    return float(loss.detach())

def _equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        if isinstance(left[key], torch.Tensor):
            assert torch.equal(left[key], right[key]), key
        else:
            assert left[key] == right[key], key

def test_cuda_sft_pinned_process_restore_and_next_update_match(tmp_path):
    assert torch.cuda.is_available(), "Requires actual CUDA; never skip"
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'gloo'}", rank=0, world_size=1)
    managers = []
    try:
        original_tiny_net = fixture.TinyNet
        def gpu_net():
            return original_tiny_net().cuda()
        with patch.object(fixture, "TinyNet", gpu_net):
            torch.manual_seed(20261215)
            a = fixture._stack(tmp_path / "checkpoint", async_mode="async_with_pinned_mem")
            managers.append(a[-1])
            model_a, optimizer_a, scheduler_a, state_a, manager_a = a
            before = {k: v.detach().clone() for k, v in model_a.state_dict().items()}
            _update(*a)
            assert any(not torch.equal(before[k], v) for k, v in model_a.state_dict().items())
            assert manager_a.save(1, last_step=False) is True
            assert manager_a.staging_future is not None and manager_a.save_future is not None
            manager_a.finalize_async()
            assert manager_a.staging_future is None and manager_a.save_future is None
            assert (Path(manager_a._create_checkpoint_id(1)) / ".metadata").is_file()
            b = fixture._stack(tmp_path / "checkpoint", async_mode="disabled")
            managers.append(b[-1])
            model_b, optimizer_b, scheduler_b, state_b, manager_b = b
            assert manager_b.load(step=1) is True
            _equal(model_a.state_dict(), model_b.state_dict())
            _equal(optimizer_a.state_dict(), optimizer_b.state_dict())
            assert scheduler_a.state_dict() == scheduler_b.state_dict()
            assert state_a.step == state_b.step == 1
            assert manager_a.states[DATALOADER].consumed == manager_b.states[DATALOADER].consumed == 2
            loss_a = _update(*a)
            loss_b = _update(*b)
            assert loss_a == loss_b
            _equal(model_a.state_dict(), model_b.state_dict())
            _equal(optimizer_a.state_dict(), optimizer_b.state_dict())
            assert scheduler_a.state_dict() == scheduler_b.state_dict()
            assert state_a.step == state_b.step == 2
            assert manager_a.states[DATALOADER].consumed == manager_b.states[DATALOADER].consumed == 4
            assert set(fixture._adam_steps(optimizer_b)) == {2}
    finally:
        for manager in managers:
            manager.close()
        dist.destroy_process_group()

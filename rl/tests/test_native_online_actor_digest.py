import tempfile
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import distribute_tensor, Replicate, Shard
import sys
RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "experiments" / "native_online_diagnostic"))
from yuformer_rl_ext.rl_online_gpu_rankzero_callbacks import actor_weight_digest_factory
from yuformer_rl.schema4_sampler_worker import _prefixed_weight_digest
class StateModel:
 def __init__(self,state):self.state=state
 def state_dict(self):return self.state

def test_actual_dtensor_full_identity_matches_worker_without_mutation():
 with tempfile.TemporaryDirectory() as td:
  dist.init_process_group('gloo',rank=0,world_size=1,init_method='file://'+str(Path(td)/'store'))
  try:
   mesh=DeviceMesh('cpu',[0])
   for placement in [Replicate(),Shard(0)]:
    plain=torch.arange(12,dtype=torch.float32).view(3,4)
    dt=distribute_tensor(plain.clone(),mesh,[placement])
    state={'core.weight':dt,'core.scalar':torch.tensor(2.)}
    snapshot=(dt.to_local().data_ptr(),dt.to_local()._version,dt.dtype,tuple(dt.shape))
    trainer=SimpleNamespace(model_parts=[StateModel(state)])
    expected=_prefixed_weight_digest({'core.weight':plain,'core.scalar':torch.tensor(2.)})
    assert actor_weight_digest_factory(trainer=trainer)==expected
    assert snapshot==(dt.to_local().data_ptr(),dt.to_local()._version,dt.dtype,tuple(dt.shape))
    torch.testing.assert_close(dt.to_local(),plain,rtol=0,atol=0)
    with torch.no_grad():dt.add_(1)
    changed=actor_weight_digest_factory(trainer=trainer)
    assert changed!=expected
    assert changed==_prefixed_weight_digest({'core.weight':plain+1,'core.scalar':torch.tensor(2.)})
  finally:dist.destroy_process_group()

def test_tiny_digest_refuses_over_budget_and_non_tensor_state():
 for state in [{'core.weight':torch.empty((16<<20)//4+1)}, {'bad':object()}]:
  with pytest.raises((ValueError,TypeError)):
   actor_weight_digest_factory(trainer=SimpleNamespace(model_parts=[StateModel(state)]))

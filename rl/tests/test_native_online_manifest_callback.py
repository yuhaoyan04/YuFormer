from pathlib import Path
from types import SimpleNamespace
import sys
RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "experiments" / "native_online_diagnostic"))
import torch
import torch.distributed.checkpoint as dcp
import torch.distributed as dist
from yuformer_rl_ext.rl_dcp_checkpoint import _manifest
import yuformer_rl_ext.rl_online_gpu_rankzero_callbacks as callbacks

def test_callback_event_uses_actual_native_dcp_manifest_schema(tmp_path,monkeypatch):
 generation=tmp_path/'generation';dcp.save({'core.weight':torch.arange(4)},checkpoint_id=generation,no_dist=True)
 manifest=_manifest(generation,generation_id='a'*32,step=2)
 assert manifest['trainer_step']==2 and 'step' not in manifest
 acknowledgements={callbacks.WORKER_ID:{'synthetic_test_ack':True}}
 called=[]
 def install(**kwargs):called.append(kwargs);return acknowledgements
 monkeypatch.setattr(callbacks,'_POOL',SimpleNamespace(install_checkpoint=install))
 monkeypatch.setattr(dist,'is_initialized',lambda:True);monkeypatch.setattr(dist,'get_world_size',lambda:8);monkeypatch.setattr(dist,'get_rank',lambda:0)
 before=len(callbacks._INSTALL_EVENTS)
 try:
  result=callbacks.checkpoint_installer(transaction_id='t',generation_path=str(generation),manifest=manifest,checkpoint_manifest_sha256=manifest['manifest_sha256'])
  assert result is acknowledgements and called[0]['manifest'] is manifest
  assert callbacks._INSTALL_EVENTS[-1]['step']==2
  assert callbacks._INSTALL_EVENTS[-1]['manifest_sha256']==manifest['manifest_sha256']
 finally:del callbacks._INSTALL_EVENTS[before:]

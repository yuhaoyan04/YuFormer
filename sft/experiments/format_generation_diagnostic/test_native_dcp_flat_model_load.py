"""Real tiny DCP namespace roundtrip against pinned TorchTitan implementation."""
import tempfile
from pathlib import Path
import torch
from torch import nn
import torch.distributed.checkpoint as dcp
from torchtitan.components.checkpoint import CheckpointManager, ModelWrapper, MODEL
from run_sft_synthetic_generation_arm import model_only_checkpoint_state

class TinyTied(nn.Module):
    def __init__(self):
        super().__init__();self.core=nn.Module();self.core.embed_tokens=nn.Embedding(4,2)
        self.core.lm_head=nn.Linear(2,4,bias=False)
        self.core.lm_head.weight=self.core.embed_tokens.weight

def test_actual_native_flat_save_to_generation_model_only_load():
    saved=TinyTied()
    with torch.no_grad():saved.core.embed_tokens.weight.copy_(torch.arange(8).view(4,2))
    manager=object.__new__(CheckpointManager)
    manager.states={MODEL:ModelWrapper(saved),'synthetic_optimizer':{'moment':torch.ones(2)}}
    native_save=manager._flattened_model_states_sd()
    assert 'core.embed_tokens.weight' in native_save and 'model' not in native_save
    assert set(manager._states_to_load(True))==set(saved.state_dict())
    with tempfile.TemporaryDirectory() as directory:
        dcp.save(native_save,checkpoint_id=directory,no_dist=True)
        target=TinyTied()
        with torch.no_grad():target.core.embed_tokens.weight.zero_()
        state=model_only_checkpoint_state(target)
        dcp.load(state,checkpoint_id=directory,no_dist=True)
        target.load_state_dict(state,strict=True)
        assert target.core.lm_head.weight is target.core.embed_tokens.weight
        torch.testing.assert_close(target.core.embed_tokens.weight,torch.arange(8).view(4,2).float(),rtol=0,atol=0)

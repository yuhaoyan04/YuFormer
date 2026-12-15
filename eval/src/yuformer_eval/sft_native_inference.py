"""Alternate native evaluator for verified SFT full-state DCP."""
from __future__ import annotations

import hashlib
from pathlib import Path

from yuformer_eval.native_inference import NativeCheckpointEvaluator, causal_greedy
from .sft_dcp_bridge import SFT_CHAT_PROTOCOL,load_sft_model_only_dcp

def _digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class SFTNativeCheckpointEvaluator:
    def __init__(self,*,model,head,binding,seq_len,device,torch_module,inputs):
        self.model=model;self.head=head;self.binding=binding;self.seq_len=seq_len;self.device=device
        self.torch=torch_module;self.eos_token_id=model.model_config.eos_token_id
        self.inputs={str(Path(p).resolve()):_digest(p) for p in inputs}
        self.inputs[str(Path(binding.checkpoint_dir)/".metadata")]=binding.checkpoint_metadata_sha256

    def guard(self):
        if any(_digest(path)!=sha for path,sha in self.inputs.items()):
            raise ValueError("SFT evaluation inputs or checkpoint metadata changed")

    def generate(self,prompt_ids,max_new_tokens):
        self.guard()
        with self.torch.autocast("cuda",dtype=self.torch.bfloat16):
            return causal_greedy(self.model,self.head,prompt_ids,seq_len=self.seq_len,
                max_new_tokens=max_new_tokens,eos_token_id=self.eos_token_id,device=self.device)

    def nll(self,token_ids,*,target_mask=None):
        self.guard()
        return NativeCheckpointEvaluator.nll(self,token_ids,target_mask=target_mask)

def build_sft_native_evaluator(*,binding,model_file,preset,seq_len,device,backend,eos_token_id,
        accounting_file,tokenizer_file,source_files,compile_model=True,torch_module=None,
        dcp_api=None,model_class=None,loader=None):
    """Injectable factory; normal path constructs only the native bare-model target."""
    if getattr(binding,"prompt_protocol",None)!=SFT_CHAT_PROTOCOL:
        raise ValueError("native SFT evaluator requires an independently verified training chat binding")
    if torch_module is None:
        import torch as torch_module
    if dcp_api is None:
        import torch.distributed.checkpoint as dcp_api
    if model_class is None:
        from yuformer_ext.model import YuFormerTitanModel as model_class
    if loader is None:
        loader=load_sft_model_only_dcp
    torch_module.cuda.set_device(device)
    torch_module.manual_seed(20260926);torch_module.cuda.manual_seed(20260926)
    torch_module.use_deterministic_algorithms(True)
    config=model_class.Config(preset=preset,config_path=str(model_file),sdpa_backend=backend)
    with torch_module.device("meta"):
        model=model_class(config)
    model.to_empty(device=device);model.init_states(buffer_device=device)
    if model.model_config.eos_token_id!=eos_token_id or model.model_config.eos_token_id!=0:
        raise ValueError("SFT checkpoint/tokenizer EOS must remain the frozen ID 0")
    if model.model_config.max_seq_len<seq_len:
        raise ValueError("evaluation context exceeds the bound SFT model capacity")
    loader(binding,model,dcp_api)
    model.eval();model._skip_lm_head=True
    head=model.lm_head
    if compile_model:model=torch_module.compile(model,backend="inductor",dynamic=False)
    bound=[Path(accounting_file),Path(model_file),Path(tokenizer_file),*map(Path,source_files)]
    return SFTNativeCheckpointEvaluator(model=model,head=head,binding=binding,seq_len=seq_len,device=device,
        torch_module=torch_module,inputs=bound)

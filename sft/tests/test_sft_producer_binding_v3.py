"""Unrun CPU-only producer hook + actual tiny SFT manager DCP regression."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.stateful import Stateful
import yaml

R_ROOT=Path(__file__).resolve().parents[2]
TITAN=R_ROOT/"data/posttrain-backends/torchtitan-v0.3.0-sft-padding-v1"
sys.path[:0]=[str(TITAN),str(R_ROOT/"eval/src"),str(R_ROOT/"sft/src"),str(R_ROOT/"sft/backends/torchtitan"),
    str(R_ROOT/"model/src"),str(R_ROOT/"pretrain/backends/torchtitan"),str(R_ROOT/"pretrain/src"),str(R_ROOT/"posttrain-control/src")]

from yuformer_eval.sft_dcp_bridge import verify_sft_accounting, load_sft_model_only_dcp
from yuformer_sft_ext.sft_producer_binding import capture_approval_sha256, identity_sha256
from yuformer_sft_ext.checkpoint import SFTCheckpointManager
from yuformer_sft_ext.lr import SFTLRSchedulersContainer
from yuformer_sft_ext.sft_clocked_optim import SFTClockedGuardedOptimizers, sft_adamw_config
from yuformer_sft_ext.model import SFTTitanModel
from yuformer_sft_ext.runtime import SFTTrainer
from torchtitan.trainer import Trainer
from yuformer_ext.model import YuFormerTitanModel
from yuformer_sft.packing import chat_contract_sha256
from yuformer_model.config import ModelConfig

TINY={"vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_layers":2,"num_heads":4,"num_kv_heads":2,"max_seq_len":32,"window_size":4,"attention_every":2,"rope_every":1,"rope_base":5000000.0,"rope_percent":0.5,"qk_norm":True,"attention_output_gate":False,"tie_word_embeddings":True,"norm_eps":1e-6,"eos_token_id":0,"pad_token_id":0,"attn_impl":"sdpa"}

class TinyTrainState(Stateful):
    def __init__(self): self.step=0
    def state_dict(self): return {"step":self.step}
    def load_state_dict(self,state): self.step=state["step"]

class TinyCursor(Stateful):
    def __init__(self): self.cursor=0
    def state_dict(self): return {"cursor":self.cursor,"consumed_global_packs":self.cursor}
    def load_state_dict(self,state): self.cursor=state["cursor"]

def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _tiny_config(root):
    assert TINY["hidden_size"]==16 and TINY["num_layers"]==2
    assert TINY["intermediate_size"]==32 and TINY["vocab_size"]==64 and TINY["max_seq_len"]==32
    path=root/"tiny.yaml"; path.write_text(yaml.safe_dump({"presets":{"tiny":TINY}},sort_keys=True))
    cfg=ModelConfig.from_preset("tiny",path)
    assert (cfg.hidden_size,cfg.num_layers,cfg.intermediate_size,cfg.vocab_size,cfg.max_seq_len)==(16,2,32,64,32)
    return path

def _fixture_identity(root,model_yaml):
    token=root/"tokenizer.json";token.write_bytes(b"synthetic tokenizer bytes")
    train=root/"train-manifest.json";train.write_text('{"split":"train","synthetic":true}')
    val=root/"val-manifest.json";val.write_text('{"split":"validation","synthetic":true}')
    release=root/"release-manifest.json";release.write_text('{"synthetic":true}')
    base=root/"base";base.mkdir();(base/".metadata").write_bytes(b"synthetic base metadata")
    gate=root/"production-gate.json";gate.write_text('{"status":"PASS","runtime_identity":"pending","checks":{}}')
    receipt=root/"resource-release.json";receipt.write_text(json.dumps({"status":"PASS_COMPLETE_4K_WSD_16K_64K_TRAINING_AND_ACTUAL_CAPABILITY_GATES","synthetic":True}))
    source=root/"source.py";source.write_text('# synthetic source identity\n')
    contract={"mode":"production","production_gate":str(gate),"resource_release_receipt":str(receipt),
      "model":{"configs":str(model_yaml),"base_checkpoint":str(base)},
      "data":{"tokenizer":str(token),"train_manifest":str(train),"release_manifest":str(release),"validation_manifests":[str(val)]}}
    artifacts={str(p):_sha(p) for p in [model_yaml,token,train,val,release,base/".metadata"]}
    payload={"contract":contract,"artifact_sha256":artifacts,"source_sha256":{str(source):_sha(source)},
      "torch_version":"synthetic-test","torch_git_version":"synthetic-test","torch_cuda_build":None,
      "python_version":[3,12,0],"chat_contract_sha256":chat_contract_sha256()}
    return payload,token,gate,receipt

class SFTProducerBindingTests(unittest.TestCase):
    def test_actual_sft_manager_full_dcp_to_native_bare_load_and_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);config_path=_tiny_config(root)
            init=root/"gloo-init"
            dist.init_process_group("gloo",init_method=f"file://{init}",rank=0,world_size=1)
            managers=[]
            try:
                torch.manual_seed(83)
                source=SFTTitanModel(SFTTitanModel.Config(preset="tiny",config_path=str(config_path),packed_backend="sdpa"))
                source.init_states(buffer_device=torch.device("cpu"))
                recipe=sft_adamw_config({"lr":0.01,"adam_betas":(0.9,0.95),"adam_eps":1e-8,"weight_decay":0.01})
                optim=SFTClockedGuardedOptimizers.Config(param_groups=recipe.param_groups,implementation="for-loop",optimizer_factory_kwargs_by_name=recipe.optimizer_factory_kwargs_by_name).build(model_parts=[source])
                sched=SFTLRSchedulersContainer.Config(total_steps=2,warmup_steps=1,min_lr_factor=0.1,decay_type="cosine").build(optimizers=optim,training_steps=2)
                state=TinyTrainState();cursor=TinyCursor()
                manager=SFTCheckpointManager.Config(enable=True,folder="ckpt",interval=1,keep_latest_k=0,async_mode="disabled",last_save_model_only=False,initial_load_model_only=False).build(dataloader=cursor,model_parts=[source],optimizers=optim,lr_schedulers=sched,states={"train_state":state},sd_adapter=None,base_folder=str(root))
                managers.append(manager)
                self.assertIs(manager.last_save_model_only,False)
                optim.zero_grad(set_to_none=True)
                for parameter in source.parameters(): parameter.grad=torch.full_like(parameter,0.125)
                optim.step();sched.step();state.step=1;cursor.cursor=1
                self.assertTrue(manager.save(1,last_step=True))
                payload,token,gate,receipt=_fixture_identity(root,config_path)
                identity=identity_sha256(payload)
                names={"gpu_forward_backward_parity","eight_gpu_throughput","native_sigkill_resume","base_checkpoint_admission","data_quality_release","downstream_baseline_protocol"}
                checks={name:{"status":"PASS"} for name in names}
                checks["base_checkpoint_admission"].update({"source_chain_health_sha256":_sha(receipt),"tokenizer_sha256":_sha(token),"checkpoint_path":str((root/"base").resolve()),"checkpoint_metadata_sha256":_sha(root/"base"/".metadata"),"model_contract":{"vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_layers":2,"num_heads":4,"num_kv_heads":2,"window_size":4,"attention_every":2,"rope_every":1,"rope_base":5000000.0,"rope_percent":0.5,"qk_norm":True,"attention_output_gate":False,"norm_eps":1e-6,"tie_word_embeddings":True,"bf16_hygiene":False,"eos_token_id":0,"pad_token_id":0,"bos_token_id":None,"max_seq_len":32}})
                gate.write_text(json.dumps({"status":"PASS","runtime_identity":identity,"checks":checks},sort_keys=True))
                self.assertEqual(json.loads(gate.read_text())["runtime_identity"],identity)
                self.assertEqual(identity_sha256(payload),identity)
                approvals=capture_approval_sha256(payload["contract"])
                trainer=object.__new__(SFTTrainer)
                trainer.config=SimpleNamespace(training=SimpleNamespace(steps=1,global_batch_size=1),
                    dump_folder=str(root),sft_identity=identity,
                    sft_identity_payload_json=json.dumps(payload,sort_keys=True,separators=(",",":")),
                    sft_approval_sha256_json=json.dumps(approvals,sort_keys=True,separators=(",",":")),
                    validator=SimpleNamespace(enable=False))
                trainer.step=1;trainer.dataloader=cursor;trainer.checkpointer=manager
                trainer._assistant_targets=1;trainer._resumed_final=False;trainer.model_parts=[source]
                with patch.object(Trainer,"train",lambda self:None):
                    SFTTrainer.train(trainer)
                account_path=root/"sft_training_accounting.json"
                accounting=json.loads(account_path.read_text())
                self.assertEqual(accounting["status"],"PASS_ACCOUNTING_NOT_CAPABILITY")
                self.assertIn("sft_eval_binding",accounting)
                verified=verify_sft_accounting(account_path,model_config_path=config_path,tokenizer_path=token,expected_case_tokenizer_sha256=_sha(token),expected_chat_contract_sha256=chat_contract_sha256(),prompt_protocol="yuformer_sft_chat_history_v1")
                target=YuFormerTitanModel(YuFormerTitanModel.Config(preset="tiny",config_path=str(config_path),sdpa_backend="auto"))
                target.init_states(buffer_device=torch.device("cpu"))
                load_sft_model_only_dcp(verified,target,dcp)
                self.assertEqual(set(source.state_dict()),set(target.state_dict()))
                for key,value in source.state_dict().items(): self.assertTrue(torch.equal(value,target.state_dict()[key]),key)
                # External approval bytes are separately bound, outside runtime identity, to avoid a self-hash cycle.
                approval_path=Path(payload["contract"]["resource_release_receipt"]);approval_path.write_text('{"synthetic":true,"changed":true}')
                with self.assertRaisesRegex(ValueError,"approval"):
                    verify_sft_accounting(account_path,model_config_path=config_path,tokenizer_path=token,expected_case_tokenizer_sha256=_sha(token),expected_chat_contract_sha256=chat_contract_sha256(),prompt_protocol="yuformer_sft_chat_history_v1")
            finally:
                for manager in managers: manager.close()
                dist.destroy_process_group()

if __name__=="__main__": unittest.main()

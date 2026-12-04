import copy
import json
from pathlib import Path
import sys

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, AddedToken
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'model/src'),str(ROOT/'pretrain/backends/torchtitan'),str(ROOT/'sft/backends/torchtitan')]
from yuformer_sft.packing import REQUIRED_SPECIAL_TOKENS
from yuformer_sft.offline_dataset import build_packs, file_sha
from yuformer_sft_ext.config import build_config, runtime_identity
from yuformer_sft_ext.data import PackedSFTDataLoader


def fixture_contract(tmp_path):
    vocab={word:i for i,word in enumerate([*REQUIRED_SPECIAL_TOKENS,'[UNK]','user','assistant','q','a'])}
    tokenizer=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'));tokenizer.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(t,special=True) for t in REQUIRED_SPECIAL_TOKENS])
    token_path=tmp_path/'tokenizer.json';tokenizer.save(str(token_path))
    def rows(split,count):
        return [{'sample_id':f'{split}-{i}','split':split,'messages':[{'role':'user','content':'q '+str(i)},
            {'role':'assistant','content':'a '+str(i)}],'metadata':{'use':'sft','quality':{'decision':'candidate'}}} for i in range(count)]
    for split,n in [('train',24),('validation',4)]:build_packs(rows(split,n),tmp_path/split,tokenizer=tokenizer,
        tokenizer_sha256=file_sha(token_path),input_identity={'fixture':True},seq_len=32,alignment_packs=2,split=split)
    model_path=tmp_path/'model.yaml';model_path.write_text(yaml.safe_dump({'presets':{'tiny':{
        'vocab_size':64,'hidden_size':32,'intermediate_size':64,'num_layers':2,'num_heads':4,'num_kv_heads':2,
        'max_seq_len':32,'window_size':4,'attention_every':2,'rope_percent':.5,'qk_norm':True,
        'attention_output_gate':True,'tie_word_embeddings':True}}}))
    return {'backend':'torchtitan-v0.3.0','mode':'qualification','seed':17,'out_dir':str(tmp_path/'run'),
        'source_roots':[str(ROOT/'sft/src'),str(ROOT/'model/src'),str(ROOT/'pretrain/backends/torchtitan'),str(ROOT/'sft/backends/torchtitan')],
        'model':{'preset':'tiny','configs':str(model_path),'vocab_size':64,'base_checkpoint':None},
        'data':{'train_manifest':str(tmp_path/'train/manifest.json'),'tokenizer':str(token_path),
            'validation_manifests':[str(tmp_path/'validation/manifest.json')],'validation_cohorts':['fixture']},
        'parallel':{'world_size':2,'replicate_degree':1,'shard_degree':2},
        'train':{'micro_batch_size':1,'grad_accum':1,'activation_checkpointing':False,'save_every':2,'keep_every':10,'eval_every':2,'log_every':1},
        'optim':{'lr':1e-4,'warmup_steps':1,'min_lr_ratio':.1,'weight_decay':.01,'clip_grad':1.},
        'attention':{'backend':'sdpa'},'compile':{'enable':False},'loss':{'num_chunks':2},
        'hardware':{'gpu_name':'NVIDIA H800','bf16_dense_peak_flops_per_device':989e12}}


def test_typed_config_and_loader_build_with_owner_and_exact_identity(tmp_path):
    c=fixture_contract(tmp_path);cfg=build_config(c)
    loader=cfg.dataloader.build(dp_world_size=2,dp_rank=0,tokenizer=None,seq_len=32,local_batch_size=1)
    values,labels=next(iter(loader));assert labels.shape==(1,32)
    assert values['segment_ids'].shape==labels.shape
    assert cfg.training.steps*cfg.training.global_batch_size==loader.cursor.dataset.manifest['num_packs']
    first=cfg.sft_identity
    Path(c['model']['configs']).write_text(Path(c['model']['configs']).read_text()+'\n')
    assert build_config(c).sft_identity!=first
    c['mode']='production'
    with pytest.raises(ValueError,match='admitted base'):build_config(c)


def test_actual_titan_sft_model_chunked_loss_and_gradients_match_full_logits(tmp_path):
    c=fixture_contract(tmp_path);cfg=build_config(c);torch.manual_seed(23)
    model=cfg.model_spec.model.build();reference=copy.deepcopy(model)
    loader=cfg.dataloader.build(dp_world_size=2,dp_rank=0,tokenizer=None,seq_len=32,local_batch_size=1)
    values,labels=next(iter(loader));values=dict(values);inputs=values.pop('input')
    expected=reference(inputs,**values)
    denominator=(labels!=-100).sum()
    expected_loss=torch.nn.functional.cross_entropy(expected.flatten(0,1),labels.flatten(),ignore_index=-100,reduction='sum')/denominator
    expected_loss.backward()
    model._skip_lm_head=True;hidden=model(inputs,**values)
    loss_fn=cfg.loss.build();loss_fn.set_lm_head(model.core.lm_head)
    loss,_=loss_fn(hidden,labels,denominator);loss.backward()
    torch.testing.assert_close(loss,expected_loss,rtol=1e-5,atol=1e-6)
    for a,b in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(a.grad,b.grad,rtol=5e-4,atol=3e-6)


def test_two_real_cpu_ranks_native_dcp_optimizer_rng_and_pack_cursor_resume(tmp_path):
    import os
    import subprocess
    c=fixture_contract(tmp_path);path=tmp_path/'contract.json';path.write_text(json.dumps(c))
    result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
        str(ROOT/'sft/scripts/qualify_distributed_sft_cpu.py'),'--contract',str(path),'--out',str(tmp_path/'qualification')],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=100)
    assert result.returncode==0,result.stdout[-3000:]+result.stderr[-4000:]
    report=json.loads((tmp_path/'qualification/qualification.json').read_text())
    assert report['status']=='PASS_TWO_RANK_GLOO_DDP_SFT_AND_NATIVE_DCP_CPU_RESUME'
    assert all(r['native_resume_next_update_max_parameter_delta']==0 for r in report['ranks'])


def test_formal_base_handoff_rejects_same_weight_shapes_with_wrong_rope(tmp_path):
    from yuformer_model.config import ModelConfig
    c=fixture_contract(tmp_path);c['mode']='production';checkpoint=tmp_path/'fake-base-negative-fixture';checkpoint.mkdir()
    (checkpoint/'.metadata').write_bytes(b'NEGATIVE_TEST_ONLY_NEVER_LOAD')
    c['model']['base_checkpoint']=str(checkpoint);c['production_gate']=str(tmp_path/'fake-gate-negative-fixture.json')
    c['resource_release_receipt']=str(tmp_path/'fake-chain-negative-fixture.json')
    Path(c['resource_release_receipt']).write_text(json.dumps({'status':'PASS_COMPLETE_4K_WSD_16K_64K_TRAINING_AND_ACTUAL_CAPABILITY_GATES'}))
    contract=ModelConfig.from_preset(c['model']['preset'],c['model']['configs']).to_dict();contract['rope_base']*=2
    checks={name:{'status':'PASS'} for name in ['gpu_forward_backward_parity','eight_gpu_throughput','native_sigkill_resume',
        'base_checkpoint_admission','data_quality_release','downstream_baseline_protocol']}
    checks['base_checkpoint_admission']['model_contract']=contract
    Path(c['production_gate']).write_text(json.dumps({'status':'PASS','checks':checks,'runtime_identity':runtime_identity(c)}))
    with pytest.raises(ValueError,match='semantics/RoPE'):build_config(c)

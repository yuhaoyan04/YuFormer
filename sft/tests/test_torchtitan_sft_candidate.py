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


def fixture_contract(tmp_path,train_count=24):
    vocab={word:i for i,word in enumerate([*REQUIRED_SPECIAL_TOKENS,'[UNK]','user','assistant','q','a'])}
    tokenizer=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'));tokenizer.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(t,special=True) for t in REQUIRED_SPECIAL_TOKENS])
    token_path=tmp_path/'tokenizer.json';tokenizer.save(str(token_path))
    def rows(split,count):
        return [{'sample_id':f'{split}-{i}','split':split,'messages':[{'role':'user','content':'q '+str(i)},
            {'role':'assistant','content':'a '+str(i)}],'metadata':{'use':'sft','quality':{'decision':'candidate'}}} for i in range(count)]
    for split,n in [('train',train_count),('validation',4)]:build_packs(rows(split,n),tmp_path/split,tokenizer=tokenizer,
        tokenizer_sha256=file_sha(token_path),input_identity={'fixture':True},seq_len=32,alignment_packs=2,split=split)
    model_path=tmp_path/'model.yaml';model_path.write_text(yaml.safe_dump({'presets':{'tiny':{
        'vocab_size':64,'hidden_size':32,'intermediate_size':64,'num_layers':2,'num_heads':4,'num_kv_heads':2,
        'max_seq_len':32,'window_size':4,'attention_every':2,'rope_percent':.5,'qk_norm':True,
        'attention_output_gate':True,'tie_word_embeddings':True}}}))
    return {'backend':'torchtitan-v0.3.0','mode':'qualification','seed':17,'out_dir':str(tmp_path/'run'),
        'source_roots':[str(Path(sys.modules['torchtitan.trainer'].__file__).resolve().parents[1]),str(ROOT/'sft/src'),str(ROOT/'model/src'),str(ROOT/'pretrain/backends/torchtitan'),str(ROOT/'sft/backends/torchtitan')],
        'model':{'preset':'tiny','configs':str(model_path),'vocab_size':64,'base_checkpoint':None},
        'data':{'train_manifest':str(tmp_path/'train/manifest.json'),'tokenizer':str(token_path),
            'validation_manifests':[str(tmp_path/'validation/manifest.json')],'validation_cohorts':['fixture']},
        'parallel':{'world_size':2,'replicate_degree':1,'shard_degree':2},
        'train':{'micro_batch_size':1,'grad_accum':1,'activation_checkpointing':False,'save_every':2,'keep_every':10,'eval_every':2,'log_every':1},
        'optim':{'schedule':'sft-actual-update-warmup-cosine-v1','lr':1e-4,'warmup_steps':1,'min_lr_ratio':.1,'weight_decay':.01,'clip_grad':1.},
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


@pytest.mark.parametrize('declared',[16,64,True,32.0])
def test_declared_sequence_length_cannot_silently_override_packed_geometry(tmp_path,declared):
    c=fixture_contract(tmp_path);c['train']['seq_len']=declared
    with pytest.raises(ValueError,match='sequence length differs'):
        build_config(c)


def test_explicit_matching_sequence_length_uses_exact_packed_budget(tmp_path):
    c=fixture_contract(tmp_path);c['train']['seq_len']=32
    cfg=build_config(c)
    assert cfg.training.seq_len==32


def test_unknown_optimizer_option_cannot_silently_change_warmup_intent(tmp_path):
    c=fixture_contract(tmp_path);c['optim']['warmup_ratio']=.05
    with pytest.raises(ValueError,match='unsupported SFT optimizer fields: warmup_ratio'):
        build_config(c)


@pytest.mark.parametrize('mode',['disabled','async','async_with_pinned_mem'])
def test_checkpoint_mode_is_explicit_typed_and_part_of_runtime_identity(tmp_path,mode):
    c=fixture_contract(tmp_path);c['checkpoint']={'async_mode':mode}
    cfg=build_config(c)
    assert cfg.checkpoint.async_mode==mode
    first=cfg.sft_identity
    c['checkpoint']['async_mode']='async' if mode=='disabled' else 'disabled'
    assert build_config(c).sft_identity!=first


@pytest.mark.parametrize('checkpoint',[{'async_mode':'typo'},{'async_mode':'disabled','unused':True},False])
def test_invalid_checkpoint_settings_fail_before_trainer_construction(tmp_path,checkpoint):
    c=fixture_contract(tmp_path);c['checkpoint']=checkpoint
    with pytest.raises(ValueError,match='checkpoint'):
        build_config(c)


def test_production_cannot_inherit_a_hidden_checkpoint_mode(tmp_path):
    c=fixture_contract(tmp_path);c['mode']='production'
    path=tmp_path/'negative-only-base';path.mkdir();(path/'.metadata').write_bytes(b'NEGATIVE_FIXTURE_NO_DCP')
    c['model']['base_checkpoint']=str(path)
    with pytest.raises(ValueError,match='explicit checkpoint async_mode'):
        build_config(c)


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
    c=fixture_contract(tmp_path,train_count=48);c['train']['grad_accum']=2
    c['optim']['warmup_steps']=2;c['optim']['clip_grad']=.25
    path=tmp_path/'contract.json';path.write_text(json.dumps(c))
    result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
        str(ROOT/'sft/scripts/qualify_distributed_sft_cpu.py'),'--contract',str(path),'--out',str(tmp_path/'qualification')],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=100)
    assert result.returncode==0,result.stdout[-3000:]+result.stderr[-4000:]
    report=json.loads((tmp_path/'qualification/qualification.json').read_text())
    assert report['status']=='PASS_TWO_RANK_GLOO_DDP_SFT_AND_NATIVE_DCP_CPU_RESUME'
    assert all(r['native_resume_next_update_max_parameter_delta']==0 for r in report['ranks'])
    assert all(r['gradient_accumulation_microbatches_per_rank']==2 for r in report['ranks'])
    assert all(r['chunked_wrapper_vs_serial_global_loss_abs_delta']<=1e-6 for r in report['ranks'])
    assert all(r['serial_objective_max_parameter_delta']<=1e-6 for r in report['ranks'])
    assert all(r['preclip_gradient_allclose'] is True for r in report['ranks'])
    assert all(r['gradient_rtol']==5e-4 and r['gradient_atol']==3e-6 for r in report['ranks'])
    assert all(r['half_scale_probe_detected'] is True and r['half_scale_probe_mismatch_names'] for r in report['ranks'])
    assert 'does not invoke TorchTitan Trainer.train_step' in report['scope']
    receipt=report['ranks'][0]
    counts=receipt['rank_microbatch_target_counts']
    assert len(counts)==2 and all(len(values)==2 for values in counts)
    assert counts[0][0]>counts[0][1] and counts[1][0]>counts[1][1]
    assert sum(sum(values) for values in counts)==receipt['global_assistant_target_count']>0
    assert sum(counts[0])!=sum(counts[1])
    assert len(report['qualifier_source_sha256'])==64
    assert report['clip_grad_max_norm']==pytest.approx(.25)
    assert report['optimizer_implementation'].startswith('for-loop CPU compatibility')
    groups=report['optimizer_groups']
    assert len(groups)==2
    assert groups[0]['weight_decay']==0.
    assert groups[1]['weight_decay']==pytest.approx(.01)
    assert all(g['betas']==[.9,.95] and g['eps']==pytest.approx(1e-8) for g in groups)
    first_lrs=receipt['first_update_optimizer_group_lrs'][0]
    assert first_lrs==pytest.approx([5e-5,5e-5])
    eos=receipt['rank_microbatch_eos_target_counts'];ignored=receipt['rank_microbatch_ignored_positions']
    assert any(eos[r][m]>0 and ignored[r][m]>0 for r in range(2) for m in range(2))
    assert all(len(set(counts[r]))==2 for r in range(2))

def test_formal_base_handoff_rejects_same_weight_shapes_with_wrong_rope(tmp_path):
    from yuformer_model.config import ModelConfig
    c=fixture_contract(tmp_path);c['mode']='production';c['checkpoint']={'async_mode':'disabled'};checkpoint=tmp_path/'fake-base-negative-fixture';checkpoint.mkdir()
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


def overaligned_contract(tmp_path, count):
    c=fixture_contract(tmp_path)
    tokenizer=Tokenizer.from_file(c['data']['tokenizer'])
    records=[{'sample_id':f'overaligned-{i}','split':'train',
        'messages':[{'role':'user','content':'q'}, {'role':'assistant','content':'a '*15}],
        'metadata':{'use':'sft','quality':{'decision':'candidate'}}} for i in range(count)]
    from yuformer_sft.packing import encode_chat
    assert 16<len(encode_chat(records[0]['messages'],tokenizer).input_ids)<=33
    out=tmp_path/'overaligned'
    build_packs(records,out,tokenizer=tokenizer,tokenizer_sha256=file_sha(c['data']['tokenizer']),
        input_identity={'fixture':'overaligned'},seq_len=32,alignment_packs=8,split='train')
    c['data']['train_manifest']=str(out/'manifest.json')
    return c


def test_actual_complete_padding_updates_are_rejected_before_model_or_training(tmp_path):
    c=overaligned_contract(tmp_path,1)
    m=json.loads(Path(c['data']['train_manifest']).read_text())
    assert m['num_packs']==8 and m['counts']['real_packs']==1 and m['counts']['padding_packs']==7
    with pytest.raises(ValueError,match='wholly padding optimizer update'):
        build_config(c)


def test_larger_alignment_with_a_real_pack_in_every_global_update_is_allowed(tmp_path):
    c=overaligned_contract(tmp_path,7)
    cfg=build_config(c)
    assert cfg.training.global_batch_size==2 and cfg.training.steps==4


@pytest.mark.parametrize('field,value',[('real_packs',True),('padding_packs',-1),('padding_packs',0),('num_packs',8.0)])
def test_pack_accounting_cannot_hide_or_misdeclare_the_padding_tail(tmp_path,field,value):
    c=overaligned_contract(tmp_path,7);path=Path(c['data']['train_manifest']);m=json.loads(path.read_text())
    if field=='num_packs':m[field]=value
    else:m['counts'][field]=value
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='pack accounting'):
        build_config(c)


@pytest.mark.parametrize('section,field,value',[('parallel','world_size',True),('train','micro_batch_size',1.0),('train','grad_accum',False)])
def test_sft_update_geometry_rejects_booleans_and_fractional_counts(tmp_path,section,field,value):
    c=fixture_contract(tmp_path);c[section][field]=value
    with pytest.raises(ValueError,match='positive integers'):
        build_config(c)


def test_boolean_warmup_does_not_silently_become_one_update(tmp_path):
    c=fixture_contract(tmp_path);c['optim']['warmup_steps']=True
    with pytest.raises(ValueError,match='step/warmup budget'):
        build_config(c)


def test_missing_explicit_schedule_cannot_reuse_an_implicit_old_lr_contract(tmp_path):
    c=fixture_contract(tmp_path);del c['optim']['schedule']
    with pytest.raises(ValueError,match='explicit actual-update LR'):
        build_config(c)


@pytest.mark.parametrize('field,value',[('lr',0),('lr',True),('lr',float('inf')),('lr',float('nan')),
    ('clip_grad',0),('clip_grad',float('nan')),('weight_decay',-1),('weight_decay',float('inf')),
    ('adam_eps',0),('adam_eps',float('inf')),('adam_betas',[1,.95]),('adam_betas',[.9,float('nan')]),
    ('adam_betas',[True,.95]),('adam_betas',[.9])])
def test_invalid_optimizer_numbers_fail_before_any_parameter_update(tmp_path,field,value):
    c=fixture_contract(tmp_path);c['optim'][field]=value
    with pytest.raises(ValueError,match='finite SFT optimizer field'):
        build_config(c)


def test_sft_requires_tokenizer_and_model_eos_zero_to_match(tmp_path):
    c=fixture_contract(tmp_path)
    model_path=Path(c['model']['configs'])
    import yaml
    model=yaml.safe_load(model_path.read_text())
    model['presets']['tiny']['eos_token_id']=1
    model_path.write_text(yaml.safe_dump(model))
    with pytest.raises(ValueError,match='share the frozen EOS token ID 0'):
        build_config(c)


def test_sft_rejects_nonzero_eos_even_when_manifest_tokenizer_hash_is_rebound(tmp_path):
    c=fixture_contract(tmp_path)
    token_path=Path(c['data']['tokenizer'])
    order=[*REQUIRED_SPECIAL_TOKENS[1:],REQUIRED_SPECIAL_TOKENS[0],'[UNK]','user','assistant','q','a']
    vocab={word:i for i,word in enumerate(order)}
    tokenizer=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'))
    tokenizer.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(t,special=True) for t in REQUIRED_SPECIAL_TOKENS])
    tokenizer.save(str(token_path))
    manifest_path=Path(c['data']['train_manifest'])
    manifest=json.loads(manifest_path.read_text())
    manifest['tokenizer_sha256']=file_sha(token_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='requires EOS token ID 0'):
        build_config(c)


def test_distributed_local_loss_contributions_use_one_global_assistant_target_denominator():
    from torchtitan.components.loss import CrossEntropyLoss
    torch.manual_seed(31)
    loss_fn=CrossEntropyLoss.Config(global_vocab_size=64).build()
    left=torch.randn(1,4,64,requires_grad=True);right=torch.randn(1,4,64,requires_grad=True)
    left_labels=torch.tensor([[4,-100,-100,-100]])
    right_labels=torch.tensor([[5,6,7,-100]])
    total=(left_labels!=-100).sum()+(right_labels!=-100).sum()
    left_loss,_=loss_fn(left,left_labels,total)
    right_loss,_=loss_fn(right,right_labels,total)
    (left_loss+right_loss).backward()
    combined=torch.cat((left.detach(),right.detach()),dim=0).requires_grad_()
    labels=torch.cat((left_labels,right_labels),dim=0)
    expected=torch.nn.functional.cross_entropy(combined.flatten(0,1),labels.flatten(),
        ignore_index=-100,reduction='sum')/total
    expected.backward()
    torch.testing.assert_close(torch.cat((left.grad,right.grad),dim=0),combined.grad,rtol=1e-6,atol=1e-7)


@pytest.mark.parametrize('chunks',[0,3,True])
def test_chunked_loss_geometry_is_rejected_during_preflight(tmp_path,chunks):
    c=fixture_contract(tmp_path);c['loss']['num_chunks']=chunks
    with pytest.raises(ValueError,match='chunk count'):
        build_config(c)


def test_unknown_segment_attention_backend_is_rejected_during_preflight(tmp_path):
    c=fixture_contract(tmp_path);c['attention']['backend']='dense-unmasked'
    with pytest.raises(ValueError,match='attention backend'):
        build_config(c)

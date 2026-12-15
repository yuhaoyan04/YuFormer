"""Explicit typed SFT config; formal GPU release remains separately gated."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import torch

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import CompileConfig, DebugConfig, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.protocols.model_spec import ModelSpec
from yuformer_ext.parallelize import parallelize_yuformer
from yuformer_ext.metrics import YuFormerMetricsProcessor
from yuformer_sft.offline_dataset import file_sha
from yuformer_sft.packing import chat_contract_sha256, validate_tokenizer_contract
from yuformer_model.config import ModelConfig

from .data import PackedSFTDataLoader
from .model import SFTTitanModel
from .lr import SCHEDULE, SFTLRSchedulersContainer, schedule_contract
from .checkpoint import SFTCheckpointManager
from .sft_clocked_optim import sft_adamw_config
from .runtime import SFTTrainer
from .validation import SFTValidator
from .backend_contract import validate_torchtitan_source


def runtime_identity(contract):
    c=contract;data=c['data'];model=c['model']
    artifacts={path:file_sha(path) for path in [data['train_manifest'],data['tokenizer'],model['configs'],*data['validation_manifests']]}
    if model.get('base_checkpoint'):
        metadata=str(Path(model['base_checkpoint'])/'.metadata');artifacts[metadata]=file_sha(metadata)
    sources={}
    for directory in c['source_roots']:
        root=Path(directory).resolve(strict=True)
        found=list(root.rglob('*.py'))
        if not found:raise ValueError('empty runtime source closure')
        sources.update({str(p):file_sha(p) for p in found})
    titan_spec=importlib.util.find_spec('torchtitan')
    if titan_spec is None or titan_spec.origin is None:raise ValueError('pinned TorchTitan implementation cannot be located')
    sources.update({str(p):file_sha(p) for p in Path(titan_spec.origin).parent.rglob('*.py')})
    payload={'contract':c,'artifact_sha256':artifacts,'source_sha256':sources,'torch_version':torch.__version__,
        'torch_git_version':torch.version.git_version,'torch_cuda_build':torch.version.cuda,'python_version':list(sys.version_info[:3]),
        'chat_contract_sha256':chat_contract_sha256()}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build_config(contract):
    c=contract
    if c['backend']!='torchtitan-v0.3.0':raise ValueError('SFT requires the pinned backend')
    if c['mode'] not in ('qualification','production'):raise ValueError('invalid SFT mode')
    # Qualification may construct typed contracts directly; production also
    # binds the explicit source root selected by its standalone launcher.
    backend_root = (c['source_roots'][0] if c['mode']=='production' else
                    Path(sys.modules['torchtitan.trainer'].__file__).resolve().parents[1])
    validate_torchtitan_source(backend_root)
    data=c['data'];train=c['train'];parallel=c['parallel'];optim=c['optim']
    manifest=json.loads(Path(data['train_manifest']).read_text())
    if manifest['split']!='train':raise ValueError('SFT train manifest is not a train split')
    if 'seq_len' in train and (type(train['seq_len']) is not int or train['seq_len']!=manifest['seq_len']):
        raise ValueError('declared SFT sequence length differs from the packed manifest')
    allowed_optim={'schedule','lr','warmup_steps','min_lr_ratio','weight_decay','clip_grad','adam_betas','adam_eps'}
    if set(optim)-allowed_optim:
        raise ValueError('unsupported SFT optimizer fields: '+','.join(sorted(set(optim)-allowed_optim)))
    checkpoint=c.get('checkpoint')
    if checkpoint is not None and (not isinstance(checkpoint,dict) or set(checkpoint)!={'async_mode'}):
        raise ValueError('SFT checkpoint config requires only an explicit async_mode')
    checkpoint_mode='async_with_pinned_mem' if checkpoint is None else checkpoint['async_mode']
    if checkpoint_mode not in ('disabled','async','async_with_pinned_mem'):
        raise ValueError('unsupported SFT checkpoint async_mode')
    world=parallel['world_size'];micro=train['micro_batch_size'];accum=train['grad_accum']
    if any(type(v) is not int or v<1 for v in (world,micro,accum)):
        raise ValueError('SFT DP/microbatch/accumulation geometry requires positive integers')
    global_batch=world*micro*accum
    counts=manifest['counts'];real=counts['real_packs'];padding=counts['padding_packs'];total=manifest['num_packs']
    if (any(type(v) is not int or v<0 for v in (real,padding,total))
            or real<1 or real+padding!=total):
        raise ValueError('invalid SFT real/padding pack accounting')
    if total%global_batch:raise ValueError('pack budget not divisible by complete global updates')
    if padding>=global_batch:
        raise ValueError('SFT contains a wholly padding optimizer update; repack for the actual global batch')
    steps=manifest['num_packs']//global_batch
    if steps<1 or type(optim['warmup_steps']) is not int or not 0<=optim['warmup_steps']<steps:raise ValueError('invalid SFT step/warmup budget')
    if optim.get('schedule')!=SCHEDULE:raise ValueError('SFT requires an explicit actual-update LR schedule contract')
    schedule_contract(steps,optim['warmup_steps'],optim['min_lr_ratio'])
    for name,value,positive in [('lr',optim['lr'],True),('clip_grad',optim['clip_grad'],True),
            ('weight_decay',optim.get('weight_decay',.1),False),('adam_eps',optim.get('adam_eps',1e-8),True)]:
        if (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)
                or (value<=0 if positive else value<0)):
            raise ValueError('invalid finite SFT optimizer field: '+name)
    betas=optim.get('adam_betas',(.9,.95))
    if (not isinstance(betas,(tuple,list)) or len(betas)!=2 or any(isinstance(v,bool)
            or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<1 for v in betas)):
        raise ValueError('invalid finite SFT optimizer field: adam_betas')
    if file_sha(data['tokenizer'])!=manifest['tokenizer_sha256']:raise ValueError('SFT tokenizer mismatch')
    model_config=ModelConfig.from_preset(c['model']['preset'],c['model']['configs'])
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(data['tokenizer'])
    eos_token_id=validate_tokenizer_contract(tokenizer)['<|endoftext|>']
    if eos_token_id!=0 or model_config.eos_token_id!=eos_token_id:
        raise ValueError('SFT tokenizer and model must share the frozen EOS token ID 0')
    if (model_config.vocab_size!=c['model']['vocab_size'] or model_config.max_seq_len<manifest['seq_len']
        or model_config.vocab_size<=manifest.get('max_token_id',model_config.vocab_size)):
        raise ValueError('SFT model/packed data geometry or token vocabulary mismatch')
    if parallel['replicate_degree']*parallel['shard_degree']!=world:raise ValueError('SFT FSDP topology product differs from world')
    if not data['validation_manifests'] or len(data['validation_manifests'])!=len(data['validation_cohorts']):raise ValueError('invalid SFT validation roster')
    for path in data['validation_manifests']:
        validation=json.loads(Path(path).read_text())
        if (validation['split']=='train' or validation['tokenizer_sha256']!=manifest['tokenizer_sha256'] or
            validation['seq_len']!=manifest['seq_len'] or validation['num_packs']%(world*micro)):
            raise ValueError('heldout SFT manifest geometry/identity mismatch')
    chunks=c['loss']['num_chunks'];backend=c['attention']['backend']
    if type(chunks) is not int or chunks<1 or manifest['seq_len']%chunks:
        raise ValueError('SFT loss chunk count must be a positive divisor of packed sequence length')
    if backend not in ('sdpa','flex'):
        raise ValueError('SFT packed attention backend must be sdpa or flex')
    identity=runtime_identity(c)
    if c['mode']=='production':
        if not c['model'].get('base_checkpoint'):raise ValueError('formal SFT requires an admitted base checkpoint')
        if checkpoint is None:raise ValueError('formal SFT requires an explicit checkpoint async_mode')
        gate=json.loads(Path(c['production_gate']).read_text())
        required={'gpu_forward_backward_parity','eight_gpu_throughput','native_sigkill_resume',
            'base_checkpoint_admission','data_quality_release','downstream_baseline_protocol'}
        if (gate.get('status')!='PASS' or set(gate.get('checks',{}))!=required or
            any(gate['checks'][k].get('status')!='PASS' for k in required) or
            gate.get('runtime_identity')!=identity):
            raise ValueError('formal SFT gates incomplete or bound to a different contract')
        base=gate['checks']['base_checkpoint_admission'];declared=base.get('model_contract',{})
        semantic=['vocab_size','hidden_size','intermediate_size','num_layers','num_heads','num_kv_heads',
            'window_size','attention_every','rope_every','rope_base','rope_percent','qk_norm',
            'attention_output_gate','norm_eps','tie_word_embeddings','bf16_hygiene','eos_token_id','pad_token_id','bos_token_id']
        declared_capacity = declared.get('max_seq_len')
        if type(declared_capacity) is not int or declared_capacity < 1:
            raise ValueError('SFT base model contract requires a positive integer max_seq_len')
        if (any(declared.get(name)!=getattr(model_config,name) for name in semantic)
                or declared_capacity > model_config.max_seq_len):
            raise ValueError('SFT model semantics/RoPE/capacity differ from the admitted base checkpoint')
        chain_path=Path(c['resource_release_receipt']);chain=json.loads(chain_path.read_text())
        if (chain.get('status')!='PASS_COMPLETE_4K_WSD_16K_64K_TRAINING_AND_ACTUAL_CAPABILITY_GATES'
            or base.get('source_chain_health_sha256')!=file_sha(chain_path)
            or base.get('tokenizer_sha256')!=manifest['tokenizer_sha256']
            or base.get('checkpoint_path')!=str(Path(c['model']['base_checkpoint']).resolve())
            or base.get('checkpoint_metadata_sha256')!=file_sha(Path(c['model']['base_checkpoint'])/'.metadata')):
            raise ValueError('SFT base handoff does not match the completed context chain/checkpoint/tokenizer')
    model=ModelSpec(name='yuformer_sft',flavor=c['model']['preset'],
        model=SFTTitanModel.Config(preset=c['model']['preset'],config_path=c['model']['configs'],packed_backend=c['attention']['backend']),
        parallelize_fn=parallelize_yuformer,pipelining_fn=None,post_optimizer_build_fn=None,state_dict_adapter=None)
    return SFTTrainer.Config(sft_identity=identity,model_spec=model,hf_assets_path=str(Path(data['tokenizer']).parent),
        dump_folder=c['out_dir'],tokenizer=HuggingFaceTokenizer.Config(),
        dataloader=PackedSFTDataLoader.Config(manifest=data['train_manifest'],manifest_sha256=file_sha(data['train_manifest']),
            qualification_only=c['mode']=='qualification',release_manifest=data.get('release_manifest','')),
        loss=ChunkedLossWrapper.Config(num_chunks=c['loss']['num_chunks'],loss_fn=CrossEntropyLoss.Config(global_vocab_size=c['model']['vocab_size'])),
        optimizer=sft_adamw_config(optim),lr_scheduler=SFTLRSchedulersContainer.Config(warmup_steps=optim['warmup_steps'],
            total_steps=steps,decay_type='cosine',min_lr_factor=optim['min_lr_ratio']),
        training=TrainingConfig(local_batch_size=micro,global_batch_size=global_batch,seq_len=manifest['seq_len'],steps=steps,
            max_norm=optim['clip_grad'],dtype='float32',mixed_precision_param='bfloat16',mixed_precision_reduce='float32',disable_cuda_graphs=True),
        parallelism=ParallelismConfig(data_parallel_replicate_degree=parallel['replicate_degree'],
            data_parallel_shard_degree=parallel['shard_degree'],spmd_backend='partial_dtensor'),
        compile=CompileConfig(enable=c['compile']['enable'],components=['model','loss'],backend='inductor'),
        activation_checkpoint=FullAC.Config() if train['activation_checkpointing'] else None,
        checkpoint=SFTCheckpointManager.Config(enable=True,interval=train['save_every'],last_save_model_only=False,
            initial_load_path=c['model'].get('base_checkpoint'),initial_load_model_only=True,
            require_initial_model_load=c['model'].get('base_checkpoint') is not None,
            require_full_state_resume=False,
            async_mode=checkpoint_mode,keep_latest_k=2,keep_every=train['keep_every']),
        metrics=YuFormerMetricsProcessor.Config(log_freq=train['log_every'],enable_tensorboard=True,
            bf16_peak_flops=c['hardware']['bf16_dense_peak_flops_per_device'],expected_gpu_name=c['hardware']['gpu_name']),
        debug=DebugConfig(seed=c['seed'],deterministic=False),
        validator=SFTValidator.Config(enable=True,freq=train['eval_every'],steps=1,final_step=steps,
            dataloader=PackedSFTDataLoader.Config(),manifests=data['validation_manifests'],cohort_names=data['validation_cohorts']))

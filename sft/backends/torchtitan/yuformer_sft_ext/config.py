"""Explicit typed SFT config; formal GPU release remains separately gated."""
import hashlib
import json
from pathlib import Path
import torch

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optimizer import LRSchedulersContainer
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import CompileConfig, DebugConfig, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.protocols.model_spec import ModelSpec
from yuformer_ext.checkpoint import YuFormerCheckpointManager
from yuformer_ext.optim import adamw_config
from yuformer_ext.parallelize import parallelize_yuformer
from yuformer_ext.metrics import YuFormerMetricsProcessor
from yuformer_sft.offline_dataset import file_sha
from yuformer_sft.packing import chat_contract_sha256
from yuformer_model.config import ModelConfig

from .data import PackedSFTDataLoader
from .model import SFTTitanModel
from .runtime import SFTTrainer
from .validation import SFTValidator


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
    payload={'contract':c,'artifact_sha256':artifacts,'source_sha256':sources,'torch_version':torch.__version__,
        'chat_contract_sha256':chat_contract_sha256()}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build_config(contract):
    c=contract
    if c['backend']!='torchtitan-v0.3.0':raise ValueError('SFT requires the pinned backend')
    if c['mode'] not in ('qualification','production'):raise ValueError('invalid SFT mode')
    data=c['data'];train=c['train'];parallel=c['parallel'];optim=c['optim']
    manifest=json.loads(Path(data['train_manifest']).read_text())
    if manifest['split']!='train':raise ValueError('SFT train manifest is not a train split')
    world=parallel['world_size'];micro=train['micro_batch_size'];accum=train['grad_accum']
    global_batch=world*micro*accum
    if world<1 or micro<1 or accum<1 or manifest['num_packs']%global_batch:raise ValueError('pack budget not divisible by complete global updates')
    steps=manifest['num_packs']//global_batch
    if steps<1 or not 0<=optim['warmup_steps']<steps:raise ValueError('invalid SFT step/warmup budget')
    if file_sha(data['tokenizer'])!=manifest['tokenizer_sha256']:raise ValueError('SFT tokenizer mismatch')
    model_config=ModelConfig.from_preset(c['model']['preset'],c['model']['configs'])
    if model_config.vocab_size!=c['model']['vocab_size'] or model_config.max_seq_len<manifest['seq_len']:raise ValueError('SFT model/packed data geometry mismatch')
    if parallel['replicate_degree']*parallel['shard_degree']!=world:raise ValueError('SFT FSDP topology product differs from world')
    if not data['validation_manifests'] or len(data['validation_manifests'])!=len(data['validation_cohorts']):raise ValueError('invalid SFT validation roster')
    for path in data['validation_manifests']:
        validation=json.loads(Path(path).read_text())
        if (validation['split']=='train' or validation['tokenizer_sha256']!=manifest['tokenizer_sha256'] or
            validation['seq_len']!=manifest['seq_len'] or validation['num_packs']%(world*micro)):
            raise ValueError('heldout SFT manifest geometry/identity mismatch')
    identity=runtime_identity(c)
    if c['mode']=='production':
        if not c['model'].get('base_checkpoint'):raise ValueError('formal SFT requires an admitted base checkpoint')
        gate=json.loads(Path(c['production_gate']).read_text())
        required={'gpu_forward_backward_parity','eight_gpu_throughput','native_sigkill_resume',
            'base_checkpoint_admission','data_quality_release','downstream_baseline_protocol'}
        if (gate.get('status')!='PASS' or set(gate.get('checks',{}))!=required or
            any(gate['checks'][k].get('status')!='PASS' for k in required) or
            gate.get('runtime_identity')!=identity):
            raise ValueError('formal SFT gates incomplete or bound to a different contract')
    model=ModelSpec(name='yuformer_sft',flavor=c['model']['preset'],
        model=SFTTitanModel.Config(preset=c['model']['preset'],config_path=c['model']['configs'],packed_backend=c['attention']['backend']),
        parallelize_fn=parallelize_yuformer,pipelining_fn=None,post_optimizer_build_fn=None,state_dict_adapter=None)
    return SFTTrainer.Config(sft_identity=identity,model_spec=model,hf_assets_path=str(Path(data['tokenizer']).parent),
        dump_folder=c['out_dir'],tokenizer=HuggingFaceTokenizer.Config(),
        dataloader=PackedSFTDataLoader.Config(manifest=data['train_manifest'],manifest_sha256=file_sha(data['train_manifest']),
            qualification_only=c['mode']=='qualification',release_manifest=data.get('release_manifest','')),
        loss=ChunkedLossWrapper.Config(num_chunks=c['loss']['num_chunks'],loss_fn=CrossEntropyLoss.Config(global_vocab_size=c['model']['vocab_size'])),
        optimizer=adamw_config(optim),lr_scheduler=LRSchedulersContainer.Config(warmup_steps=optim['warmup_steps'],
            total_steps=steps,decay_ratio=(steps-optim['warmup_steps'])/steps,decay_type='cosine',min_lr_factor=optim['min_lr_ratio']),
        training=TrainingConfig(local_batch_size=micro,global_batch_size=global_batch,seq_len=manifest['seq_len'],steps=steps,
            max_norm=optim['clip_grad'],dtype='float32',mixed_precision_param='bfloat16',mixed_precision_reduce='float32',disable_cuda_graphs=True),
        parallelism=ParallelismConfig(data_parallel_replicate_degree=parallel['replicate_degree'],
            data_parallel_shard_degree=parallel['shard_degree'],spmd_backend='partial_dtensor'),
        compile=CompileConfig(enable=c['compile']['enable'],components=['model','loss'],backend='inductor'),
        activation_checkpoint=FullAC.Config() if train['activation_checkpointing'] else None,
        checkpoint=YuFormerCheckpointManager.Config(enable=True,interval=train['save_every'],last_save_model_only=False,
            initial_load_path=c['model'].get('base_checkpoint'),initial_load_model_only=True,
            async_mode='async_with_pinned_mem',keep_latest_k=2,keep_every=train['keep_every']),
        metrics=YuFormerMetricsProcessor.Config(log_freq=train['log_every'],enable_tensorboard=True,
            bf16_peak_flops=c['hardware']['bf16_dense_peak_flops_per_device'],expected_gpu_name=c['hardware']['gpu_name']),
        debug=DebugConfig(seed=c['seed'],deterministic=False),
        validator=SFTValidator.Config(enable=True,freq=train['eval_every'],steps=1,final_step=steps,
            dataloader=PackedSFTDataLoader.Config(),manifests=data['validation_manifests'],cohort_names=data['validation_cohorts']))

#!/usr/bin/env python3
"""Preflight or launch the isolated, identity-bound TorchTitan SFT candidate."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys


def load_contract(path):
    value=os.path.expandvars(Path(path).read_text())
    if '${' in value:raise ValueError('unresolved environment paths in SFT contract')
    return json.loads(value)


def _load_node_context(contract):
    control_src = os.environ.get('YUFORMER_POSTTRAIN_CONTROL_SRC')
    roots = contract.get('source_roots')
    if (not isinstance(control_src, str) or not Path(control_src).is_absolute()
            or os.path.normpath(control_src) != control_src
            or not isinstance(roots, list) or control_src not in roots):
        raise RuntimeError('SFT node-fence source root is not pinned by contract')
    # The outer controller pins this exact source root; no arbitrary module search.
    sys.path.insert(0, control_src)
    from yuformer_posttrain_control.runtime_context import (
        install_train_step_fence, require_node_context,
    )
    return require_node_context(contract), install_train_step_fence


def main(args):
    c=load_contract(args.config)
    roots=c.get('source_roots')
    if not isinstance(roots,list) or not roots or not isinstance(roots[0],str):
        raise ValueError('SFT contract must declare the prepared TorchTitan root first in source_roots')
    vendor_root=Path(roots[0])
    if (not vendor_root.is_absolute() or vendor_root.is_symlink() or not vendor_root.is_dir()):
        raise ValueError('configured SFT TorchTitan source root is missing or invalid: '+str(vendor_root))
    vendor_root=str(vendor_root.resolve(strict=True))
    # Preflight remains CPU-only and does not require a node lease. Every
    # actual parent or worker execution requires a fresh Root-issued context
    # before importing/building TorchTitan config or constructing a trainer.
    node_context, install_train_step_fence = (None, None)
    if not args.preflight_only:
        node_context, install_train_step_fence = _load_node_context(c)
    original_visibility=os.environ.get('CUDA_VISIBLE_DEVICES')
    if args.preflight_only or not args.worker:os.environ['CUDA_VISIBLE_DEVICES']=''
    # Dependencies are explicitly declared external sources. Neither the active
    # pretrain adapter nor its environment is modified by this launcher.
    sys.path[:0]=[vendor_root,os.environ['YUFORMER_SFT_SRC'],os.environ['YUFORMER_MODEL_SRC'],
        os.environ['YUFORMER_PRETRAIN_ADAPTER_ROOT'],os.environ['YUFORMER_SFT_ADAPTER_ROOT']]
    from yuformer_sft_ext.config import build_config
    config=build_config(c)
    if not args.worker:
        import torch
        if torch.cuda.is_initialized():raise RuntimeError('CPU launch preflight unexpectedly initialized CUDA')
    if int(os.environ.get('WORLD_SIZE',c['parallel']['world_size']))!=c['parallel']['world_size']:
        raise ValueError('SFT runtime world differs from contract')
    if args.preflight_only:
        print(json.dumps({'status':'PASS_CONFIG_PREFLIGHT_NOT_GPU_QUALIFICATION','mode':c['mode'],
            'runtime_identity':config.sft_identity,'steps':config.training.steps,
            'global_batch_packs':config.training.global_batch_size,'sequence_length':config.training.seq_len},sort_keys=True));return
    chain=json.loads(Path(c['resource_release_receipt']).read_text())
    if chain.get('status')!='PASS_COMPLETE_4K_WSD_16K_64K_TRAINING_AND_ACTUAL_CAPABILITY_GATES':
        raise RuntimeError('the complete pretrain context chain still owns the GPUs')
    # An occupied UUID is a hard refusal. Do this before importing/building a
    # CUDA Trainer so a qualification cannot take memory from live pretraining.
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True).strip()
    # This guard runs before any SFT rank creates a context. A launcher-level
    # process owns it to avoid races against the SFT ranks themselves.
    if not args.worker:
        if active:raise RuntimeError('GPUs already have compute processes; SFT launch refused')
        out=Path(c['out_dir']);out.mkdir(parents=True,exist_ok=True)
        lock=(out/'launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        node_context.assert_current()
        command=[sys.executable,'-m','torch.distributed.run','--standalone',
            '--nproc_per_node',str(c['parallel']['world_size']),str(Path(__file__).resolve()),'--config',str(args.config.resolve()),'--worker']
        worker_env={**os.environ,'YUFORMER_SFT_LAUNCH_IDENTITY':config.sft_identity}
        if original_visibility is None:worker_env.pop('CUDA_VISIBLE_DEVICES',None)
        else:worker_env['CUDA_VISIBLE_DEVICES']=original_visibility
        result=subprocess.run(command,env=worker_env)
        if result.returncode:raise RuntimeError('SFT workers failed; inspect original logs')
        return
    if os.environ.get('YUFORMER_SFT_LAUNCH_IDENTITY')!=config.sft_identity:raise ValueError('worker identity differs from launcher preflight')
    # The inherited identity alone is replayable; re-check the current node
    # generation, Root-registered leader ancestry, and expected output binding.
    node_context.assert_current()
    trainer=None
    try:
        trainer=config.build()
        install_train_step_fence(trainer, node_context)
        trainer.train()
    finally:
        if trainer is not None:trainer.close()
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    main(parser.parse_args())

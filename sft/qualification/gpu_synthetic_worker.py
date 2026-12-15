#!/usr/bin/env python3
"""Synthetic-only real YuFormer SFTTrainer update and full-DCP restore probe.

Run under Root's owned torchrun supervisor. This file deliberately has no
default production contract, checkpoint path, or execution on import.
"""
import argparse
import json
import os
from pathlib import Path
import stat
import sys


def _check_contract(path: Path, phase: str) -> dict:
    c = json.loads(path.read_text())
    if c.get("mode") != "qualification":
        raise ValueError("synthetic SFT probe requires mode=qualification")
    if c.get("model", {}).get("base_checkpoint"):
        raise ValueError("synthetic SFT probe must not load a production base checkpoint")
    p = c.get("parallel", {})
    if (p.get("world_size"), p.get("replicate_degree"), p.get("shard_degree")) != (8, 2, 4):
        raise ValueError("probe requires the explicit 8-rank HSDP 2x4 topology")
    train = c.get("train", {})
    if train.get("save_every") != 1 or train.get("activation_checkpointing") is not False:
        raise ValueError("tiny probe contract must save each update and disable activation checkpointing")
    if c.get("compile", {}).get("enable") is not False:
        raise ValueError("tiny probe must disable compilation")
    out = Path(c["out_dir"])
    if not out.is_absolute() or out.is_symlink():
        raise ValueError("probe output must be an absolute nonsymlink path")
    if phase == "resume" and not out.is_dir():
        raise ValueError("resume requires the prior probe output directory")
    return c


def _check_ipc_tmpdir() -> None:
    raw = os.environ.get("TMPDIR")
    if not raw:
        raise RuntimeError("Root supervisor must set a short private TMPDIR for PROCESS IPC")
    path = Path(raw)
    if not path.is_absolute() or len(os.fsencode(str(path))) > 48 or path.is_symlink():
        raise RuntimeError("TMPDIR must be a short absolute nonsymlink path")
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077:
        raise RuntimeError("TMPDIR must be a private directory (mode 0700)")
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        raise RuntimeError("TMPDIR must be owned by the current diagnostic user")


def run(contract_path: Path, phase: str) -> dict:
    c = _check_contract(contract_path, phase)
    _check_ipc_tmpdir()
    # Keep the active backend first, matching the qualified production import
    # order. Root's launcher pins each origin and prepares these paths.
    roots = c["source_roots"]
    if not isinstance(roots, list) or not roots or any(not Path(p).is_absolute() for p in roots):
        raise ValueError("contract must pin absolute source_roots")
    sys.path[:0] = roots

    import torch.distributed as dist
    from torchtitan.components.checkpointer import AsyncMode
    from yuformer_sft_ext.config import build_config

    typed = build_config(c)
    if typed.training.global_batch_size != 8 * c["train"]["micro_batch_size"] * c["train"]["grad_accum"]:
        raise RuntimeError("typed global pack geometry differs from the 8-rank contract")
    manifest = json.loads(Path(c["data"]["train_manifest"]).read_text())
    if manifest["num_packs"] % typed.training.global_batch_size:
        raise RuntimeError("synthetic manifest is not divisible by the real global batch")
    actual_steps = manifest["num_packs"] // typed.training.global_batch_size
    if actual_steps < 2 or typed.training.steps != actual_steps:
        raise RuntimeError("synthetic update count is below two or differs from the manifest")
    # The first SFT GPU acceptance uses native synchronous DCP. The separate
    # hardware test already covers PROCESS+pinned staging for TinyNet.
    typed.checkpoint.async_mode = AsyncMode.DISABLED
    typed.checkpoint.interval = 1
    typed.checkpoint.last_save_model_only = False
    if phase == "train":
        typed.checkpoint.initial_load_path = None
        typed.checkpoint.initial_load_model_only = True
    else:
        # Let the native manager discover its own checkpoint.folder/step-*;
        # initial_load_path is a fallback source, not the run output directory.
        typed.checkpoint.initial_load_path = None
        typed.checkpoint.initial_load_model_only = False

    trainer = None
    try:
        # TorchTitan Trainer owns distributed initialization and uses meta
        # construction before device materialization; do not init a second PG.
        trainer = typed.build()
        if phase == "train":
            trainer.train()
        else:
            loaded = trainer.checkpointer.load(step=-1)
            if loaded is not True:
                raise RuntimeError("native full-state restore did not report a loaded checkpoint")
            cursor = trainer.dataloader.state_dict()["consumed_global_packs"]
            epoch = trainer.lr_schedulers.state_dict()["last_epoch"]
            if (trainer.step != actual_steps or cursor != actual_steps * typed.training.global_batch_size
                    or epoch != actual_steps):
                raise RuntimeError("native restore did not recover the finite SFT clocks/cursor")
            trainer.checkpointer.finalize_async()
        if trainer.step != typed.training.steps:
            raise RuntimeError("SFTTrainer did not reach its finite synthetic update budget")
        if dist.is_initialized():
            dist.barrier()
        report = {
            "status": "PASS_ACCOUNTING_NOT_CAPABILITY",
            "formal_release": False,
            "phase": phase,
            "runtime_identity": typed.sft_identity,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
            "steps": trainer.step,
            "global_batch_packs": typed.training.global_batch_size,
            "train_packs": manifest["num_packs"],
            "checkpoint_mode": "native_sync_full_state",
            "training_labels_added_by_resume_phase": 0 if phase == "resume" else None,
        }
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(json.dumps(report, sort_keys=True), flush=True)
        return report
    finally:
        if trainer is not None:
            trainer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--phase", choices=("train", "resume"), required=True)
    args = parser.parse_args()
    run(args.contract, args.phase)


if __name__ == "__main__":
    main()

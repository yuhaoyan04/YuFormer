#!/usr/bin/env python3
"""Plan-backed CPU canary for the real inherited TorchTitan Trainer.train_step.

Invoke later only under a separately approved 2-rank CPU/Gloo resource ticket:
  torchrun --standalone --nproc_per_node=2 \\
    /opt/yuformer-build/sft_trainer_train_step_canary_20261209_v5.py \\
    --out /opt/yuformer-build/sft-trainer-step-canary-<fresh-tag>

The repository production source remains frozen; this separate candidate may be run under the existing resource guard without changing it. It does
not call Trainer.__init__, SFT config.build, FSDP2, NCCL, data loaders, checkpoints,
or model weights. It does call the actual inherited Trainer.train_step and its
actual forward/backward, loss, optimizer, scheduler, clipping, and TT token-count
collective code paths on a tiny randomly initialized SFT model.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer")
SOURCE_ROOTS = [
    ROOT / "sft/src",
    ROOT / "model/src",
    ROOT / "pretrain/backends/torchtitan",
    ROOT / "sft/backends/torchtitan",
]
sys.path[:0] = [str(path) for path in SOURCE_ROOTS]


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _sum_hook(process_group, bucket):
    """DDP hook that SUMs rank gradients, matching the SFT FSDP divide factor 1."""
    future = __import__("torch").distributed.all_reduce(
        bucket.buffer(), group=process_group, op=__import__("torch").distributed.ReduceOp.SUM,
        async_op=True,
    ).get_future()
    return future.then(lambda done: done.value()[0])


class _SizeOneAxis:
    """Only lets TT's optional disabled-PP query return None without mesh building."""
    def size(self):
        return 1


class _NoOpUnusedCheckpointer:
    """The actual train_step calls this wait hook; checkpointing is out of scope."""
    def maybe_wait_for_staging(self):
        return None


def _tiny_model_yaml(path: Path) -> None:
    # Same small architectural contract used by the repository SFT CPU fixture.
    # This is synthetic config only; it loads no checkpoint or external weights.
    content = """presets:
  tiny:
    vocab_size: 64
    hidden_size: 32
    intermediate_size: 64
    num_layers: 2
    num_heads: 4
    num_kv_heads: 2
    max_seq_len: 8
    window_size: 4
    attention_every: 2
    rope_percent: 0.5
    qk_norm: true
    attention_output_gate: true
    tie_word_embeddings: true
"""
    path.write_text(content, encoding="utf-8")


def _batches(torch, rank: int, *, all_empty: bool = False):
    """Two deterministic direct-input microbatches; no dataset is opened."""
    seq = 8
    result = []
    counts = ((0, 0) if all_empty else ((3, 1) if rank == 0 else (2, 0)))
    eos_positions = {(0, 0): 1, (1, 0): 2}
    for micro in range(2):
        base = 3 + rank * 11 + micro * 7
        inputs = torch.tensor([[(base + j) % 63 + 1 for j in range(seq)]], dtype=torch.long)
        labels = torch.full((1, seq), -100, dtype=torch.long)
        n = counts[micro]
        for j in range(n):
            labels[0, j + 1] = (base + j + 1) % 63 + 1
        if not all_empty and (rank, micro) in eos_positions:
            labels[0, eos_positions[(rank, micro)]] = 0  # EOS ID 0 is a supervised label.
        segment_ids = torch.zeros((1, seq), dtype=torch.long)
        position_ids = torch.arange(seq, dtype=torch.long).unsqueeze(0)
        result.append(({
            "input": inputs,
            "segment_ids": segment_ids,
            "position_ids": position_ids,
        }, labels))
    return result


def _optimizer_and_scheduler(torch, model, *, lr_module, optim_module):
    cfg = optim_module.adamw_config({
        "lr": 1.0e-4,
        "adam_betas": (0.9, 0.95),
        "adam_eps": 1.0e-8,
        "weight_decay": 0.01,
    })
    # The only implementation substitution is TorchTitan's supported CPU
    # for-loop AdamW implementation; all param patterns and AdamW kwargs above
    # are the real SFT GuardedOptimizers contract.
    cfg.implementation = "for-loop"
    optimizer = cfg.build(model_parts=[model])
    scheduler_cfg = lr_module.Config(
        warmup_steps=2, total_steps=4, min_lr_factor=0.2, decay_type="cosine"
    )
    scheduler = scheduler_cfg.build(optimizers=optimizer, training_steps=4)
    return optimizer, scheduler, cfg


def _group_lrs(container):
    return [[float(group["lr"]) for group in optimizer.param_groups]
            for optimizer in container.optimizers]


def _make_control(torch, dist, args, rank, world, *, initial_seed, all_empty=False):
    from torch.distributed.device_mesh import init_device_mesh
    from torchtitan.components.metrics import MetricsProcessor
    from torchtitan.config.configs import ParallelismConfig, TrainingConfig
    from torchtitan.distributed import ParallelDims, utils as dist_utils
    from torchtitan.trainer import Trainer
    from yuformer_ext.optim import adamw_config
    from yuformer_sft_ext.model import SFTTitanModel
    from yuformer_sft_ext.runtime import SFTTrainer
    from yuformer_sft_ext.lr import SFTLRSchedulersContainer
    from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss

    torch.manual_seed(initial_seed)
    model_config_path = args.out / f"tiny_model.rank{rank}.empty{int(all_empty)}.yaml"
    _tiny_model_yaml(model_config_path)
    model = SFTTitanModel.Config(
        preset="tiny", config_path=str(model_config_path), packed_backend="sdpa"
    ).build()
    if sum(parameter.numel() for parameter in model.parameters()) > 5_000_000:
        raise RuntimeError("canary model exceeded the explicit 5M parameter cap")
    model._skip_lm_head = True
    ddp = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=False)
    # Accumulate locally under no_sync; SUM once at the actual TT clip boundary.

    training = TrainingConfig(
        local_batch_size=1, global_batch_size=world * 2, seq_len=8,
        max_norm=0.7, steps=4, disable_cuda_graphs=True,
    )
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=1, data_parallel_shard_degree=world,
        context_parallel_degree=1, tensor_parallel_degree=1,
        pipeline_parallel_degree=1, expert_parallel_degree=1,
        spmd_backend="partial_dtensor",
    )
    config = SFTTrainer.Config(
        sft_identity="synthetic-inherited-train-step-canary-v1",
        training=training, parallelism=parallelism,
    )

    # Use actual ParallelDims and a real CPU DeviceMesh for TT's batch SUM. The
    # non-parallel PP sentinel only prevents optional-mesh lookup from building
    # TT's normal device_type mesh; no PP operation is exercised.
    parallel_dims = ParallelDims.from_config(parallelism, world)
    batch_mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("batch",))
    parallel_dims._single_axis_meshes = {"batch": batch_mesh, "pp": _SizeOneAxis()}
    parallel_dims._global_meshes = {}

    optimizer, scheduler, optimizer_config = _optimizer_and_scheduler(
        torch, ddp, lr_module=SFTLRSchedulersContainer, optim_module=SimpleNamespace(adamw_config=adamw_config)
    )
    loss_fn = ChunkedLossWrapper.Config(
        num_chunks=2,
        loss_fn=CrossEntropyLoss.Config(global_vocab_size=64),
    ).build()
    loss_fn.set_lm_head(ddp.module.core.lm_head)

    # Use the real MetricsProcessor.should_log method with a minimal config so
    # Trainer.train_step takes its ordinary non-logging branch (step=2, freq=3).
    metrics = object.__new__(MetricsProcessor)
    metrics.config = SimpleNamespace(log_freq=3)

    control = object.__new__(SFTTrainer)
    control.config = config
    control.device = torch.device("cpu")
    control.parallel_dims = parallel_dims
    control.model_config = None
    control.model_parts = [ddp]
    control.loss_fn = loss_fn
    control.optimizers = optimizer
    control.lr_schedulers = scheduler
    control.metrics_processor = metrics
    control.checkpointer = _NoOpUnusedCheckpointer()
    control.train_context = dist_utils.get_spmd_context()
    control.fwd_bwd_fn = control._forward_backward_body
    control.gradient_accumulation_steps = 2
    control.num_pipeline_parallel_microbatches = 1
    control.ntokens_seen = 0
    control._assistant_targets = 0
    control.step = 2
    control._canary_all_empty = all_empty

    # Transparent observers delegate to actual TT methods. No step/loss/optimizer
    # implementation is replaced; these collect denominator, objective, and the
    # exact preclip gradients at TT's actual clip call boundary.
    observed = {"denominators": [], "local_losses": [], "preclip": None}
    actual_body = control._forward_backward_body

    def observe_body(inputs, labels, global_valid_tokens, extra_kwargs):
        observed["denominators"].append(int(global_valid_tokens))
        with ddp.no_sync():
            loss = actual_body(inputs, labels, global_valid_tokens, extra_kwargs)
        observed["local_losses"].append(float(loss.detach()))
        return loss

    control.fwd_bwd_fn = observe_body
    return control, optimizer_config, observed, all_empty


def _watch_actual_clip(torch, dist_utils, observer, parameters, max_norm, **kwargs):
    parameter_list = list(parameters)
    if observer["enabled"]:
        # Explicit CPU reference communication, matching the existing qualified
        # harness. This is not the production FSDP collective implementation.
        for parameter in parameter_list:
            if parameter.grad is not None:
                torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
        observer["preclip"] = {
            name.removeprefix("module."): parameter.grad.detach().clone()
            for name, parameter in observer["model"].named_parameters()
            if parameter.grad is not None
        }
    return observer["real_clip"](parameter_list, max_norm, **kwargs)


def _run_nonempty(torch, dist, dist_utils, args, rank, world):
    from torchtitan.trainer import Trainer
    from yuformer_ext.optim import adamw_config

    trainer, optimizer_config, observed, _ = _make_control(
        torch, dist, args, rank, world, initial_seed=20261209
    )
    batches = _batches(torch, rank)
    gathered = [None] * world
    dist.all_gather_object(gathered, batches)
    reference = copy.deepcopy(trainer.model_parts[0].module)
    reference._skip_lm_head = False
    ref_optimizer_cfg = copy.deepcopy(optimizer_config)
    ref_optimizer_cfg.implementation = "for-loop"
    ref_optimizer = ref_optimizer_cfg.build(model_parts=[reference])
    from yuformer_sft_ext.lr import SFTLRSchedulersContainer
    ref_scheduler = SFTLRSchedulersContainer.Config(
        warmup_steps=2, total_steps=4, min_lr_factor=0.2, decay_type="cosine"
    ).build(optimizers=ref_optimizer, training_steps=4)
    initial_train_lrs = _group_lrs(trainer.optimizers)
    initial_ref_lrs = _group_lrs(ref_optimizer)
    if initial_train_lrs != initial_ref_lrs:
        raise RuntimeError("reference did not start at the same actual-use LR")

    from torchtitan.distributed import utils as titan_dist_utils
    watcher = {"enabled": True, "preclip": None, "model": trainer.model_parts[0],
               "real_clip": titan_dist_utils.clip_grad_norm_}
    watcher["clip_calls"] = 0
    original_clip = titan_dist_utils.clip_grad_norm_
    def wrapped_clip(parameters, max_norm, **kwargs):
        watcher["clip_calls"] += 1
        return _watch_actual_clip(torch, titan_dist_utils, watcher, parameters, max_norm, **kwargs)
    titan_dist_utils.clip_grad_norm_ = wrapped_clip
    try:
        trainer.train_step(iter(batches))  # actual inherited TorchTitan method
    finally:
        titan_dist_utils.clip_grad_norm_ = original_clip
    if watcher["preclip"] is None:
        raise RuntimeError("actual TT clip boundary did not expose the train gradients")

    # Serial reference: same complete global batches, actual YuFormer SFT model,
    # actual summed CE, actual SFT AdamW and scheduler, and the actual TT clipper.
    serial_batches = [rank_batches[micro] for rank_batches in gathered for micro in range(2)]
    serial_inputs = torch.cat([batch[0]["input"] for batch in serial_batches], dim=0)
    serial_segments = torch.cat([batch[0]["segment_ids"] for batch in serial_batches], dim=0)
    serial_positions = torch.cat([batch[0]["position_ids"] for batch in serial_batches], dim=0)
    serial_labels = torch.cat([batch[1] for batch in serial_batches], dim=0)
    global_targets = int((serial_labels != -100).sum())
    if global_targets <= 0:
        raise RuntimeError("nonempty fixture unexpectedly has no global targets")
    if not bool(((serial_labels == 0) & (serial_labels != -100)).any()):
        raise RuntimeError("fixture lost supervised EOS ID 0")
    reference_logits = reference(serial_inputs, segment_ids=serial_segments, position_ids=serial_positions)
    serial_nll = torch.nn.functional.cross_entropy(
        reference_logits.flatten(0, 1), serial_labels.flatten(),
        ignore_index=-100, reduction="sum",
    )
    serial_loss = serial_nll / global_targets
    serial_loss.backward()
    reference_preclip = {
        name: parameter.grad.detach().clone()
        for name, parameter in reference.named_parameters() if parameter.grad is not None
    }
    if set(reference_preclip) != set(watcher["preclip"]):
        raise RuntimeError("train/reference preclip parameter sets differ")
    gradient_delta = max(float((watcher["preclip"][name] - reference_preclip[name]).abs().max())
                         for name in reference_preclip)
    gradient_rtol, gradient_atol = 5e-4, 3e-6
    bad = [name for name in reference_preclip
           if not torch.allclose(watcher["preclip"][name], reference_preclip[name],
                                 rtol=gradient_rtol, atol=gradient_atol)]
    if bad:
        raise RuntimeError("actual Trainer.train_step preclip grads differ from serial CE: " + ",".join(bad[:8]))
    watcher["real_clip"](reference.parameters(), trainer.config.training.max_norm,
                          error_if_nonfinite=True, foreach=True)
    ref_optimizer.step()
    ref_scheduler.step()
    parameter_delta = max(float((a - b).abs().max()) for a, b in
                          zip(trainer.model_parts[0].module.parameters(), reference.parameters(), strict=True))
    if parameter_delta > 1e-6:
        raise RuntimeError("actual inherited train_step update differs from serial optimizer update")
    if (trainer.lr_schedulers.state_dict()["last_epoch"] != 1
            or ref_scheduler.state_dict()["last_epoch"] != 1):
        raise RuntimeError("actual Trainer and serial-reference scheduler did not each advance once")
    if watcher['clip_calls'] != 1:
        raise RuntimeError('actual inherited step did not clip exactly once')
    if observed['denominators'] != [global_targets, global_targets]:
        raise RuntimeError('actual inherited TT denominator differs from global targets')
    adam_steps = [int(state['step']) for optimizer in trainer.optimizers.optimizers
                  for state in optimizer.state.values() if 'step' in state]
    if not adam_steps or set(adam_steps) != {1}:
        raise RuntimeError('actual optimizer state did not advance exactly once')
    local_target_counts = [int((labels != -100).sum()) for _, labels in batches]
    if trainer._assistant_targets != sum(local_target_counts) or trainer.ntokens_seen != 16:
        raise RuntimeError('actual inherited input/assistant accounting differs from labels')
    eos_counts = [int(((labels == 0) & (labels != -100)).sum()) for _, labels in batches]
    ignored_counts = [int((labels == -100).sum()) for _, labels in batches]
    rank_receipts = [None] * world
    local_receipt = {
        "rank": rank,
        "clip_calls": watcher["clip_calls"],
        "adam_step_values": sorted(set(adam_steps)),
        "local_target_counts": local_target_counts,
        "local_eos_target_counts": eos_counts,
        "local_ignored_positions": ignored_counts,
        "global_target_count": global_targets,
        "actual_tt_denominators_per_microbatch": observed["denominators"],
        "actual_tt_local_loss_sum": sum(observed["local_losses"]),
        "serial_global_loss": float(serial_loss.detach()),
        "train_vs_serial_preclip_max_abs_delta": gradient_delta,
        "postupdate_max_abs_parameter_delta": parameter_delta,
        "first_actual_update_lr_groups": initial_train_lrs,
        "scheduler_counter_after_update": trainer.lr_schedulers.state_dict()["last_epoch"],
        "scheduler_counter_reference_after_update": ref_scheduler.state_dict()["last_epoch"],
        "trainer_step_unchanged_by_train_step": trainer.step == 2,
        "assistant_target_accounting": trainer._assistant_targets,
        "global_input_positions_local": trainer.ntokens_seen,
        "gradient_rtol": gradient_rtol,
        "gradient_atol": gradient_atol,
    }
    dist.all_gather_object(rank_receipts, local_receipt)
    total_wrapper_loss = sum(item["actual_tt_local_loss_sum"] for item in rank_receipts)
    if abs(total_wrapper_loss - float(serial_loss.detach())) > 1e-5:
        raise RuntimeError("actual TT local losses do not sum to serial global CE")
    return rank_receipts


def _run_empty(torch, dist, args, rank, world):
    trainer, _, observed, _ = _make_control(
        torch, dist, args, rank, world, initial_seed=707, all_empty=True
    )
    batches = _batches(torch, rank, all_empty=True)
    before_parameters = [p.detach().clone() for p in trainer.model_parts[0].parameters()]
    before_scheduler = trainer.lr_schedulers.state_dict()
    caught = None
    try:
        trainer.train_step(iter(batches))
    except RuntimeError as exc:
        caught = str(exc)
    after_parameters = list(trainer.model_parts[0].parameters())
    unchanged = all(torch.equal(before, after.detach()) for before, after in
                    zip(before_parameters, after_parameters, strict=True))
    scheduler_unchanged = trainer.lr_schedulers.state_dict() == before_scheduler
    empty_observation = {'observed_global_denominators': observed['denominators'],
        'exception': caught, 'parameters_unchanged': unchanged, 'scheduler_unchanged': scheduler_unchanged,
        'scheduler_before': before_scheduler, 'scheduler_after': trainer.lr_schedulers.state_dict()}
    (args.out / f'all_empty_observation.rank{rank}.json').write_text(json.dumps(empty_observation, sort_keys=True, indent=2)+'\n')
    if (observed['denominators'] != [] or caught is None
            or 'positive global assistant targets' not in caught
            or not unchanged or not scheduler_unchanged):
        raise RuntimeError("all-empty actual TT update was not refused without changing params/LR")
    return {
        "observed_global_denominators": observed["denominators"],
        "exception": caught,
        "parameters_unchanged": unchanged,
        "scheduler_unchanged": scheduler_unchanged,
        "scope": "Observed actual installed TT/SFT step plus actual GuardedOptimizers; the SFT adapter now adds a pre-loss global-target guard before the inherited TT body; Trainer constructor/FSDP2 remain unqualified.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist
    from torchtitan.distributed import utils as titan_dist_utils
    from torchtitan.trainer import Trainer
    from yuformer_sft_ext.runtime import SFTTrainer

    torch.set_num_threads(1)
    if not torch.distributed.is_available() or torch.cuda.is_initialized():
        raise RuntimeError("canary requires available distributed and no initialized CUDA")
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        if rank == 0:
            if args.out.exists():
                raise ValueError("canary output path must be new")
            args.out.mkdir(parents=True)
        dist.barrier()
        if not args.out.is_dir():
            raise RuntimeError("rank zero did not publish the fresh output directory")
        if world != 2:
            raise ValueError("inherited-step canary requires exactly two ranks")
        titan_dist_utils.set_spmd_backend("partial_dtensor")
        nonempty = _run_nonempty(torch, dist, titan_dist_utils, args, rank, world)
        empty = _run_empty(torch, dist, args, rank, world)
        dist.barrier()
        if rank == 0:
            receipt = {
                "status": "PASS_INHERITED_TORCHTITAN_TRAIN_STEP_CPU_CANARY_NOT_CONSTRUCTOR_OR_FSDP_QUALIFICATION",
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "installed_torchtitan_trainer_source": "/opt/torchtitan-v0.3.0/torchtitan/trainer.py",
                "inherited_method": Trainer.train_step.__qualname__,
                "repository_sft_subclass": SFTTrainer.__qualname__,
                "script_sha256": _sha(Path(__file__).resolve()),
                "repo_source_pins": {
                    str(path.relative_to(ROOT)): _sha(path) for path in [
                        ROOT / "sft/backends/torchtitan/yuformer_sft_ext/runtime.py",
                        ROOT / "sft/backends/torchtitan/yuformer_sft_ext/model.py",
                        ROOT / "sft/backends/torchtitan/yuformer_sft_ext/lr.py",
                        ROOT / "pretrain/backends/torchtitan/yuformer_ext/optim.py",
                    ]
                },
                "installed_torchtitan_source_pins": {
                    path: _sha(Path(path)) for path in [
                        "/opt/torchtitan-v0.3.0/torchtitan/trainer.py",
                        "/opt/torchtitan-v0.3.0/torchtitan/components/loss.py",
                        "/opt/torchtitan-v0.3.0/torchtitan/components/optimizer/optimizer.py",
                        "/opt/torchtitan-v0.3.0/torchtitan/components/optimizer/lr_scheduler.py",
                    ]
                },
                "nonempty_two_rank_receipts": nonempty,
                "all_empty_observation": empty,
                "scope": "Actual inherited Trainer.train_step, real SFTTitanModel tiny random parameters, real TT ChunkedLossWrapper/CrossEntropyLoss, real GuardedOptimizers and SFT scheduler, actual TT token-count reduction/clip/body, DDP no_sync plus one explicit gradient SUM at the real TT clip boundary. Manually injected attributes and test-only checkpointer; no Trainer.__init__, config.build, production loader/release/checkpoint, FSDP2, NCCL, GPU, or external weights.",
                "optimizer_cpu_implementation": "TorchTitan supported for-loop AdamW implementation with the exact SFT parameter-group patterns and kwargs.",
                "ddp_gradient_reduction": "DDP no_sync across each actual forward/backward; explicit per-parameter SUM once before delegating to actual TT clip. Models the gradient-divide-factor-1 arithmetic, does not qualify FSDP collectives or per-microbatch DDP sync.",
            }
            (args.out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
            print(json.dumps({"status": receipt["status"], "script_sha256": receipt["script_sha256"]}, sort_keys=True), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Eight-rank small-tensor DTensor digest diagnostic; no model or checkpoint IO."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat


WORLD = 8
MESH_SHAPE = (2, 4)


def parameter_contract():
    """Pure contract used by tests; contains no tensor/model/assets."""
    return {
        "schema": "streaming-actor-digest-gpu8-parameter-contract-v1",
        "world_size": WORLD,
        "mesh_shape": list(MESH_SHAPE),
        "cases": [
            {"name": "fp32_uneven_rows", "dtype": "torch.float32", "shape": [5, 3],
             "placements": ["Replicate()", "Shard(dim=0)"]},
            {"name": "bf16_uneven_columns", "dtype": "torch.bfloat16", "shape": [3, 5],
             "placements": ["Replicate()", "Shard(dim=1)"]},
            {"name": "fp32_scalar", "dtype": "torch.float32", "shape": [],
             "placements": ["Replicate()", "Replicate()"]},
        ],
        "logical_bytes_upper_bound": 256,
        "digest_chunk_bytes": 16 << 20,
        "optimizer_steps": 0,
        "checkpoint_io": False,
        "formal_release": False,
    }


def _vote_all_true(dist, torch, device, local_ok: bool, label: str, detail: str = ""):
    packet = {"ok": bool(local_ok), "detail": detail if not local_ok else ""}
    gathered = [None] * WORLD
    dist.all_gather_object(gathered, packet)
    bad = [f"rank{rank}:{item['detail']}" for rank, item in enumerate(gathered)
           if not item["ok"]]
    if bad:
        raise RuntimeError(label + ": " + ";".join(bad))


def _digest_with_consensus(dist, digest_fn, state, label):
    digest = None
    error = None
    try:
        digest = digest_fn(state)
    except Exception as exc:
        error = f"{type(exc).__name__}:{exc}"
    gathered = [None] * WORLD
    dist.all_gather_object(gathered, {"digest": digest, "error": error})
    errors = [f"rank{rank}:{row['error']}" for rank, row in enumerate(gathered)
              if row["error"] is not None]
    digests = [row["digest"] for row in gathered]
    if errors:
        raise RuntimeError(label + " failed: " + ";".join(errors))
    if len(set(digests)) != 1 or digest is None:
        raise RuntimeError(label + " digest differs across ranks")
    return digest


def _expect_collective_rejection(dist, fn, *, expected, device, torch, label):
    error = None
    try:
        fn()
    except Exception as exc:
        error = f"{type(exc).__name__}:{exc}"
    ok = error is not None and expected in error
    packet = {"ok": ok, "error": error}
    gathered = [None] * WORLD
    dist.all_gather_object(gathered, packet)
    if any(not row["ok"] for row in gathered):
        raise RuntimeError(label + " did not reject on every rank: " + repr(gathered))


def _write_rank_result(out: Path, result: dict, rank: int) -> None:
    payload = (json.dumps(result, sort_keys=True, separators=(",", ":"),
                           allow_nan=False) + "\n").encode("utf-8")
    if len(payload) > 4096:
        raise ValueError("rank result exceeds 4 KiB")
    path = out / f"rank-{rank}.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                 getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def run(output_dir: Path) -> None:
    out = Path(output_dir)
    if (not out.is_absolute() or os.path.normpath(str(out)) != str(out)
            or out.is_symlink() or out.exists()):
        raise ValueError("Root must provide a fresh absolute output directory")

    # Parent ticket validation and output binding precede CUDA selection/NCCL.
    from yuformer_posttrain_control.runtime_context import require_node_context
    context = require_node_context({"out_dir": str(out)})
    context.assert_current()

    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, distribute_tensor
    from torch.distributed.tensor.placement_types import Replicate, Shard
    from yuformer_rl.schema4_sampler_worker import _prefixed_weight_digest
    from yuformer_rl_ext.actor_weight_digest import streaming_actor_weight_digest

    initialized_here = False
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != WORLD:
            raise RuntimeError("probe requires exactly 8 Root-selected visible CUDA devices")
        local_rank_raw = os.environ.get("LOCAL_RANK")
        if local_rank_raw is None or not local_rank_raw.isdigit():
            raise ValueError("torchrun LOCAL_RANK is missing or malformed")
        local_rank = int(local_rank_raw)
        if not 0 <= local_rank < WORLD:
            raise ValueError("LOCAL_RANK is outside the fixed 8-rank contract")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        if dist.is_initialized():
            raise RuntimeError("worker inherited an initialized process group")
        dist.init_process_group(backend="nccl", init_method="env://")
        initialized_here = True
        rank, world = dist.get_rank(), dist.get_world_size()
        if (world != WORLD or rank != local_rank
                or int(os.environ.get("WORLD_SIZE", "-1")) != WORLD
                or int(os.environ.get("RANK", "-1")) != rank):
            raise ValueError("torchrun rank environment differs from initialized NCCL group")
        context.assert_current()

        # Explicit 2x4 HSDP mesh. All ranks construct the identical global-rank
        # layout after local device and NCCL initialization.
        mesh_tensor = torch.arange(WORLD, dtype=torch.int64).reshape(MESH_SHAPE)
        mesh = DeviceMesh("cuda", mesh_tensor, mesh_dim_names=("replicate", "shard"))
        fp32_plain = torch.arange(15, dtype=torch.float32, device=device).reshape(5, 3)
        bf16_plain = (torch.arange(15, dtype=torch.float32, device=device)
                      .to(torch.bfloat16).reshape(3, 5))
        scalar_plain = torch.tensor(3.25, dtype=torch.float32, device=device)
        fp32_dt = distribute_tensor(fp32_plain.clone(), mesh,
                                    [Replicate(), Shard(0)])
        bf16_dt = distribute_tensor(bf16_plain.clone(), mesh,
                                    [Replicate(), Shard(1)])
        scalar_dt = distribute_tensor(scalar_plain.clone(), mesh,
                                      [Replicate(), Replicate()])
        state = {"core.fp32_uneven_rows": fp32_dt,
                 "core.bf16_uneven_columns": bf16_dt,
                 "core.fp32_scalar": scalar_dt}
        reference_state = {"core.fp32_uneven_rows": fp32_plain,
                           "core.bf16_uneven_columns": bf16_plain,
                           "core.fp32_scalar": scalar_plain}
        context.assert_current()
        candidate_digest = _digest_with_consensus(
            dist, lambda value: streaming_actor_weight_digest(
                value, process_group=None), state, "baseline DTensor digest")
        reference = None
        reference_error = ""
        try:
            reference = _prefixed_weight_digest(reference_state)
        except Exception as exc:
            reference_error = f"{type(exc).__name__}:{exc}"
        _vote_all_true(dist, torch, device,
                       not reference_error and candidate_digest == reference,
                       "worker-reference byte equality",
                       reference_error or "candidate digest differs from _prefixed_weight_digest")
        context.assert_current()

        # Mutate only rank 0's actual local shard. All ranks enter the same
        # full_tensor/hash branch; the four shard ranks in replica 0 gather that
        # changed shard, while replica 1 retains the original bytes. Global
        # digest consensus must reject the split replicas on every rank.
        local_changed = False
        mutation_error = ""
        if rank == 0:
            try:
                local = fp32_dt.to_local()
                if local.numel() > 0:
                    with torch.no_grad():
                        local[tuple(0 for _ in range(local.ndim))].add_(1.0)
                    local_changed = True
            except Exception as exc:
                mutation_error = f"{type(exc).__name__}:{exc}"
        _vote_all_true(dist, torch, device,
                       rank != 0 or (local_changed and not mutation_error),
                       "local shard mutation setup", mutation_error)
        context.assert_current()
        _expect_collective_rejection(
            dist, lambda: streaming_actor_weight_digest(state),
            expected="logical actor tensor bytes differ across ranks",
            device=device, torch=torch, label="replica-divergence negative")
        context.assert_current()

        # Rank 0 supplies an ordinary Tensor while the other ranks supply the
        # same DTensor. Metadata agreement must reject before any full_tensor.
        mismatch_state = {"core.fp32_uneven_rows":
            fp32_plain.clone() if rank == 0 else fp32_dt}
        original_full_tensor = DTensor.full_tensor
        full_tensor_calls = {"count": 0}
        def tracked_full_tensor(self, *args, **kwargs):
            full_tensor_calls["count"] += 1
            return original_full_tensor(self, *args, **kwargs)
        DTensor.full_tensor = tracked_full_tensor
        try:
            _expect_collective_rejection(
                dist, lambda: streaming_actor_weight_digest(mismatch_state),
                expected="names/shapes/dtypes/layouts differ across ranks",
                device=device, torch=torch, label="Tensor-vs-DTensor metadata negative")
        finally:
            DTensor.full_tensor = original_full_tensor
        call_count = torch.tensor(full_tensor_calls["count"], dtype=torch.int64, device=device)
        dist.all_reduce(call_count, op=dist.ReduceOp.SUM)
        if int(call_count.item()) != 0:
            raise RuntimeError("metadata mismatch reached full_tensor before preflight rejection")
        context.assert_current()

        result = {
            "schema": "streaming-actor-digest-gpu8-probe-result-v1",
            "status": "PASS_SYNTHETIC_DIGEST_ONLY",
            "rank": rank,
            "world_size": world,
            "mesh_shape": list(MESH_SHAPE),
            "placements_checked": ["Replicate()+Shard(dim=0)",
                                    "Replicate()+Shard(dim=1)",
                                    "Replicate()+Replicate()"],
            "digest_sha256": candidate_digest,
            "max_error": 0.0,
            "digest_identical": True,
            "negative_count": 2,
            "negative_cases": ["replica_divergence_detected_all_ranks",
                               "tensor_dtensor_metadata_rejected_before_gather"],
            "full_tensor_calls_after_metadata_negative": 0,
            "optimizer_steps": 0,
            "checkpoint_io": False,
            "actual_model_or_asset_io": False,
            "formal_release": False,
        }
        context.assert_current()
        if rank == 0:
            out.mkdir(mode=0o700, parents=False, exist_ok=False)
        dist.barrier()
        context.assert_current()
        _write_rank_result(out, result, rank)
        dist.barrier()
        context.assert_current()
    finally:
        try:
            context.assert_current()
        finally:
            if initialized_here and dist.is_initialized():
                dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()

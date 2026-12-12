"""Two-rank Gloo regression for SFT all-padding local loss metrics.

NOT_RUN. Synthetic CPU tensors only. This test calls the real TorchTitan
Trainer.train_step, SFTTrainer.forward_backward_step hook, DDP, SUM/MAX
collectives, CE, AdamW, and TorchTitan clip_grad_norm_. It uses object.__new__
only to construct the method-level Trainer shell; it is not full constructor,
YuFormer, GPU, FSDP, NCCL, or production data coverage.
"""

import hashlib
from datetime import timedelta
from multiprocessing import get_context
from queue import Empty
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

import torchtitan.trainer as tt
from torchtitan.trainer import Trainer
from yuformer_sft_ext.runtime import SFTTrainer


WORLD_SIZE = 2
PROCESS_DEADLINE_SECONDS = 55.0
PROCESS_GROUP_TIMEOUT_SECONDS = 45
IGNORE_INDEX = -100
SEED = 20261212
FEATURES = (
    torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32),
    torch.tensor([[[0.5, 0.5], [1.0, -1.0]]], dtype=torch.float32),
)
RANK1_LABELS = (
    torch.tensor([[0, 2]], dtype=torch.long),
    torch.tensor([[1, 0]], dtype=torch.long),
)


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(2, 3, bias=True)

    def forward(self, inputs):
        return self.projection(inputs)


class _WorldGradientScale(torch.autograd.Function):
    """Preserve local mean CE value while multiplying its backward by world."""

    @staticmethod
    def forward(ctx, value, factor):
        ctx.factor = factor
        return value

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.factor, None


class TinySFTLoss:
    def __init__(self, world_size):
        self.world_size = world_size

    def __call__(self, logits, labels, global_valid_tokens, **kwargs):
        del kwargs
        local_ce_sum = F.cross_entropy(
            logits.flatten(0, 1), labels.flatten(),
            ignore_index=IGNORE_INDEX, reduction="sum",
        )
        tt_value = local_ce_sum / global_valid_tokens
        # DDP averages gradients across ranks. Scale backward by world size so
        # the averaged gradient equals global CE sum / global target count.
        return _WorldGradientScale.apply(tt_value, self.world_size), {}


class _BatchMesh:
    def __init__(self, mesh):
        self.mesh = mesh
        self.dp_enabled = True
        self.dp_cp_enabled = True
        self.pp_enabled = False
        self.cp_enabled = False
        self.ep_enabled = False

    def get_mesh(self, name):
        if name != "batch":
            raise AssertionError("unexpected mesh request: " + name)
        return self.mesh

    def get_optional_mesh(self, name):
        if name == "loss":
            return self.mesh
        if name == "pp":
            return None
        raise AssertionError("unexpected optional mesh request: " + name)


class _Metrics:
    def __init__(self):
        self.logged = None

    def should_log(self, step):
        return True

    def log(self, *args, **kwargs):
        self.logged = (args, kwargs)


class _Scheduler:
    def get_metrics(self):
        return {}

    def step(self):
        pass


class _Checkpointer:
    def maybe_wait_for_staging(self):
        pass


def _labels_for_rank(rank):
    if rank == 0:
        return tuple(torch.full_like(labels, IGNORE_INDEX) for labels in RANK1_LABELS)
    return tuple(labels.clone() for labels in RANK1_LABELS)


def _reference_update(initial_state):
    model = TinyClassifier()
    model.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.03)
    optimizer.zero_grad(set_to_none=True)
    total_targets = sum(int((labels != IGNORE_INDEX).sum()) for labels in RANK1_LABELS)
    with torch.no_grad():
        initial_logits = [model(features) for features in FEATURES]
        peer_loss_sum = sum(
            F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")
            for logits, labels in zip(initial_logits, RANK1_LABELS)
        )
        peer_mean = float((peer_loss_sum / total_targets).item())
    for features, labels in zip(FEATURES, RANK1_LABELS):
        logits = model(features)
        loss_sum = F.cross_entropy(
            logits.flatten(0, 1), labels.flatten(), reduction="sum"
        )
        (loss_sum / total_targets).backward()
    expected_gradients = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])
    # Use the same unmodified TorchTitan clipping implementation; high max_norm
    # leaves this deterministic tiny-model gradient unclipped.
    tt.dist_utils.clip_grad_norm_(
        list(model.parameters()), 1.0e6, foreach=True, pp_mesh=None, ep_enabled=False
    )
    optimizer.step()
    expected_parameters = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    return peer_mean, expected_parameters, expected_gradients, total_targets


def _rank_worker(rank, rendezvous, result_queue, expected_trainer_path, expected_trainer_sha):
    torch.set_num_threads(1)
    initialized = False
    try:
        imported_trainer = Path(tt.__file__).resolve(strict=True)
        if (str(imported_trainer) != expected_trainer_path
                or hashlib.sha256(imported_trainer.read_bytes()).hexdigest() != expected_trainer_sha):
            raise RuntimeError("spawned rank loaded a different TorchTitan trainer source")
        dist.init_process_group(
            "gloo", init_method="file://" + rendezvous,
            rank=rank, world_size=WORLD_SIZE,
            timeout=timedelta(seconds=PROCESS_GROUP_TIMEOUT_SECONDS),
        )
        initialized = True
        mesh = dist.init_device_mesh("cpu", (WORLD_SIZE,))
        torch.manual_seed(SEED)
        initial_model = TinyClassifier()
        initial_state = {key: value.detach().clone()
                         for key, value in initial_model.state_dict().items()}
        peer_mean, reference_parameters, reference_gradients, total_targets = _reference_update(initial_state)

        torch.manual_seed(SEED)
        model = DistributedDataParallel(TinyClassifier())
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.03)

        trainer = object.__new__(SFTTrainer)
        trainer.step = 1
        trainer.device = torch.device("cpu")
        trainer.model_parts = [model]
        trainer.parallel_dims = _BatchMesh(mesh)
        trainer.gradient_accumulation_steps = 2
        trainer.num_pipeline_parallel_microbatches = 1
        trainer.ntokens_seen = 0
        trainer.config = SimpleNamespace(
            training=SimpleNamespace(disable_cuda_graphs=True, max_norm=1.0e6),
            parallelism=SimpleNamespace(spmd_backend="partial_dtensor"),
        )
        trainer.optimizers = optimizer
        trainer.lr_schedulers = _Scheduler()
        trainer.metrics_processor = _Metrics()
        trainer.checkpointer = _Checkpointer()
        trainer.model_config = None
        trainer.loss_fn = TinySFTLoss(WORLD_SIZE)
        trainer.train_context = lambda: torch.enable_grad()

        def native_fwd_bwd(inputs, labels, global_valid_tokens, extra_kwargs):
            return Trainer._forward_backward_body(
                trainer, inputs, labels, global_valid_tokens, extra_kwargs
            )

        trainer.fwd_bwd_fn = native_fwd_bwd
        original_dist_max = tt.dist_utils.dist_max
        original_clip_grad_norm = tt.dist_utils.clip_grad_norm_
        max_inputs = []
        preclip_gradients = []

        def capture_then_call_real_max(value, mesh_arg=None, extra_pg=None):
            max_inputs.append(value.detach().clone().cpu())
            return original_dist_max(value, mesh_arg, extra_pg)

        def capture_then_call_real_clip(parameters, max_norm, **kwargs):
            parameter_list = list(parameters)
            preclip_gradients.append(torch.cat([
                p.grad.detach().reshape(-1) for p in parameter_list if p.grad is not None
            ]).cpu())
            return original_clip_grad_norm(parameter_list, max_norm, **kwargs)

        tt.dist_utils.dist_max = capture_then_call_real_max
        tt.dist_utils.clip_grad_norm_ = capture_then_call_real_clip
        try:
            labels = _labels_for_rank(rank)
            batches = iter((
                ({"input": FEATURES[0].clone()}, labels[0]),
                ({"input": FEATURES[1].clone()}, labels[1]),
            ))
            # Invoke the real TorchTitan loop. Its virtual call to
            # trainer.forward_backward_step dispatches to the SFT override.
            Trainer.train_step(trainer, batches)
        finally:
            tt.dist_utils.dist_max = original_dist_max
            tt.dist_utils.clip_grad_norm_ = original_clip_grad_norm

        args, kwargs = trainer.metrics_processor.logged
        del kwargs
        actual_parameters = torch.cat([p.detach().reshape(-1) for p in model.module.parameters()])
        result_queue.put({
            "rank": rank,
            "status": "COMPLETED",
            "local_target_count": sum(int((item != IGNORE_INDEX).sum()) for item in labels),
            "global_target_count": total_targets,
            "global_avg_loss": float(args[1]),
            "global_max_loss": float(args[2]),
            "dist_max_call_count": len(max_inputs),
            "dist_max_local_input": float(max_inputs[0].item()) if max_inputs else None,
            "peer_mean_loss": peer_mean,
            "preclip_gradients": preclip_gradients[0].tolist() if preclip_gradients else None,
            "reference_gradients": reference_gradients.tolist(),
            "parameters": actual_parameters.tolist(),
            "reference_parameters": reference_parameters.tolist(),
        })
    except BaseException as exc:
        result_queue.put({"rank": rank, "status": "ERROR",
                          "error_type": type(exc).__name__, "error": str(exc)[:1000]})
    finally:
        if initialized and dist.is_initialized():
            dist.destroy_process_group()


class RealGlooPaddingMetricRegression(unittest.TestCase):
    def test_allpadding_rank_is_neutral_for_real_sum_and_max_and_adamw_update(self):
        context = get_context("spawn")
        result_queue = context.Queue()
        processes = []
        rows = []
        timed_out = False
        with tempfile.TemporaryDirectory(prefix="sft-gloo-padding-") as temp_dir:
            rendezvous = str(Path(temp_dir) / "gloo-init")
            deadline = time.monotonic() + PROCESS_DEADLINE_SECONDS
            try:
                processes = [
                    context.Process(target=_rank_worker, args=(rank, rendezvous, result_queue, str(Path(tt.__file__).resolve(strict=True)), hashlib.sha256(Path(tt.__file__).read_bytes()).hexdigest()))
                    for rank in range(WORLD_SIZE)
                ]
                for process in processes:
                    process.start()

                # Drain queue output before joining; a child may otherwise block
                # in its feeder thread while the parent waits in join().
                while len(rows) < WORLD_SIZE and time.monotonic() < deadline:
                    remaining = deadline - time.monotonic()
                    try:
                        rows.append(result_queue.get(timeout=max(0.001, min(0.5, remaining))))
                    except Empty:
                        if not any(process.is_alive() for process in processes):
                            break

                # Even after all rows arrive, join while the deadline remains.
                # Do not infer success solely from complete queue output.
                for process in processes:
                    process.join(max(0.0, deadline - time.monotonic()))
                alive = [process for process in processes if process.is_alive()]
                if alive:
                    timed_out = True
                    for process in alive:
                        process.terminate()
                    for process in alive:
                        process.join(5.0)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                    if process.pid is not None:
                        process.join(5.0)
                result_queue.close()
                result_queue.join_thread()

        self.assertFalse(timed_out, "Gloo children exceeded the 55-second process deadline")
        self.assertEqual(len(rows), WORLD_SIZE, f"missing rank outcomes: {rows!r}")
        self.assertEqual([process.exitcode for process in processes], [0, 0])
        self.assertTrue(all(row.get("status") == "COMPLETED" for row in rows), rows)
        by_rank = {row["rank"]: row for row in rows}
        self.assertEqual(set(by_rank), {0, 1})

        empty_rank, target_rank = by_rank[0], by_rank[1]
        self.assertEqual(empty_rank["local_target_count"], 0)
        self.assertGreater(target_rank["local_target_count"], 0)
        self.assertGreater(empty_rank["global_target_count"], 0)
        self.assertEqual(empty_rank["global_target_count"], target_rank["global_target_count"])

        # The native TT MAX implementation receives these exact local values;
        # the spy called the original dist_max for the actual Gloo reduction.
        for row in rows:
            self.assertEqual(row["dist_max_call_count"], 1, row)
            self.assertTrue(torch.isfinite(torch.tensor(row["dist_max_local_input"])), row)
            self.assertIsNotNone(row["preclip_gradients"], row)
            torch.testing.assert_close(
                torch.tensor(row["preclip_gradients"]),
                torch.tensor(row["reference_gradients"]),
                rtol=1e-6, atol=1e-7,
            )
        self.assertEqual(empty_rank["dist_max_local_input"], 0.0)
        self.assertAlmostEqual(target_rank["dist_max_local_input"], target_rank["peer_mean_loss"], places=6)

        expected_global_loss = target_rank["peer_mean_loss"]
        for row in rows:
            self.assertAlmostEqual(row["global_avg_loss"], expected_global_loss, places=6)
            self.assertAlmostEqual(row["global_max_loss"], expected_global_loss, places=6)
            torch.testing.assert_close(
                torch.tensor(row["parameters"]),
                torch.tensor(row["reference_parameters"]),
                rtol=1e-6, atol=1e-7,
            )
        torch.testing.assert_close(torch.tensor(empty_rank["parameters"]),
                                   torch.tensor(target_rank["parameters"]),
                                   rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

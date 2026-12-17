"""8-GPU HSDP source-seam oracle; tiny synthetic YuFormer only.

Run only under a Root-issued exclusive eight-GPU node scope, in the locked
TorchTitan/PyTorch environment. This exercises the production YuFormer parallelizer and SFT loss,
with a tiny synthetic core satisfying the parallelizer ABI, and real FSDP2/HSDP collectives. It
does not read a data pack, tokenizer, base checkpoint, or production asset.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)

CANDIDATE = Path(os.environ["YUFORMER_CANDIDATE_ROOT"])
TORCHTITAN = Path(os.environ["YUFORMER_TORCHTITAN_ROOT"])
if not CANDIDATE.is_absolute() or not TORCHTITAN.is_absolute():
    raise RuntimeError("source roots must be absolute pinned paths")
# Explicit roots only; caller must set these to the source pins in PINS.sha256.
sys.path[:0] = [
    str(TORCHTITAN),
    str(CANDIDATE / "sft/backends/torchtitan"),
    str(CANDIDATE / "pretrain/backends/torchtitan"),
]

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from yuformer_ext.parallelize import parallelize_yuformer
from yuformer_sft_ext.runtime import SFTTrainer

WORLD = 8
REPLICAS = 2
SHARDS = 4
VOCAB = 32
SEQ_LEN = 8
CHUNKS = 2
LEARNING_RATE = 0.03
TARGET_COUNTS = {
    0: (1, 0),
    1: (2, 1),
    2: (0, 0),
    3: (0, 0),
    4: (0, 0),
    5: (0, 0),
    6: (0, 0),
    7: (0, 0),
}
GLOBAL_TARGETS = 4


class TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(32, 64)
        self.down = torch.nn.Linear(64, 32)

    def forward(self, hidden):
        return hidden + self.down(torch.tanh(self.up(hidden)))


class TinyCore(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(VOCAB, 32)
        self.layers = torch.nn.ModuleList([TinyBlock(), TinyBlock()])
        self.final_norm = torch.nn.LayerNorm(32)
        self.lm_head = torch.nn.Linear(32, VOCAB, bias=False)


class TinySFTAdapter(torch.nn.Module):
    """Synthetic module satisfying parallelize_yuformer's documented ABI.

    The block math is intentionally tiny. FSDP wrappers, gradient reducer,
    ChunkedLossWrapper and CrossEntropyLoss remain the production callables.
    """

    def __init__(self, device: torch.device):
        super().__init__()
        self.model_config = SimpleNamespace(tie_word_embeddings=False)
        self.core = TinyCore()
        self._skip_lm_head = True
        self.to(device)

    @property
    def lm_head(self):
        return self.core.lm_head

    def forward(self, input_ids, *, segment_ids, position_ids):
        del segment_ids, position_ids
        hidden = self.core.embed_tokens(input_ids)
        for layer in self.core.layers:
            hidden = layer(hidden)
        hidden = self.core.final_norm(hidden)
        return hidden if self._skip_lm_head else self.core.lm_head(hidden)


def _batch(rank: int, group: int, device: torch.device):
    count = TARGET_COUNTS[rank][group]
    tokens = [((rank * 11 + group * 7 + pos) % VOCAB) for pos in range(SEQ_LEN)]
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    labels = torch.full((1, SEQ_LEN), -100, dtype=torch.long, device=device)
    for pos in range(count):
        labels[0, pos] = (tokens[pos] + 3 + rank + group) % VOCAB
    segments = torch.zeros((1, SEQ_LEN), dtype=torch.long, device=device)
    positions = torch.arange(SEQ_LEN, dtype=torch.long, device=device).unsqueeze(0)
    return input_ids, labels, segments, positions


def _loss_wrapper(lm_head):
    wrapper = ChunkedLossWrapper(
        ChunkedLossWrapper.Config(
            num_chunks=CHUNKS,
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=VOCAB),
        )
    )
    wrapper.set_lm_head(lm_head)
    return wrapper


def _tiny_parallel_dims(mesh):
    # A topology adapter only. It supplies the same 2x4 named DeviceMesh shape
    # as SFT's parallel_dims; all parameter wrapping/reduction remains the real
    # production fully_shard/helper path. It performs no collectives itself.
    def get_mesh(names):
        if names != ["dp_replicate", "fsdp"]:
            raise AssertionError(f"unexpected YuFormer DP mesh request: {names!r}")
        return mesh

    return SimpleNamespace(
        tp_enabled=False,
        cp_enabled=False,
        pp_enabled=False,
        dp_replicate_enabled=True,
        get_mesh=get_mesh,
    )


def _parallelize(model, mesh):
    parallelize_yuformer(
        model,
        parallel_dims=_tiny_parallel_dims(mesh),
        training=SimpleNamespace(
            mixed_precision_param="float32",
            mixed_precision_reduce="float32",
            enable_cpu_offload=False,
        ),
        parallelism=SimpleNamespace(
            spmd_backend="partial_dtensor",
            fsdp_reshard_after_forward="always",
        ),
        compile_config=None,
        ac_config=None,
        dump_folder="/tmp/yuformer-sft-global-token-oracle-unused",
    )
    return model


def _assert_global_zero_guard(device):
    zero_labels = torch.full((1, SEQ_LEN), -100, dtype=torch.long, device=device)
    local_zero = (zero_labels != -100).sum(dtype=torch.int64)
    dist.all_reduce(local_zero, op=dist.ReduceOp.SUM)
    if int(local_zero.item()) != 0:
        raise AssertionError("global-zero fixture unexpectedly has targets")

    # Exercise the actual SFT guard branch. The zero count must raise before
    # delegating to Trainer.forward_backward_step, so this minimal receiver
    # intentionally has no model/device/base Trainer state.
    receiver = object.__new__(SFTTrainer)
    receiver._sft_global_target_guard_checked = False
    try:
        SFTTrainer.forward_backward_step(
            receiver,
            input_dict={},
            labels=zero_labels,
            global_valid_tokens=local_zero,
        )
    except RuntimeError as exc:
        if "positive global assistant targets" not in str(exc):
            raise
        if receiver._sft_global_target_guard_checked:
            raise AssertionError("zero-target guard marked the update as admitted")
    else:
        raise AssertionError("SFT accepted a globally empty target update")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("this oracle requires eight CUDA devices")
    if int(os.environ.get("WORLD_SIZE", "0")) != WORLD:
        raise RuntimeError("launch exactly eight ranks with torchrun")
    if (torch.cuda.device_count() < WORLD
            or int(os.environ.get("RANK", "-1")) not in range(WORLD)):
        raise RuntimeError("the dedicated node must expose all eight rank-local GPUs")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device("cuda", local_rank)
    try:
        mesh = DeviceMesh(
            "cuda",
            torch.arange(WORLD).reshape(REPLICAS, SHARDS),
            mesh_dim_names=("dp_replicate", "fsdp"),
        )
        _assert_global_zero_guard(device)

        torch.manual_seed(913)
        torch.cuda.manual_seed_all(913)
        distributed_model = TinySFTAdapter(device)
        distributed_model.train()
        initial_state = {
            key: value.detach().cpu().clone()
            for key, value in distributed_model.state_dict().items()
        }

        oracle_model = None
        if rank == 0:
            oracle_model = TinySFTAdapter(device)
            oracle_model.load_state_dict(initial_state, strict=True)
            oracle_model.train()

        _parallelize(distributed_model, mesh)
        distributed_loss = _loss_wrapper(distributed_model.lm_head)
        distributed_optimizer = torch.optim.SGD(
            distributed_model.parameters(), lr=LEARNING_RATE
        )
        distributed_optimizer.zero_grad(set_to_none=True)

        local_count = sum(
            int((_batch(rank, group, device)[1] != -100).sum().item())
            for group in range(2)
        )
        global_count = torch.tensor(local_count, dtype=torch.int64, device=device)
        dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
        if int(global_count.item()) != GLOBAL_TARGETS:
            raise AssertionError(f"expected denominator 4, got {int(global_count.item())}")

        local_loss_total = torch.zeros((), dtype=torch.float64, device=device)
        for group in range(2):
            ids, labels, segments, positions = _batch(rank, group, device)
            hidden = distributed_model(
                ids, segment_ids=segments, position_ids=positions
            )
            loss, _ = distributed_loss(
                hidden, labels, global_valid_tokens=global_count
            )
            local_loss_total += loss.detach().to(torch.float64)
            loss.backward()

        # The expected value is the real production loss applied once to all
        # valid and ignored labels from every rank and both accumulation groups.
        oracle_loss_value = torch.zeros((), dtype=torch.float64, device=device)
        if rank == 0:
            assert oracle_model is not None
            oracle_loss = _loss_wrapper(oracle_model.lm_head)
            all_batches = [
                _batch(r, group, device)
                for group in range(2)
                for r in range(WORLD)
            ]
            all_ids = torch.cat([item[0] for item in all_batches], dim=0)
            all_labels = torch.cat([item[1] for item in all_batches], dim=0)
            all_segments = torch.cat([item[2] for item in all_batches], dim=0)
            all_positions = torch.cat([item[3] for item in all_batches], dim=0)
            oracle_hidden = oracle_model(
                all_ids, segment_ids=all_segments, position_ids=all_positions
            )
            oracle_loss_value_tensor, _ = oracle_loss(
                oracle_hidden,
                all_labels,
                global_valid_tokens=torch.tensor(
                    GLOBAL_TARGETS, dtype=torch.int64, device=device
                ),
            )
            oracle_loss_value = oracle_loss_value_tensor.detach().to(torch.float64)
            oracle_loss_value_tensor.backward()

        global_loss_total = local_loss_total.clone()
        dist.all_reduce(global_loss_total, op=dist.ReduceOp.SUM)
        oracle_loss_broadcast = oracle_loss_value.clone()
        dist.broadcast(oracle_loss_broadcast, src=0)
        torch.testing.assert_close(
            global_loss_total,
            oracle_loss_broadcast,
            rtol=2e-5,
            atol=2e-6,
        )

        distributed_optimizer.step()
        oracle_state = None
        if rank == 0:
            assert oracle_model is not None
            oracle_optimizer = torch.optim.SGD(
                oracle_model.parameters(), lr=LEARNING_RATE
            )
            oracle_optimizer.step()
            oracle_state = {
                key: value.detach().cpu()
                for key, value in oracle_model.state_dict().items()
            }

        # The state-dict API gathers real HSDP parameters; no local reducer or
        # gradient behavior is substituted by this test.
        gathered = get_model_state_dict(
            distributed_model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        if rank == 0:
            assert oracle_state is not None
            if set(gathered) != set(oracle_state):
                raise AssertionError("gathered HSDP and oracle model keys differ")
            for key in sorted(oracle_state):
                torch.testing.assert_close(
                    gathered[key].cpu(),
                    oracle_state[key],
                    rtol=3e-4,
                    atol=3e-5,
                    msg=lambda msg, key=key: f"global-token oracle mismatch at {key}: {msg}",
                )
        dist.barrier()
        if rank == 0:
            print("tiny HSDP2x4 global-token oracle assertions passed; not full-model qualification")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

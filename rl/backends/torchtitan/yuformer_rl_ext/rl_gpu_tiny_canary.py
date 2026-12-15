"""Explicit one-step synthetic RLActionTrainer diagnostic loader/worker.

It deliberately does not simulate the online rollout journal or DCP/ACK loop.
The result is a Trainer-step diagnostic, never an RL/production qualification.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

from torchtitan.components.dataloader import BaseDataLoader


MAX_PARAMETERS = 11_000_000
MAX_SEQUENCE = 3
LOCAL_BATCH = 2
FIXTURE_SCHEMA = "yuformer-gpu-tiny-single-window-v1"


def _reshard_fsdp_tree_after_diagnostic_forward(root) -> int:
    """Restore optimizer-owned parameters after the no-grad priming forward."""
    from torch.distributed.fsdp import FSDPModule

    # reshard() is deliberately nonrecursive. The root parallelizer retains
    # unsharded parameters after forward, so visit each wrapper while IDLE.
    wrappers = tuple(module for module in root.modules()
                     if isinstance(module, FSDPModule))
    for module in wrappers:
        module.reshard()
    return len(wrappers)


class SyntheticOneStepWindowDataLoader(BaseDataLoader):
    """Typed diagnostic loader with fail-closed DCP construction hooks.

    The explicit ``discover_resume_context`` method lets the real checkpoint
    manager validate and construct with this diagnostic loader. It always
    refuses an actual restore/bootstrap because this one-window fixture has no
    journal. ``checkpoint_save_allowed`` remains false, so it cannot create a
    synthetic-success DCP record or masquerade as a resumable source.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        window_source_identity: str = ""
        dcp_checkpoint_contract_sha256: str = ""
        checkpoint_root: str = ""
        world_size: int = 0
        seq_len: int = MAX_SEQUENCE
        local_batch_size: int = LOCAL_BATCH
        fixture_schema: str = FIXTURE_SCHEMA

        def build(self, *, dp_world_size, dp_rank, seq_len=None, local_batch_size=None, **_kwargs):
            if (self.fixture_schema != FIXTURE_SCHEMA
                    or type(self.world_size) is not int or self.world_size not in (1, 2, 8)
                    or dp_world_size != self.world_size
                    or type(dp_rank) is not int or not 0 <= dp_rank < dp_world_size
                    or (seq_len is not None and seq_len != self.seq_len)
                    or (local_batch_size is not None and local_batch_size != self.local_batch_size)
                    or self.seq_len != MAX_SEQUENCE or self.local_batch_size != LOCAL_BATCH
                    or not self.checkpoint_root
                    or len(self.window_source_identity) != 64
                    or len(self.dcp_checkpoint_contract_sha256) != 64):
                raise ValueError("invalid bounded synthetic diagnostic loader config")
            return SyntheticOneStepWindowDataLoader(
                source_identity=self.window_source_identity,
                dcp_checkpoint_contract_sha256=self.dcp_checkpoint_contract_sha256,
                world_size=dp_world_size, rank=dp_rank,
                seq_len=self.seq_len, local_batch_size=self.local_batch_size,
                checkpoint_root=self.checkpoint_root,
            )

    def __init__(self, *, source_identity: str, world_size: int, rank: int,
                 dcp_checkpoint_contract_sha256: str,
                 seq_len: int, local_batch_size: int, checkpoint_root: str):
        super().__init__()
        if (world_size not in (1, 2, 8) or type(rank) is not int
                or not 0 <= rank < world_size or seq_len != MAX_SEQUENCE
                or local_batch_size != LOCAL_BATCH or len(source_identity) != 64
                or len(dcp_checkpoint_contract_sha256) != 64
                or not isinstance(checkpoint_root, str) or not checkpoint_root):
            raise ValueError("synthetic one-step loader geometry is invalid")
        self.source_identity = source_identity
        self.window_source_identity = source_identity
        self.dcp_checkpoint_contract_sha256 = dcp_checkpoint_contract_sha256
        self.world_size, self.rank = world_size, rank
        self.dp_world_size, self.dp_rank = world_size, rank
        self.checkpoint_root = checkpoint_root
        self.seq_len, self.local_batch_size = seq_len, local_batch_size
        self._window = None
        self._started = False
        self._executed = False
        self._rl_bridge_terminal = False

    def discover_resume_context(self, *, trainer):
        """Reject real Trainer.load() before journal/checkpoint state is touched."""
        raise RuntimeError(
            "synthetic one-step diagnostic has no schema-v4 journal; full Trainer.train is unsupported"
        )

    def checkpoint_save_allowed(self) -> bool:
        """Never permit the real DCP bridge to publish from a journal-less fixture."""
        return False

    def prime(self, trainer, *, model_config_path: str) -> None:
        """Bind target/reference logits to the actual freshly built actor."""
        import torch
        import torch.distributed as dist
        from yuformer_rl.objectives import grouped_advantages
        from yuformer_rl_ext.actor import shifted_actions
        from yuformer_rl_ext.native_distributed_update import ActionMicrobatch
        from yuformer_rl_ext.trainer import ActionUpdateWindow
        from yuformer_rl_ext.rl_gpu_tiny_config import _reward, _verifier
        from yuformer_model.config import ModelConfig

        if (self._window is not None or not dist.is_available() or not dist.is_initialized()
                or dist.get_rank() != self.rank or dist.get_world_size() != self.world_size):
            raise RuntimeError("synthetic loader must be primed exactly once in the trainer's DP process group")
        module = trainer.model_parts[0]
        device = next(module.parameters()).device
        if any(parameter.dtype != torch.float32 for parameter in module.parameters()):
            raise ValueError("tiny GPU diagnostic requires actual float32 model parameters")
        parameter_count = sum(parameter.numel() for parameter in module.parameters())
        if parameter_count > MAX_PARAMETERS:
            raise ValueError("resolved tiny model exceeds the 11M parameter diagnostic cap")
        # IDs are a closed fixture inside the resolved tiny model vocabulary.
        vocab = ModelConfig.from_preset("tiny", Path(model_config_path)).vocab_size
        tokens = torch.tensor([[1, 2, 4, 0], [1, 2, 5, 0]], dtype=torch.int64, device=device)
        if int(tokens.max()) >= vocab:
            raise ValueError("synthetic token ID exceeds the resolved model vocabulary")
        keep = torch.ones_like(tokens, dtype=torch.bool)
        response = torch.zeros_like(keep)
        response[:, 2:] = True
        inputs = shifted_actions(tokens, keep, response)
        with torch.no_grad():
            behavior = module(**inputs).detach()
        _reshard_fsdp_tree_after_diagnostic_forward(module)
        responses = ((4, 0), (5, 0))
        reward_values = [_reward(verification=_verifier(response_ids=row)) for row in responses]
        rewards = torch.tensor(reward_values, dtype=torch.float32, device=device)
        advantages, eligible = grouped_advantages(rewards, group_size=2)
        if not bool(eligible.all()) or int(torch.count_nonzero(advantages)) != 2:
            raise RuntimeError("known synthetic verifier fixture did not produce positive-variance advantages")
        manifest = hashlib.sha256(json.dumps({
            "schema": FIXTURE_SCHEMA,
            "source_identity": self.source_identity,
            "world_size": self.world_size,
            "tokens": tokens.cpu().tolist(),
            "rewards": reward_values,
        }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        dispatch = hashlib.sha256((FIXTURE_SCHEMA + "\0" + self.source_identity
                                   + "\0update-0").encode()).hexdigest()
        microbatch = ActionMicrobatch(
            actor_inputs=inputs,
            behavior_logp=behavior,
            advantages=advantages.to(dtype=behavior.dtype),
            reference_logp=behavior,
        )
        self._window = ActionUpdateWindow(
            source_identity=self.source_identity, update_index=0,
            microbatches=(microbatch,), dispatch_window_id=dispatch,
            dispatch_manifest_sha256=manifest,
        )

    def __iter__(self):
        if self._window is None:
            raise RuntimeError("synthetic loader was not primed")
        return iter((self._window,))

    def state_dict(self) -> Mapping:
        return {"schema": FIXTURE_SCHEMA, "executed": self._executed}

    def load_state_dict(self, state_dict: Mapping) -> None:
        if state_dict != {"schema": FIXTURE_SCHEMA, "executed": False}:
            raise ValueError("one-step diagnostic loader refuses resume state")
        raise ValueError("one-step diagnostic is new-run-only and never resumes")

    def prepare_window_before_step(self, update_index: int):
        if self._window is None or update_index != 0 or self._started or self._executed:
            raise RuntimeError("diagnostic loader permits exactly one fresh update")
        return self._window

    def abort_prepared_window(self, dispatch_window_id: str, *, reason: str) -> None:
        if self._window is None or dispatch_window_id != self._window.dispatch_window_id:
            raise ValueError("diagnostic abort does not match its synthetic window")
        raise RuntimeError("diagnostic window aborted: " + reason)

    def mark_window_step_started(self, dispatch_window_id: str, *, update_index: int) -> None:
        if (self._window is None or dispatch_window_id != self._window.dispatch_window_id
                or update_index != 0 or self._started):
            raise ValueError("diagnostic step-start fence mismatch")
        self._started = True

    def mark_window_step_executed(self, dispatch_window_id: str, *, update_index: int) -> None:
        if (not self._started or self._window is None
                or dispatch_window_id != self._window.dispatch_window_id
                or update_index != 0 or self._executed):
            raise ValueError("diagnostic step-executed fence mismatch")
        self._executed = True


def _sha_parameters(module) -> str:
    import torch
    h = hashlib.sha256()
    for index, parameter in enumerate(module.parameters()):
        value = parameter.detach().contiguous()
        if value.dtype is not torch.float32:
            raise ValueError("tiny diagnostic parameter dtype changed from float32")
        # Tiny diagnostics use replicate_degree=world_size and shard_degree=1.
        # Do not confuse a true local shard with complete model state.
        if hasattr(value, "to_local"):
            local = value.to_local()
            if tuple(local.shape) != tuple(value.shape):
                raise ValueError("tiny diagnostic digest requires full replicated local parameters")
        else:
            local = value
        raw = local.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        h.update(index.to_bytes(4, "big"))
        h.update(raw)
    return h.hexdigest()


def _publish_once(path: Path, value: dict) -> None:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def run_full_trainer_one_update(*, trainer, config, run_root: Path, rank: int,
        world_size: int, launch_id: str, selected_gpu_indices: list[int],
        handoff_identity_sha256: str, model_config_path: str) -> None:
    """Boot the sealed real TT Trainer and perform one real RLActionTrainer update."""
    import torch
    import torch.distributed as dist
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig
    from yuformer_rl_ext.rl_production_launcher import stable_config_sha256

    if (not isinstance(trainer.dataloader, SyntheticOneStepWindowDataLoader)
            or config.training.steps != 1 or world_size not in (1, 2, 8)
            or len(selected_gpu_indices) != world_size
            or len(handoff_identity_sha256) != 64
            or not isinstance(model_config_path, str) or not os.path.isabs(model_config_path)):
        raise ValueError("worker does not match the sealed tiny diagnostic recipe")
    model_cfg = ModelConfig.from_preset("tiny", model_config_path)
    expected = {"hidden_size": 256, "intermediate_size": 512, "num_layers": 4,
                "num_heads": 4, "num_kv_heads": 2, "vocab_size": 32768,
                "max_seq_len": 1024, "eos_token_id": 0, "pad_token_id": 0}
    if any(getattr(model_cfg, key) != value for key, value in expected.items()):
        raise ValueError("resolved ModelConfig is not the source-pinned tiny preset")
    if (not torch.cuda.is_available() or not dist.is_initialized()
            or dist.get_rank() != rank or dist.get_world_size() != world_size):
        raise RuntimeError("GPU diagnostic requires its exact initialized torchrun CUDA process group")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    expected_visible = ",".join(str(i) for i in selected_gpu_indices)
    if (visible != expected_visible or len(selected_gpu_indices) != world_size
            or any(type(i) is not int or not 0 <= i < 8 for i in selected_gpu_indices)
            or len(set(selected_gpu_indices)) != world_size
            or torch.cuda.current_device() != rank):
        raise RuntimeError("worker CUDA visibility/local-rank mapping differs from the H0 GPU roster")
    if any(parameter.device.type != "cuda" for parameter in trainer.model_parts[0].parameters()):
        raise RuntimeError("real Trainer model was not placed on CUDA")
    parameter_count = sum(parameter.numel() for parameter in trainer.model_parts[0].parameters())
    if parameter_count > MAX_PARAMETERS or any(
            parameter.dtype != torch.float32 for parameter in trainer.model_parts[0].parameters()):
        raise RuntimeError("actual tiny model exceeds the parameter or float32 diagnostic contract")
    before = _sha_parameters(trainer.model_parts[0])
    trainer.dataloader.prime(trainer, model_config_path=model_config_path)
    iterator = trainer.batch_generator(trainer.dataloader)
    if not trainer.should_continue_training():
        raise RuntimeError("actual RLActionTrainer rejected the positive synthetic window")
    if trainer.step != 0:
        raise RuntimeError("fresh diagnostic Trainer did not start at step zero")
    trainer.step += 1
    trainer.train_step(iterator)
    trainer.optimizers.validate_rl_clock(trainer.step)
    if (trainer.step != 1 or trainer._rl_action_tokens_seen_global <= 0
            or not trainer.dataloader._executed
            or trainer.lr_schedulers.schedulers[0].last_epoch != 1):
        raise RuntimeError("actual RLActionTrainer update/optimizer/scheduler evidence is incomplete")
    after = _sha_parameters(trainer.model_parts[0])
    if before == after:
        raise RuntimeError("actual positive-LR synthetic RL update did not change model parameters")
    local = {"rank": rank, "step": trainer.step, "before": before, "after": after,
             "actions": trainer._rl_action_tokens_seen_global,
             "device": str(next(trainer.model_parts[0].parameters()).device)}
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local)
    if (any(row["step"] != 1 or row["before"] != before or row["after"] != after for row in gathered)
            or {row["rank"] for row in gathered} != set(range(world_size))):
        raise RuntimeError("trainer step/model update evidence differs across ranks")
    if rank == 0:
        _publish_once(run_root / "gpu-step-diagnostic.json", {
            "schema": "yuformer_gpu_tiny_rl_step_diagnostic_v1",
            "status": "GPU_TINY_RL_TRAINER_STEP_DIAGNOSTIC_COMPLETE_NOT_QUALIFICATION",
            "mode": "synthetic_one_window_no_online_sampler_no_dcp_restore",
            "scope": "fresh_initialization_only",
            "world_size": world_size,
            "selected_gpu_indices": selected_gpu_indices,
            "parameter_count": parameter_count,
            "parameter_dtype": "float32",
            "sequence_length": MAX_SEQUENCE,
            "local_batch_size": LOCAL_BATCH,
            "launch_id": launch_id,
            "training_step": trainer.step,
            "optimizer_clock_step": trainer.step,
            "scheduler_epoch": trainer.lr_schedulers.schedulers[0].last_epoch,
            "global_action_tokens_seen": trainer._rl_action_tokens_seen_global,
            "initial_parameter_sha256": before,
            "updated_parameter_sha256": after,
            "trainer_config_sha256": stable_config_sha256(config),
            "origin_manifest_sha256": config.run_origin_identity_sha256,
            "window_source_identity": config.window_source_identity,
            "context_handoff_identity_sha256": handoff_identity_sha256,
            "rank_evidence": gathered,
            "formal_release": False,
            "online_rollout_dcp_restore_and_context_capability": "OPEN",
        })

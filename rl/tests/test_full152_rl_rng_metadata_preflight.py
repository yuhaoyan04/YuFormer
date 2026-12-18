from unittest.mock import patch
from pathlib import Path
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from test_tiny_actual_grpo_trainstep_dcp import _finish, _make_context
from yuformer_rl.tensor_cached_sampler import model_config_sha256
from yuformer_rl_ext.full152_gpu_sampler import preflight_gpu_sampler_policy_checkpoint_metadata


def test_real_tiny_rl_manager_rng_metadata_is_preflighted_without_loading_payload(tmp_path):
    """Real manager writes step-zero DCP incl. RNG; preflight reads metadata only."""
    assert not torch.cuda.is_available(), "metadata qualification is CPU-only"
    assert not dist.is_initialized()
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}",
                            rank=0, world_size=1)
    active = []
    try:
        run_root = tmp_path / "real-manager-run"
        run_root.mkdir()
        trainer, actor, _worker, _optim, _sched, loader, manager = _make_context(
            run_root, run_intent="new_run")
        active.append((manager, loader))
        assert manager.load() is True
        bridge = loader.journal.dcp_bridge_state()
        assert bridge["state"] == "ACTIVE"
        checkpoint = Path(manager.folder) / ("generation-" + bridge["generation_id"])
        assert checkpoint.is_dir()
        raw_model = actor.core
        with patch.object(dcp, "load", side_effect=AssertionError("payload load forbidden")), \
             patch.object(dcp.FileSystemReader, "read_data", side_effect=AssertionError("payload read forbidden")):
            result = preflight_gpu_sampler_policy_checkpoint_metadata(
                raw_model, checkpoint,
                expected_model_config_sha256=model_config_sha256(raw_model))
        assert result["payload_read"] is False
        assert set(result["rl_rank_rng_metadata_fields"]) == {'rl_rank_rng.identity.window_source_identity', 'rl_rank_rng.identity.topology.data_parallel_replicate_degree', 'rl_rank_rng.identity.topology.world_size', 'rl_rank_rng.schema', 'rl_rank_rng.identity.topology.pipeline_parallel_degree', 'rl_rank_rng.identity.topology.expert_parallel_degree', 'rl_rank_rng.identity.rl_identity', 'rl_rank_rng.identity.topology.tensor_parallel_degree', 'rl_rank_rng.identity.topology.context_parallel_degree', 'rl_rank_rng.rank_states', 'rl_rank_rng.identity.topology.data_parallel_shard_degree'}
        assert result["selected_payload_bytes"] > 0
        assert len(result["before"]) <= 8192
        assert all(not key.startswith("rl_rank_rng.") for key in result["target"])
    finally:
        if active:
            _finish(manager, loader, active)
        if dist.is_initialized():
            dist.destroy_process_group()

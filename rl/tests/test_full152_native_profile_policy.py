from types import SimpleNamespace

import pytest

from yuformer_rl_ext.full152_native_profile import assert_full152_trainer_config


def _config(*, dtype="float32", param="bfloat16", parent_path="/synthetic/sft-parent",
            parent_only=True, replicate=2, shard=4):
    return SimpleNamespace(
        training=SimpleNamespace(steps=2, seq_len=64, local_batch_size=2,
            global_batch_size=16, max_norm=1.0, dtype=dtype,
            mixed_precision_param=param, mixed_precision_reduce="float32"),
        parallelism=SimpleNamespace(data_parallel_replicate_degree=replicate,
            data_parallel_shard_degree=shard, tensor_parallel_degree=1,
            context_parallel_degree=1, pipeline_parallel_degree=1,
            expert_parallel_degree=1, spmd_backend="partial_dtensor"),
        checkpoint=SimpleNamespace(initial_load_path=parent_path,
            initial_load_model_only=parent_only, last_save_model_only=False,
            interval=1, async_mode="disabled"),
        lr_scheduler=SimpleNamespace(total_steps=2),
        action_objective=SimpleNamespace(kl_beta=0.0),
    )


def test_new_run_requires_fp32_master_bf16_compute_and_model_only_parent():
    assert_full152_trainer_config(_config(), run_intent="new_run")


def test_same_run_resume_requires_full_state_restore_without_parent_fallback():
    assert_full152_trainer_config(_config(parent_path=None, parent_only=False),
                                  run_intent="same_run_resume")


def test_same_run_resume_rejects_sft_parent_fallback():
    with pytest.raises(ValueError, match="E_FULL152_PROFILE_POLICY"):
        assert_full152_trainer_config(_config(), run_intent="same_run_resume")


def test_full_profile_rejects_reversed_dtype_or_wrong_hsdp_topology():
    with pytest.raises(ValueError, match="E_FULL152_PROFILE_POLICY"):
        assert_full152_trainer_config(_config(dtype="bfloat16", param="float32"),
                                      run_intent="new_run")
    with pytest.raises(ValueError, match="E_FULL152_PROFILE_POLICY"):
        assert_full152_trainer_config(_config(replicate=8, shard=1),
                                      run_intent="new_run")

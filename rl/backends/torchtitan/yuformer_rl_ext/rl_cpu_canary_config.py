"""Config/source callbacks for the explicitly synthetic CPU integration canary."""
from __future__ import annotations

import inspect
from pathlib import Path


def _prompt_provider(**_kwargs):
    return {"prompt": "tiny synthetic prompt", "license": "fixture-only"}


def _verifier(**_kwargs):
    return {"status": "FIXTURE_ONLY", "reward_truth": False}


def _reward(**_kwargs):
    return (0.0, 1.0)


def source_attestation(*, tokenizer_path: str, model_config_path: str):
    from yuformer_rl_ext.actor import RLTitanActor
    from yuformer_rl_ext.rl_dcp_recipe import build_source_attestation

    selectors = {
        "journal_factory": "yuformer_rl_ext.rl_cpu_two_rank_canary:_journal_factory",
        "window_builder": "yuformer_rl_ext.rl_cpu_two_rank_canary:_window_builder",
        "candidate_provider": "yuformer_rl_ext.rl_cpu_two_rank_canary:_candidate_provider",
        "resume_context_factory": "yuformer_rl_ext.rl_cpu_two_rank_canary:_resume_context_factory",
        "checkpoint_installer": "yuformer_rl_ext.rl_cpu_two_rank_canary:_install_checkpoint",
        "actor_weight_digest_factory": "yuformer_rl_ext.rl_cpu_two_rank_canary:_digest_actor",
        "worker_incarnation_provider": "yuformer_rl_ext.rl_cpu_two_rank_canary:_worker_incarnations",
    }
    dependencies = {name: () for name in selectors}
    dependencies["checkpoint_installer"] = (
        "yuformer_rl_ext.tiny_cpu_dcp_installer:TinyCPUQualificationDCPInstaller",
    )
    return build_source_attestation(
        prompt_release_id="synthetic-cpu-canary-v1",
        prompt_license_id="fixture-only-no-data-asset",
        verifier_contract_sha256="1" * 64,
        reward_contract_sha256="2" * 64,
        verifier="yuformer_rl_ext.rl_cpu_canary_config:_verifier",
        reward="yuformer_rl_ext.rl_cpu_canary_config:_reward",
        verifier_dependencies=(), reward_dependencies=(),
        tokenizer_asset_root=tokenizer_path,
        prompt_provider="yuformer_rl_ext.rl_cpu_canary_config:_prompt_provider",
        prompt_provider_dependencies=(), sampler_mode="legacy_callbacks",
        loader_selectors=selectors,
        loader_selector_dependencies=dependencies,
        actor_source_path=inspect.getsourcefile(RLTitanActor),
        model_config_path=model_config_path,
        sampler_contract_sha256="3" * 64,
    )


def build_config(*, run_root: str, run_intent: str, origin,
        config_factory_selector: str, config_factory_identity_sha256: str,
        model_config_path: str, tokenizer_path: str, training_seed: int,
        source_attestation_sha256: str):
    """Source-pinned typed factory consumed by B2's CPU-qualification launch."""
    from torchtitan.components.optimizer import ParamGroupConfig
    from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
    from torchtitan.config.configs import DebugConfig, ParallelismConfig, TrainingConfig
    from yuformer_rl_ext.native_runtime import ActionObjectiveConfig
    from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers
    from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager
    from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader
    from yuformer_rl_ext.rl_production_launcher import build_verified_trainer_config

    root = Path(run_root)
    checkpoint_root = str(root / "rl-dcp")
    attestation = source_attestation(
        tokenizer_path=tokenizer_path, model_config_path=model_config_path
    )
    if attestation.sha256 != source_attestation_sha256:
        raise ValueError("factory source-attestation digest differs from launch kwargs")
    selectors = {
        "journal_factory": "yuformer_rl_ext.rl_cpu_two_rank_canary:_journal_factory",
        "window_builder": "yuformer_rl_ext.rl_cpu_two_rank_canary:_window_builder",
        "candidate_provider": "yuformer_rl_ext.rl_cpu_two_rank_canary:_candidate_provider",
        "resume_context_factory": "yuformer_rl_ext.rl_cpu_two_rank_canary:_resume_context_factory",
        "checkpoint_installer": "yuformer_rl_ext.rl_cpu_two_rank_canary:_install_checkpoint",
        "actor_weight_digest_factory": "yuformer_rl_ext.rl_cpu_two_rank_canary:_digest_actor",
        "worker_incarnation_provider": "yuformer_rl_ext.rl_cpu_two_rank_canary:_worker_incarnations",
    }
    loader = JournalActionWindowDataLoader.Config(
        sampler_mode="legacy_callbacks",
        window_source_identity=attestation.sha256, **selectors,
        groups_per_window=2, gradient_accumulation_steps=1,
        ready_timeout_seconds=30.0, poll_interval_seconds=0.01,
        builder_attestation_sha256=attestation.sha256,
        dcp_checkpoint_contract_sha256="0" * 64,
        checkpoint_root=checkpoint_root,
    )
    optimizer = RLClockedGuardedOptimizers.Config(
        implementation="for-loop",
        param_groups=[ParamGroupConfig(pattern=".*", optimizer_name="AdamW",
            optimizer_kwargs={"lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8,
                              "weight_decay": 0.0})],
    )
    scheduler = LRSchedulersContainer.Config(
        warmup_steps=0, total_steps=4, decay_type="cosine", min_lr_factor=0.5,
    )
    training = TrainingConfig(
        steps=2, local_batch_size=2, global_batch_size=4,
        seq_len=3, max_norm=1.0, disable_cuda_graphs=True,
    )
    debug = DebugConfig(seed=training_seed)
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=1, data_parallel_shard_degree=2,
        tensor_parallel_degree=1, context_parallel_degree=1,
        pipeline_parallel_degree=1, expert_parallel_degree=1,
        spmd_backend="partial_dtensor",
    )
    checkpoint = RLActionDurableCheckpointManager.Config(
        enable=True, folder=checkpoint_root, interval=1, initial_load_path=None,
        initial_load_model_only=False, enable_first_step_checkpoint=True,
        last_save_model_only=False, keep_latest_k=0, async_mode="disabled",
        dcp_checkpoint_contract_sha256="0" * 64,
        builder_attestation_sha256=attestation.sha256,
        run_intent=run_intent,
        run_origin_kind=origin.manifest.origin_kind,
        run_origin_manifest_sha256=origin.manifest.sha256,
        expected_parent_weight_sha256_by_rank_json="{}",
        load_step=-1,
    )
    kwargs = {
        "preset": "tiny", "model_config_path": model_config_path,
        "tokenizer_path": tokenizer_path, "attestation": attestation,
        "rl_identity": None, "source_identity": attestation.sha256,
        "dcp_checkpoint_contract_sha256": "0" * 64,
        "run_origin": origin.attestation(), "dataloader_config": loader,
        "optimizer_config": optimizer, "lr_scheduler_config": scheduler,
        "training_config": training, "debug_config": debug,
        "parallelism_config": parallelism,
        "checkpoint_config": checkpoint,
        "action_objective": ActionObjectiveConfig(clip_low=0.2, clip_high=0.28, kl_beta=0.02),
    }
    return build_verified_trainer_config(
        origin=origin, run_intent=run_intent, run_root=root,
        attestation=attestation,
        config_factory_selector=config_factory_selector,
        config_factory_identity_sha256=config_factory_identity_sha256,
        recipe_kwargs=kwargs,
    )

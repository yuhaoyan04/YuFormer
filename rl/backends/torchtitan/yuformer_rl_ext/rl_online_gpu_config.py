"""JSON-friendly, origin-bound config factory for one synthetic DP8 RL run."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

CALLBACK_MODULE = "yuformer_rl_ext.rl_online_gpu_rankzero_callbacks"


def callback_selectors():
    return {name: CALLBACK_MODULE + ":" + name for name in (
        "journal_factory", "window_builder", "candidate_provider",
        "resume_context_factory", "checkpoint_installer",
        "actor_weight_digest_factory", "worker_incarnation_provider")}


def _sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _profile_model(model_config_path):
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig

    model = ModelConfig.from_preset("tiny", Path(model_config_path))
    expected = {
        "vocab_size": 64, "hidden_size": 256, "intermediate_size": 512,
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
        "attention_every": 2, "rope_every": 1, "window_size": 4,
        "max_seq_len": 16, "rope_percent": 0.334, "qk_norm": True,
        "attention_output_gate": True, "tie_word_embeddings": True,
        "eos_token_id": 0, "pad_token_id": 0,
    }
    if any(getattr(model, key, None) != value for key, value in expected.items()):
        raise ValueError("model config differs from the sealed head64/RoPE20 tiny profile")
    if model.head_dim != 64 or model.rotary_dim != 20:
        raise ValueError("resolved model must have head_dim 64 and rotary_dim 20")
    head_dim = model.head_dim
    kv_width = model.num_kv_heads * head_dim
    params_upper = model.vocab_size * model.hidden_size
    params_upper += model.num_layers * (
        2 * model.hidden_size * model.hidden_size
        + 2 * model.hidden_size * kv_width
        + 3 * model.hidden_size * model.intermediate_size
        + 32 * model.hidden_size
    ) + 4096
    if params_upper > 2_000_000:
        raise ValueError("tiny full-state DCP parameter estimate exceeds 2M")
    return model, params_upper


def make_source_attestation(*, tokenizer_path, model_config_path, context_handoff_sha256):
    from yuformer_rl_ext.actor import RLTitanActor
    from yuformer_rl_ext.rl_dcp_recipe import build_source_attestation
    from yuformer_rl_ext.rl_online_gpu_rankzero_callbacks import (
        configure_sampler_model, diagnostic_verifier, prompt_provider, reward_function,
    )
    from yuformer_rl.tensor_cached_sampler import model_config_sha256
    from yuformer_rl.online_training import reward_callable_identity

    model, _ = _profile_model(model_config_path)
    selectors = callback_selectors()
    dependencies = {name: () for name in selectors}
    policy_sha = _sha({
        "schema": "schema4-sampler-process-pool-replica8-v1",
        "trainer_topology_variant": "replica8_shard1_v1",
        "single_rank_zero_pool": True,
        "worker_mode": "synthetic_tiny_inplace_cpu_v2",
        "trainer_dp_world_size": 8,
        "group_size": 2, "groups_per_window": 8, "updates": 2,
        "model_profile": "head64_rope20_1p22m_v1",
        "kl_policy": "explicit_zero_kl_v1",
    })
    reward_sha = reward_callable_identity(reward_function)
    if not reward_sha:
        raise ValueError("synthetic diagnostic reward source identity is unavailable")
    attestation = build_source_attestation(
        prompt_release_id="synthetic-online-diagnostic-v2:" + context_handoff_sha256,
        prompt_license_id="fixture-only-no-dataset",
        verifier_contract_sha256=_sha("synthetic-token-parity-verifier-v2"),
        reward_contract_sha256=reward_sha,
        verifier=CALLBACK_MODULE + ":diagnostic_verifier",
        verifier_dependencies=(),
        reward=CALLBACK_MODULE + ":reward_function",
        reward_dependencies=(),
        tokenizer_asset_root=tokenizer_path,
        prompt_provider=CALLBACK_MODULE + ":prompt_provider",
        prompt_provider_dependencies=(),
        sampler_mode="legacy_callbacks",
        loader_selectors=selectors,
        loader_selector_dependencies=dependencies,
        actor_source_path=inspect.getsourcefile(RLTitanActor),
        model_config_path=model_config_path,
        sampler_contract_sha256=policy_sha,
    )
    # Attestation binds YAML bytes; the sampler independently binds the
    # semantic ModelConfig.to_dict() digest used by model_config_sha256().
    semantic_model_sha = model_config_sha256(SimpleNamespace(config=model))
    configure_sampler_model(model.to_dict(), semantic_model_sha)
    return attestation


def build_config(*, run_root, run_intent, origin, config_factory_selector,
        config_factory_identity_sha256, model_config_path, tokenizer_path,
        training_seed, source_attestation_sha256, world_size,
        context_handoff_sha256, selected_gpu_indices):
    """JSON-compatible factory used by the existing pinned RL launcher."""
    from torchtitan.components.optimizer import ParamGroupConfig
    from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
    from torchtitan.config.configs import DebugConfig, ParallelismConfig, TrainingConfig
    from yuformer_rl_ext.native_runtime import ActionObjectiveConfig
    from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers
    from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager
    from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader
    from yuformer_rl_ext.rl_production_launcher import (
        _validate_built_config, build_verified_trainer_config,
    )
    from yuformer_rl_ext.rl_config_seal import verify_builder_entry_seal
    from yuformer_rl_ext.trainer import RLActionTrainer

    if (run_intent not in ("new_run", "same_run_resume")
            or type(world_size) is not int or world_size != 8
            or type(training_seed) is not int or training_seed < 0
            or type(selected_gpu_indices) is not list or len(selected_gpu_indices) != 8
            or any(type(i) is not int or not 0 <= i < 8 for i in selected_gpu_indices)
            or len(set(selected_gpu_indices)) != 8):
        raise ValueError("online diagnostic requires explicit fresh/resume DP8 inputs")
    model, _ = _profile_model(model_config_path)
    attestation = make_source_attestation(tokenizer_path=tokenizer_path,
        model_config_path=model_config_path,
        context_handoff_sha256=context_handoff_sha256)
    if attestation.sha256 != source_attestation_sha256:
        raise ValueError("launch attestation differs from config factory source")
    root = Path(run_root)
    checkpoint_root = str(root / "rl-dcp")
    selectors = callback_selectors()
    loader = JournalActionWindowDataLoader.Config(
        sampler_mode="legacy_callbacks", window_source_identity=attestation.sha256,
        **selectors, groups_per_window=8, gradient_accumulation_steps=1,
        ready_timeout_seconds=120.0, poll_interval_seconds=0.02,
        builder_attestation_sha256=attestation.sha256,
        dcp_checkpoint_contract_sha256="0" * 64, checkpoint_root=checkpoint_root,
    )
    optimizer = RLClockedGuardedOptimizers.Config(
        implementation="for-loop",
        param_groups=[ParamGroupConfig(pattern=".*", optimizer_name="AdamW",
            optimizer_kwargs={"lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8,
                              "weight_decay": 0.0})],
    )
    scheduler = LRSchedulersContainer.Config(
        warmup_steps=0, total_steps=2, decay_type="cosine", min_lr_factor=0.5,
    )
    training = TrainingConfig(
        steps=2, local_batch_size=2, global_batch_size=16, seq_len=3,
        max_norm=1.0, disable_cuda_graphs=True, dtype="float32",
        mixed_precision_param="float32", mixed_precision_reduce="float32",
    )
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=8, data_parallel_shard_degree=1,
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
        run_intent=run_intent, run_origin_kind=origin.manifest.origin_kind,
        run_origin_manifest_sha256=origin.manifest.sha256,
        expected_parent_weight_sha256_by_rank_json="{}", load_step=-1,
    )
    action_objective = ActionObjectiveConfig(
        clip_low=0.2, clip_high=0.28, kl_beta=0.0,
    )
    config = build_verified_trainer_config(
        origin=origin, run_intent=run_intent, run_root=root,
        attestation=attestation,
        config_factory_selector=config_factory_selector,
        config_factory_identity_sha256=config_factory_identity_sha256,
        recipe_kwargs={
            "preset": "tiny", "model_config_path": str(model_config_path),
            "tokenizer_path": str(tokenizer_path), "attestation": attestation,
            "rl_identity": None, "source_identity": attestation.sha256,
            "dcp_checkpoint_contract_sha256": "0" * 64,
            "run_origin": origin.attestation(), "dataloader_config": loader,
            "optimizer_config": optimizer, "lr_scheduler_config": scheduler,
            "training_config": training, "debug_config": DebugConfig(seed=training_seed),
            "parallelism_config": parallelism, "checkpoint_config": checkpoint,
            "action_objective": action_objective,
        },
    )
    _validate_built_config(config, origin=origin, run_intent=run_intent,
                           online_diagnostic=True)
    if (type(config) is not RLActionTrainer.Config
            or not verify_builder_entry_seal(config)
            or config.training.steps != 2
            or config.action_objective.kl_beta != 0.0
            or config.checkpoint.initial_load_model_only is not False
            or config.checkpoint.last_save_model_only is not False
            or config.checkpoint.async_mode != "disabled"):
        raise ValueError("sealed config lost the fixed two-step zero-KL full-state profile")
    if model.rotary_dim != 20:
        raise ValueError("source config resolved a rotary width other than 20")
    return config

"""Typed, source-attested configuration for one synthetic RL Trainer step only."""
from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import replace
from pathlib import Path


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _prompt_provider(**_kwargs):
    return {"prompt": "synthetic one-window diagnostic", "license": "fixture-only-no-dataset"}

def _verifier(*, response_ids: tuple[int, ...]):
    if response_ids not in {(4, 0), (5, 0)}:
        raise ValueError("synthetic verifier only accepts the two pinned fixture responses")
    return {"status": "SYNTHETIC_FIXTURE", "correct": response_ids[0] == 5,
            "reward_truth": False}

def _reward(*, verification):
    if not isinstance(verification, dict) or verification.get("status") != "SYNTHETIC_FIXTURE":
        raise ValueError("synthetic reward requires the pinned toy-verifier result")
    return 1.0 if verification.get("correct") is True else 0.0

def _unreachable(*_args, **_kwargs):
    raise RuntimeError("diagnostic typed config must not invoke online rollout/DCP loader callbacks")

def _journal_factory(**kwargs):
    return _unreachable(**kwargs)
def _window_builder(**kwargs):
    return _unreachable(**kwargs)
def _candidate_provider(**kwargs):
    return _unreachable(**kwargs)
def _resume_context_factory(**kwargs):
    return _unreachable(**kwargs)
def _checkpoint_installer(**kwargs):
    return _unreachable(**kwargs)
def _actor_weight_digest_factory(**kwargs):
    return _unreachable(**kwargs)
def _worker_incarnation_provider(**kwargs):
    return _unreachable(**kwargs)


def source_attestation(*, tokenizer_path: str, model_config_path: str,
                       context_handoff_sha256: str):
    from yuformer_rl_ext.actor import RLTitanActor
    from yuformer_rl_ext.rl_dcp_recipe import build_source_attestation

    selectors = {
        "journal_factory": "yuformer_rl_ext.rl_gpu_tiny_config:_journal_factory",
        "window_builder": "yuformer_rl_ext.rl_gpu_tiny_config:_window_builder",
        "candidate_provider": "yuformer_rl_ext.rl_gpu_tiny_config:_candidate_provider",
        "resume_context_factory": "yuformer_rl_ext.rl_gpu_tiny_config:_resume_context_factory",
        "checkpoint_installer": "yuformer_rl_ext.rl_gpu_tiny_config:_checkpoint_installer",
        "actor_weight_digest_factory": "yuformer_rl_ext.rl_gpu_tiny_config:_actor_weight_digest_factory",
        "worker_incarnation_provider": "yuformer_rl_ext.rl_gpu_tiny_config:_worker_incarnation_provider",
    }
    dependencies = {name: () for name in selectors}
    contract = _sha_text("synthetic GPU single-window fixture; no online rollout or reward truth")
    return build_source_attestation(
        prompt_release_id="synthetic-gpu-step-diagnostic-v1:" + context_handoff_sha256,
        prompt_license_id="fixture-only-no-dataset",
        verifier_contract_sha256=_sha_text("fixture-verifier-reward-0-and-1-v1"),
        reward_contract_sha256=_sha_text("fixture-reward-pair-0-1-v1"),
        verifier="yuformer_rl_ext.rl_gpu_tiny_config:_verifier",
        reward="yuformer_rl_ext.rl_gpu_tiny_config:_reward",
        verifier_dependencies=(), reward_dependencies=(),
        tokenizer_asset_root=tokenizer_path,
        prompt_provider="yuformer_rl_ext.rl_gpu_tiny_config:_prompt_provider",
        prompt_provider_dependencies=(), sampler_mode="legacy_callbacks",
        loader_selectors=selectors, loader_selector_dependencies=dependencies,
        actor_source_path=inspect.getsourcefile(RLTitanActor),
        model_config_path=model_config_path, sampler_contract_sha256=contract,
    )


def _require_exact_tiny_model(model_config_path: str) -> None:
    from yuformer_model.config import ModelConfig
    cfg = ModelConfig.from_preset("tiny", Path(model_config_path))
    exact = {"hidden_size": 256, "intermediate_size": 512, "num_layers": 4,
             "num_heads": 4, "num_kv_heads": 2, "vocab_size": 32768,
             "max_seq_len": 1024, "eos_token_id": 0, "pad_token_id": 0}
    if any(getattr(cfg, key) != value for key, value in exact.items()):
        raise ValueError("only the source-pinned tiny ModelConfig is admitted")


def build_config(*, run_root: str, run_intent: str, origin,
        config_factory_selector: str, config_factory_identity_sha256: str,
        model_config_path: str, tokenizer_path: str, training_seed: int,
        source_attestation_sha256: str, world_size: int,
        context_handoff_sha256: str, selected_gpu_indices: list[int]):
    """Build the real sealed RLActionTrainer.Config with a typed diagnostic loader."""
    from torchtitan.components.optimizer import ParamGroupConfig
    from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
    from torchtitan.config.configs import DebugConfig, ParallelismConfig, TrainingConfig
    from yuformer_rl_ext.native_runtime import ActionObjectiveConfig
    from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers
    from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager
    from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader
    from yuformer_rl_ext.rl_production_launcher import build_verified_trainer_config
    from yuformer_rl_ext.rl_config_seal import issue_builder_entry_seal
    from yuformer_rl_ext.rl_gpu_tiny_canary import SyntheticOneStepWindowDataLoader

    if (run_intent != "new_run" or type(world_size) is not int or world_size not in (1, 2, 8)
            or type(training_seed) is not int or training_seed < 0
            or len(context_handoff_sha256) != 64
            or type(selected_gpu_indices) is not list or len(selected_gpu_indices) != world_size
            or any(type(i) is not int or not 0 <= i < 8 for i in selected_gpu_indices)
            or len(set(selected_gpu_indices)) != world_size):
        raise ValueError("tiny diagnostic supports only fresh bounded 1/2/8-rank runs")
    _require_exact_tiny_model(model_config_path)
    root = Path(run_root)
    checkpoint_root = str(root / "rl-dcp")
    attestation = source_attestation(tokenizer_path=tokenizer_path,
        model_config_path=model_config_path,
        context_handoff_sha256=context_handoff_sha256)
    if attestation.sha256 != source_attestation_sha256:
        raise ValueError("synthetic fixture source attestation differs from launch origin")
    selectors = {
        "journal_factory": "yuformer_rl_ext.rl_gpu_tiny_config:_journal_factory",
        "window_builder": "yuformer_rl_ext.rl_gpu_tiny_config:_window_builder",
        "candidate_provider": "yuformer_rl_ext.rl_gpu_tiny_config:_candidate_provider",
        "resume_context_factory": "yuformer_rl_ext.rl_gpu_tiny_config:_resume_context_factory",
        "checkpoint_installer": "yuformer_rl_ext.rl_gpu_tiny_config:_checkpoint_installer",
        "actor_weight_digest_factory": "yuformer_rl_ext.rl_gpu_tiny_config:_actor_weight_digest_factory",
        "worker_incarnation_provider": "yuformer_rl_ext.rl_gpu_tiny_config:_worker_incarnation_provider",
    }
    placeholder_loader = JournalActionWindowDataLoader.Config(
        sampler_mode="legacy_callbacks", window_source_identity=attestation.sha256,
        **selectors, groups_per_window=world_size, gradient_accumulation_steps=1,
        ready_timeout_seconds=5.0, poll_interval_seconds=0.01,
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
        warmup_steps=0, total_steps=2, decay_type="cosine", min_lr_factor=0.5,
    )
    training = TrainingConfig(
        steps=1, local_batch_size=2, global_batch_size=2 * world_size,
        seq_len=3, max_norm=1.0, disable_cuda_graphs=True,
        dtype="float32", mixed_precision_param="float32",
        mixed_precision_reduce="float32",
    )
    debug = DebugConfig(seed=training_seed)
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=world_size, data_parallel_shard_degree=1,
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
    base = build_verified_trainer_config(
        origin=origin, run_intent=run_intent, run_root=root, attestation=attestation,
        config_factory_selector=config_factory_selector,
        config_factory_identity_sha256=config_factory_identity_sha256,
        recipe_kwargs={
            "preset": "tiny", "model_config_path": model_config_path,
            "tokenizer_path": tokenizer_path, "attestation": attestation,
            "rl_identity": None, "source_identity": attestation.sha256,
            "dcp_checkpoint_contract_sha256": "0" * 64,
            "run_origin": origin.attestation(), "dataloader_config": placeholder_loader,
            "optimizer_config": optimizer, "lr_scheduler_config": scheduler,
            "training_config": training, "debug_config": debug,
            "parallelism_config": parallelism, "checkpoint_config": checkpoint,
            "action_objective": ActionObjectiveConfig(clip_low=0.2, clip_high=0.28, kl_beta=0.02),
        },
    )
    diagnostic_loader = SyntheticOneStepWindowDataLoader.Config(
        window_source_identity=attestation.sha256,
        dcp_checkpoint_contract_sha256=base.checkpoint.dcp_checkpoint_contract_sha256,
        checkpoint_root=checkpoint_root, world_size=world_size,
        seq_len=3, local_batch_size=2,
    )
    diag_identity = _sha_text(json.dumps({
        "schema": "yuformer-rl-gpu-one-step-diagnostic-config-v1",
        "base_recipe_identity": base.rl_identity,
        "source_attestation_sha256": attestation.sha256,
        "loader_schema": "synthetic_one_window_v1",
        "world_size": world_size, "steps": 1, "seq_len": 3,
        "local_batch_size": 2, "training_dtype": "float32",
        "mixed_precision_param": "float32", "mixed_precision_reduce": "float32",
        "selected_gpu_indices": selected_gpu_indices,
    }, sort_keys=True, separators=(",", ":"), allow_nan=False))
    unsealed = replace(base, dataloader=diagnostic_loader,
                       rl_identity=diag_identity, entry_config_seal_sha256="")
    sealed = replace(unsealed, entry_config_seal_sha256=issue_builder_entry_seal(unsealed))
    return sealed

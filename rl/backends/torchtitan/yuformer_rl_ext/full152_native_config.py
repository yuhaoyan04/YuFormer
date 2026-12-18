"""Separate, non-release full-size HSDP online diagnostic factory.

This is a source candidate. It requires an upstream verified weight-only
origin and the separately reviewed GPU sampler callbacks. It does not mint
either proof. The tiny selector remains a different factory and is unchanged.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace

FACTORY_SELECTOR = "yuformer_rl_ext.full152_native_config:build_config"
FULL_PROFILE = "full152_hsdp2x4_synthetic_grpo_horizon2_v1"
PARAMETER_COUNT = 1_516_600_064
WORLD_SIZE = 8
HORIZON = 2
GROUPS_PER_WINDOW = 8
SEQUENCE_LIMIT = 64
PARENT_READER_SELECTOR = "yuformer_rl_ext.native_sft_checkpoint_reader:verify_native_sft_parent"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _semantic_config(model_config) -> tuple[str, dict]:
    value = model_config.to_dict()
    return _sha(_canonical(value)), value


def _read_model_yaml_sha256(path: str) -> str:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > 1_048_576:
            raise ValueError("E_FULL152_MODEL_YAML_FILE")
        raw = bytearray()
        while len(raw) <= 1_048_576:
            block = os.read(fd, min(65536, 1_048_577 - len(raw)))
            if not block:
                break
            raw.extend(block)
        after = os.fstat(fd)
        ident = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if len(raw) != before.st_size or ident(before) != ident(after):
            raise ValueError("E_FULL152_MODEL_YAML_CHANGED")
    finally:
        os.close(fd)
    return _sha(bytes(raw))


def _read_enrolment_descriptor(checkpoint_path: str, expected_sha: str,
        model_config_sha256: str, effective_model_config_sha256: str,
        parent_weight_sha256: str) -> dict:
    checkpoint = Path(checkpoint_path).resolve(strict=True)
    descriptor_path = checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")
    fd = os.open(descriptor_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > 1_048_576:
            raise ValueError("E_FULL152_DESCRIPTOR_FILE")
        ident = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        raw = bytearray()
        while len(raw) < before.st_size:
            block = os.read(fd, min(16384, before.st_size - len(raw)))
            if not block:
                break
            raw.extend(block)
        after = os.fstat(fd)
        if len(raw) != before.st_size or ident(before) != ident(after):
            raise ValueError("E_FULL152_DESCRIPTOR_CHANGED")
    finally:
        os.close(fd)
    if _sha(bytes(raw)) != expected_sha:
        raise ValueError("E_FULL152_DESCRIPTOR_SHA")
    try:
        desc = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("E_FULL152_DESCRIPTOR_JSON") from exc
    if (type(desc) is not dict
            or desc.get("schema") != "yuformer-native-sft-parent-enrolment-v1"
            or desc.get("status") != "NATIVE_SFT_INTEGRITY_ENROLLED_NOT_MODEL_RELEASE"
            or desc.get("formal_release") is not False
            or desc.get("checkpoint_path") != str(checkpoint)
            or desc.get("model_preset") != "supported-16k"
            or desc.get("parameter_dtype") != "torch.float32"
            or desc.get("model_config_sha256") != model_config_sha256
            or desc.get("effective_model_config_sha256") != effective_model_config_sha256
            or desc.get("model_weight_sha256") != parent_weight_sha256):
        raise ValueError("E_FULL152_DESCRIPTOR_PROFILE")
    yaml_text = desc.get("model_config_yaml_utf8")
    if (type(yaml_text) is not str
            or _sha(yaml_text.encode("utf-8")) != model_config_sha256):
        raise ValueError("E_FULL152_DESCRIPTOR_YAML")
    return desc


def _require_parent_origin(origin, *, checkpoint_path: str,
        descriptor_sha256: str, model_config_sha256: str,
        effective_model_config_sha256: str, parent_weight_sha256: str) -> dict:
    """Consume the existing typed ParentWeightProof; never mint one here."""
    manifest = getattr(origin, "manifest", None)
    proof = getattr(manifest, "parent_proof", None)
    expected_proof_fields = {
        "schema", "checkpoint_path", "parent_run_identity_sha256", "generation_id",
        "parent_step", "manifest_sha256", "marker_sha256", "model_config_sha256",
        "reader_contract_sha256", "expected_actor_weight_sha256_by_rank",
    }
    if (manifest is None or getattr(manifest, "origin_kind", None) != "weight_only_new_run"
            or type(proof) is not dict or set(proof) != expected_proof_fields):
        raise ValueError("E_FULL152_PARENT_PROOF_REQUIRED")
    checkpoint = str(Path(checkpoint_path).resolve(strict=True))
    if (proof["checkpoint_path"] != checkpoint
            or proof["manifest_sha256"] != descriptor_sha256
            or proof["model_config_sha256"] != model_config_sha256):
        raise ValueError("E_FULL152_PARENT_PROOF_BINDING")
    expected_by_rank = {str(rank): parent_weight_sha256 for rank in range(WORLD_SIZE)}
    if proof["expected_actor_weight_sha256_by_rank"] != expected_by_rank:
        raise ValueError("E_FULL152_PARENT_RANK_WEIGHT_BINDING")
    desc = _read_enrolment_descriptor(checkpoint, descriptor_sha256,
        model_config_sha256, effective_model_config_sha256, parent_weight_sha256)
    if (proof["marker_sha256"] != desc.get("metadata_sha256")
            or proof["parent_run_identity_sha256"] != desc.get("sft_identity_sha256")
            or proof["parent_step"] != desc.get("step")
            or proof["generation_id"] != f"native-sft-step-{desc.get('step')}-{desc.get('metadata_sha256','')[:16]}"):
        raise ValueError("E_FULL152_PARENT_DESCRIPTOR_BINDING")
    for key in ("parent_run_identity_sha256", "generation_id", "reader_contract_sha256"):
        if type(proof[key]) is not str or not proof[key]:
            raise ValueError("E_FULL152_PARENT_PROOF_FIELD:" + key)
    return desc

def _require_resume_parent_binding(origin, *, checkpoint_path: str,
        descriptor_sha256: str, model_config_sha256: str, parent_weight_sha256: str) -> None:
    """Validate persisted parent identity without opening the old checkpoint."""
    manifest = getattr(origin, "manifest", None)
    proof = getattr(manifest, "parent_proof", None)
    fields = {"schema", "checkpoint_path", "parent_run_identity_sha256", "generation_id",
        "parent_step", "manifest_sha256", "marker_sha256", "model_config_sha256",
        "reader_contract_sha256", "expected_actor_weight_sha256_by_rank"}
    if (manifest is None or getattr(manifest, "origin_kind", None) != "weight_only_new_run"
            or getattr(manifest, "training_seed", "invalid") is not None
            or type(proof) is not dict or set(proof) != fields):
        raise ValueError("E_FULL152_RESUME_PARENT_BINDING")
    expected_by_rank = {str(rank): parent_weight_sha256 for rank in range(WORLD_SIZE)}
    if (proof.get("checkpoint_path") != checkpoint_path
            or proof.get("manifest_sha256") != descriptor_sha256
            or proof.get("model_config_sha256") != model_config_sha256
            or proof.get("expected_actor_weight_sha256_by_rank") != expected_by_rank):
        raise ValueError("E_FULL152_RESUME_PARENT_BINDING")
    for key in ("parent_run_identity_sha256", "generation_id", "reader_contract_sha256", "marker_sha256"):
        if type(proof.get(key)) is not str or not proof[key]:
            raise ValueError("E_FULL152_RESUME_PARENT_BINDING")
    path = Path(checkpoint_path)
    if not path.is_absolute() or str(path) != checkpoint_path:
        raise ValueError("E_FULL152_RESUME_PARENT_PATH_IDENTITY")


def make_source_attestation(*, tokenizer_path: str, model_config_path: str,
        context_handoff_sha256: str, expected_effective_model_config_sha256: str,
        parent_weight_sha256: str, parent_checkpoint_path: str, node_context_out_dir: str):
    """Create source identity over the full preset and GPU sampler callbacks."""
    from yuformer_rl_ext.actor import RLTitanActor
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig, build_source_attestation
    from yuformer_rl_ext.full152_native_callbacks import (
        diagnostic_verifier, prompt_provider, reward_function, callback_selectors,
    )
    from yuformer_rl_ext.full152_gpu_sampler import gpu_callback_selectors
    from yuformer_rl.tensor_cached_sampler import model_config_sha256
    from yuformer_rl.online_training import reward_callable_identity

    model = ModelConfig.from_preset("supported-16k", Path(model_config_path))
    semantic_sha, semantic_value = _semantic_config(model)
    if semantic_sha != expected_effective_model_config_sha256:
        raise ValueError("E_FULL152_EFFECTIVE_CONFIG_SHA")
    if model.max_seq_len < SEQUENCE_LIMIT:
        raise ValueError("E_FULL152_SEQUENCE_GEOMETRY")
    selectors = callback_selectors()
    gpu_selectors = gpu_callback_selectors()
    if type(gpu_selectors) is not dict or set(gpu_selectors) != {
            "configure_model", "model_factory", "model_installer",
            "staged_model_installer", "group_generation_wrapper"}:
        raise ValueError("E_FULL152_GPU_SELECTOR_SET")
    dependencies = {name: () for name in selectors}
    sampler_policy = {
        "schema": "full152-gpu-sampler-contract-v1",
        "profile": FULL_PROFILE,
        "parameter_count": PARAMETER_COUNT,
        "stored_dtype": "float32", "compute_dtype": "bfloat16",
        "sampler_device": "cuda:0", "trainer_world_size": WORLD_SIZE,
        "replicate_degree": 2, "shard_degree": 4,
        "groups_per_window": GROUPS_PER_WINDOW, "horizon": HORIZON,
        "effective_model_config_sha256": semantic_sha,
        "initial_actor_weight_sha256": parent_weight_sha256,
        "gpu_callback_selectors": gpu_selectors,
        "formal_release": False,
    }
    policy_sha = _sha(_canonical(sampler_policy))
    reward_sha = reward_callable_identity(reward_function)
    if not reward_sha:
        raise ValueError("E_FULL152_REWARD_SOURCE_IDENTITY")
    attestation = build_source_attestation(
        prompt_release_id="synthetic-full152-diagnostic:" + context_handoff_sha256,
        prompt_license_id="fixture-only-no-dataset",
        verifier_contract_sha256=_sha(b"full152-synthetic-verifier-v1"),
        reward_contract_sha256=reward_sha,
        verifier="yuformer_rl_ext.full152_native_callbacks:diagnostic_verifier",
        verifier_dependencies=(),
        reward="yuformer_rl_ext.full152_native_callbacks:reward_function",
        reward_dependencies=(), tokenizer_asset_root=tokenizer_path,
        prompt_provider="yuformer_rl_ext.full152_native_callbacks:prompt_provider",
        prompt_provider_dependencies=(), sampler_mode="owned_pool",
        loader_selectors=selectors, loader_selector_dependencies=dependencies,
        actor_source_path=inspect.getsourcefile(RLTitanActor),
        model_config_path=model_config_path,
        sampler_contract_sha256=policy_sha,
    )
    # Issuing source identity precedes OutputReservation creating a fresh run
    # directory. Bind runtime callbacks later, in build_config, after the real
    # output directory exists and its identity agrees with the NodeContext.
    if model_config_sha256(SimpleNamespace(config=model)) != semantic_sha:
        raise ValueError("E_FULL152_CONFIG_CANONICALIZATION")
    return attestation


def build_config(*, run_root, run_intent, origin, config_factory_selector,
        config_factory_identity_sha256, model_config_path, tokenizer_path,
        training_seed, source_attestation_sha256, world_size,
        context_handoff_sha256, selected_gpu_indices,
        parent_checkpoint_path, parent_descriptor_sha256,
        parent_model_config_sha256, expected_effective_model_config_sha256,
        parent_weight_sha256, node_context_out_dir):
    """Build the sealed, fixed two-update full-profile Trainer config."""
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
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig

    if (config_factory_selector != FACTORY_SELECTOR or run_intent not in {"new_run", "same_run_resume"}
            or type(world_size) is not int or world_size != WORLD_SIZE
            or type(training_seed) is not int or training_seed < 0
            or type(selected_gpu_indices) is not list or len(selected_gpu_indices) != WORLD_SIZE
            or any(type(i) is not int or not 0 <= i < WORLD_SIZE for i in selected_gpu_indices)
            or len(set(selected_gpu_indices)) != WORLD_SIZE):
        raise ValueError("E_FULL152_LAUNCH_IDENTITY")
    model = ModelConfig.from_preset("supported-16k", Path(model_config_path))
    effective_sha, _ = _semantic_config(model)
    if effective_sha != expected_effective_model_config_sha256:
        raise ValueError("E_FULL152_EFFECTIVE_CONFIG_SHA")
    if _read_model_yaml_sha256(model_config_path) != parent_model_config_sha256:
        raise ValueError("E_FULL152_PARENT_YAML_SHA")
    if run_intent == "new_run":
        if not (Path(parent_checkpoint_path).is_absolute() and
                parent_checkpoint_path == str(Path(parent_checkpoint_path).resolve(strict=True))):
            raise ValueError("E_FULL152_PARENT_PATH")
        _require_parent_origin(origin, checkpoint_path=parent_checkpoint_path,
            descriptor_sha256=parent_descriptor_sha256,
            model_config_sha256=parent_model_config_sha256,
            effective_model_config_sha256=effective_sha,
            parent_weight_sha256=parent_weight_sha256)
    else:
        _require_resume_parent_binding(origin, checkpoint_path=parent_checkpoint_path,
            descriptor_sha256=parent_descriptor_sha256,
            model_config_sha256=parent_model_config_sha256,
            parent_weight_sha256=parent_weight_sha256)
    attestation = make_source_attestation(tokenizer_path=tokenizer_path,
        model_config_path=model_config_path, context_handoff_sha256=context_handoff_sha256,
        expected_effective_model_config_sha256=effective_sha,
        parent_weight_sha256=parent_weight_sha256,
        parent_checkpoint_path=parent_checkpoint_path, node_context_out_dir=node_context_out_dir)
    if attestation.sha256 != source_attestation_sha256:
        raise ValueError("E_FULL152_SOURCE_ATTESTATION")
    root = Path(run_root)
    if str(Path(node_context_out_dir).resolve(strict=True)) != str(root.resolve(strict=True)):
        raise ValueError("E_FULL152_NODE_SCOPE_MISMATCH")
    from yuformer_rl_ext.full152_native_callbacks import configure_sampler_model
    configure_sampler_model(model.to_dict(), effective_sha, parent_weight_sha256,
        parent_checkpoint_path, preset="supported-16k", model_config_path=model_config_path,
        node_context_out_dir=node_context_out_dir)
    # Preflight outside torchrun only validates identity; it does not allocate
    # a CUDA sampler replica. The rank-zero sampler hashes plain local tensors
    # with the bounded noncollective helper, never a world collective.
    checkpoint_root = str(root / "rl-dcp")
    from yuformer_rl_ext.full152_native_callbacks import callback_selectors, sampler_pool_config_json
    selectors = callback_selectors()
    loader = JournalActionWindowDataLoader.Config(
        sampler_mode="owned_pool", sampler_pool_config_json=sampler_pool_config_json(),
        window_source_identity=attestation.sha256, **selectors,
        groups_per_window=GROUPS_PER_WINDOW, gradient_accumulation_steps=1,
        ready_timeout_seconds=180.0, poll_interval_seconds=0.02,
        builder_attestation_sha256=attestation.sha256,
        dcp_checkpoint_contract_sha256="0" * 64, checkpoint_root=checkpoint_root,
    )
    optimizer = RLClockedGuardedOptimizers.Config(
        implementation="for-loop",
        param_groups=[ParamGroupConfig(pattern=".*", optimizer_name="AdamW",
            optimizer_kwargs={"lr": 1e-5, "betas": (0.9, 0.95), "eps": 1e-8,
                              "weight_decay": 0.0})],
    )
    scheduler = LRSchedulersContainer.Config(
        warmup_steps=0, total_steps=HORIZON, decay_type="cosine", min_lr_factor=0.5,
    )
    training = TrainingConfig(
        steps=HORIZON, local_batch_size=2, global_batch_size=16, seq_len=SEQUENCE_LIMIT,
        max_norm=1.0, disable_cuda_graphs=True, dtype="float32",
        mixed_precision_param="bfloat16", mixed_precision_reduce="float32",
    )
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=2, data_parallel_shard_degree=4,
        tensor_parallel_degree=1, context_parallel_degree=1,
        pipeline_parallel_degree=1, expert_parallel_degree=1,
        spmd_backend="partial_dtensor",
    )
    checkpoint = RLActionDurableCheckpointManager.Config(
        enable=True, folder=checkpoint_root, interval=1,
        initial_load_path=(parent_checkpoint_path if run_intent == "new_run" else None),
        initial_load_model_only=(run_intent == "new_run"),
        enable_first_step_checkpoint=True, last_save_model_only=False,
        keep_latest_k=0, async_mode="disabled", dcp_checkpoint_contract_sha256="0" * 64,
        builder_attestation_sha256=attestation.sha256, run_intent=run_intent,
        run_origin_kind=origin.manifest.origin_kind,
        run_origin_manifest_sha256=origin.manifest.sha256,
        expected_parent_weight_sha256_by_rank_json=json.dumps(
            origin.expected_parent_weights, sort_keys=True,
            separators=(",", ":"), allow_nan=False), load_step=-1,
    )
    objective = ActionObjectiveConfig(clip_low=0.2, clip_high=0.28, kl_beta=0.0)
    config = build_verified_trainer_config(
        origin=origin, run_intent=run_intent, run_root=root, attestation=attestation,
        config_factory_selector=config_factory_selector,
        config_factory_identity_sha256=config_factory_identity_sha256,
        recipe_kwargs={
            "preset": "supported-16k", "model_config_path": str(model_config_path),
            "tokenizer_path": str(tokenizer_path), "attestation": attestation,
            "rl_identity": None, "source_identity": attestation.sha256,
            "dcp_checkpoint_contract_sha256": "0" * 64,
            "run_origin": origin.attestation(), "dataloader_config": loader,
            "optimizer_config": optimizer, "lr_scheduler_config": scheduler,
            "training_config": training, "debug_config": DebugConfig(seed=training_seed),
            "parallelism_config": parallelism, "checkpoint_config": checkpoint,
            "action_objective": objective,
        })
    _validate_built_config(config, origin=origin, run_intent=run_intent,
                           online_diagnostic=True)
    if (type(config) is not RLActionTrainer.Config or not verify_builder_entry_seal(config)
            or config.training.steps != HORIZON
            or config.parallelism.data_parallel_replicate_degree != 2
            or config.parallelism.data_parallel_shard_degree != 4
            or config.action_objective.kl_beta != 0.0
            or config.checkpoint.initial_load_model_only is not (run_intent == "new_run")
            or config.checkpoint.initial_load_path != (parent_checkpoint_path if run_intent == "new_run" else None)
            or config.checkpoint.last_save_model_only is not False):
        raise ValueError("E_FULL152_SEALED_RECIPE")
    from yuformer_rl_ext.full152_native_profile import assert_full152_trainer_config
    assert_full152_trainer_config(config, run_intent=run_intent)
    return config

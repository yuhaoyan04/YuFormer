"""Direct typed-config recipe-builder tests; no Trainer/model is constructed."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(_ROOT / "rl/backends/torchtitan"),
    str(_ROOT / "rl/src"),
    str(_ROOT / "model/src"),
    str(_ROOT / "pretrain/backends/torchtitan"),
]

from torchtitan.components.optimizer import ParamGroupConfig
from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
from torchtitan.config.configs import DebugConfig, ParallelismConfig, TrainingConfig
from torchtitan.trainer import Trainer

from yuformer_rl_ext.actor import RLTitanActor
from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader
from yuformer_rl_ext.native_runtime import ActionObjectiveConfig
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers
from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager
from yuformer_rl_ext.rl_tokenizer_assets import (
    BoundRLTokenizer, TemplateBinding, TokenizerAssetManifest,
)
from yuformer_rl_ext.rl_config_seal import verify_builder_entry_seal
from yuformer_rl_ext.trainer import RLActionTrainer
from yuformer_rl_ext.rl_dcp_recipe import (
    RunOriginAttestation,
    _typed_config_identity,
    _callable_source_sha,
    build_source_attestation,
    build_rl_dcp_trainer_config,
    derive_dcp_checkpoint_contract_sha256,
    derive_rl_identity,
)
from yuformer_rl_ext.rl_origin_launcher import (
    OriginManifest, bind_origin_to_config_factory, load_same_run_origin,
    make_fresh_origin, write_origin_once,
)
from yuformer_rl_ext.rl_production_launcher import _factory_identity, build_verified_trainer_config
from yuformer_rl_ext.native_runtime import (
    _collective_binding_agreement,
    _freeze,
    _thaw,
    _typed_runtime_config,
    _validate_live_typed_runtime_config,
    _trainer_config_snapshot,
)
from yuformer_rl_ext.trainer import _validate_no_rl_config_overrides

def _attestation(tokenizer: Path, model_config: Path,
        loader_selectors, selector_dependencies, *, sampler_mode):
    actor_source = Path(__import__(RLTitanActor.__module__, fromlist=["x"]).__file__)
    return build_source_attestation(
        prompt_release_id="test-fixture-source-v1",
        prompt_license_id="fixture-only",
        verifier_contract_sha256="1" * 64,
        reward_contract_sha256="2" * 64,
        verifier="yuformer_rl.objectives:classify_reward_group",
        reward="yuformer_rl.objectives:grouped_advantages",
        verifier_dependencies=(), reward_dependencies=(),
        tokenizer_asset_root=str(tokenizer),
        prompt_provider="yuformer_rl.objectives:classify_reward_group",
        prompt_provider_dependencies=(),
        sampler_mode=sampler_mode,
        loader_selectors=loader_selectors,
        loader_selector_dependencies=selector_dependencies,
        actor_source_path=str(actor_source), model_config_path=str(model_config),
        sampler_contract_sha256="8" * 64,
    )


def _parts(tmp_path: Path):
    root = _ROOT
    tokenizer = tmp_path / "tokenizer-assets"
    tokenizer.mkdir(exist_ok=True)
    tokenizer_files = {
        "tokenizer.json": b"fixture tokenizer bytes\n",
        "chat_template.jinja": b"{{ messages }}\n",
    }
    for name, payload in tokenizer_files.items():
        path = tokenizer / name
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError("shared Gloo fixture tokenizer bytes differ")
        else:
            path.write_bytes(payload)
    model_config = root / "model/configs/model_configs.yaml"
    selector_specs = {
        "journal_factory": "yuformer_rl.objectives:classify_reward_group",
        "window_builder": "yuformer_rl.objectives:grouped_advantages",
        "candidate_provider": "yuformer_rl.objectives:clipped_policy_loss",
        "resume_context_factory": "yuformer_rl.objectives:classify_reward_group",
        "checkpoint_installer": "yuformer_rl.objectives:grouped_advantages",
        "actor_weight_digest_factory": "yuformer_rl.objectives:clipped_policy_loss",
        "worker_incarnation_provider": "yuformer_rl.objectives:classify_reward_group",
    }
    selector_dependencies = {name:() for name in selector_specs}
    att = _attestation(tokenizer, model_config, selector_specs, selector_dependencies,
        sampler_mode="legacy_callbacks")
    origin = RunOriginAttestation(
        schema="yuformer-rl-run-origin-v1",
        origin_kind="weight_only_new_run",
        initial_state_identity_sha256="a" * 64,
        evidence_manifest_sha256="b" * 64,
        verification_contract_sha256="c" * 64,
    )
    output = tmp_path / "absent-output-root"
    checkpoint = RLActionDurableCheckpointManager.Config(
        enable=True,
        folder=str(output),
        interval=1,
        initial_load_path=str(tmp_path / "seed-model-only"),
        initial_load_model_only=True,
        enable_first_step_checkpoint=True,
        last_save_model_only=False,
        async_mode="disabled",
        run_intent="new_run",
        dcp_checkpoint_contract_sha256="",
        builder_attestation_sha256=att.sha256,
    )
    dcp = derive_dcp_checkpoint_contract_sha256(
        source_identity=att.sha256, checkpoint_config=checkpoint, run_origin=origin)
    checkpoint = replace(checkpoint, dcp_checkpoint_contract_sha256=dcp)
    loader = JournalActionWindowDataLoader.Config(
        sampler_mode="legacy_callbacks",
        window_source_identity=att.sha256,
        **selector_specs,
        groups_per_window=4,
        gradient_accumulation_steps=1,
        builder_attestation_sha256=att.sha256,
        dcp_checkpoint_contract_sha256=dcp,
        checkpoint_root=str(output),
    )
    optimizer = RLClockedGuardedOptimizers.Config(
        implementation="for-loop",
        param_groups=[ParamGroupConfig(
            pattern=".*", optimizer_name="AdamW",
            optimizer_kwargs={"lr": 1e-4, "betas": (0.9, 0.95), "eps": 1e-8,
                              "weight_decay": 0.01},
        )],
    )
    scheduler = LRSchedulersContainer.Config(
        warmup_steps=0, total_steps=100, decay_type="cosine", min_lr_factor=0.1)
    training = TrainingConfig(steps=100, local_batch_size=2, seq_len=128, max_norm=1.0)
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=1, data_parallel_shard_degree=1,
        tensor_parallel_degree=1, context_parallel_degree=1,
        pipeline_parallel_degree=1, expert_parallel_degree=1,
        spmd_backend="partial_dtensor",
    )
    defaults = Trainer.Config()
    debug = DebugConfig(seed=913)
    objective = ActionObjectiveConfig()
    bound_tokenizer = BoundRLTokenizer.Config(
        asset_manifest=TokenizerAssetManifest.scan(tokenizer),
        delegate_config=defaults.tokenizer,
    )
    execution = {
        "activation_checkpoint": _typed_config_identity(defaults.activation_checkpoint),
        "compile": _typed_config_identity(defaults.compile),
        "comm": _typed_config_identity(defaults.comm, exclude_path_fields=frozenset({"save_traces_folder"})),
        "debug": _typed_config_identity(debug, exclude_path_fields=frozenset({"save_config_file"})),
        "metrics": _typed_config_identity(defaults.metrics, exclude_path_fields=frozenset({"save_tb_folder"})),
        "profiler": _typed_config_identity(defaults.profiler, exclude_path_fields=frozenset({"save_traces_folder", "save_memory_snapshot_folder"})),
        "tokenizer": _typed_config_identity(bound_tokenizer),
        "validator": _typed_config_identity(replace(defaults.validator, enable=False)),
        "override": _typed_config_identity(defaults.override),
    }
    resolved_training = replace(training, disable_cuda_graphs=True)
    identity = derive_rl_identity(
        attestation=att, preset="e1-50m", objective=objective,
        dcp_checkpoint_contract_sha256=dcp, run_origin=origin,
        optimizer_config=optimizer, lr_scheduler_config=scheduler,
        training_config=resolved_training, parallelism_config=parallelism,
        dataloader_config=loader, checkpoint_config=checkpoint,
        execution_configs=execution,
    )
    kwargs = dict(
        preset="e1-50m", model_config_path=str(model_config),
        tokenizer_path=str(tokenizer), attestation=att, rl_identity=identity,
        source_identity=att.sha256, dcp_checkpoint_contract_sha256=dcp,
        run_origin=origin, dataloader_config=loader, optimizer_config=optimizer,
        lr_scheduler_config=scheduler, training_config=training, debug_config=debug,
        parallelism_config=parallelism, checkpoint_config=checkpoint,
        action_objective=objective,
    )
    return kwargs, identity, origin


def test_direct_builder_emits_same_run_identity_for_full_state_resume(tmp_path):
    kwargs, identity, origin = _parts(tmp_path)
    assert kwargs["checkpoint_config"].load_step == -1
    initial = build_rl_dcp_trainer_config(**kwargs)
    assert initial.rl_identity == identity
    assert initial.run_origin_identity_sha256 == origin.sha256
    assert verify_builder_entry_seal(initial)
    resumed = dict(kwargs)
    resumed["checkpoint_config"] = replace(
        kwargs["checkpoint_config"],
        initial_load_path=str(tmp_path / "complete-checkpoint"),
        initial_load_model_only=False,
        load_step=2,
    )
    result = build_rl_dcp_trainer_config(**resumed)
    assert result.rl_identity == initial.rl_identity
    assert result.run_origin_identity_sha256 == initial.run_origin_identity_sha256
    alternate_output = tmp_path / "different-absent-output-root"
    alternate_tokenizer = tmp_path / "same-tokenizer-assets"
    alternate_tokenizer.mkdir()
    (alternate_tokenizer / "tokenizer.json").write_bytes(b"fixture tokenizer bytes\n")
    (alternate_tokenizer / "chat_template.jinja").write_bytes(b"{{ messages }}\n")
    path_only = dict(kwargs)
    path_only["checkpoint_config"] = replace(kwargs["checkpoint_config"], folder=str(alternate_output))
    path_only["dataloader_config"] = replace(kwargs["dataloader_config"], checkpoint_root=str(alternate_output))
    path_only["tokenizer_path"] = str(alternate_tokenizer)
    path_only["rl_identity"] = identity
    assert build_rl_dcp_trainer_config(**path_only).rl_identity == initial.rl_identity
    path_only_config = build_rl_dcp_trainer_config(**path_only)
    assert path_only_config.entry_config_seal_sha256 != initial.entry_config_seal_sha256


def test_sampler_mode_is_explicit_and_binds_exact_selector_set(tmp_path):
    from yuformer_rl_ext.rl_dcp_recipe import _loader_selector_manifest_json, _parse_loader_selector_manifest

    kwargs, _identity, _origin = _parts(tmp_path)
    attestation = kwargs["attestation"]
    assert attestation.sampler_mode == "legacy_callbacks"
    mode, selectors, closures = _parse_loader_selector_manifest(
        attestation.loader_selector_manifest_json)
    assert mode == "legacy_callbacks"
    assert set(selectors) == {
        "journal_factory", "window_builder", "candidate_provider",
        "resume_context_factory", "actor_weight_digest_factory",
        "checkpoint_installer", "worker_incarnation_provider",
    }
    changed_loader = replace(kwargs["dataloader_config"], sampler_mode="owned_pool")
    mismatched = dict(kwargs, dataloader_config=changed_loader)
    with pytest.raises(ValueError, match="sampler mode differs"):
        build_rl_dcp_trainer_config(**mismatched)

    # An owned-pool attestation has its own exact six-selector schema. It may
    # not silently retain legacy callback selectors or infer a mode.
    owned = {key:value for key,value in selectors.items()
        if key not in {"checkpoint_installer", "worker_incarnation_provider"}}
    owned["sampler_pool_factory"] = "yuformer_rl.schema4_sampler_pool:build_schema4_sampler_pool"
    owned_deps = {key:() for key in owned}
    manifest = _loader_selector_manifest_json(owned, owned_deps, sampler_mode="owned_pool")
    parsed_mode, parsed_selectors, _ = _parse_loader_selector_manifest(manifest)
    assert parsed_mode == "owned_pool" and set(parsed_selectors) == set(owned)
    owned_attestation = _attestation(Path(kwargs["tokenizer_path"]),
        Path(kwargs["model_config_path"]), owned, owned_deps, sampler_mode="owned_pool")
    assert owned_attestation.sha256 != attestation.sha256
    with pytest.raises(ValueError, match="selector set"):
        _loader_selector_manifest_json(selectors, closures, sampler_mode="owned_pool")
    with pytest.raises(ValueError, match="explicit legacy_callbacks or owned_pool"):
        _loader_selector_manifest_json(selectors, closures, sampler_mode="")
    with pytest.raises(ValueError, match="sampler_mode must explicitly"):
        replace(kwargs["dataloader_config"], sampler_mode="").build(dp_world_size=1, dp_rank=0)
    with pytest.raises(ValueError, match="legacy_callbacks refuses owned_pool"):
        replace(kwargs["dataloader_config"], sampler_pool_factory="module:factory",
            sampler_pool_config_json="{}").build(dp_world_size=1, dp_rank=0)
    with pytest.raises(ValueError, match="owned_pool refuses legacy"):
        replace(kwargs["dataloader_config"], sampler_mode="owned_pool",
            sampler_pool_factory="module:factory", sampler_pool_config_json="{}").build(
                dp_world_size=1, dp_rank=0)
    bad_legacy_loader = replace(kwargs["dataloader_config"],
        sampler_pool_factory="module:factory", sampler_pool_config_json="{}")
    with pytest.raises(ValueError, match="legacy_callbacks recipe refuses owned_pool"):
        build_rl_dcp_trainer_config(**dict(kwargs, dataloader_config=bad_legacy_loader))
    bad_owned_loader = replace(kwargs["dataloader_config"], sampler_mode="owned_pool",
        sampler_pool_factory=owned["sampler_pool_factory"], sampler_pool_config_json="{}",
        window_source_identity=owned_attestation.sha256,
        builder_attestation_sha256=owned_attestation.sha256)
    bad_owned = dict(kwargs, attestation=owned_attestation,
        source_identity=owned_attestation.sha256, dataloader_config=bad_owned_loader)
    with pytest.raises(ValueError, match="owned_pool recipe refuses legacy callback"):
        build_rl_dcp_trainer_config(**bad_owned)


def test_debug_seed_is_bound_into_recipe_identity(tmp_path):
    kwargs, identity, _origin = _parts(tmp_path)
    changed = dict(kwargs)
    changed["debug_config"] = replace(kwargs["debug_config"],
        seed=kwargs["debug_config"].seed + 1)
    changed["rl_identity"] = None
    result = build_rl_dcp_trainer_config(**changed)
    assert result.debug.seed == changed["debug_config"].seed
    assert result.rl_identity != identity


def test_same_folder_resume_uses_explicit_latest_intent_and_same_stable_identity(tmp_path):
    kwargs, identity, origin = _parts(tmp_path)
    output = Path(kwargs["checkpoint_config"].folder)
    output.mkdir()
    kwargs["checkpoint_config"] = replace(kwargs["checkpoint_config"],
        run_intent="same_run_resume", initial_load_path=None,
        initial_load_model_only=False, load_step=-1)
    resumed = build_rl_dcp_trainer_config(**kwargs)
    assert resumed.rl_identity == identity
    assert resumed.run_origin_identity_sha256 == origin.sha256
    assert resumed.checkpoint.run_intent == "same_run_resume"
    assert verify_builder_entry_seal(resumed)


def test_same_folder_resume_rejects_missing_folder_or_external_seed(tmp_path):
    kwargs, _identity, _origin = _parts(tmp_path)
    kwargs["checkpoint_config"] = replace(kwargs["checkpoint_config"],
        run_intent="same_run_resume", initial_load_path=None,
        initial_load_model_only=False, load_step=-1)
    with pytest.raises(ValueError, match="existing real checkpoint directory"):
        build_rl_dcp_trainer_config(**kwargs)
    Path(kwargs["checkpoint_config"].folder).mkdir()
    kwargs["checkpoint_config"] = replace(kwargs["checkpoint_config"],
        initial_load_path=str(tmp_path / "external"))
    with pytest.raises(ValueError, match="same-run resume must load only the existing native checkpoint"):
        build_rl_dcp_trainer_config(**kwargs)


def test_published_origin_with_publisher_lock_reaches_actual_fresh_recipe_preflight(tmp_path):
    """The write-once publisher's persistent lock is part of reserved-new-run state."""
    kwargs, _identity, _placeholder_origin = _parts(tmp_path)
    attestation = kwargs["attestation"]
    debug_config = kwargs["debug_config"]
    run_root = Path(kwargs["checkpoint_config"].folder)
    run_root.mkdir()
    checkpoint = replace(kwargs["checkpoint_config"],
        folder=str(run_root), run_intent="new_run", initial_load_path=None,
        initial_load_model_only=False, initial_load_in_hf=False,
        initial_load_in_hf_quantized=False, dcp_checkpoint_contract_sha256="")
    loader = replace(kwargs["dataloader_config"], checkpoint_root=str(run_root),
        dcp_checkpoint_contract_sha256="")
    selector = "yuformer_rl_ext.rl_production_launcher:validate_worker_roster"
    identity = _factory_identity(selector, ())
    origin = make_fresh_origin(model_config_path=kwargs["model_config_path"],
        source_attestation_sha256=attestation.sha256, training_seed=debug_config.seed,
        initial_load_path=None, model_only=False, hf_load=False)
    origin = bind_origin_to_config_factory(origin, selector=selector, identity_sha256=identity)
    write_origin_once(run_root, origin)
    assert (run_root / ".rl-origin-manifest.json.publication.lock").is_file()

    recipe_kwargs = {
        key: kwargs[key] for key in (
            "preset", "model_config_path", "tokenizer_path", "optimizer_config",
            "lr_scheduler_config", "training_config", "debug_config", "parallelism_config",
            "action_objective",
        )
    }
    recipe_kwargs["checkpoint_config"] = checkpoint
    recipe_kwargs["dataloader_config"] = loader
    config = build_verified_trainer_config(origin=origin, run_intent="new_run",
        run_root=run_root, attestation=attestation,
        config_factory_selector=selector, config_factory_identity_sha256=identity,
        recipe_kwargs=recipe_kwargs)
    assert config.checkpoint.folder == str(run_root)
    assert config.dataloader.checkpoint_root == str(run_root)
    bad_recipe_kwargs = dict(recipe_kwargs)
    bad_recipe_kwargs["debug_config"] = replace(debug_config, seed=debug_config.seed + 1)
    with pytest.raises(ValueError, match=r"DebugConfig\.seed differs"):
        build_verified_trainer_config(origin=origin, run_intent="new_run",
            run_root=run_root, attestation=attestation,
            config_factory_selector=selector, config_factory_identity_sha256=identity,
            recipe_kwargs=bad_recipe_kwargs)


def _fixture_weight_only_same_run(tmp_path):
    """Create a schema-valid test manifest; this is not parent-proof evidence."""
    kwargs, _identity, _placeholder = _parts(tmp_path)
    attestation = kwargs["attestation"]
    run_root = tmp_path / "weight-only-existing-run"
    run_root.mkdir()
    selector = "yuformer_rl_ext.rl_production_launcher:validate_worker_roster"
    factory_identity = _factory_identity(selector, ())
    manifest = OriginManifest(
        schema="yuformer-rl-origin-manifest-v1",
        origin_kind="weight_only_new_run",
        initial_state_identity_sha256="a" * 64,
        evidence_manifest_sha256="b" * 64,
        verification_contract_sha256="c" * 64,
        source_attestation_sha256=attestation.sha256,
        model_config_sha256=attestation.model_config_sha256,
        training_seed=None,
        parent_proof={
            "checkpoint_path": str(tmp_path / "fixture-deleted-parent"),
            "expected_actor_weight_sha256_by_rank": {"0": "d" * 64},
        },
        parent_verifier_selector="fixture_only.parent_verifier:verify",
        parent_verifier_identity_sha256="e" * 64,
        parent_approval_receipt_sha256="f" * 64,
        parent_verifier_dependencies_json="[]",
        config_factory_selector=selector,
        config_factory_identity_sha256=factory_identity,
    )
    (run_root / "rl-origin-manifest.json").write_bytes(manifest.serialized())
    checkpoint = replace(kwargs["checkpoint_config"],
        folder=str(run_root), run_intent="same_run_resume",
        initial_load_path=None, initial_load_model_only=False,
        initial_load_in_hf=False, initial_load_in_hf_quantized=False,
        load_step=-1)
    (run_root / "checkpoints").mkdir()
    checkpoint = replace(checkpoint, folder=str(run_root / "checkpoints"))
    loader = replace(kwargs["dataloader_config"], checkpoint_root=checkpoint.folder)
    origin = load_same_run_origin(run_root,
        source_attestation_sha256=attestation.sha256,
        model_config_path=kwargs["model_config_path"])
    recipe_kwargs = {
        key: kwargs[key] for key in (
            "preset", "model_config_path", "tokenizer_path", "optimizer_config",
            "lr_scheduler_config", "training_config", "debug_config", "parallelism_config",
            "action_objective",
        )
    }
    recipe_kwargs["checkpoint_config"] = checkpoint
    recipe_kwargs["dataloader_config"] = loader
    return origin, attestation, selector, factory_identity, run_root, recipe_kwargs


def test_weight_only_same_run_uses_explicit_debug_seed_not_origin_seed(tmp_path):
    """Fixture covers seed wiring only; it is not a verified production parent proof."""
    origin, attestation, selector, factory_identity, run_root, recipe_kwargs = (
        _fixture_weight_only_same_run(tmp_path))
    assert origin.manifest.training_seed is None
    assert not Path(origin.manifest.parent_proof["checkpoint_path"]).exists()

    recipe_kwargs["debug_config"] = DebugConfig(seed=29)
    config = build_verified_trainer_config(origin=origin,
        run_intent="same_run_resume", run_root=run_root,
        attestation=attestation, config_factory_selector=selector,
        config_factory_identity_sha256=factory_identity,
        recipe_kwargs=recipe_kwargs)
    assert config.debug.seed == 29
    assert config.run_origin_identity_sha256 == origin.attestation().sha256
    assert verify_builder_entry_seal(config)

    changed_kwargs = dict(recipe_kwargs)
    changed_kwargs["debug_config"] = DebugConfig(seed=30)
    changed = build_verified_trainer_config(origin=origin,
        run_intent="same_run_resume", run_root=run_root,
        attestation=attestation, config_factory_selector=selector,
        config_factory_identity_sha256=factory_identity,
        recipe_kwargs=changed_kwargs)
    assert changed.rl_identity != config.rl_identity
    assert changed.entry_config_seal_sha256 != config.entry_config_seal_sha256

    mutated = replace(config, debug=replace(config.debug, seed=31))
    with pytest.raises(ValueError, match="full-config seal"):
        RLActionTrainer(mutated)


@pytest.mark.parametrize("debug_config", [None, DebugConfig(seed=None), DebugConfig(seed=-1)])
def test_weight_only_same_run_requires_explicit_nonnegative_seed(tmp_path, debug_config):
    """A weight-only origin has no training seed from which to derive DebugConfig.seed."""
    origin, attestation, selector, factory_identity, run_root, recipe_kwargs = (
        _fixture_weight_only_same_run(tmp_path))
    recipe_kwargs["debug_config"] = debug_config
    with pytest.raises(ValueError, match="explicit nonnegative DebugConfig.seed"):
        build_verified_trainer_config(origin=origin,
            run_intent="same_run_resume", run_root=run_root,
            attestation=attestation, config_factory_selector=selector,
            config_factory_identity_sha256=factory_identity,
            recipe_kwargs=recipe_kwargs)


@pytest.mark.parametrize("intent,context", [
    ("same_run_resume", None),
    ("new_run", {"step": 0, "journal_state": "ACTIVE"}),
])
def test_actual_manager_load_transaction_rejects_intent_context_mismatch(intent, context):
    manager = object.__new__(RLActionDurableCheckpointManager)
    manager.states = {"train_state": object()}
    manager._rl_run_intent = intent
    manager._rl_dataloader = SimpleNamespace(
        discover_resume_context=lambda *, trainer: context
    )
    with pytest.raises(ValueError, match="intent|same-run resume"):
        manager._load_transaction(-1)


@pytest.mark.parametrize("component", [
    "dataloader", "optimizer", "lr_scheduler", "training", "parallelism",
    "checkpoint", "tokenizer", "model_spec", "loss", "debug",
])
def test_runtime_constructor_rejects_any_post_builder_config_mutation(tmp_path, component):
    kwargs, _identity, _origin = _parts(tmp_path)
    config = build_rl_dcp_trainer_config(**kwargs)
    if component == "dataloader":
        config.dataloader.groups_per_window += 1
    elif component == "optimizer":
        config.optimizer.param_groups[0].optimizer_kwargs["lr"] = 2e-4
    elif component == "lr_scheduler":
        config.lr_scheduler.total_steps += 1
    elif component == "training":
        config.training.steps += 1
    elif component == "parallelism":
        config.parallelism.data_parallel_shard_degree = 2
    elif component == "checkpoint":
        config.checkpoint.run_intent = "same_run_resume"
    elif component == "tokenizer":
        original = config.tokenizer.asset_manifest
        config.tokenizer.asset_manifest = replace(original,
            selected_template=TemplateBinding(
                kind="standalone_jinja", source_file="chat_template.jinja",
                text_sha256="d" * 64))
    elif component == "model_spec":
        config.model_spec.model.logprob_chunk_tokens += 1
    elif component == "loss":
        config.loss = None
    elif component == "debug":
        config.debug.seed += 1
    with pytest.raises(ValueError, match="builder-issued full-config seal"):
        from yuformer_rl_ext.trainer import RLActionTrainer
        RLActionTrainer(config)


def test_direct_builder_rejects_changed_tokenizer_asset_bytes(tmp_path):
    kwargs, _identity, _origin = _parts(tmp_path)
    changed_root = tmp_path / "changed-tokenizer-assets"
    changed_root.mkdir()
    (changed_root / "tokenizer.json").write_bytes(b"different tokenizer bytes\n")
    (changed_root / "chat_template.jinja").write_bytes(b"{{ messages }}\n")
    kwargs["tokenizer_path"] = str(changed_root)
    with pytest.raises(ValueError, match="tokenizer asset files"):
        build_rl_dcp_trainer_config(**kwargs)


def test_hf_model_only_load_without_path_is_weight_only_origin(tmp_path):
    kwargs, identity, _origin = _parts(tmp_path)
    config = replace(kwargs["checkpoint_config"], initial_load_path=None,
                     initial_load_in_hf=True, initial_load_model_only=True)
    kwargs["checkpoint_config"] = config
    kwargs["rl_identity"] = identity
    assert build_rl_dcp_trainer_config(**kwargs).rl_identity == identity


def test_new_run_origin_cannot_reuse_old_recipe_identity(tmp_path):
    kwargs, identity, origin = _parts(tmp_path)
    kwargs["run_origin"] = replace(origin, initial_state_identity_sha256="d" * 64)
    with pytest.raises(ValueError, match="DCP checkpoint contract"):
        build_rl_dcp_trainer_config(**kwargs)


@pytest.mark.parametrize("backend", ["full_dtensor", "spmd_types"])
def test_direct_builder_rejects_unsupported_spmd_backend_before_recipe_checks(tmp_path, backend):
    kwargs, _identity, _origin = _parts(tmp_path)
    kwargs["parallelism_config"] = replace(
        kwargs["parallelism_config"], spmd_backend=backend)
    with pytest.raises(ValueError, match="RLTitanActor supports only spmd_backend=partial_dtensor"):
        build_rl_dcp_trainer_config(**kwargs)


@pytest.mark.parametrize("component", ["optimizer", "scheduler", "training", "parallelism", "checkpoint"])
def test_direct_builder_rejects_stale_identity_after_recipe_change(tmp_path, component):
    kwargs, _identity, _origin = _parts(tmp_path)
    if component == "optimizer":
        old = kwargs["optimizer_config"].param_groups[0]
        kwargs["optimizer_config"] = replace(kwargs["optimizer_config"], param_groups=[replace(
            old, optimizer_kwargs={**old.optimizer_kwargs, "lr": 2e-4})])
    elif component == "scheduler":
        kwargs["lr_scheduler_config"] = replace(kwargs["lr_scheduler_config"], total_steps=99)
    elif component == "training":
        kwargs["training_config"] = replace(kwargs["training_config"], steps=99)
    elif component == "parallelism":
        kwargs["parallelism_config"] = replace(kwargs["parallelism_config"], data_parallel_shard_degree=2)
    elif component == "checkpoint":
        kwargs["checkpoint_config"] = replace(kwargs["checkpoint_config"], keep_latest_k=3)
    else:
        raise AssertionError(component)
    with pytest.raises(ValueError):
        build_rl_dcp_trainer_config(**kwargs)


@pytest.mark.parametrize("field,alternate", [
    ("journal_factory", "yuformer_rl.objectives:grouped_advantages"),
    ("window_builder", "yuformer_rl.objectives:classify_reward_group"),
    ("candidate_provider", "yuformer_rl.objectives:classify_reward_group"),
    ("resume_context_factory", "yuformer_rl.objectives:grouped_advantages"),
    ("checkpoint_installer", "yuformer_rl.objectives:clipped_policy_loss"),
    ("actor_weight_digest_factory", "yuformer_rl.objectives:grouped_advantages"),
    ("worker_incarnation_provider", "yuformer_rl.objectives:clipped_policy_loss"),
])
def test_direct_builder_rejects_each_unattested_journal_selector(tmp_path, field, alternate):
    kwargs, _identity, _origin = _parts(tmp_path)
    kwargs["dataloader_config"] = replace(kwargs["dataloader_config"], **{field:alternate})
    with pytest.raises(ValueError, match="selectors differ"):
        build_rl_dcp_trainer_config(**kwargs)


@pytest.mark.parametrize("entry", [
    "unbound.module:override",
    ("unbound.module:override", {"target": "changed"}),
])
def test_builder_rejects_nonempty_torchtitan_override_before_deriving_identity(tmp_path, entry):
    kwargs, _identity, _origin = _parts(tmp_path)
    defaults = Trainer.Config()
    kwargs["base_config"] = replace(defaults, override=replace(defaults.override, imports=[entry]))
    with pytest.raises(ValueError, match="overrides"):
        build_rl_dcp_trainer_config(**kwargs)


def test_override_added_after_builder_is_rejected_at_trainer_entry(tmp_path):
    kwargs, _identity, _origin = _parts(tmp_path)
    config = build_rl_dcp_trainer_config(**kwargs)
    config.override.imports.append("unbound.module:override")
    with pytest.raises(ValueError, match="overrides"):
        _validate_no_rl_config_overrides(config)


def test_journal_loader_rejects_shadow_torchtitan_dataset_path(tmp_path):
    kwargs, _identity, _origin = _parts(tmp_path)
    kwargs["dataloader_config"] = replace(
        kwargs["dataloader_config"], dataset="text", dataset_path=str(tmp_path / "inputspec.json"))
    with pytest.raises(ValueError, match="dataset/input path"):
        build_rl_dcp_trainer_config(**kwargs)


@pytest.mark.parametrize("alter", ["relative_folder", "mismatched_loader_root", "invalid_load_step", "none_load_step"])
def test_direct_builder_rejects_checkpoint_path_and_load_step_mismatch(tmp_path, alter):
    kwargs, _identity, _origin = _parts(tmp_path)
    checkpoint = kwargs["checkpoint_config"]
    loader = kwargs["dataloader_config"]
    if alter == "relative_folder":
        kwargs["checkpoint_config"] = replace(checkpoint, folder="relative/run-output")
        kwargs["dataloader_config"] = replace(loader, checkpoint_root="relative/run-output")
    elif alter == "mismatched_loader_root":
        kwargs["dataloader_config"] = replace(loader, checkpoint_root=str(tmp_path / "different"))
    elif alter == "none_load_step":
        kwargs["checkpoint_config"] = replace(checkpoint, load_step=None)
    else:
        kwargs["checkpoint_config"] = replace(checkpoint, load_step=-2)
    with pytest.raises(ValueError):
        build_rl_dcp_trainer_config(**kwargs)


def test_selector_identity_distinguishes_attributes_in_same_module():
    a = _callable_source_sha("yuformer_rl.objectives:grouped_advantages", dependency_closure=())
    b = _callable_source_sha("yuformer_rl.objectives:classify_reward_group", dependency_closure=())
    assert a != b


def test_unclassified_path_field_fails_closed():
    @dataclass
    class FutureRecipeConfig:
        inputspec_path: str = "hidden-input.yaml"

    with pytest.raises(ValueError, match="unclassified path field"):
        _typed_config_identity(FutureRecipeConfig())


def _config_snapshot_gloo_worker(rank: int, world_size: int, init_file: str,
                                 fixture_root: str) -> None:
    dist.init_process_group(
        backend="gloo", init_method=f"file://{init_file}",
        rank=rank, world_size=world_size,
    )
    try:
        kwargs, _identity, _origin = _parts(Path(fixture_root))
        config = build_rl_dcp_trainer_config(**kwargs)
        seals = [None] * world_size
        dist.all_gather_object(seals, config.entry_config_seal_sha256)
        # A process-local seal is intentionally different after independent
        # imports. It must not leak into the stable rank-agreement snapshot.
        assert len(set(seals)) == world_size
        trainer_shell = SimpleNamespace(config=config)
        metadata = {"trainer_config": _trainer_config_snapshot(trainer_shell)}
        _collective_binding_agreement(
            metadata, None, device=torch.device("cpu"),
            process_group=dist.group.WORLD,
        )

        if rank == 0:
            config.optimizer.param_groups[0].optimizer_kwargs["lr"] = 2e-4
        with pytest.raises(ValueError, match="differs across DP ranks"):
            _collective_binding_agreement(
                {"trainer_config": _trainer_config_snapshot(trainer_shell)}, None,
                device=torch.device("cpu"), process_group=dist.group.WORLD,
            )

        if rank == 0:
            config.optimizer.param_groups[0].optimizer_kwargs["lr"] = 1e-4
            config.dataloader.window_builder = "yuformer_rl.objectives:classify_reward_group"
        with pytest.raises(ValueError, match="differs across DP ranks"):
            _collective_binding_agreement(
                {"trainer_config": _trainer_config_snapshot(trainer_shell)}, None,
                device=torch.device("cpu"), process_group=dist.group.WORLD,
            )
    finally:
        dist.destroy_process_group()


def test_typed_trainer_config_snapshot_agrees_across_independent_gloo_ranks(tmp_path):
    """Real typed Config, including ModelSpec callables, has stable rank bytes."""
    fixture_root = tmp_path / "shared-recipe-inputs"
    fixture_root.mkdir()
    tokenizer = fixture_root / "tokenizer-assets"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_bytes(b"fixture tokenizer bytes\n")
    (tokenizer / "chat_template.jinja").write_bytes(b"{{ messages }}\n")
    init_file = tmp_path / "gloo-config-init"
    mp.spawn(
        _config_snapshot_gloo_worker,
        args=(2, str(init_file), str(fixture_root)),
        nprocs=2,
        join=True,
    )


def test_typed_optimizer_tuple_config_binds_and_live_check_keeps_semantic_guards():
    """Tuple betas normalize once; LR/beta/decay mutations remain detectable."""
    optimizer_config = RLClockedGuardedOptimizers.Config(
        implementation="for-loop",
        param_groups=[ParamGroupConfig(
            pattern=r".*", optimizer_name="AdamW",
            optimizer_kwargs={
                "lr": 1e-4, "betas": (0.9, 0.95), "eps": 1e-8,
                "weight_decay": 0.01,
            },
        )],
    )
    raw = optimizer_config.to_dict()
    assert isinstance(raw["param_groups"][0]["optimizer_kwargs"]["betas"], tuple)
    bound = _typed_runtime_config(optimizer_config)
    frozen = _freeze(bound)
    assert bound["param_groups"][0]["optimizer_kwargs"]["betas"] == [0.9, 0.95]
    assert _thaw(frozen) == bound
    assert _validate_live_typed_runtime_config(
        optimizer_config, frozen, label="optimizer") == bound

    original = dict(optimizer_config.param_groups[0].optimizer_kwargs)
    for key, changed in (
        ("betas", (0.8, 0.95)),
        ("lr", 2e-4),
        ("weight_decay", 0.02),
    ):
        optimizer_config.param_groups[0].optimizer_kwargs[key] = changed
        with pytest.raises(ValueError, match="optimizer configuration changed after binding"):
            _validate_live_typed_runtime_config(
                optimizer_config, frozen, label="optimizer")
        optimizer_config.param_groups[0].optimizer_kwargs[key] = original[key]

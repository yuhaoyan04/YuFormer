"""Self-contained typed RL recipe builder for the K=1 DCP candidate.

The builder validates identities/configuration but does not instantiate a model,
open rollout data, or claim a qualified production prompt source.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import hashlib
import importlib
import inspect
import json
from pathlib import Path
from typing import Any

from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from yuformer_rl_ext.actor import RLTitanActor
from yuformer_rl_ext.model_registry import model_registry
from yuformer_rl_ext.native_runtime import ActionObjectiveConfig
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers
from yuformer_rl_ext.trainer import RLActionTrainer
from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader
from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager


def _file_sha(path: str | Path, *, limit: int = 16 << 20) -> str:
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError('source attestation file is missing, symlinked, or exceeds its bound')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _callable_source_sha(spec: str) -> str:
    if type(spec) is not str or ':' not in spec or len(spec.encode()) > 256:
        raise ValueError('source callable must use bounded module:attribute identity')
    module_name, attr = spec.split(':', 1)
    module = importlib.import_module(module_name)
    obj = getattr(module, attr)
    path = inspect.getsourcefile(obj) or getattr(module, '__file__', None)
    if path is None:
        raise ValueError('source callable has no inspectable source file')
    return _file_sha(path)


@dataclass(frozen=True, slots=True)
class RLSourceAttestation:
    schema: str
    prompt_release_id: str
    prompt_license_id: str
    verifier_contract_sha256: str
    reward_contract_sha256: str
    tokenizer_sha256: str
    template_sha256: str
    prompt_provider_sha256: str
    window_builder_sha256: str
    candidate_provider_sha256: str
    actor_source_sha256: str
    model_config_sha256: str
    sampler_contract_sha256: str

    @property
    def sha256(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()


def build_source_attestation(*, prompt_release_id: str, prompt_license_id: str,
        verifier_contract_sha256: str, reward_contract_sha256: str,
        tokenizer_path: str, template_path: str, prompt_provider: str,
        window_builder: str, candidate_provider: str, actor_source_path: str,
        model_config_path: str, sampler_contract_sha256: str) -> RLSourceAttestation:
    ids = (verifier_contract_sha256,reward_contract_sha256,sampler_contract_sha256)
    if any(type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value)
            for value in ids):
        raise ValueError('verifier/reward/sampler identities must be lowercase SHA256')
    if not prompt_release_id or len(prompt_release_id.encode()) > 256:
        raise ValueError('prompt release identity is required and bounded')
    if not prompt_license_id or len(prompt_license_id.encode()) > 128:
        raise ValueError('prompt license identity is required and bounded')
    return RLSourceAttestation(
        schema='yuformer-rl-source-attestation-v1',
        prompt_release_id=prompt_release_id, prompt_license_id=prompt_license_id,
        verifier_contract_sha256=verifier_contract_sha256,
        reward_contract_sha256=reward_contract_sha256,
        tokenizer_sha256=_file_sha(tokenizer_path), template_sha256=_file_sha(template_path),
        prompt_provider_sha256=_callable_source_sha(prompt_provider),
        window_builder_sha256=_callable_source_sha(window_builder),
        candidate_provider_sha256=_callable_source_sha(candidate_provider),
        actor_source_sha256=_file_sha(actor_source_path),
        model_config_sha256=_file_sha(model_config_path),
        sampler_contract_sha256=sampler_contract_sha256,
    )


def build_rl_dcp_trainer_config(*, preset: str, model_config_path: str,
        tokenizer_path: str, attestation: RLSourceAttestation, rl_identity: str,
        source_identity: str, dcp_checkpoint_contract_sha256: str,
        dataloader_config: JournalActionWindowDataLoader.Config,
        optimizer_config: RLClockedGuardedOptimizers.Config,
        lr_scheduler_config, training_config, parallelism_config,
        checkpoint_config: RLActionDurableCheckpointManager.Config,
        action_objective: ActionObjectiveConfig | None = None,
        base_config: Trainer.Config | None = None) -> RLActionTrainer.Config:
    """Build exact RL owners from TT defaults/explicit typed hardware recipe.

    ``base_config`` may supply hardware/logging overrides, but its model, loss,
    loader, optimizer and checkpoint owners are never reused. This is a callable
    production construction path rather than a transformation of an SFT config.
    """
    if base_config is not None and not isinstance(base_config, Trainer.Config):
        raise TypeError('base_config must be a typed TorchTitan Trainer.Config')
    defaults = base_config or Trainer.Config()
    values: dict[str, Any] = {item.name: getattr(defaults, item.name) for item in fields(Trainer.Config)}
    if getattr(dataloader_config, '_owner', None) is not JournalActionWindowDataLoader:
        raise TypeError('DCP recipe requires the v4 journal action-window dataloader owner')
    if getattr(optimizer_config, '_owner', None) is not RLClockedGuardedOptimizers:
        raise TypeError('DCP recipe requires RLClockedGuardedOptimizers')
    if getattr(checkpoint_config, '_owner', None) is not RLActionDurableCheckpointManager:
        raise TypeError('DCP recipe requires RLActionDurableCheckpointManager')
    if checkpoint_config.async_mode != 'disabled' or checkpoint_config.interval != 1:
        raise ValueError('K=1 recipe requires synchronous checkpoint after every update')
    if not checkpoint_config.enable_first_step_checkpoint or checkpoint_config.last_save_model_only:
        raise ValueError('full RL baseline and final checkpoint are mandatory')
    if source_identity != attestation.sha256:
        raise ValueError('window source identity must be derived from the complete source attestation')
    if dataloader_config.builder_attestation_sha256 != attestation.sha256:
        raise ValueError('loader source-attestation digest differs from the actual builder attestation')
    if dataloader_config.dcp_checkpoint_contract_sha256 != dcp_checkpoint_contract_sha256:
        raise ValueError('loader DCP contract differs from the configured journal contract')
    if checkpoint_config.builder_attestation_sha256 != attestation.sha256:
        raise ValueError('checkpoint manager source-attestation digest differs from the builder')
    if checkpoint_config.dcp_checkpoint_contract_sha256 != dcp_checkpoint_contract_sha256:
        raise ValueError('checkpoint manager DCP contract differs from the configured journal contract')
    if dataloader_config.window_source_identity != source_identity:
        raise ValueError('loader and trainer source identities differ')
    if _file_sha(model_config_path) != attestation.model_config_sha256:
        raise ValueError('model config file changed after source attestation')
    actor_path = inspect.getsourcefile(RLTitanActor)
    if actor_path is None or _file_sha(actor_path) != attestation.actor_source_sha256:
        raise ValueError('actual RLTitanActor source changed after source attestation')
    if _file_sha(tokenizer_path) != attestation.tokenizer_sha256:
        raise ValueError('tokenizer changed after source attestation')
    model_spec: ModelSpec = model_registry(preset, model_config_path)
    if model_spec.model._owner is not RLTitanActor:
        raise TypeError('RL model registry did not resolve the production RLTitanActor owner')
    values.update(
        model_spec=model_spec,
        tokenizer=defaults.tokenizer,
        dataloader=dataloader_config,
        optimizer=optimizer_config,
        lr_scheduler=lr_scheduler_config,
        training=replace(training_config, disable_cuda_graphs=True),
        parallelism=parallelism_config,
        checkpoint=checkpoint_config,
        loss=CrossEntropyLoss.Config(),
        validator=replace(defaults.validator, enable=False),
        hf_assets_path=str(Path(tokenizer_path).parent),
    )
    objective = action_objective or ActionObjectiveConfig()
    expected_rl_identity = hashlib.sha256(json.dumps({
        'schema':'yuformer-rl-run-identity-v1',
        'source_attestation_sha256':attestation.sha256,
        'model_config_sha256':attestation.model_config_sha256,
        'objective':asdict(objective),
    }, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if rl_identity != expected_rl_identity:
        raise ValueError('rl_identity must be derived from source attestation, model config, and objective')
    return RLActionTrainer.Config(**values, rl_identity=rl_identity,
        window_source_identity=source_identity, action_objective=objective)

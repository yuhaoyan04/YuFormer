"""Self-contained typed RL recipe builder for the K=1 DCP candidate.

The builder validates identities/configuration but does not instantiate a model,
open rollout data, or claim a qualified production prompt source.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from enum import Enum
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optimizer.lr_scheduler import LRSchedulersContainer
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config.configs import DebugConfig, ParallelismConfig, TrainingConfig
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from yuformer_rl_ext.actor import RLTitanActor
from yuformer_rl_ext.model_registry import model_registry
from yuformer_rl_ext.native_runtime import ActionObjectiveConfig
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers
from yuformer_rl_ext.trainer import RLActionTrainer
from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader
from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager
from yuformer_rl_ext.rl_config_seal import issue_builder_entry_seal
from yuformer_model.config import ModelConfig
from yuformer_rl_ext.rl_tokenizer_assets import (
    BoundRLTokenizer, TemplateBinding, TokenizerAssetFile,
    TokenizerAssetManifest,
)


def _file_sha(path: str | Path, *, limit: int = 16 << 20) -> str:
    path = Path(path)
    if type(limit) is not int or limit < 1:
        raise ValueError('file hash limit must be a positive byte count')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError('source attestation input must be a bounded regular file')
        h = hashlib.sha256()
        total = 0
        while block := os.read(fd, min(1 << 20, limit + 1 - total)):
            total += len(block)
            if total > limit:
                raise ValueError('source attestation input grew beyond its byte limit')
            h.update(block)
        after = os.fstat(fd)
        before_identity = (before.st_dev, before.st_ino, before.st_size,
            before.st_mtime_ns, before.st_ctime_ns)
        after_identity = (after.st_dev, after.st_ino, after.st_size,
            after.st_mtime_ns, after.st_ctime_ns)
        if before_identity != after_identity or total != before.st_size:
            raise ValueError('source attestation input changed while being hashed')
        return h.hexdigest()
    finally:
        os.close(fd)


def _selector_source_identity(spec: str) -> str:
    if type(spec) is not str or ':' not in spec or len(spec.encode()) > 256:
        raise ValueError('source callable must use bounded module:attribute identity')
    module_name, attr = spec.split(':', 1)
    if not module_name or not attr:
        raise ValueError('source callable selector is malformed')
    module = importlib.import_module(module_name)
    obj = getattr(module, attr)
    if not callable(obj):
        raise TypeError('source selector does not resolve to a callable')
    path = inspect.getsourcefile(obj) or getattr(module, '__file__', None)
    if path is None:
        raise ValueError('source callable has no inspectable source file')
    return _canonical_sha256({
        'selector':spec,
        'object_qualname':getattr(obj, '__qualname__', type(obj).__qualname__),
        'module_source_sha256':_file_sha(getattr(module, '__file__')),
        'object_source_sha256':_file_sha(path),
    })


def _callable_source_sha(spec: str, *, dependency_closure: Sequence[str]) -> str:
    if not isinstance(dependency_closure, (tuple, list)) or len(dependency_closure) > 16:
        raise ValueError('source dependency closure must be an explicit list of at most 16 selectors')
    if any(type(item) is not str for item in dependency_closure) or len(set(dependency_closure)) != len(dependency_closure):
        raise ValueError('source dependency selectors must be unique strings')
    return _canonical_sha256({
        'selected_callable':_selector_source_identity(spec),
        'declared_dependency_closure':[
            {'selector':item, 'identity_sha256':_selector_source_identity(item)}
            for item in sorted(dependency_closure)
        ],
        'closure_contract':'explicit-declared-dependencies-v1',
    })


_COMMON_LOADER_SELECTOR_FIELDS = (
    'journal_factory', 'window_builder', 'candidate_provider',
    'resume_context_factory', 'actor_weight_digest_factory',
)
_LOADER_SELECTOR_FIELDS_BY_MODE = {
    'legacy_callbacks': _COMMON_LOADER_SELECTOR_FIELDS + (
        'checkpoint_installer', 'worker_incarnation_provider',
    ),
    'owned_pool': _COMMON_LOADER_SELECTOR_FIELDS + ('sampler_pool_factory',),
}


def _loader_selector_manifest_json(selectors: Mapping[str, str],
        dependency_closures: Mapping[str, Sequence[str]], *, sampler_mode: str) -> str:
    if type(sampler_mode) is not str or sampler_mode not in _LOADER_SELECTOR_FIELDS_BY_MODE:
        raise ValueError('attestation requires explicit legacy_callbacks or owned_pool sampler mode')
    fields_for_mode = _LOADER_SELECTOR_FIELDS_BY_MODE[sampler_mode]
    if not isinstance(selectors, Mapping) or set(selectors) != set(fields_for_mode):
        raise ValueError('attestation selector set does not exactly match the explicit sampler mode')
    if not isinstance(dependency_closures, Mapping) or set(dependency_closures) != set(fields_for_mode):
        raise ValueError('loader dependency closure must explicitly name every loader selector')
    entries = []
    for field_name in fields_for_mode:
        selector = selectors[field_name]
        deps = dependency_closures[field_name]
        entries.append({
            'field':field_name,
            'selector':selector,
            'dependencies':list(deps) if isinstance(deps, (tuple, list)) else deps,
            'source_sha256':_callable_source_sha(selector, dependency_closure=deps),
        })
    payload = {'schema':'yuformer-rl-loader-selector-attestation-v3',
        'sampler_mode':sampler_mode,'entries':entries}
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _parse_loader_selector_manifest(raw: str) -> tuple[str, dict[str, str], dict[str, tuple[str, ...]]]:
    if type(raw) is not str or len(raw.encode()) > 32_768:
        raise ValueError('loader selector manifest must be a bounded canonical JSON string')
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError('loader selector manifest is malformed JSON') from exc
    if (type(payload) is not dict or set(payload) != {'schema','sampler_mode','entries'}
            or payload.get('schema') != 'yuformer-rl-loader-selector-attestation-v3'
            or payload.get('sampler_mode') not in _LOADER_SELECTOR_FIELDS_BY_MODE
            or type(payload.get('entries')) is not list):
        raise ValueError('loader selector manifest schema is invalid')
    sampler_mode = payload['sampler_mode']
    fields_for_mode = _LOADER_SELECTOR_FIELDS_BY_MODE[sampler_mode]
    if len(payload['entries']) != len(fields_for_mode):
        raise ValueError('loader selector manifest field count differs from sampler mode')
    selectors: dict[str, str] = {}
    closures: dict[str, tuple[str, ...]] = {}
    for expected, entry in zip(fields_for_mode, payload['entries'], strict=True):
        if type(entry) is not dict or set(entry) != {'field','selector','dependencies','source_sha256'}:
            raise ValueError('loader selector manifest entry has an invalid schema')
        if entry['field'] != expected or type(entry['selector']) is not str:
            raise ValueError('loader selector manifest order or selector is invalid')
        deps = entry['dependencies']
        digest = entry['source_sha256']
        if (type(deps) is not list or len(deps) > 16 or any(type(v) is not str for v in deps)
                or len(set(deps)) != len(deps)):
            raise ValueError('loader selector dependencies must be a bounded unique string list')
        if type(digest) is not str or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('loader selector source identity must be lowercase SHA256')
        selectors[expected] = entry['selector']
        closures[expected] = tuple(deps)
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if canonical != raw:
        raise ValueError('loader selector manifest must use canonical JSON serialization')
    return sampler_mode, selectors, closures


@dataclass(frozen=True, slots=True)
class RunOriginAttestation:
    """Stable origin metadata preserved across later full-state resumes.

    This structure is not itself a trusted producer. Production callers must
    supply it from the separately verified seed/checkpoint attestation path.
    """
    schema: str
    origin_kind: str
    initial_state_identity_sha256: str
    evidence_manifest_sha256: str
    verification_contract_sha256: str

    def __post_init__(self):
        if self.schema != 'yuformer-rl-run-origin-v1':
            raise ValueError('unsupported run-origin attestation schema')
        if self.origin_kind not in {'fresh_initialization','weight_only_new_run'}:
            raise ValueError('run origin must describe fresh initialization or a weight-only new run')
        for name in ('initial_state_identity_sha256','evidence_manifest_sha256','verification_contract_sha256'):
            value = getattr(self, name)
            if type(value) is not str or len(value) != 64 or any(char not in '0123456789abcdef' for char in value):
                raise ValueError(f'{name} must be a verified lowercase SHA256')

    @property
    def sha256(self) -> str:
        return _canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class RLSourceAttestation:
    schema: str
    sampler_mode: str
    prompt_release_id: str
    prompt_license_id: str
    verifier_contract_sha256: str
    reward_contract_sha256: str
    verifier_source_sha256: str
    reward_source_sha256: str
    tokenizer_sha256: str
    template_sha256: str
    prompt_provider_sha256: str
    window_builder_sha256: str
    candidate_provider_sha256: str
    actor_source_sha256: str
    model_config_sha256: str
    sampler_contract_sha256: str
    runtime_source_closure_sha256: str
    loader_selector_manifest_json: str
    tokenizer_asset_manifest_json: str

    def __post_init__(self):
        if self.schema != 'yuformer-rl-source-attestation-v6':
            raise ValueError('unsupported RL source-attestation schema')
        if (type(self.sampler_mode) is not str
                or self.sampler_mode not in _LOADER_SELECTOR_FIELDS_BY_MODE):
            raise ValueError('source attestation requires an explicit supported sampler mode')
        if (type(self.prompt_release_id) is not str or not self.prompt_release_id
                or len(self.prompt_release_id.encode()) > 256):
            raise ValueError('prompt release identity is required and bounded')
        if (type(self.prompt_license_id) is not str or not self.prompt_license_id
                or len(self.prompt_license_id.encode()) > 128):
            raise ValueError('prompt license identity is required and bounded')
        for item in fields(self):
            if item.name.endswith('_sha256'):
                value = getattr(self, item.name)
                if type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                    raise ValueError(f'{item.name} must be a lowercase SHA256')
        manifest_mode, _selectors, _closures = _parse_loader_selector_manifest(self.loader_selector_manifest_json)
        if manifest_mode != self.sampler_mode:
            raise ValueError('source-attestation sampler mode differs from its loader selector manifest')
        entries = json.loads(self.loader_selector_manifest_json)['entries']
        by_name = {entry['field']:entry['source_sha256'] for entry in entries}
        if (self.window_builder_sha256 != by_name['window_builder']
                or self.candidate_provider_sha256 != by_name['candidate_provider']):
            raise ValueError('legacy builder/candidate source hashes differ from the bound loader selectors')
        tokenizer_manifest = _tokenizer_manifest_from_json(self.tokenizer_asset_manifest_json)
        if (self.tokenizer_sha256 != tokenizer_manifest.sha256
                or self.template_sha256 != _template_identity_sha256(tokenizer_manifest)):
            raise ValueError('tokenizer/template identities differ from the bound asset manifest')

    @property
    def sha256(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()


def build_source_attestation(*, prompt_release_id: str, prompt_license_id: str,
        verifier_contract_sha256: str, reward_contract_sha256: str,
        verifier: str, reward: str,
        verifier_dependencies: Sequence[str], reward_dependencies: Sequence[str],
        tokenizer_asset_root: str, prompt_provider: str,
        prompt_provider_dependencies: Sequence[str],
        sampler_mode: str,
        loader_selectors: Mapping[str, str],
        loader_selector_dependencies: Mapping[str, Sequence[str]], actor_source_path: str,
        model_config_path: str, sampler_contract_sha256: str) -> RLSourceAttestation:
    ids = (verifier_contract_sha256,reward_contract_sha256,sampler_contract_sha256)
    if any(type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value)
            for value in ids):
        raise ValueError('verifier/reward/sampler identities must be lowercase SHA256')
    if not prompt_release_id or len(prompt_release_id.encode()) > 256:
        raise ValueError('prompt release identity is required and bounded')
    if not prompt_license_id or len(prompt_license_id.encode()) > 128:
        raise ValueError('prompt license identity is required and bounded')
    tokenizer_manifest = TokenizerAssetManifest.scan(tokenizer_asset_root)
    tokenizer_manifest_json = _tokenizer_manifest_json(tokenizer_manifest)
    loader_manifest = _loader_selector_manifest_json(loader_selectors,
        loader_selector_dependencies, sampler_mode=sampler_mode)
    loader_hashes = {entry['field']:entry['source_sha256']
                     for entry in json.loads(loader_manifest)['entries']}
    return RLSourceAttestation(
        schema='yuformer-rl-source-attestation-v6', sampler_mode=sampler_mode,
        prompt_release_id=prompt_release_id, prompt_license_id=prompt_license_id,
        verifier_contract_sha256=verifier_contract_sha256,
        reward_contract_sha256=reward_contract_sha256,
        verifier_source_sha256=_callable_source_sha(verifier, dependency_closure=verifier_dependencies),
        reward_source_sha256=_callable_source_sha(reward, dependency_closure=reward_dependencies),
        tokenizer_sha256=tokenizer_manifest.sha256,
        template_sha256=_template_identity_sha256(tokenizer_manifest),
        prompt_provider_sha256=_callable_source_sha(prompt_provider, dependency_closure=prompt_provider_dependencies),
        window_builder_sha256=loader_hashes['window_builder'],
        candidate_provider_sha256=loader_hashes['candidate_provider'],
        actor_source_sha256=_file_sha(actor_source_path),
        model_config_sha256=_file_sha(model_config_path),
        sampler_contract_sha256=sampler_contract_sha256,
        runtime_source_closure_sha256=_runtime_source_closure_sha256(),
        loader_selector_manifest_json=loader_manifest,
        tokenizer_asset_manifest_json=tokenizer_manifest_json,
    )


_RUNTIME_SOURCE_MODULES = (
    'yuformer_model',
    'yuformer_model.attention',
    'yuformer_model.config',
    'yuformer_model.layers',
    'yuformer_model.model',
    'yuformer_model.transformer',
    'yuformer_rl.durable_rollouts',
    'yuformer_rl.objectives',
    'yuformer_rl.policy_queue',
    'yuformer_rl.online_training',
    'yuformer_rl.tensor_cached_sampler',
    'yuformer_rl.cached_policy',
    'yuformer_rl.schema4_sampler_worker',
    'yuformer_rl.schema4_sampler_pool',
    'yuformer_rl.schema4_shadow_dcp_installer',
    'yuformer_rl.schema4_shadow_dcp_stage',
    'yuformer_ext',
    'yuformer_ext.parallelize',
    'yuformer_ext.model',
    'yuformer_rl_ext.actor',
    'yuformer_rl_ext.actor_input_validation',
    'yuformer_rl_ext.rl_tokenizer_assets',
    'yuformer_rl_ext.rl_config_seal',
    'yuformer_rl_ext.model_registry',
    'yuformer_rl_ext.native_runtime',
    'yuformer_rl_ext.rl_clocked_optim',
    'yuformer_rl_ext.trainer',
    'yuformer_rl_ext.journal_action_windows',
    'yuformer_rl_ext.rl_rng_checkpoint',
    'yuformer_rl_ext.rl_dcp_checkpoint',
    'torchtitan.trainer',
    'torchtitan.config.configs',
    'torchtitan.components.optimizer.optimizer',
    'torchtitan.components.optimizer.lr_scheduler',
    'torchtitan.components.checkpointer.base',
    'torchtitan.components.checkpointer.dcp',
    'torchtitan.components.tokenizer',
    'torchtitan.components.loss',
    'torchtitan.protocols.model_spec',
)


def _runtime_source_closure_sha256() -> str:
    modules = {}
    for module_name in _RUNTIME_SOURCE_MODULES:
        module = importlib.import_module(module_name)
        source_path = getattr(module, '__file__', None)
        if source_path is None:
            raise ValueError(f'RL runtime source module has no file: {module_name}')
        modules[module_name] = _file_sha(source_path)
    modules['yuformer_rl_ext.rl_dcp_recipe'] = _file_sha(__file__)
    return _canonical_sha256({'schema':'yuformer-rl-runtime-source-closure-v1','modules':modules})


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _tokenizer_manifest_json(manifest: TokenizerAssetManifest) -> str:
    if not isinstance(manifest, TokenizerAssetManifest):
        raise TypeError('RL recipe requires a typed tokenizer asset manifest')
    return json.dumps(manifest.identity_dict(), sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False)


def _tokenizer_manifest_from_json(raw: str) -> TokenizerAssetManifest:
    if type(raw) is not str or len(raw.encode()) > 32_768:
        raise ValueError('tokenizer semantic manifest must be a bounded JSON string')
    try:
        payload = json.loads(raw)
        template = payload['selected_template']
        manifest = TokenizerAssetManifest(
            schema_version=payload['schema_version'],
            backend_strategy=payload['backend_strategy'],
            files=tuple(TokenizerAssetFile(**item) for item in payload['files']),
            selected_template=None if template is None else TemplateBinding(**template),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('tokenizer semantic manifest is invalid') from exc
    if _tokenizer_manifest_json(manifest) != raw:
        raise ValueError('tokenizer semantic manifest must be canonical JSON')
    return manifest


def _template_identity_sha256(manifest: TokenizerAssetManifest) -> str:
    selected = manifest.selected_template
    return (_canonical_sha256({'selected_template':None}) if selected is None
            else _canonical_sha256({'kind':selected.kind,'source_file':selected.source_file,
                                    'text_sha256':selected.text_sha256}))


def _json_config_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _json_config_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Enum):
        return _json_config_value(value.value)
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise TypeError('recipe config mappings must use string keys')
        return {key: _json_config_value(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_json_config_value(item) for item in value]
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError('non-finite float in RL recipe config')
        return value
    raise TypeError(f'unsupported RL recipe config value type: {type(value).__module__}.{type(value).__qualname__}')


def _typed_config_identity(config: Any, *, exclude: frozenset[str] = frozenset(),
        exclude_path_fields: frozenset[str] = frozenset(),
        content_path_fields: frozenset[str] = frozenset()) -> dict[str, Any]:
    if not is_dataclass(config) or isinstance(config, type):
        raise TypeError('run recipe requires actual typed TorchTitan Config dataclasses')
    names = {item.name for item in fields(config)}
    if exclude & exclude_path_fields or exclude & content_path_fields or exclude_path_fields & content_path_fields:
        raise ValueError('a typed config field cannot have multiple identity treatments')
    if not (exclude | exclude_path_fields | content_path_fields) <= names:
        raise ValueError('identity policy names a field absent from this typed config')
    values = {}
    for item in fields(config):
        name = item.name
        if name in exclude:
            continue
        value = getattr(config, name)
        if name in content_path_fields:
            if value in (None, ''):
                values[name] = None
            elif not isinstance(value, (str, Path)):
                raise TypeError(f'{name} must be a path string or Path')
            else:
                values[name] = {'content_sha256': _file_sha(value)}
        elif name in exclude_path_fields:
            if value not in (None, '') and not isinstance(value, (str, Path)):
                raise TypeError(f'{name} must be a path string or Path')
        elif isinstance(value, Path) or name.endswith(('_path','_folder','_dir')):
            raise ValueError(f'unclassified path field in typed run recipe: {name}')
        else:
            values[name] = _json_config_value(value)
    return {'config_type':f'{type(config).__module__}.{type(config).__qualname__}', 'values':values}


_CHECKPOINT_OPERATIONAL_FIELDS = frozenset({
    'initial_load_model_only','initial_load_in_hf',
    'initial_load_in_hf_quantized','load_step','exclude_from_loading','run_intent',
})


def _run_origin_payload(run_origin: RunOriginAttestation) -> dict[str, str]:
    if not isinstance(run_origin, RunOriginAttestation):
        raise TypeError('run identity requires a RunOriginAttestation from a trusted producer')
    return asdict(run_origin)


def _validate_operational_load(checkpoint_config, dataloader_config,
        run_origin: RunOriginAttestation) -> str:
    # TorchTitan may discover a checkpoint in ``folder`` before it considers
    # initial_load_path. New runs therefore require an absent folder. Same-run
    # resume is a separate intent; the actual DCP manager must resolve a
    # journal-selected complete generation before the training loop proceeds.
    folder = checkpoint_config.folder
    if type(folder) is not str or not folder:
        raise ValueError('RL checkpoint output folder must be a nonempty path')
    folder_path = Path(folder)
    if not folder_path.is_absolute() or os.path.normpath(folder) != folder:
        raise ValueError('RL checkpoint output folder must be an absolute normalized path')
    if dataloader_config.checkpoint_root != folder:
        raise ValueError('journal checkpoint_root must exactly match the absolute TorchTitan checkpoint folder')
    run_intent = getattr(checkpoint_config, 'run_intent', None)
    if run_intent not in {'new_run', 'same_run_resume'}:
        raise ValueError('RL checkpoint config requires explicit new_run or same_run_resume intent')
    folder_exists = folder_path.exists() or folder_path.is_symlink()
    if run_intent == 'new_run' and folder_exists:
        # The trusted launcher reserves and creates the run directory before
        # workers rebuild their own process-local Trainer.Config.  Permit only
        # the single canonical origin record in that reserved empty directory;
        # checkpoint/journal contents make this a refusal.
        try:
            entries = {entry.name for entry in folder_path.iterdir()}
            origin_file = folder_path / 'rl-origin-manifest.json'
            publisher_lock = folder_path / '.rl-origin-manifest.json.publication.lock'
            reserved_entries = {
                'rl-origin-manifest.json',
                '.rl-origin-manifest.json.publication.lock',
            }
            lock_info = publisher_lock.lstat() if publisher_lock.exists() else None
            reserved_empty = (not folder_path.is_symlink() and folder_path.is_dir()
                and entries == reserved_entries
                and not origin_file.is_symlink() and origin_file.is_file()
                and lock_info is not None and stat.S_ISREG(lock_info.st_mode)
                and lock_info.st_nlink == 1 and not publisher_lock.is_symlink())
        except OSError:
            reserved_empty = False
        if not reserved_empty:
            raise ValueError('new RL run output must be absent or contain only its reserved origin manifest')
    if run_intent == 'same_run_resume' and (
            not folder_exists or folder_path.is_symlink() or not folder_path.is_dir()):
        raise ValueError('same-run resume requires an existing real checkpoint directory')
    path = checkpoint_config.initial_load_path
    if path is not None and (type(path) is not str or not path):
        raise ValueError('initial_load_path must be None or a nonempty string')
    for name in ('initial_load_model_only','initial_load_in_hf','initial_load_in_hf_quantized'):
        if type(getattr(checkpoint_config, name)) is not bool:
            raise ValueError(f'{name} must be bool')
    # TorchTitan uses -1 as its documented "latest checkpoint" sentinel.
    if type(checkpoint_config.load_step) is not int or checkpoint_config.load_step < -1:
        raise ValueError('load_step must be -1 (latest) or a nonnegative integer')
    if checkpoint_config.exclude_from_loading not in (None, [], ()):
        raise ValueError('partial state loading is unsupported for RL run identity')
    if run_intent == 'same_run_resume':
        if (path is not None or checkpoint_config.initial_load_model_only
                or checkpoint_config.initial_load_in_hf
                or checkpoint_config.initial_load_in_hf_quantized):
            raise ValueError('same-run resume must load only the existing native checkpoint in its output folder')
        return 'same_run_resume'
    hf_load = bool(checkpoint_config.initial_load_in_hf or checkpoint_config.initial_load_in_hf_quantized)
    if hf_load and not checkpoint_config.initial_load_model_only:
        raise ValueError('HF initial loads must be declared model-only new-run starts')
    if hf_load or (path is not None and checkpoint_config.initial_load_model_only):
        action = 'weight_only_start'
    elif path is not None:
        action = 'full_state_resume'
    else:
        if checkpoint_config.initial_load_model_only:
            raise ValueError('model-only loading requires an explicit path or HF source')
        action = 'fresh_start'
    if action == 'fresh_start' and run_origin.origin_kind != 'fresh_initialization':
        raise ValueError('fresh start requires fresh-initialization run-origin evidence')
    if action == 'weight_only_start' and run_origin.origin_kind != 'weight_only_new_run':
        raise ValueError('model-only/HF start requires a weight-only new-run origin attestation')
    # A full-state restore inherits the stable origin descriptor persisted by
    # the existing run. The current path and load mode are operational inputs,
    # not the origin identity.
    return action


def derive_dcp_checkpoint_contract_sha256(*, source_identity: str, checkpoint_config,
        run_origin: RunOriginAttestation) -> str:
    payload = {
        'schema':'yuformer-rl-dcp-contract-v4',
        'source_identity':source_identity,
        'run_origin':_run_origin_payload(run_origin),
        'checkpoint_config':_typed_config_identity(checkpoint_config,
            exclude=_CHECKPOINT_OPERATIONAL_FIELDS | frozenset({
                'dcp_checkpoint_contract_sha256','builder_attestation_sha256'}),
            exclude_path_fields=frozenset({'folder','initial_load_path'})),
    }
    return _canonical_sha256(payload)


def require_recipe_identity(actual: str, expected: str, *, label: str) -> None:
    if (type(actual) is not str or len(actual) != 64
            or any(char not in '0123456789abcdef' for char in actual)
            or actual != expected):
        raise ValueError(f'{label} does not match the derived RL recipe identity')


def derive_rl_identity(*, attestation: RLSourceAttestation, preset: str,
        objective: ActionObjectiveConfig, dcp_checkpoint_contract_sha256: str,
        run_origin: RunOriginAttestation, optimizer_config,
        lr_scheduler_config, training_config, parallelism_config,
        dataloader_config, checkpoint_config, execution_configs: Mapping[str, Any]) -> str:
    if not isinstance(attestation, RLSourceAttestation):
        raise TypeError('run identity requires the complete RLSourceAttestation')
    if not isinstance(objective, ActionObjectiveConfig):
        raise TypeError('run identity requires the typed native action objective')
    if type(preset) is not str or not preset:
        raise ValueError('model preset identity is required')
    payload = {
        'schema':'yuformer-rl-run-identity-v3',
        'source_attestation_sha256':attestation.sha256,
        'runtime_source_closure_sha256':attestation.runtime_source_closure_sha256,
        'model':{'preset':preset,'config_sha256':attestation.model_config_sha256},
        'objective':_json_config_value(objective),
        'dcp_checkpoint_contract_sha256':dcp_checkpoint_contract_sha256,
        'run_origin':_run_origin_payload(run_origin),
        'optimizer':_typed_config_identity(optimizer_config),
        'lr_scheduler':_typed_config_identity(lr_scheduler_config),
        'training':_typed_config_identity(training_config),
        'parallelism':_typed_config_identity(parallelism_config, content_path_fields=frozenset({'pipeline_parallel_schedule_csv'})),
        'dataloader':_typed_config_identity(dataloader_config,
            exclude_path_fields=frozenset({'checkpoint_root','dataset_path'})),
        'checkpoint':_typed_config_identity(checkpoint_config,
            exclude=_CHECKPOINT_OPERATIONAL_FIELDS | frozenset({
                'dcp_checkpoint_contract_sha256','builder_attestation_sha256'}),
            exclude_path_fields=frozenset({'folder','initial_load_path'})),
        'execution':_json_config_value(execution_configs),
    }
    return _canonical_sha256(payload)


def require_rl_parallelism_backend(parallelism_config):
    """Validate the actor's supported backend before deriving IDs and seals."""
    if getattr(parallelism_config, "spmd_backend", None) != "partial_dtensor":
        raise ValueError("RLTitanActor supports only spmd_backend=partial_dtensor; full_dtensor/spmd_types are not admitted")


def build_rl_dcp_trainer_config(*, preset: str, model_config_path: str,
        tokenizer_path: str, attestation: RLSourceAttestation, rl_identity: str | None,
        source_identity: str, dcp_checkpoint_contract_sha256: str,
        run_origin: RunOriginAttestation,
        dataloader_config: JournalActionWindowDataLoader.Config,
        optimizer_config: RLClockedGuardedOptimizers.Config,
        lr_scheduler_config, training_config, parallelism_config,
        debug_config: DebugConfig | None = None,
        checkpoint_config: RLActionDurableCheckpointManager.Config,
        action_objective: ActionObjectiveConfig | None = None,
        base_config: Trainer.Config | None = None) -> RLActionTrainer.Config:
    """Build exact RL owners from TT defaults/explicit typed hardware recipe.

    ``base_config`` may supply hardware/logging overrides, but its model, loss,
    loader, optimizer and checkpoint owners are never reused. This is a callable
    typed construction path rather than a transformation of an SFT config.
    This function is not a qualified production launcher: its run-origin
    attestation must come from a separately verified producer, which is not
    integrated in this candidate.
    """
    if base_config is not None and not isinstance(base_config, Trainer.Config):
        raise TypeError('base_config must be a typed TorchTitan Trainer.Config')
    defaults = base_config or Trainer.Config()
    # TorchTitan applies these after this builder has assembled the tree.
    # They can retarget arbitrary component fields or execute imported code,
    # so this recipe version admits no override imports or per-target kwargs.
    if defaults.override.imports:
        raise ValueError('RL full-recipe identity does not admit TorchTitan config overrides')
    values: dict[str, Any] = {item.name: getattr(defaults, item.name) for item in fields(Trainer.Config)}
    if getattr(dataloader_config, '_owner', None) is not JournalActionWindowDataLoader:
        raise TypeError('DCP recipe requires the v4 journal action-window dataloader owner')
    attested_mode, attested_selectors, selector_dependencies = _parse_loader_selector_manifest(
        attestation.loader_selector_manifest_json)
    if (type(dataloader_config.sampler_mode) is not str
            or dataloader_config.sampler_mode != attestation.sampler_mode
            or dataloader_config.sampler_mode != attested_mode):
        raise ValueError('journal loader sampler mode differs from source/run attestation')
    if attested_mode == 'legacy_callbacks':
        if dataloader_config.sampler_pool_factory or dataloader_config.sampler_pool_config_json:
            raise ValueError('legacy_callbacks recipe refuses owned_pool fields')
    elif dataloader_config.checkpoint_installer or dataloader_config.worker_incarnation_provider:
        raise ValueError('owned_pool recipe refuses legacy callback fields')
    fields_for_mode = _LOADER_SELECTOR_FIELDS_BY_MODE[attested_mode]
    actual_selectors = {name:getattr(dataloader_config, name) for name in fields_for_mode}
    if actual_selectors != attested_selectors:
        raise ValueError('journal loader callable selectors differ from the source attestation')
    if _loader_selector_manifest_json(actual_selectors, selector_dependencies,
            sampler_mode=attested_mode) != attestation.loader_selector_manifest_json:
        raise ValueError('a journal loader callable or declared dependency changed after attestation')
    if getattr(optimizer_config, '_owner', None) is not RLClockedGuardedOptimizers:
        raise TypeError('DCP recipe requires RLClockedGuardedOptimizers')
    if getattr(checkpoint_config, '_owner', None) is not RLActionDurableCheckpointManager:
        raise TypeError('DCP recipe requires RLActionDurableCheckpointManager')
    if dataloader_config.dataset or dataloader_config.dataset_path is not None:
        raise ValueError('journal action-window loader cannot carry a TorchTitan dataset/input path')
    if not isinstance(lr_scheduler_config, LRSchedulersContainer.Config):
        raise TypeError('DCP recipe requires the typed TorchTitan LR scheduler config')
    if not isinstance(training_config, TrainingConfig):
        raise TypeError('DCP recipe requires the typed TorchTitan training config')
    if debug_config is None:
        resolved_debug_config = defaults.debug
    elif type(debug_config) is not DebugConfig:
        raise TypeError('DCP recipe requires the typed TorchTitan DebugConfig')
    else:
        resolved_debug_config = debug_config
    if not isinstance(parallelism_config, ParallelismConfig):
        raise TypeError('DCP recipe requires the typed TorchTitan parallelism config')
    require_rl_parallelism_backend(parallelism_config)
    if checkpoint_config.async_mode != 'disabled' or checkpoint_config.interval != 1:
        raise ValueError('K=1 recipe requires synchronous checkpoint after every update')
    if not checkpoint_config.enable or checkpoint_config.load_only:
        raise ValueError('RL recipe requires enabled full-state load/save checkpointing')
    if not checkpoint_config.enable_first_step_checkpoint or checkpoint_config.last_save_model_only:
        raise ValueError('full RL baseline and final checkpoint are mandatory')
    if source_identity != attestation.sha256:
        raise ValueError('window source identity must be derived from the complete source attestation')
    if attestation.runtime_source_closure_sha256 != _runtime_source_closure_sha256():
        raise ValueError('RL runtime/source closure changed after source attestation')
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
    # Parse the selected preset now, while this is still config-only. Model
    # construction/parameter allocation remains the launcher's later step.
    ModelConfig.from_preset(preset, Path(model_config_path))
    actor_path = inspect.getsourcefile(RLTitanActor)
    if actor_path is None or _file_sha(actor_path) != attestation.actor_source_sha256:
        raise ValueError('actual RLTitanActor source changed after source attestation')
    tokenizer_manifest = TokenizerAssetManifest.scan(tokenizer_path)
    if _tokenizer_manifest_json(tokenizer_manifest) != attestation.tokenizer_asset_manifest_json:
        raise ValueError('tokenizer asset files or selected template differ from source attestation')
    if (isinstance(defaults.tokenizer, BoundRLTokenizer.Config)
            and defaults.tokenizer.asset_manifest != tokenizer_manifest):
        raise ValueError('base tokenizer manifest differs from the source-attested tokenizer assets')
    delegate_tokenizer_config = (
        defaults.tokenizer.delegate_config
        if isinstance(defaults.tokenizer, BoundRLTokenizer.Config)
        else defaults.tokenizer
    )
    if not isinstance(delegate_tokenizer_config, HuggingFaceTokenizer.Config):
        raise TypeError('RL recipe requires the pinned TorchTitan HuggingFaceTokenizer.Config delegate')
    bound_tokenizer_config = BoundRLTokenizer.Config(
        asset_manifest=tokenizer_manifest,
        delegate_config=delegate_tokenizer_config,
    )
    _validate_operational_load(checkpoint_config, dataloader_config, run_origin)
    expected_dcp_contract = derive_dcp_checkpoint_contract_sha256(
        source_identity=source_identity, checkpoint_config=checkpoint_config,
        run_origin=run_origin)
    require_recipe_identity(dcp_checkpoint_contract_sha256, expected_dcp_contract,
        label='DCP checkpoint contract')
    objective = action_objective or ActionObjectiveConfig()
    resolved_training_config = replace(training_config, disable_cuda_graphs=True)
    execution_configs = {
        'activation_checkpoint':_typed_config_identity(defaults.activation_checkpoint),
        'compile':_typed_config_identity(defaults.compile),
        'comm':_typed_config_identity(defaults.comm,
            exclude_path_fields=frozenset({'save_traces_folder'})),
        'debug':_typed_config_identity(resolved_debug_config,
            exclude_path_fields=frozenset({'save_config_file'})),
        'metrics':_typed_config_identity(defaults.metrics,
            exclude_path_fields=frozenset({'save_tb_folder'})),
        'profiler':_typed_config_identity(defaults.profiler,
            exclude_path_fields=frozenset({'save_traces_folder','save_memory_snapshot_folder'})),
        'tokenizer':_typed_config_identity(bound_tokenizer_config),
        'validator':_typed_config_identity(replace(defaults.validator, enable=False)),
    }
    execution_configs['override'] = _typed_config_identity(defaults.override)
    expected_rl_identity = derive_rl_identity(
        attestation=attestation, preset=preset, objective=objective,
        dcp_checkpoint_contract_sha256=expected_dcp_contract, run_origin=run_origin,
        optimizer_config=optimizer_config, lr_scheduler_config=lr_scheduler_config,
        training_config=resolved_training_config, parallelism_config=parallelism_config,
        dataloader_config=dataloader_config, checkpoint_config=checkpoint_config,
        execution_configs=execution_configs)
    if rl_identity is not None:
        require_recipe_identity(rl_identity, expected_rl_identity, label='rl_identity')
    resolved_rl_identity = expected_rl_identity
    model_spec: ModelSpec = model_registry(preset, model_config_path)
    if model_spec.model._owner is not RLTitanActor:
        raise TypeError('RL model registry did not resolve the production RLTitanActor owner')
    values.update(
        model_spec=model_spec,
        tokenizer=bound_tokenizer_config,
        debug=resolved_debug_config,
        dataloader=dataloader_config,
        optimizer=optimizer_config,
        lr_scheduler=lr_scheduler_config,
        training=resolved_training_config,
        parallelism=parallelism_config,
        checkpoint=checkpoint_config,
        loss=CrossEntropyLoss.Config(),
        validator=replace(defaults.validator, enable=False),
        override=replace(defaults.override, imports=[]),
        hf_assets_path=str(Path(tokenizer_path)),
    )
    config = RLActionTrainer.Config(**values, rl_identity=resolved_rl_identity,
        window_source_identity=source_identity, action_objective=objective,
        run_origin_identity_sha256=run_origin.sha256)
    # Stable run identity deliberately excludes operational paths and load
    # intent. This process-local seal instead covers the full typed returned
    # config, including paths, model-spec callables, tokenizer, loss, and
    # optimizer/checkpoint values. It is checked once before TT construction.
    return replace(config, entry_config_seal_sha256=issue_builder_entry_seal(config))

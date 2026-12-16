"""K=1 synchronous RL DCP transaction manager candidate.

This candidate is deliberately strict: async DCP and non-manifest-bound
installers are refused. It extends the real YuFormer/TorchTitan checkpointer;
it is not a GPU/1.52B qualification claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import uuid

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torchtitan.components.checkpointer.dcp import AsyncMode
from torchtitan.tools import filesystem
from torchtitan.tools.utils import GarbageCollection
from yuformer_ext.checkpoint import DurableFileSystemWriter

from yuformer_rl.durable_rollouts import canonical
from yuformer_rl_ext.rl_rng_checkpoint import RLActionCheckpointManager

_MARKER = 'rl-dcp-complete.json'


class DCPShardInstallerUnavailable(RuntimeError):
    """No actual manifest-bound native DCP shard reader is configured."""


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _manifest(generation: Path, *, generation_id: str, step: int) -> dict:
    files = []
    for path in sorted(p for p in generation.rglob('*') if p.is_file() and p.name != _MARKER):
        rel = path.relative_to(generation).as_posix()
        if rel.startswith('../') or path.is_symlink():
            raise ValueError('checkpoint generation contains a symlink or escaping file')
        files.append({'path': rel, 'size_bytes': path.stat().st_size, 'sha256': _sha_file(path)})
    if not any(item['path'] == '.metadata' for item in files):
        raise ValueError('native DCP generation has no completed .metadata')
    body = {'schema': 'rl-native-dcp-manifest-v1', 'generation_id': generation_id,
        'trainer_step': step, 'files': files}
    return {**body, 'manifest_sha256': hashlib.sha256(canonical(body)).hexdigest()}


def _publish_marker(generation: Path, manifest: dict) -> str:
    marker = {'schema': 'rl-native-dcp-complete-v1',
        'generation_id': manifest['generation_id'], 'trainer_step': manifest['trainer_step'],
        'manifest_sha256': manifest['manifest_sha256']}
    raw = canonical(marker)
    target = generation / _MARKER
    # Keep the incomplete publication file outside the hashed generation. A
    # crash after link(target) but before unlink(partial) must not add an
    # unexpected file to the manifest that the marker just sealed.
    partial = generation.parent / f'.{generation.name}.{_MARKER}.{uuid.uuid4().hex}.partial'
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, 'wb', closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(fd)
    os.link(partial, target, follow_symlinks=False)
    _fsync_dir(generation)
    partial.unlink()
    _fsync_dir(generation.parent)
    return hashlib.sha256(raw).hexdigest()


def _verify_generation(generation: Path, context: dict) -> tuple[dict, str]:
    marker_path = generation / _MARKER
    if marker_path.is_symlink() or not marker_path.is_file():
        raise ValueError('selected journal generation lacks an RL completion marker')
    marker_size = marker_path.stat().st_size
    if marker_size <= 0 or marker_size > 4096:
        raise ValueError('RL completion marker has an invalid size')
    marker_raw = marker_path.read_bytes()
    marker = json.loads(marker_raw)
    if not isinstance(marker, dict) or canonical(marker) != marker_raw:
        raise ValueError('RL completion marker is not in canonical byte encoding')
    manifest = _manifest(generation, generation_id=context['generation_id'], step=context['step'])
    if (marker != {'schema': 'rl-native-dcp-complete-v1',
            'generation_id': context['generation_id'], 'trainer_step': context['step'],
            'manifest_sha256': manifest['manifest_sha256']}
            or manifest['manifest_sha256'] != context['manifest_sha256']):
        raise ValueError('DCP generation manifest/marker differs from the journal head')
    marker_sha = hashlib.sha256(marker_raw).hexdigest()
    pinned_marker_sha = context.get('marker_sha256')
    if context.get('journal_state') == 'RECOVERABLE_MARKER':
        # A crash may leave a complete marker before its journal commit. It can
        # be adopted only when the journal has no prior byte pin; never replace
        # an existing marker identity during recovery.
        if pinned_marker_sha is not None and pinned_marker_sha != marker_sha:
            raise ValueError('recoverable DCP marker differs from its existing journal byte pin')
    elif (not isinstance(pinned_marker_sha, str) or len(pinned_marker_sha) != 64
            or any(char not in '0123456789abcdef' for char in pinned_marker_sha)
            or pinned_marker_sha != marker_sha):
        raise ValueError('DCP marker bytes differ from the journal-pinned marker SHA256')
    return manifest, marker_sha


class RLActionDurableCheckpointManager(RLActionCheckpointManager):
    """Strict K=1 synchronous DCP manager wired to schema-v4 window source."""

    @dataclass(kw_only=True, slots=True)
    class Config(RLActionCheckpointManager.Config):
        dcp_checkpoint_contract_sha256: str = ''
        builder_attestation_sha256: str = ''
        run_intent: str = ''
        run_origin_kind: str = ''
        run_origin_manifest_sha256: str = ''
        expected_parent_weight_sha256_by_rank_json: str = '{}'

    def dcp_save(self, state_dict, checkpoint_id, async_mode,
                 enable_garbage_collection=False, to_hf=False):
        """Use bounded per-item staging for synchronous native RL DCP only.

        The async and HF paths retain the inherited YuFormer behavior. This
        keeps the RL generation/marker transaction in the outer _save path;
        it changes only the native synchronous writer's file grouping.
        """
        if to_hf or async_mode != AsyncMode.DISABLED:
            return super().dcp_save(
                state_dict, checkpoint_id, async_mode,
                enable_garbage_collection=enable_garbage_collection,
                to_hf=to_hf,
            )
        writer = DurableFileSystemWriter(checkpoint_id, single_file_per_rank=False)
        result = dcp.save(state_dict, checkpoint_id=checkpoint_id, storage_writer=writer)
        if enable_garbage_collection:
            GarbageCollection.collect('GC collection invoked by checkpointer.')
        return result

    def __init__(self, config, *, dataloader, **kwargs):
        if config.async_mode != 'disabled':
            raise ValueError('RL DCP bridge v1 is synchronous K=1; async DCP is not qualified')
        if config.interval != 1 or not config.enable_first_step_checkpoint:
            raise ValueError('RL DCP bridge requires a full step-0 baseline and checkpoint after every update')
        for name in ('dcp_checkpoint_contract_sha256', 'builder_attestation_sha256'):
            if not isinstance(getattr(config, name), str) or len(getattr(config, name)) != 64:
                raise ValueError(f'{name} must be a source-bound SHA256')
        if config.run_intent not in {'new_run', 'same_run_resume'}:
            raise ValueError('RL DCP manager requires explicit new_run or same_run_resume intent')
        if config.run_origin_kind not in {'fresh_initialization', 'weight_only_new_run'}:
            raise ValueError('RL DCP manager requires a producer-issued run-origin kind')
        if (type(config.run_origin_manifest_sha256) is not str
                or len(config.run_origin_manifest_sha256) != 64
                or any(c not in '0123456789abcdef' for c in config.run_origin_manifest_sha256)):
            raise ValueError('RL DCP manager requires the canonical run-origin manifest SHA256')
        try:
            expected_parent = json.loads(config.expected_parent_weight_sha256_by_rank_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError('expected parent weight digests must be canonical JSON') from exc
        if (not isinstance(expected_parent, dict)
                or json.dumps(expected_parent, sort_keys=True, separators=(',', ':'))
                != config.expected_parent_weight_sha256_by_rank_json
                or any(type(rank) is not str or not rank.isdigit()
                    or type(digest) is not str or len(digest) != 64
                    or any(c not in '0123456789abcdef' for c in digest)
                    for rank, digest in expected_parent.items())):
            raise ValueError('parent weight digest map must be canonical rank-indexed SHA256 JSON')
        if config.run_origin_kind == 'fresh_initialization' and expected_parent:
            raise ValueError('fresh initialization cannot carry parent weight digests')
        if config.run_origin_kind == 'weight_only_new_run':
            world = getattr(dataloader, 'dp_world_size', None)
            expected_ranks = {str(rank) for rank in range(world)} if type(world) is int and world > 0 else set()
            if not expected_ranks or set(expected_parent) != expected_ranks:
                raise ValueError('weight-only start requires one verified expected model digest per DP rank')
        if not config.enable or config.load_only:
            raise ValueError('RL DCP manager requires enabled full-state load/save capability')
        if not callable(getattr(dataloader, 'discover_resume_context', None)):
            raise TypeError('RL DCP manager requires the schema-v4 ActionWindowDataLoader')
        self._rl_dataloader = dataloader
        self._rl_run_intent = config.run_intent
        self._rl_run_origin_kind = config.run_origin_kind
        self._rl_run_origin_manifest_sha256 = config.run_origin_manifest_sha256
        self._rl_expected_parent_weight_sha256_by_rank = expected_parent
        # TorchTitan's parent checkpointer does not retain the Config object.
        # Save the already-validated candidate-owned attestation before calling
        # super().__init__; bootstrap must not read a nonexistent self.config.
        self._rl_builder_attestation_sha256 = config.builder_attestation_sha256
        self._selected_resume_context = None
        self._save_generation_id = None
        self._save_generation_path = None
        super().__init__(config=config, dataloader=dataloader, **kwargs)
        dataloader.checkpoint_root = self.folder

    def _create_checkpoint_id(self, step: int, folder: str = '') -> str:
        generation_id = self._save_generation_id
        if generation_id is None and self._selected_resume_context is not None:
            generation_id = self._selected_resume_context['generation_id']
        if generation_id is None:
            return super()._create_checkpoint_id(step, folder)
        base = folder or self.folder
        return filesystem.join(base, 'generation-' + generation_id)

    def _find_load_step(self, folder: str = '') -> int:
        if self._selected_resume_context is not None:
            return self._selected_resume_context['step']
        return super()._find_load_step(folder)

    def _states_to_load(self, model_only: bool):
        if self._selected_resume_context is not None:
            # A committed RL baseline at step zero is full state; TT's stock
            # step==0 model-only rule is only for external model seeds.
            return super()._states_to_load(False)
        return super()._states_to_load(model_only)

    def _poison(self):
        super()._poison()
        self._rl_dataloader._rl_bridge_terminal = True

    def _load(self, step: int = -1) -> bool:
        """Poison this Trainer on every restore/reconciliation failure."""
        try:
            return self._load_transaction(step)
        except BaseException:
            # Native DCP may already have mutated model/optimizer tensors before
            # a post-load verifier raises. Reuse is forbidden; the supervisor
            # owns process-level abort/restart when peer ranks are still active.
            self._poison()
            raise

    def _load_transaction(self, step: int = -1) -> bool:
        trainer = self.states.get('train_state')
        context = self._rl_dataloader.discover_resume_context(trainer=trainer)
        # This branch is reached by the actual public BaseCheckpointManager.load
        # path whenever checkpointing is enabled. It prevents an intended
        # same-run resume from falling through to external-seed bootstrap when
        # the journal has no committed complete generation, and prevents a new
        # run from inheriting a journal that appeared after builder validation.
        if self._rl_run_intent == 'same_run_resume' and context is None:
            raise ValueError('same-run resume has no journal-selected complete RL checkpoint')
        if self._rl_run_intent == 'new_run' and context is not None:
            raise ValueError('new-run intent found an existing RL journal checkpoint head')
        if context is None and any(path.is_dir() and (path / '.metadata').is_file()
                for path in Path(self.folder).glob('step-*')):
            raise ValueError('legacy/non-RL step checkpoints cannot be resumed without a matching schema-v4 journal head')
        if context is not None and step not in (-1, context['step']):
            raise ValueError('explicit load_step differs from the journal-selected complete RL generation')
        if context is not None:
            context = dict(context)
            context['generation_path'] = str(Path(self.folder) / ('generation-' + context['generation_id']))
            generation = Path(context['generation_path'])
            local_error = None
            manifest = marker_sha = None
            try:
                manifest, marker_sha = _verify_generation(generation, context)
            except (KeyboardInterrupt, SystemExit):
                self._poison()
                raise
            except BaseException as exc:
                local_error = exc
            self._collective_error(local_error)
            context['manifest'] = manifest
            context['marker_sha256'] = marker_sha
            if context.get('journal_state') == 'RECOVERABLE_MARKER':
                tx = context['journal'].dcp_checkpoint_transaction(context['transaction_id'])
                self._rl_dataloader._resume_journal = context['journal']
                rank = dist.get_rank(self.pg) if dist.is_available() and dist.is_initialized() else 0
                recovery_error = None
                if rank == 0:
                    try:
                        self._rl_dataloader.commit_dcp_marker(
                            manifest=manifest, marker_sha256=marker_sha,
                            actor_weight_sha256=tx['actor_weight_sha'],
                        )
                    except (KeyboardInterrupt, SystemExit):
                        self._poison()
                        raise
                    except BaseException as exc:
                        recovery_error = exc
                self._collective_error(recovery_error)
                if dist.is_available() and dist.is_initialized():
                    dist.barrier(group=self.pg)
                context = context['journal'].active_dcp_resume_context()
                context.update({'journal': self._rl_dataloader._resume_journal,
                    'generation_path': str(generation), 'journal_state': 'INSTALL_PENDING',
                    'manifest': manifest, 'marker_sha256': marker_sha,
                    'saved_journal_epoch': json.loads(tx['source_state']).get('journal_epoch'),
                    'window_source_identity': trainer.config.window_source_identity})
            self._selected_resume_context = dict(context)
        try:
            loaded = super()._load(step)
            if context is None:
                # External PT/model-only import or fresh initialization. Bind a
                # new run at cursor 0 and commit a complete RL baseline before
                # exposing the first dispatch window.
                if self._rl_run_origin_kind == 'weight_only_new_run':
                    local_error = None
                    try:
                        if not loaded:
                            raise ValueError('verified weight-only parent checkpoint did not load')
                        rank = self._rl_dataloader.dp_rank
                        expected = self._rl_expected_parent_weight_sha256_by_rank[str(rank)]
                        actual = self._rl_dataloader.actor_weight_digest_factory(trainer=trainer)
                        if actual != expected:
                            raise ValueError('loaded model shard differs from verified parent weight digest')
                    except (KeyboardInterrupt, SystemExit):
                        self._poison()
                        raise
                    except BaseException as exc:
                        local_error = exc
                    self._collective_error(local_error)
                generation_id = self._new_generation_id()
                local_error = None
                try:
                    self._rl_dataloader.bootstrap_external_seed(
                        trainer, generation_id=generation_id,
                        builder_attestation_sha256=self._rl_builder_attestation_sha256,
                    )
                except (KeyboardInterrupt, SystemExit):
                    self._poison()
                    raise
                except BaseException as exc:
                    local_error = exc
                self._collective_error(local_error)
                self._save_generation_id = generation_id
                self._save_generation_path = Path(self._create_checkpoint_id(0))
                if not self._save(0, last_step=False):
                    raise RuntimeError('required RL step-0 baseline was not saved')
                return True
            local_error = None
            verified = None
            try:
                verified = _verify_generation(Path(context['generation_path']), context)
            except (KeyboardInterrupt, SystemExit):
                self._poison()
                raise
            except BaseException as exc:
                local_error = exc
            self._collective_error(local_error)
            context = {**context, 'marker_verified': True,
                'manifest': verified[0], 'manifest_sha256': verified[0]['manifest_sha256'],
                'marker_sha256': verified[1], 'window_source_identity': trainer.config.window_source_identity,
                'saved_journal_epoch': context['saved_journal_epoch']}
            local_error = None
            try:
                self._rl_dataloader.bind_after_restore(trainer, verified_resume_context=context)
            except (KeyboardInterrupt, SystemExit):
                self._poison()
                raise
            except BaseException as exc:
                local_error = exc
            self._collective_error(local_error)
            if context['journal_state'] not in ('ACTIVE', 'BOUND_IDLE'):
                self._finish_install(context['transaction_id'], context)
            return loaded
        except BaseException:
            self._poison()
            raise
        finally:
            self._selected_resume_context = None

    def _collective_error(self, local_error):
        world = dist.get_world_size(self.pg) if dist.is_available() and dist.is_initialized() else 1
        rows = [None] * world
        packet = None if local_error is None else type(local_error).__name__
        if world == 1:
            rows[0] = packet
        else:
            dist.all_gather_object(rows, packet, group=self.pg)
        if any(value is not None for value in rows):
            raise RuntimeError('RL DCP bridge preflight failed on at least one rank: ' +
                ','.join(sorted({value for value in rows if value is not None}))) from local_error

    def _new_generation_id(self) -> str:
        rank = dist.get_rank(self.pg) if dist.is_available() and dist.is_initialized() else 0
        packet = [hashlib.sha256(uuid.uuid4().bytes).hexdigest() if rank == 0 else None]
        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(packet, src=0, group=self.pg)
        value = packet[0]
        if not isinstance(value, str) or len(value) != 64:
            raise RuntimeError('coordinator failed to agree on one unique DCP generation ID')
        return value

    def _save(self, curr_step: int, last_step: bool = False) -> bool:
        """Make every failed post-update save terminal for this Trainer."""
        try:
            return self._save_transaction(curr_step, last_step=last_step)
        except BaseException:
            # The optimizer may already have changed live state. Even a failure
            # before DCP starts must not let the outer Trainer continue from a
            # step that has no durable journal/checkpoint pair.
            self._poison()
            raise

    def _save_transaction(self, curr_step: int, last_step: bool = False) -> bool:
        trainer = self.states.get('train_state')
        source = self._rl_dataloader
        if self._poisoned or getattr(trainer, '_rl_terminal', False):
            raise RuntimeError('RL checkpoint bridge is terminal')
        if not source.checkpoint_save_allowed():
            raise RuntimeError('full RL DCP save is forbidden for UNBOUND_TEMPLATE source state')
        generation_id = self._save_generation_id or self._new_generation_id()
        local_error = None
        actor_sha = None
        try:
            actor_sha = source.actor_weight_sha256()
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            local_error = exc
        self._collective_error(local_error)
        world = dist.get_world_size(self.pg) if dist.is_available() and dist.is_initialized() else 1
        hashes = [None] * world
        if world == 1:
            hashes[0] = actor_sha
        else:
            dist.all_gather_object(hashes, actor_sha, group=self.pg)
        if len(set(hashes)) != 1:
            raise RuntimeError('all ranks disagree on the canonical global actor weight digest')
        local_error = None
        try:
            source.prepare_checkpoint_write(generation_id=generation_id, trainer_step=curr_step,
                actor_weight_sha256=actor_sha)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            local_error = exc
        self._collective_error(local_error)
        if dist.is_available() and dist.is_initialized():
            dist.barrier(group=self.pg)
        self._save_generation_id = generation_id
        self._save_generation_path = Path(self._create_checkpoint_id(curr_step))
        try:
            if self._save_generation_path.exists():
                raise FileExistsError('DCP generation directories are immutable and cannot be overwritten')
            # This candidate intentionally permits synchronous DCP only. A
            # Future/staging completion is never accepted as durable.
            completed = super()._save(curr_step, last_step=last_step)
            if not completed:
                raise RuntimeError('RL DCP bridge requires a complete save for every optimizer step')
            if not self._save_generation_path.is_dir():
                raise RuntimeError('TorchTitan returned from save without the generation directory')
            if dist.is_available() and dist.is_initialized():
                dist.barrier(group=self.pg)
            result = [None]
            rank = dist.get_rank(self.pg) if dist.is_available() and dist.is_initialized() else 0
            local_error = None
            if rank == 0:
                try:
                    manifest = _manifest(self._save_generation_path, generation_id=generation_id, step=curr_step)
                    marker_sha = _publish_marker(self._save_generation_path, manifest)
                    transaction_id = source.commit_dcp_marker(manifest=manifest, marker_sha256=marker_sha,
                        actor_weight_sha256=actor_sha)
                    result[0] = {'transaction_id': transaction_id, 'manifest': manifest,
                        'marker_sha256': marker_sha, 'generation_path': str(self._save_generation_path)}
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException as exc:
                    local_error = exc
                    result[0] = {'error': type(exc).__name__}
            if dist.is_available() and dist.is_initialized():
                dist.broadcast_object_list(result, src=0, group=self.pg)
            packet = result[0]
            if not isinstance(packet, dict) or packet.get('error'):
                raise RuntimeError('coordinator failed to verify/commit the completed DCP marker') from local_error
            self._finish_install(packet['transaction_id'], packet)
            return True
        except BaseException:
            self._poison()
            raise
        finally:
            self._save_generation_id = None
            self._save_generation_path = None

    def _finish_install(self, transaction_id: str, context: dict) -> None:
        source = self._rl_dataloader
        installer = getattr(source, 'checkpoint_installer', None)
        if not callable(installer):
            raise DCPShardInstallerUnavailable(
                'checkpoint is durable but dispatch remains fenced: no native DCP shard installer is configured'
            )
        rank = dist.get_rank(self.pg) if dist.is_available() and dist.is_initialized() else 0
        result = [None]
        local_error = None
        if rank == 0:
            try:
                acknowledgements = installer(
                    transaction_id=transaction_id,
                    generation_path=context['generation_path'],
                    manifest=context.get('manifest'),
                    checkpoint_manifest_sha256=(context.get('manifest_sha256')
                        or (context.get('manifest') or {}).get('manifest_sha256')),
                )
                if not isinstance(acknowledgements, dict):
                    raise TypeError('native DCP installer must return one structured ACK per worker')
                source.record_install_acknowledgements(transaction_id, acknowledgements)
                source.activate_dcp_transaction(transaction_id)
                result[0] = {'ok': True}
            except (KeyboardInterrupt, SystemExit):
                self._poison()
                raise
            except BaseException as exc:
                local_error = exc
                result[0] = {'ok': False, 'error': type(exc).__name__}
        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(result, src=0, group=self.pg)
        if not isinstance(result[0], dict) or result[0].get('ok') is not True:
            raise RuntimeError('manifest-bound DCP worker install failed; dispatch remains fenced') from local_error

    def _purge_stale_checkpoints(self):
        # DCP `.metadata` is not an RL completion marker. GC is a separate
        # transaction that must retain the prior active generation.
        return None

    def _close(self):
        if getattr(self, 'save_future', None) is not None or getattr(self, 'staging_future', None) is not None:
            self._poison()
            raise RuntimeError('unexpected async DCP future in synchronous RL bridge')
        return super()._close()

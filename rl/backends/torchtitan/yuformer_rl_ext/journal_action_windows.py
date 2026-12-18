"""Schema-v4 DCP source state and pre-step ActionUpdateWindow adapter.

The journal must be opened by the post-restore supervisor with the exact
structured worker ACKs. This adapter does not create a policy head or copy model
weights. It is local-storage, single-node DP orchestration only.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch.distributed as dist
from torchtitan.components.dataloader import BaseDataLoader

from yuformer_rl.durable_rollouts import RolloutJournal, canonical, digest
from yuformer_rl_ext.native_distributed_update import ActionMicrobatch
from yuformer_rl_ext.trainer import ActionUpdateWindow

_SAMPLER_MODES = frozenset({'legacy_callbacks', 'owned_pool'})


@dataclass(kw_only=True, slots=True)
class JournalWindowBuilder:
    """Explicit callable wrapper for trusted prompt/template packer code."""
    function: Callable[..., tuple[ActionMicrobatch, ...]]

    def __call__(self, **kwargs):
        return self.function(**kwargs)


class JournalActionWindowDataLoader(BaseDataLoader):
    """Use the real schema-v4 journal before TorchTitan's outer step.

    A builder owns prompt rendering and actor-input packing. It receives only
    selected complete groups plus a global manifest and must return exactly the
    configured number of native ActionMicrobatches for this rank.
    ``sampler_mode`` explicitly selects callback or owned-pool semantics.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        sampler_mode: str = ''
        window_source_identity: str = ""
        journal_factory: str = ""
        window_builder: str = ""
        candidate_provider: str = ""
        groups_per_window: int = 8
        gradient_accumulation_steps: int = 1
        ready_timeout_seconds: float = 180.0
        poll_interval_seconds: float = 0.1
        resume_context_factory: str = ''
        checkpoint_installer: str = ''
        actor_weight_digest_factory: str = ''
        worker_incarnation_provider: str = ''
        sampler_pool_factory: str = ''
        sampler_pool_config_json: str = ''
        builder_attestation_sha256: str = ''
        dcp_checkpoint_contract_sha256: str = ''
        checkpoint_root: str = ''

        def build(self, *, dp_world_size, dp_rank, **kwargs):
            if type(self.sampler_mode) is not str or self.sampler_mode not in _SAMPLER_MODES:
                raise ValueError('sampler_mode must explicitly be legacy_callbacks or owned_pool')
            if not self.journal_factory or not self.window_builder or not self.candidate_provider:
                raise ValueError('schema-v4 loader requires trusted journal, candidate, and window-builder factories')
            if (not self.resume_context_factory or not self.actor_weight_digest_factory):
                raise ValueError('schema-v4 loader requires resume and actor digest factories')
            if (not isinstance(self.builder_attestation_sha256, str) or len(self.builder_attestation_sha256) != 64
                    or not isinstance(self.dcp_checkpoint_contract_sha256, str)
                    or len(self.dcp_checkpoint_contract_sha256) != 64):
                raise ValueError('schema-v4 loader requires builder-attestation and DCP contract SHA256 values')
            journal_factory = _load_callable(self.journal_factory)
            builder = JournalWindowBuilder(function=_load_callable(self.window_builder))
            candidate_provider = _load_callable(self.candidate_provider)
            resume_context_factory = _load_callable(self.resume_context_factory)
            actor_weight_digest_factory = _load_callable(self.actor_weight_digest_factory)
            sampler_pool = None
            if self.sampler_mode == 'legacy_callbacks':
                if self.sampler_pool_factory or self.sampler_pool_config_json:
                    raise ValueError('legacy_callbacks refuses owned_pool factory/config fields')
                if not self.checkpoint_installer or not self.worker_incarnation_provider:
                    raise ValueError('legacy_callbacks requires explicit installer and worker-incarnation selectors')
                checkpoint_installer = _load_callable(self.checkpoint_installer)
                worker_incarnation_provider = _load_callable(self.worker_incarnation_provider)
            else:
                if self.checkpoint_installer or self.worker_incarnation_provider:
                    raise ValueError('owned_pool refuses legacy installer/incarnation callback selectors')
                if not self.sampler_pool_factory or not self.sampler_pool_config_json:
                    raise ValueError('owned_pool requires a typed sampler process-pool factory/config')
                if len(self.sampler_pool_config_json.encode()) > 32768:
                    raise ValueError('typed sampler pool config exceeds 32 KiB')
                sampler_pool_factory = _load_callable(self.sampler_pool_factory)
                sampler_pool = sampler_pool_factory(self.sampler_pool_config_json)
                if not callable(getattr(sampler_pool, 'worker_incarnations', None)) or not callable(
                        getattr(sampler_pool, 'install_checkpoint', None)):
                    raise TypeError('sampler pool factory returned an invalid typed owner')
                pool_config = getattr(sampler_pool, 'config', None)
                cuda_full152 = (getattr(pool_config, 'install_mode', None) == 'cuda_full152_v1'
                    and getattr(pool_config, 'trainer_topology_variant', None) == 'hsdp2x4_cuda_child_v1'
                    and getattr(pool_config, 'trainer_dp_world_size', None) == 8)
                if cuda_full152:
                    if (dp_world_size != 8 or dp_rank not in range(8)):
                        raise ValueError('CUDA full152 owned_pool requires exact HSDP2x4 DP8')
                elif (dp_world_size != 1
                        or getattr(pool_config, 'trainer_dp_world_size', None) != 1):
                    raise ValueError('default owned_pool remains limited to one trainer DP rank')
                checkpoint_installer = sampler_pool.install_checkpoint
                worker_incarnation_provider = sampler_pool.worker_incarnations
            # The factory must defer opening/ACK until it can bind the restored
            # trainer policy. The source binds it from RLActionTrainer below.
            return JournalActionWindowDataLoader(
                sampler_mode=self.sampler_mode,
                journal_factory=journal_factory, window_builder=builder,
                candidate_provider=candidate_provider,
                window_source_identity=self.window_source_identity,
                resume_context_factory=resume_context_factory,
                checkpoint_installer=checkpoint_installer,
                actor_weight_digest_factory=actor_weight_digest_factory,
                worker_incarnation_provider=worker_incarnation_provider,
                builder_attestation_sha256=self.builder_attestation_sha256,
                dcp_checkpoint_contract_sha256=self.dcp_checkpoint_contract_sha256,
                dp_rank=dp_rank, dp_world_size=dp_world_size,
                groups_per_window=self.groups_per_window,
                sampler_pool=sampler_pool,
                gradient_accumulation_steps=self.gradient_accumulation_steps,
                ready_timeout_seconds=self.ready_timeout_seconds,
                poll_interval_seconds=self.poll_interval_seconds,
                tokenizer=kwargs.get('tokenizer'), seq_len=kwargs.get('seq_len'),
                local_batch_size=kwargs.get('local_batch_size'),
            )

    def __init__(self, *, journal_factory, window_builder, window_source_identity,
            sampler_mode, dp_rank, dp_world_size, groups_per_window, gradient_accumulation_steps,
            ready_timeout_seconds=180.0, poll_interval_seconds=0.1,
            candidate_provider=None, tokenizer=None, seq_len=None, local_batch_size=None,
            resume_context_factory=None, checkpoint_installer=None,
            actor_weight_digest_factory=None, worker_incarnation_provider=None,
            sampler_pool=None,
            builder_attestation_sha256='', dcp_checkpoint_contract_sha256='', checkpoint_root=''):
        super().__init__()
        if type(sampler_mode) is not str or sampler_mode not in _SAMPLER_MODES:
            raise ValueError('sampler_mode must explicitly be legacy_callbacks or owned_pool')
        if sampler_mode == 'owned_pool' and sampler_pool is None:
            raise ValueError('owned_pool mode requires its typed pool owner')
        if sampler_mode == 'legacy_callbacks' and sampler_pool is not None:
            raise ValueError('legacy_callbacks mode refuses a sampler pool owner')
        if sampler_mode == 'owned_pool':
            pool_installer = getattr(sampler_pool, 'install_checkpoint', None)
            pool_incarnations = getattr(sampler_pool, 'worker_incarnations', None)
            if not callable(pool_installer) or not callable(pool_incarnations):
                raise TypeError('owned_pool requires a typed owner with install and incarnation methods')
            if checkpoint_installer != pool_installer or worker_incarnation_provider != pool_incarnations:
                raise ValueError('owned_pool callback fields must be the exact methods of its bound pool owner')
        self.sampler_mode = sampler_mode
        self.journal_factory = journal_factory
        self.window_builder = window_builder
        self.candidate_provider = candidate_provider
        self.resume_context_factory = resume_context_factory
        self.checkpoint_installer = checkpoint_installer
        self.actor_weight_digest_factory = actor_weight_digest_factory
        self.worker_incarnation_provider = worker_incarnation_provider
        self.sampler_pool = sampler_pool
        self.builder_attestation_sha256 = builder_attestation_sha256
        self.dcp_checkpoint_contract_sha256 = dcp_checkpoint_contract_sha256
        self.checkpoint_root = checkpoint_root
        self._resume_journal = None
        self._save_generation_id = None
        self._rl_bridge_terminal = False
        self.window_source_identity = window_source_identity
        self.dp_rank, self.dp_world_size = dp_rank, dp_world_size
        self.groups_per_window = groups_per_window
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.ready_timeout_seconds = ready_timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.tokenizer, self.seq_len = tokenizer, seq_len
        self.local_batch_size = local_batch_size
        self.journal: RolloutJournal | None = None
        self._prepared: dict[str, Any] | None = None
        self._loaded_state: dict[str, Any] | None = None
        self._trainer = None
        self._verified_resume_context: dict[str, Any] | None = None
        if (type(dp_rank) is not int or type(dp_world_size) is not int
                or not 0 <= dp_rank < dp_world_size
                or type(groups_per_window) is not int or groups_per_window < 1
                or type(gradient_accumulation_steps) is not int or gradient_accumulation_steps < 1
                or groups_per_window % (dp_world_size * gradient_accumulation_steps)
                or not isinstance(window_source_identity, str) or len(window_source_identity) != 64
                or not 0 < ready_timeout_seconds <= 3600
                or not 0 < poll_interval_seconds <= 10):
            raise ValueError('invalid/bounded journal window source contract')
        if not callable(journal_factory) or not callable(window_builder) or not callable(candidate_provider):
            raise TypeError('post-restore journal, candidate, and window-builder callables are required')

    def discover_resume_context(self, *, trainer):
        world = self.dp_world_size
        if world > 1:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError('DP process group is required before opening resume journals')
            if dist.get_world_size() != world or dist.get_rank() != self.dp_rank:
                raise RuntimeError('resume journal factory requires an exact DP-only world/rank mapping')

        def open_and_validate():
            if self.resume_context_factory is None:
                raise ValueError('schema-v4 loader lacks a resume-context factory')
            opened = None
            try:
                opened = self.resume_context_factory(trainer=trainer, dp_rank=self.dp_rank,
                    dp_world_size=self.dp_world_size)
                if not isinstance(opened, RolloutJournal) or opened.schema_version != 4:
                    raise ValueError('resume factory must return a fresh schema-v4 journal')
                if opened.config.get('dcp_checkpoint_contract_sha256') != self.dcp_checkpoint_contract_sha256:
                    raise ValueError('resume journal DCP contract differs from loader configuration')
                if opened.config.get('window_source_identity') != self.window_source_identity:
                    raise ValueError('resume journal window-source identity differs from loader')
                return opened
            except BaseException:
                if isinstance(opened, RolloutJournal):
                    try:
                        opened.close()
                    except (KeyboardInterrupt, SystemExit):
                        raise
                    except BaseException:
                        pass
                raise

        # A worker journal cannot initialize the DB. Serialize fresh opening:
        # rank zero opens/validates and holds the coordinator lock first, then
        # broadcasts success before any non-owner calls its factory.
        journal = None
        owner_error = None
        if self.dp_rank == 0:
            try:
                journal = open_and_validate()
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                owner_error = exc
        owner_packet = [None if owner_error is None else type(owner_error).__name__]
        if world > 1:
            dist.broadcast_object_list(owner_packet, src=0)
        if owner_packet[0] is not None:
            raise RuntimeError('coordinator failed to open the resume journal: ' + owner_packet[0]) from owner_error

        local_error = None
        if self.dp_rank != 0:
            try:
                journal = open_and_validate()
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                local_error = exc
        errors = [None] * world
        if world == 1:
            errors[0] = None if local_error is None else type(local_error).__name__
        else:
            dist.all_gather_object(errors, None if local_error is None else type(local_error).__name__)
        if any(value is not None for value in errors):
            if journal is not None:
                journal.close()
            raise RuntimeError('rank-local resume journal open failed: ' +
                ','.join(sorted({value for value in errors if value is not None}))) from local_error
        self._resume_journal = journal
        packet = [None]
        coordinator_error = None
        if self.dp_rank == 0:
            try:
                txs = journal.recoverable_dcp_transactions()
                saving = [tx for tx in txs if tx['state'] == 'DCP_SAVING']
                if saving:
                    tx = saving[-1]
                    path = Path(self.checkpoint_root) / ('generation-' + tx['generation_id'])
                    marker = path / 'rl-dcp-complete.json'
                    if marker.is_file() and not marker.is_symlink():
                        raw = json.loads(marker.read_bytes())
                        packet[0] = {'journal_state': 'RECOVERABLE_MARKER',
                            'transaction_id': tx['transaction_id'], 'generation_id': tx['generation_id'],
                            'step': tx['expected_post_step'], 'manifest_sha256': raw.get('manifest_sha256'),
                            'saved_journal_epoch': json.loads(tx['source_state']).get('journal_epoch'),
                            'window_source_identity': self.window_source_identity}
                    else:
                        journal.abort_unmarked_dcp_transaction(tx['transaction_id'], reason_code='NO_COMPLETE_MARKER')
                if packet[0] is None:
                    pending = [tx for tx in journal.recoverable_dcp_transactions()
                        if tx['state'] in ('EXECUTING','STEP_EXECUTED_PENDING_DURABLE')]
                    for tx in pending:
                        journal.abort_unmarked_dcp_transaction(tx['transaction_id'], reason_code='PRE_OPTIMIZER_RECOVERY')
                    context = journal.active_dcp_resume_context()
                    if context is not None:
                        history = journal.dcp_checkpoint_transaction(context['transaction_id'])
                        source_state = json.loads(history['source_state']) if history and history['source_state'] else {}
                        packet[0] = {**context,
                            'saved_journal_epoch': source_state.get('journal_epoch'),
                            'window_source_identity': source_state.get('window_source_identity'),
                            'journal_state': context['state']}
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                coordinator_error = exc
                packet[0] = {'resume_error': type(exc).__name__}
        if world > 1:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError('DP process group is required for DCP resume-context broadcast')
            dist.broadcast_object_list(packet, src=0)
        if coordinator_error is not None or (isinstance(packet[0], dict) and 'resume_error' in packet[0]):
            raise RuntimeError('coordinator failed to reconcile DCP resume metadata') from coordinator_error
        context = packet[0]
        if context is None:
            return None
        if not isinstance(context, dict):
            raise ValueError('coordinator returned malformed DCP resume context')
        context = dict(context)
        context['journal'] = journal
        context['generation_path'] = str(Path(self.checkpoint_root) / ('generation-' + context['generation_id']))
        return context

    def bootstrap_external_seed(self, trainer, *, generation_id, builder_attestation_sha256):
        if (self.journal is not None or self._loaded_state is not None
                or builder_attestation_sha256 != self.builder_attestation_sha256):
            raise ValueError('external seed bootstrap identity/state conflict')
        # discover_resume_context() already opened the run's journal before
        # TorchTitan's load path. Reusing that object is required for the
        # coordinator's exclusive flock; opening a second coordinator handle
        # to the same database would fail on the fresh step-zero path.
        journal = self._resume_journal or self.journal_factory(trainer=trainer, dp_rank=self.dp_rank,
            dp_world_size=self.dp_world_size, bootstrap_attestation_sha256=builder_attestation_sha256)
        if not isinstance(journal, RolloutJournal) or journal.schema_version != 4:
            raise ValueError('external seed requires a fresh schema-v4 journal')
        if journal.config.get('window_source_identity') != self.window_source_identity:
            raise ValueError('journal and typed source window identities differ')
        if journal.config.get('dcp_checkpoint_contract_sha256') != self.dcp_checkpoint_contract_sha256:
            raise ValueError('bootstrap journal DCP contract differs from loader configuration')
        if trainer.gradient_accumulation_steps != self.gradient_accumulation_steps:
            raise ValueError('bootstrap loader accumulation count differs from the actual Trainer')
        if journal.owner != (self.dp_rank == 0):
            raise ValueError('only DP rank zero may own the bootstrap rollout coordinator')
        if journal.dispatch_limits.groups_per_window != self.groups_per_window:
            raise ValueError('bootstrap loader and immutable journal window budgets differ')
        if journal.config.get('window_source_identity') != self.window_source_identity:
            raise ValueError('bootstrap journal source identity differs from the configured loader')
        if self.worker_incarnation_provider is None:
            raise ValueError('new RL run requires a typed worker-incarnation provider')
        incarnations = self.worker_incarnation_provider(journal=journal, trainer=trainer)
        if not isinstance(incarnations, Mapping) or set(incarnations) != set(journal.config['workers']):
            raise ValueError('worker incarnation provider must identify the complete immutable worker roster')
        if self.dp_rank == 0:
            for worker, incarnation in incarnations.items():
                try:
                    old = journal.worker_binding(worker)
                except ValueError:
                    journal.register_sampler_worker(worker, incarnation=incarnation, sync_epoch=1)
                    continue
                if old['incarnation'] != incarnation:
                    raise ValueError('existing worker process identity differs; use a new run/incarnation recovery')
        if trainer.step != 0 or journal.meta('dispatch_next_update') != 0:
            raise ValueError('external model seed must start at Trainer/journal cursor 0')
        generation_id = str(generation_id)
        baseline_state = {'schema':'journal-action-window-source-v2','kind':'BOUND_IDLE',
            'window_source_identity':self.window_source_identity,'journal_epoch':journal.meta('epoch'),
            'durable_generation_id':generation_id,'durable_manifest_sha256':None,
            'committed_dispatch_cursor':0,'checkpoint_resume_cursor':0,'trainer_step':0,
            'pending_update':None,'checkpoint_generation_id':generation_id}
        transaction_id = digest({'kind':'rl-dcp-baseline','run':journal.config['run_sha256'],
            'source':self.window_source_identity,'attestation':builder_attestation_sha256,
            'journal_epoch':journal.meta('epoch'),'generation_id':generation_id})
        if self.dp_rank == 0:
            if journal.meta('dcp_bridge_state') != 'EMPTY':
                raise ValueError('coordinator baseline bootstrap requires the empty bridge state')
            journal.begin_dcp_baseline(transaction_id=transaction_id,
                generation_id=generation_id,source_state=baseline_state)
        else:
            # The coordinator and non-owner ranks execute this method in
            # parallel. The rank-zero journal transaction may become visible
            # before this rank reaches its check; accept that exact matching
            # in-flight baseline, but never an unrelated generation/transaction.
            bridge_state = journal.meta('dcp_bridge_state')
            if bridge_state == 'BASELINE_SAVING':
                prior = journal.dcp_checkpoint_transaction(transaction_id)
                if (prior is None or prior['generation_id'] != generation_id
                        or prior['state'] != 'BASELINE_SAVING'
                        or prior['source_state'] != canonical(baseline_state).decode()):
                    raise ValueError('non-owner observed a conflicting step-zero baseline transaction')
            elif bridge_state != 'EMPTY':
                raise ValueError('non-owner bootstrap requires EMPTY or the exact rank-zero baseline transaction')
        self.journal, self._trainer = journal, trainer
        self._save_generation_id = generation_id

    def prepare_checkpoint_write(self, *, generation_id, trainer_step, actor_weight_sha256):
        if self._rl_bridge_terminal or self.journal is None or self._trainer is None:
            raise ValueError('checkpoint bridge is not bound or is terminal')
        self._save_generation_id = generation_id
        if self.dp_rank != 0:
            return
        if trainer_step == 0 and self.journal.meta('dcp_bridge_state') == 'BASELINE_SAVING':
            tx = self.journal.db.execute("SELECT * FROM dcp_transactions WHERE state='BASELINE_SAVING'").fetchone()
            if tx is None or tx['generation_id'] != generation_id:
                raise ValueError('step-0 checkpoint lacks matching baseline transaction')
            state = json.loads(tx['source_state'])
            self.journal.begin_dcp_checkpoint_write(transaction_id=tx['transaction_id'],
                generation_id=generation_id,post_step=0,source_state=state,
                actor_weight_sha256=actor_weight_sha256)
        else:
            tx = self.journal.db.execute("SELECT * FROM dcp_transactions WHERE state='STEP_EXECUTED_PENDING_DURABLE' "
                "ORDER BY rowid DESC LIMIT 1").fetchone()
            if tx is None:
                raise ValueError('per-update DCP save lacks a pre-optimizer intent and executed window')
            state = self.journal.dcp_source_state(trainer_step=trainer_step,generation_id=generation_id)
            self.journal.begin_dcp_checkpoint_write(transaction_id=tx['transaction_id'],
                generation_id=generation_id,post_step=trainer_step,source_state=state,
                actor_weight_sha256=actor_weight_sha256)

    def actor_weight_sha256(self):
        if self.actor_weight_digest_factory is None:
            raise ValueError('actor shard digest factory is unavailable')
        value = self.actor_weight_digest_factory(trainer=self._trainer)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('actor digest factory must return canonical SHA256')
        return value

    def commit_dcp_marker(self, *, manifest, marker_sha256, actor_weight_sha256):
        journal = self.journal or self._resume_journal
        if self.dp_rank != 0 or journal is None:
            raise ValueError('only the journal coordinator may commit a DCP marker')
        tx = journal.db.execute("SELECT * FROM dcp_transactions WHERE state='DCP_SAVING' ORDER BY rowid DESC LIMIT 1").fetchone()
        if tx is None or manifest.get('generation_id') != tx['generation_id']:
            raise ValueError('completed marker differs from pending DCP transaction')
        journal.commit_dcp_checkpoint_marker(transaction_id=tx['transaction_id'],
            manifest_sha256=manifest['manifest_sha256'],marker_sha256=marker_sha256,
            actor_weight_sha256=actor_weight_sha256)
        return tx['transaction_id']

    def record_install_acknowledgements(self, transaction_id, acknowledgements):
        if self.dp_rank != 0 or self.journal is None:
            raise ValueError('only the journal coordinator may record install ACKs')
        if set(acknowledgements) != set(self.journal.config['workers']):
            raise ValueError('installer must return one manifest-bound ACK per configured worker')
        for worker in sorted(acknowledgements):
            ack = acknowledgements[worker]
            if ack.get('worker_id') != worker:
                raise ValueError('installer ACK worker key differs from typed worker identity')
            self.journal.acknowledge_dcp_install(transaction_id, ack)

    def activate_dcp_transaction(self, transaction_id):
        if self.dp_rank != 0 or self.journal is None:
            raise ValueError('only the journal coordinator may activate a DCP transaction')
        return self.journal.activate_dcp_checkpoint(transaction_id)

    def bind_after_restore(self, trainer, *, verified_resume_context=None):
        """Bind only after manager has verified the selected complete DCP generation."""
        if self.journal is not None:
            raise ValueError('journal source already bound')
        if trainer.gradient_accumulation_steps != self.gradient_accumulation_steps:
            raise ValueError('loader accumulation count differs from the actual TorchTitan trainer')
        journal = self._resume_journal or self.journal_factory(trainer=trainer, dp_rank=self.dp_rank,
            dp_world_size=self.dp_world_size)
        if not isinstance(journal, RolloutJournal) or journal.schema_version != 4:
            raise ValueError('DCP RL loader requires a fresh schema-v4 RolloutJournal')
        if journal.owner != (self.dp_rank == 0):
            raise ValueError('only DP rank zero may own the rollout coordinator')
        if journal.dispatch_limits.groups_per_window != self.groups_per_window:
            raise ValueError('loader and immutable journal group-window budgets differ')
        restored = self._loaded_state
        if restored is not None:
            reconciled = journal.reconcile_dcp_source_state(
                restored, trainer_step=trainer.step,
                verified_resume_context=verified_resume_context,
            )
            if self.sampler_pool is not None:
                bridge_state = journal.meta('dcp_bridge_state')
                if bridge_state == 'RECOVERING':
                    active_source_reinstall = (
                        restored.get('kind') == 'PENDING_DURABLE' and reconciled == 'ACTIVE'
                    )
                    interrupted_pending_install = (
                        restored.get('kind') == 'PENDING_DURABLE' and reconciled == 'INSTALL_PENDING'
                    )
                    baseline_pending_install = (
                        restored.get('kind') == 'BOUND_IDLE' and reconciled == 'REINSTALL_ACTIVE_HEAD'
                    )
                    if (not active_source_reinstall and not interrupted_pending_install
                            and not baseline_pending_install):
                        raise ValueError('owned-pool recovery requires an exact active or marker-complete pending head')
                elif bridge_state == 'INSTALL_PENDING':
                    if reconciled != 'INSTALL_PENDING':
                        raise ValueError('owned-pool recovery requires the exact completed pending generation')
                else:
                    raise ValueError('owned-pool same-run restore must enter a journal-fenced reinstall state')
                if self.worker_incarnation_provider is None:
                    raise ValueError('owned-pool recovery lacks its typed worker-incarnation provider')
                incarnations = self.worker_incarnation_provider(journal=journal, trainer=trainer)
                if (not isinstance(incarnations, Mapping)
                        or set(incarnations) != set(journal.config['workers'])):
                    raise ValueError('recovery pool must start the complete immutable worker roster')
            elif self.sampler_mode == 'legacy_callbacks':
                # The source-attested DP8 adapter owns exactly one pool in rank
                # zero. On same-run restore it must rotate worker incarnation
                # and invalidate the old ACK/leases after journal reconciliation.
                bridge_state = journal.meta('dcp_bridge_state')
                if bridge_state not in ('RECOVERING', 'INSTALL_PENDING'):
                    raise ValueError('callback-owned restore requires a journal-fenced reinstall state')
                if self.worker_incarnation_provider is None:
                    raise ValueError('callback-owned restore lacks its source-pinned worker owner')
                incarnations = self.worker_incarnation_provider(
                    journal=journal, trainer=trainer)
                if (not isinstance(incarnations, Mapping)
                        or set(incarnations) != set(journal.config['workers'])):
                    raise ValueError('callback-owned restore must restart the complete worker roster')
                actual = {worker: journal.worker_binding(worker)['incarnation']
                          for worker in journal.config['workers']}
                if dict(incarnations) != actual:
                    raise ValueError('callback-owned restore returned a stale worker incarnation roster')
        elif journal.meta('dcp_bridge_state') != 'ACTIVE':
            raise ValueError('fresh RL bootstrap must create and ACK a complete step-0 DCP baseline')
        elif trainer.step != journal.meta('dispatch_next_update'):
            raise ValueError('idle restored Trainer step differs from committed journal cursor')
        self._trainer = trainer
        self._verified_resume_context = verified_resume_context
        self.journal = journal

    def __iter__(self) -> Iterator:
        # RLActionTrainer uses prepare_window_before_step; the generic TT iterator
        # remains intentionally empty so accidental post-step consumption fails.
        return iter(())

    def state_dict(self) -> dict[str, Any]:
        if self.journal is None:
            # DCP creates Stateful load targets before it opens the journal.
            # This fixed-shape template carries no cursor and is never saveable.
            return {
                'schema': 'journal-action-window-dcp-envelope-v1',
                'window_source_identity': self.window_source_identity,
                # Keep one stable DCP leaf. A baseline has pending_update=None
                # while an update checkpoint has a nested descriptor; exposing
                # either mapping directly changes DefaultLoadPlanner's key tree.
                'payload_json': '',
            }
        if self._trainer is None:
            raise ValueError('bound journal source has no actual Trainer identity')
        source_state = self.journal.dcp_source_state(trainer_step=self._trainer.step,
            generation_id=getattr(self, '_save_generation_id', None))
        payload = canonical(source_state).decode('utf-8')
        if len(payload.encode('utf-8')) > 65536:
            raise ValueError('journal DCP source state exceeds its 64 KiB envelope limit')
        return {
            'schema': 'journal-action-window-dcp-envelope-v1',
            'window_source_identity': self.window_source_identity,
            'payload_json': payload,
        }

    def load_state_dict(self, state_dict: Mapping) -> None:
        fields = {'schema','window_source_identity','payload_json'}
        if (not isinstance(state_dict, Mapping) or set(state_dict) != fields
                or state_dict.get('schema') != 'journal-action-window-dcp-envelope-v1'
                or state_dict.get('window_source_identity') != self.window_source_identity
                or not isinstance(state_dict.get('payload_json'), str)
                or not state_dict['payload_json']
                or len(state_dict['payload_json'].encode('utf-8')) > 65536):
            raise ValueError('journal DCP source checkpoint identity/schema mismatch')
        try:
            source_state = json.loads(state_dict['payload_json'])
        except (TypeError, ValueError) as exc:
            raise ValueError('journal DCP source envelope is not valid canonical JSON') from exc
        if (not isinstance(source_state, dict)
                or canonical(source_state).decode('utf-8') != state_dict['payload_json']
                or source_state.get('schema') != 'journal-action-window-source-v2'
                or source_state.get('window_source_identity') != self.window_source_identity
                or source_state.get('kind') not in ('BOUND_IDLE','PENDING_DURABLE')):
            raise ValueError('journal DCP source payload is not canonical or source-bound')
        expected_fields = {'schema','kind','window_source_identity','journal_epoch',
            'durable_generation_id','durable_manifest_sha256','committed_dispatch_cursor',
            'checkpoint_resume_cursor','trainer_step','pending_update','checkpoint_generation_id'}
        if set(source_state) != expected_fields:
            raise ValueError('journal DCP source payload fields differ from its schema')
        if source_state['kind'] == 'BOUND_IDLE' and source_state['pending_update'] is not None:
            raise ValueError('bound-idle DCP source unexpectedly contains a pending update')
        if source_state['kind'] == 'PENDING_DURABLE':
            pending = source_state['pending_update']
            if not isinstance(pending, dict) or set(pending) != {
                    'transaction_id','window_id','update_index','dispatch_manifest_sha256',
                    'predecessor_generation_id','predecessor_manifest_sha256','source_cursor_digest'}:
                raise ValueError('pending DCP source descriptor is malformed')
        self._loaded_state = source_state

    def checkpoint_save_allowed(self) -> bool:
        return self.journal is not None and self._trainer is not None

    def mark_window_step_started(self, dispatch_window_id: str, *, update_index: int) -> None:
        if self.journal is None or self._trainer is None:
            raise ValueError('cannot begin optimizer update before post-restore journal binding')
        if self.dp_rank != 0:
            return
        pending = self.journal.make_pending_dcp_source_state(
            window_id=dispatch_window_id, update_index=update_index,
            trainer_step=update_index + 1, source_identity=self.window_source_identity,
        )
        self.journal.begin_dcp_update_execution(
            window_id=dispatch_window_id, update_index=update_index,
            transaction_id=pending['pending_update']['transaction_id'], source_state=pending,
        )

    def _coordinator_prepare(self, update_index):
        journal = self.journal
        if journal is None or not journal.owner:
            raise ValueError('rank zero journal coordinator is not post-restore bound')
        epoch = journal.meta('epoch')
        head = journal.meta('policy_head_sha256')
        window_id = digest({'run': journal.config['run_sha256'], 'epoch': epoch,
            'head': head, 'update_index': update_index,
            'attempt': journal.meta('dispatch_windows_total')})
        journal.begin_dispatch_window(update_index, window_id,
            filter_contract_sha256=journal.config['dispatch_contract_sha256'])
        deadline = time.monotonic() + self.ready_timeout_seconds
        while True:
            if time.monotonic() >= deadline:
                journal.abort_dispatch_window(window_id, reason='ready_group_wait_timeout')
                return {'status': 'EXHAUSTED', 'reason': 'ready_group_wait_timeout'}
            result = journal.classify_next_ready_group(window_id)
            if time.monotonic() >= deadline:
                journal.abort_dispatch_window(window_id, reason='ready_group_wait_timeout')
                return {'status': 'EXHAUSTED', 'reason': 'ready_group_wait_timeout'}
            if result['status'] == 'READY_WINDOW':
                manifest = journal.dispatch_window_manifest(window_id)
                return {'status': 'READY', 'window_id': window_id,
                    'manifest_sha256': manifest['manifest_sha256'],
                    'task_ids': list(manifest['task_ids'])}
            if result['status'] == 'WAIT':
                candidate_state = journal.dispatch_candidate_state(window_id)
                if candidate_state['terminal']:
                    return {'status': 'EXHAUSTED', 'reason': candidate_state['reason']}
                if candidate_state['can_enqueue']:
                    if time.monotonic() >= deadline:
                        journal.abort_dispatch_window(window_id, reason='ready_group_wait_timeout')
                        return {'status': 'EXHAUSTED', 'reason': 'ready_group_wait_timeout'}
                    candidate = self.candidate_provider(
                        window_id=window_id, update_index=update_index,
                        journal_epoch=epoch, policy_head_sha256=head,
                        replacement_required=candidate_state['replacement_required'],
                        replacement_ordinal=candidate_state['replacement_ordinal'],
                        accepted_groups=candidate_state['accepted_groups'],
                        remaining_groups=candidate_state['remaining_groups'],
                        remaining_seconds=max(0.0, deadline-time.monotonic()),
                    )
                    if time.monotonic() >= deadline:
                        journal.abort_dispatch_window(window_id, reason='ready_group_wait_timeout')
                        return {'status': 'EXHAUSTED', 'reason': 'ready_group_wait_timeout'}
                    if candidate is not None:
                        if not isinstance(candidate, Mapping):
                            raise TypeError('candidate provider must return immutable task fields')
                        fields = dict(candidate)
                        expected_fields = {'task_id', 'prompt_id', 'prompt_token_sha256',
                            'seed', 'max_new_tokens', 'group_size', 'source_cursor_sha256'}
                        if set(fields) != expected_fields:
                            raise ValueError('candidate provider returned an incomplete or extra task field')
                        refill_window = window_id if candidate_state['replacement_required'] else None
                        journal.enqueue(**fields, dispatch_window_id=refill_window)
                        continue
                if time.monotonic() >= deadline:
                    journal.abort_dispatch_window(window_id, reason='ready_group_wait_timeout')
                    return {'status': 'EXHAUSTED', 'reason': 'ready_group_wait_timeout'}
                time.sleep(self.poll_interval_seconds)
                continue
            if result['status'] in ('FILTERED_LOW_SPREAD', 'NUMERIC_INVALID', 'WINDOW_RESERVED'):
                continue
            return {'status': 'EXHAUSTED', 'reason': result.get('reason', result['status'])}

    def prepare_window_before_step(self, update_index: int) -> ActionUpdateWindow | None:
        if self.journal is None:
            raise ValueError('journal source must bind after checkpoint restoration')
        if type(update_index) is not int or update_index < 0:
            raise ValueError('invalid pre-step update cursor')
        if self._prepared is not None:
            if self._prepared['update_index'] != update_index:
                raise ValueError('unconsumed prepared window belongs to another update')
            return self._prepared['window']
        packet = [None]
        coordinator_error = None
        if self.dp_rank == 0:
            window_id = None
            try:
                journal = self.journal
                window_id = digest({'run': journal.config['run_sha256'],
                    'epoch': journal.meta('epoch'), 'head': journal.meta('policy_head_sha256'),
                    'update_index': update_index, 'attempt': journal.meta('dispatch_windows_total')})
                packet[0] = self._coordinator_prepare(update_index)
            except Exception as exc:
                coordinator_error = exc
                if window_id is not None:
                    try:
                        self.journal.abort_dispatch_window(window_id, reason='pre_step_prepare_failed')
                    except Exception:
                        pass
                packet[0] = {'status': 'ERROR', 'error': type(exc).__name__}
        if self.dp_world_size > 1:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError('DP process group required for journal window broadcast')
            dist.broadcast_object_list(packet, src=0)
        header = packet[0]
        if not isinstance(header, dict):
            raise RuntimeError('coordinator returned malformed dispatch packet')
        if header['status'] == 'EXHAUSTED':
            return None
        if header['status'] != 'READY':
            failure = RuntimeError('journal coordinator failed pre-step dispatch: '
                + header.get('error', header['status']))
            if self.dp_rank == 0 and coordinator_error is not None:
                raise failure from coordinator_error
            raise failure
        local_indices = tuple(index for index in range(len(header['task_ids']))
            if index % self.dp_world_size == self.dp_rank)
        sealed = self.journal.dispatch_window_results(
            header['window_id'], task_indices=local_indices)
        if sealed['manifest_sha256'] != header['manifest_sha256'] or list(sealed['task_ids']) != header['task_ids']:
            raise RuntimeError('rank journal read differs from coordinator window manifest')
        local_groups = sealed['groups']
        try:
            microbatches = self.window_builder(
                groups=local_groups, manifest=sealed, dp_rank=self.dp_rank,
                dp_world_size=self.dp_world_size,
                gradient_accumulation_steps=self.gradient_accumulation_steps,
                tokenizer=self.tokenizer, seq_len=self.seq_len,
                local_batch_size=self.local_batch_size,
            )
        except Exception:
            if self.dp_rank == 0:
                self.journal.abort_dispatch_window(header['window_id'], reason='window_builder_failed')
            raise
        if not isinstance(microbatches, tuple) or any(not isinstance(item, ActionMicrobatch) for item in microbatches):
            raise TypeError('trusted window builder must return a tuple of ActionMicrobatch')
        window = ActionUpdateWindow(
            source_identity=self.window_source_identity,
            update_index=update_index,
            microbatches=microbatches,
            dispatch_window_id=header['window_id'],
            dispatch_manifest_sha256=header['manifest_sha256'],
        )
        self._prepared = {'update_index': update_index, 'window': window}
        return window

    def abort_prepared_window(self, dispatch_window_id: str, *, reason: str) -> None:
        if self.dp_rank == 0 and self.journal is not None:
            self.journal.abort_dispatch_window(dispatch_window_id, reason=reason)
        if self._prepared and self._prepared['window'].dispatch_window_id == dispatch_window_id:
            self._prepared = None

    def mark_window_step_executed(self, dispatch_window_id: str, *, update_index: int) -> None:
        if self.journal is None:
            raise ValueError('journal source is not bound')
        if self.dp_rank == 0:
            self.journal.mark_dispatch_step_executed(dispatch_window_id, update_index=update_index)
        if self._prepared and self._prepared['window'].dispatch_window_id == dispatch_window_id:
            self._prepared = None

    def close_sampler_workers(self) -> None:
        """Explicit owner shutdown; the outer launcher must call this in finally."""
        if self.sampler_pool is not None:
            self.sampler_pool.close()


def _load_callable(spec: str):
    if type(spec) is not str or ':' not in spec or len(spec.encode()) > 256:
        raise ValueError('factory must use a bounded module:attribute identity')
    module_name, attribute = spec.split(':', 1)
    value = getattr(importlib.import_module(module_name), attribute)
    if not callable(value):
        raise TypeError('configured factory is not callable')
    return value

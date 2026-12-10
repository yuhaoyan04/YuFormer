"""Schema-v3 READY-group filter and pre-step ActionUpdateWindow adapter.

The journal must be opened by the post-restore supervisor with the exact
structured worker ACKs. This adapter does not create a policy head or copy model
weights. It is local-storage, single-node DP orchestration only.
"""
from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch.distributed as dist
from torchtitan.components.dataloader import BaseDataLoader

from yuformer_rl.durable_rollouts import RolloutJournal, digest
from yuformer_rl_ext.native_distributed_update import ActionMicrobatch
from yuformer_rl_ext.trainer import ActionUpdateWindow


@dataclass(kw_only=True, slots=True)
class JournalWindowBuilder:
    """Explicit callable wrapper for trusted prompt/template packer code."""
    function: Callable[..., tuple[ActionMicrobatch, ...]]

    def __call__(self, **kwargs):
        return self.function(**kwargs)


class JournalActionWindowDataLoader(BaseDataLoader):
    """Use the real schema-v3 journal before TorchTitan's outer step.

    A builder owns prompt rendering and actor-input packing. It receives only
    selected complete groups plus a global manifest and must return exactly the
    configured number of native ActionMicrobatches for this rank.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        window_source_identity: str = ""
        journal_factory: str = ""
        window_builder: str = ""
        candidate_provider: str = ""
        groups_per_window: int = 8
        gradient_accumulation_steps: int = 1
        ready_timeout_seconds: float = 180.0
        poll_interval_seconds: float = 0.1

        def build(self, *, dp_world_size, dp_rank, **kwargs):
            if not self.journal_factory or not self.window_builder or not self.candidate_provider:
                raise ValueError('schema-v3 loader requires trusted journal, candidate, and window-builder factories')
            journal_factory = _load_callable(self.journal_factory)
            builder = JournalWindowBuilder(function=_load_callable(self.window_builder))
            candidate_provider = _load_callable(self.candidate_provider)
            # The factory must defer opening/ACK until it can bind the restored
            # trainer policy. The source binds it from RLActionTrainer below.
            return JournalActionWindowDataLoader(
                journal_factory=journal_factory, window_builder=builder,
                candidate_provider=candidate_provider,
                window_source_identity=self.window_source_identity,
                dp_rank=dp_rank, dp_world_size=dp_world_size,
                groups_per_window=self.groups_per_window,
                gradient_accumulation_steps=self.gradient_accumulation_steps,
                ready_timeout_seconds=self.ready_timeout_seconds,
                poll_interval_seconds=self.poll_interval_seconds,
                tokenizer=kwargs.get('tokenizer'), seq_len=kwargs.get('seq_len'),
                local_batch_size=kwargs.get('local_batch_size'),
            )

    def __init__(self, *, journal_factory, window_builder, window_source_identity,
            dp_rank, dp_world_size, groups_per_window, gradient_accumulation_steps,
            ready_timeout_seconds=180.0, poll_interval_seconds=0.1,
            candidate_provider=None, tokenizer=None, seq_len=None, local_batch_size=None):
        super().__init__()
        self.journal_factory = journal_factory
        self.window_builder = window_builder
        self.candidate_provider = candidate_provider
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

    def bind_after_restore(self, trainer):
        """Bind journal after TT checkpoint restore; factory proves actual head/ACK."""
        if self.journal is not None:
            raise ValueError('journal source already bound')
        if trainer.gradient_accumulation_steps != self.gradient_accumulation_steps:
            raise ValueError('loader accumulation count differs from the actual TorchTitan trainer')
        journal = self.journal_factory(trainer=trainer, dp_rank=self.dp_rank,
            dp_world_size=self.dp_world_size)
        if not isinstance(journal, RolloutJournal) or journal.schema_version != 3:
            raise ValueError('journal factory must return a schema-v3 RolloutJournal')
        if journal.owner != (self.dp_rank == 0):
            raise ValueError('only DP rank zero may own the rollout coordinator')
        if journal.dispatch_limits.groups_per_window != self.groups_per_window:
            raise ValueError('loader and immutable journal group-window budgets differ')
        if trainer.step != journal.meta('dispatch_next_update'):
            raise ValueError('restored TorchTitan step differs from dispatch journal cursor')
        restored = getattr(self, '_loaded_state', None)
        if restored is not None and (restored.get('journal_epoch') != journal.meta('epoch')
                or restored.get('dispatch_next_update') != journal.meta('dispatch_next_update')):
            raise ValueError('loaded source cursor differs from restored journal epoch/update')
        self.journal = journal

    def __iter__(self) -> Iterator:
        # RLActionTrainer uses prepare_window_before_step; the generic TT iterator
        # remains intentionally empty so accidental post-step consumption fails.
        return iter(())

    def state_dict(self) -> dict[str, Any]:
        if self.journal is None:
            raise ValueError('cannot checkpoint unbound journal source')
        return {
            'schema': 'journal-action-window-source-v1',
            'window_source_identity': self.window_source_identity,
            'journal_epoch': self.journal.meta('epoch'),
            'dispatch_next_update': self.journal.meta('dispatch_next_update'),
        }

    def load_state_dict(self, state_dict: Mapping) -> None:
        if (not isinstance(state_dict, Mapping)
                or state_dict.get('schema') != 'journal-action-window-source-v1'
                or state_dict.get('window_source_identity') != self.window_source_identity):
            raise ValueError('journal action-window source checkpoint identity mismatch')
        # The live cursor is authoritative only after the factory binds the
        # restored journal and compares its epoch/update to this checkpoint.
        self._loaded_state = dict(state_dict)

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
        if self.dp_rank == 0:
            window_id = None
            try:
                journal = self.journal
                window_id = digest({'run': journal.config['run_sha256'],
                    'epoch': journal.meta('epoch'), 'head': journal.meta('policy_head_sha256'),
                    'update_index': update_index, 'attempt': journal.meta('dispatch_windows_total')})
                packet[0] = self._coordinator_prepare(update_index)
            except Exception as exc:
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
            raise RuntimeError('journal coordinator failed pre-step dispatch: ' + header.get('error', header['status']))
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
        if self.dp_rank == 0 and self.journal is not None:
            self.journal.mark_dispatch_step_executed(dispatch_window_id, update_index=update_index)
        if self._prepared and self._prepared['window'].dispatch_window_id == dispatch_window_id:
            self._prepared = None


def _load_callable(spec: str):
    if type(spec) is not str or ':' not in spec or len(spec.encode()) > 256:
        raise ValueError('factory must use a bounded module:attribute identity')
    module_name, attribute = spec.split(':', 1)
    value = getattr(importlib.import_module(module_name), attribute)
    if not callable(value):
        raise TypeError('configured factory is not callable')
    return value

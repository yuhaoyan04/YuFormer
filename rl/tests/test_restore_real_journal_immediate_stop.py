"""Unrun real tiny CPU journal/pool drafts; no training update or task enqueue.

The existing method-shell fixture uses the actual actor, native DCP manager,
RolloutJournal and spawned shadow CPU installer. This is not a full Trainer,
CUDA sampler, eight-rank or model-quality qualification.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

import test_schema4_shadow_pool_spawned as shadow
import test_schema4_cached_sampler_grpo_dcp as base
from yuformer_rl.schema4_sampler_worker import _worker_service_mode


def _require_cpu():
    assert not torch.cuda.is_available(), 'run with CUDA hidden'
    assert not dist.is_initialized(), 'Gloo method-shell fixtures run serially'


def _no_rollouts_or_updates(trainer, loader):
    journal = loader.journal
    assert isinstance(journal, base.RolloutJournal) and journal.schema_version == 4
    assert trainer.step == 0 and trainer._rl_action_tokens_seen_global == 0
    optimizer_steps = base._adam_step_vector(trainer)
    assert optimizer_steps and all(type(step) is int and step == 0 for step in optimizer_steps)
    assert trainer.lr_schedulers.schedulers[0].last_epoch == 0
    for table in ('tasks', 'dispatch_windows', 'dispatch_groups', 'dispatch_task_inputs'):
        assert journal.db.execute('SELECT count(*) FROM ' + table).fetchone()[0] == 0
    assert journal.meta('dispatch_next_update') == 0
    assert journal.meta('dcp_durable_step') == 0


def _probe_from_actual_head(actor, journal):
    """Typed local service probe, not a replacement for the child install ACK."""
    binding = journal.worker_binding(base.WORKER)
    fields = journal.sampler_policy_head()
    resume = journal.active_dcp_resume_context()
    assert base._digest_model(actor) == fields['actor_weight_sha256']
    worker = base.NativeRolloutWorker(base.WORKER, actor.core, seed=117,
        group_size=2, max_new_tokens=2, eos_token_id=0,
        worker_incarnation=binding['incarnation'])
    worker.journal_binding = base.WorkerBinding(base.WORKER,
        binding['incarnation'], binding['sync_epoch'])
    worker.journal_head = base.PolicyHead(**{name: fields[name] for name in (
        'run_id', 'trainer_incarnation', 'journal_epoch', 'policy_revision',
        'actor_weight_sha256', 'model_config_sha256', 'sampler_contract_sha256')})
    worker.journal_dcp_transaction_id = resume['transaction_id']
    worker.journal_dcp_generation_id = resume['generation_id']
    worker.journal_dcp_manifest_sha256 = resume['manifest_sha256']
    return worker


def _assert_actual_ack_row(journal, transaction_id, supplied_ack):
    """Read actual production schema/row; never create a replacement ACK table."""
    assert len(journal.db.execute('PRAGMA table_info(dcp_install_acks)').fetchall()) == 8
    row = journal.db.execute('SELECT * FROM dcp_install_acks '
        'WHERE transaction_id=? AND worker=?', (transaction_id, base.WORKER)).fetchone()
    assert row is not None
    expected = (transaction_id, base.WORKER, supplied_ack['worker_incarnation'],
        supplied_ack['sync_epoch'], supplied_ack['policy_head_sha256'],
        supplied_ack['checkpoint_manifest_sha256'], supplied_ack['observed_weight_sha256'],
        supplied_ack['sampler_contract_sha256'])
    assert tuple(row) == expected
    assert journal.db.execute('SELECT typeof(sync_epoch) FROM dcp_install_acks '
        'WHERE transaction_id=? AND worker=?', (transaction_id, base.WORKER)).fetchone()[0] == 'integer'
    return tuple(row)


def test_real_recovering_journal_committed_child_ack_waits_for_owner_activation(tmp_path, monkeypatch):
    """Intercept real activation after real spawned-child ACK transaction commit."""
    _require_cpu();shadow._init_cpu_dist(tmp_path)
    active = []
    try:
        run = tmp_path/'actual-recovery';run.mkdir()
        trainer, _, _, _, loader, manager = shadow._shadow_context(monkeypatch, run)
        active.append((manager, loader))
        assert manager.load() is True
        _no_rollouts_or_updates(trainer, loader)
        original_incarnation = loader.journal.worker_binding(base.WORKER)['incarnation']
        base._finish(manager, loader, active)

        # The shadow helper installs its profile wrapper once. Reuse that base
        # constructor, rather than nesting a second duplicate shadow wrapper.
        trainer, actor, _, _, loader, manager = base._make_context(run, run_intent='same_run_resume')
        active.append((manager, loader))
        real_ack = base.RolloutJournal.acknowledge_dcp_install
        real_activate = base.RolloutJournal.activate_dcp_checkpoint
        acknowledged, paused = [], []

        def capture_real_ack(journal, transaction_id, acknowledgement):
            result = real_ack(journal, transaction_id, acknowledgement)
            assert journal.directory.resolve() == (run/'journal').resolve()
            acknowledged.append((transaction_id, dict(acknowledgement)))
            _assert_actual_ack_row(journal, transaction_id, acknowledgement)
            return result

        def pause_before_actual_activation(journal, transaction_id):
            assert journal.owner and journal.schema_version == 4
            assert journal.directory.resolve() == (run/'journal').resolve()
            assert journal.meta('dcp_bridge_state') == 'RECOVERING'
            assert acknowledged and acknowledged[-1][0] == transaction_id
            supplied_ack = acknowledged[-1][1]
            assert supplied_ack['worker_incarnation'] != original_incarnation
            pool = shadow._pool(loader)
            assert pool._processes[base.WORKER].is_alive()
            observer = base.sampler_factories.worker_journal_factory(
                json.loads(pool.config.worker_journal_config_json))
            try:
                assert isinstance(observer, base.RolloutJournal) and not observer.owner
                assert observer.directory.resolve() == journal.directory.resolve()
                probe = _probe_from_actual_head(actor, observer)
                assert _assert_actual_ack_row(observer, transaction_id, supplied_ack) == \
                    _assert_actual_ack_row(journal, transaction_id, supplied_ack)
                assert _worker_service_mode(observer, probe) == 'WAIT'
                assert not observer.db.in_transaction

                # Independent readers see the committed real ACK while an
                # owner-side DELETE is uncommitted. Always roll it back before
                # activation; the live child never sees a poisoned commit.
                class RollBackProbe(Exception):
                    pass
                with pytest.raises(RollBackProbe):
                    with journal.transaction():
                        journal.db.execute('DELETE FROM dcp_install_acks WHERE transaction_id=? AND worker=?',
                                           (transaction_id, base.WORKER))
                        assert journal.db.execute('SELECT count(*) FROM dcp_install_acks '
                            'WHERE transaction_id=? AND worker=?', (transaction_id, base.WORKER)).fetchone()[0] == 0
                        assert _worker_service_mode(observer, probe) == 'WAIT'
                        _assert_actual_ack_row(observer, transaction_id, supplied_ack)
                        raise RollBackProbe()
                _assert_actual_ack_row(journal, transaction_id, supplied_ack)

                # Corrupt local probe fields only; genuine SQL/child state is
                # unchanged. Wrong generation/manifest/epoch remain fatal.
                for attribute in ('journal_dcp_generation_id', 'journal_dcp_manifest_sha256'):
                    previous = getattr(probe, attribute)
                    setattr(probe, attribute, '0'*64)
                    with pytest.raises(base.StaleLease):_worker_service_mode(observer, probe)
                    setattr(probe, attribute, previous)
                previous = probe.journal_binding
                probe.journal_binding = base.WorkerBinding(base.WORKER,
                    previous.worker_incarnation, previous.sync_epoch+1)
                with pytest.raises(base.StaleLease):_worker_service_mode(observer, probe)
                probe.journal_binding = previous
                assert _worker_service_mode(observer, probe) == 'WAIT'
                _no_rollouts_or_updates(trainer, loader)

                result = real_activate(journal, transaction_id)
                assert observer.meta('dcp_bridge_state') == 'ACTIVE'
                assert _worker_service_mode(observer, probe) == 'ACTIVE'
                paused.append(transaction_id)
                return result
            finally:
                observer.close()

        monkeypatch.setattr(base.RolloutJournal, 'acknowledge_dcp_install', capture_real_ack)
        monkeypatch.setattr(base.RolloutJournal, 'activate_dcp_checkpoint', pause_before_actual_activation)
        assert manager.load() is True
        assert len(acknowledged) == len(paused) == 1
        assert loader.journal.dcp_bridge_state()['state'] == 'ACTIVE'
        _no_rollouts_or_updates(trainer, loader)
    finally:
        try:base._cleanup_active_contexts_preserving_primary(active)
        finally:dist.destroy_process_group()


@pytest.mark.parametrize('restore', [False, True], ids=['fresh-baseline', 'restore-baseline'])
def test_real_shadow_pool_ack_then_immediate_stop_has_exit_zero_and_empty_stage(
        tmp_path, monkeypatch, restore):
    """No status RPC, sleep, extra join deadline, task or optimizer update."""
    _require_cpu();shadow._init_cpu_dist(tmp_path)
    active = []
    try:
        run = tmp_path/'actual-immediate-stop';run.mkdir()
        trainer, _, _, _, loader, manager = shadow._shadow_context(monkeypatch, run)
        active.append((manager, loader))
        if restore:
            assert manager.load() is True
            _no_rollouts_or_updates(trainer, loader)
            base._finish(manager, loader, active)
            trainer, _, _, _, loader, manager = base._make_context(run, run_intent='same_run_resume')
            active.append((manager, loader))
        real_ack = base.RolloutJournal.acknowledge_dcp_install
        stopped, observed_exits, original_config = [], [], []

        def acknowledge_then_stop(journal, transaction_id, acknowledgement):
            result = real_ack(journal, transaction_id, acknowledgement)
            assert journal.directory.resolve() == (run/'journal').resolve()
            assert not stopped
            _assert_actual_ack_row(journal, transaction_id, acknowledgement)
            pool = shadow._pool(loader)
            assert set(pool._processes) == set(pool._events) == {base.WORKER}
            process = pool._processes[base.WORKER]
            incarnation = pool._incarnations[base.WORKER]
            assert acknowledgement['worker_incarnation'] == incarnation
            worker_root = Path(pool.config.shadow_staging_root)/hashlib.sha256(base.WORKER.encode()).hexdigest()
            incarnation_root = worker_root/incarnation
            original_close = process.close
            original_config.append(pool.config.identity_dict())

            def record_original_close():
                # Spy only. Do not join, poll, alter exit values or swallow the
                # original close. The real pool owns the only stop deadlines.
                observed_exits.append((process.exitcode, process.is_alive()))
                return original_close()
            monkeypatch.setattr(process, 'close', record_original_close)
            stopped.append((pool, worker_root, incarnation_root, transaction_id, dict(acknowledgement)))
            # Immediately after the actual owner ACK transaction committed,
            # before the caller's separate bridge activation transaction.
            pool._events[base.WORKER].set()
            return result

        monkeypatch.setattr(base.RolloutJournal, 'acknowledge_dcp_install', acknowledge_then_stop)
        assert manager.load() is True
        assert len(stopped) == 1
        _no_rollouts_or_updates(trainer, loader)
        pool, worker_root, incarnation_root, transaction_id, acknowledgement = stopped[0]
        loader.close_sampler_workers()  # sole original bounded join/terminate/kill
        assert observed_exits == [(0, False)]
        assert pool.failed_exitcodes == {} and pool.stage_cleanup_errors == {}
        assert pool.config.identity_dict() == original_config[0]
        assert pool._processes == {} and pool._connections == {} and pool._events == {}
        assert not incarnation_root.exists() and not incarnation_root.is_symlink()
        if worker_root.exists():
            assert not worker_root.is_symlink() and list(worker_root.iterdir()) == []
        _assert_actual_ack_row(loader.journal, transaction_id, acknowledgement)
        _no_rollouts_or_updates(trainer, loader)
    finally:
        try:base._cleanup_active_contexts_preserving_primary(active)
        finally:dist.destroy_process_group()

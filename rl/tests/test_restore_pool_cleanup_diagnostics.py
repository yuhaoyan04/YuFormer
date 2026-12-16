"""Unexecuted synthetic drafts: preserve strict close failures and safe reasons."""
from types import SimpleNamespace
import json
import sqlite3
import threading

import pytest
from yuformer_rl import schema4_sampler_pool as pools
from yuformer_rl.schema4_sampler_worker import _worker_service_mode_snapshot
from yuformer_rl.online_training import StaleLease


class Process:
    def __init__(self, exitcode=0, alive=False, stubborn=False):
        self.exitcode=exitcode;self.alive=alive;self.stubborn=stubborn;self.closed=False
    def join(self, seconds): assert seconds >= 0
    def is_alive(self): return self.alive
    def terminate(self):
        if not self.stubborn:self.alive=False;self.exitcode=-15
    def kill(self):
        if not self.stubborn:self.alive=False;self.exitcode=-9
    def close(self): self.closed=True


def bare_pool(tmp_path, process):
    pool=object.__new__(pools.Schema4SamplerPool)
    pool.config=SimpleNamespace(child_stop_timeout_seconds=.001,install_mode='shadow_cpu_v2',
                                shadow_staging_root=str(tmp_path))
    pool._processes={'worker':process};pool._connections={};pool._events={}
    pool._incarnations={};pool._coordinator=None;pool._terminal=False
    pool.failed_exitcodes={};pool.stage_cleanup_errors={}
    return pool


def test_nonzero_child_exit_remains_failure_with_numeric_reason(tmp_path):
    pool=bare_pool(tmp_path,Process(exitcode=1))
    with pytest.raises(pools.SamplerPoolCleanupError) as caught:pool.close()
    diagnostic=caught.value.cleanup_diagnostic
    assert diagnostic['reason_codes']==['child_exit_failed']
    assert diagnostic['failed_exit_codes']==[1]
    assert pool.failed_exitcodes=={'worker':1}
    with pytest.raises(pools.SamplerPoolCleanupError) as repeated:pool.close()
    assert repeated.value is caught.value


def test_forced_termination_does_not_turn_cleanup_into_pass(tmp_path):
    pool=bare_pool(tmp_path,Process(exitcode=None,alive=True))
    with pytest.raises(pools.SamplerPoolCleanupError) as caught:pool.close()
    assert caught.value.cleanup_diagnostic['failed_exit_codes']==[-15]


def test_surviving_child_still_requires_quarantine(tmp_path):
    pool=bare_pool(tmp_path,Process(exitcode=None,alive=True,stubborn=True))
    with pytest.raises(pools.SamplerPoolCleanupError) as caught:pool.close()
    assert caught.value.cleanup_diagnostic['reason_codes']==['children_survived']
    assert caught.value.cleanup_diagnostic['surviving_children']==1


def test_orphan_cleanup_error_is_retained_without_message_or_worker_path(tmp_path,monkeypatch):
    pool=bare_pool(tmp_path,Process());pool._incarnations={'worker':'incarnation'}
    def refused(path):raise RuntimeError('/private/runtime/secret staging payload')
    monkeypatch.setattr(pools,'cleanup_empty_incarnation_stage_root',refused)
    with pytest.raises(pools.SamplerPoolCleanupError) as caught:pool.close()
    report=caught.value.cleanup_diagnostic
    assert report['reason_codes']==['stage_cleanup_failed']
    assert report['stage_cleanup_error_count']==1
    assert report['error_types']==['RuntimeError']
    assert '/private' not in json.dumps(report) and 'worker' not in json.dumps(report)


def test_schema_rejects_arbitrary_message_or_path_fields():
    report=pools.SamplerPoolCleanupError('child_exit_failed',failed_exitcodes={'w':1}).cleanup_diagnostic
    report['message']='/private/secret'
    with pytest.raises(ValueError):pools.validate_pool_cleanup_diagnostic(report)


def test_phase_outer_error_retains_only_bounded_structured_cleanup(monkeypatch):
    import torch.distributed as dist
    from yuformer_rl_ext import full152_native_callbacks as callbacks
    from yuformer_rl_ext import full152_native_phases as phases
    error=pools.SamplerPoolCleanupError('child_exit_failed',failed_exitcodes={'private-worker':1})
    class Pool:
        def close(self):raise error
    journal=SimpleNamespace(close=lambda:None)
    trainer=SimpleNamespace(close=lambda:None,dataloader=SimpleNamespace(journal=journal))
    monkeypatch.setattr(callbacks,'_POOL',Pool());monkeypatch.setattr(callbacks,'_runtime_rank',lambda trainer:0)
    packets=[]
    monkeypatch.setattr(dist,'broadcast_object_list',lambda packet,src:packets.append(packet[0]))
    monkeypatch.setattr(dist,'barrier',lambda:None)
    with pytest.raises(RuntimeError) as caught:phases._close(trainer,journal)
    assert packets[0]['reason_codes']==['child_exit_failed']
    assert caught.value.cleanup_diagnostics[0]['failed_exit_codes']==[1]
    assert 'private-worker' not in str(caught.value)


class PausedActivationJournal:
    """One real SQLite ACK row; owner deliberately pauses before ACTIVE commit."""
    def __init__(self):
        self.config={'sampler_contract_sha256':'S'}
        self.values={'dcp_bridge_state':'RECOVERING','dispatch_next_update':2,'epoch':5,
            'dcp_durable_generation_id':'G','dcp_durable_manifest_sha256':'M',
            'dcp_durable_step':2,'policy_head_sha256':'H'}
        self.binding={'incarnation':'I','sync_epoch':7,'policy_head_sha':None,
            'acknowledged_epoch':None,'version':None,'weights':None,'sampler_contract_sha':None}
        self.head={'policy_head_sha256':'H','policy_revision':2,'actor_weight_sha256':'W',
                   'sampler_contract_sha256':'S'}
        self.tx={'state':'ACTIVE','generation_id':'G','manifest_sha':'M',
                 'expected_post_step':2,'actor_weight_sha':'W'}
        self.db=sqlite3.connect(':memory:',check_same_thread=False)
        self.db.execute('CREATE TABLE dcp_install_acks(transaction_id,worker,incarnation,sync_epoch,'
                        'policy_head_sha,manifest_sha,actor_weight_sha,sampler_contract_sha)')
    def meta(self,name):return self.values[name]
    def active_dcp_resume_context(self):return {'transaction_id':'T','generation_id':'G',
                                               'manifest_sha256':'M','step':2}
    def dcp_checkpoint_transaction(self,name):assert name=='T';return self.tx
    def worker_binding(self,name):assert name=='worker';return dict(self.binding)
    def sampler_policy_head(self):return dict(self.head)
    def record_ack(self):
        self.db.execute('INSERT INTO dcp_install_acks VALUES(?,?,?,?,?,?,?,?)',
                        ('T','worker','I',7,'H','M','W','S'));self.db.commit()
        self.binding.update(policy_head_sha='H',acknowledged_epoch=5,version=2,
                            weights='W',sampler_contract_sha='S')


def installed_worker():
    return SimpleNamespace(name='worker',worker_incarnation='I',
        journal_binding=SimpleNamespace(worker_incarnation='I',sync_epoch=7),
        journal_head=SimpleNamespace(digest='H',actor_weight_sha256='W'),
        journal_dcp_transaction_id='T',journal_dcp_generation_id='G',journal_dcp_manifest_sha256='M')


def test_committed_ack_before_separate_activation_is_wait_then_active():
    journal=PausedActivationJournal();worker=installed_worker()
    committed=threading.Event();activate=threading.Event()
    def owner():
        journal.record_ack();committed.set()
        if activate.wait(2):journal.values['dcp_bridge_state']='ACTIVE'
    thread=threading.Thread(target=owner);thread.start()
    try:
        assert committed.wait(1)
        assert _worker_service_mode_snapshot(journal,worker)=='WAIT'
        # This interval must neither sample nor turn a valid worker stale.
        activate.set();thread.join(1);assert not thread.is_alive()
        assert _worker_service_mode_snapshot(journal,worker)=='ACTIVE'
    finally:
        activate.set();thread.join(2);journal.db.close()


@pytest.mark.parametrize('corruption',['no_ack_row','local_generation','binding_epoch','ack_digest'])
def test_recovering_wait_does_not_accept_stale_or_unrecorded_ack(corruption):
    journal=PausedActivationJournal();worker=installed_worker();journal.record_ack()
    try:
        if corruption=='no_ack_row':journal.db.execute('DELETE FROM dcp_install_acks')
        elif corruption=='local_generation':worker.journal_dcp_generation_id='old'
        elif corruption=='binding_epoch':journal.binding['acknowledged_epoch']=4
        else:journal.db.execute("UPDATE dcp_install_acks SET manifest_sha='old'")
        with pytest.raises(StaleLease):_worker_service_mode_snapshot(journal,worker)
    finally:journal.db.close()


def test_pipe_close_error_never_becomes_success(tmp_path):
    pool=bare_pool(tmp_path,Process())
    class BrokenPipe:
        def close(self):raise OSError('/private/pipe/error')
    pool._connections={'worker':BrokenPipe()}
    with pytest.raises(pools.SamplerPoolCleanupError) as caught:pool.close()
    assert caught.value.cleanup_diagnostic['reason_codes']==['pipe_close_failed']
    assert '/private' not in str(caught.value)

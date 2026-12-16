"""Additional synthetic drafts; no candidate was imported or run by reviewer."""
from types import SimpleNamespace

import pytest

from yuformer_rl import schema4_sampler_pool as pools
from test_restore_pool_cleanup_diagnostics import Process, bare_pool


def test_coordinator_error_does_not_skip_stage_or_process_handle_cleanup(tmp_path,monkeypatch):
    process=Process()
    pool=bare_pool(tmp_path,process)
    pool._incarnations={'worker':'incarnation'}
    cleanup=[]
    monkeypatch.setattr(pools,'cleanup_empty_incarnation_stage_root',lambda path:cleanup.append('stage'))
    def broken_coordinator():
        cleanup.append('coordinator')
        raise OSError('/private/coordinator/message')
    pool._coordinator=SimpleNamespace(close=broken_coordinator)
    with pytest.raises(pools.SamplerPoolCleanupError) as caught:
        pool.close()
    assert cleanup==['coordinator','stage']
    assert process.closed and pool._processes=={}
    assert caught.value.cleanup_diagnostic['reason_codes']==['coordinator_close_failed']
    assert caught.value.cleanup_diagnostic['error_types']==['OSError']
    assert '/private' not in str(caught.value)
    with pytest.raises(pools.SamplerPoolCleanupError) as repeated:
        pool.close()
    assert repeated.value is caught.value


@pytest.mark.parametrize('rank',[0,1])
def test_global_pool_packet_survives_a_local_journal_close_error(rank,monkeypatch):
    import torch.distributed as dist
    from yuformer_rl_ext import full152_native_callbacks as callbacks
    pool_error=pools.SamplerPoolCleanupError('child_exit_failed',failed_exitcodes={'private-worker':1})
    diagnostic=pool_error.cleanup_diagnostic
    class Pool:
        def close(self):raise pool_error
    closed=[]
    local_error=OSError('/private/journal/message')
    def journal_close():
        closed.append('journal')
        raise local_error
    packets=[]
    def broadcast(packet,src):
        assert src==0
        if rank==0:assert packet[0]==diagnostic
        else:packet[0]=diagnostic
        packets.append(packet[0])
    monkeypatch.setattr(callbacks,'_POOL',Pool() if rank==0 else None)
    monkeypatch.setattr(callbacks,'_runtime_rank',lambda trainer:rank)
    monkeypatch.setattr(dist,'broadcast_object_list',broadcast)
    monkeypatch.setattr(dist,'barrier',lambda:closed.append('barrier'))
    with pytest.raises(RuntimeError) as caught:
        callbacks.close_rankzero_pool(trainer=object(),journal=SimpleNamespace(close=journal_close))
    assert closed==['barrier','journal'] and packets==[diagnostic]
    assert caught.value.cleanup_diagnostic==diagnostic
    assert '/private' not in str(caught.value)
    assert getattr(caught.value,'__notes__',[])==['journal close also raised OSError']


def test_journal_close_error_without_pool_error_still_fails(monkeypatch):
    import torch.distributed as dist
    from yuformer_rl_ext import full152_native_callbacks as callbacks
    error=OSError('synthetic journal close failure')
    def close():raise error
    monkeypatch.setattr(callbacks,'_POOL',None)
    monkeypatch.setattr(callbacks,'_runtime_rank',lambda trainer:0)
    monkeypatch.setattr(dist,'broadcast_object_list',lambda packet,src:None)
    monkeypatch.setattr(dist,'barrier',lambda:None)
    with pytest.raises(OSError) as caught:
        callbacks.close_rankzero_pool(trainer=object(),journal=SimpleNamespace(close=close))
    assert caught.value is error

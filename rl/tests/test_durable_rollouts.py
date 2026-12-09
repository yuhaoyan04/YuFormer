from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import pytest

from yuformer_rl.durable_rollouts import Limits, RolloutJournal, StaleLease, digest, CHECKPOINT_STATUS
from yuformer_rl.policy_queue import Rollout

CONTRACT = {'toy_only_checkpoint_contract': 1}
WEIGHT = 'a'*64
NEXT_WEIGHT = 'b'*64
LIMITS = Limits(group_size=2, max_response_tokens=3, vocab_size=16,
    max_live_groups=3, max_live_tokens=18, max_live_payload_bytes=1 << 20,
    max_blob_bytes=1 << 18, max_total_tasks=20, max_attempts=2)


class ManualClockJournal(RolloutJournal):
    """Test-only private clock injection; production APIs expose no now_ns."""
    def __init__(self, *args, **kwargs):
        self.test_monotonic_ns = 0
        super().__init__(*args, **kwargs)

    def _monotonic_ns(self):
        return self.test_monotonic_ns


def set_time(store, value):
    store.test_monotonic_ns = value


def journal(path, coordinator=True, **changes):
    return ManualClockJournal(path, **{'run_sha256': 'c'*64, 'checkpoint_contract_sha256': digest(CONTRACT),
        'workers': ['w0', 'w1'], 'base_version': 1, 'base_weight_sha256': WEIGHT,
        'limits': LIMITS, 'coordinator': coordinator, **changes})


def ack(store, version=1, weights=WEIGHT):
    store.acknowledge_policy(version, weights, {w: (version, weights) for w in ('w0', 'w1')})


def enqueue(store, n):
    task_id = digest(n)
    store.enqueue(task_id, prompt_id='prompt', prompt_sha256='d'*64, seed=n)
    return task_id


def group(lease):
    spec = lease['spec']
    return [Rollout('prompt', f'{lease["task_id"]}:0', spec['policy_version'], spec['weight_sha256'],
        (1, 0), (-.7, -.8), 0., True),
        Rollout('prompt', f'{lease["task_id"]}:1', spec['policy_version'], spec['weight_sha256'],
        (2, 3, 4), (-1., -2., -3.), 1., False)]


def checkpoint(path, version, weight, binding=None):
    path.mkdir()
    payload = b'synthetic protocol fixture; not a real optimizer checkpoint'
    (path/'state.pt').write_bytes(payload)
    manifest = {'status': CHECKPOINT_STATUS, 'contract': CONTRACT, 'policy_version': version,
        'total_optimizer_updates': version, 'actor_sha256': weight,
        'state': {'file': 'state.pt', 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}}
    if binding is not None:
        manifest['rollout_journal'] = binding
    (path/'checkpoint.json').write_text(json.dumps(manifest))
    return path


def complete_one(store, n=1):
    task_id = enqueue(store, n)
    set_time(store, 100)
    lease = store.claim('w0', version=1, weights=WEIGHT)
    set_time(store, 101)
    assert store.complete(lease, group(lease), sampler_state={'rng': 'opaque'})
    return task_id, lease


def test_complete_groups_roundtrip_and_idempotency_without_duplicate_consumption(tmp_path):
    store = journal(tmp_path/'run')
    try:
        ack(store)
        task_id, lease = complete_one(store)
        assert store.result(task_id) == (group(lease), {'rng': 'opaque'})
        result_before = store.result(task_id)
        row_before = store.db.execute('SELECT payload,payload_sha FROM tasks WHERE id=?',
            (task_id,)).fetchone()
        set_time(store, 102)
        assert not store.complete(lease, group(lease), sampler_state={'rng': 'opaque'})
        changed = group(lease)
        changed[0] = replace(changed[0], reward=.5)
        with pytest.raises(ValueError, match='conflicting .*payload'):
            set_time(store, 103)
            store.complete(lease, changed, sampler_state={'rng': 'opaque'})
        row_after = store.db.execute('SELECT payload,payload_sha FROM tasks WHERE id=?',
            (task_id,)).fetchone()
        assert row_after['payload_sha'] == row_before['payload_sha']
        assert row_after['payload'] == row_before['payload']
        assert store.result(task_id) == result_before
        assert store.state()['tasks'] == {'READY': 1}
    finally:
        store.close()


def test_expired_worker_lease_retries_with_fence_and_bounded_attempts(tmp_path):
    store = journal(tmp_path/'run')
    try:
        ack(store)
        enqueue(store, 1)
        set_time(store, 0)
        old = store.claim('w0', version=1, weights=WEIGHT, lease_seconds=1)
        set_time(store, 1000000001)
        new = store.claim('w1', version=1, weights=WEIGHT, lease_seconds=1)
        assert new['task_id'] == old['task_id'] and new['attempt'] == 2 and new['token'] != old['token']
        with pytest.raises(StaleLease):
            set_time(store, 1000000002)
            store.complete(old, group(old))
        set_time(store, 2000000002)
        assert store.claim('w0', version=1, weights=WEIGHT) is None
        assert store.state()['tasks'] == {'FAILED': 1}
    finally:
        store.close()


def test_owner_restart_requires_model_ack_and_fences_old_worker(tmp_path):
    store = journal(tmp_path/'run')
    ack(store)
    enqueue(store, 1)
    set_time(store, 0)
    old = store.claim('w0', version=1, weights=WEIGHT)
    client = journal(tmp_path/'run', coordinator=False)
    store.close()
    try:
        with pytest.raises(StaleLease, match='live exclusive coordinator'):
            set_time(client, 1)
            client.claim('w1', version=1, weights=WEIGHT)
        store = journal(tmp_path/'run')
        with pytest.raises(ValueError, match='ACK'):
            set_time(store, 1)
            store.claim('w0', version=1, weights=WEIGHT)
        with pytest.raises(StaleLease):
            client.complete(old, group(old))
        ack(store)
        set_time(client, 2)
        new = client.claim('w1', version=1, weights=WEIGHT)
        assert new['epoch'] != old['epoch']
        set_time(client, 3)
        assert client.complete(new, group(new))
    finally:
        client.close()
        store.close()


def test_uncertain_update_cannot_accept_work_and_commits_only_bound_checkpoint(tmp_path):
    store = journal(tmp_path/'run')
    ack(store)
    task_id, lease = complete_one(store)
    binding = store.begin_update([task_id])
    store.close()
    store = journal(tmp_path/'run')
    try:
        assert store.pending_update() == binding
        ack(store)
        with pytest.raises(ValueError, match='prepared optimizer'):
            enqueue(store, 2)
        unbound = checkpoint(tmp_path/'unbound', 2, NEXT_WEIGHT)
        with pytest.raises(ValueError, match='bind the exact'):
            store.finalize_update(binding['update_id'], unbound, {w: (2, NEXT_WEIGHT) for w in ('w0', 'w1')})
        good = checkpoint(tmp_path/'good', 2, NEXT_WEIGHT, binding)
        acknowledgements = {w: (2, NEXT_WEIGHT) for w in ('w0', 'w1')}
        assert store.finalize_update(binding['update_id'], good, acknowledgements)
        assert not store.finalize_update(binding['update_id'], good, acknowledgements)
        set_time(store, 200)
        assert not store.complete(lease, group(lease), sampler_state={'rng': 'opaque'})
        assert store.state()['updates'] == {'COMMITTED': 1}
        assert store.state()['policy_version'] == 2
        assert store.state()['tasks'] == {'DONE': 1}
        with pytest.raises(ValueError, match='no retained'):
            store.result(task_id)
    finally:
        store.close()


def test_abort_requires_preceding_model_checkpoint_then_reuses_complete_groups(tmp_path):
    store = journal(tmp_path/'run')
    try:
        ack(store)
        task_id, lease = complete_one(store)
        binding = store.begin_update([task_id])
        wrong = checkpoint(tmp_path/'wrong', 2, NEXT_WEIGHT, binding)
        with pytest.raises(ValueError, match='preceding'):
            store.abort_update_after_restore(binding['update_id'], wrong)
        old = checkpoint(tmp_path/'old', 1, WEIGHT)
        store.abort_update_after_restore(binding['update_id'], old)
        with pytest.raises(ValueError, match='ACK'):
            store.begin_update([task_id])
        ack(store)
        assert store.result(task_id)[0] == group(lease)
        assert store.begin_update([task_id]) == binding
    finally:
        store.close()


@pytest.mark.parametrize('kind', ['truncated', 'mixed', 'nan', 'positive_logprob', 'duplicate', 'eos', 'boolean_version'])
def test_invalid_or_partial_generation_never_becomes_ready(tmp_path, kind):
    store = journal(tmp_path/'run')
    try:
        ack(store)
        enqueue(store, 1)
        set_time(store, 0)
        lease = store.claim('w0', version=1, weights=WEIGHT)
        rows = group(lease)
        if kind == 'truncated':
            rows[1] = replace(rows[1], response_ids=(2,), behavior_logprobs=(-1.,))
        elif kind == 'mixed':
            rows[1] = replace(rows[1], weight_sha256=NEXT_WEIGHT)
        elif kind == 'nan':
            rows[1] = replace(rows[1], reward=float('nan'))
        elif kind == 'positive_logprob':
            rows[1] = replace(rows[1], behavior_logprobs=(1., -2., -3.))
        elif kind == 'duplicate':
            rows[1] = rows[0]
        elif kind == 'eos':
            rows[0] = replace(rows[0], response_ids=(0, 1))
        else:
            rows[0] = replace(rows[0], policy_version=True)
        with pytest.raises(ValueError):
            set_time(store, 1)
            store.complete(lease, rows)
        assert store.state()['tasks'] == {'LEASED': 1}
    finally:
        store.close()


def test_backpressure_and_stale_policy_groups_discarded_after_commit(tmp_path):
    store = journal(tmp_path/'run')
    try:
        ack(store)
        task_id, _ = complete_one(store)
        enqueue(store, 2)
        enqueue(store, 3)
        with pytest.raises(ValueError, match='backpressure'):
            enqueue(store, 4)
        binding = store.begin_update([task_id])
        good = checkpoint(tmp_path/'good', 2, NEXT_WEIGHT, binding)
        store.finalize_update(binding['update_id'], good, {w: (2, NEXT_WEIGHT) for w in ('w0', 'w1')})
        assert store.state()['tasks'] == {'DISCARDED': 2, 'DONE': 1}
        with pytest.raises(StaleLease):
            store.claim('w0', version=1, weights=WEIGHT)
        assert enqueue(store, 4)
    finally:
        store.close()


def test_another_coordinator_and_foreign_contract_cannot_modify_existing_journal(tmp_path):
    store = journal(tmp_path/'run')
    try:
        with pytest.raises(BlockingIOError):
            journal(tmp_path/'run')
        ack(store)
        enqueue(store, 1)
    finally:
        store.close()
    with pytest.raises(ValueError, match='contract mismatch'):
        journal(tmp_path/'run', checkpoint_contract_sha256='e'*64)
    store = journal(tmp_path/'run')
    try:
        assert store.state()['tasks'] == {'QUEUED': 1}
    finally:
        store.close()


def test_verifier_failure_retries_are_bounded_and_never_become_incorrect_rewards(tmp_path):
    store = journal(tmp_path/'run')
    try:
        ack(store)
        task_id = enqueue(store, 1)
        set_time(store, 0)
        first = store.claim('w0', version=1, weights=WEIGHT)
        set_time(store, 1)
        assert store.fail_lease(first, 'VERIFIER_INFRA_ERROR') == 'QUEUED'
        set_time(store, 2)
        second = store.claim('w1', version=1, weights=WEIGHT)
        set_time(store, 3)
        assert store.fail_lease(second, 'VERIFIER_INFRA_ERROR') == 'FAILED'
        assert store.state()['tasks'] == {'FAILED': 1}
        assert store.state()['updates'] == {}
        with pytest.raises(ValueError, match='no retained'):
            store.result(task_id)
    finally:
        store.close()


def test_independent_concurrent_clients_never_lease_one_task_twice(tmp_path):
    path=tmp_path/'run';store=journal(path)
    try:
        ack(store)
        for n in (1,2,3):enqueue(store,n)
        def work(name):
            client=journal(path,coordinator=False)
            try:
                set_time(client, 0)
                lease=client.claim(name,version=1,weights=WEIGHT)
                set_time(client, 1)
                assert client.complete(lease,group(lease))
                return lease['task_id']
            finally:client.close()
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks=list(pool.map(work,['w0','w1']))
        assert len(set(tasks))==2
        assert store.state()['tasks']=={'QUEUED':1,'READY':2}
    finally:store.close()


@pytest.mark.parametrize('kind', ['nfs', 'old_sqlite'])
def test_unqualified_filesystem_or_sqlite_rejected_before_creating_files(tmp_path, monkeypatch, kind):
    from yuformer_rl import durable_rollouts
    if kind == 'nfs':
        monkeypatch.setattr(durable_rollouts.subprocess, 'check_output', lambda *a, **kw: 'nfs\n')
    else:
        monkeypatch.setattr(durable_rollouts.sqlite3, 'sqlite_version_info', (3, 51, 2))
    with pytest.raises(ValueError):
        journal(tmp_path/'run')
    assert not (tmp_path/'run').exists()

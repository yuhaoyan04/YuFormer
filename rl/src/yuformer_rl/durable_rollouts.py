"""Local, bounded rollout delivery and checkpoint-coupled consumption journal.

Delivery retries are idempotent. Optimizer recovery still requires restoring a
verified actor checkpoint before resolving a prepared transaction.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import threading
import time
import uuid

from .policy_queue import Rollout

CHECKPOINT_STATUS = 'COMPLETE_CPU_REFERENCE_QUIESCENT_RL_CHECKPOINT'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def identity(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('explicit SHA256 identity required')
    return value


def file_sha(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1 << 20):
            result.update(block)
    return result.hexdigest()


def require_local_storage(path):
    probe = Path(path).resolve()
    while not probe.exists():
        probe = probe.parent
    kind = subprocess.check_output(['findmnt', '-n', '-o', 'FSTYPE', '-T', str(probe)],
        text=True, timeout=5).strip()
    if kind not in ('overlay', 'ext4', 'ext3', 'ext2', 'xfs', 'btrfs', 'zfs', 'f2fs'):
        raise ValueError('rollout WAL requires qualified local storage, not '+kind)
    if sqlite3.sqlite_version_info < (3, 51, 3):
        raise ValueError('rollout WAL requires SQLite >=3.51.3 with WAL-reset fix')
    return kind


@dataclass(frozen=True)
class Limits:
    group_size: int = 8
    max_response_tokens: int = 8192
    vocab_size: int = 65536
    eos_token_id: int = 0
    max_live_groups: int = 64
    max_live_tokens: int = 4194304
    max_live_payload_bytes: int = 512 << 20
    max_blob_bytes: int = 16 << 20
    max_total_tasks: int = 1000000
    max_attempts: int = 3

    def __post_init__(self):
        values = asdict(self)
        if (any(type(v) is not int or v < 1 for k, v in values.items() if k != 'eos_token_id')
                or type(self.eos_token_id) is not int or not 0 <= self.eos_token_id < self.vocab_size
                or not 2 <= self.group_size <= 64 or self.max_response_tokens > 65536
                or self.max_live_groups > 4096 or self.max_live_tokens > 1 << 26
                or self.max_live_payload_bytes > 1 << 30 or self.max_blob_bytes > 64 << 20
                or self.max_total_tasks > 1000000 or self.max_attempts > 10):
            raise ValueError('invalid/unbounded rollout journal limits')


class StaleLease(ValueError):
    pass


class RolloutJournal:
    def __init__(self, directory, *, run_sha256, checkpoint_contract_sha256, workers,
            base_version, base_weight_sha256, limits=Limits(), coordinator=False):
        self.directory = Path(directory)
        self.owner = coordinator
        self.db, self.owner_file = None, None
        self.lock = threading.RLock()
        self.limits = limits
        if (type(base_version) is not int or not 0 <= base_version < 2**62 or not workers
                or len(set(workers)) != len(workers)
                or any(not isinstance(w, str) or not w or len(w.encode()) > 128 for w in workers)):
            raise ValueError('invalid journal policy/worker roster')
        self.config = {'schema_version': 1, 'run_sha256': identity(run_sha256),
            'checkpoint_contract_sha256': identity(checkpoint_contract_sha256),
            'workers': sorted(workers), 'base_version': base_version,
            'base_weight_sha256': identity(base_weight_sha256), 'limits': asdict(limits)}
        self.storage = require_local_storage(self.directory)
        if self.directory.is_symlink():
            raise ValueError('journal directory must not be a symlink')
        if not coordinator and not (self.directory/'journal.sqlite').is_file():
            raise ValueError('worker cannot create a journal')
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            database = self.directory/'journal.sqlite'
            if database.is_symlink() or (self.directory/'coordinator.lock').is_symlink():
                raise ValueError('journal data/owner paths must not be symlinks')
            if coordinator:
                self.owner_file = (self.directory/'coordinator.lock').open('a+b')
                fcntl.flock(self.owner_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            existed = database.exists()
            self.db = sqlite3.connect(database, timeout=5,
                isolation_level=None, check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            if existed:
                try:
                    old = self.db.execute("SELECT value FROM meta WHERE key='config'").fetchone()
                except sqlite3.DatabaseError as exc:
                    raise ValueError('existing file is not an initialized rollout journal') from exc
                if old is None or json.loads(old[0]) != self.config:
                    raise ValueError('journal run/model/reward/prompt/sampling contract mismatch')
            else:
                os.chmod(database, 0o600)
            self.db.executescript('PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; '
                'PRAGMA busy_timeout=5000; PRAGMA cache_size=-16384; PRAGMA wal_autocheckpoint=256;')
            if coordinator:
                self.db.executescript('''CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
                    CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,spec TEXT,state TEXT,
                        version INTEGER,weights TEXT,reserved_tokens INTEGER,reserved_bytes INTEGER,
                        epoch INTEGER,lease TEXT,worker TEXT,deadline INTEGER,attempts INTEGER,
                        payload BLOB,payload_sha TEXT,payload_bytes INTEGER,update_id TEXT,reason TEXT);
                    CREATE INDEX IF NOT EXISTS task_state ON tasks(state,version,deadline);
                    CREATE TABLE IF NOT EXISTS updates(id TEXT PRIMARY KEY,binding TEXT,state TEXT,checkpoint TEXT,checkpoint_sha TEXT);
                    CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY,event TEXT,detail TEXT);
                ''')
            with self.transaction():
                rows = dict(self.db.execute('SELECT key,value FROM meta'))
                if not rows:
                    if not coordinator:
                        raise ValueError('journal is not initialized')
                    self.setmeta('config', self.config)
                    self.setmeta('epoch', 0)
                    self.setmeta('version', base_version)
                    self.setmeta('weights', base_weight_sha256)
                    self.setmeta('ack_epoch', -1)
                    self.setmeta('submitted', 0)
                elif self.meta('config') != self.config:
                    raise ValueError('journal run/model/reward/prompt/sampling contract mismatch')
                if coordinator:
                    self.setmeta('epoch', self.meta('epoch')+1)
                    self.setmeta('ack_epoch', -1)
                    self.db.execute("UPDATE tasks SET state=CASE WHEN attempts<? THEN 'QUEUED' ELSE 'FAILED' END,"
                        "lease=NULL,deadline=NULL,reason='OWNER_RECOVERY' WHERE state='LEASED'", (limits.max_attempts,))
                    self.event('OWNER_RECOVERY', {'epoch': self.meta('epoch')})
        except BaseException:
            self.close()
            raise

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                yield
                self.db.execute('COMMIT')
            except BaseException:
                self.db.execute('ROLLBACK')
                raise

    def meta(self, key):
        return json.loads(self.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()[0])

    def setmeta(self, key, value):
        self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)', (key, canonical(value).decode()))

    def event(self, event, detail):
        self.db.execute('INSERT INTO events(event,detail) VALUES(?,?)', (event, canonical(detail).decode()))

    def coordinator(self):
        if not self.owner:
            raise ValueError('operation requires the exclusive coordinator')

    def ready(self):
        self.check_coordinator_alive()
        if self.meta('ack_epoch') != self.meta('epoch'):
            raise ValueError('all workers must ACK restored exact weights before work')
        if self.db.execute("SELECT 1 FROM updates WHERE state='PREPARED'").fetchone():
            raise ValueError('prepared optimizer transaction must be resolved from checkpoint')

    def check_coordinator_alive(self):
        if self.owner:
            return
        with (self.directory/'coordinator.lock').open('rb') as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            fcntl.flock(probe, fcntl.LOCK_UN)
        raise StaleLease('worker requires a live exclusive coordinator')

    def acknowledge_policy(self, version, weights, acknowledgements):
        self.coordinator()
        with self.transaction():
            if version != self.meta('version') or weights != self.meta('weights'):
                raise ValueError('ACK must match the current checkpoint-coupled policy')
            self.check_acks(version, weights, acknowledgements)
            self.setmeta('ack_epoch', self.meta('epoch'))

    def check_acks(self, version, weights, acknowledgements):
        if (set(acknowledgements) != set(self.config['workers'])
                or any(not isinstance(v, (list, tuple)) or len(v) != 2 or type(v[0]) is not int
                    or tuple(v) != (version, weights) for v in acknowledgements.values())):
            raise ValueError('every worker must ACK the exact version and weight SHA')

    def enqueue(self, task_id, *, prompt_id, prompt_sha256, seed, max_new_tokens=None):
        self.coordinator()
        identity(task_id)
        cap = self.limits.max_response_tokens if max_new_tokens is None else max_new_tokens
        if (not isinstance(prompt_id, str) or not prompt_id or len(prompt_id.encode()) > 256
                or type(seed) is not int or not 0 <= seed < 2**63
                or type(cap) is not int or not 1 <= cap <= self.limits.max_response_tokens):
            raise ValueError('invalid immutable generation request')
        tokens = cap*self.limits.group_size
        reserved = tokens*64+self.limits.group_size*4096+(64 << 10)
        if reserved > self.limits.max_blob_bytes:
            raise ValueError('requested group exceeds explicit serialized payload budget')
        with self.transaction():
            self.ready()
            spec = {'task_id': task_id, 'prompt_id': prompt_id, 'prompt_sha256': identity(prompt_sha256),
                'seed': seed, 'max_new_tokens': cap, 'policy_version': self.meta('version'),
                'weight_sha256': self.meta('weights')}
            previous = self.db.execute('SELECT spec FROM tasks WHERE id=?', (task_id,)).fetchone()
            if previous:
                if json.loads(previous[0]) != spec:
                    raise ValueError('task ID reused with another immutable request')
                return False
            count, live_tokens, live_bytes = self.db.execute("SELECT count(*),coalesce(sum(reserved_tokens),0),"
                "coalesce(sum(reserved_bytes),0) FROM tasks WHERE state IN ('QUEUED','LEASED','READY','UPDATING')").fetchone()
            if (count >= self.limits.max_live_groups or live_tokens+tokens > self.limits.max_live_tokens
                    or live_bytes+reserved > self.limits.max_live_payload_bytes
                    or self.meta('submitted') >= self.limits.max_total_tasks):
                raise ValueError('durable rollout backpressure/rotation budget exhausted')
            self.db.execute("INSERT INTO tasks(id,spec,state,version,weights,reserved_tokens,reserved_bytes,attempts) "
                "VALUES(?,?,'QUEUED',?,?,?,?,0)", (task_id, canonical(spec).decode(), spec['policy_version'],
                    spec['weight_sha256'], tokens, reserved))
            self.setmeta('submitted', self.meta('submitted')+1)
            return True

    def claim(self, worker, *, version, weights, lease_seconds=30, now_ns=None):
        if worker not in self.config['workers'] or type(lease_seconds) is not int or not 1 <= lease_seconds <= 3600:
            raise ValueError('invalid worker or bounded lease duration')
        now = time.monotonic_ns() if now_ns is None else now_ns
        if type(now) is not int or not 0 <= now < 2**62:
            raise ValueError('invalid monotonic lease clock')
        with self.transaction():
            self.ready()
            if version != self.meta('version') or weights != self.meta('weights'):
                raise StaleLease('worker has not installed current exact weights')
            self.db.execute("UPDATE tasks SET state=CASE WHEN attempts<? THEN 'QUEUED' ELSE 'FAILED' END,"
                "lease=NULL,reason='LEASE_EXPIRED' WHERE state='LEASED' AND deadline<=?", (self.limits.max_attempts, now))
            row = self.db.execute("SELECT id,spec,attempts FROM tasks WHERE state='QUEUED' AND version=? ORDER BY rowid LIMIT 1", (version,)).fetchone()
            if row is None:
                return None
            token = uuid.uuid4().hex
            epoch = self.meta('epoch')
            deadline = now+lease_seconds*1000000000
            self.db.execute("UPDATE tasks SET state='LEASED',epoch=?,lease=?,worker=?,deadline=?,attempts=attempts+1 WHERE id=?",
                (epoch, token, worker, deadline, row['id']))
            return {'task_id': row['id'], 'token': token, 'epoch': epoch, 'worker': worker,
                'deadline_ns': deadline, 'attempt': row['attempts']+1, 'spec': json.loads(row['spec'])}

    def valid_lease(self, lease, row, now):
        self.check_coordinator_alive()
        if (row is None or row['state'] != 'LEASED' or row['lease'] != lease['token']
                or row['worker'] != lease['worker'] or row['epoch'] != lease['epoch']
                or row['epoch'] != self.meta('epoch') or now >= row['deadline']):
            raise StaleLease('expired, replaced or fenced rollout lease')

    def result_body(self, spec, group, sampler_state):
        if len(group) != self.limits.group_size:
            raise ValueError('incomplete rollout group')
        expected = {f'{spec["task_id"]}:{i}' for i in range(self.limits.group_size)}
        if {r.rollout_id for r in group} != expected:
            raise ValueError('stable task/sample rollout identities required')
        for r in group:
            n = len(r.response_ids)
            if (r.prompt_id != spec['prompt_id'] or type(r.policy_version) is not int or r.policy_version != spec['policy_version']
                    or r.weight_sha256 != spec['weight_sha256'] or type(r.terminated) is not bool
                    or not 1 <= n <= spec['max_new_tokens'] or n != len(r.behavior_logprobs)
                    or any(type(t) is not int or not 0 <= t < self.limits.vocab_size for t in r.response_ids)
                    or any(type(v) not in (float, int) or not math.isfinite(v) or v > 1e-6 for v in r.behavior_logprobs)
                    or type(r.reward) not in (int, float) or not math.isfinite(r.reward)
                    or (r.terminated and r.response_ids[-1] != self.limits.eos_token_id)
                    or (not r.terminated and (n != spec['max_new_tokens'] or self.limits.eos_token_id in r.response_ids))
                    or self.limits.eos_token_id in r.response_ids[:-1]):
                raise ValueError('invalid/mixed policy, unfinished response or nonfinite rollout')
        if len(canonical(sampler_state)) > 64 << 10:
            raise ValueError('sampler state exceeds explicit64KiB budget')
        body = canonical({'rollouts': [asdict(r) for r in sorted(group, key=lambda r: r.rollout_id)],
            'sampler_state': sampler_state})
        if len(body) > self.limits.max_blob_bytes:
            raise ValueError('rollout payload byte budget exceeded')
        return body

    def complete(self, lease, group, *, sampler_state=None, now_ns=None):
        now = time.monotonic_ns() if now_ns is None else now_ns
        if type(now) is not int or not 0 <= now < 2**62:
            raise ValueError('invalid monotonic lease clock')
        with self.transaction():
            row = self.db.execute('SELECT * FROM tasks WHERE id=?', (lease['task_id'],)).fetchone()
            if row is None:
                raise StaleLease('unknown task')
            body = self.result_body(json.loads(row['spec']), group, sampler_state)
            sha = hashlib.sha256(body).hexdigest()
            if row['payload_sha'] is not None:
                if row['payload_sha'] != sha:
                    raise ValueError('idempotent completion has a conflicting payload')
                return False
            self.valid_lease(lease, row, now)
            if len(body) > row['reserved_bytes']:
                raise ValueError('result exceeds reserved serialization budget')
            self.db.execute("UPDATE tasks SET state='READY',payload=?,payload_sha=?,payload_bytes=? WHERE id=?",
                (body, sha, len(body), lease['task_id']))
            return True

    def result(self, task_id):
        with self.lock:
            row = self.db.execute('SELECT payload,payload_sha FROM tasks WHERE id=?', (task_id,)).fetchone()
            if row is None or row['payload'] is None:
                raise ValueError('no retained complete result for task')
            if hashlib.sha256(row['payload']).hexdigest() != row['payload_sha']:
                raise ValueError('durable rollout payload checksum mismatch')
            body = json.loads(row['payload'])
            return [Rollout(**{**r, 'response_ids': tuple(r['response_ids']),
                'behavior_logprobs': tuple(r['behavior_logprobs'])}) for r in body['rollouts']], body['sampler_state']

    def fail_lease(self, lease, reason, *, retryable=True, now_ns=None):
        if reason not in ('WORKER_ERROR', 'VERIFIER_INFRA_ERROR', 'GENERATION_CANCELLED') or type(retryable) is not bool:
            raise ValueError('bounded infrastructure failure classification required')
        now = time.monotonic_ns() if now_ns is None else now_ns
        if type(now) is not int or not 0 <= now < 2**62:
            raise ValueError('invalid monotonic lease clock')
        with self.transaction():
            row = self.db.execute('SELECT * FROM tasks WHERE id=?', (lease['task_id'],)).fetchone()
            self.valid_lease(lease, row, now)
            state = 'QUEUED' if retryable and row['attempts'] < self.limits.max_attempts else 'FAILED'
            self.db.execute('UPDATE tasks SET state=?,lease=NULL,deadline=NULL,reason=? WHERE id=?',
                (state, reason, lease['task_id']))
            self.event('INFRASTRUCTURE_FAILURE', {'task_id': lease['task_id'], 'reason': reason, 'state': state})
            return state

    def begin_update(self, task_ids):
        self.coordinator()
        if not task_ids or len(set(task_ids)) != len(task_ids):
            raise ValueError('distinct complete tasks required for update')
        with self.transaction():
            self.ready()
            rows = [self.db.execute('SELECT * FROM tasks WHERE id=?', (t,)).fetchone() for t in sorted(task_ids)]
            if any(r is None or r['state'] != 'READY' or r['version'] != self.meta('version') for r in rows):
                raise ValueError('optimizer transaction requires complete current-policy groups')
            binding = {'run_sha256': self.config['run_sha256'], 'policy_version_before': self.meta('version'),
                'weight_sha256_before': self.meta('weights'), 'policy_version_after': self.meta('version')+1,
                'tasks': {r['id']: r['payload_sha'] for r in rows}}
            update_id = digest(binding)
            binding['update_id'] = update_id
            old = self.db.execute('SELECT state FROM updates WHERE id=?', (update_id,)).fetchone()
            if old is not None and old['state'] != 'ABORTED':
                raise ValueError('update identity already prepared/consumed')
            self.db.execute("INSERT OR REPLACE INTO updates VALUES(?,?,'PREPARED',NULL,NULL)",
                (update_id, canonical(binding).decode()))
            self.db.executemany("UPDATE tasks SET state='UPDATING',update_id=? WHERE id=?",
                [(update_id, r['id']) for r in rows])
            self.event('UPDATE_PREPARED', binding)
            return binding

    def checkpoint(self, directory):
        directory = Path(directory)
        path = directory/'checkpoint.json'
        if (not path.is_file() or path.is_symlink() or path.stat().st_size > 1 << 20
                or (directory/'incomplete.json').exists()):
            raise ValueError('complete actor checkpoint marker required')
        raw = path.read_bytes()
        m = json.loads(raw)
        entry = m['state']
        data = directory/'state.pt'
        if (m['status'] != CHECKPOINT_STATUS or digest(m['contract']) != self.config['checkpoint_contract_sha256']
                or entry['file'] != 'state.pt' or data.is_symlink() or not 0 < entry['bytes'] <= 256 << 20
                or data.stat().st_size != entry['bytes'] or file_sha(data) != entry['sha256']
                or type(m['policy_version']) is not int or not 0 <= m['policy_version'] < 2**62
                or type(m['total_optimizer_updates']) is not int
                or m['total_optimizer_updates'] != m['policy_version']):
            raise ValueError('checkpoint state/model/reward/source/counters do not match journal')
        identity(m['actor_sha256'])
        if path.read_bytes() != raw:
            raise ValueError('checkpoint marker changed during validation')
        return m, hashlib.sha256(raw).hexdigest()

    def finalize_update(self, update_id, checkpoint_directory, acknowledgements):
        self.coordinator()
        manifest, marker_sha = self.checkpoint(checkpoint_directory)
        with self.transaction():
            row = self.db.execute('SELECT * FROM updates WHERE id=?', (update_id,)).fetchone()
            if row is None:
                raise ValueError('unknown optimizer transaction')
            binding = json.loads(row['binding'])
            if (manifest.get('rollout_journal') != binding
                    or manifest['policy_version'] != binding['policy_version_after']):
                raise ValueError('checkpoint must bind the exact prepared rollout transaction')
            self.check_acks(manifest['policy_version'], manifest['actor_sha256'], acknowledgements)
            if row['state'] == 'COMMITTED':
                if row['checkpoint_sha'] != marker_sha:
                    raise ValueError('committed update has conflicting checkpoint')
                return False
            if row['state'] != 'PREPARED' or self.meta('version') != binding['policy_version_before']:
                raise ValueError('checkpoint publication out of order')
            self.db.execute("UPDATE updates SET state='COMMITTED',checkpoint=?,checkpoint_sha=? WHERE id=?",
                (str(Path(checkpoint_directory).resolve()), marker_sha, update_id))
            self.db.execute("UPDATE tasks SET state='DONE',payload=NULL WHERE update_id=?", (update_id,))
            self.db.execute("UPDATE tasks SET state='DISCARDED',payload=NULL,reason='POLICY_ADVANCED' "
                "WHERE state IN ('QUEUED','LEASED','READY') AND version<=?", (binding['policy_version_before'],))
            self.setmeta('version', manifest['policy_version'])
            self.setmeta('weights', manifest['actor_sha256'])
            self.setmeta('ack_epoch', self.meta('epoch'))
            self.event('UPDATE_COMMITTED', {'update_id': update_id, 'checkpoint_sha256': marker_sha})
            return True

    def abort_update_after_restore(self, update_id, restored_checkpoint_directory):
        self.coordinator()
        manifest, marker_sha = self.checkpoint(restored_checkpoint_directory)
        with self.transaction():
            row = self.db.execute('SELECT * FROM updates WHERE id=?', (update_id,)).fetchone()
            if row is None or row['state'] != 'PREPARED':
                raise ValueError('only a prepared uncertain update can be aborted')
            binding = json.loads(row['binding'])
            if (manifest['policy_version'] != binding['policy_version_before']
                    or manifest['actor_sha256'] != binding['weight_sha256_before']):
                raise ValueError('restore the exact preceding actor checkpoint before replay')
            self.db.execute("UPDATE updates SET state='ABORTED' WHERE id=?", (update_id,))
            self.db.execute("UPDATE tasks SET state='READY',update_id=NULL WHERE update_id=?", (update_id,))
            self.setmeta('ack_epoch', -1)
            self.event('UPDATE_ABORTED_AFTER_RESTORE', {'update_id': update_id, 'restored_checkpoint_sha256': marker_sha})

    def state(self):
        with self.transaction():
            return {'policy_version': self.meta('version'), 'weight_sha256': self.meta('weights'),
                'epoch': self.meta('epoch'), 'ack_epoch': self.meta('ack_epoch'),
                'tasks': dict(self.db.execute('SELECT state,count(*) FROM tasks GROUP BY state')),
                'updates': dict(self.db.execute('SELECT state,count(*) FROM updates GROUP BY state')),
                'sqlite_version': sqlite3.sqlite_version, 'filesystem': self.storage,
                'scope': 'Local bounded strict-lag0 delivery and checkpoint-coupled journal; '
                    'actor restore must precede abort. Not GPU/native DCP or complete in-flight RL recovery qualification.'}

    def pending_update(self):
        with self.lock:
            rows = self.db.execute("SELECT binding FROM updates WHERE state='PREPARED'").fetchall()
            if len(rows) > 1:
                raise ValueError('journal contains multiple uncertain optimizer transactions')
            return json.loads(rows[0][0]) if rows else None

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        if self.owner_file is not None:
            self.owner_file.close()
            self.owner_file = None

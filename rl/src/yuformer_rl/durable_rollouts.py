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

DCP_ADMISSION_WAIT_STATES = frozenset({
    'EMPTY', 'BASELINE_SAVING', 'DCP_SAVING', 'INSTALL_PENDING',
})


class RolloutAdmissionFenced(ValueError):
    """Temporary schema-v3/v4 admission fence while an update becomes durable."""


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


@dataclass(frozen=True)
class DispatchLimits:
    groups_per_window: int = 8
    max_scored_per_window: int = 64
    max_replacements_per_window: int = 56
    max_action_tokens_per_window: int = 4194304
    max_scored_groups_total: int = 100000
    max_replacements_total: int = 90000
    max_action_tokens_total: int = 1 << 34
    max_windows_total: int = 100000
    max_dispatch_events: int = 1000000

    def __post_init__(self):
        values = asdict(self)
        if (any(type(value) is not int or value < 1 for key, value in values.items()
                if key != 'max_replacements_per_window')
                or type(self.max_replacements_per_window) is not int
                or self.max_replacements_per_window < 0):
            raise ValueError('dispatch limits must be finite and replacement cap nonnegative')
        if (self.groups_per_window > 4096 or self.max_scored_per_window > 65536
                or self.max_scored_per_window < self.groups_per_window
                or self.max_replacements_per_window >= self.max_scored_per_window
                or self.max_action_tokens_per_window > 1 << 30
                or self.max_scored_groups_total > 1 << 40
                or self.max_action_tokens_total > 1 << 50
                or self.max_windows_total > self.max_scored_groups_total
                or self.max_dispatch_events < self.max_windows_total):
            raise ValueError('dispatch limits exceed explicit bounded caps')


class StaleLease(ValueError):
    pass


class RolloutJournal:
    @staticmethod
    def _bounded_identity(value, label, *, max_bytes=256):
        if type(value) is not str or not value or len(value.encode()) > max_bytes:
            raise ValueError(f'invalid {label}')
        return value

    def __init__(self, directory, *, run_sha256, checkpoint_contract_sha256, workers,
            base_version, base_weight_sha256, limits=Limits(), coordinator=False,
            sampler_contract_sha256=None, model_config_sha256=None,
            trainer_incarnation=None, reward_contract_sha256=None,
            dispatch_contract_sha256=None, dispatch_limits=DispatchLimits(),
            dcp_checkpoint_contract_sha256=None, window_source_identity=None):
        self.directory = Path(directory)
        self.owner = coordinator
        self.db, self.owner_file = None, None
        self.lock = threading.RLock()
        self.limits = limits
        if not isinstance(dispatch_limits, DispatchLimits):
            raise TypeError('dispatch_limits must be immutable DispatchLimits')
        if (type(base_version) is not int or not 0 <= base_version < 2**62 or not workers
                or len(set(workers)) != len(workers)
                or any(not isinstance(w, str) or not w or len(w.encode()) > 128 for w in workers)):
            raise ValueError('invalid journal policy/worker roster')
        sampler_values = (sampler_contract_sha256, model_config_sha256, trainer_incarnation,
            reward_contract_sha256)
        if any(value is not None for value in sampler_values) and not all(value is not None for value in sampler_values):
            raise ValueError('sampler journal v2 requires sampler/model/reward contracts and trainer incarnation together')
        if dispatch_contract_sha256 is not None and not all(value is not None for value in sampler_values):
            raise ValueError('dispatch journal v3 requires the complete structured sampler contract')
        if dispatch_contract_sha256 is not None:
            from .objectives import GROUPED_ADVANTAGES_FILTER_CONTRACT
            if dispatch_contract_sha256 != digest(GROUPED_ADVANTAGES_FILTER_CONTRACT):
                raise ValueError('dispatch contract must equal the source-defined grouped-advantage filter contract')
        if dcp_checkpoint_contract_sha256 is not None and (dispatch_contract_sha256 is None or window_source_identity is None):
            raise ValueError('DCP bridge requires fresh dispatch and window-source identities')
        if dcp_checkpoint_contract_sha256 is not None and (len(workers) > 16 or dispatch_limits.max_windows_total > 10000):
            raise ValueError('schema-v4 DCP history has explicit worker/window memory bounds (16 workers, 10k windows)')
        self.schema_version = (4 if dcp_checkpoint_contract_sha256 is not None else
            3 if dispatch_contract_sha256 is not None else
            2 if all(value is not None for value in sampler_values) else 1)
        self.dispatch_limits = dispatch_limits
        if (dispatch_limits.groups_per_window * limits.group_size > dispatch_limits.max_action_tokens_per_window
                or dispatch_limits.groups_per_window > dispatch_limits.max_scored_groups_total):
            raise ValueError('dispatch budgets cannot fit the minimum complete-window token/group count')
        self.config = {'schema_version': self.schema_version, 'run_sha256': identity(run_sha256),
            'checkpoint_contract_sha256': identity(checkpoint_contract_sha256),
            'workers': sorted(workers), 'base_version': base_version,
            'base_weight_sha256': identity(base_weight_sha256), 'limits': asdict(limits)}
        if self.schema_version >= 2:
            self.config.update({
                'sampler_contract_sha256': identity(sampler_contract_sha256),
                'model_config_sha256': identity(model_config_sha256),
                'reward_contract_sha256': identity(reward_contract_sha256),
                'trainer_incarnation': self._bounded_identity(trainer_incarnation, 'trainer incarnation'),
            })
        if self.schema_version >= 3:
            self.config.update({
                'dispatch_contract_sha256': identity(dispatch_contract_sha256),
                'dispatch_limits': asdict(dispatch_limits),
            })
        if self.schema_version == 4:
            self.config['dcp_checkpoint_contract_sha256'] = identity(dcp_checkpoint_contract_sha256)
            self.config['window_source_identity'] = identity(window_source_identity)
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
                old_config=None if old is None else json.loads(old[0])
                if old_config is not None and old_config.get('schema_version')!=self.schema_version:
                    raise ValueError('journal schema mismatch; v1/v2 migration is not in place, use a fresh journal directory')
                if old_config is None or old_config != self.config:
                    raise ValueError('journal run/model/reward/prompt/sampling contract mismatch')
                if self.schema_version >= 2:
                    required = {
                        'tasks': {'id','spec','state','version','weights','reserved_tokens','reserved_bytes',
                            'epoch','lease','worker','deadline','attempts','payload','payload_sha','payload_bytes',
                            'update_id','reason','worker_incarnation','worker_sync_epoch','policy_head_sha',
                            'sampler_contract_sha','completion_lease_sha','completion_worker',
                            'completion_incarnation','completion_sync_epoch','completion_attempt',
                            'delivery_provenance_sha'},
                        'worker_bindings': {'worker','incarnation','sync_epoch','policy_head_sha',
                            'version','weights','sampler_contract_sha','acknowledged_epoch'},
                    }
                    for table, columns in required.items():
                        try:
                            actual = {row['name'] for row in self.db.execute(f'PRAGMA table_info({table})')}
                        except sqlite3.DatabaseError as exc:
                            raise ValueError('incomplete v2 journal schema; use a fresh journal directory') from exc
                        if not columns.issubset(actual):
                            raise ValueError('incomplete v2 journal schema; in-place schema repair is disabled')
                if self.schema_version >= 3:
                    required_dispatch = {
                        'dispatch_windows': {'window_id','update_index','journal_epoch','policy_head_sha',
                            'filter_contract_sha','state','required_groups','accepted_tasks','scored_groups',
                            'replacements','action_tokens','event_tickets','needs_replacement','manifest_sha','reason'},
                        'dispatch_groups': {'task_id','window_id','disposition','payload_sha','spread',
                            'exact_constant','reward_bucket','action_tokens','numeric_reason'},
                        'dispatch_task_inputs': {'task_id','sampling_seed','source_cursor_sha'},
                        'dispatch_refills': {'task_id','window_id','refill_ordinal'},
                    }
                    for table, columns in required_dispatch.items():
                        actual = {row['name'] for row in self.db.execute(f'PRAGMA table_info({table})')}
                        if not columns.issubset(actual):
                            raise ValueError('incomplete v3 dispatch schema; use a fresh journal directory')
            else:
                os.chmod(database, 0o600)
            self.db.executescript('PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; '
                'PRAGMA busy_timeout=5000; PRAGMA cache_size=-16384; PRAGMA wal_autocheckpoint=256;')
            if coordinator:
                task_columns = (''',worker_incarnation TEXT,worker_sync_epoch INTEGER,
                    policy_head_sha TEXT,sampler_contract_sha TEXT,
                    completion_lease_sha TEXT,completion_worker TEXT,completion_incarnation TEXT,
                    completion_sync_epoch INTEGER,completion_attempt INTEGER,delivery_provenance_sha TEXT'''
                    if self.schema_version >= 2 else '')
                self.db.executescript('''CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
                    CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,spec TEXT,state TEXT,
                        version INTEGER,weights TEXT,reserved_tokens INTEGER,reserved_bytes INTEGER,
                        epoch INTEGER,lease TEXT,worker TEXT,deadline INTEGER,attempts INTEGER,
                        payload BLOB,payload_sha TEXT,payload_bytes INTEGER,update_id TEXT,reason TEXT''' +
                    task_columns + ''');
                    CREATE INDEX IF NOT EXISTS task_state ON tasks(state,version,deadline);
                    CREATE TABLE IF NOT EXISTS updates(id TEXT PRIMARY KEY,binding TEXT,state TEXT,checkpoint TEXT,checkpoint_sha TEXT);
                    CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY,event TEXT,detail TEXT);
                ''')
                if self.schema_version >= 2:
                    self.db.executescript('''CREATE TABLE IF NOT EXISTS worker_bindings(
                        worker TEXT PRIMARY KEY,incarnation TEXT NOT NULL,sync_epoch INTEGER NOT NULL,
                        policy_head_sha TEXT,version INTEGER,weights TEXT,sampler_contract_sha TEXT,
                        acknowledged_epoch INTEGER);
                    ''')
                if self.schema_version >= 3:
                    self.db.executescript('''CREATE TABLE IF NOT EXISTS dispatch_windows(
                        window_id TEXT PRIMARY KEY,update_index INTEGER NOT NULL,
                        journal_epoch INTEGER NOT NULL,policy_head_sha TEXT NOT NULL,
                        filter_contract_sha TEXT NOT NULL,state TEXT NOT NULL,
                        required_groups INTEGER NOT NULL,accepted_tasks TEXT NOT NULL,
                        scored_groups INTEGER NOT NULL,replacements INTEGER NOT NULL,
                        action_tokens INTEGER NOT NULL,event_tickets INTEGER NOT NULL,
                        needs_replacement INTEGER NOT NULL,
                        manifest_sha TEXT,reason TEXT);
                        CREATE TABLE IF NOT EXISTS dispatch_groups(
                        task_id TEXT PRIMARY KEY,window_id TEXT NOT NULL,disposition TEXT NOT NULL,
                        payload_sha TEXT NOT NULL,spread REAL,exact_constant INTEGER,
                        reward_bucket TEXT NOT NULL,action_tokens INTEGER NOT NULL,numeric_reason TEXT,
                        FOREIGN KEY(window_id) REFERENCES dispatch_windows(window_id));
                        CREATE TABLE IF NOT EXISTS dispatch_task_inputs(
                        task_id TEXT PRIMARY KEY,sampling_seed INTEGER NOT NULL UNIQUE,
                        source_cursor_sha TEXT NOT NULL UNIQUE);
                        CREATE TABLE IF NOT EXISTS dispatch_refills(
                        task_id TEXT PRIMARY KEY,window_id TEXT NOT NULL,refill_ordinal INTEGER NOT NULL,
                        UNIQUE(window_id,refill_ordinal));
                        CREATE INDEX IF NOT EXISTS dispatch_group_window ON dispatch_groups(window_id,disposition);
                    ''')
                    self.db.execute('CREATE INDEX IF NOT EXISTS dispatch_window_update ON dispatch_windows(update_index,state)')
                if self.schema_version == 4:
                    self.db.executescript('''CREATE TABLE IF NOT EXISTS dcp_transactions(
                        transaction_id TEXT PRIMARY KEY,window_id TEXT UNIQUE,update_index INTEGER NOT NULL,
                        journal_epoch INTEGER NOT NULL,predecessor_generation TEXT,predecessor_manifest_sha TEXT,
                        expected_post_step INTEGER NOT NULL,generation_id TEXT UNIQUE,source_state TEXT,
                        actor_weight_sha TEXT,manifest_sha TEXT,marker_sha TEXT,state TEXT NOT NULL);
                        CREATE TABLE IF NOT EXISTS dcp_install_acks(
                        transaction_id TEXT NOT NULL,worker TEXT NOT NULL,incarnation TEXT NOT NULL,
                        sync_epoch INTEGER NOT NULL,policy_head_sha TEXT NOT NULL,checkpoint_manifest_sha TEXT NOT NULL,
                        observed_weight_sha TEXT NOT NULL,sampler_contract_sha TEXT NOT NULL,
                        PRIMARY KEY(transaction_id,worker));
                        CREATE TABLE IF NOT EXISTS dcp_generation_history(
                        generation_id TEXT PRIMARY KEY,transaction_id TEXT NOT NULL UNIQUE,step INTEGER NOT NULL,
                        predecessor_generation TEXT,manifest_sha TEXT NOT NULL,marker_sha TEXT NOT NULL,
                        actor_weight_sha TEXT NOT NULL,state TEXT NOT NULL);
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
                    if self.schema_version >= 2:
                        self.setmeta('policy_head_sha256', None)
                    if self.schema_version >= 3:
                        self.setmeta('dispatch_next_update', 0)
                        self.setmeta('dispatch_scored_total', 0)
                        self.setmeta('dispatch_replacements_total', 0)
                        self.setmeta('dispatch_action_tokens_total', 0)
                        self.setmeta('dispatch_eligible_total', 0)
                        self.setmeta('dispatch_low_spread_total', 0)
                        self.setmeta('dispatch_numeric_invalid_total', 0)
                        self.setmeta('dispatch_windows_total', 0)
                        self.setmeta('dispatch_events_used', 0)
                        self.setmeta('dispatch_events_reserved', 0)
                    if self.schema_version == 4:
                        self.setmeta('dcp_bridge_state', 'EMPTY')
                        self.setmeta('dcp_durable_generation_id', None)
                        self.setmeta('dcp_durable_manifest_sha256', None)
                        self.setmeta('dcp_durable_step', 0)
                elif self.meta('config') != self.config:
                    raise ValueError('journal run/model/reward/prompt/sampling contract mismatch')
                elif self.schema_version >= 3:
                    required_meta = {
                        'dispatch_next_update', 'dispatch_scored_total',
                        'dispatch_replacements_total', 'dispatch_action_tokens_total',
                        'dispatch_eligible_total', 'dispatch_low_spread_total',
                        'dispatch_numeric_invalid_total', 'dispatch_windows_total',
                        'dispatch_events_used', 'dispatch_events_reserved',
                    }
                    if not required_meta.issubset(rows):
                        raise ValueError('incomplete v3 dispatch metadata; use a fresh journal directory')
                    if self.schema_version == 4 and not {'dcp_bridge_state','dcp_durable_generation_id',
                            'dcp_durable_manifest_sha256','dcp_durable_step'}.issubset(rows):
                        raise ValueError('incomplete v4 DCP metadata; use a fresh journal directory')
                    if self.schema_version == 4:
                        required_dcp = {
                            'dcp_transactions': {'transaction_id','window_id','update_index','journal_epoch',
                                'predecessor_generation','predecessor_manifest_sha','expected_post_step',
                                'generation_id','source_state','actor_weight_sha','manifest_sha','marker_sha','state'},
                            'dcp_install_acks': {'transaction_id','worker','incarnation','sync_epoch',
                                'policy_head_sha','checkpoint_manifest_sha','observed_weight_sha','sampler_contract_sha'},
                            'dcp_generation_history': {'generation_id','transaction_id','step','predecessor_generation',
                                'manifest_sha','marker_sha','actor_weight_sha','state'},
                        }
                        for table, columns in required_dcp.items():
                            actual = {row['name'] for row in self.db.execute(f'PRAGMA table_info({table})')}
                            if not columns.issubset(actual):
                                raise ValueError('incomplete v4 DCP transaction schema; use a fresh journal directory')
                if coordinator:
                    self.setmeta('epoch', self.meta('epoch')+1)
                    self.setmeta('ack_epoch', -1)
                    if self.schema_version >= 2:
                        self.db.execute("UPDATE tasks SET state=CASE WHEN attempts<? THEN 'QUEUED' ELSE 'FAILED' END,"
                            "lease=NULL,deadline=NULL,worker_incarnation=NULL,worker_sync_epoch=NULL,"
                            "policy_head_sha=NULL,sampler_contract_sha=NULL,reason='OWNER_RECOVERY' WHERE state='LEASED'",
                            (limits.max_attempts,))
                        self.db.execute("UPDATE tasks SET state='DISCARDED',lease=NULL,deadline=NULL,payload=NULL,"
                            "payload_sha=NULL,payload_bytes=NULL,worker_incarnation=NULL,worker_sync_epoch=NULL,"
                            "policy_head_sha=NULL,sampler_contract_sha=NULL,reason='JOURNAL_EPOCH_RECOVERY' "
                            "WHERE state IN ('QUEUED','READY')")
                        if self.schema_version >= 3:
                            preserved = " AND state!='STEP_EXECUTED_PENDING_DURABLE'" if self.schema_version == 4 else ""
                            self.db.execute("UPDATE dispatch_windows SET state='ABORTED_RECOVERY',"
                                "reason='OWNER_RECOVERY',event_tickets=0 WHERE state IN "
                                "('OPEN','READY_WINDOW','STEP_EXECUTED_PENDING_DURABLE')" + preserved)
                            if self.schema_version < 4:
                                self.db.execute("UPDATE tasks SET state='DISCARDED',lease=NULL,deadline=NULL,payload=NULL,"
                                    "payload_sha=NULL,payload_bytes=NULL,reason='DISPATCH_WINDOW_RECOVERY' "
                                    "WHERE state='WINDOW_RESERVED'")
                                self.db.execute("UPDATE dispatch_groups SET disposition='WINDOW_ABORTED' "
                                    "WHERE disposition='WINDOW_RESERVED'")
                            self.setmeta('dispatch_events_reserved', 0)
                            if self.schema_version == 4:
                                active = self.meta('dcp_durable_generation_id') is not None
                                if active:
                                    # The durable transaction/history are immutable
                                    # facts. Recovery only fences worker installs;
                                    # it does not rewrite the committed head's past.
                                    self.db.execute('DELETE FROM dcp_install_acks')
                                self.setmeta('dcp_bridge_state', 'RECOVERING' if active else 'EMPTY')
                        self.db.execute('UPDATE worker_bindings SET policy_head_sha=NULL,version=NULL,weights=NULL,'
                            'sampler_contract_sha=NULL,acknowledged_epoch=NULL')
                        self.setmeta('policy_head_sha256', None)
                    else:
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

    @contextmanager
    def read_snapshot(self):
        """Read journal state from one SQLite snapshot without reserving writes.

        The service loop composes several independently queried journal fields
        into one worker/head decision.  In WAL mode a deferred read transaction
        gives those queries one committed view while allowing the coordinator to
        publish the next DCP transition concurrently.  Nested callers reuse
        their transaction; the context only closes a transaction it opened.
        """
        with self.lock:
            owns_transaction = not self.db.in_transaction
            if owns_transaction:
                self.db.execute('BEGIN')
            try:
                yield
            except BaseException:
                if owns_transaction:
                    self.db.execute('ROLLBACK')
                raise
            else:
                if owns_transaction:
                    self.db.execute('COMMIT')

    def meta(self, key):
        with self.lock:
            return json.loads(self.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()[0])

    def setmeta(self, key, value):
        self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)', (key, canonical(value).decode()))

    def allocate_dispatch_candidate_seed(self):
        """Reserve a unique run-wide seed durably before enqueue.

        A crash may leave a harmless gap. The persisted cursor survives owner
        and module restarts, unlike a callback-local counter.
        """
        self.coordinator()
        if self.schema_version < 3:
            raise ValueError('candidate seed allocation requires dispatch journal schema v3')
        with self.transaction():
            self.ready()
            self._require_rollout_admission_open()
            largest = self.db.execute(
                'SELECT max(sampling_seed) FROM dispatch_task_inputs').fetchone()[0]
            largest = -1 if largest is None else largest
            row = self.db.execute(
                'SELECT value FROM meta WHERE key=?', ('dispatch_candidate_next_seed',)).fetchone()
            if row is None:
                seed = largest + 1
            else:
                seed = json.loads(row[0])
                if type(seed) is not int or seed <= largest:
                    raise ValueError('durable candidate seed cursor regressed')
            if not 0 <= seed < 2**63:
                raise ValueError('durable candidate seed space exhausted')
            self.setmeta('dispatch_candidate_next_seed', seed + 1)
            return seed

    def event(self, event, detail):
        self.db.execute('INSERT INTO events(event,detail) VALUES(?,?)', (event, canonical(detail).decode()))

    def coordinator(self):
        if not self.owner:
            raise ValueError('operation requires the exclusive coordinator')

    def ready(self):
        self.check_coordinator_alive()
        if self.schema_version == 4 and self.meta('dcp_bridge_state') != 'ACTIVE':
            raise ValueError('schema-v4 DCP head is not installed/ACKed; admission is fenced')
        if self.meta('ack_epoch') != self.meta('epoch'):
            raise ValueError('all workers must ACK restored exact weights before work')
        if self.schema_version >= 2:
            if self.meta('policy_head_sha256') is None:
                raise ValueError('sampler journal has no active canonical policy head')
            missing = self.db.execute('SELECT count(*) FROM worker_bindings WHERE '
                'acknowledged_epoch=? AND policy_head_sha=? AND version=? AND weights=? '
                'AND sampler_contract_sha=?', (self.meta('epoch'), self.meta('policy_head_sha256'),
                self.meta('version'), self.meta('weights'), self.config['sampler_contract_sha256'])).fetchone()[0]
            if missing != len(self.config['workers']):
                raise ValueError('all current worker incarnations must ACK the exact sampler head')
        if self.db.execute("SELECT 1 FROM updates WHERE state='PREPARED'").fetchone():
            raise ValueError('prepared optimizer transaction must be resolved from checkpoint')

    def _require_rollout_admission_open(self):
        if self.schema_version >= 3 and self.db.execute(
                "SELECT 1 FROM dispatch_windows WHERE state IN "
                "('READY_WINDOW','STEP_EXECUTED_PENDING_DURABLE') LIMIT 1").fetchone():
            raise RolloutAdmissionFenced('rollout admission fenced until durable-head commit and worker ACK')

    def _monotonic_ns(self):
        """Production clock. Tests may override this on a private subclass."""
        return time.monotonic_ns()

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
        if self.schema_version >= 2:
            raise ValueError('legacy (version, weight SHA) ACK is forbidden for sampler journal v2')
        with self.transaction():
            if version != self.meta('version') or weights != self.meta('weights'):
                raise ValueError('ACK must match the current checkpoint-coupled policy')
            self.check_acks(version, weights, acknowledgements)
            self.setmeta('ack_epoch', self.meta('epoch'))

    def check_acks(self, version, weights, acknowledgements):
        if self.schema_version >= 2:
            raise ValueError('legacy ACK tuples are forbidden for sampler journal v2')
        if (set(acknowledgements) != set(self.config['workers'])
                or any(not isinstance(v, (list, tuple)) or len(v) != 2 or type(v[0]) is not int
                    or tuple(v) != (version, weights) for v in acknowledgements.values())):
            raise ValueError('every worker must ACK the exact version and weight SHA')

    def sampler_policy_head(self):
        if self.schema_version < 2:
            raise ValueError('sampler head requires journal schema v2')
        fields = {
            'run_id': self.config['run_sha256'],
            'trainer_incarnation': self.config['trainer_incarnation'],
            'journal_epoch': self.meta('epoch'),
            'policy_revision': self.meta('version'),
            'actor_weight_sha256': self.meta('weights'),
            'model_config_sha256': self.config['model_config_sha256'],
            'sampler_contract_sha256': self.config['sampler_contract_sha256'],
        }
        return {**fields, 'policy_head_sha256': digest(fields)}

    def register_sampler_worker(self, worker, *, incarnation, sync_epoch):
        self.coordinator()
        if self.schema_version < 2:
            raise ValueError('sampler worker registration requires journal schema v2')
        self._bounded_identity(worker, 'worker ID', max_bytes=128)
        self._bounded_identity(incarnation, 'worker incarnation')
        if worker not in self.config['workers'] or type(sync_epoch) is not int or sync_epoch < 1:
            raise ValueError('invalid sampler worker binding')
        with self.transaction():
            old = self.db.execute('SELECT incarnation,sync_epoch FROM worker_bindings WHERE worker=?',
                (worker,)).fetchone()
            if old is not None and sync_epoch <= old['sync_epoch']:
                raise ValueError('worker sync epoch must increase for every registration')
            self.db.execute('INSERT OR REPLACE INTO worker_bindings '
                '(worker,incarnation,sync_epoch,policy_head_sha,version,weights,sampler_contract_sha,acknowledged_epoch) '
                'VALUES(?,?,?,NULL,NULL,NULL,NULL,NULL)', (worker, incarnation, sync_epoch))
            if old is not None:
                self.db.execute("UPDATE tasks SET state=CASE WHEN attempts<? THEN 'QUEUED' ELSE 'FAILED' END,"
                    "lease=NULL,deadline=NULL,worker_incarnation=NULL,worker_sync_epoch=NULL,"
                    "policy_head_sha=NULL,sampler_contract_sha=NULL,reason='WORKER_INCARNATION_REPLACED' "
                    "WHERE state='LEASED' AND worker=?", (self.limits.max_attempts, worker))
            self.setmeta('ack_epoch', -1)
            self.setmeta('policy_head_sha256', None)
            self.event('SAMPLER_WORKER_REGISTERED', {'worker': worker, 'incarnation': incarnation,
                'sync_epoch': sync_epoch, 'journal_epoch': self.meta('epoch')})

    def worker_binding(self, worker):
        if self.schema_version < 2:
            raise ValueError('worker binding requires journal schema v2')
        with self.lock:
            row = self.db.execute('SELECT * FROM worker_bindings WHERE worker=?', (worker,)).fetchone()
            if row is None:
                raise ValueError('worker incarnation has not been registered')
            return dict(row)

    def acknowledge_sampler_policy(self, head, acknowledgements):
        self.coordinator()
        if self.schema_version < 2:
            raise ValueError('sampler policy ACK requires journal schema v2')
        if not isinstance(head, dict) or set(head) != {
                'run_id','trainer_incarnation','journal_epoch','policy_revision',
                'actor_weight_sha256','model_config_sha256','sampler_contract_sha256',
                'policy_head_sha256'}:
            raise ValueError('canonical sampler policy head fields required')
        if not isinstance(acknowledgements, dict) or set(acknowledgements) != set(self.config['workers']):
            raise ValueError('every configured worker incarnation must ACK')
        with self.transaction():
            expected = self.sampler_policy_head()
            if head != expected:
                raise ValueError('sampler policy head differs from journal version/epoch/weight/config')
            normalized = {}
            for worker, ack in acknowledgements.items():
                if not isinstance(ack, dict) or set(ack) != {
                        'worker_id','worker_incarnation','sync_epoch','policy_head_sha256',
                        'observed_weight_sha256','sampler_contract_sha256'}:
                    raise ValueError('structured sampler worker ACK required; legacy tuples are forbidden')
                binding = self.worker_binding(worker)
                if (ack['worker_id'] != worker or ack['worker_incarnation'] != binding['incarnation']
                        or ack['sync_epoch'] != binding['sync_epoch']
                        or ack['policy_head_sha256'] != expected['policy_head_sha256']
                        or ack['observed_weight_sha256'] != expected['actor_weight_sha256']
                        or ack['sampler_contract_sha256'] != expected['sampler_contract_sha256']):
                    raise ValueError('worker ACK does not match its registered incarnation and active head')
                normalized[worker] = ack
            for worker, ack in normalized.items():
                self.db.execute('UPDATE worker_bindings SET policy_head_sha=?,version=?,weights=?,'
                    'sampler_contract_sha=?,acknowledged_epoch=? WHERE worker=?',
                    (ack['policy_head_sha256'], expected['policy_revision'], ack['observed_weight_sha256'],
                     ack['sampler_contract_sha256'], expected['journal_epoch'], worker))
            self.setmeta('policy_head_sha256', expected['policy_head_sha256'])
            self.setmeta('ack_epoch', expected['journal_epoch'])
            self.event('SAMPLER_POLICY_ACKED', {'policy_head_sha256': expected['policy_head_sha256'],
                'journal_epoch': expected['journal_epoch'], 'workers': sorted(normalized)})

    def enqueue(self, task_id, *, prompt_id, prompt_sha256=None, prompt_token_sha256=None,
            seed, max_new_tokens=None, group_size=None, source_cursor_sha256=None,
            dispatch_window_id=None):
        self.coordinator()
        identity(task_id)
        if self.schema_version >= 2:
            if prompt_sha256 is not None or prompt_token_sha256 is None:
                raise ValueError('sampler journal v2 requires prompt_token_sha256 and refuses legacy prompt_sha256')
            prompt_digest = identity(prompt_token_sha256)
            if group_size != self.limits.group_size:
                raise ValueError('task group size must equal the immutable journal group size')
        else:
            if prompt_token_sha256 is not None or group_size is not None:
                raise ValueError('sampler task fields require journal schema v2')
            prompt_digest = identity(prompt_sha256)
        cap = self.limits.max_response_tokens if max_new_tokens is None else max_new_tokens
        if (not isinstance(prompt_id, str) or not prompt_id or len(prompt_id.encode()) > 256
                or type(seed) is not int or not 0 <= seed < 2**63
                or type(cap) is not int or not 1 <= cap <= self.limits.max_response_tokens):
            raise ValueError('invalid immutable generation request')
        if self.schema_version >= 3:
            identity(source_cursor_sha256)
            if dispatch_window_id is not None:
                identity(dispatch_window_id)
        elif source_cursor_sha256 is not None or dispatch_window_id is not None:
            raise ValueError('source cursor/refill fields require fresh journal schema v3')
        tokens = cap*self.limits.group_size
        reserved = tokens*64+self.limits.group_size*4096+(64 << 10)
        if reserved > self.limits.max_blob_bytes:
            raise ValueError('requested group exceeds explicit serialized payload budget')
        with self.transaction():
            self.ready()
            self._require_rollout_admission_open()
            spec = {'task_id': task_id, 'prompt_id': prompt_id, 'prompt_sha256': prompt_digest,
                'seed': seed, 'max_new_tokens': cap, 'policy_version': self.meta('version'),
                'weight_sha256': self.meta('weights')}
            if self.schema_version >= 2:
                if self.meta('policy_head_sha256') is None:
                    raise ValueError('sampler policy head must be ACKed before enqueue')
                spec.update({
                    'prompt_token_sha256': prompt_digest,
                    'group_size': group_size,
                    'action_token_budget': group_size * cap,
                    'journal_epoch': self.meta('epoch'),
                    'policy_head_sha256': self.meta('policy_head_sha256'),
                    'sampler_contract_sha256': self.config['sampler_contract_sha256'],
                    'model_config_sha256': self.config['model_config_sha256'],
                    'reward_contract_sha256': self.config['reward_contract_sha256'],
                    'trainer_incarnation': self.config['trainer_incarnation'],
                })
            if self.schema_version >= 3:
                spec['dispatch_contract_sha256'] = self.config['dispatch_contract_sha256']
                spec['source_cursor_sha256'] = source_cursor_sha256
                if dispatch_window_id is not None:
                    spec['dispatch_window_id'] = dispatch_window_id
            previous = self.db.execute('SELECT spec FROM tasks WHERE id=?', (task_id,)).fetchone()
            if previous:
                if json.loads(previous[0]) != spec:
                    raise ValueError('task ID reused with another immutable request')
                return False
            refill_count = None
            if self.schema_version >= 3:
                if self.db.execute('SELECT 1 FROM dispatch_task_inputs WHERE sampling_seed=? OR source_cursor_sha=?',
                        (seed, source_cursor_sha256)).fetchone():
                    raise ValueError('dispatch task must use a new run-wide seed and source cursor')
                if dispatch_window_id is not None:
                    refill = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                        (dispatch_window_id,)).fetchone()
                    if (refill is None or refill['state'] != 'OPEN' or not refill['needs_replacement']
                            or refill['replacements'] >= self.dispatch_limits.max_replacements_per_window):
                        raise ValueError('refill task is not authorized by an open replacement slot')
                    outstanding = self.db.execute("SELECT 1 FROM dispatch_refills r JOIN tasks t ON t.id=r.task_id "
                        "WHERE r.window_id=? AND t.state IN ('QUEUED','LEASED','READY') LIMIT 1",
                        (dispatch_window_id,)).fetchone()
                    if outstanding:
                        raise ValueError('one immutable refill task is already pending for this window')
                    refill_count = self.db.execute('SELECT count(*) FROM dispatch_refills WHERE window_id=?',
                        (dispatch_window_id,)).fetchone()[0]
                    if refill_count >= self.dispatch_limits.max_replacements_per_window:
                        raise ValueError('per-window refill-task budget exhausted')
                    if (self.db.execute('SELECT count(*) FROM dispatch_refills').fetchone()[0]
                            >= self.dispatch_limits.max_replacements_total):
                        raise ValueError('run-wide refill-task budget exhausted')
                    if (refill['action_tokens'] + group_size*cap
                            > self.dispatch_limits.max_action_tokens_per_window):
                        raise ValueError('refill token reservation exceeds per-window budget')
            count, live_tokens, live_bytes = self.db.execute("SELECT count(*),coalesce(sum(reserved_tokens),0),"
                "coalesce(sum(reserved_bytes),0) FROM tasks WHERE state IN ('QUEUED','LEASED','READY','UPDATING')").fetchone()
            if (count >= self.limits.max_live_groups or live_tokens+tokens > self.limits.max_live_tokens
                    or live_bytes+reserved > self.limits.max_live_payload_bytes
                    or self.meta('submitted') >= self.limits.max_total_tasks):
                raise ValueError('durable rollout backpressure/rotation budget exhausted')
            self.db.execute("INSERT INTO tasks(id,spec,state,version,weights,reserved_tokens,reserved_bytes,attempts) "
                "VALUES(?,?,'QUEUED',?,?,?,?,0)", (task_id, canonical(spec).decode(), spec['policy_version'],
                    spec['weight_sha256'], tokens, reserved))
            if self.schema_version >= 3:
                self.db.execute('INSERT INTO dispatch_task_inputs VALUES(?,?,?)',
                    (task_id, seed, source_cursor_sha256))
                if dispatch_window_id is not None:
                    self.db.execute('INSERT INTO dispatch_refills VALUES(?,?,?)',
                        (task_id, dispatch_window_id, refill_count+1))
            self.setmeta('submitted', self.meta('submitted')+1)
            return True

    def claim(self, worker, *, version, weights, lease_seconds=30,
            worker_incarnation=None, worker_sync_epoch=None, policy_head_sha256=None,
            sampler_contract_sha256=None):
        if worker not in self.config['workers'] or type(lease_seconds) is not int or not 1 <= lease_seconds <= 3600:
            raise ValueError('invalid worker or bounded lease duration')
        if self.schema_version == 1 and any(value is not None for value in (worker_incarnation, worker_sync_epoch,
                policy_head_sha256, sampler_contract_sha256)):
            raise ValueError('sampler worker lease fields require journal schema v2')
        with self.transaction():
            if self.schema_version == 4:
                # `ready()` reports a general invariant failure when DCP is
                # fenced. Claim is also the atomic service/transition boundary:
                # classify only known normal DCP phases as retryable before
                # ready() can turn the same race into an untyped ValueError.
                # The IMMEDIATE transaction pins this state through the claim
                # commit; RECOVERING/unknown states remain stale/fatal.
                bridge_state = self.meta('dcp_bridge_state')
                if bridge_state in DCP_ADMISSION_WAIT_STATES:
                    raise RolloutAdmissionFenced(
                        'rollout claim fenced while a known DCP transition is in progress')
                if bridge_state != 'ACTIVE':
                    raise StaleLease('schema-v4 claim requires the active durable DCP head')
            now = self._monotonic_ns()
            if type(now) is not int or not 0 <= now < 2**62:
                raise ValueError('invalid monotonic lease clock')
            self.ready()
            self._require_rollout_admission_open()
            if self.schema_version >= 2:
                binding = self.worker_binding(worker)
                if (worker_incarnation != binding['incarnation']
                        or type(worker_sync_epoch) is not int or worker_sync_epoch != binding['sync_epoch']
                        or policy_head_sha256 != self.meta('policy_head_sha256')
                        or sampler_contract_sha256 != self.config['sampler_contract_sha256']
                        or binding['acknowledged_epoch'] != self.meta('epoch')
                        or binding['policy_head_sha'] != self.meta('policy_head_sha256')
                        or binding['version'] != self.meta('version') or binding['weights'] != self.meta('weights')
                        or binding['sampler_contract_sha'] != self.config['sampler_contract_sha256']):
                    raise StaleLease('worker incarnation or structured ACK does not match active sampler head')
            if version != self.meta('version') or weights != self.meta('weights'):
                raise StaleLease('worker has not installed current exact weights')
            if self.schema_version >= 2:
                self.db.execute("UPDATE tasks SET state=CASE WHEN attempts<? THEN 'QUEUED' ELSE 'FAILED' END,"
                    "lease=NULL,deadline=NULL,worker_incarnation=NULL,worker_sync_epoch=NULL,"
                    "policy_head_sha=NULL,sampler_contract_sha=NULL,reason='LEASE_EXPIRED' "
                    "WHERE state='LEASED' AND deadline<=?", (self.limits.max_attempts, now))
            else:
                self.db.execute("UPDATE tasks SET state=CASE WHEN attempts<? THEN 'QUEUED' ELSE 'FAILED' END,"
                    "lease=NULL,deadline=NULL,reason='LEASE_EXPIRED' WHERE state='LEASED' AND deadline<=?",
                    (self.limits.max_attempts, now))
            row = self.db.execute("SELECT id,spec,attempts FROM tasks WHERE state='QUEUED' AND version=? ORDER BY rowid LIMIT 1", (version,)).fetchone()
            if row is None:
                return None
            spec=json.loads(row['spec'])
            if self.schema_version >= 2 and (
                    spec.get('journal_epoch')!=self.meta('epoch')
                    or spec.get('policy_head_sha256')!=self.meta('policy_head_sha256')
                    or spec.get('sampler_contract_sha256')!=self.config['sampler_contract_sha256']
                    or spec.get('reward_contract_sha256')!=self.config['reward_contract_sha256']):
                raise StaleLease('queued sampler task is bound to a stale epoch/head/contract; enqueue a new immutable task')
            if (self.schema_version >= 3
                    and spec.get('dispatch_contract_sha256') != self.config['dispatch_contract_sha256']):
                raise StaleLease('queued task filter contract differs; enqueue a new immutable task')
            token = uuid.uuid4().hex
            epoch = self.meta('epoch')
            deadline = now+lease_seconds*1000000000
            if deadline >= 2**62:
                raise ValueError('lease deadline exceeds bounded monotonic clock')
            if self.schema_version >= 2:
                self.db.execute("UPDATE tasks SET state='LEASED',epoch=?,lease=?,worker=?,deadline=?,attempts=attempts+1,"
                    "worker_incarnation=?,worker_sync_epoch=?,policy_head_sha=?,sampler_contract_sha=? WHERE id=?",
                    (epoch, token, worker, deadline, worker_incarnation, worker_sync_epoch,
                     policy_head_sha256, sampler_contract_sha256, row['id']))
            else:
                self.db.execute("UPDATE tasks SET state='LEASED',epoch=?,lease=?,worker=?,deadline=?,attempts=attempts+1 WHERE id=?",
                    (epoch, token, worker, deadline, row['id']))
            lease = {'task_id': row['id'], 'token': token, 'epoch': epoch, 'worker': worker,
                'deadline_ns': deadline, 'attempt': row['attempts']+1, 'spec': json.loads(row['spec'])}
            if self.schema_version >= 2:
                lease.update({'worker_incarnation': worker_incarnation,
                    'worker_sync_epoch': worker_sync_epoch,
                    'policy_head_sha256': policy_head_sha256,
                    'sampler_contract_sha256': sampler_contract_sha256})
            return lease

    def valid_lease(self, lease, row, now):
        self.check_coordinator_alive()
        if (row is None or row['state'] != 'LEASED' or row['lease'] != lease['token']
                or row['worker'] != lease['worker'] or row['epoch'] != lease['epoch']
                or row['epoch'] != self.meta('epoch') or now >= row['deadline']
                or row['attempts'] != lease.get('attempt')):
            raise StaleLease('expired, replaced or fenced rollout lease')
        if self.schema_version >= 2:
            binding = self.worker_binding(lease['worker'])
            if (row['worker_incarnation'] != lease.get('worker_incarnation')
                    or row['worker_sync_epoch'] != lease.get('worker_sync_epoch')
                    or row['policy_head_sha'] != lease.get('policy_head_sha256')
                    or row['sampler_contract_sha'] != lease.get('sampler_contract_sha256')
                    or binding['incarnation'] != lease.get('worker_incarnation')
                    or binding['sync_epoch'] != lease.get('worker_sync_epoch')
                    or binding['policy_head_sha'] != lease.get('policy_head_sha256')
                    or binding['acknowledged_epoch'] != self.meta('epoch')
                    or self.meta('policy_head_sha256') != lease.get('policy_head_sha256')
                    or self.config['sampler_contract_sha256'] != lease.get('sampler_contract_sha256')):
                raise StaleLease('sampler worker incarnation/head binding was replaced')

    def renew_lease(self, lease, *, lease_seconds=30):
        if type(lease_seconds) is not int or not 1 <= lease_seconds <= 3600:
            raise ValueError('invalid bounded lease renewal duration')
        with self.transaction():
            now = self._monotonic_ns()
            if type(now) is not int or not 0 <= now < 2**62:
                raise ValueError('invalid monotonic lease clock')
            row=self.db.execute('SELECT * FROM tasks WHERE id=?',(lease['task_id'],)).fetchone()
            self.valid_lease(lease,row,now)
            deadline=now+lease_seconds*1000000000
            if deadline>=2**62:
                raise ValueError('lease deadline exceeds bounded monotonic clock')
            self.db.execute('UPDATE tasks SET deadline=? WHERE id=? AND state=\'LEASED\' AND lease=?',
                (deadline,lease['task_id'],lease['token']))
            lease['deadline_ns']=deadline
            return lease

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

    def validate_sampler_completion(self, lease, spec, group, sampler_state):
        if self.schema_version < 2:
            return
        keys = {
            'schema_version','task_id','prompt_token_sha256','sampling_seed','group_size',
            'max_new_tokens','journal_epoch','policy_head_sha256','policy_version',
            'weight_sha256','sampler_contract_sha256','model_config_sha256',
            'reward_contract_sha256','trainer_incarnation',
            'member_action_counts','member_terminated','member_truncated',
        }
        if not isinstance(sampler_state, dict) or set(sampler_state) != keys:
            raise ValueError('typed sampler provenance envelope required')
        expected = {
            'schema_version': 2,
            'task_id': spec['task_id'],
            'prompt_token_sha256': spec['prompt_token_sha256'],
            'sampling_seed': spec['seed'],
            'group_size': spec['group_size'],
            'max_new_tokens': spec['max_new_tokens'],
            'journal_epoch': spec['journal_epoch'],
            'policy_head_sha256': spec['policy_head_sha256'],
            'policy_version': spec['policy_version'],
            'weight_sha256': spec['weight_sha256'],
            'sampler_contract_sha256': spec['sampler_contract_sha256'],
            'model_config_sha256': spec['model_config_sha256'],
            'reward_contract_sha256': spec['reward_contract_sha256'],
            'trainer_incarnation': spec['trainer_incarnation'],
        }
        for name, value in expected.items():
            if sampler_state.get(name) != value:
                raise ValueError('sampler result provenance differs from immutable task/lease: '+name)
        if (spec['prompt_token_sha256'] != spec['prompt_sha256']
                or spec['group_size'] != self.limits.group_size
                or spec['action_token_budget'] != spec['group_size']*spec['max_new_tokens']
                or spec['sampler_contract_sha256'] != self.config['sampler_contract_sha256']
                or spec['reward_contract_sha256'] != self.config['reward_contract_sha256']):
            raise ValueError('sampler task contract is inconsistent')
        if (self.schema_version >= 3
                and spec.get('dispatch_contract_sha256') != self.config['dispatch_contract_sha256']):
            raise ValueError('dispatch filter contract differs from immutable task')
        if self.schema_version >= 3:
            source = self.db.execute('SELECT sampling_seed,source_cursor_sha FROM dispatch_task_inputs WHERE task_id=?',
                (spec['task_id'],)).fetchone()
            if (source is None or source['sampling_seed'] != spec['seed']
                    or source['source_cursor_sha'] != spec.get('source_cursor_sha256')):
                raise ValueError('sampler task seed/source cursor differs from immutable dispatch ledger')
            refill = self.db.execute('SELECT window_id FROM dispatch_refills WHERE task_id=?',
                (spec['task_id'],)).fetchone()
            if ((refill is None) != ('dispatch_window_id' not in spec)
                    or refill is not None and refill['window_id'] != spec.get('dispatch_window_id')):
                raise ValueError('sampler refill window differs from immutable task provenance')
        if (len(sampler_state['member_action_counts']) != self.limits.group_size
                or len(sampler_state['member_terminated']) != self.limits.group_size
                or len(sampler_state['member_truncated']) != self.limits.group_size):
            raise ValueError('sampler member provenance is incomplete')
        by_id = {r.rollout_id: r for r in group}
        for index in range(self.limits.group_size):
            rollout = by_id.get(f'{spec["task_id"]}:{index}')
            if rollout is None:
                raise ValueError('sampler result member identity mismatch')
            n = len(rollout.response_ids)
            terminated = rollout.terminated
            truncated = not terminated and n == spec['max_new_tokens']
            if (type(sampler_state['member_action_counts'][index]) is not int
                    or sampler_state['member_action_counts'][index] != n
                    or type(sampler_state['member_terminated'][index]) is not bool
                    or sampler_state['member_terminated'][index] != terminated
                    or type(sampler_state['member_truncated'][index]) is not bool
                    or sampler_state['member_truncated'][index] != truncated):
                raise ValueError('sampler action-mask/terminal provenance mismatch')

    def complete(self, lease, group, *, sampler_state=None):
        with self.transaction():
            now = self._monotonic_ns()
            if type(now) is not int or not 0 <= now < 2**62:
                raise ValueError('invalid monotonic lease clock')
            row = self.db.execute('SELECT * FROM tasks WHERE id=?', (lease['task_id'],)).fetchone()
            if row is None:
                raise StaleLease('unknown task')
            spec = json.loads(row['spec'])
            self.validate_sampler_completion(lease, spec, group, sampler_state)
            body = self.result_body(spec, group, sampler_state)
            sha = hashlib.sha256(body).hexdigest()
            lease_sha = hashlib.sha256(lease['token'].encode()).hexdigest()
            if row['payload_sha'] is not None:
                if row['payload_sha'] != sha:
                    raise ValueError('completed task has a conflicting semantic result payload')
                if self.schema_version >= 2:
                    try:
                        self.ready()
                    except ValueError as exc:
                        raise StaleLease('completed result ACK requires a live coordinator and complete current ACK set') from exc
                    current_binding = self.worker_binding(lease['worker'])
                    active_epoch = self.meta('epoch')
                    active_head = self.meta('policy_head_sha256')
                    if (row['epoch'] != active_epoch
                            or self.meta('ack_epoch') != active_epoch
                            or row['policy_head_sha'] != active_head
                            or current_binding['incarnation'] != lease.get('worker_incarnation')
                            or current_binding['sync_epoch'] != lease.get('worker_sync_epoch')
                            or current_binding['acknowledged_epoch'] != active_epoch
                            or current_binding['policy_head_sha'] != active_head
                            or current_binding['version'] != self.meta('version')
                            or current_binding['weights'] != self.meta('weights')
                            or current_binding['sampler_contract_sha'] != self.config['sampler_contract_sha256']):
                        raise StaleLease('completed result ACK is fenced by coordinator/head/worker state')
                if (self.schema_version >= 2
                        and (row['completion_lease_sha'] != lease_sha
                            or row['completion_worker'] != lease['worker']
                            or row['completion_incarnation'] != lease['worker_incarnation']
                            or row['completion_sync_epoch'] != lease['worker_sync_epoch']
                            or row['completion_attempt'] != lease['attempt'])):
                    raise StaleLease('a completed task may only be idempotently acknowledged by its completing lease')
                return False
            self.valid_lease(lease, row, now)
            if len(body) > row['reserved_bytes']:
                raise ValueError('result exceeds reserved serialization budget')
            if self.schema_version >= 2:
                delivery = {
                    'task_id': lease['task_id'],
                    'lease_token_sha256': lease_sha,
                    'attempt': lease['attempt'],
                    'journal_epoch': lease['epoch'],
                    'worker_id': lease['worker'],
                    'worker_incarnation': lease['worker_incarnation'],
                    'worker_sync_epoch': lease['worker_sync_epoch'],
                    'policy_head_sha256': lease['policy_head_sha256'],
                    'semantic_result_sha256': sha,
                }
                delivery_sha = digest(delivery)
                self.db.execute("UPDATE tasks SET state='READY',payload=?,payload_sha=?,payload_bytes=?,"
                    "completion_lease_sha=?,completion_worker=?,completion_incarnation=?,completion_sync_epoch=?,"
                    "completion_attempt=?,delivery_provenance_sha=? WHERE id=?",
                    (body, sha, len(body), lease_sha, lease['worker'], lease['worker_incarnation'],
                     lease['worker_sync_epoch'], lease['attempt'], delivery_sha, lease['task_id']))
                self.event('SAMPLER_GROUP_COMPLETED', delivery)
            else:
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

    def delivery_provenance(self, task_id):
        if self.schema_version < 2:
            raise ValueError('delivery provenance requires journal schema v2')
        with self.lock:
            row = self.db.execute('SELECT id,state,epoch,policy_head_sha,completion_lease_sha,'
                'completion_worker,completion_incarnation,completion_sync_epoch,completion_attempt,'
                'delivery_provenance_sha,payload_sha '
                'FROM tasks WHERE id=?', (task_id,)).fetchone()
            allowed = {'READY'}
            if self.schema_version >= 3:
                allowed.update({'WINDOW_RESERVED', 'FILTERED_LOW_SPREAD', 'NUMERIC_INVALID',
                    'DISPATCH_ABORTED', 'DISCARDED'})
            if row is None or row['state'] not in allowed or row['delivery_provenance_sha'] is None:
                raise ValueError('no completed sampler delivery provenance')
            expected = digest({
                'task_id': row['id'], 'lease_token_sha256': row['completion_lease_sha'],
                'attempt': row['completion_attempt'], 'journal_epoch': row['epoch'],
                'worker_id': row['completion_worker'],
                'worker_incarnation': row['completion_incarnation'],
                'worker_sync_epoch': row['completion_sync_epoch'],
                'policy_head_sha256': row['policy_head_sha'],
                'semantic_result_sha256': row['payload_sha'],
            })
            if expected != row['delivery_provenance_sha']:
                raise ValueError('durable sampler delivery provenance checksum mismatch')
            return dict(row)

    def _dispatch_record_event(self, window, event, detail):
        if window['event_tickets'] < 1:
            raise ValueError('dispatch event ticket was not reserved before state change')
        self.db.execute('UPDATE dispatch_windows SET event_tickets=event_tickets-1 WHERE window_id=?',
            (window['window_id'],))
        self.setmeta('dispatch_events_reserved', self.meta('dispatch_events_reserved')-1)
        self.setmeta('dispatch_events_used', self.meta('dispatch_events_used')+1)
        self.event(event, detail)

    def _dispatch_terminal(self, window, state, reason):
        self._dispatch_record_event(window, 'DISPATCH_WINDOW_TERMINAL', {
            'window_id': window['window_id'], 'state': state, 'reason': reason,
            'update_index': window['update_index'],
        })
        remaining = window['event_tickets']-1
        self.setmeta('dispatch_events_reserved', self.meta('dispatch_events_reserved')-remaining)
        self.db.execute('UPDATE dispatch_windows SET state=?,reason=?,event_tickets=0 WHERE window_id=?',
            (state, reason, window['window_id']))
        if state in ('BUDGET_EXHAUSTED', 'FENCED'):
            task_ids = json.loads(window['accepted_tasks'])
            for task_id in task_ids:
                self.db.execute("UPDATE tasks SET state='DISPATCH_ABORTED',payload=NULL,payload_bytes=NULL "
                    "WHERE id=? AND state='WINDOW_RESERVED'", (task_id,))
                self.db.execute("UPDATE dispatch_groups SET disposition='WINDOW_ABORTED' WHERE task_id=?",
                    (task_id,))
            self.db.execute("UPDATE tasks SET state='DISCARDED',lease=NULL,deadline=NULL,payload=NULL,"
                "payload_bytes=NULL,reason='DISPATCH_ABORTED' WHERE id IN "
                "(SELECT task_id FROM dispatch_refills WHERE window_id=?) "
                "AND state IN ('QUEUED','LEASED','READY')", (window['window_id'],))
            self.db.execute("UPDATE tasks SET state='DISCARDED',lease=NULL,deadline=NULL,payload=NULL,"
                "payload_bytes=NULL,reason='DISPATCH_TERMINAL_FENCE' WHERE state IN ('QUEUED','LEASED','READY') "
                "AND version=?", (self.meta('version'),))

    def dcp_bridge_state(self):
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        return {
            'state': self.meta('dcp_bridge_state'),
            'generation_id': self.meta('dcp_durable_generation_id'),
            'manifest_sha256': self.meta('dcp_durable_manifest_sha256'),
            'step': self.meta('dcp_durable_step'),
            'dispatch_next_update': self.meta('dispatch_next_update'),
            'journal_epoch': self.meta('epoch'),
        }

    def dcp_checkpoint_transaction(self, transaction_id):
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        with self.lock:
            row = self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (identity(transaction_id),)).fetchone()
            return None if row is None else dict(row)

    def make_pending_dcp_source_state(self, *, window_id, update_index, trainer_step, source_identity):
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        identity(window_id); identity(source_identity)
        if (type(update_index) is not int or type(trainer_step) is not int
                or trainer_step != update_index+1):
            raise ValueError('pending checkpoint cursor and Trainer step must be adjacent')
        manifest = self.dispatch_window_manifest(window_id)
        if manifest['update_index'] != update_index:
            raise ValueError('pending source window differs from the requested update')
        transaction_id = digest({'bridge': self.config['dcp_checkpoint_contract_sha256'],
            'run': self.config['run_sha256'], 'epoch': self.meta('epoch'),
            'window': window_id, 'manifest': manifest['manifest_sha256']})
        return {
            'schema': 'journal-action-window-source-v2', 'kind': 'PENDING_DURABLE',
            'window_source_identity': source_identity,
            'journal_epoch': self.meta('epoch'),
            'durable_generation_id': self.meta('dcp_durable_generation_id'),
            'durable_manifest_sha256': self.meta('dcp_durable_manifest_sha256'),
            'committed_dispatch_cursor': update_index,
            'checkpoint_resume_cursor': update_index+1,
            'trainer_step': trainer_step,
            'pending_update': {
                'transaction_id': transaction_id, 'window_id': window_id,
                'update_index': update_index, 'dispatch_manifest_sha256': manifest['manifest_sha256'],
                'predecessor_generation_id': self.meta('dcp_durable_generation_id'),
                'predecessor_manifest_sha256': self.meta('dcp_durable_manifest_sha256'),
                'source_cursor_digest': digest(manifest['task_payload_sha256']),
            },
        }

    def dcp_source_state(self, *, trainer_step, generation_id=None):
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        if type(trainer_step) is not int or trainer_step < 0:
            raise ValueError('invalid checkpoint Trainer step')
        if generation_id is not None:
            identity(generation_id)
        tx = self.db.execute("SELECT * FROM dcp_transactions WHERE state IN "
            "('BASELINE_SAVING','EXECUTING','STEP_EXECUTED_PENDING_DURABLE','DCP_SAVING','INSTALL_PENDING') "
            "ORDER BY rowid DESC LIMIT 1").fetchone()
        if tx is not None:
            source_state = json.loads(tx['source_state']) if tx['source_state'] else None
            if tx['state'] == 'EXECUTING':
                raise ValueError('cannot checkpoint before optimizer execution has completed')
            if not isinstance(source_state, dict):
                raise ValueError('pending DCP transaction has no source cursor snapshot')
            if generation_id is not None:
                source_state = dict(source_state)
                source_state['checkpoint_generation_id'] = generation_id
                if source_state.get('trainer_step') != trainer_step:
                    raise ValueError('pending source Trainer step differs from live Trainer')
            return source_state
        if self.meta('dcp_bridge_state') != 'ACTIVE':
            raise ValueError('cannot save a full RL checkpoint without an active durable head')
        cursor = self.meta('dispatch_next_update')
        if trainer_step != cursor:
            raise ValueError('idle checkpoint Trainer step differs from committed cursor')
        return {
            'schema': 'journal-action-window-source-v2', 'kind': 'BOUND_IDLE',
            'window_source_identity': self.config.get('window_source_identity', ''),
            'journal_epoch': self.meta('epoch'),
            'durable_generation_id': self.meta('dcp_durable_generation_id'),
            'durable_manifest_sha256': self.meta('dcp_durable_manifest_sha256'),
            'committed_dispatch_cursor': cursor,
            'checkpoint_resume_cursor': cursor,
            'trainer_step': trainer_step,
            'pending_update': None,
            'checkpoint_generation_id': generation_id,
        }

    def reconcile_dcp_source_state(self, source_state, *, trainer_step, verified_resume_context):
        """Reject unverified/stale cursor pairings; manager owns the marker verification."""
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        if not isinstance(verified_resume_context, dict) or verified_resume_context.get('marker_verified') is not True:
            raise ValueError('DCP source state cannot bind before manager verifies a complete marker')
        if (not isinstance(source_state, dict)
                or source_state.get('schema') != 'journal-action-window-source-v2'
                or source_state.get('kind') not in ('BOUND_IDLE','PENDING_DURABLE')
                or type(trainer_step) is not int
                or source_state.get('trainer_step') != trainer_step
                or source_state.get('checkpoint_resume_cursor') != trainer_step):
            raise ValueError('checkpoint source step/resume cursor is malformed or inconsistent')
        if (source_state.get('window_source_identity') != verified_resume_context.get('window_source_identity')
                or source_state.get('checkpoint_generation_id') != verified_resume_context.get('generation_id')
                or source_state.get('journal_epoch') != verified_resume_context.get('saved_journal_epoch')):
            raise ValueError('checkpoint source identity/generation/epoch differs from verified DCP context')
        if source_state['kind'] == 'BOUND_IDLE':
            cursor_matches = (source_state.get('committed_dispatch_cursor') == self.meta('dispatch_next_update')
                and trainer_step == self.meta('dispatch_next_update'))
            generation_matches = (source_state.get('durable_generation_id')
                == self.meta('dcp_durable_generation_id')
                == verified_resume_context.get('generation_id'))
            manifest_matches = (source_state.get('durable_manifest_sha256')
                == self.meta('dcp_durable_manifest_sha256')
                == verified_resume_context.get('manifest_sha256'))
            # The step-zero checkpoint cannot contain its own final manifest
            # digest without a self-reference. Permit exactly that bootstrap
            # shape only when the verified generation is the complete baseline
            # transaction and the journal head/marker independently agree.
            baseline_source = (
                trainer_step == 0
                and source_state.get('committed_dispatch_cursor') == 0
                and source_state.get('checkpoint_resume_cursor') == 0
                and source_state.get('durable_manifest_sha256') is None
                and source_state.get('pending_update') is None
                and verified_resume_context.get('step') == 0
                and verified_resume_context.get('manifest_sha256') == self.meta('dcp_durable_manifest_sha256')
            )
            baseline_tx = None
            if baseline_source:
                baseline_tx = self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                    (identity(verified_resume_context.get('transaction_id')),)).fetchone()
            baseline_matches = (baseline_tx is not None
                and baseline_tx['window_id'] is None
                and baseline_tx['update_index'] == -1
                and baseline_tx['expected_post_step'] == 0
                and baseline_tx['predecessor_generation'] is None
                and baseline_tx['generation_id'] == verified_resume_context.get('generation_id')
                and baseline_tx['manifest_sha'] == verified_resume_context.get('manifest_sha256')
                and baseline_tx['state'] in ('ACTIVE', 'INSTALL_PENDING'))
            if not (cursor_matches and generation_matches and (manifest_matches or baseline_matches)):
                raise ValueError('bound-idle source state differs from journal durable head/cursor')
            if self.meta('dcp_bridge_state') == 'ACTIVE':
                return 'BOUND_IDLE'
            if self.meta('dcp_bridge_state') == 'RECOVERING' and verified_resume_context.get('generation_id') == self.meta('dcp_durable_generation_id'):
                return 'REINSTALL_ACTIVE_HEAD'
            raise ValueError('bound-idle source state cannot reconcile with current DCP transaction state')
        pending = source_state.get('pending_update')
        if not isinstance(pending, dict) or set(pending) != {
                'transaction_id','window_id','update_index','dispatch_manifest_sha256',
                'predecessor_generation_id','predecessor_manifest_sha256','source_cursor_digest'}:
            raise ValueError('pending update descriptor is malformed')
        tx = self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
            (identity(pending['transaction_id']),)).fetchone()
        if (tx is None or tx['window_id'] != pending['window_id']
                or tx['update_index'] != pending['update_index']
                or tx['journal_epoch'] != source_state.get('journal_epoch')
                or tx['expected_post_step'] != trainer_step
                or tx['manifest_sha'] != verified_resume_context.get('manifest_sha256')
                or tx['generation_id'] != verified_resume_context.get('generation_id')
                or tx['predecessor_generation'] != pending['predecessor_generation_id']
                or tx['predecessor_manifest_sha'] != pending['predecessor_manifest_sha256']
                or tx['state'] not in ('INSTALL_PENDING','ACTIVE')):
            raise ValueError('verified checkpoint has no matching durable transaction history')
        window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
            (pending['window_id'],)).fetchone()
        if window is None or window['manifest_sha'] != pending['dispatch_manifest_sha256'] or window['update_index'] != pending['update_index']:
            raise ValueError('pending source cursor/window manifest differs from durable journal inputs')
        payload_sha = {}
        for task_id in json.loads(window['accepted_tasks']):
            row = self.db.execute('SELECT payload_sha FROM tasks WHERE id=?', (task_id,)).fetchone()
            if row is None or not row['payload_sha']:
                raise ValueError('pending source cursor payload identity is unavailable')
            payload_sha[task_id] = row['payload_sha']
        expected_manifest = digest({'window_id':window['window_id'],'update_index':window['update_index'],
            'journal_epoch':window['journal_epoch'],'policy_head_sha256':window['policy_head_sha'],
            'filter_contract_sha256':window['filter_contract_sha'],'task_payload_sha256':payload_sha})
        if (expected_manifest != pending['dispatch_manifest_sha256']
                or pending['source_cursor_digest'] != digest(payload_sha)):
            raise ValueError('pending source cursor digest differs from durable task inputs')
        if (self.meta('dispatch_next_update') not in (pending['update_index'], trainer_step)
                or source_state.get('committed_dispatch_cursor') != pending['update_index']
                or source_state.get('durable_generation_id') != tx['predecessor_generation']
                or source_state.get('durable_manifest_sha256') != tx['predecessor_manifest_sha']):
            raise ValueError('pending checkpoint before/resume cursor/predecessor differs from journal transaction')
        return tx['state']

    def begin_dcp_baseline(self, *, transaction_id, generation_id, source_state):
        """Start first full RL step-0 DCP generation; no rollout is admissible yet."""
        self.coordinator()
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        identity(transaction_id); identity(generation_id)
        body = canonical(source_state).decode()
        if len(body.encode()) > 65536 or source_state.get('kind') != 'BOUND_IDLE' or source_state.get('checkpoint_resume_cursor') != 0:
            raise ValueError('step-0 baseline source state must be a bounded bound-idle cursor-0 record')
        with self.transaction():
            if self.meta('dcp_bridge_state') == 'ACTIVE':
                prior = self.db.execute("SELECT * FROM dcp_transactions WHERE transaction_id=?",
                    (transaction_id,)).fetchone()
                if prior is not None and prior['state'] == 'ACTIVE' and prior['generation_id'] == generation_id:
                    return dict(prior)
                raise ValueError('step-0 baseline already committed; generation IDs cannot be reused')
            if self.meta('dcp_bridge_state') not in ('EMPTY', 'RECOVERING') or self.meta('dispatch_next_update') != 0:
                raise ValueError('baseline can only initialize an empty/restoring cursor-0 journal')
            existing = self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone()
            if existing is not None:
                if existing['generation_id'] != generation_id or existing['state'] not in ('BASELINE_SAVING',):
                    raise ValueError('baseline transaction ID conflicts with existing journal history')
                return dict(existing)
            if self.meta('dispatch_events_used') + self.meta('dispatch_events_reserved') + 1 > self.dispatch_limits.max_dispatch_events:
                raise ValueError('DCP baseline event capacity exhausted before mutation')
            self.db.execute('INSERT INTO dcp_transactions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (transaction_id, None, -1, self.meta('epoch'), None, None, 0, generation_id,
                 body, None, None, None, 'BASELINE_SAVING'))
            self.setmeta('dcp_bridge_state', 'BASELINE_SAVING')
            self.setmeta('dispatch_events_used', self.meta('dispatch_events_used')+1)
            self.event('RL_DCP_BASELINE_STARTED', {'transaction_id': transaction_id, 'generation_id': generation_id})
            return dict(self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone())

    def begin_dcp_update_execution(self, *, window_id, update_index, transaction_id, source_state):
        """Persist intent before the optimizer; recovery can distinguish executed work from a reservation."""
        self.coordinator()
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        identity(window_id); identity(transaction_id)
        body = canonical(source_state).decode()
        if len(body.encode()) > 65536 or source_state.get('kind') != 'PENDING_DURABLE':
            raise ValueError('pre-optimizer intent requires a bounded pending source record')
        with self.transaction():
            self.ready()
            window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?', (window_id,)).fetchone()
            if (window is None or window['state'] != 'READY_WINDOW' or window['update_index'] != update_index
                    or update_index != self.meta('dispatch_next_update')
                    or source_state.get('checkpoint_resume_cursor') != update_index+1
                    or source_state.get('pending_update', {}).get('window_id') != window_id
                    or source_state.get('pending_update', {}).get('dispatch_manifest_sha256') != window['manifest_sha']):
                raise ValueError('pre-optimizer intent differs from the sealed ready window/cursor')
            predecessor = self.meta('dcp_durable_generation_id')
            predecessor_manifest = self.meta('dcp_durable_manifest_sha256')
            if not predecessor or not predecessor_manifest or self.meta('dcp_bridge_state') != 'ACTIVE':
                raise ValueError('pre-optimizer update requires an active complete durable predecessor')
            prior = self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone()
            if prior is not None:
                if (prior['window_id'] == window_id and prior['update_index'] == update_index
                        and prior['state'] == 'EXECUTING' and prior['source_state'] == body):
                    return dict(prior)
                raise ValueError('update transaction ID reused for another window or state')
            active = self.db.execute("SELECT 1 FROM dcp_transactions WHERE state IN "
                "('EXECUTING','STEP_EXECUTED_PENDING_DURABLE','DCP_SAVING','INSTALL_PENDING') LIMIT 1").fetchone()
            if active:
                raise ValueError('another DCP update transaction is unresolved')
            self.db.execute('INSERT INTO dcp_transactions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (transaction_id, window_id, update_index, self.meta('epoch'), predecessor,
                 predecessor_manifest, update_index+1, None, body, None, None, None, 'EXECUTING'))
            self._dispatch_record_event(window, 'RL_DCP_UPDATE_EXECUTING', {
                'transaction_id': transaction_id, 'window_id': window_id,
                'update_index': update_index, 'predecessor_generation': predecessor})
            return dict(self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone())

    def mark_dcp_update_executed(self, *, window_id, update_index):
        self.coordinator()
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        with self.transaction():
            tx = self.db.execute("SELECT * FROM dcp_transactions WHERE window_id=? AND state='EXECUTING'",
                (window_id,)).fetchone()
            if tx is None or tx['update_index'] != update_index:
                raise ValueError('post-optimizer execution lacks its pre-optimizer transaction intent')
            self.db.execute("UPDATE dcp_transactions SET state='STEP_EXECUTED_PENDING_DURABLE' WHERE transaction_id=?",
                (tx['transaction_id'],))
            return tx['transaction_id']

    def begin_dcp_checkpoint_write(self, *, transaction_id, generation_id, post_step, source_state, actor_weight_sha256):
        self.coordinator()
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        identity(transaction_id); identity(generation_id); identity(actor_weight_sha256)
        body = canonical(source_state).decode()
        if len(body.encode()) > 65536 or type(post_step) is not int or post_step < 0:
            raise ValueError('checkpoint transaction fields are malformed or oversized')
        with self.transaction():
            tx = self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone()
            if tx is None:
                raise ValueError('checkpoint write lacks a durable update intent')
            if tx['state'] == 'DCP_SAVING':
                if (tx['generation_id'] == generation_id and tx['expected_post_step'] == post_step
                        and tx['source_state'] == body and tx['actor_weight_sha'] == actor_weight_sha256):
                    return dict(tx)
                raise ValueError('duplicate checkpoint write differs from the exact generation intent')
            if tx['state'] not in ('EXECUTING', 'STEP_EXECUTED_PENDING_DURABLE', 'BASELINE_SAVING'):
                raise ValueError('transaction is not eligible for DCP write')
            if tx['expected_post_step'] != post_step:
                raise ValueError('DCP trainer step differs from transaction intent')
            exists = self.db.execute('SELECT 1 FROM dcp_generation_history WHERE generation_id=?',
                (generation_id,)).fetchone()
            if exists:
                raise ValueError('DCP generation ID is immutable and cannot be reused')
            self.db.execute("UPDATE dcp_transactions SET generation_id=?,source_state=?,actor_weight_sha=?,state='DCP_SAVING' "
                "WHERE transaction_id=?", (generation_id, body, actor_weight_sha256, transaction_id))
            self.setmeta('dcp_bridge_state', 'DCP_SAVING')
            return dict(self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone())

    def commit_dcp_checkpoint_marker(self, *, transaction_id, manifest_sha256, marker_sha256, actor_weight_sha256):
        self.coordinator()
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        identity(transaction_id); identity(manifest_sha256); identity(marker_sha256); identity(actor_weight_sha256)
        with self.transaction():
            tx = self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone()
            if tx is None:
                raise ValueError('unknown DCP transaction')
            if tx['state'] == 'INSTALL_PENDING':
                if tx['manifest_sha'] == manifest_sha256 and tx['marker_sha'] == marker_sha256:
                    return dict(tx)
                raise ValueError('conflicting DCP marker for already committed transaction')
            if tx['state'] != 'DCP_SAVING' or tx['generation_id'] is None:
                raise ValueError('DCP marker cannot commit before a started DCP write')
            if tx['actor_weight_sha'] != actor_weight_sha256:
                raise ValueError('marker actor digest differs from pending DCP intent')
            if tx['window_id'] is not None:
                window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?', (tx['window_id'],)).fetchone()
                if (window is None or window['state'] != 'STEP_EXECUTED_PENDING_DURABLE'
                        or window['manifest_sha'] is None or window['update_index'] != tx['update_index']):
                    raise ValueError('DCP transaction no longer matches executed dispatch window')
            self.db.execute("UPDATE dcp_transactions SET manifest_sha=?,marker_sha=?,state='INSTALL_PENDING' "
                "WHERE transaction_id=?", (manifest_sha256, marker_sha256, transaction_id))
            self.db.execute('INSERT INTO dcp_generation_history VALUES(?,?,?,?,?,?,?,?)',
                (tx['generation_id'], transaction_id, tx['expected_post_step'],
                 tx['predecessor_generation'], manifest_sha256, marker_sha256, actor_weight_sha256, 'INSTALL_PENDING'))
            self.setmeta('dcp_durable_generation_id', tx['generation_id'])
            self.setmeta('dcp_durable_manifest_sha256', manifest_sha256)
            self.setmeta('dcp_durable_step', tx['expected_post_step'])
            self.setmeta('version', tx['expected_post_step'])
            self.setmeta('weights', actor_weight_sha256)
            self.setmeta('policy_head_sha256', None)
            self.setmeta('dcp_bridge_state', 'INSTALL_PENDING')
            # Every new installation gets a strictly greater worker sync epoch.
            for worker in self.config['workers']:
                row = self.worker_binding(worker)
                self.db.execute('UPDATE worker_bindings SET sync_epoch=?,policy_head_sha=NULL,version=NULL,weights=NULL,'
                    'sampler_contract_sha=NULL,acknowledged_epoch=NULL WHERE worker=?',
                    (row['sync_epoch']+1, worker))
            self.setmeta('ack_epoch', -1)
            self.db.execute('DELETE FROM dcp_install_acks WHERE transaction_id=?', (transaction_id,))
            return dict(self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone())

    def acknowledge_dcp_install(self, transaction_id, acknowledgement):
        self.coordinator()
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        required = {'worker_id','worker_incarnation','sync_epoch','policy_head_sha256',
            'checkpoint_manifest_sha256','observed_weight_sha256','sampler_contract_sha256'}
        if not isinstance(acknowledgement, dict) or set(acknowledgement) != required:
            raise ValueError('manifest-bound sampler install ACK fields required')
        for name in ('transaction_id','policy_head_sha256','checkpoint_manifest_sha256',
                'observed_weight_sha256','sampler_contract_sha256'):
            identity(transaction_id if name == 'transaction_id' else acknowledgement[name])
        worker = acknowledgement['worker_id']
        with self.transaction():
            tx = self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone()
            reinstall_active = (tx is not None and tx['state'] == 'ACTIVE'
                and self.meta('dcp_bridge_state') == 'RECOVERING'
                and tx['generation_id'] == self.meta('dcp_durable_generation_id'))
            if tx is None or (tx['state'] != 'INSTALL_PENDING' and not reinstall_active):
                raise ValueError('install ACK has no pending durable checkpoint transaction')
            expected_head = self.sampler_policy_head()
            binding = self.worker_binding(worker)
            if (worker not in self.config['workers']
                    or acknowledgement['worker_incarnation'] != binding['incarnation']
                    or type(acknowledgement['sync_epoch']) is not int
                    or acknowledgement['sync_epoch'] != binding['sync_epoch']
                    or acknowledgement['policy_head_sha256'] != expected_head['policy_head_sha256']
                    or acknowledgement['checkpoint_manifest_sha256'] != tx['manifest_sha']
                    or acknowledgement['observed_weight_sha256'] != tx['actor_weight_sha']
                    or acknowledgement['sampler_contract_sha256'] != self.config['sampler_contract_sha256']):
                raise ValueError('install ACK is not bound to current worker incarnation/head/checkpoint')
            prior = self.db.execute('SELECT * FROM dcp_install_acks WHERE transaction_id=? AND worker=?',
                (transaction_id, worker)).fetchone()
            values = (transaction_id, worker, binding['incarnation'], binding['sync_epoch'],
                expected_head['policy_head_sha256'], tx['manifest_sha'], tx['actor_weight_sha'],
                self.config['sampler_contract_sha256'])
            if prior is not None:
                if tuple(prior) != values:
                    raise ValueError('duplicate worker ACK conflicts with prior manifest-bound ACK')
                return dict(prior)
            self.db.execute('INSERT INTO dcp_install_acks VALUES(?,?,?,?,?,?,?,?)', values)
            self.db.execute('UPDATE worker_bindings SET policy_head_sha=?,version=?,weights=?,sampler_contract_sha=?,'
                'acknowledged_epoch=? WHERE worker=?', (expected_head['policy_head_sha256'],
                expected_head['policy_revision'], expected_head['actor_weight_sha256'],
                expected_head['sampler_contract_sha256'], expected_head['journal_epoch'], worker))
            return dict(self.db.execute('SELECT * FROM dcp_install_acks WHERE transaction_id=? AND worker=?',
                (transaction_id, worker)).fetchone())

    def activate_dcp_checkpoint(self, transaction_id):
        self.coordinator()
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        identity(transaction_id)
        with self.transaction():
            tx = self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone()
            if tx is None:
                raise ValueError('unknown DCP transaction')
            reinstall_active = (tx['state'] == 'ACTIVE'
                and self.meta('dcp_bridge_state') == 'RECOVERING'
                and tx['generation_id'] == self.meta('dcp_durable_generation_id'))
            if tx['state'] == 'ACTIVE' and not reinstall_active:
                return dict(tx)
            if tx['state'] != 'INSTALL_PENDING' and not reinstall_active:
                raise ValueError('DCP transaction is not awaiting worker installation')
            count = self.db.execute('SELECT count(*) FROM dcp_install_acks WHERE transaction_id=?',
                (transaction_id,)).fetchone()[0]
            if count != len(self.config['workers']):
                raise ValueError('cannot activate checkpoint before all manifest-bound worker ACKs')
            if tx['window_id'] is not None:
                window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?', (tx['window_id'],)).fetchone()
                old_cursor = self.meta('dispatch_next_update')
                if window is None or tx['expected_post_step'] != window['update_index']+1:
                    raise ValueError('dispatch window is inconsistent with completed checkpoint')
                if old_cursor == window['update_index'] and window['state'] == 'STEP_EXECUTED_PENDING_DURABLE':
                    self.db.execute("UPDATE dispatch_windows SET state='DURABLE_COMMITTED',event_tickets=0 WHERE window_id=?",
                        (tx['window_id'],))
                    self.setmeta('dispatch_next_update', tx['expected_post_step'])
                elif old_cursor == tx['expected_post_step'] and window['state'] == 'DURABLE_COMMITTED':
                    pass  # Recovery after cursor activation; exact transaction makes this idempotent.
                else:
                    raise ValueError('dispatch cursor/window predecessor is inconsistent with completed checkpoint')
            elif tx['expected_post_step'] != 0 or self.meta('dispatch_next_update') != 0:
                raise ValueError('baseline activation must preserve cursor zero')
            if not reinstall_active:
                self.db.execute("UPDATE dcp_transactions SET state='ACTIVE' WHERE transaction_id=?", (transaction_id,))
                self.db.execute("UPDATE dcp_generation_history SET state='ACTIVE' WHERE transaction_id=?", (transaction_id,))
            self.setmeta('dcp_bridge_state', 'ACTIVE')
            self.setmeta('policy_head_sha256', self.sampler_policy_head()['policy_head_sha256'])
            self.setmeta('ack_epoch', self.meta('epoch'))
            return dict(self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone())

    def recoverable_dcp_transactions(self):
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        rows = self.db.execute("SELECT * FROM dcp_transactions WHERE state IN "
            "('DCP_SAVING','INSTALL_PENDING','ACTIVE','STEP_EXECUTED_PENDING_DURABLE','EXECUTING') ORDER BY rowid").fetchall()
        return tuple(dict(row) for row in rows)

    def abort_unmarked_dcp_transaction(self, transaction_id, *, reason_code):
        self.coordinator()
        if reason_code not in ('NO_COMPLETE_MARKER','PRE_OPTIMIZER_RECOVERY'):
            raise ValueError('bounded DCP recovery reason required')
        with self.transaction():
            tx = self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (identity(transaction_id),)).fetchone()
            if tx is None:
                raise ValueError('unknown DCP recovery transaction')
            if tx['state'] == 'ABORTED_RECOVERY':
                return dict(tx)
            if tx['state'] not in ('EXECUTING','STEP_EXECUTED_PENDING_DURABLE','DCP_SAVING'):
                raise ValueError('committed/active DCP transaction cannot be aborted as unmarked')
            if tx['predecessor_generation'] is None:
                raise ValueError('no complete predecessor exists for DCP rollback')
            self.db.execute("UPDATE dcp_transactions SET state='ABORTED_RECOVERY' WHERE transaction_id=?",
                (transaction_id,))
            if tx['window_id'] is not None:
                self.db.execute("UPDATE dispatch_windows SET state='ABORTED_RECOVERY',reason=?,event_tickets=0 WHERE window_id=?",
                    (reason_code, tx['window_id']))
                self.db.execute("UPDATE tasks SET state='DISPATCH_ABORTED',payload=NULL,payload_bytes=NULL,reason=? "
                    "WHERE id IN (SELECT task_id FROM dispatch_groups WHERE window_id=?) AND state='WINDOW_RESERVED'",
                    (reason_code, tx['window_id']))
                self.db.execute("UPDATE dispatch_groups SET disposition='WINDOW_ABORTED' WHERE window_id=? AND disposition='WINDOW_RESERVED'",
                    (tx['window_id'],))
                self.setmeta('dispatch_next_update', tx['update_index'])
            self.setmeta('dcp_durable_generation_id', tx['predecessor_generation'])
            self.setmeta('dcp_durable_manifest_sha256', tx['predecessor_manifest_sha'])
            predecessor = self.db.execute('SELECT step,actor_weight_sha FROM dcp_generation_history WHERE generation_id=?',
                (tx['predecessor_generation'],)).fetchone()
            if predecessor is None:
                raise ValueError('predecessor generation history is missing')
            self.setmeta('dcp_durable_step', predecessor['step'])
            self.setmeta('version', predecessor['step'])
            self.setmeta('weights', predecessor['actor_weight_sha'])
            self.setmeta('dcp_bridge_state', 'RECOVERING')
            self.setmeta('policy_head_sha256', None)
            return dict(self.db.execute('SELECT * FROM dcp_transactions WHERE transaction_id=?',
                (transaction_id,)).fetchone())

    def active_dcp_resume_context(self):
        if self.schema_version != 4:
            raise ValueError('DCP durable bridge requires fresh schema-v4 journal')
        with self.lock:
            state = self.meta('dcp_bridge_state')
            generation = self.meta('dcp_durable_generation_id')
            if not generation:
                return None
            row = self.db.execute('SELECT * FROM dcp_generation_history WHERE generation_id=?',
                (generation,)).fetchone()
            if row is None:
                raise ValueError('journal durable head has no generation manifest history')
            return {'state': state, 'generation_id': generation, 'manifest_sha256': row['manifest_sha'],
                'marker_sha256': row['marker_sha'], 'step': row['step'], 'transaction_id': row['transaction_id'],
                'dispatch_next_update': self.meta('dispatch_next_update'), 'journal_epoch': self.meta('epoch')}

    def begin_dispatch_window(self, update_index, window_id, *, filter_contract_sha256):
        """Open one bounded v3 window; repeated same-ID begin is idempotent."""
        self.coordinator()
        if self.schema_version < 3:
            raise ValueError('zero-variance dispatch requires fresh journal schema v3')
        identity(window_id)
        if type(update_index) is not int or update_index < 0:
            raise ValueError('invalid dispatch update index')
        if identity(filter_contract_sha256) != self.config['dispatch_contract_sha256']:
            raise ValueError('filter contract differs from immutable journal configuration')
        from .objectives import GROUPED_ADVANTAGES_FILTER_CONTRACT
        if filter_contract_sha256 != digest(GROUPED_ADVANTAGES_FILTER_CONTRACT):
            raise ValueError('filter contract differs from the source-defined objective')
        limit = self.dispatch_limits
        tickets = limit.max_scored_per_window+4
        with self.transaction():
            self.ready()
            if update_index != self.meta('dispatch_next_update'):
                raise ValueError('dispatch update index differs from journal cursor')
            prior = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                (window_id,)).fetchone()
            if prior is not None:
                if (prior['update_index'] != update_index
                        or prior['journal_epoch'] != self.meta('epoch')
                        or prior['policy_head_sha'] != self.meta('policy_head_sha256')
                        or prior['filter_contract_sha'] != filter_contract_sha256):
                    raise ValueError('dispatch window ID reused for another immutable contract')
                if prior['state'] == 'OPEN':
                    return dict(prior)
                raise ValueError('dispatch window ID is already terminal/reserved')
            if self.db.execute("SELECT 1 FROM dispatch_windows WHERE update_index=? "
                    "AND state='BUDGET_EXHAUSTED' LIMIT 1", (update_index,)).fetchone():
                raise ValueError('dispatch budget was exhausted for this update; rotate the immutable run')
            active = self.db.execute("SELECT 1 FROM dispatch_windows WHERE state IN "
                "('OPEN','READY_WINDOW','STEP_EXECUTED_PENDING_DURABLE') LIMIT 1").fetchone()
            if active:
                raise ValueError('previous dispatch window awaits a durable-head commit')
            if self.meta('dispatch_windows_total') >= limit.max_windows_total:
                raise ValueError('run-wide dispatch window budget exhausted')
            if (self.meta('dispatch_events_used') + self.meta('dispatch_events_reserved') + tickets
                    > limit.max_dispatch_events):
                raise ValueError('dispatch event capacity exhausted before window mutation')
            initial = {
                'window_id': window_id, 'update_index': update_index,
                'journal_epoch': self.meta('epoch'),
                'policy_head_sha256': self.meta('policy_head_sha256'),
                'filter_contract_sha256': filter_contract_sha256,
                'required_groups': limit.groups_per_window,
            }
            self.db.execute('INSERT INTO dispatch_windows VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (window_id, update_index, self.meta('epoch'), self.meta('policy_head_sha256'),
                 filter_contract_sha256, 'OPEN', limit.groups_per_window, '[]', 0, 0, 0,
                 tickets-1, 0, None, None))
            self.setmeta('dispatch_windows_total', self.meta('dispatch_windows_total')+1)
            self.setmeta('dispatch_events_reserved', self.meta('dispatch_events_reserved')+tickets-1)
            self.setmeta('dispatch_events_used', self.meta('dispatch_events_used')+1)
            self.event('DISPATCH_WINDOW_OPENED', initial)
            return dict(self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                (window_id,)).fetchone())

    def classify_next_ready_group(self, window_id):
        """Atomically classify the next READY task and reserve or terminally skip it."""
        self.coordinator()
        if self.schema_version < 3:
            raise ValueError('zero-variance dispatch requires fresh journal schema v3')
        from .objectives import classify_reward_group
        limit = self.dispatch_limits
        with self.transaction():
            self.ready()
            window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                (window_id,)).fetchone()
            if window is None:
                raise ValueError('unknown dispatch window')
            if window['state'] == 'READY_WINDOW':
                return {'status': 'READY_WINDOW', 'manifest_sha256': window['manifest_sha']}
            if window['state'] != 'OPEN':
                return {'status': window['state'], 'reason': window['reason']}
            if (window['journal_epoch'] != self.meta('epoch')
                    or window['policy_head_sha'] != self.meta('policy_head_sha256')
                    or window['filter_contract_sha'] != self.config['dispatch_contract_sha256']):
                self._dispatch_terminal(window, 'FENCED', 'head_or_filter_changed')
                return {'status': 'FENCED'}
            if window['needs_replacement'] and window['replacements'] >= limit.max_replacements_per_window:
                self._dispatch_terminal(window, 'BUDGET_EXHAUSTED', 'window_replacement_budget')
                return {'status': 'BUDGET_EXHAUSTED', 'reason': 'window_replacement_budget'}
            if (window['scored_groups'] >= limit.max_scored_per_window
                    or self.meta('dispatch_scored_total') >= limit.max_scored_groups_total):
                self._dispatch_terminal(window, 'BUDGET_EXHAUSTED', 'scored_group_budget')
                return {'status': 'BUDGET_EXHAUSTED', 'reason': 'scored_group_budget'}
            row = self.db.execute("SELECT t.* FROM tasks t WHERE t.state='READY' AND t.version=? "
                "AND t.id NOT IN (SELECT task_id FROM dispatch_groups) AND ("
                "NOT EXISTS (SELECT 1 FROM dispatch_refills r WHERE r.task_id=t.id) OR "
                "EXISTS (SELECT 1 FROM dispatch_refills r WHERE r.task_id=t.id AND r.window_id=?)) "
                "ORDER BY t.rowid LIMIT 1", (self.meta('version'), window_id)).fetchone()
            if row is None:
                return {'status': 'WAIT'}
            if row['payload'] is None or hashlib.sha256(row['payload']).hexdigest() != row['payload_sha']:
                raise ValueError('READY task payload/hash mismatch during dispatch')
            spec = json.loads(row['spec'])
            if (spec.get('dispatch_contract_sha256') != self.config['dispatch_contract_sha256']
                    or spec.get('policy_head_sha256') != self.meta('policy_head_sha256')
                    or spec.get('journal_epoch') != self.meta('epoch')):
                raise StaleLease('READY task is not bound to current v3 dispatch contract/head')
            body = json.loads(row['payload'])
            rollouts = body['rollouts']
            if len(rollouts) != self.limits.group_size:
                raise ValueError('READY task does not contain one complete prompt group')
            action_tokens = sum(len(item['response_ids']) for item in rollouts)
            if (window['action_tokens'] + action_tokens > limit.max_action_tokens_per_window
                    or self.meta('dispatch_action_tokens_total') + action_tokens > limit.max_action_tokens_total):
                self._dispatch_terminal(window, 'BUDGET_EXHAUSTED', 'action_token_budget')
                return {'status': 'BUDGET_EXHAUSTED', 'reason': 'action_token_budget'}
            replacement = bool(window['needs_replacement'])
            if replacement and self.meta('dispatch_replacements_total') >= limit.max_replacements_total:
                self._dispatch_terminal(window, 'BUDGET_EXHAUSTED', 'run_replacement_budget')
                return {'status': 'BUDGET_EXHAUSTED', 'reason': 'run_replacement_budget'}
            rewards = [item['reward'] for item in rollouts]
            classification = classify_reward_group(rewards)
            status = classification['status']
            task_id = row['id']
            accepted = json.loads(window['accepted_tasks'])
            next_scored = window['scored_groups']+1
            next_replacements = window['replacements']+int(replacement)
            next_tokens = window['action_tokens']+action_tokens
            if replacement:
                self.setmeta('dispatch_replacements_total', self.meta('dispatch_replacements_total')+1)
            self.setmeta('dispatch_scored_total', self.meta('dispatch_scored_total')+1)
            self.setmeta('dispatch_action_tokens_total', self.meta('dispatch_action_tokens_total')+action_tokens)
            if status == 'ELIGIBLE':
                disposition = 'WINDOW_RESERVED'
                self.setmeta('dispatch_eligible_total', self.meta('dispatch_eligible_total')+1)
                accepted.append(task_id)
                self.db.execute("UPDATE tasks SET state='WINDOW_RESERVED' WHERE id=?", (task_id,))
            elif status == 'LOW_SPREAD':
                disposition = 'FILTERED_LOW_SPREAD'
                self.setmeta('dispatch_low_spread_total', self.meta('dispatch_low_spread_total')+1)
                self.db.execute("UPDATE tasks SET state=?,payload=NULL,payload_bytes=NULL WHERE id=?",
                    (disposition, task_id))
            else:
                disposition = 'NUMERIC_INVALID'
                self.setmeta('dispatch_numeric_invalid_total', self.meta('dispatch_numeric_invalid_total')+1)
                self.db.execute("UPDATE tasks SET state=?,payload=NULL,payload_bytes=NULL WHERE id=?",
                    (disposition, task_id))
            self.db.execute('INSERT INTO dispatch_groups VALUES(?,?,?,?,?,?,?,?,?)',
                (task_id, window_id, disposition, row['payload_sha'],
                 classification.get('spread_float32_population'),
                 int(classification['exact_constant_python_reward']) if 'exact_constant_python_reward' in classification else None,
                 classification.get('reward_bucket', 'numeric_invalid'),
                 action_tokens, classification.get('reason')))
            next_needs_replacement = int(status != 'ELIGIBLE')
            self.db.execute('UPDATE dispatch_windows SET accepted_tasks=?,scored_groups=?,replacements=?, '
                'action_tokens=?,needs_replacement=? WHERE window_id=?',
                (canonical(accepted).decode(), next_scored, next_replacements, next_tokens,
                 next_needs_replacement, window_id))
            current = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                (window_id,)).fetchone()
            self._dispatch_record_event(current, 'DISPATCH_GROUP_CLASSIFIED', {
                'window_id': window_id, 'task_id': task_id, 'payload_sha256': row['payload_sha'],
                'disposition': disposition, 'spread_float32_population': classification.get('spread_float32_population'),
                'exact_constant_python_reward': classification.get('exact_constant_python_reward'),
                'reward_bucket': classification.get('reward_bucket', 'numeric_invalid'),
                'numeric_reason': classification.get('reason'), 'replacement_attempt': replacement,
                'filter_contract_sha256': window['filter_contract_sha'],
            })
            if len(accepted) == window['required_groups']:
                task_payloads = {task: self.db.execute('SELECT payload_sha FROM tasks WHERE id=?',
                    (task,)).fetchone()['payload_sha'] for task in accepted}
                manifest = digest({'window_id': window_id, 'update_index': window['update_index'],
                    'journal_epoch': window['journal_epoch'], 'policy_head_sha256': window['policy_head_sha'],
                    'filter_contract_sha256': window['filter_contract_sha'],
                    'task_payload_sha256': task_payloads})
                ready_window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                    (window_id,)).fetchone()
                self._dispatch_record_event(ready_window, 'DISPATCH_WINDOW_READY', {
                    'window_id': window_id, 'manifest_sha256': manifest,
                    'accepted_groups': len(accepted), 'action_tokens': next_tokens,
                })
                ready_window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                    (window_id,)).fetchone()
                keep = min(2, ready_window['event_tickets'])
                release = ready_window['event_tickets']-keep
                self.setmeta('dispatch_events_reserved', self.meta('dispatch_events_reserved')-release)
                self.db.execute("UPDATE dispatch_windows SET state='READY_WINDOW',manifest_sha=?,event_tickets=? WHERE window_id=?",
                    (manifest, keep, window_id))
                # Fence task admission and invalidate old-head queued/in-flight
                # delivery before the pre-step gate can expose this window.
                self.db.execute("UPDATE tasks SET state='DISCARDED',lease=NULL,deadline=NULL,payload=NULL,"
                    "payload_bytes=NULL,reason='DISPATCH_HEAD_FENCE' WHERE state IN ('QUEUED','LEASED','READY')")
                return {'status': 'READY_WINDOW', 'manifest_sha256': manifest}
            return {'status': disposition, 'task_id': task_id,
                'classification': classification, 'replacement_attempt': replacement}

    def dispatch_candidate_state(self, window_id):
        """Bounded refill query for the source; no provider call is made in SQL."""
        self.coordinator()
        if self.schema_version < 3:
            raise ValueError('dispatch refill requires journal schema v3')
        with self.transaction():
            self.ready()
            window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                (window_id,)).fetchone()
            if window is None or window['state'] != 'OPEN':
                return {'can_enqueue': False, 'terminal': True, 'reason': 'window_not_open'}
            if (window['needs_replacement']
                    and (window['replacements'] >= self.dispatch_limits.max_replacements_per_window
                         or self.db.execute('SELECT count(*) FROM dispatch_refills').fetchone()[0]
                            >= self.dispatch_limits.max_replacements_total)):
                self._dispatch_terminal(window, 'BUDGET_EXHAUSTED', 'refill_budget')
                return {'can_enqueue': False, 'terminal': True, 'reason': 'refill_budget'}
            if (window['scored_groups'] >= self.dispatch_limits.max_scored_per_window
                    or self.meta('dispatch_scored_total') >= self.dispatch_limits.max_scored_groups_total):
                self._dispatch_terminal(window, 'BUDGET_EXHAUSTED', 'scored_group_budget')
                return {'can_enqueue': False, 'terminal': True, 'reason': 'scored_group_budget'}
            pending = self.db.execute("SELECT 1 FROM tasks WHERE state IN ('QUEUED','LEASED') "
                "AND version=? LIMIT 1", (self.meta('version'),)).fetchone()
            if pending:
                return {'can_enqueue': False, 'terminal': False, 'reason': 'worker_task_pending'}
            refill_count = self.db.execute('SELECT count(*) FROM dispatch_refills WHERE window_id=?',
                (window_id,)).fetchone()[0]
            return {'can_enqueue': True, 'terminal': False,
                'replacement_required': bool(window['needs_replacement']),
                'replacement_ordinal': refill_count+1,
                'accepted_groups': len(json.loads(window['accepted_tasks'])),
                'remaining_groups': window['required_groups']-len(json.loads(window['accepted_tasks']))}

    def dispatch_window_manifest(self, window_id):
        """Return only immutable IDs/hashes, for a small rank broadcast."""
        if self.schema_version < 3:
            raise ValueError('zero-variance dispatch requires fresh journal schema v3')
        self.check_coordinator_alive()
        self.ready()
        with self.lock:
            window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                (window_id,)).fetchone()
            if window is None or window['state'] != 'READY_WINDOW':
                raise ValueError('dispatch window is not sealed and ready')
            if (window['journal_epoch'] != self.meta('epoch')
                    or window['policy_head_sha'] != self.meta('policy_head_sha256')
                    or window['filter_contract_sha'] != self.config['dispatch_contract_sha256']):
                raise StaleLease('dispatch window was fenced by a newer journal head')
            task_ids = json.loads(window['accepted_tasks'])
            payload_sha = {}
            for task_id in task_ids:
                row = self.db.execute('SELECT payload_sha,state FROM tasks WHERE id=?',
                    (task_id,)).fetchone()
                if row is None or row['state'] != 'WINDOW_RESERVED' or not row['payload_sha']:
                    raise ValueError('reserved task payload identity is unavailable')
                payload_sha[task_id] = row['payload_sha']
            manifest = digest({'window_id': window_id, 'update_index': window['update_index'],
                'journal_epoch': window['journal_epoch'], 'policy_head_sha256': window['policy_head_sha'],
                'filter_contract_sha256': window['filter_contract_sha'], 'task_payload_sha256': payload_sha})
            if manifest != window['manifest_sha']:
                raise ValueError('dispatch window manifest checksum mismatch')
            return {'window_id': window_id, 'update_index': window['update_index'],
                'journal_epoch': window['journal_epoch'], 'policy_head_sha256': window['policy_head_sha'],
                'filter_contract_sha256': window['filter_contract_sha'], 'manifest_sha256': manifest,
                'task_ids': tuple(task_ids), 'task_payload_sha256': payload_sha}

    def dispatch_window_results(self, window_id, *, task_indices=None):
        """Read selected rows; each rank can avoid loading other ranks' payloads."""
        manifest = self.dispatch_window_manifest(window_id)
        task_ids = manifest['task_ids']
        if task_indices is None:
            task_indices = tuple(range(len(task_ids)))
        if (not isinstance(task_indices, (tuple, list))
                or len(set(task_indices)) != len(task_indices)
                or any(type(index) is not int or not 0 <= index < len(task_ids) for index in task_indices)):
            raise ValueError('invalid rank-local dispatch task indices')
        groups = []
        with self.lock:
            for index in task_indices:
                task_id = task_ids[index]
                row = self.db.execute('SELECT payload,payload_sha,state FROM tasks WHERE id=?',
                    (task_id,)).fetchone()
                if row is None or row['state'] != 'WINDOW_RESERVED' or row['payload'] is None:
                    raise ValueError('reserved task result is unavailable')
                if hashlib.sha256(row['payload']).hexdigest() != row['payload_sha']:
                    raise ValueError('reserved task payload checksum mismatch')
                body = json.loads(row['payload'])
                groups.append([Rollout(**{**item, 'response_ids': tuple(item['response_ids']),
                    'behavior_logprobs': tuple(item['behavior_logprobs'])}) for item in body['rollouts']])
        return {**manifest, 'task_indices': tuple(task_indices),
            'groups': tuple(tuple(group) for group in groups)}

    def mark_dispatch_step_executed(self, window_id, *, update_index):
        """Record optimizer execution before TT save; block until DCP-head commit."""
        self.coordinator()
        if self.schema_version < 3:
            raise ValueError('dispatch step tracking requires journal schema v3')
        with self.transaction():
            window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                (window_id,)).fetchone()
            if (window is None or window['state'] != 'READY_WINDOW'
                    or type(update_index) is not int or update_index != window['update_index']):
                raise ValueError('executed step does not match a ready dispatch window')
            self._dispatch_record_event(window, 'DISPATCH_STEP_EXECUTED_PENDING_DURABILITY', {
                'window_id': window_id, 'update_index': update_index,
                'manifest_sha256': window['manifest_sha'],
            })
            if self.schema_version == 4:
                pending = self.db.execute("SELECT * FROM dcp_transactions WHERE window_id=? AND state='EXECUTING'",
                    (window_id,)).fetchone()
                if pending is None or pending['update_index'] != update_index:
                    raise ValueError('optimizer execution lacks pre-optimizer durable transaction intent')
                self.db.execute("UPDATE dcp_transactions SET state='STEP_EXECUTED_PENDING_DURABLE' WHERE transaction_id=?",
                    (pending['transaction_id'],))
            current = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                (window_id,)).fetchone()
            self.setmeta('dispatch_events_reserved', self.meta('dispatch_events_reserved')-current['event_tickets'])
            self.db.execute("UPDATE dispatch_windows SET state='STEP_EXECUTED_PENDING_DURABLE',event_tickets=0 WHERE window_id=?",
                (window_id,))

    def abort_dispatch_window(self, window_id, *, reason):
        """Abort a prepared window without requeueing or replaying its tasks."""
        self.coordinator()
        if self.schema_version < 3:
            raise ValueError('dispatch window abort requires journal schema v3')
        if type(reason) is not str or not reason or len(reason.encode()) > 160:
            raise ValueError('bounded abort reason required')
        with self.transaction():
            window = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                (window_id,)).fetchone()
            if window is None:
                raise ValueError('unknown dispatch window')
            if window['state'] in ('ABORTED', 'ABORTED_RECOVERY'):
                return False
            if window['state'] not in ('OPEN', 'READY_WINDOW'):
                raise ValueError('executed/pending-durable window cannot be aborted as untrained')
            self._dispatch_record_event(window, 'DISPATCH_WINDOW_ABORTED', {
                'window_id': window_id, 'update_index': window['update_index'], 'reason': reason,
            })
            task_ids = json.loads(window['accepted_tasks'])
            for task_id in task_ids:
                self.db.execute("UPDATE tasks SET state='DISPATCH_ABORTED',payload=NULL,payload_bytes=NULL "
                    "WHERE id=? AND state='WINDOW_RESERVED'", (task_id,))
                self.db.execute("UPDATE dispatch_groups SET disposition='WINDOW_ABORTED' WHERE task_id=?",
                    (task_id,))
            current = self.db.execute('SELECT * FROM dispatch_windows WHERE window_id=?',
                (window_id,)).fetchone()
            self.setmeta('dispatch_events_reserved', self.meta('dispatch_events_reserved')-current['event_tickets'])
            self.db.execute("UPDATE dispatch_windows SET state='ABORTED',reason=?,event_tickets=0 WHERE window_id=?",
                (reason, window_id))
            return True

    def fail_lease(self, lease, reason, *, retryable=True):
        if reason not in ('WORKER_ERROR', 'VERIFIER_INFRA_ERROR', 'GENERATION_CANCELLED') or type(retryable) is not bool:
            raise ValueError('bounded infrastructure failure classification required')
        with self.transaction():
            now = self._monotonic_ns()
            if type(now) is not int or not 0 <= now < 2**62:
                raise ValueError('invalid monotonic lease clock')
            row = self.db.execute('SELECT * FROM tasks WHERE id=?', (lease['task_id'],)).fetchone()
            self.valid_lease(lease, row, now)
            state = 'QUEUED' if retryable and row['attempts'] < self.limits.max_attempts else 'FAILED'
            if self.schema_version >= 2:
                self.db.execute('UPDATE tasks SET state=?,lease=NULL,deadline=NULL,worker_incarnation=NULL,'
                    'worker_sync_epoch=NULL,policy_head_sha=NULL,sampler_contract_sha=NULL,reason=? WHERE id=?',
                    (state, reason, lease['task_id']))
            else:
                self.db.execute('UPDATE tasks SET state=?,lease=NULL,deadline=NULL,reason=? WHERE id=?',
                    (state, reason, lease['task_id']))
            self.event('INFRASTRUCTURE_FAILURE', {'task_id': lease['task_id'], 'reason': reason, 'state': state})
            return state

    def begin_update(self, task_ids):
        self.coordinator()
        if self.schema_version >= 2:
            raise ValueError('sampler journal v2 bridge is delivery-only; zero-variance gate and optimizer integration are not qualified')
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
        if self.schema_version >= 2:
            raise ValueError('sampler journal v2 bridge does not publish optimizer/checkpoint updates')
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
        if self.schema_version >= 2:
            raise ValueError('sampler journal v2 bridge does not resolve optimizer/checkpoint transactions')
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

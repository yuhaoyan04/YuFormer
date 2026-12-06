#!/usr/bin/env python3
"""Index every raw science reference under the existing curation task identity.

Includes dropped/failed teachers. Produces hashes and review fences only; never
changes source decisions, infers answer correctness, or releases a dataset.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'sft/src'), str(ROOT/'sft/scripts')]
from yuformer_sft.question_reservation import normalized_question, task_body
import prepare_science_addon as adapter


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


io = module('canonical_science_index_io', ROOT/'tools/review_posttrain_components.py')
STATUS = 'CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_COMPUTED_NOT_TRAINING_RELEASE'
MAX_ROWS = 2000000


def binding(raw):
    text = raw.get('input');group, expected, reservable = None, None, 0
    if isinstance(text, str) and text.strip() and len(text.encode()) <= adapter.MAX_TEXT_BYTES:
        messages = adapter.canonical_messages([{'role': 'user', 'content': text}])
        group = adapter.stable_hash(adapter.normalized_prompt(messages)[0]['content'])
        reference = raw.get('expected_answer')
        if isinstance(reference, str) and len(reference.encode()) > adapter.MAX_TEXT_BYTES:
            reference = None
        expected, reservable = adapter.stable_hash(adapter.normalized_reference(reference)), 1
    return group, expected, reservable


def canonical(raw, reservable):
    if not reservable:
        return None, 'RAW_PROMPT_UNRESERVABLE_REVIEW'
    record = {'messages': [{'role': 'user', 'content': raw['input']}],
              'metadata': {'source_id': adapter.SOURCE}}
    try:
        body = task_body(record)
    except ValueError:
        return None, 'CANONICAL_TASK_BODY_UNRESERVABLE_REVIEW'
    family = hashlib.sha256(normalized_question(body).encode()).hexdigest()
    reference = raw.get('expected_answer')
    if isinstance(reference, str) and len(reference.encode()) > adapter.MAX_TEXT_BYTES:
        reference = None
    kind, _ = adapter.normalized_reference(reference)
    return family, 'UNRESOLVED_REFERENCE_REVIEW' if kind == 'UNRESOLVED' else 'INDEXED_REFERENCE_NOT_CORRECTNESS'


def projected_rows(path):
    import pyarrow.parquet as pq
    before = io.stamp(path)
    kwargs = dict(pre_buffer=False, memory_map=False, buffer_size=1 << 20)
    with pq.ParquetFile(path, **kwargs) as reader:
        sizes = [reader.metadata.row_group(i).num_rows for i in range(reader.num_row_groups)]
        total = reader.metadata.num_rows
        if set(reader.schema_arrow.names) != {'input', 'output', 'expected_answer'} or sum(sizes) != total:
            raise ValueError('raw science Parquet columns/footer differ')
    emitted = 0
    for group, expected in enumerate(sizes):
        consumed = 0
        with pq.ParquetFile(path, **kwargs) as reader:
            if reader.metadata.num_rows != total or reader.metadata.row_group(group).num_rows != expected:
                raise ValueError('raw science footer changed')
            for batch in reader.iter_batches(batch_size=4, row_groups=[group],
                    columns=['input', 'expected_answer'], use_threads=False):
                for raw in batch.to_pylist():
                    consumed += 1;emitted += 1
                    yield raw
                del batch
        if consumed != expected:
            raise ValueError('projected raw row-group coverage differs')
    if emitted != total or io.stamp(path) != before:
        raise ValueError('projected raw coverage/stat changed')


def disjoint(paths):
    for path in paths:
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError('symlink input/output is not allowed')
    for i, left in enumerate(paths):
        for right in paths[i+1:]:
            if left.resolve().is_relative_to(right.resolve()) or right.resolve().is_relative_to(left.resolve()):
                raise ValueError('input/output directories must be disjoint')


def closed_source(source, acquisition):
    marker = source/'preparation_status.json';lock_path = acquisition/'source_assets.lock.json'
    before = {p: io.stamp(p) for p in (marker, lock_path)}
    status = json.loads(marker.read_text());lock = json.loads(lock_path.read_text())
    if (status.get('status') != 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE'
            or status.get('phase') != 'complete' or not status['database'].get('writer_closed')
            or status['source_lock_sha256'] != io.sha(lock_path)):
        raise ValueError('closed source/asset-lock binding required')
    assets = [a for a in lock['assets'] if a['kind'] == 'data']
    if len(assets) != 1:
        raise ValueError('exactly one qualified raw science asset required')
    asset = assets[0];adapter.validate_asset({**asset, 'actual_sha256': asset['sha256']})
    raw = io.safe_file(acquisition, f"raw/{asset['source_id']}/{asset['revision']}/{asset['file']}")
    database = io.safe_file(source, status['database']['file'])
    before.update({p: io.stamp(p) for p in (raw, database)})
    if any(Path(str(database)+suffix).exists() for suffix in ('-wal', '-shm', '-journal')):
        raise ValueError('source database has a writer sidecar')
    if (raw.stat().st_size != asset['bytes'] or io.sha(raw) != asset['sha256']
            or io.sha(database) != status['database']['sha256']):
        raise ValueError('raw asset/source database SHA mismatch')
    n = io.integer(status['expected_parquet_rows'])
    reconciliation = status['variant_reconciliation']
    if (n != adapter.EXPECTED_ROWS or n > MAX_ROWS or status['counts']['source_rows'] != n
            or reconciliation['retained_reference_rows'] != n):
        raise ValueError('complete raw reference count binding differs')
    if any(io.stamp(p) != stamp for p, stamp in before.items()):
        raise ValueError('source input changed during initial verification')
    return status, raw, database, marker, lock_path


def new_index(scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    filesystem = subprocess.check_output(['stat', '-f', '-c', '%T', str(scratch)], text=True).strip()
    if filesystem in {'nfs', 'nfs4', 'cifs', 'smb2'}:
        raise ValueError('canonical reference scratch requires a local filesystem')
    path = scratch/'canonical_references.sqlite'
    db = sqlite3.connect(path)
    db.executescript('''PRAGMA journal_mode=DELETE;PRAGMA synchronous=FULL;
        PRAGMA cache_size=-32768;PRAGMA temp_store=FILE;
        CREATE TABLE raw(source_row INTEGER PRIMARY KEY,sample_id TEXT UNIQUE,
            strict_group TEXT,expected_sha TEXT,reservable INTEGER,family TEXT,state TEXT);
        CREATE INDEX raw_strict_expected ON raw(strict_group,expected_sha);
        CREATE INDEX raw_family_expected ON raw(family,expected_sha);
        CREATE TABLE policy(key TEXT PRIMARY KEY,value TEXT);''')
    return db, path


def populate(db, upstream, rows, expected_rows, progress=None):
    counts = Counter(raw_rows=0, raw_unreservable_rows=0, canonical_unreservable_rows=0,
                     unresolved_reference_rows=0)
    contracts = iter(upstream.execute('SELECT source_row,group_id,expected_sha,reservable '
                                      'FROM source_reference_contracts ORDER BY source_row'))
    for row, raw in enumerate(rows):
        if row >= expected_rows or row >= MAX_ROWS:
            raise ValueError('projected raw row count exceeded bound')
        strict, expected, reservable = binding(raw)
        if next(contracts, None) != (row, strict, expected, reservable):
            raise ValueError('raw reference differs from closed source row contract')
        family, state = canonical(raw, reservable)
        sample = adapter.stable_hash([adapter.REPO, adapter.REVISION, adapter.FILE, row])
        db.execute('INSERT INTO raw VALUES(?,?,?,?,?,?,?)',
                   (row, sample, strict, expected, reservable, family, state))
        counts['raw_rows'] += 1
        counts['raw_unreservable_rows'] += int(not reservable)
        counts['canonical_unreservable_rows'] += int(family is None)
        counts['unresolved_reference_rows'] += int(state == 'UNRESOLVED_REFERENCE_REVIEW')
        if counts['raw_rows'] % 10000 == 0:
            db.commit();io.rss_guard()
            if progress:progress(dict(counts))
    if counts['raw_rows'] != expected_rows or next(contracts, None) is not None:
        raise ValueError('raw reference ledger/Parquet coverage differs')
    db.executescript('''CREATE TABLE strict_conflicts AS SELECT strict_group AS family FROM raw
        WHERE reservable=1 GROUP BY strict_group HAVING count(DISTINCT expected_sha)>1;
        CREATE UNIQUE INDEX strict_conflict_family ON strict_conflicts(family);
        CREATE TABLE canonical_conflicts AS SELECT family FROM raw WHERE family IS NOT NULL
            GROUP BY family HAVING count(DISTINCT expected_sha)>1;
        CREATE UNIQUE INDEX canonical_conflict_family ON canonical_conflicts(family);
        CREATE TABLE canonical_holds AS SELECT family,'CANONICAL_REFERENCE_DISAGREEMENT_REVIEW' AS reason
            FROM canonical_conflicts UNION SELECT DISTINCT family,'UNRESOLVED_REFERENCE_REVIEW' FROM raw
            WHERE family IS NOT NULL AND state='UNRESOLVED_REFERENCE_REVIEW';
        CREATE UNIQUE INDEX canonical_hold_reason ON canonical_holds(family,reason);''')
    original = iter(upstream.execute('SELECT group_id FROM source_expected_conflicts ORDER BY group_id'))
    for group in db.execute('SELECT family FROM strict_conflicts ORDER BY family'):
        if next(original, None) != group:
            raise ValueError('strict conflict families differ from closed source reconciliation')
    if next(original, None) is not None:
        raise ValueError('strict conflict families are missing')
    for key, query in {
        'strict_conflict_families': 'SELECT count(*) FROM strict_conflicts',
        'canonical_families': 'SELECT count(DISTINCT family) FROM raw',
        'canonical_conflict_families': 'SELECT count(*) FROM canonical_conflicts',
        'canonical_conflict_raw_rows': 'SELECT count(*) FROM raw JOIN canonical_conflicts USING(family)',
        'canonical_alias_families': 'SELECT count(*) FROM (SELECT family FROM raw WHERE family IS NOT NULL GROUP BY family HAVING count(DISTINCT strict_group)>1)',
        'canonical_held_families': 'SELECT count(DISTINCT family) FROM canonical_holds',
    }.items():
        counts[key] = db.execute(query).fetchone()[0]
    db.commit()
    return dict(counts)


def build(source, acquisition, out, scratch, admission=None):
    source, acquisition, out, scratch = [Path(p).absolute() for p in (source, acquisition, out, scratch)]
    disjoint([source, acquisition, out, scratch])
    if out.exists() or scratch.exists():
        raise ValueError('immutable new output/scratch attempt required')
    out.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat();db = upstream = None
    state = {'status': 'BUILDING_CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_NOT_RELEASED',
             'started_at': started, 'counts': {}, 'final_data_release_issued': False}

    def publish():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        io.atomic(out/'reference_index_status.json', state)

    try:
        state['phase'] = 'verify_closed_source_and_raw_asset';publish()
        status, raw, database, marker, lock = closed_source(source, acquisition)
        paths = [marker, lock, Path(__file__).resolve(), ROOT/'tools/review_posttrain_components.py',
                 *sorted((ROOT/'sft/src').rglob('*.py')),
                 *sorted((ROOT/'sft/scripts').glob('*.py')),
                 ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json']
        pins = {str(p): io.sha(p) for p in paths}
        stamps = {p: io.stamp(p) for p in [raw, database, *paths]}
        upstream = sqlite3.connect(database.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
        upstream.execute('PRAGMA cache_size=-32768')
        variants = upstream.execute('SELECT count(*) FROM source_variants').fetchone()[0]
        failures = upstream.execute('SELECT count(*) FROM source_failures').fetchone()[0]
        if variants+failures != adapter.EXPECTED_ROWS or variants != status['variant_reconciliation']['retained_variant_rows']:
            raise ValueError('all raw variant/failure rows must reconcile')
        db, path = new_index(scratch)
        state['phase'] = 'project_all_raw_references';publish();last = time.monotonic()

        def progress(counts):
            nonlocal last
            state['counts'] = counts
            if any(io.stamp(p) != before for p, before in stamps.items()):
                raise ValueError('source/input changed during raw reference indexing')
            io.rss_guard()
            if time.monotonic()-last >= 60:
                publish();last = time.monotonic()

        counts = populate(db, upstream, projected_rows(raw), adapter.EXPECTED_ROWS, progress)
        reconciliation = status['variant_reconciliation']
        if (counts['strict_conflict_families'] != reconciliation['expected_conflict_prompt_groups']
                or counts['raw_unreservable_rows'] != reconciliation['unreservable_reference_rows']):
            raise ValueError('original source reconciliation differs')
        state.update(phase='verify_final_hashes_and_close', counts=counts);publish()
        if (io.sha(raw) != adapter.ASSET_SHA or io.sha(database) != status['database']['sha256']
                or any(io.sha(Path(p)) != h for p, h in pins.items())
                or any(io.stamp(p) != before for p, before in stamps.items())):
            raise ValueError('source/input byte identity changed')
        db.executemany('INSERT INTO policy VALUES(?,?)', [
            ('status', STATUS), ('source_status_sha256', pins[str(marker)]),
            ('normalization', 'sha256(normalized_question(task_body(record)).encode()); existing curation identity'),
            ('scope', 'Reference disagreement and unresolved reference are review-only, not scientific truth. '
             'Ordinary teacher quality does not hold another teacher. Includes dropped/failed raw rows.')])
        db.commit();db.close();db = None
        if any(Path(str(path)+s).exists() for s in ('-wal', '-shm', '-journal')):
            raise ValueError('canonical reference writer did not close cleanly')
        io.rss_guard()
        state.update(status=STATUS, phase='complete', source_and_input_pins=pins,
            source_database_sha256=status['database']['sha256'], raw_asset_sha256=adapter.ASSET_SHA,
            memory_admission=admission, database={'path': str(path), 'bytes': path.stat().st_size,
                'sha256': io.sha(path), 'writer_closed': True},
            sqlite_version=sqlite3.sqlite_version,
            pyarrow_version=__import__('pyarrow').__version__,
            remaining_gates=['consume complete benchmark overlays and canonical family holds in new curation',
                'component, RL reservation and held-out fences; independent all15 selected-data audit',
                'supervision token mixture/curriculum/reencoding/packing; actual GPU training gates'],
            scope='Hashes only. All raw references including dropped teachers, no teacher text projection. '
                'Case/Unicode/LaTeX aliasing is a conservative review policy, not semantic or scientific truth. '
                'No source rewrite, teacher promotion, automatic complement admission or training release.')
        publish();return state
    except BaseException as exc:
        state.update(status='FAIL_CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_NO_RELEASE',
                     error_type=type(exc).__name__, error=str(exc));publish();raise
    finally:
        if db is not None:db.close()
        if upstream is not None:upstream.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'acquisition', 'out', 'scratch'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('raw canonical reference index requires CUDA hidden')
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    policy = module('canonical_science_memory', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    memory = policy.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not memory['admitted']:
        raise RuntimeError('original raw16/effective32GiB guard refused canonical reference index')
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt('index SIGTERM')))
    result = build(args.source, args.acquisition, args.out, args.scratch, memory)
    print(json.dumps({'status': result['status'], 'counts': result['counts']}), flush=True)

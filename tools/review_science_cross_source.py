#!/usr/bin/env python3
"""Review cross-source science reference/teacher matches; never edit or release.

Only consumes a COMPLETE, closed source database and a frozen independently
audited curated pool. SQLite writes are confined to a new local scratch index.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import signal
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'sft/src')]
from yuformer_sft.governance import canonical_messages, normalized_prompt, stable_hash
from yuformer_sft.question_reservation import task_body

spec = importlib.util.spec_from_file_location('science_review_io', ROOT/'tools/review_posttrain_components.py')
io = importlib.util.module_from_spec(spec);spec.loader.exec_module(io)
MAX_ROWS = 4000000
SOURCE_STATUS = 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE'


def prompt_key(text):
    return stable_hash(normalized_prompt([{'role': 'user', 'content': text}])[0]['content'])


def matching_keys(record):
    """Whole normalized prompts and exact teacher pairs; no semantic assertion.

    System-only changes do not bypass a held teacher. Scan all user/assistant
    pairs, preserving assistant reasoning/final text. Known source wrappers may
    add a task-body alias; arbitrary wrapper stripping is never guessed.
    """
    messages = canonical_messages(record['messages'])
    families, teachers, current = set(), set(), None
    for message in messages:
        if message['role'] == 'user':
            current = prompt_key(message['content']);families.add(current)
        elif message['role'] == 'assistant' and current is not None:
            teachers.add(stable_hash([current, message]));current = None
        elif message['role'] == 'tool':
            current = None
    try:
        body = task_body(record)
    except (ValueError, KeyError, StopIteration):
        body = None
    if body:
        key = prompt_key(body);families.add(key)
        first = next((m for m in messages if m['role'] == 'assistant'), None)
        if first is not None:
            teachers.add(stable_hash([key, first]))
    return families, teachers


def local_index(path):
    if path.exists() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('new nonsymlink local scratch index required')
    path.parent.mkdir(parents=True, exist_ok=True)
    filesystem = subprocess.check_output(['stat', '-f', '-c', '%T', str(path.parent)], text=True).strip()
    if filesystem in {'nfs', 'nfs4', 'cifs', 'smb2'}:
        raise ValueError('reference review scratch must be on a local filesystem')
    db = sqlite3.connect(path)
    db.executescript('''PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL;
        PRAGMA cache_size=-32768; PRAGMA temp_store=FILE;
        CREATE TABLE refs(family TEXT,expected TEXT,PRIMARY KEY(family,expected));
        CREATE TABLE teachers(id TEXT PRIMARY KEY);
        CREATE TABLE seen(id TEXT PRIMARY KEY);''')
    return db


def review(source, corpus, audit_path, out, scratch):
    source, corpus, audit_path, out, scratch = map(Path, (source, corpus, audit_path, out, scratch))
    if out.exists() or scratch.exists():
        raise ValueError('immutable new review output and scratch required')
    for target in (out, scratch):
        for origin in (source, corpus):
            if target.resolve().is_relative_to(origin.resolve()) or origin.resolve().is_relative_to(target.resolve()):
                raise ValueError('review output/scratch must be disjoint from inputs')
    if out.resolve().is_relative_to(scratch.resolve()) or scratch.resolve().is_relative_to(out.resolve()):
        raise ValueError('review publication and local scratch must be disjoint')
    marker = source/'preparation_status.json';parent_path = corpus/'curation_status.json'
    pins = {str(p): io.sha(p) for p in [marker, parent_path, audit_path, Path(__file__).resolve(),
        ROOT/'tools/review_posttrain_components.py', *sorted((ROOT/'sft/src').rglob('*.py'))]}
    status = json.loads(marker.read_text());parent = json.loads(parent_path.read_text());audit = json.loads(audit_path.read_text())
    if status['status'] != SOURCE_STATUS or status.get('phase') != 'complete':
        raise ValueError('science source is incomplete; never inspect its live database')
    if (parent['status'] != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'
            or audit['status'] != 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
            or audit['curation_status_sha256'] != pins[str(parent_path)]
            or parent['tokenizer_sha256'] != audit['tokenizer_sha256']
            or status['tokenizer_sha256'] != parent['tokenizer_sha256']):
        raise ValueError('source/curation/independent audit/tokenizer binding mismatch')
    contract = status['database'];database = io.safe_file(source, contract['file'])
    if (not contract['writer_closed'] or any(Path(str(database)+suffix).exists() for suffix in ('-wal', '-shm', '-journal'))
            or io.sha(database) != contract['sha256']):
        raise ValueError('closed science database identity or sidecar mismatch')
    original = io.stamp(database)
    db = local_index(scratch/'review_index.sqlite')
    # immutable is safe only after closed-writer marker, sidecar and SHA checks.
    upstream = sqlite3.connect(database.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
    out.mkdir(parents=True)
    counts = Counter(source_reference_rows=0, source_unreservable_rows=0,
        source_review_teachers=0, source_conflict_families=0, rows_scanned=0, review_rows=0)
    cohort = Counter();started = datetime.now(timezone.utc).isoformat();state = None
    phase, last_publish = 'source_references', 0.

    def progress():
        nonlocal last_publish
        io.atomic(out/'review_status.json', {'status': 'BUILDING_SCIENCE_CROSS_SOURCE_REVIEW_NOT_RELEASED',
            'started_at': started, 'updated_at': datetime.now(timezone.utc).isoformat(),
            'phase': phase, 'counts': dict(counts), 'final_data_release_issued': False})
        last_publish = time.monotonic()

    def unchanged():
        if any(io.sha(Path(p)) != h for p, h in pins.items()) or io.stamp(database) != original:
            raise ValueError('review source/input changed during execution')
        io.rss_guard()
        if time.monotonic()-last_publish >= 300:progress()

    try:
        progress()
        for source_row, family, expected, reservable in upstream.execute(
                'SELECT source_row,group_id,expected_sha,reservable FROM source_reference_contracts ORDER BY source_row'):
            if type(source_row) is not int or source_row != counts['source_reference_rows']:
                raise ValueError('raw source row ledger is not complete and contiguous')
            if reservable not in (0, 1):raise ValueError('invalid reference reservation state')
            counts['source_reference_rows'] += 1
            if counts['source_reference_rows'] > MAX_ROWS:raise MemoryError('source row budget exceeded')
            if reservable:
                db.execute('INSERT OR IGNORE INTO refs VALUES(?,?)', (io.identity(family), io.identity(expected)))
            else:
                if family is not None or expected is not None:raise ValueError('ambiguous unreservable reference')
                counts['source_unreservable_rows'] += 1
            if counts['source_reference_rows'] % 10000 == 0:db.commit();unchanged()
        reconciliation = status['variant_reconciliation']
        raw_count = counts['source_reference_rows']
        variants = upstream.execute('SELECT count(*) FROM source_variants').fetchone()[0]
        failures = upstream.execute('SELECT count(*) FROM source_failures').fetchone()[0]
        if (raw_count != status['counts']['source_rows'] or raw_count != status['expected_parquet_rows']
                or raw_count != reconciliation['retained_reference_rows']
                or counts['source_unreservable_rows'] != reconciliation['unreservable_reference_rows']
                or variants != reconciliation['retained_variant_rows'] or variants+failures != raw_count):
            raise ValueError('raw reference/variant/failure accounting differs')
        db.executescript('CREATE TABLE conflicts AS SELECT family FROM refs GROUP BY family HAVING count(*)>1;'
                         'CREATE UNIQUE INDEX conflict_family ON conflicts(family);')
        expected_conflicts = upstream.execute('SELECT group_id FROM source_expected_conflicts ORDER BY group_id')
        actual_conflicts = db.execute('SELECT family FROM conflicts ORDER BY family')
        for row in expected_conflicts:
            if next(actual_conflicts, None) != row:raise ValueError('source conflict family table differs from all raw references')
            counts['source_conflict_families'] += 1
        if next(actual_conflicts, None) is not None or counts['source_conflict_families'] != reconciliation['expected_conflict_prompt_groups']:
            raise ValueError('source conflict family count differs')
        phase = 'source_retained_decisions';progress()
        retained = 0
        for group, decision in upstream.execute('SELECT group_id,decision FROM records'):
            retained += 1
            if decision not in {'candidate', 'review'}:raise ValueError('unexpected retained source decision')
            io.identity(group)
            if (decision == 'candidate' and counts['source_conflict_families']
                    and db.execute('SELECT 1 FROM conflicts WHERE family=?', (group,)).fetchone()):
                raise ValueError('source candidate belongs to an unresolved reference conflict family')
            if retained > MAX_ROWS:raise MemoryError('source unique record budget exceeded')
            if retained % 10000 == 0:db.commit();unchanged()
        if retained != reconciliation['unique_records'] or retained != status['full_output_schema_audited_rows']:
            raise ValueError('source retained/output count differs')
        # Only materialize held payloads, not every long candidate teacher.
        phase = 'source_held_teachers';progress()
        for group, payload in upstream.execute("SELECT group_id,record FROM records WHERE decision='review'"):
            if len(payload.encode()) > io.MAX_LINE:raise MemoryError('source record exceeds8MiB')
            record = json.loads(payload)
            if record['metadata']['quality']['decision'] != 'review':raise ValueError('source decision/payload mismatch')
            families, teachers = matching_keys(record)
            if group not in families:raise ValueError('source held teacher prompt/family mismatch')
            for key in teachers:db.execute('INSERT OR IGNORE INTO teachers VALUES(?)', (key,))
            counts['source_review_teachers'] += 1
            if counts['source_review_teachers'] % 10000 == 0:db.commit();unchanged()
        db.commit()
        phase = 'curated_pool';progress()
        target = out/'members.review-only.jsonl'
        with target.open('x') as handle:
            for relative, entry in sorted(parent['outputs'].items()):
                path = io.safe_file(corpus, relative);parts = Path(relative).parts
                if len(parts) != 5 or parts[0] not in ('sft', 'rl') or parts[2] not in ('train', 'validation', 'test'):
                    raise ValueError('invalid curated shard cohort')
                branch, stage, split, source_id = parts[:4]
                for record in io.records(path, entry, MAX_ROWS):
                    value = io.identity(record['sample_id']);meta = record['metadata']
                    if (record['schema_version'] != 'yuformer-posttrain-v2' or record['split'] != split
                            or meta['source_id'] != source_id or meta['selected_curriculum'] != stage
                            or meta['quality']['decision'] != 'candidate' or (meta['use'].startswith('rl_')) != (branch == 'rl')):
                        raise ValueError('selected record/cohort mismatch')
                    db.execute('INSERT INTO seen VALUES(?)', (value,))
                    families, teachers = matching_keys(record)
                    reasons = []
                    if any(db.execute('SELECT 1 FROM conflicts WHERE family=?', (key,)).fetchone() for key in families):
                        reasons.append('SCIENCE_RAW_REFERENCE_FAMILY_CONFLICT_REVIEW')
                    if any(db.execute('SELECT 1 FROM teachers WHERE id=?', (key,)).fetchone() for key in teachers):
                        reasons.append('SCIENCE_RETAINED_NONCANDIDATE_TEACHER_PAIR_REVIEW')
                    counts['rows_scanned'] += 1;cohort[f'{branch}.{split}'] += 1
                    if counts['rows_scanned'] > MAX_ROWS:raise MemoryError('curated pool row budget exceeded')
                    if reasons:
                        handle.write(json.dumps({'sample_id': value, 'branch': branch, 'stage': stage,
                            'split': split, 'source_id': source_id, 'reasons': reasons,
                            'decision': 'REVIEW_ONLY_NO_AUTOMATIC_DROP_OR_RELEASE'}, sort_keys=True)+'\n')
                        counts['review_rows'] += 1
                        for reason in reasons:counts[reason] += 1
                    if counts['rows_scanned'] % 10000 == 0:db.commit();unchanged()
            handle.flush();os.fsync(handle.fileno())
        for branch in ('sft', 'rl'):
            for split in ('train', 'validation', 'test'):
                if (cohort[f'{branch}.{split}'] != parent['counts'].get(f'selected_{branch}_{split}', 0)
                        or cohort[f'{branch}.{split}'] != audit['counts'].get(f'{branch}.{split}', 0)):
                    raise ValueError('whole pool branch/split accounting differs')
        if counts['rows_scanned'] != audit['counts']['rows']:
            raise ValueError('whole pool audited row total differs')
        unchanged()
        if io.sha(database) != contract['sha256']:raise ValueError('science database changed')
        db.commit()
        state = {'status': 'SCIENCE_CROSS_SOURCE_REVIEW_COMPUTED_NOT_TRAINING_RELEASE',
            'started_at': started, 'updated_at': datetime.now(timezone.utc).isoformat(), 'counts': dict(counts),
            'cohort_rows': dict(cohort), 'source_and_input_pins': pins, 'source_database_sha256': contract['sha256'],
            'final_data_release_issued': False,
            'outputs': {target.name: {'rows': counts['review_rows'], 'bytes': target.stat().st_size, 'sha256': io.sha(target)}},
            'scope': 'Review overlay only: raw reference family conflicts (including failed teachers) and exact retained '
                'noncandidate teacher pairs across sources/system messages/known wrappers. NFKC/whitespace matches '
                'are review evidence, not semantic equivalence. Unreservable source prompts, missing reasoning, arbitrary '
                'wrappers, paraphrases and scientific correctness remain unresolved. No source edits, promotion, split move, '
                'complement release, training release or GPU use.'}
        io.atomic(out/'review_status.json', state)
        return state
    except BaseException as exc:
        io.atomic(out/'review_status.json', {'status': 'FAIL_SCIENCE_CROSS_SOURCE_REVIEW_NO_RELEASE',
            'updated_at': datetime.now(timezone.utc).isoformat(), 'error_type': type(exc).__name__, 'counts': dict(counts)})
        raise
    finally:
        upstream.close();db.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'corpus', 'audit', 'out', 'scratch'):parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':raise ValueError('review requires CUDA hidden')
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    p = ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
    spec = importlib.util.spec_from_file_location('science_review_memory', p)
    policy = importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
    memory = policy.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not memory['admitted']:raise RuntimeError('original raw16/effective32GiB guard refused science review')
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt('review SIGTERM')))
    state = review(args.source, args.corpus, args.audit, args.out, args.scratch)
    print(json.dumps({'status': state['status'], 'counts': state['counts'], 'memory_admission': memory}), flush=True)

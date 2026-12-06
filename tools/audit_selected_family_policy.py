#!/usr/bin/env python3
"""Independently bind selected payloads, all-input split fences and family holds.

Requires an actual completed curation controller and a fresh full contract
audit. Never inspects a live selection database or calls the selector's policy
application method. Semantic quality and benchmark scanning remain separate.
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
sys.path[:0] = [str(ROOT/'sft/src')]
from yuformer_sft.governance import stable_hash, canonical_messages
from yuformer_sft.question_reservation import normalized_question, task_body
from yuformer_sft.reward_sources import raw_task_reference_map


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


io = module('selected_family_audit_io', ROOT/'tools/review_posttrain_components.py')
STATUS = 'PASS_SELECTED_PAYLOAD_IDENTITY_ALL_INPUT_SPLIT_AND_FAMILY_HOLD_AUDIT_NOT_RELEASE'
MAX_INPUTS = 8000000
IMMUTABLE_ROOT_FIELDS = ('source', 'source_revision', 'license')
IMMUTABLE_META_FIELDS = ('source_id', 'source_file', 'source_row', 'source_asset_sha256', 'upstream_split',
    'prompt_group_id', 'raw_record_sha256', 'prepared_source_directory', 'language', 'use',
    'upstream_metadata', 'global_governance', 'reward_contract', 'reward_source_variants')


def attribution_hash(record):
    meta = record['metadata']
    return stable_hash({'root': [(key, key in record, record.get(key)) for key in IMMUTABLE_ROOT_FIELDS],
        'metadata': [(key, key in meta, meta.get(key)) for key in IMMUTABLE_META_FIELDS]})


def input_message_hash(record):
    if record['metadata']['use'].startswith('rl_'):return stable_hash(record['messages'])
    try:
        return stable_hash(canonical_messages(record['messages']))
    except (ValueError, TypeError):
        # Invalid legacy teachers still contribute prompt/split evidence, but
        # have no approved rendered payload that could enter selected output.
        return None


def canonical(record, raw_references):
    body = raw_references.get(record['sample_id'])
    try:
        if body is None:body = task_body(record)
    except (ValueError, StopIteration):
        return None
    return hashlib.sha256(normalized_question(body).encode()).hexdigest()


def local_index(path):
    if path.exists() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('new nonsymlink local audit scratch required')
    path.parent.mkdir(parents=True, exist_ok=True)
    filesystem = subprocess.check_output(['stat', '-f', '-c', '%T', str(path.parent)], text=True).strip()
    if filesystem in ('nfs', 'nfs4', 'cifs', 'smb2'):raise ValueError('audit SQLite scratch must be local')
    db = sqlite3.connect(path)
    db.executescript('''PRAGMA journal_mode=DELETE;PRAGMA synchronous=FULL;
        PRAGMA cache_size=-32768;PRAGMA temp_store=FILE;
        CREATE TABLE expected(family TEXT PRIMARY KEY,split INTEGER);
        CREATE TABLE payloads(sample_id TEXT,source_sha TEXT,family TEXT,branch TEXT,messages_sha TEXT,attribution_sha TEXT,
            PRIMARY KEY(sample_id,source_sha));
        CREATE TABLE selected(sample_id TEXT PRIMARY KEY,family TEXT,split INTEGER,branch TEXT);''')
    return db


def add_split(db, family, split):
    io.identity(family)
    if type(split) is not int or split not in (0, 1, 2):raise ValueError('invalid input split')
    db.execute('INSERT INTO expected VALUES(?,?) ON CONFLICT(family) DO UPDATE SET split=max(split,excluded.split)', (family, split))


def seed_raw_splits(db, raw, expected_rows):
    if type(expected_rows) is not int or not 0 < expected_rows <= 2000000:
        raise ValueError('raw reference row bound invalid')
    counts = Counter(raw_reference_rows=0, raw_unreservable_rows=0)
    for row, strict, family in raw.execute('SELECT source_row,strict_group,family FROM raw ORDER BY source_row'):
        if row != counts['raw_reference_rows']:raise ValueError('raw reference fence is not contiguous')
        counts['raw_reference_rows'] += 1
        if family is None:counts['raw_unreservable_rows'] += 1
        else:
            io.identity(strict);bucket = int(strict[:12], 16) % 1000
            add_split(db, family, 1 if bucket < 5 else 2 if bucket < 10 else 0)
        if counts['raw_reference_rows'] > expected_rows:raise ValueError('raw reference count exceeds bound')
        if counts['raw_reference_rows'] % 10000 == 0:db.commit();io.rss_guard()
    if counts['raw_reference_rows'] != expected_rows:raise ValueError('raw reference fence is incomplete')
    db.commit();return dict(counts)


def index_input(db, record, raw_references, *, prepared_directory=None):
    io.identity(record['sample_id'])
    if prepared_directory is not None:record['metadata']['prepared_source_directory'] = prepared_directory
    family = canonical(record, raw_references)
    branch = 'rl' if record['metadata']['use'].startswith('rl_') else 'sft'
    binding = (record['sample_id'], stable_hash(record), family, branch, input_message_hash(record), attribution_hash(record))
    previous = db.execute('SELECT family,branch,messages_sha,attribution_sha FROM payloads WHERE sample_id=? AND source_sha=?', binding[:2]).fetchone()
    if previous is not None and previous != binding[2:]:raise ValueError('input payload identity has inconsistent task binding')
    db.execute('INSERT OR IGNORE INTO payloads VALUES(?,?,?,?,?,?)', binding)
    if family is not None:
        if record['split'] not in ('train', 'validation', 'test'):raise ValueError('invalid input record split')
        add_split(db, family, ('train', 'validation', 'test').index(record['split']))
    return family is None


def check_selected(db, holds, record, raw_references, ledger_sha):
    meta = record['metadata'];family = canonical(record, raw_references)
    if family is None or meta['curation']['canonical_question_sha256'] != family:
        raise ValueError('selected canonical identity does not reproduce from task text/reference')
    io.identity(family);identifier = io.identity(record['sample_id'])
    branch = 'rl' if meta['use'].startswith('rl_') else 'sft'
    if record['split'] not in ('train', 'validation', 'test'):raise ValueError('invalid selected split')
    split = ('train', 'validation', 'test').index(record['split'])
    bound = db.execute('SELECT family,branch,messages_sha,attribution_sha FROM payloads WHERE sample_id=? AND source_sha=?',
        (identifier, io.identity(meta['curation']['source_record_sha256']))).fetchone()
    if bound is None or bound[:2] != (family, branch):raise ValueError('selected source record hash/task/branch lacks exact input payload binding')
    if bound[2] is None or bound[2] != stable_hash(record['messages']):
        raise ValueError('selected messages differ from the approved canonical source payload')
    if bound[3] != attribution_hash(record):raise ValueError('selected immutable source attribution differs from input')
    if meta['curation'].get('license_cohort') != record.get('license'):
        raise ValueError('selected license cohort differs from bound attribution')
    expected = db.execute('SELECT split FROM expected WHERE family=?', (family,)).fetchone()
    if expected is None or split < expected[0]:raise ValueError('selected split bypasses an all-input/raw reference heldout fence')
    if holds.execute('SELECT 1 FROM holds WHERE family=? LIMIT 1', (family,)).fetchone():
        raise ValueError('held family entered selected output')
    policy = meta['curation'].get('family_review_policy')
    if (not policy or policy['ledger_status_sha256'] != ledger_sha
            or policy['status'] != 'NO_HOLD_UNDER_BOUND_POLICY_NOT_RELEASE' or policy['reason_codes'] != []):
        raise ValueError('selected policy provenance is missing or inconsistent')
    if record['schema_version'] != 'yuformer-posttrain-v2' or meta['quality']['decision'] != 'candidate':
        raise ValueError('noncandidate or wrong schema version entered selected output')
    db.execute('INSERT INTO selected VALUES(?,?,?,?)', (identifier, family, split, branch))
    return branch, record['split']


def readonly_database(path, expected_sha, pins):
    if (any(p.is_symlink() for p in (path, *path.parents))
            or any(Path(str(path)+suffix).exists() for suffix in ('-wal', '-shm', '-journal'))
            or io.sha(path) != expected_sha):raise ValueError('closed read-only input database binding failed')
    pins[str(path)] = expected_sha
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
    db.execute('PRAGMA cache_size=-32768');return db


def audit(corpus, contract_path, config_path, out, scratch, *, root=ROOT, admission=None):
    corpus, contract_path, config_path, out, scratch, root = [Path(p).absolute() for p in
        (corpus, contract_path, config_path, out, scratch, root)]
    if out.exists() or scratch.exists():raise ValueError('immutable new audit output/scratch required')
    preview = json.loads(config_path.read_text())
    origins = [root/preview[k] for k in ('global_pool', 'reservation_roster', 'family_review_ledger', 'canonical_science_references')]
    origins += [root/p for p in preview['science_sources']+preview['code_reward_sources']]
    for target in (out, scratch):
        if any(p.is_symlink() for p in (target, *target.parents)):raise ValueError('audit path symlink')
        if target.resolve().is_relative_to(corpus.resolve()) or corpus.resolve().is_relative_to(target.resolve()):
            raise ValueError('audit output/input overlap')
        for origin in origins:
            if target.resolve().is_relative_to(origin.resolve()) or origin.resolve().is_relative_to(target.resolve()):
                raise ValueError('audit output overlaps an immutable source')
    if out.resolve().is_relative_to(scratch.resolve()) or scratch.resolve().is_relative_to(out.resolve()):
        raise ValueError('audit output/scratch overlap')
    out.mkdir(parents=True);db = holds = raw = None
    state = {'status': 'AUDITING_SELECTED_FAMILY_AND_ALL_INPUT_SPLITS_NOT_RELEASED', 'started_at': datetime.now(timezone.utc).isoformat(),
             'counts': {}, 'final_data_release_issued': False}

    def publish():
        state['updated_at'] = datetime.now(timezone.utc).isoformat();io.atomic(out/'family_audit_status.json', state)

    try:
        state['phase'] = 'verify_actual_parent_and_contract_terminal';publish()
        marker = corpus/'curation_status.json';selection = json.loads(marker.read_text())
        controller_path = corpus.with_suffix('.controller.json');owner = json.loads(controller_path.read_text())
        contract = json.loads(contract_path.read_text());config = json.loads(config_path.read_text())
        if (selection['status'] != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'
                or owner['status'] != 'PASS_FULL_FAMILY_CURATION_CANDIDATE_NOT_TRAINING_RELEASE'
                or owner['result_sha256'] != io.sha(marker)
                or contract['status'] != 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
                or contract['curation_status_sha256'] != io.sha(marker)
                or contract['tokenizer_sha256'] != selection['tokenizer_sha256']
                or contract['schema_sha256'] != io.sha(ROOT/'sft/schemas/posttrain_curated.schema.json')
                or contract['reservation_roster_status_sha256'] != selection['reservation_roster_status_sha256']
                or io.sha(root/config['tokenizer']) != selection['tokenizer_sha256']
                or selection['config_sha256'] != io.sha(config_path)):
            raise ValueError('actual complete curation and fresh contract audit required')
        ledger_dir = io.safe_file(root, config['family_review_ledger'])
        canonical_dir = io.safe_file(root, config['canonical_science_references'])
        ledger_marker = ledger_dir/'family_review_status.json';ledger = json.loads(ledger_marker.read_text())
        canonical_marker = canonical_dir/'reference_index_status.json';canonical_state = json.loads(canonical_marker.read_text())
        ledger_sha = io.sha(ledger_marker)
        if (ledger['status'] != 'COMPLETE_FAMILY_REVIEW_LEDGER_NOT_SELECTED_DATA_OR_TRAINING_RELEASE'
                or selection['family_review_ledger_status_sha256'] != ledger_sha
                or canonical_state['status'] != 'CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_COMPUTED_NOT_TRAINING_RELEASE'
                or ledger['parent_status_pins']['canonical'] != io.sha(canonical_marker)
                or not ledger['database']['writer_closed'] or not canonical_state['database']['writer_closed']):
            raise ValueError('complete bound family/raw-reference inputs required')
        pins = {str(p): io.sha(p) for p in [marker, controller_path, contract_path, config_path, ledger_marker, canonical_marker,
            ROOT/'sft/schemas/posttrain_curated.schema.json', root/config['tokenizer'],
            Path(__file__).resolve(), ROOT/'tools/review_posttrain_components.py', *sorted((ROOT/'sft/src').rglob('*.py'))]}
        for p, digest in selection['source_pins'].items():pins[str(ROOT/p)] = digest
        holds = readonly_database(Path(ledger['database']['path']), ledger['database']['sha256'], pins)
        raw = readonly_database(Path(canonical_state['database']['path']), canonical_state['database']['sha256'], pins)
        roster = io.safe_file(root, config['reservation_roster']);roster_marker = roster/'reservation_status.json'
        rs = json.loads(roster_marker.read_text());roster_path = io.safe_file(roster, rs['output']['file'])
        if (rs['status'] != 'PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE'
                or type(rs['output']['bytes']) is not int or not 0 < rs['output']['bytes'] <= 256 << 20
                or roster_path.stat().st_size != rs['output']['bytes']
                or io.sha(roster_path) != rs['output']['sha256']
                or selection['reservation_roster_status_sha256'] != io.sha(roster_marker)):
            raise ValueError('full raw task reference roster binding differs')
        pins[str(roster_marker)] = io.sha(roster_marker);pins[str(roster_path)] = rs['output']['sha256']
        if any(io.sha(Path(p)) != digest for p, digest in pins.items()):raise ValueError('audit source/parent byte binding changed')
        raw_references = raw_task_reference_map(roster_path)
        db = local_index(scratch/'family_payload_audit.sqlite')
        counts = seed_raw_splits(db, raw, canonical_state['counts']['raw_rows'])
        counts.update(input_records=0, input_unreservable_records=0, selected_records=0)
        state.update(phase='independent_all_input_payload_hash_and_split_index', counts=counts);publish();last = time.monotonic()

        def consume(record, prepared_directory=None):
            nonlocal last
            counts['input_unreservable_records'] += index_input(db, record, raw_references, prepared_directory=prepared_directory)
            counts['input_records'] += 1
            if counts['input_records'] > MAX_INPUTS:raise MemoryError('all-input family audit exceeds8M rows')
            if counts['input_records'] % 10000 == 0:
                db.commit();io.rss_guard()
                if time.monotonic()-last >= 60:publish();last = time.monotonic()

        for entry in selection['inputs']:
            if 'file' in entry:
                path = io.safe_file(root, entry['file']);expected = {**entry, 'bytes': path.stat().st_size}
                if selection['input_pins'].get(str(path)) != entry['sha256']:raise ValueError('input file provenance differs')
                prepared = None
                for directory in config['science_sources']:
                    if path.resolve().is_relative_to((root/directory).resolve()):prepared = directory
                if prepared is None and not path.resolve().is_relative_to((root/config['global_pool']).resolve()):
                    raise ValueError('input shard belongs to no declared complete source')
                pins[str(path)] = entry['sha256']
                for record in io.records(path, expected, MAX_INPUTS):consume(record, prepared)
            elif 'source' in entry:
                if entry['source'] not in config['code_reward_sources']:raise ValueError('unexpected database input source')
                directory = io.safe_file(root, entry['source']);source_marker = directory/'preparation_status.json'
                source = json.loads(source_marker.read_text())
                if (source['status'] != 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE'
                        or io.sha(source_marker) != entry['status_sha256']
                        or source['database_sha256'] != entry['database_sha256']):
                    raise ValueError('code input status/database provenance differs')
                pins[str(source_marker)] = entry['status_sha256']
                upstream = readonly_database(directory/'candidate_index.sqlite', entry['database_sha256'], pins)
                try:
                    for payload, in upstream.execute('SELECT record FROM records ORDER BY id'):
                        if len(payload.encode()) > 8 << 20:raise ValueError('code source payload exceeds8MiB')
                        consume(json.loads(payload), entry['source'])
                finally:upstream.close()
            else:raise ValueError('unknown input manifest entry')
        if counts['input_records'] != selection['counts']['processed']:
            raise ValueError('all-input payload/split audit did not cover complete processed input')
        state['phase'] = 'independent_selected_payload_and_family_fence_checks';publish();cohorts = Counter()
        for relative, entry in sorted(selection['outputs'].items()):
            path = io.safe_file(corpus, relative);pins[str(path)] = entry['sha256']
            parts = Path(relative).parts
            if len(parts) != 5:raise ValueError('invalid selected cohort path')
            for record in io.records(path, entry):
                branch, split = check_selected(db, holds, record, raw_references, ledger_sha)
                if (branch, record['metadata']['selected_curriculum'], split, record['metadata']['source_id']) != parts[:4]:
                    raise ValueError('selected cohort metadata differs')
                counts['selected_records'] += 1;cohorts[f'{branch}.{split}'] += 1
                if counts['selected_records'] > 2000000:raise MemoryError('selected family audit exceeds2M rows')
                if counts['selected_records'] % 10000 == 0:db.commit();io.rss_guard()
        if counts['selected_records'] != contract['counts']['rows']:raise ValueError('selected audit count differs')
        for branch in ('sft', 'rl'):
            for split in ('train', 'validation', 'test'):
                if (cohorts[f'{branch}.{split}'] != contract['counts'].get(f'{branch}.{split}', 0)
                        or cohorts[f'{branch}.{split}'] != selection['counts'].get(f'selected_{branch}_{split}', 0)):
                    raise ValueError('selected full cohort count differs')
        if any(io.sha(Path(p)) != digest for p, digest in pins.items()):raise ValueError('audit parent/source/input changed')
        db.commit();db.close();db = None;io.rss_guard()
        state.update(status=STATUS, phase='complete', source_and_input_pins=pins, cohort_rows=dict(cohorts),
            curation_status_sha256=io.sha(marker), contract_audit_sha256=io.sha(contract_path),
            family_ledger_sha256=ledger_sha, memory_admission=admission,
            scope='All declared complete input payload hashes and canonical split maxima independently rebuilt, plus all raw '
                'science prompts including dropped teachers. Every selected source_record_sha256, approved canonical SFT '
                'messages or unchanged RL messages, immutable source/revision/license/language/upstream/reward attribution, task/branch identity, '
                'raw/full-input heldout fence and closed family hold independently checked without invoking selector policy.apply. '
                'Fresh full contract audit is separately required. Does not recompute unselected-teacher benchmark/reward decisions '
                'or certify semantic/scientific truth, token mixture, packing, GPU or release.')
        publish();return state
    except BaseException as exc:
        state.update(status='FAIL_SELECTED_FAMILY_PAYLOAD_AND_SPLIT_AUDIT_NO_RELEASE', error_type=type(exc).__name__, error=str(exc));publish();raise
    finally:
        for connection in (db, holds, raw):
            if connection is not None:connection.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'contract', 'config', 'out', 'scratch'):p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':raise ValueError('selected family audit requires CUDA hidden')
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    policy = module('selected_family_audit_memory', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    admission = policy.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not admission['admitted']:raise RuntimeError('original raw16/effective32GiB guard refused selected family audit')
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt('family audit SIGTERM')))
    result = audit(a.corpus, a.contract, a.config, a.out, a.scratch, admission=admission)
    print(json.dumps({'status': result['status'], 'counts': result['counts']}), flush=True)

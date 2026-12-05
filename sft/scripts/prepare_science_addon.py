#!/usr/bin/env python3
"""Pinned science SFT source with answer agreement and retained variant ledger."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'sft/src'), str(ROOT/'sft/scripts')]
from prepare_posttrain_corpus import sha, atomic
from yuformer_sft.governance import canonical_messages, normalized_prompt, stable_hash, classify, quality
from yuformer_sft.packing import encode_chat
from science_parquet_reader import IO_BUFFER_BYTES, iter_parquet_rows
from science_resume_prefix import clone_receipt

SOURCE = 'open_science_reasoning_2'
REPO = 'nvidia/OpenScienceReasoning-2'
REVISION = '174b02c9cdf231f220765b2a1d5ece4550921894'
FILE = 'train/OpenScienceReasoning-2.parquet'
ASSET_SHA = 'e82e9c7de7ac4befc12734d1b7b42b62c9896ba5bdef4e5d17cb7e7e8bceaef2'
EXPECTED_ROWS = 1600812
MAX_TEXT_BYTES = 1 << 20
MAX_LINE_BYTES = 8 << 20


def validate_asset(asset):
    if (asset['source_id'], asset['repo'], asset['revision'], asset['license'], asset['file'], asset['use']) != (
            SOURCE, REPO, REVISION, 'cc-by-4.0', FILE, 'sft') or asset['actual_sha256'] != ASSET_SHA:
        raise ValueError('unqualified science source identity/license/asset')


def boxed_values(text):
    values, position = [], 0
    while True:
        begin = text.find('\\boxed{', position)
        if begin < 0:
            return values
        cursor, depth = begin+7, 1
        start = cursor
        while cursor < len(text) and depth:
            char = text[cursor]
            escaped = cursor > 0 and text[cursor-1] == '\\'
            if not escaped:
                depth += int(char == '{')-int(char == '}')
            cursor += 1
        if depth:
            raise ValueError('unbalanced final boxed answer')
        values.append(text[start:cursor-1].strip())
        if len(values) > 32:
            raise ValueError('final boxed answer budget exceeded')
        position = cursor


def normalized_reference(value):
    if not isinstance(value, str) or not value.strip():
        return 'UNRESOLVED', None
    value = value.strip()
    match = re.fullmatch(r'\\(?:text|mathrm)\{([A-Z])\}', value)
    if match:
        value = match[1]
    if re.fullmatch('[A-Z]', value):
        return 'CHOICE_LETTER', value
    if len(value) <= 256 and re.fullmatch(r'[+-]?\d+', value, flags=re.ASCII):
        return 'SIGNED_INTEGER', str(int(value))
    return 'EXACT_LITERAL', value


def final_agreement(final, expected):
    kind, target = normalized_reference(expected)
    result = {'status': 'REVIEW_UNRESOLVED', 'kind': kind,
        'scope': 'Agreement with an upstream reference only; not scientific truth or reasoning verification.'}
    try:
        boxes = boxed_values(final)
    except ValueError:
        return {**result, 'reason': 'malformed_or_overbudget_final_box'}
    if target is None or not boxes:
        return {**result, 'reason': 'missing_reference_or_boxed_final'}
    observed = [normalized_reference(v) for v in boxes]
    if len(set(observed)) != 1:
        return {**result, 'reason': 'different_boxed_final_answers'}
    if observed[0] == (kind, target):
        return {**result, 'status': 'MATCH_UPSTREAM_REFERENCE_NOT_CORRECTNESS', 'boxed_answer_count': len(boxes)}
    return {**result, 'reason': 'final_reference_disagreement_or_unhandled_equivalence'}


def adapt_science(raw, asset, row):
    validate_asset(asset)
    if type(row) is not int or row < 0 or set(raw) != {'input', 'output', 'expected_answer'}:
        raise ValueError('unexpected science row identity/columns')
    if (not isinstance(raw['input'], str) or not isinstance(raw['output'], str)
            or (raw['expected_answer'] is not None and not isinstance(raw['expected_answer'], str))):
        raise ValueError('science fields require text or nullable reference')
    if sum(len((v or '').encode()) for v in raw.values()) > MAX_TEXT_BYTES:
        raise ValueError('over1MiB_source_row_retained_for_external_review_no_tokenization')
    if not raw['input'].strip() or not raw['output'].strip():
        raise ValueError('empty science prompt/answer requires source review')
    output = raw['output']
    if output.count('<think>') != 1 or output.count('</think>') != 1:
        raise ValueError('missing_or_ambiguous_science_reasoning_boundary_requires_review')
    messages = canonical_messages([{'role': 'user', 'content': raw['input']}, {'role': 'assistant', 'content': output}])
    answer = messages[-1]
    if (not answer.get('reasoning_content', '').strip() or not answer['content'].strip()
            or any(t in str(answer.get(k, '')) for k in ('content', 'reasoning_content') for t in ('<think>', '</think>'))):
        raise ValueError('incomplete_science_reasoning_or_final_requires_review')
    group = stable_hash(next(m['content'] for m in normalized_prompt(messages) if m['role'] == 'user'))
    bucket = int(group[:12], 16) % 1000
    task = classify(messages, SOURCE, raw)
    science = re.search(r'\b(?:physics|chemistry|biology|quantum|electron|phonon|molecule|vaccine|immun\w*|genetic\w*|enzyme|protein|thermodynam\w*|electromagnet\w*)\b|物理|化学|生物|遗传', raw['input'], re.I)
    if task != 'code' and science:
        task = 'science'
    elif task == 'instruction':
        task = 'reasoning'
    agreement = final_agreement(answer['content'], raw['expected_answer'])
    return {'schema_version': 'yuformer-posttrain-v1',
        'sample_id': stable_hash([REPO, REVISION, FILE, row]), 'source': REPO,
        'source_revision': REVISION, 'license': 'cc-by-4.0',
        'split': 'validation' if bucket < 5 else ('test' if bucket < 10 else 'train'),
        'messages': messages, 'metadata': {'source_id': SOURCE, 'source_file': FILE, 'source_row': row,
            'source_asset_sha256': ASSET_SHA, 'upstream_split': 'train', 'prompt_group_id': group,
            'task': task, 'language': 'zh' if len(re.findall('[\u4e00-\u9fff]', raw['input']+output)) >= 20 else 'en_or_other',
            'use': 'sft', 'raw_record_sha256': stable_hash(raw),
            'expected_contract_sha256': stable_hash(normalized_reference(raw['expected_answer'])),
            'upstream_metadata': {'expected_answer': raw['expected_answer'],
                'final_reference_agreement': agreement, 'raw_output_sha256': hashlib.sha256(output.encode()).hexdigest()},
            'adapter_transformations': ['strict_science_columns_v1', 'canonical_think_final_v1',
                'upstream_reference_agreement_is_not_correctness'],
            'quality': {'decision': 'candidate', 'reasons': [], 'answer_verification': 'NOT_LOCALLY_VERIFIED',
                'classification': 'SOURCE_OR_RULE_NOT_LEARNED_CLASSIFIER'}}}


def load_review_ledger(path):
    if path.stat().st_size > 8 << 20:
        raise ValueError('content review ledger exceeds8MiB')
    ledger = json.loads(path.read_text())
    if (ledger.get('schema_version') != 1 or (ledger.get('source'), ledger.get('revision'), ledger.get('file'), ledger.get('asset_sha256')) != (REPO, REVISION, FILE, ASSET_SHA)):
        raise ValueError('content review ledger source identity mismatch')
    result = {}
    for entry in ledger['entries']:
        row = entry['source_row'];identifier = entry['sample_id']
        if (type(row) is not int or not 0 <= row < EXPECTED_ROWS
                or identifier != stable_hash([REPO, REVISION, FILE, row]) or identifier in result
                or entry.get('decision') != 'review' or entry.get('scope') != 'record'
                or not re.fullmatch('[0-9a-f]{64}', entry.get('raw_record_sha256', ''))
                or not entry.get('reason_codes') or not isinstance(entry['reason_codes'], list)
                or any(not isinstance(v, str) or not 0 < len(v) <= 256 for v in entry['reason_codes'])):
            raise ValueError('content review ledger row/decision identity mismatch')
        result[identifier] = {**entry, 'ledger_sha256': sha(path)}
    return result


def source_quality(record, content_holds=None):
    hold = (content_holds or {}).get(record['sample_id'])
    if hold and hold['raw_record_sha256'] != record['metadata']['raw_record_sha256']:
        raise RuntimeError('content review ledger raw row identity mismatch')
    decision, reasons = quality(record)
    if decision == 'drop':
        return decision, reasons
    if hold:
        record['metadata']['content_review_ledger'] = {'sha256': hold['ledger_sha256'],
            'source_row': hold['source_row'], 'scope': hold['scope']}
        return 'review', reasons+hold['reason_codes']
    agreement = record['metadata']['upstream_metadata']['final_reference_agreement']
    if agreement['status'] != 'MATCH_UPSTREAM_REFERENCE_NOT_CORRECTNESS':
        return 'review', reasons+['upstream_final_agreement_unresolved_requires_review']
    if agreement['kind'] == 'CHOICE_LETTER':
        prompt = record['messages'][0]['content']
        labels = {a or b for a, b in re.findall(r'(?m)^\s*(?:\(([A-Z])\)|([A-Z])[.:)])\s*', prompt)}
        _, expected = normalized_reference(record['metadata']['upstream_metadata']['expected_answer'])
        if expected not in labels or len(labels) < 2:
            return 'review', reasons+['choice_reference_not_bound_to_prompt_options']
    return decision, reasons


def create_index(path):
    db = sqlite3.connect(path)
    db.executescript('''PRAGMA journal_mode=WAL;PRAGMA synchronous=FULL;PRAGMA cache_size=-32768;
        PRAGMA temp_store=FILE;PRAGMA wal_autocheckpoint=1000;
        CREATE TABLE groups(id TEXT PRIMARY KEY,holdout INTEGER NOT NULL,rl INTEGER NOT NULL);
        CREATE TABLE records(id TEXT PRIMARY KEY,dialogue TEXT UNIQUE,group_id TEXT,decision TEXT,
            task TEXT,language TEXT,token_count INTEGER,record TEXT);
        CREATE TABLE source_variants(id TEXT PRIMARY KEY,dialogue TEXT,group_id TEXT,source_row INTEGER,
            raw_sha TEXT,expected_sha TEXT,expected_json TEXT,decision TEXT);
        CREATE INDEX variant_dialogue ON source_variants(dialogue,id);
        CREATE INDEX variant_expected ON source_variants(group_id,expected_sha);
        CREATE TABLE source_reference_contracts(source_row INTEGER PRIMARY KEY,group_id TEXT,expected_sha TEXT,reservable INTEGER);
        CREATE INDEX raw_reference_expected ON source_reference_contracts(group_id,expected_sha);
        CREATE TABLE source_failures(source_row INTEGER PRIMARY KEY,reason TEXT);
        CREATE TABLE completed_assets(path TEXT PRIMARY KEY,sha TEXT,rows INTEGER);
    ''')
    return db


def index_reference(db, raw, row):
    text = raw.get('input')
    group, expected, reservable = None, None, 0
    if isinstance(text, str) and text.strip() and len(text.encode()) <= MAX_TEXT_BYTES:
        group = stable_hash(next(v['content'] for v in normalized_prompt(
            canonical_messages([{'role': 'user', 'content': text}])) if v['role'] == 'user'))
        reference = raw.get('expected_answer')
        if isinstance(reference, str) and len(reference.encode()) > MAX_TEXT_BYTES:
            reference = None
        expected, reservable = stable_hash(normalized_reference(reference)), 1
    return index_reference_binding(db, row, group, expected, reservable)


def index_reference_binding(db, row, group, expected, reservable):
    previous = db.execute('SELECT group_id,expected_sha,reservable FROM source_reference_contracts WHERE source_row=?', (row,)).fetchone()
    binding = (group, expected, reservable)
    if previous is not None:
        if previous != binding:
            raise RuntimeError('source reference ledger identity mismatch')
        return False
    db.execute('INSERT INTO source_reference_contracts VALUES(?,?,?,?)', (row, *binding))
    return True


def index_record(db, record):
    m = record['metadata'];dialogue = stable_hash(record['messages']);decision = m['quality']['decision']
    index_reference_binding(db, m['source_row'], m['prompt_group_id'], m['expected_contract_sha256'], 1)
    db.execute('INSERT INTO source_variants VALUES(?,?,?,?,?,?,?,?)', (record['sample_id'], dialogue,
        m['prompt_group_id'], m['source_row'], m['raw_record_sha256'], m['expected_contract_sha256'],
        json.dumps(m['upstream_metadata']['expected_answer'], ensure_ascii=False), decision))
    db.execute('INSERT OR IGNORE INTO groups VALUES(?,0,0)', (m['prompt_group_id'],))
    if decision != 'drop':
        before = db.total_changes
        db.execute('INSERT OR IGNORE INTO records VALUES(?,?,?,?,?,?,?,?)', (record['sample_id'], dialogue,
            m['prompt_group_id'], decision, m['task'], m['language'], m['token_count'],
            json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)))
        return db.total_changes != before
    return False


def reconcile(db):
    # Expected-reference disagreements matter across all teacher replies for a
    # prompt, not just byte-identical dialogues. Retain all original rows.
    db.executescript('''CREATE TABLE source_expected_conflicts AS SELECT group_id FROM source_reference_contracts
        WHERE reservable=1 GROUP BY group_id HAVING count(DISTINCT expected_sha)>1;
        CREATE UNIQUE INDEX expected_conflict_group ON source_expected_conflicts(group_id);''')
    counts, last = Counter(unique_records=0, quarantined_unique_records=0), ''
    while rows := db.execute('SELECT id,dialogue,group_id,record FROM records WHERE id>? ORDER BY id LIMIT 128', (last,)).fetchall():
        for identifier, dialogue, group, payload in rows:
            r = json.loads(payload);m = r['metadata']
            variants = db.execute('SELECT id,source_row,raw_sha,expected_sha,decision FROM source_variants WHERE dialogue=? ORDER BY id LIMIT 33', (dialogue,)).fetchall()
            total = db.execute('SELECT count(*) FROM source_variants WHERE dialogue=?', (dialogue,)).fetchone()[0]
            m['source_variant_ledger'] = {'marker': 'science_source_variants_v1',
                'database': 'candidate_index.sqlite', 'table': 'source_variants', 'dialogue_sha256': dialogue,
                'variant_rows': total, 'full_provenance_retained': True, 'inline_preview_complete': total <= 32,
                'inline_variants': [dict(zip(('id', 'source_row', 'raw_sha256', 'expected_contract_sha256', 'decision'), v)) for v in variants[:32]]}
            expected_conflict = bool(db.execute('SELECT 1 FROM source_expected_conflicts WHERE group_id=?', (group,)).fetchone())
            if expected_conflict:
                m['quality']['decision'] = 'review'
                if 'source_expected_answer_variants_require_review' not in m['quality']['reasons']:
                    m['quality']['reasons'].append('source_expected_answer_variants_require_review')
                counts['quarantined_unique_records'] += 1
            if db.execute('SELECT count(DISTINCT decision) FROM source_variants WHERE dialogue=?', (dialogue,)).fetchone()[0] > 1:
                m['quality']['decision'] = 'review'
                m['quality']['reasons'].append('source_exact_dialogue_decision_variants_require_review')
                counts['exact_dialogue_decision_conflicts'] += 1
                if not expected_conflict:
                    counts['quarantined_unique_records'] += 1
            db.execute('UPDATE records SET record=?,decision=? WHERE id=?', (
                json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False), m['quality']['decision'], identifier))
            counts['unique_records'] += 1
        last = rows[-1][0];db.commit()
    counts['expected_conflict_prompt_groups'] = db.execute('SELECT count(*) FROM source_expected_conflicts').fetchone()[0]
    counts['retained_variant_rows'] = db.execute('SELECT count(*) FROM source_variants').fetchone()[0]
    counts['retained_reference_rows'] = db.execute('SELECT count(*) FROM source_reference_contracts').fetchone()[0]
    counts['unreservable_reference_rows'] = db.execute('SELECT count(*) FROM source_reference_contracts WHERE reservable=0').fetchone()[0]
    return dict(counts)


class PublicationLimiter:
    def __init__(self, bytes_per_second):
        if type(bytes_per_second) is not int or not 1 << 20 <= bytes_per_second <= 32 << 20:
            raise ValueError('publication rate must be explicitly bounded1–32MiB/s')
        self.rate, self.next_write_at = bytes_per_second, time.monotonic()

    def account(self, n):
        self.next_write_at = max(self.next_write_at, time.monotonic())+n/self.rate
        while (delay := self.next_write_at-time.monotonic()) > 0:
            time.sleep(min(delay, 1))


def main(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.out.exists() or args.scratch.exists():
        raise ValueError('explicit hidden CUDA and new immutable output/scratch required')
    limiter = PublicationLimiter(args.publication_bytes_per_second)
    content_holds = load_review_ledger(args.review_ledger)
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    policy_path = ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
    spec = importlib.util.spec_from_file_location('science_memory_policy', policy_path)
    policy = importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
    admission = policy.headroom(json.loads(args.memory_config.read_text()))
    if not admission['admitted']:
        raise RuntimeError('original raw16/effective32GiB guard refused science source worker')
    kind = subprocess.check_output(['findmnt', '-n', '-o', 'FSTYPE', '-T', str(args.scratch.parent)], text=True).strip()
    if kind not in ('overlay', 'ext4', 'xfs', 'btrfs', 'zfs', 'f2fs') or sqlite3.sqlite_version_info < (3, 51, 3):
        raise ValueError('source WAL requires qualified local scratch and SQLite>=3.51.3')
    import pyarrow as pa
    import pyarrow.parquet as pq
    from jsonschema import Draft202012Validator
    from tokenizers import Tokenizer
    pa.set_cpu_count(1);pa.set_io_thread_count(1);os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    state_path, lock_path = args.acquisition/'download_status.json', args.acquisition/'source_assets.lock.json'
    downloaded, lock = [json.loads(p.read_text()) for p in (state_path, lock_path)]
    if (downloaded['status'] != 'VERIFIED_ALL_DOWNLOADS' or downloaded['completed'] != downloaded['total']
            or downloaded['total'] != len(lock['assets']) or downloaded['total'] != 2 or downloaded['errors']):
        raise ValueError('entire pinned source acquisition must be verified')
    if {(entry['kind'], entry['file']) for entry in lock['assets']} != {('data', FILE), ('provenance', 'README.md')}:
        raise ValueError('unexpected science asset roster')
    asset, raw_path, source_stamps = None, None, {}
    for entry in lock['assets']:
        path = args.acquisition/'raw'/entry['source_id']/entry['revision']/entry['file']
        receipt = json.loads(path.with_name(path.name+'.receipt.json').read_text())
        stat = path.stat();digest = sha(path)
        if (path.is_symlink() or stat.st_size != entry['bytes'] or receipt['status'] != 'VERIFIED_DOWNLOAD'
                or receipt.get('revision') != REVISION or receipt.get('source_id') != SOURCE or receipt.get('file') != entry['file']
                or receipt['actual_sha256'] != digest or (entry['sha256'] and entry['sha256'] != digest)
                or (entry['source_id'], entry['repo'], entry['revision'], entry['license']) != (SOURCE, REPO, REVISION, 'cc-by-4.0')):
            raise ValueError('pinned science asset/receipt changed')
        source_stamps[path] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, digest)
        if entry['kind'] == 'data':
            if asset is not None:
                raise ValueError('unexpected science data roster')
            asset, raw_path = {**entry, 'actual_sha256': digest}, path
            validate_asset(asset)
    parquet = pq.ParquetFile(raw_path, pre_buffer=False, buffer_size=IO_BUFFER_BYTES, memory_map=False)
    if set(parquet.schema_arrow.names) != {'input', 'output', 'expected_answer'} or parquet.metadata.num_rows != EXPECTED_ROWS:
        raise ValueError('science schema/row metadata mismatch')
    parquet.close();del parquet
    schema_path = ROOT/'sft/schemas/posttrain.schema.json'
    pins = {str(p.resolve()): sha(p) for p in (Path(__file__), policy_path, args.memory_config, args.tokenizer,
        state_path, lock_path, schema_path, args.review_ledger, ROOT/'sft/scripts/prepare_posttrain_corpus.py',
        ROOT/'sft/scripts/science_parquet_reader.py', ROOT/'sft/scripts/science_resume_prefix.py',
        *sorted((ROOT/'sft/src').rglob('*.py')))}
    resume_receipt = getattr(args, 'resume_receipt', None)
    protected_path = ROOT/'data/repository_maintenance/20261123-protected-before-cleanup.json'
    if resume_receipt is not None:
        for path in (resume_receipt, protected_path):pins[str(path.resolve())] = sha(path)
    tokenizer = Tokenizer.from_file(str(args.tokenizer));validator = Draft202012Validator(json.loads(schema_path.read_text()))
    args.out.mkdir(parents=True);args.scratch.mkdir(parents=True)
    owner = (args.scratch/'source.lock').open('x');fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ['SQLITE_TMPDIR'] = str(args.scratch)
    handles = {}
    resume_data = None
    if resume_receipt is None:
        db = create_index(args.scratch/'candidate_index.sqlite')
        stats, reasons = Counter(), Counter()
    else:
        protected = json.loads(protected_path.read_text())
        db, stats, reasons, resume_data = clone_receipt(resume_receipt, args.scratch, Path(__file__),
            protected_inodes={(v['device'],v['inode']) for v in protected.values()},
            active_contract={'tokenizer_sha256':sha(args.tokenizer),'source_lock_sha256':sha(lock_path),
                'review_ledger_sha256':sha(args.review_ledger),'memory_config_sha256':sha(args.memory_config),
                'schema_sha256':sha(schema_path),'expected_rows':EXPECTED_ROWS,'raw_asset_sha256':ASSET_SHA,
                'quality_policy':'strict_reasoning_boundary_upstream_final_agreement_and_full_source_variant_ledger'})
    status = {'status': 'BUILDING_STRUCTURAL_SCIENCE_SOURCE_NOT_TRAINING_RELEASE', 'phase': 'raw_rows',
        'started_at': datetime.now(timezone.utc).isoformat(), 'source_pins': pins, 'memory_admission': admission,
        'expected_parquet_rows': EXPECTED_ROWS, 'source_lock_sha256': sha(lock_path),
        'tokenizer_sha256': sha(args.tokenizer), 'sqlite_version': sqlite3.sqlite_version,
        'scratch_filesystem': kind, 'pyarrow_version': pa.__version__,
        'source_selection': SOURCE,
        'quality_policy': 'strict_reasoning_boundary_upstream_final_agreement_and_full_source_variant_ledger',
        'content_review_ledger': {'sha256': sha(args.review_ledger), 'entries': len(content_holds)},
        'reader_contract': {'pre_buffer': False, 'column_buffer_bytes': IO_BUFFER_BYTES,
            'reader_lifetime': 'one_row_group', 'resume_start_row': stats['source_rows']},
        'resume_prefix': ({'receipt_sha256': sha(resume_receipt), 'durable_rows': resume_data['durable_rows'],
            'original_index_sha256': resume_data['old_index_sha256'],
            'uncommitted_observed_rows_to_replay': resume_data['uncommitted_observed_rows_to_replay']}
            if resume_data is not None else None),
        'scope': 'Single fixed-revision science source; reference-final agreement is not scientific/semantic correctness. '
            'All raw variants retained; expected-reference prompt-family conflicts reviewed. No global mixing or training release.'}
    def publish():
        if any(sha(Path(p)) != value for p, value in pins.items()):
            raise ValueError('active science code/source/tokenizer changed')
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:') and int(line.split()[1]) > 8*1024**2:
                raise MemoryError('science worker exceeds8GiB RSS')
        status.update(updated_at=datetime.now(timezone.utc).isoformat(), counts=dict(stats), reasons=dict(reasons),
            rss_bytes=next(int(line.split()[1])*1024 for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:')),
            arrow_allocated_bytes=pa.total_allocated_bytes())
        status['sources'] = {SOURCE: stats['source_rows']}
        atomic(args.out/'preparation_status.json', status)
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt()))
    def on_reader_event(event):
        status['reader_observation'] = event
        publish()
    publish()
    try:
        with (args.scratch/'decisions.jsonl').open('a' if resume_data is not None else 'x') as audit:
            for raw in iter_parquet_rows(raw_path, start_row=stats['source_rows'], batch_size=4, observer=on_reader_event):
                row = stats['source_rows'];stats['source_rows'] += 1
                if stats['source_rows'] > EXPECTED_ROWS:
                    raise ValueError('source row budget exceeded')
                # Retain prompt/reference evidence even when a teacher
                # reply later fails size/format/adapter checks. Its gold
                # can still conflict with another valid source reply.
                index_reference(db, raw, row)
                db.execute('SAVEPOINT science_source_row')
                try:
                    record = adapt_science(raw, asset, row);m = record['metadata']
                    decision, why = source_quality(record, content_holds)
                    if decision != 'drop':
                        encoded = encode_chat(record['messages'], tokenizer)
                        n, targets = len(encoded.input_ids), sum(v != -100 for v in encoded.labels[1:])
                        if not targets:
                            decision, why = 'drop', why+['no_shifted_assistant_targets']
                        elif n > 32768:
                            decision, why = 'review', why+['over32k_no_truncation']
                    else:
                        n, targets = 0, 0
                    m.update(token_count=n, assistant_target_tokens=targets,
                        length_bucket='le8k' if n <= 8192 else ('8k_32k' if n <= 32768 else 'over32k'))
                    m['quality'].update(decision=decision, reasons=why)
                    validator.validate(record)
                    inserted = index_record(db, record)
                    stats['decision_'+decision] += 1
                    stats['exact_dialogue_duplicate'] += int(not inserted and decision != 'drop')
                    reasons.update(why)
                    if why:
                        audit.write(json.dumps({'source_file': FILE, 'source_row': row, 'decision': decision, 'reasons': why})+'\n')
                    db.execute('RELEASE science_source_row')
                except (ValueError, TypeError, KeyError) as exc:
                    db.execute('ROLLBACK TO science_source_row');db.execute('RELEASE science_source_row')
                    stats['adapter_review'] += 1;reasons['adapter_requires_external_review'] += 1
                    db.execute('INSERT INTO source_failures VALUES(?,?)', (row, str(exc)[:500]))
                    audit.write(json.dumps({'source_file': FILE, 'source_row': row, 'decision': 'review',
                        'reason': str(exc)[:500], 'source_asset_sha256': ASSET_SHA})+'\n')
                if stats['source_rows'] % 1000 == 0:
                    db.commit();audit.flush();publish()
                # Check every yielded row. Output batch size does not bound
                # native Parquet prefetch buffers; explicit reader IO does.
                for line in Path('/proc/self/status').read_text().splitlines():
                    if line.startswith('VmRSS:') and int(line.split()[1]) > 8*1024**2:
                        raise MemoryError('science worker exceeds8GiB RSS')
            audit.flush();os.fsync(audit.fileno())
        if stats['source_rows'] != EXPECTED_ROWS or sum(stats['decision_'+v] for v in ('candidate', 'review', 'drop'))+stats['adapter_review'] != EXPECTED_ROWS:
            raise ValueError('source row/decision accounting mismatch')
        db.execute('INSERT INTO completed_assets VALUES(?,?,?)', (str(raw_path), ASSET_SHA, EXPECTED_ROWS));db.commit()
        status['phase'] = 'variant_reconciliation';publish()
        reconciliation = reconcile(db)
        if reconciliation['retained_variant_rows']+stats['adapter_review'] != EXPECTED_ROWS:
            raise ValueError('full source variant/failure ledger mismatch')
        if reconciliation['retained_reference_rows'] != EXPECTED_ROWS:
            raise ValueError('full raw reference ledger row mismatch')
        status['variant_reconciliation'] = {'marker': 'science_source_variants_v1', **reconciliation}
        status['phase'] = 'output_and_publication';publish()
        output_rows, target_counts = Counter(), Counter()
        for payload, in db.execute('SELECT record FROM records ORDER BY id'):
            record = json.loads(payload);validator.validate(record);m = record['metadata']
            key = f"sft.{record['split']}.{m['quality']['decision']}"
            if key not in handles:
                handles[key] = (args.out/(key+'.jsonl')).open('xb')
            raw = (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
            if len(raw) > MAX_LINE_BYTES:
                raise ValueError('science output exceeds8MiB record budget')
            limiter.account(len(raw));handles[key].write(raw);output_rows[key] += 1
            target_counts[key+'/'+m['language']+'/'+m['task']] += m['assistant_target_tokens']
            if sum(output_rows.values()) % 1000 == 0:
                status['published_record_rows'] = sum(output_rows.values());publish()
        for handle in handles.values():
            handle.flush();os.fsync(handle.fileno());handle.close()
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)');db.close();db = None
        source_db = args.scratch/'candidate_index.sqlite'
        database_sha = sha(source_db)
        for name in ('candidate_index.sqlite', 'decisions.jsonl'):
            status['phase'] = 'publishing_'+name
            status['publication_bytes_written_not_verified'] = 0
            with (args.scratch/name).open('rb') as source, (args.out/name).open('xb') as target:
                blocks = 0
                while block := source.read(1 << 20):
                    limiter.account(len(block));target.write(block)
                    blocks += 1;status['publication_bytes_written_not_verified'] += len(block)
                    if blocks % 64 == 0:
                        publish()
                target.flush();os.fsync(target.fileno())
            if sha(args.scratch/name) != sha(args.out/name):
                raise ValueError('science publication copy identity mismatch')
        for path, before in source_stamps.items():
            s = path.stat()
            if (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) != before[:4] or sha(path) != before[4]:
                raise ValueError('science raw asset changed')
        if sum(output_rows.values()) != reconciliation['unique_records']:
            raise ValueError('science unique/output row accounting mismatch')
        status.update(status='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE', phase='complete',
            outputs={k: {'file': k+'.jsonl', 'rows': v, 'bytes': (args.out/(k+'.jsonl')).stat().st_size,
                'sha256': sha(args.out/(k+'.jsonl'))} for k, v in output_rows.items()},
            database={'file': 'candidate_index.sqlite', 'sha256': database_sha, 'writer_closed': True},
            assistant_targets=dict(target_counts), full_output_schema_audited_rows=sum(output_rows.values()),
            remaining_gates=['global SFT expected-reference family/cross-source reconciliation',
                'frozen science benchmarks including authorized GPQA/HLE and existing references',
                'semantic/content/near-component split and source/license review',
                'supervision-token mixture/curriculum/final pack and full-size GPU posttrain qualification'])
        publish()
        print(json.dumps({'status': status['status'], 'counts': dict(stats), 'variant_reconciliation': reconciliation}), flush=True)
    except BaseException as exc:
        # A source/RSS failure must still publish failure; re-running the guard
        # here would throw before replacing an obsolete BUILDING marker.
        status.update(status='FAIL_SCIENCE_SOURCE_PREPARATION_NO_RELEASE', error_type=type(exc).__name__,
            updated_at=datetime.now(timezone.utc).isoformat(), counts=dict(stats), reasons=dict(reasons))
        atomic(args.out/'preparation_status.json', status)
        raise
    finally:
        if db is not None:
            db.close()
        for handle in handles.values():
            if not handle.closed:
                handle.close()
        owner.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('acquisition', 'out', 'scratch', 'tokenizer', 'memory-config', 'review-ledger'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--publication-bytes-per-second', type=int, default=16 << 20)
    parser.add_argument('--resume-receipt', type=Path)
    main(parser.parse_args())

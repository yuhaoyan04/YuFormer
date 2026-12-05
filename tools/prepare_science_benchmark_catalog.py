#!/usr/bin/env python3
"""Prepare authorized GPQA/HLE text references, never training examples.

Keep questions/variants private. Public evidence contains aggregate counts and
hashes only. GPQA expert-personnel metadata is explicitly not a question table.
"""
import argparse
from collections import Counter
import csv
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
sys.path.insert(0, str(ROOT/'sft/src'))
from yuformer_sft.governance import stable_hash

spec = importlib.util.spec_from_file_location('science_catalog_io', ROOT/'tools/review_posttrain_components.py')
io = importlib.util.module_from_spec(spec);spec.loader.exec_module(io)
SOURCES = {
    'gpqa_eval': ('Idavidrein/gpqa', '83022cefff930aea54f654c0b282e74b9eeda5c6', 'cc-by-4.0'),
    'hle_eval': ('cais/hle', '5a81a4c7271a2a2a312b9a690f0c2fde837e4c29', 'mit'),
}
GPQA_FILES = {'gpqa_main.csv', 'gpqa_extended.csv', 'gpqa_diamond.csv'}
GPQA_FIELDS = ('Question', 'Pre-Revision Question', 'Extra Revised Question')
MAX_QUESTION_BYTES = 1 << 20
MAX_REFERENCES = 20000
MAX_SOURCE_ROWS = 20000
MAX_OUTPUT_BYTES = 64 << 20


def text(value, name):
    if not isinstance(value, str) or not value.strip() or len(value.encode()) > MAX_QUESTION_BYTES or '\x00' in value:
        raise ValueError('invalid or oversized benchmark '+name)
    return value


def gpqa_questions(row):
    identifier = text(row.get('Record ID'), 'Record ID')
    primary = text(row.get('Question'), 'Question')
    result = [('Question', primary)]
    for field in GPQA_FIELDS[1:]:
        value = row.get(field)
        # Optional empty revision cells are counted, never invented questions.
        if value is None or (isinstance(value, str) and value.strip().casefold() in {'', 'nan', 'n/a', 'none'}):
            continue
        result.append((field, text(value, field)))
    return identifier, result, {'contains_image': False, 'answer_type': 'multiple_choice'}


def hle_question(row):
    identifier = text(row.get('id'), 'id');question = text(row.get('question'), 'question')
    image = row.get('image')
    if image is not None and not isinstance(image, str):raise ValueError('HLE image locator must be string/null')
    answer_type = text(row.get('answer_type'), 'answer_type')
    if len(answer_type.encode()) > 128:raise ValueError('HLE answer_type budget exceeded')
    return identifier, [('question', question)], {'contains_image': bool(image and image.strip()), 'answer_type': answer_type}


def source_rows(asset, path):
    if asset['source_id'] == 'gpqa_eval':
        csv.field_size_limit(8 << 20)
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)):raise ValueError('duplicate GPQA CSV column')
            if path.name == 'gpqa_experts.csv':
                if not {'Name', 'Domain', 'Qualifications'} <= set(fields) or 'Question' in fields:
                    raise ValueError('GPQA expert metadata schema changed')
                return  # No personnel rows enter the reference catalog.
            if path.name not in GPQA_FILES or not {'Record ID', 'Canary String', *GPQA_FIELDS} <= set(fields):
                raise ValueError('unknown GPQA question asset/schema')
            for row in reader:
                if None in row or any(value is None for value in row.values()):raise ValueError('malformed GPQA CSV row width')
                yield row
    elif asset['source_id'] == 'hle_eval':
        if asset['file'] != 'data/test-00000-of-00001.parquet':raise ValueError('unknown HLE asset')
        import pyarrow.parquet as pq
        columns = ['id', 'question', 'image', 'answer_type', 'canary']
        parquet = pq.ParquetFile(path)
        if not set(columns) <= set(parquet.schema_arrow.names):raise ValueError('HLE schema changed')
        actual_rows = 0
        for batch in parquet.iter_batches(batch_size=1, columns=columns, use_threads=False):
            actual_rows += batch.num_rows
            yield from batch.to_pylist()
        if actual_rows != parquet.metadata.num_rows:raise ValueError('HLE footer/parsed row count differs')
    else:
        raise ValueError('unknown science benchmark source')


def prepare(acquisition, out, scratch):
    acquisition, out, scratch = map(Path, (acquisition, out, scratch))
    if out.exists() or scratch.exists():raise ValueError('new immutable reference output/scratch required')
    for left, right in ((acquisition, out), (acquisition, scratch), (out, scratch)):
        if left.resolve().is_relative_to(right.resolve()) or right.resolve().is_relative_to(left.resolve()):
            raise ValueError('reference inputs/output/scratch must be disjoint')
    marker = acquisition/'download_status.json';lock_path = acquisition/'source_assets.lock.json'
    state = json.loads(marker.read_text());lock = json.loads(lock_path.read_text())
    if (state['status'] != 'VERIFIED_ALL_DOWNLOADS' or state['errors']
            or state['completed'] != state['total'] or state['total'] != len(lock['assets'])):
        raise ValueError('authorized benchmark acquisition incomplete')
    assets, seen = [], set()
    for asset in lock['assets']:
        source = asset['source_id']
        if source not in SOURCES or (asset['repo'], asset['revision'], asset['license'].casefold()) != SOURCES[source]:
            raise ValueError('benchmark revision/repo/license not qualified')
        if asset['use'] != 'benchmark_reference' or (source, asset['file']) in seen:
            raise ValueError('training-use or duplicate reference asset')
        seen.add((source, asset['file']))
        path = io.safe_file(acquisition, '/'.join(('raw', source, asset['revision'], asset['file'])))
        receipt_path = path.with_name(path.name+'.receipt.json');receipt = json.loads(receipt_path.read_text())
        digest = io.sha(path)
        if (path.stat().st_size != asset['bytes'] or receipt['bytes'] != asset['bytes'] or receipt['status'] != 'VERIFIED_DOWNLOAD'
                or receipt['source_id'] != source or receipt['revision'] != asset['revision'] or receipt['file'] != asset['file']
                or receipt['actual_sha256'] != digest or (asset['sha256'] and asset['sha256'] != digest)):
            raise ValueError('benchmark asset identity mismatch')
        if asset['kind'] == 'data':
            allowed = GPQA_FILES | {'gpqa_experts.csv'} if source == 'gpqa_eval' else {'data/test-00000-of-00001.parquet'}
            if asset['file'] not in allowed:raise ValueError('unrecognized benchmark data asset')
        elif asset['kind'] != 'provenance':raise ValueError('unknown asset kind')
        if path.name == 'README.md':
            import yaml
            if path.stat().st_size > MAX_QUESTION_BYTES:raise ValueError('benchmark card exceeds budget')
            card = path.read_text()
            front = yaml.safe_load(card.split('---',2)[1]) if card.startswith('---') else {}
            if str(front.get('license','')).casefold() != SOURCES[source][2]:raise ValueError('benchmark card/declared license mismatch')
        assets.append((asset, path, digest, io.stamp(path)))
    expected = {('gpqa_eval', f) for f in GPQA_FILES | {'gpqa_experts.csv'}} | {('hle_eval', 'data/test-00000-of-00001.parquet')}
    if { (a['source_id'], a['file']) for a, _, _, _ in assets if a['kind'] == 'data'} != expected:
        raise ValueError('science benchmark data asset coverage incomplete')
    if not {(source, 'README.md') for source in SOURCES} <= seen:
        raise ValueError('benchmark governing cards missing')
    pins = {str(p): io.sha(p) for p in [marker, lock_path, Path(__file__).resolve(),
        ROOT/'tools/review_posttrain_components.py', *sorted((ROOT/'sft/src').rglob('*.py'))]}
    scratch.parent.mkdir(parents=True, exist_ok=True)
    filesystem = subprocess.check_output(['stat', '-f', '-c', '%T', str(scratch.parent)], text=True).strip()
    if filesystem in {'nfs', 'nfs4', 'cifs', 'smb2'}:raise ValueError('reference index requires local scratch')
    scratch.mkdir();out.mkdir(parents=True)
    db = sqlite3.connect(scratch/'references.sqlite')
    db.executescript('''PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL; PRAGMA cache_size=-16384;
        PRAGMA temp_store=FILE;
        CREATE TABLE refs(id TEXT PRIMARY KEY,source TEXT,item TEXT,kind TEXT,payload TEXT);
        CREATE TABLE items(asset TEXT,item TEXT,PRIMARY KEY(asset,item));
        CREATE TABLE variants(asset TEXT,row_id INTEGER,field TEXT,reference_id TEXT,
            PRIMARY KEY(asset,row_id,field));''')
    counts = Counter(source_rows=0, question_variants=0, canary_variants=0, reference_variants=0, unique_references=0,
        duplicate_references=0, metadata_only_assets=0, missing_optional_variants=0)
    rows_by_asset = Counter();source_counts = Counter();answer_types = Counter();modality = Counter();classification = []
    started = datetime.now(timezone.utc).isoformat()
    try:
        io.atomic(out/'catalog_status.json', {'status': 'PREPARING_HELDOUT_REFERENCES_NEVER_TRAIN', 'started_at': started})
        for asset, path, digest, before in assets:
            if asset['kind'] != 'data':continue
            key = asset['source_id']+'/'+asset['file'];source = asset['source_id']
            metadata_only = source == 'gpqa_eval' and path.name == 'gpqa_experts.csv'
            classification.append({'source': source, 'file': asset['file'], 'asset_sha256': digest,
                'purpose': 'personnel_metadata_only_not_questions' if metadata_only else 'heldout_question_text_variants_only'})
            for row_id, row in enumerate(source_rows(asset, path)):
                item, questions, extra = gpqa_questions(row) if source == 'gpqa_eval' else hle_question(row)
                db.execute('INSERT INTO items VALUES(?,?)', (key, item))
                counts['source_rows'] += 1;rows_by_asset[key] += 1
                if counts['source_rows'] > MAX_SOURCE_ROWS:raise MemoryError('reference row budget exceeded')
                answer_types[source+'/'+extra['answer_type']] += 1
                modality[source+'/'+('image_present' if extra['contains_image'] else 'text_only')] += 1
                if source == 'gpqa_eval':counts['missing_optional_variants'] += 3-len(questions)
                canary_field = 'Canary String' if source == 'gpqa_eval' else 'canary'
                canary = text(row.get(canary_field), 'canary')
                variants = [(field, question, 'question', item, extra) for field,question in questions]
                variants.append((canary_field, canary, 'canary', 'dataset_canary',
                    {'contains_image': False, 'answer_type': 'not_applicable'}))
                for field, question, kind, ref_item, ref_extra in variants:
                    value = stable_hash(['science-heldout-text-v1', source, asset['repo'], asset['revision'], ref_item, kind, field, question])
                    payload = {'schema_version': 'yuformer-heldout-text-reference-v1', 'reference_id': value, 'source_id': source, 'repo': asset['repo'],
                        'revision': asset['revision'], 'upstream_item_id': ref_item, 'source_field': field,
                        'reference_kind': kind, 'text': question, 'text_sha256': hashlib.sha256(question.encode()).hexdigest(),
                        'license': asset['license'], 'use': 'benchmark_reference', 'training_allowed': False,
                        'evaluation_support': 'text_reference_only_no_score_claim', **ref_extra}
                    old = db.execute('SELECT payload FROM refs WHERE id=?', (value,)).fetchone()
                    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
                    if old is not None and old[0] != raw:raise ValueError('reference identity/payload conflict')
                    db.execute('INSERT OR IGNORE INTO refs VALUES(?,?,?,?,?)', (value, source, ref_item, kind, raw))
                    db.execute('INSERT INTO variants VALUES(?,?,?,?)', (key, row_id, field, value))
                    counts['question_variants' if kind == 'question' else 'canary_variants'] += 1
                    counts['reference_variants'] += 1;counts['duplicate_references'] += int(old is not None)
                    counts['unique_references'] += int(old is None);source_counts[source] += int(old is None)
                    if counts['unique_references'] > MAX_REFERENCES:raise MemoryError('reference index count budget exceeded')
                if counts['source_rows'] % 100 == 0:
                    db.commit();io.rss_guard()
                    if any(io.sha(Path(p)) != h for p, h in pins.items()):raise ValueError('catalog source/input changed')
            if metadata_only:counts['metadata_only_assets'] += 1
            elif not rows_by_asset[key]:raise ValueError('empty benchmark question asset')
            if io.stamp(path) != before or io.sha(path) != digest:raise ValueError('benchmark data changed during parse')
        if counts['reference_variants'] != counts['unique_references']+counts['duplicate_references']:
            raise ValueError('reference variant accounting differs')
        outputs = {}
        for name, query in [('text.references-only.jsonl', 'SELECT payload FROM refs ORDER BY id'),
                ('variants.references-only.jsonl', 'SELECT asset,row_id,field,reference_id FROM variants ORDER BY asset,row_id,field')]:
            path = out/name;written = size = 0
            with path.open('xb') as handle:
                for row in db.execute(query):
                    value = json.loads(row[0]) if name.startswith('text.') else dict(zip(('asset','source_row','field','reference_id'), row))
                    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True)+'\n').encode()
                    size += len(raw);written += 1
                    if size > MAX_OUTPUT_BYTES:raise MemoryError('reference output byte budget exceeded')
                    handle.write(raw);time.sleep(len(raw)/(8 << 20))
                handle.flush();os.fsync(handle.fileno())
            outputs[name] = {'rows': written, 'bytes': size, 'sha256': io.sha(path)}
        if any(io.sha(Path(p)) != h for p, h in pins.items()):raise ValueError('catalog source/input changed')
        if any(io.stamp(path) != stamp or io.sha(path) != digest for _,path,digest,stamp in assets):
            raise ValueError('benchmark asset changed before catalog completion')
        unique_items = {source: db.execute("SELECT count(DISTINCT item) FROM refs WHERE source=? AND kind='question'",(source,)).fetchone()[0] for source in SOURCES}
        question_counts = {source: db.execute("SELECT count(*) FROM refs WHERE source=? AND kind='question'",(source,)).fetchone()[0] for source in SOURCES}
        result = {'status': 'PREPARED_SCIENCE_BENCHMARK_REFERENCE_CATALOG_NEVER_TRAIN',
            'started_at': started, 'updated_at': datetime.now(timezone.utc).isoformat(), 'counts': dict(counts),
            'source_rows_by_asset': dict(rows_by_asset), 'reference_counts': dict(source_counts),
            'question_reference_counts': question_counts,
            'unique_upstream_item_ids': unique_items, 'source_row_answer_types': dict(answer_types),
            'source_row_modality': dict(modality), 'asset_classification': classification,
            'source_and_input_pins': pins, 'outputs': outputs, 'training_allowed': False,
            'scope': 'Authorized heldout question/canary text references only. GPQA final/pre/extra revision variants retain file/row/field provenance; '
                'experts.csv is explicitly personnel metadata, not questions. HLE image presence retained; text matching is not pixel '
                'contamination coverage or full multimodal evaluation. No examples/answers published, training use, full-pool scan, '
                'benchmark score, semantic contamination freedom, curation/pack release or GPU claim.'}
        io.atomic(out/'catalog_status.json', result)
        return result
    except BaseException as exc:
        io.atomic(out/'catalog_status.json', {'status': 'FAIL_SCIENCE_BENCHMARK_CATALOG_NEVER_TRAIN',
            'updated_at': datetime.now(timezone.utc).isoformat(), 'error_type': type(exc).__name__, 'counts': dict(counts)})
        raise
    finally:
        db.commit();db.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('acquisition', 'out', 'scratch'):parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':raise ValueError('reference preparation requires CUDA hidden')
    os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
    p = ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
    spec = importlib.util.spec_from_file_location('science_catalog_memory',p)
    policy = importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
    memory = policy.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not memory['admitted']:raise RuntimeError('original raw16/effective32GiB guard refused reference preparation')
    signal.signal(signal.SIGTERM,lambda signum,frame: (_ for _ in ()).throw(KeyboardInterrupt('catalog SIGTERM')))
    result = prepare(args.acquisition,args.out,args.scratch)
    print(json.dumps({'status':result['status'],'counts':result['counts'],'modality':result['source_row_modality']}),flush=True)

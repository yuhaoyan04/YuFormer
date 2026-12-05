#!/usr/bin/env python3
"""Preserve exact-dialogue reward variants and quarantine conflicting contracts."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'sft/src'))
from yuformer_sft.reward_sources import effective_tests_sha256
MAX_LINE = 8 << 20
MAX_ASSET = 64 << 20
MAX_ROWS = 100000
CONFLICT = 'duplicate_reward_contract_or_decision_conflict_requires_review'


def stable(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def safe(root, relative):
    path = root/relative
    parts = Path(relative).parts
    if (Path(relative).is_absolute() or '..' in parts or not parts
            or not path.resolve().is_relative_to(root.resolve())
            or any((root/Path(*parts[:i])).is_symlink() for i in range(1, len(parts)+1))):
        raise ValueError('unsafe reward source path')
    return path


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('x') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def reconcile(source, out, extra_pins=None, admission=None):
    if out.exists() or out.resolve().is_relative_to(source.resolve()):
        raise ValueError('immutable/separate reconciled output required')
    parent_path = source/'preparation_status.json'
    parent_sha = sha(parent_path)
    parent = json.loads(parent_path.read_text())
    if parent['status'] != 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE':
        raise ValueError('source preparation incomplete')
    expected = sum(v['rows'] for v in parent['outputs'].values())
    if not 0 < expected <= MAX_ROWS or expected != parent['counts']['source_rows']:
        raise ValueError('raw source event count/budget mismatch')
    database = safe(source, 'candidate_index.sqlite')
    wal = database.with_name(database.name+'-wal')
    if wal.exists() and wal.stat().st_size:
        raise ValueError('source database has a nonempty WAL')
    source_db_sha = sha(database)
    dependencies = [Path(__file__), parent_path, ROOT/'sft/src/yuformer_sft/__init__.py',
        ROOT/'sft/src/yuformer_sft/reward_sources.py', ROOT/'sft/src/yuformer_sft/question_reservation.py']
    pins = {str(p.resolve()): sha(p) for p in dependencies}
    pins.update(extra_pins or {})
    out.mkdir(parents=True)
    groups, signatures, file_stamps = defaultdict(list), {}, {database: stamp(database)}
    if wal.exists():
        file_stamps[wal] = stamp(wal)
    counts = Counter()
    state = {'status': 'RECONCILING_CODE_REWARD_VARIANTS_NO_RELEASE',
        'started_at': datetime.now(timezone.utc).isoformat(), 'source_pins': pins,
        'source_preparation_sha256': parent_sha, 'source_database_sha256': source_db_sha,
        'memory_admission': admission, 'tokenizer_sha256': parent['tokenizer_sha256'],
        'scope': 'Exact source dialogue groups only; all raw variants retained by frozen source references. '
            'Any differing serialized effective tests/kind, candidate-review decision or split is quarantined. '
            'Different tests need not be semantically contradictory. No calibration rerun, union of tests, '
            'quality promotion, semantic equivalence claim or training release.'}
    source_db = sqlite3.connect(database.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
    source_db.execute('PRAGMA cache_size=-32768')
    db, streams = None, {}

    def publish():
        state.update(updated_at=datetime.now(timezone.utc).isoformat(), counts=dict(counts))
        atomic(out/'preparation_status.json', state)

    def unchanged():
        if (any(sha(Path(p)) != v for p, v in pins.items())
                or any(stamp(p) != s for p, s in file_stamps.items())
                or (wal.exists() and wal.stat().st_size)):
            raise ValueError('reward reconciliation source/input changed')

    def asset_signature(asset):
        if asset is None:
            return None
        path = safe(source, asset['path'])
        digest = asset['sha256']
        if (Path(asset['path']).parts[0] != 'verifier_assets'
                or type(asset['bytes']) is not int or not 0 < asset['bytes'] <= MAX_ASSET):
            raise ValueError('invalid verifier asset path or byte budget')
        if path in signatures and file_stamps[path][2] != asset['bytes']:
            raise ValueError('same verifier asset has inconsistent declared bytes')
        if path not in signatures:
            before = stamp(path)
            if before[2] > MAX_ASSET or before[2] != asset['bytes']:
                raise ValueError('invalid reward asset byte budget')
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest or stamp(path) != before:
                raise ValueError('reward asset identity changed')
            bundle = json.loads(raw)
            signatures[path] = (digest, effective_tests_sha256(bundle))
            file_stamps[path] = before
            dest = safe(out, asset['path'])
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                raise ValueError('reward assets overlap an output path')
            with dest.open('xb') as handle:
                handle.write(raw)
        if signatures[path][0] != digest:
            raise ValueError('same reward asset path has conflicting identity')
        return signatures[path][1]

    publish()
    try:
        seen_ids = set()
        for entry in parent['outputs'].values():
            path = safe(source, entry['file'])
            file_stamps[path] = stamp(path)
            rows, digest = 0, hashlib.sha256()
            with path.open('rb') as handle:
                while raw := handle.readline(MAX_LINE+1):
                    if len(raw) > MAX_LINE:
                        raise ValueError('reward record exceeds line budget')
                    digest.update(raw)
                    r = json.loads(raw)
                    m, identity = r['metadata'], r['sample_id']
                    decision = m['quality']['decision']
                    if (not isinstance(identity, str) or len(identity) != 64
                            or any(c not in '0123456789abcdef' for c in identity)
                            or not isinstance(m['source_file'], str) or len(m['source_file'].encode()) > 1024
                            or not isinstance(r['source_revision'], str) or len(r['source_revision'].encode()) > 128
                            or type(m['source_row']) is not int or m['source_row'] < 0
                            or not isinstance(m['upstream_split'], str) or len(m['upstream_split'].encode()) > 128
                            or identity in seen_ids or decision not in ('candidate', 'review')
                            or m['use'] != 'rl_code' or r['split'] not in ('train', 'validation', 'test')
                            or m['assistant_target_tokens'] != 0):
                        raise ValueError('invalid/duplicate reward variant identity or decision')
                    seen_ids.add(identity)
                    asset = m.get('reward_contract', {}).get('asset')
                    if asset is not None:
                        asset = {k: asset[k] for k in ('path', 'bytes', 'sha256')}
                        if not isinstance(asset['path'], str) or len(asset['path'].encode()) > 4096:
                            raise ValueError('invalid verifier asset path budget')
                    if decision == 'candidate' and not asset:
                        raise ValueError('candidate has no calibrated asset')
                    if decision == 'candidate' and m['reward_contract']['calibration']['status'] != 'PASS_GOLD_AND_THREE_NEGATIVE_CONTROLS':
                        raise ValueError('candidate calibration is not qualified')
                    groups[stable(r['messages'])].append({'sample_id': identity, 'record_sha256': stable(r),
                        'source_file': m['source_file'], 'source_row': m['source_row'],
                        'source_revision': r['source_revision'], 'upstream_split': m['upstream_split'],
                        'decision': decision, 'split': r['split'], 'asset': asset,
                        'effective_tests_sha256': asset_signature(asset)})
                    rows += 1
                    counts['raw_input_rows'] += 1
                    if counts['raw_input_rows'] > MAX_ROWS:
                        raise MemoryError('reward variant row budget exceeded')
                    if rows % 1000 == 0:
                        unchanged()
                        for line in Path('/proc/self/status').read_text().splitlines():
                            if line.startswith('VmRSS:') and int(line.split()[1]) > 2*1024**2:
                                raise MemoryError('reward reconciliation exceeds2GiB RSS')
                        publish()
            if rows != entry['rows'] or digest.hexdigest() != entry['sha256']:
                raise ValueError('source reward shard row/SHA mismatch')
        db = sqlite3.connect(out/'candidate_index.sqlite')
        db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA cache_size=-32768;
            CREATE TABLE groups(id TEXT PRIMARY KEY,holdout INTEGER,rl INTEGER);
            CREATE TABLE records(id TEXT PRIMARY KEY,dialogue TEXT UNIQUE,group_id TEXT,decision TEXT,task TEXT,language TEXT,token_count INTEGER,record TEXT);
            CREATE INDEX record_group ON records(group_id);''')
        db.executemany('INSERT INTO groups VALUES(?,?,?)', source_db.execute('SELECT id,holdout,rl FROM groups'))
        output_counts = Counter()
        for identity, dialogue, group_id, original_decision, task, language, n, payload in source_db.execute(
                'SELECT id,dialogue,group_id,decision,task,language,token_count,record FROM records ORDER BY id'):
            variants = groups.pop(dialogue, None)
            r = json.loads(payload)
            if (not variants or stable(r['messages']) != dialogue or r['sample_id'] != identity
                    or not any(v['sample_id'] == identity and v['record_sha256'] == stable(r) for v in variants)
                    or r['metadata']['quality']['decision'] != original_decision):
                raise ValueError('source SQLite does not match exact retained raw variant')
            conflict = (len({v['effective_tests_sha256'] for v in variants}) > 1
                or len({v['decision'] for v in variants}) > 1
                or len({v['split'] for v in variants}) > 1
                or len({v['upstream_split'] for v in variants}) > 1)
            counts['unique_dialogues'] += 1
            counts['duplicate_rows'] += len(variants)-1
            counts['duplicate_groups'] += int(len(variants) > 1)
            counts['conflict_groups'] += int(conflict)
            if conflict:
                r['metadata']['quality']['decision'] = 'review'
                r['metadata']['quality']['reasons'] = sorted(set(r['metadata']['quality']['reasons']+[CONFLICT]))
                counts['candidate_to_review'] += int(original_decision == 'candidate')
            r['metadata']['reward_source_variants'] = {'status': 'CONFLICT_REVIEW_ONLY' if conflict else 'CONSISTENT_UNDER_DECLARED_POLICY',
                'source_status_sha256': parent_sha, 'source_directory': str(source.resolve()),
                'retained_sample_id': identity, 'variants': variants}
            decision = r['metadata']['quality']['decision']
            serialized = json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
            if len(serialized.encode()) > MAX_LINE:
                raise ValueError('reconciled provenance exceeds record budget')
            db.execute('INSERT INTO records VALUES(?,?,?,?,?,?,?,?)',
                (identity, dialogue, group_id, decision, task, language, n, serialized))
            name = f'rl.{r["split"]}.{decision}.jsonl'
            if name not in streams:
                streams[name] = (out/name).open('x')
            streams[name].write(serialized+'\n')
            output_counts[name] += 1
            counts['emitted_'+decision] += 1
            if counts['unique_dialogues'] % 1000 == 0:
                db.commit()
                unchanged()
                publish()
        if groups or counts['raw_input_rows'] != expected or counts['unique_dialogues']+counts['duplicate_rows'] != expected:
            raise ValueError('source variants/SQLite unique accounting mismatch')
        db.commit()
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        db.close()
        db = None
        source_db.close()
        for stream in streams.values():
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
        unchanged()
        if sha(database) != source_db_sha:
            raise ValueError('source database content changed')
        counts['source_rows'] = counts['raw_input_rows']
        outputs = {name[:-6]: {'file': name, 'rows': count, 'sha256': sha(out/name)}
            for name, count in output_counts.items()}
        state.update(status='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE',
            variant_reconciliation_status='PASS_VARIANT_ACCOUNTING_CONFLICTS_QUARANTINED_NOT_TRAINING_RELEASE',
            outputs=outputs, database_sha256=sha(out/'candidate_index.sqlite'))
        publish()
    except BaseException as exc:
        state.update(status='FAIL_CODE_REWARD_VARIANT_RECONCILIATION_NO_RELEASE', error_type=type(exc).__name__)
        publish()
        raise
    finally:
        if db is not None:
            db.close()
        try:
            source_db.close()
        except sqlite3.ProgrammingError:
            pass
        for stream in streams.values():
            if not stream.closed:
                stream.close()
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'out', 'memory-config'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    current = os.getpriority(os.PRIO_PROCESS, 0)
    if current < 15:
        os.nice(15-current)
    policy_path = ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
    spec = importlib.util.spec_from_file_location('reward_variant_memory_policy', policy_path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    pins = {str(p.resolve()): sha(p) for p in [policy_path, args.memory_config]}
    admission = policy.headroom(json.loads(args.memory_config.read_text()))
    if not admission['admitted']:
        raise RuntimeError('original CPU memory admission rejected reward reconciliation')
    def stop(signum, frame):
        raise KeyboardInterrupt('reward variant reconciliation stopped')
    signal.signal(signal.SIGTERM, stop)
    result = reconcile(args.source, args.out, pins, admission)
    print(json.dumps({'status': result['status'], 'counts': result['counts']}), flush=True)


if __name__ == '__main__':
    main()

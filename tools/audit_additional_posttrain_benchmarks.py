#!/usr/bin/env python3
"""Scan all selected records against added heldout references without rewriting."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'sft/src'))
from yuformer_sft.canonical_benchmarks import CanonicalBenchmarkIndex
from yuformer_sft.decontamination import benchmark_rows, question


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def publish(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    os.replace(temporary, path)


def main(args):
    if args.out.exists():
        raise ValueError('immutable audit attempt exists')
    parent_path = args.corpus/'curation_status.json'
    parent = json.loads(parent_path.read_text())
    if parent['status'] != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE':
        raise ValueError('curation is not complete')
    lock_path = args.benchmarks/'source_assets.lock.json'
    lock = json.loads(lock_path.read_text())
    state = json.loads((args.benchmarks/'download_status.json').read_text())
    if state['status'] != 'VERIFIED_ALL_DOWNLOADS' or state['completed'] != len(lock['assets']):
        raise ValueError('reference acquisition incomplete')
    references, assets = [], []
    for a in lock['assets']:
        if a['kind'] != 'data':
            continue
        if a['use'] != 'benchmark_reference':
            raise ValueError('expected reference-only assets')
        path = args.benchmarks/'raw'/a['source_id']/a['revision']/a['file']
        receipt = json.loads(path.with_name(path.name+'.receipt.json').read_text())
        digest = sha(path)
        if (path.stat().st_size != a['bytes'] or digest != receipt['actual_sha256']
                or receipt['status'] != 'VERIFIED_DOWNLOAD' or (a['sha256'] and digest != a['sha256'])):
            raise ValueError('reference identity mismatch')
        assets.append({'source': a['source_id'], 'file': a['file'], 'revision': a['revision'], 'sha256': digest})
        for row_id, row in benchmark_rows(a['source_id'], path):
            references.append((a['source_id']+':'+a['file']+':'+row_id, a['source_id'], question(a['source_id'], row)))
    if not references:
        raise ValueError('empty reference index')
    index = CanonicalBenchmarkIndex(references)
    pins = {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), *sorted((ROOT/'sft/src').rglob('*.py'))]}
    parent_sha, lock_sha = sha(parent_path), sha(lock_path)
    args.out.mkdir(parents=True)
    counts, hit_cohorts = Counter(), Counter()
    status = {'status': 'SCANNING_ADDITIONAL_REFERENCES_NOT_TRAINING_RELEASE',
        'started_at': datetime.now(timezone.utc).isoformat(), 'source_pins': pins,
        'corpus_status_sha256': parent_sha, 'benchmark_lock_sha256': lock_sha,
        'benchmark_assets': assets, 'benchmark_counts': dict(index.counts)}
    def progress():
        publish(args.out/'audit_status.json', {**status, 'updated_at': datetime.now(timezone.utc).isoformat(),
            'counts': dict(counts), 'overlap_cohorts': dict(hit_cohorts)})
    progress()
    with (args.out/'overlaps.review-only.jsonl').open('x') as hits:
        for relative, entry in sorted(parent['outputs'].items()):
            path = args.corpus/relative
            if path.is_symlink() or not path.resolve().is_relative_to(args.corpus.resolve()):
                raise ValueError('unsafe corpus file')
            before = path.stat()
            rows, digest = 0, hashlib.sha256()
            with path.open('rb') as handle:
                for line in handle:
                    digest.update(line)
                    record = json.loads(line)
                    rows += 1
                    counts['records'] += 1
                    result = index.scan(record['messages'])
                    if result['status'] != 'NO_MATCH_UNDER_DECLARED_POLICY':
                        counts['review_required'] += 1
                        meta = record['metadata']
                        cohort = ('rl' if meta['use'].startswith('rl_') else 'sft')+'/'+record['split']+'/'+meta['source_id']
                        hit_cohorts[cohort] += 1
                        hits.write(json.dumps({'sample_id': record['sample_id'], 'file': relative,
                            'row': rows-1, 'cohort': cohort, 'overlap': result}, sort_keys=True)+'\n')
                    if counts['records'] % 5000 == 0:
                        hits.flush(); progress()
                        for line_status in Path('/proc/self/status').read_text().splitlines():
                            if line_status.startswith('VmRSS:') and int(line_status.split()[1]) > 5*1024**2:
                                raise MemoryError('benchmark audit exceeds5GiB RSS')
            after = path.stat()
            if (rows != entry['rows'] or digest.hexdigest() != entry['sha256'] or after.st_size != entry['bytes']
                    or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)):
                raise ValueError('corpus identity/count changed during audit')
            counts['files'] += 1
        hits.flush(); os.fsync(hits.fileno())
    if counts['records'] != sum(v['rows'] for v in parent['outputs'].values()):
        raise ValueError('total selected-pool count mismatch')
    if sha(parent_path) != parent_sha or sha(lock_path) != lock_sha or any(sha(ROOT/p) != v for p, v in pins.items()):
        raise ValueError('audit source/input identity changed')
    status.update(status='ADDITIONAL_BENCHMARK_OVERLAPS_REQUIRE_RECURATION_NOT_TRAINING_RELEASE'
        if counts['review_required'] else 'PASS_NO_ADDITIONAL_MATCH_UNDER_DECLARED_POLICY_NOT_TRAINING_RELEASE',
        output={'file': 'overlaps.review-only.jsonl', 'rows': counts['review_required'],
            'sha256': sha(args.out/'overlaps.review-only.jsonl')},
        scope='Full selected pool including user/assistant/reasoning fields; declared exact/canonical/multi-anchor policy only. Corpus and existing packs unchanged. Any new overlap requires a new curation/release; no semantic/paraphrase freedom or model benchmark-score claim.')
    progress()
    print(json.dumps({'status': status['status'], 'counts': dict(counts), 'overlap_cohorts': dict(hit_cohorts)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--benchmarks', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())

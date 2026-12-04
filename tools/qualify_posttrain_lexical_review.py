#!/usr/bin/env python3
"""Actual reference-text perturbation control, not semantic/model evaluation."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import sqlite3
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'), str(ROOT/'sft/src')]
from review_posttrain_near_duplicates import Config, NearIndex, normalize, shingles, jaccard, sha
from yuformer_sft.decontamination import benchmark_rows, question


def identity(value):
    return hashlib.sha256(value.encode()).hexdigest()


def main(args):
    overall_start = time.perf_counter()
    if args.out.exists() or args.scratch.exists():
        raise ValueError('immutable qualification attempt exists')
    state = json.loads((args.benchmarks/'download_status.json').read_text())
    lock_path = args.benchmarks/'source_assets.lock.json'
    lock_sha = sha(lock_path)
    lock = json.loads(lock_path.read_text())
    if state['status'] != 'VERIFIED_ALL_DOWNLOADS' or state['completed'] != len(lock['assets']):
        raise ValueError('reference acquisition incomplete')
    config = Config()
    eligible = {}
    screening = Counter()
    assets = []
    for a in lock['assets']:
        if a['kind'] != 'data':
            continue
        if a['source_id'] not in ('mmlu_eval', 'mmlu_pro_eval') or a['use'] != 'benchmark_reference':
            raise ValueError('unqualified reference source')
        path = args.benchmarks/'raw'/a['source_id']/a['revision']/a['file']
        before = path.stat()
        digest = sha(path)
        proof = json.loads(path.with_name(path.name+'.receipt.json').read_text())
        if (digest != proof['actual_sha256'] or (a['sha256'] and digest != a['sha256'])
                or path.stat().st_size != a['bytes'] or proof['status'] != 'VERIFIED_DOWNLOAD'):
            raise ValueError('reference integrity mismatch')
        assets.append({'source': a['source_id'], 'revision': a['revision'], 'file': a['file'], 'sha256': digest})
        for row, raw in benchmark_rows(a['source_id'], path):
            screening['reference_rows'] += 1
            text = question(a['source_id'], raw)
            body = normalize(text)
            if 80 <= len(body) and len(text.encode()) <= 32768:
                edited = text[:len(text)//2]+'#'+text[len(text)//2:]
                score = jaccard(shingles(body, config.shingle_size), shingles(normalize(edited), config.shingle_size))
                if score < config.threshold:
                    screening['local_edit_below_declared_jaccard_threshold'] += 1
                    continue
                eligible.setdefault(a['source_id'], {}).setdefault(identity(body),
                    (a['source_id']+':'+a['file']+':'+row, text))
            else:
                screening['outside_length_byte_budget'] += 1
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('reference asset changed during qualification')
    used, selected = set(), []
    for source, rows in sorted(eligible.items()):
        count = 0
        for body_id, (reference, body) in sorted(rows.items()):
            if body_id in used:
                continue
            used.add(body_id)
            selected.append((source, reference, body))
            count += 1
            if count == 500:
                break
        if count != 500:
            raise ValueError('not enough distinct reference controls')
    if len(selected) != 1000:
        raise ValueError('expected1000 controls')
    pins = {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__),
        ROOT/'tools/review_posttrain_near_duplicates.py', *sorted((ROOT/'sft/src').rglob('*.py'))]}
    args.out.mkdir(parents=True)
    args.scratch.mkdir(parents=True)
    index = NearIndex(args.scratch/'qualification_index.sqlite', config)
    before = time.perf_counter()
    sources = Counter()
    scores, missed, retrieved, eligible_pairs = [], [], 0, 0
    with (args.out/'reference_roster.jsonl').open('x') as roster:
        for source, reference, body in selected:
            sample = identity(reference+':original')
            index.add(sample, body, 'train', 'sft')
            sources[source] += 1
            roster.write(json.dumps({'source': source, 'reference': reference, 'sample_id': sample,
                'normalized_body_sha256': identity(normalize(body))}, sort_keys=True)+'\n')
    for source, reference, body in selected:
        # A deliberately local edit, not a semantic paraphrase or preserved
        # mathematical task. Exact Jaccard defines eligibility independently.
        offset = len(body)//2
        edited = body[:offset]+'#'+body[offset:]
        score = jaccard(shingles(normalize(body), config.shingle_size), shingles(normalize(edited), config.shingle_size))
        scores.append(score)
        edges, reason = index.add(identity(reference+':perturbed'), edited, 'test', 'sft')
        if score >= config.threshold:
            eligible_pairs += 1
            if any(edge['left'] == identity(reference+':original') for edge in edges):
                retrieved += 1
            else:
                missed.append({'reference': reference, 'jaccard': score, 'budget_reason': reason})
    index.close()
    if sha(lock_path) != lock_sha or any(sha(ROOT/p) != v for p, v in pins.items()):
        raise ValueError('qualification code changed')
    recall = retrieved/eligible_pairs if eligible_pairs else 0
    passed = eligible_pairs == 1000 and recall >= .98
    receipt = {'status': 'PASS_BOUNDED_LEXICAL_RETRIEVAL_CONTROL_NOT_TRAINING_RELEASE' if passed else 'FAIL_LEXICAL_RETRIEVAL_CONTROL',
        'checked_at': datetime.now(timezone.utc).isoformat(), 'config': asdict(config), 'source_pins': pins,
        'benchmark_assets': assets, 'source_lock_sha256': lock_sha, 'selected_per_source': dict(sources),
        'reference_screening_counts': dict(screening),
        'reference_roster_sha256': sha(args.out/'reference_roster.jsonl'), 'reference_controls': len(selected),
        'eligible_pairs': eligible_pairs, 'paired_neighbors_retrieved': retrieved, 'empirical_paired_recall': recall,
        'missed': missed, 'jaccard_min_median_max': [min(scores), statistics.median(scores), max(scores)],
        'elapsed_seconds': time.perf_counter()-before, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'elapsed_scope': 'Index insertion and paired-neighbor verification; excludes source SHA verification and reference screening',
        'total_qualification_seconds': time.perf_counter()-overall_start,
        'environment': {'python': sys.version.split()[0], 'numpy': np.__version__, 'sqlite': sqlite3.sqlite_version},
        'index_counts': dict(index.counts),
        'scope': '500 distinct frozen reference questions per source plus one-character synthetic edits; simulated train/test labels only, no model training. Empirical retrieval control for this set/seed, not million-scale performance, semantic duplicates, complete/paraphrase recall or production data admission.'}
    (args.out/'qualification.json').write_text(json.dumps(receipt, sort_keys=True, indent=2)+'\n')
    print(json.dumps({k: receipt[k] for k in ['status', 'reference_controls', 'eligible_pairs',
        'paired_neighbors_retrieved', 'empirical_paired_recall', 'jaccard_min_median_max', 'elapsed_seconds', 'peak_rss_kib']}), flush=True)
    if not passed:
        raise ValueError('retrieval control did not meet its declared criterion')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmarks', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    main(parser.parse_args())

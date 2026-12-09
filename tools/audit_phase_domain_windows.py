#!/usr/bin/env python3
"""Read-only domain census split at actual frozen 4K phase boundaries."""
import argparse
from bisect import bisect_right
import hashlib
from itertools import accumulate
import json
from pathlib import Path

import numpy as np

from audit_live_domain_windows import DOMAINS, bound_file, count_window, identity


def split_interval(begin, end, limits):
    if (type(begin) is not int or type(end) is not int or begin < 0 or end <= begin
            or not limits or any(type(n) is not int or n <= 0 for n in limits)
            or end > sum(limits)):
        raise ValueError('interval must lie inside positive integer phase populations')
    pieces, offset = [], 0
    for index, size in enumerate(limits):
        first, last = max(begin, offset), min(end, offset+size)
        if first < last:
            pieces.append((index, first-offset, last-offset))
        offset += size
    if sum(last-first for _, first, last in pieces) != end-begin:
        raise ValueError('phase split lost or duplicated samples')
    return pieces


def audit(root, review_path, steps):
    sources = {}

    def load(path):
        path = Path(path)
        if not path.is_absolute(): path = root/path
        raw = path.read_bytes()
        sources[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    review = load(review_path)
    runtime = load('data/runs/pretrain-final-1t-8gpu/run_identity.json')
    attempt = load('data/runs/pretrain-final-1t-8gpu/current_attempt.json')
    order, cursor = runtime['training_sample_order'], review['data_cursor_phase']
    limits = order['population_stage_samples']
    per_update, remainder = divmod(cursor['consumed_samples'], cursor['latest_native_step'])
    names = ('warmup', 'stable', 'anneal')
    if (review['attempt_id'] != attempt['attempt_id']
            or attempt['identity_sha256'] != runtime['identity_sha256']
            or len(limits) != 3 or cursor['frozen_sample_limits'] != limits
            or remainder or per_update != 1024 or order['block_samples'] != 8
            or cursor['phase_index'] != bisect_right(list(accumulate(limits)), cursor['consumed_samples']-1)
            or Path(cursor['stream']).name != names[cursor['phase_index']]+'.tokens.bin'
            or review['phase'] != ('warmup', 'stable', 'decay')[cursor['phase_index']]):
        raise ValueError('review does not close actual attempt, frozen phases and native cursor')
    if (len(steps) < 2 or any(type(s) is not int or s < 0 for s in steps)
            or steps != sorted(set(steps)) or steps[-1] > cursor['latest_native_step']):
        raise ValueError('requested update intervals are not completely consumed')
    assets = {}
    windows = []
    for first, last in zip(steps[:-1], steps[1:]):
        pieces = split_interval(first*per_update, last*per_update, limits)
        total_counts = np.zeros(len(DOMAINS), dtype=np.int64)
        expected_counts = np.zeros(len(DOMAINS), dtype=np.float64)
        segments = []
        for phase, begin, end in pieces:
            if phase not in assets:
                name = names[phase]
                proof = load(f'data/health/{name}-training-block-permutation.json')
                meta_path = f'data/token_streams/pretrain-1t/{name}.meta.json'
                meta = load(meta_path)
                artifact = order['artifacts'][phase]
                offset, population = artifact['source_sample_offset'], limits[phase]
                if (artifact['stage_index'] != phase or artifact['stage_sample_limit'] != population
                        or proof['stage_sample_limit'] != population or proof['block_samples'] != 8
                        or proof['block_tokens'] != 8*4096 or offset % 8
                        or proof['source_sample_offset'] != offset
                        or artifact['sha256'] != proof['permutation_sha256']
                        or runtime['dataset_id'] != proof['dataset_id']
                        or runtime['snapshot_id'] != proof['data_snapshot_id']
                        or runtime['streams'][phase]['meta_sha256'] != sources[meta_path]
                        or meta['doc_lengths']['sha256'] != proof['doc_lengths_sha256']
                        or meta['order_sha256'] != proof['source_order_sha256']
                        or set(proof['whole_domain_token_counts']) != set(DOMAINS)):
                    raise ValueError('phase count matrix does not close actual data and order')
                counts_path, order_path = root/proof['block_domain_tokens_file'], Path(artifact['file'])
                before_counts = bound_file(counts_path, proof['block_domain_tokens_sha256'])
                before_order = bound_file(order_path, artifact['sha256'])
                counts = np.load(counts_path, mmap_mode='r', allow_pickle=False)
                permutation = np.memmap(order_path, dtype='<u4', mode='r')
                if (counts.shape != (population//8, len(DOMAINS)) or counts.dtype != np.dtype('<i8')
                        or len(permutation) != len(counts) or order_path.stat().st_size != artifact['bytes']):
                    raise ValueError('phase array shape/dtype/byte geometry mismatch')
                whole = [proof['whole_domain_token_counts'][d] for d in DOMAINS]
                if any(type(v) is not int or v < 0 for v in whole) or sum(whole) != population*4096:
                    raise ValueError('phase reference does not close label population')
                assets[phase] = (counts, permutation, offset, np.asarray(whole, dtype=np.float64)/(population*4096),
                    counts_path, before_counts, order_path, before_order)
                sources[str(counts_path.relative_to(root))] = proof['block_domain_tokens_sha256']
                sources[str(order_path.relative_to(root))] = artifact['sha256']
            counts, permutation, offset, reference, *_ = assets[phase]
            if begin % 8 or end % 8:
                raise ValueError('phase segment ends in a partial causal block')
            values = count_window(counts, permutation, begin//8, end//8, source_first_block=offset//8)
            labels = (end-begin)*4096
            if int(values.sum()) != labels:
                raise ValueError('phase segment count does not close actual consumed labels')
            total_counts += values
            expected_counts += reference*labels
            segments.append({'phase_index': phase, 'phase': names[phase], 'phase_sample_range': [begin, end],
                'source_sample_offset': offset, 'training_labels': labels,
                'domain_labels': dict(zip(DOMAINS, map(int, values))),
                'phase_reference_domain_weights': dict(zip(DOMAINS, map(float, reference)))})
        total = (last-first)*per_update*4096
        if int(total_counts.sum()) != total:
            raise ValueError('cross-phase window does not close labels')
        weights, expected = total_counts/total, expected_counts/total
        windows.append({'after_step': first, 'through_step': last, 'training_labels': total,
            'segments': segments, 'domain_labels': dict(zip(DOMAINS, map(int, total_counts))),
            'domain_weights': dict(zip(DOMAINS, map(float, weights))),
            'label_weighted_phase_reference_weights': dict(zip(DOMAINS, map(float, expected))),
            'difference_from_label_weighted_phase_reference_percentage_points':
                dict(zip(DOMAINS, map(float, 100*(weights-expected))))})
    for counts, permutation, _, _, cp, cs, op, os in assets.values():
        if identity(cp.stat()) != cs or identity(op.stat()) != os:
            raise ValueError('phase asset changed while counting')
    return {'status': 'EXACT_READ_ONLY_PHASE_SPLIT_CONSUMED_DOMAIN_CENSUS',
        'reviewed_at': review['reviewed_at'], 'attempt_id': review['attempt_id'],
        'original_review_status': review['status'], 'sources_sha256': sources,
        'phase_boundary_update_indices': [n//per_update for n in accumulate(limits)], 'windows': windows,
        'scope': 'Actual4K consumed labels split by frozen native sample boundaries, SHA-bound matrices/permutations/source offsets. References weighted by actual segment labels, never a single stable reference for an anneal segment. No raw-token or weight scan, new mixing PASS, within-domain quality or causal explanation.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--steps', nargs='+', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve(), args.review, args.steps)
    with args.output.open('x') as handle:
        handle.write(json.dumps(result, sort_keys=True, indent=2)+'\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output),
                      'phase_boundary_update_indices': result['phase_boundary_update_indices']}))

#!/usr/bin/env python3
"""Independently scan packed labels, mapping and mixture; no training release."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import mmap
from pathlib import Path
import sqlite3
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'sft/src'))
from yuformer_sft.offline_dataset import PackedDataset, file_sha


def release_read_pages(dataset):
    # Clear only this reader's page-table residency. These are READ-ONLY mmap
    # views; MADV_DONTNEED does not evict the shared file page cache or rewrite
    # any bytes. Never use POSIX_FADV_DONTNEED on an active input here.
    for array in (dataset.tokens, dataset.targets):
        array._mmap.madvise(mmap.MADV_DONTNEED)


def audit(path, *, release_mmap_pages=False):
    dataset = PackedDataset(path)  # independently rehash all four binary files
    m = dataset.manifest
    if m['status'] != 'PACKED_CANDIDATE_NOT_TRAINING_RELEASE':
        raise ValueError('unexpected manifest status')
    for name, entry in m['audit_files'].items():
        asset = path.parent/name
        if asset.is_symlink() or asset.resolve().parent != path.parent.resolve():
            raise ValueError('audit asset must be a direct regular file')
        if asset.stat().st_size != entry['bytes'] or file_sha(asset) != entry['sha256']:
            raise ValueError('audit asset identity mismatch')
    counts = Counter()
    width = m['stored_width']
    for first in range(0, len(dataset), 256):
        tokens = np.array(dataset.tokens[first:first+256])
        targets = np.array(dataset.targets[first:first+256])
        valid = targets != -100
        if np.any(targets[valid] != tokens[valid]) or np.any(tokens > m['max_token_id']):
            raise ValueError('token/target mismatch or vocabulary violation')
        counts['assistant_targets'] += int(np.count_nonzero(valid[:, 1:]))
        for local in range(len(tokens)):
            index = first+local
            a, b = map(int, dataset.offsets[index:index+2])
            bounds = dataset.boundaries[a:b]
            if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != width or np.any(bounds[1:] <= bounds[:-1]):
                raise ValueError('invalid segment geometry')
            if np.any(targets[local, bounds[:-1]] != -100):
                raise ValueError('cross-conversation target leakage')
            positions = np.flatnonzero(valid[local])
            if len(positions):
                end = int(positions[-1])+1
                if tokens[local, end-1] != m['padding_id'] or np.any(tokens[local, end:] != m['padding_id']):
                    raise ValueError('assistant terminal EOS or padding mismatch')
                if end not in bounds:
                    raise ValueError('real-token ending lacks segment boundary')
                counts['real_tokens'] += end
                counts['real_packs'] += 1
                counts['records'] += len(bounds)-1-int(end < width)
            else:
                if np.any(tokens[local] != m['padding_id']) or list(bounds) != [0, width]:
                    raise ValueError('invalid padding-only pack')
                counts['padding_packs'] += 1
        if release_mmap_pages:
            release_read_pages(dataset)
    for key in ('assistant_targets', 'real_tokens', 'real_packs', 'padding_packs', 'records'):
        if counts[key] != m['counts'][key]:
            raise ValueError('actual packed count differs: '+key)
    if m['counts']['overlength_records'] or m['counts']['records'] > 2_000_000:
        raise ValueError('this bounded full-membership audit requires <=2M records and zero overflow')
    seen = set()
    with (path.parent/'pack_records.jsonl').open() as handle:
        for i, line in enumerate(handle):
            row = json.loads(line)
            if row['pack'] != i or row['padding_only'] != (i >= counts['real_packs']):
                raise ValueError('pack mapping order/padding mismatch')
            if row['padding_only'] != (not row['sample_ids']):
                raise ValueError('pack mapping has wrong padding membership')
            for identity in row['sample_ids']:
                if identity in seen or not isinstance(identity, str) or len(identity) != 64:
                    raise ValueError('duplicate or invalid mapped sample')
                seen.add(identity)
        if i+1 != len(dataset) or len(seen) != counts['records']:
            raise ValueError('mapping count mismatch')
    db = sqlite3.connect((path.parent/'sample_ids.sqlite').resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
    try:
        for identity, in db.execute('SELECT id FROM ids'):
            if identity not in seen:
                raise ValueError('source identity absent from mapping')
            seen.remove(identity)
    finally:
        db.close()
    if seen:
        raise ValueError('mapping identity absent from source index')
    source_totals = Counter()
    windows = []
    with (path.parent/'assistant_target_mix_windows.jsonl').open() as handle:
        for i, line in enumerate(handle):
            row = json.loads(line)
            n = row['assistant_targets']
            if row['window'] != i or n != sum(row['source_targets'].values()) or n <= 0:
                raise ValueError('mixture window accounting mismatch')
            if row['partial'] != (n < m['source_mix_window_assistant_targets']):
                raise ValueError('mixture partial flag mismatch')
            if windows and windows[-1]['partial']:
                raise ValueError('partial mixture window must be terminal')
            windows.append(row)
            source_totals.update(row['source_targets'])
    if len(windows) != m['source_mix_windows'] or dict(source_totals) != m['source_assistant_targets']:
        raise ValueError('mixture totals differ from packed labels')
    if sum(source_totals.values()) != counts['assistant_targets'] or sum(m['source_serialized_tokens'].values()) != counts['real_tokens']:
        raise ValueError('source token totals differ from actual pack counts')
    deciles = []
    for decile in range(10):
        part = windows[len(windows)*decile//10:len(windows)*(decile+1)//10]
        totals = Counter()
        for row in part:
            totals.update(row['source_targets'])
        total = sum(totals.values())
        deciles.append({'decile': decile, 'assistant_targets': total,
            'source_share': {k: v/total for k, v in sorted(totals.items())} if total else {}})
    return {'manifest_sha256': file_sha(path), 'split': m['split'], 'counts': dict(counts),
        'num_packs': len(dataset), 'source_assistant_targets': dict(source_totals),
        'source_mix_windows': len(windows), 'mixture_deciles': deciles,
        'serialized_token_occupancy': counts['real_tokens']/(len(dataset)*width),
        'assistant_loss_density': counts['assistant_targets']/(len(dataset)*m['seq_len']),
        'scope': 'Full artifact hashes, label/boundary/EOS geometry, unique mapping/source ID equality and mixture accounting; no answer semantics or ideal-mixture claim.'}


def main(args):
    if args.out.exists():
        raise ValueError('immutable audit receipt exists')
    results = [audit(path) for path in args.manifest]
    receipt = {'status': 'PASS_FULL_PACK_ACCOUNTING_NOT_TRAINING_RELEASE',
        'checked_at': datetime.now(timezone.utc).isoformat(), 'packs': results,
        'auditor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'remaining_gates': ['semantic/content and broader near-duplicate review', 'frozen token mixture and long/short replay',
            'actual full-size GPU forward/backward throughput and distributed recovery']}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    print(json.dumps({'status': receipt['status'], 'splits': len(results)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())

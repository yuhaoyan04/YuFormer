#!/usr/bin/env python3
"""Reencode every original curated conversation and compare exact packed spans."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'sft/src'), str(ROOT / 'tools')]
from audit_posttrain_packs import audit as accounting_audit, release_read_pages
from yuformer_sft.curated_reader import curated_records
from yuformer_sft.offline_dataset import PackedDataset, file_sha
from yuformer_sft.packing import chat_contract_sha256, encode_chat


def exact_origin(dataset, records, tokenizer):
    """Source order and exact tokens/labels, not equality to producer's own DB."""
    m = dataset.manifest
    if m['chat_contract_sha256'] != chat_contract_sha256():
        raise ValueError('packed chat semantics differ from source reencoder')
    records = iter(records)
    totals = Counter()
    source_targets = Counter()
    source_tokens = Counter()
    source_window = Counter()
    window_used = window_index = 0
    window_size = m['source_mix_window_assistant_targets']
    if type(window_size) is not int or window_size <= 0:
        raise ValueError('invalid source target window geometry')
    with (dataset.path.parent / 'pack_records.jsonl').open() as mapping, (dataset.path.parent / 'assistant_target_mix_windows.jsonl').open() as windows:
        def check_window(partial):
            nonlocal window_used, window_index, source_window
            line = next(windows, None)
            expected = {'window': window_index, 'assistant_targets': window_used,
                        'source_targets': dict(source_window), 'partial': partial}
            if line is None or json.loads(line) != expected:
                raise ValueError('source-derived ordered target window differs from pack')
            window_index += 1
            window_used = 0
            source_window = Counter()

        for index in range(len(dataset)):
            line = next(mapping, None)
            if line is None:
                raise ValueError('truncated packed sample mapping')
            row = json.loads(line)
            if row['pack'] != index:
                raise ValueError('mapping pack order differs')
            a, b = map(int, dataset.offsets[index:index+2])
            bounds = list(map(int, dataset.boundaries[a:b]))
            offset = 0
            expected_bounds = [0]
            for sample_id in row['sample_ids']:
                record = next(records, None)
                if record is None or sample_id != record['sample_id']:
                    raise ValueError('packed source sample identity/order differs from curated stream')
                meta = record['metadata']
                if record['split'] != m['split'] or meta['quality']['decision'] != 'candidate' or meta['use'].startswith('rl_'):
                    raise ValueError('original source record is not the declared SFT candidate split')
                encoded = encode_chat(record['messages'], tokenizer)
                length = len(encoded.input_ids)
                targets = sum(t != -100 for t in encoded.labels[1:])
                if meta['token_count'] != length or meta['assistant_target_tokens'] != targets:
                    raise ValueError('original source metadata count differs from fresh encoding')
                end = offset + length
                if end > m['stored_width']:
                    raise ValueError('source conversation crosses pack boundary')
                if not np.array_equal(dataset.tokens[index, offset:end], encoded.input_ids):
                    raise ValueError('packed input payload differs from actual source encoding')
                if not np.array_equal(dataset.targets[index, offset:end], encoded.labels):
                    raise ValueError('packed assistant labels differ from actual source encoding')
                expected_bounds.append(end)
                offset = end
                source = meta['source_id']
                source_targets[source] += targets
                source_tokens[source] += length
                totals.update(records=1, real_tokens=length, assistant_targets=targets)
                remaining = targets
                while remaining:
                    take = min(remaining, window_size - window_used)
                    source_window[source] += take
                    window_used += take
                    remaining -= take
                    if window_used == window_size:
                        check_window(False)
            if offset < m['stored_width']:
                expected_bounds.append(m['stored_width'])
            if bounds != expected_bounds:
                raise ValueError('source conversation lengths differ from packed boundaries')
            if row['padding_only'] != (offset == 0):
                raise ValueError('source-derived padding membership differs')
            if np.any(dataset.tokens[index, offset:] != m['padding_id']) or np.any(dataset.targets[index, offset:] != -100):
                raise ValueError('packed padding differs from source-derived end')
            if (index + 1) % 256 == 0 or index + 1 == len(dataset):
                release_read_pages(dataset)
        if next(mapping, None) is not None or next(records, None) is not None:
            raise ValueError('extra packed mapping or unconsumed source records')
        if window_used:
            check_window(True)
        if next(windows, None) is not None:
            raise ValueError('extra source target windows')
    if dict(source_targets) != m['source_assistant_targets'] or dict(source_tokens) != m['source_serialized_tokens']:
        raise ValueError('source-derived token totals differ')
    if any(totals[k] != m['counts'][k] for k in totals) or window_index != m['source_mix_windows']:
        raise ValueError('source-derived final counts differ')
    return {'counts': dict(totals), 'source_assistant_targets': dict(source_targets),
            'source_serialized_tokens': dict(source_tokens), 'source_target_windows': window_index,
            'scope': 'Every original curated record freshly encoded; exact ordered IDs, input/label spans, whole-conversation boundaries, padding and source target windows. Shared frozen chat encoder definition is reused, not a second independent tokenizer implementation.'}


def audit_origin(manifest_path, corpus, tokenizer, tokenizer_sha256):
    before = manifest_path.read_bytes()
    manifest = json.loads(before)
    source_path = corpus / 'curation_status.json'
    source_before = source_path.read_bytes()
    source = json.loads(source_before)
    identity = manifest['input_identity']
    if identity['curation_status_sha256'] != hashlib.sha256(source_before).hexdigest():
        raise ValueError('pack does not bind the actual curated source manifest')
    if tokenizer_sha256 != manifest['tokenizer_sha256'] or tokenizer_sha256 != source['tokenizer_sha256']:
        raise ValueError('source/pack/final tokenizer mismatch')
    if identity['stage'] not in ('8k', '32k') or manifest['seq_len'] != {'8k': 8192, '32k': 32768}[identity['stage']] or identity['split'] != manifest['split']:
        raise ValueError('natural-stage baseline context/split mismatch')
    accounting = accounting_audit(manifest_path, release_mmap_pages=True)
    # Rehash again before mmap reading: prior accounting is not a lifetime
    # ownership/immutability proof. All relevant stats are checked after scan.
    dataset = PackedDataset(manifest_path)
    paths = [manifest_path.parent / e['path'] for e in manifest['files'].values()]
    paths += [manifest_path.parent / name for name in manifest['audit_files']]
    paths += [corpus / name for name in source['outputs'] if name.startswith(f"sft/{identity['stage']}/{manifest['split']}/")]
    def stat(path):
        s = path.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    stats = {str(p): stat(p) for p in paths}
    result = exact_origin(dataset, curated_records(corpus, branch='sft', stage=identity['stage'], split=manifest['split']), tokenizer)
    if manifest_path.read_bytes() != before or source_path.read_bytes() != source_before:
        raise ValueError('source/pack manifest changed during origin audit')
    if any(stat(Path(p)) != value for p, value in stats.items()):
        raise ValueError('source/pack asset changed during origin audit')
    return {'manifest_sha256': hashlib.sha256(before).hexdigest(), 'curation_status_sha256': hashlib.sha256(source_before).hexdigest(),
            'tokenizer_sha256': tokenizer_sha256, 'stage': identity['stage'], 'split': manifest['split'],
            'full_binary_accounting': accounting, 'fresh_source_reencoding': result}


def main(args):
    os.nice(max(0, 15 - os.getpriority(os.PRIO_PROCESS, 0)))
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('OMP_NUM_THREADS') != '1' or os.environ.get('OPENBLAS_NUM_THREADS') != '1':
        raise ValueError('CPU-only single-thread audit environment required')
    from tokenizers import Tokenizer
    tokenizer_sha = file_sha(args.tokenizer)
    result = audit_origin(args.manifest, args.corpus, Tokenizer.from_file(str(args.tokenizer)), tokenizer_sha)
    receipt = {'status': 'PASS_FULL_PACK_ACCOUNTING_AND_EVERY_SOURCE_REENCODING_NOT_TRAINING_RELEASE',
               'checked_at': datetime.now(timezone.utc).isoformat(), 'result': result,
               'source_pins': {str(p): file_sha(p) for p in [Path(__file__), ROOT / 'tools/audit_posttrain_packs.py',
                   *[ROOT / 'sft/src/yuformer_sft' / (n + '.py') for n in ['__init__', 'data_contract', 'curated_reader', 'offline_dataset', 'packing']]]},
               'remaining_gates': ['whole-record target-token recipe and 32K short replay', 'scientific/content quality and final data release',
                                   'complete PT context/capability/resource handoff and full-size GPU SFT/RL qualification']}
    with args.out.open('x') as handle:
        handle.write(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
    print(json.dumps({'status': receipt['status'], 'stage': result['stage'], 'split': result['split'],
                      'counts': result['fresh_source_reencoding']['counts']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'corpus', 'tokenizer', 'out'):
        p.add_argument('--' + name, required=True, type=Path)
    main(p.parse_args())

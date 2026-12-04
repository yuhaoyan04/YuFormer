#!/usr/bin/env python3
"""Full pinned-shard metadata inventory; language tags do not certify quality."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main(args):
    if args.out.exists():
        raise ValueError('immutable inventory exists')
    lock_path = args.acquisition/'source_assets.lock.json'
    lock = json.loads(lock_path.read_text())
    state = json.loads((args.acquisition/'download_status.json').read_text())
    if (state['status'] != 'VERIFIED_ALL_DOWNLOADS' or state['completed'] != len(lock['assets'])
            or state['total'] != len(lock['assets']) or state.get('errors')):
        raise ValueError('source acquisition is incomplete')
    identities = {lock_path: sha(lock_path)}
    profiles = {}
    for a in lock['assets']:
        path = args.acquisition/'raw'/a['source_id']/a['revision']/a['file']
        if path.is_symlink() or not path.resolve().is_relative_to(args.acquisition.resolve()/'raw'):
            raise ValueError('unsafe source path')
        receipt = json.loads(path.with_name(path.name+'.receipt.json').read_text())
        digest = sha(path)
        if (path.stat().st_size != a['bytes'] or receipt['status'] != 'VERIFIED_DOWNLOAD'
                or receipt['actual_sha256'] != digest or (a['sha256'] and a['sha256'] != digest)
                or receipt['source_id'] != a['source_id'] or receipt['revision'] != a['revision']):
            raise ValueError('source identity mismatch')
        if a['kind'] != 'data':
            continue
        before = path.stat()
        profile = profiles.setdefault(a['source_id'], {'rows': 0, 'languages': Counter(),
            'upstream_subsources': Counter(), 'ability_labels': Counter(), 'null_labels': Counter(), 'assets': []})
        file_rows = 0
        parquet = pq.ParquetFile(path)
        if not {'label', 'langdetect', 'source'}.issubset(parquet.schema_arrow.names):
            raise ValueError('unqualified metadata columns')
        for batch in parquet.iter_batches(batch_size=2048, columns=['label', 'langdetect', 'source'], use_threads=False):
            for r in batch.to_pylist():
                profile['rows'] += 1
                file_rows += 1
                profile['languages'][str(r['langdetect'])] += 1
                profile['upstream_subsources'][str(r['source'])] += 1
                for key, value in (r['label'] or {}).items():
                    if value is None:
                        profile['null_labels'][key] += 1
                    elif isinstance(value, list) and all(isinstance(v, str) for v in value):
                        profile['ability_labels'].update(key+'/'+v for v in value)
                    else:
                        raise ValueError('unqualified label value')
        after = path.stat()
        if file_rows != parquet.metadata.num_rows or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('source count or stability mismatch')
        profile['assets'].append({'file': a['file'], 'sha256': digest, 'rows': file_rows,
            'repo': a['repo'], 'revision': a['revision'], 'license': a['license']})
    if not profiles or any(not p['rows'] for p in profiles.values()):
        raise ValueError('empty inventory')
    if any(sha(p) != digest for p, digest in identities.items()):
        raise ValueError('source lock changed')
    receipt = {'status': 'PASS_FULL_PINNED_METADATA_INVENTORY_NOT_QUALITY_OR_RELEASE',
        'checked_at': datetime.now(timezone.utc).isoformat(), 'source_lock_sha256': identities[lock_path],
        'profiler_sha256': sha(Path(__file__)), 'pyarrow_version': __import__('pyarrow').__version__,
        'profiles': profiles,
        'scope': 'Full raw metadata projection and byte SHA audit; upstream language/ability tags are unverified row counts. No assistant token-mixture, answer semantics or benchmark decontamination certification. Labels can overlap.'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    print(json.dumps({k: {'rows': p['rows'], 'languages': p['languages'],
        'subsource_count': len(p['upstream_subsources'])} for k, p in profiles.items()}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acquisition', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())

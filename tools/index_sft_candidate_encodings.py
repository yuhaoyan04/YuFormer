#!/usr/bin/env python3
"""Index original SFT train metadata against already origin-audited pack spans."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import sqlite3
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'sft/src'), str(ROOT / 'tools')]
from profile_curated_supervision import DIMENSIONS, record_metrics, sha, stamp
from yuformer_sft.curated_reader import curated_records


def direct_asset(directory, name, entry):
    path = directory / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != directory.resolve():
        raise ValueError('encoded index asset must be a direct regular file')
    if path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
        raise ValueError('encoded mapping/boundary asset differs from audited manifest')
    return path


def build_index(corpus, baselines, out, proof, profile, *, rss_limit=1 << 30, extra_pins=None, admission=None):
    corpus, baselines, out = map(Path, (corpus, baselines, out))
    if out.exists():
        raise ValueError('immutable record index output already exists')
    source_path = corpus / 'curation_status.json'
    source_sha = sha(source_path)
    source = json.loads(source_path.read_text())
    expected_groups = {tuple(row[k] for k in DIMENSIONS): Counter({k: row[k] for k in
        ['rows', 'serialized_or_prompt_tokens', 'assistant_target_tokens', 'assistant_text_characters',
         'assistant_basic_cjk_characters', 'explicit_reasoning_characters']})
        for row in profile['groups'] if row['branch'] == 'sft' and row['split'] == 'train'}
    if len(expected_groups) != sum(row['branch'] == 'sft' and row['split'] == 'train' for row in profile['groups']):
        raise ValueError('duplicate profile groups')
    groups = defaultdict(Counter)
    totals = Counter()
    source_stats = {str(corpus / name): stamp(corpus / name) for name in source['outputs']
                    if name.startswith('sft/') and '/train/' in name}
    out.mkdir(parents=True)
    database = out / 'candidate_encodings.sqlite'
    db = sqlite3.connect(database)
    db.execute('PRAGMA cache_size=-32768')
    db.execute('PRAGMA temp_store=FILE')
    db.execute('PRAGMA mmap_size=0')
    db.execute('PRAGMA threads=0')
    db.execute('''CREATE TABLE candidates(
        sample_id TEXT PRIMARY KEY, stage TEXT NOT NULL, source TEXT NOT NULL,
        task TEXT NOT NULL, language TEXT NOT NULL, reasoning INTEGER NOT NULL,
        cjk_band TEXT NOT NULL, license_cohort TEXT NOT NULL,
        assistant_targets INTEGER NOT NULL, serialized_tokens INTEGER NOT NULL,
        shuffle_key TEXT NOT NULL UNIQUE, source_record_sha256 TEXT NOT NULL,
        pack INTEGER NOT NULL, span_start INTEGER NOT NULL, span_end INTEGER NOT NULL)''')
    stages = {}
    try:
        for stage in ('8k', '32k'):
            directory = baselines / (stage + '_train')
            manifest_path = directory / 'manifest.json'
            manifest_sha = sha(manifest_path)
            if manifest_sha != proof['stages'][stage + '_train']['manifest_sha256']:
                raise ValueError('baseline manifest differs from completed source audit')
            manifest = json.loads(manifest_path.read_text())
            if (manifest['status'] != 'PACKED_CANDIDATE_NOT_TRAINING_RELEASE' or manifest['split'] != 'train'
                    or manifest['schema_version'] != 'yuformer-sft-packs-v1'
                    or manifest['seq_len'] != {'8k': 8192, '32k': 32768}[stage]
                    or manifest['stored_width'] != manifest['seq_len'] + 1
                    or manifest['input_identity']['stage'] != stage
                    or manifest['input_identity']['curation_status_sha256'] != source_sha
                    or manifest['tokenizer_sha256'] != source['tokenizer_sha256']
                    or manifest['tokenizer_sha256'] != profile['tokenizer_sha256']):
                raise ValueError('original source/tokenizer/stage identity mismatch')
            mapping_path = direct_asset(directory, 'pack_records.jsonl', manifest['audit_files']['pack_records.jsonl'])
            bounds_path = direct_asset(directory, manifest['files']['boundaries']['path'], manifest['files']['boundaries'])
            offsets_path = direct_asset(directory, manifest['files']['offsets']['path'], manifest['files']['offsets'])
            asset_stats = {str(p): stamp(p) for p in [manifest_path, mapping_path, bounds_path, offsets_path]}
            bounds = np.memmap(bounds_path, dtype='<u4', mode='r')
            offsets = np.memmap(offsets_path, dtype='<u8', mode='r')
            if len(offsets) != manifest['num_packs'] + 1 or offsets[0] != 0 or offsets[-1] != len(bounds):
                raise ValueError('invalid audited span index geometry')
            records = iter(curated_records(corpus, branch='sft', stage=stage, split='train'))
            counts = Counter()
            with mapping_path.open('rb') as handle:
                for pack in range(manifest['num_packs']):
                    raw = handle.readline((1 << 20) + 1)
                    if len(raw) > 1 << 20 or not raw:
                        raise ValueError('mapping line truncated or exceeds1MiB')
                    mapping = json.loads(raw)
                    if mapping['pack'] != pack or mapping['padding_only'] != (not mapping['sample_ids']):
                        raise ValueError('mapping pack identity/padding mismatch')
                    a, b = map(int, offsets[pack:pack + 2])
                    actual_bounds = list(map(int, bounds[a:b]))
                    expected_bounds = [0]
                    for identity in mapping['sample_ids']:
                        record = next(records, None)
                        if record is None or identity != record['sample_id']:
                            raise ValueError('original record identity/order differs from encoded map')
                        meta = record['metadata']
                        key, metrics = record_metrics(record, f"sft/{stage}/train/{meta['source_id']}/source.jsonl")
                        start = expected_bounds[-1]
                        end = start + metrics['serialized_or_prompt_tokens']
                        expected_bounds.append(end)
                        if end > manifest['stored_width']:
                            raise ValueError('original conversation spans beyond pack width')
                        if any(not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v)
                               for v in (identity, meta['curation']['shuffle_key'], meta['curation']['source_record_sha256'])):
                            raise ValueError('invalid source sample/shuffle identity')
                        try:
                            db.execute('INSERT INTO candidates VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                (identity, stage, key[3], key[4], key[5], int(key[6]), key[7], key[8],
                                 metrics['assistant_target_tokens'], metrics['serialized_or_prompt_tokens'],
                                 meta['curation']['shuffle_key'], meta['curation']['source_record_sha256'],
                                 pack, start, end))
                        except sqlite3.IntegrityError:
                            raise ValueError('duplicate original identity or independent shuffle key') from None
                        groups[key].update(metrics)
                        counts.update(rows=1, serialized_tokens=metrics['serialized_or_prompt_tokens'], assistant_targets=metrics['assistant_target_tokens'])
                        if len(groups) > 20000 or totals['rows'] + counts['rows'] > 2000000:
                            raise MemoryError('record-index row/group budget exceeded')
                        if counts['rows'] % 1000 == 0:
                            db.commit()
                            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > rss_limit:
                                raise MemoryError('encoding record index exceeds declared peak RSS budget')
                    if expected_bounds[-1] < manifest['stored_width']:
                        expected_bounds.append(manifest['stored_width'])
                    if actual_bounds != expected_bounds:
                        raise ValueError('original conversation counts/lengths differ from encoded spans')
                if handle.read(1) or next(records, None) is not None:
                    raise ValueError('extra mapping or original source record')
            for key, target in [('rows', 'records'), ('serialized_tokens', 'real_tokens'), ('assistant_targets', 'assistant_targets')]:
                if counts[key] != manifest['counts'][target]:
                    raise ValueError('indexed original record totals differ from encoded manifest')
            if any(stamp(Path(p)) != value for p, value in asset_stats.items()):
                raise ValueError('encoded metadata changed while indexing')
            totals.update(counts)
            stages[stage] = {'counts': dict(counts), 'manifest_sha256': manifest_sha}
            del bounds, offsets
        if dict(groups) != expected_groups:
            raise ValueError('record index does not reconcile with full supervision profile')
        if sha(source_path) != source_sha or any(stamp(Path(p)) != value for p, value in source_stats.items()):
            raise ValueError('original source changed while indexing')
        db.execute('CREATE INDEX group_order ON candidates(stage,source,task,language,shuffle_key)')
        db.commit()
    finally:
        db.close()
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > rss_limit:
        raise MemoryError('encoding record index exceeds declared peak RSS budget')
    if extra_pins and any(sha(Path(p)) != value for p, value in extra_pins.items()):
        raise ValueError('record-index implementation or inputs changed before completion')
    result = {'status': 'INDEXED_ORIGIN_AUDITED_SFT_TRAIN_RECORDS_NOT_RECIPE_OR_RELEASE',
              'checked_at': datetime.now(timezone.utc).isoformat(), 'counts': dict(totals), 'stages': stages,
              'curation_status_sha256': source_sha, 'database': {'path': str(database), 'bytes': database.stat().st_size, 'sha256': sha(database)},
              'maximum_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'source_pins': extra_pins or {}, 'memory_admission': admission,
              'final_recipe_frozen': False, 'final_data_release_issued': False,
              'token_arrays_reencoded_or_loaded': False,
              'scope': 'All original SFT train metadata joined to previously origin-audited exact pack spans; metadata maps/boundaries rehashed, profile groups and original cohort SHA checked. Large token/label arrays not scanned here: they must be rehashed at actual future repack use. No heldout/RL records, sampling recipe, quality or GPU release.'}
    with (out / 'index_status.json').open('x') as handle:
        handle.write(json.dumps(result, sort_keys=True, indent=2) + '\n')
    return result


def main(args):
    os.nice(max(0, 15 - os.getpriority(os.PRIO_PROCESS, 0)))
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('OMP_NUM_THREADS') != '1' or os.environ.get('OPENBLAS_NUM_THREADS') != '1':
        raise ValueError('CPU-only single-thread preparation required')
    spec = importlib.util.spec_from_file_location('original_registry_memory', ROOT / 'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    admission = guard.headroom(json.loads(args.memory_config.read_text()))
    if not admission['admitted']:
        raise RuntimeError('original raw16/effective32GiB memory guard refused record index')
    scratch = Path(os.environ['YUFORMER_POSTTRAIN_SCRATCH']).resolve()
    if not args.out.resolve().is_relative_to(scratch) or args.out.is_symlink():
        raise ValueError('record index must use declared local scratch root')
    import subprocess
    if subprocess.check_output(['stat', '-f', '-c', '%T', str(scratch)], text=True).strip() in ('nfs', 'nfs4', 'cifs', 'smb2'):
        raise ValueError('SQLite record index requires local filesystem')
    proof = json.loads(args.complete_proof.read_text())
    if (proof['status'] != 'ACTUAL_ALL_SIX_FULL_SFT_REENCODING_AND_ORIGINAL_SOURCE_BINARY_AUDITS_PASS_NOT_RECIPE_OR_RELEASE'
            or proof['actual_outer_exitcodes'] != {'generator': 0, 'source_auditor': 0} or len(proof['stages']) != 6):
        raise ValueError('actual complete six-stage source proof required')
    dependencies = [Path(__file__), ROOT / 'tools/profile_curated_supervision.py',
                    *[ROOT / 'sft/src/yuformer_sft' / (name + '.py') for name in ['__init__', 'data_contract', 'packing', 'curated_reader']],
                    ROOT / 'sft/scripts/orchestrate_posttrain_cpu_pipeline.py', args.memory_config,
                    args.complete_proof, args.profile, args.corpus / 'curation_status.json']
    pins = {str(p): sha(p) for p in dependencies}
    result = build_index(args.corpus, args.baselines, args.out, proof, json.loads(args.profile.read_text()), extra_pins=pins, admission=admission)
    print(json.dumps({'status': result['status'], 'counts': result['counts'], 'source_pins': pins, 'memory_admission': admission}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'baselines', 'complete-proof', 'profile', 'memory-config', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    main(parser.parse_args())

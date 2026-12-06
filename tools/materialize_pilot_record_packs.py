#!/usr/bin/env python3
"""Pack experimental whole-record phases and independently reencode their origin."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import heapq
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'sft/src'), str(ROOT / 'tools')]
from closed_sqlite_input import connect_closed_database
from profile_curated_supervision import record_metrics, sha, stamp
from select_sft_pilot_records import FIELDS, check_constraints, summarize
from yuformer_sft.curated_reader import curated_records
from yuformer_sft.offline_dataset import build_packs

SELECTED = 'SELECTED_EXPERIMENTAL_WHOLE_RECORD_PHASES_NOT_RECIPE_OR_RELEASE'
PRODUCED = 'PACKED_EXPERIMENTAL_WHOLE_RECORD_PHASE_NOT_RECIPE_OR_RELEASE'
AUDITED = 'PASS_EXPERIMENTAL_PHASE_ACCOUNTING_AND_EVERY_SOURCE_REENCODING_NOT_RELEASE'
CONTEXT = {'8k': 8192, '32k': 32768}


def selected_records(corpus, db, phase):
    if phase not in CONTEXT:
        raise ValueError('unknown experimental phase')
    stages = ('8k',) if phase == '8k' else ('8k', '32k')
    streams = [curated_records(corpus, branch='sft', stage=s, split='train') for s in stages]
    records = heapq.merge(*streams, key=lambda r: r['metadata']['curation']['shuffle_key'])
    query = db.execute('SELECT ' + ','.join(FIELDS) + ' FROM selections WHERE phase=? ORDER BY shuffle_key', (phase,))
    try:
        wanted = next(query, None)
        if wanted is None:
            raise ValueError('empty selected phase')
        previous = None
        for record in records:
            meta = record['metadata']
            order = meta['curation']['shuffle_key']
            if previous is not None and order <= previous:
                raise ValueError('mixed original stream is not strictly shuffle ordered')
            previous = order
            if wanted is None or order < wanted[10]:
                continue
            if order > wanted[10]:
                raise ValueError('selected identity missing from original train source')
            stage = meta['selected_curriculum']
            key, metrics = record_metrics(record, f"sft/{stage}/train/{meta['source_id']}/source.jsonl")
            original = (record['sample_id'], stage, key[3], key[4], key[5], int(key[6]), key[7], key[8],
                        metrics['assistant_target_tokens'], metrics['serialized_or_prompt_tokens'], order,
                        meta['curation']['source_record_sha256'])
            if tuple(wanted[:12]) != original:
                raise ValueError('selected metadata differs from original source projection')
            if phase == '8k' and stage != '8k':
                raise ValueError('long original conversation in short phase')
            yield record
            wanted = next(query, None)
        if wanted is not None:
            raise ValueError('unconsumed selected identity absent from original source')
    finally:
        query.close()
        records.close()
        for stream in streams:
            stream.close()


class TargetWindows:
    """Record-conditioned target weights; deliberately not exact language tokens."""
    def __init__(self, path, width=1048576):
        self.handle = Path(path).open('x')
        self.width, self.used, self.index = width, 0, 0
        self.groups = defaultdict(Counter)
        self.total = 0

    def wrap(self, records):
        try:
            for record in records:
                meta = record['metadata']
                remaining = meta['assistant_target_tokens']
                labels = {'source': meta['source_id'], 'task': meta['task'], 'metadata_language': meta['language'],
                          'original_stage': meta['selected_curriculum']}
                while remaining:
                    take = min(remaining, self.width - self.used)
                    for field, value in labels.items():
                        self.groups[field][value] += take
                    remaining -= take
                    self.used += take
                    self.total += take
                    if self.used == self.width:
                        self.flush(False)
                yield record
            self.flush(True)
        finally:
            if hasattr(records, 'close'):
                records.close()

    def flush(self, partial):
        if self.used:
            self.handle.write(json.dumps({'window': self.index, 'assistant_targets': self.used,
                'partial': partial, 'record_conditioned_targets': dict(self.groups)}, sort_keys=True) + '\n')
            self.index += 1
            self.used = 0
            self.groups = defaultdict(Counter)

    def close(self):
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()


def bind_inputs(selection_path, index_path, corpus, tokenizer_path, phase):
    selection, index = (json.loads(p.read_text()) for p in (selection_path, index_path))
    source_path = corpus / 'curation_status.json'
    source = json.loads(source_path.read_text())
    if (phase not in CONTEXT or selection['status'] != SELECTED
            or index['status'] != 'INDEXED_ORIGIN_AUDITED_SFT_TRAIN_RECORDS_NOT_RECIPE_OR_RELEASE'
            or source['status'] != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'
            or index['curation_status_sha256'] != sha(source_path)
            or source['tokenizer_sha256'] != sha(tokenizer_path)):
        raise ValueError('selection/index/original source/final tokenizer identity mismatch')
    expected = {str(index_path): sha(index_path), str(Path(index['database']['path']).absolute()): index['database']['sha256']}
    if selection['input_pins'] != expected or selection['cross_phase_duplicate_records'] != 0:
        raise ValueError('selection does not bind original encoding registry or has phase repeats')
    # Registry identity is inherited, not reopened or claimed freshly scanned.
    inputs = {str(p): sha(p) for p in (selection_path, index_path, source_path, tokenizer_path)}
    db = connect_closed_database(selection['database']['path'], selection['database']['sha256'], inputs)
    try:
        actual = summarize(db)
        if actual != selection['summary']:
            raise ValueError('actual selection summary differs from terminal proof')
        check_constraints(actual, selection['spec'])
        if db.execute('SELECT count(*) FROM selections WHERE phase NOT IN (\'8k\',\'32k\') OR stage NOT IN (\'8k\',\'32k\') OR (phase=\'8k\' AND stage!=\'8k\')').fetchone()[0]:
            raise ValueError('invalid original stage or phase assignment')
        if not 0 < db.execute('SELECT count(*) FROM selections').fetchone()[0] <= 2000000:
            raise ValueError('selected row budget exceeded')
        if db.execute('SELECT count(*) FROM (SELECT shuffle_key FROM selections GROUP BY shuffle_key HAVING count(*)!=1)').fetchone()[0]:
            raise ValueError('duplicate selected training shuffle')
        if db.execute('SELECT count(*) FROM (SELECT sample_id FROM selections GROUP BY sample_id HAVING count(*)!=1)').fetchone()[0]:
            raise ValueError('duplicate selected sample across phases')
    except BaseException:
        db.close()
        raise
    paths = [corpus / n for n in source['outputs'] if n.startswith('sft/') and '/train/' in n]
    return selection, db, inputs, {str(p): stamp(p) for p in paths}


def expected_identity(selection, inputs, phase, selection_path, index_path, corpus):
    return {'kind': 'whole_record_experimental_phase', 'variant': selection['spec']['name'], 'phase': phase,
        'split': 'train', 'curation_status_sha256': inputs[str(corpus / 'curation_status.json')],
        'selection_status_sha256': inputs[str(selection_path)], 'encoding_index_status_sha256': inputs[str(index_path)],
        'selection_database_sha256': selection['database']['sha256'],
        'short_origin_in_long': 'distinct original short examples, no sample repeated across phases',
        'training_order': 'global original independent shuffle_key', 'final_recipe_frozen': False}


def compare_counts(manifest, expected):
    for actual, original in [('records', 'rows'), ('assistant_targets', 'assistant_targets'), ('real_tokens', 'serialized_tokens')]:
        if manifest['counts'][actual] != expected[original]:
            raise ValueError('packed whole-record totals differ from selected phase')
    if (manifest['counts']['overlength_records'] or manifest['alignment_packs'] != 128
            or manifest['num_packs'] % 128 or manifest['source_assistant_targets'] != expected['source_targets']):
        raise ValueError('overflow, global update alignment or source targets differ')


def run(args, *, tokenizer=None, admission=None):
    from tokenizers import Tokenizer
    selection, db, inputs, stats = bind_inputs(args.selection, args.index, args.corpus, args.tokenizer, args.phase)
    paths = [Path(__file__), args.memory_config, ROOT / 'sft/scripts/orchestrate_posttrain_cpu_pipeline.py',
        ROOT / 'tools/closed_sqlite_input.py', ROOT / 'tools/profile_curated_supervision.py',
        ROOT / 'tools/select_sft_pilot_records.py', ROOT / 'tools/plan_supervision_token_budget.py',
        ROOT / 'tools/audit_posttrain_packs.py', ROOT / 'tools/audit_candidate_pack_origin.py',
        *[ROOT / 'sft/src/yuformer_sft' / (n + '.py') for n in ['__init__', 'data_contract', 'curated_reader', 'offline_dataset', 'packing']]]
    pins = {str(p): sha(p) for p in paths}
    identity = expected_identity(selection, inputs, args.phase, args.selection, args.index, args.corpus)
    tokenizer = tokenizer or Tokenizer.from_file(str(args.tokenizer))
    receipt_name = 'materialization_status.json' if args.mode == 'produce' else 'origin_audit_status.json'
    receipt_path = args.out / receipt_name
    window_path = args.out / ('metadata_target_windows.jsonl' if args.mode == 'produce' else 'origin_metadata_target_windows.jsonl')
    windows = records = None
    try:
        if args.mode == 'produce':
            if args.out.exists():
                raise ValueError('immutable phase output already exists')
            args.out.mkdir(parents=True)
        elif not args.out.is_dir() or receipt_path.exists():
            raise ValueError('missing phase output or immutable audit receipt exists')
        windows = TargetWindows(window_path)
        records = windows.wrap(selected_records(args.corpus, db, args.phase))
        manifest_path = args.out / 'packs/manifest.json'
        if args.mode == 'produce':
            manifest = build_packs(records, manifest_path.parent, tokenizer=tokenizer,
                tokenizer_sha256=inputs[str(args.tokenizer)], input_identity=identity,
                seq_len=CONTEXT[args.phase], alignment_packs=128, split='train')
            compare_counts(manifest, selection['summary'][args.phase])
            result = {'counts': manifest['counts'], 'num_packs': manifest['num_packs']}
        else:
            from audit_candidate_pack_origin import exact_origin
            from audit_posttrain_packs import audit
            from yuformer_sft.offline_dataset import PackedDataset
            producer_path = args.out / 'materialization_status.json'
            producer = json.loads(producer_path.read_text())
            inputs[str(producer_path)] = sha(producer_path)
            if producer['status'] != PRODUCED or producer['identity'] != identity or producer['manifest_sha256'] != sha(manifest_path):
                raise ValueError('producer proof differs from bound phase selection or manifest')
            manifest = json.loads(manifest_path.read_text())
            if (manifest['input_identity'] != identity or manifest['tokenizer_sha256'] != inputs[str(args.tokenizer)]
                    or manifest['seq_len'] != CONTEXT[args.phase] or manifest['split'] != 'train'):
                raise ValueError('packed experimental phase identity/geometry mismatch')
            compare_counts(manifest, selection['summary'][args.phase])
            assets = [manifest_path, *[manifest_path.parent / e['path'] for e in manifest['files'].values()],
                      *[manifest_path.parent / n for n in manifest['audit_files']]]
            stats.update({str(p): stamp(p) for p in assets})
            accounting = audit(manifest_path, release_mmap_pages=True)
            origin = exact_origin(PackedDataset(manifest_path), records, tokenizer)
            result = {'full_binary_accounting': accounting, 'fresh_original_source_reencoding': origin}
        windows.close()
        if windows.total != selection['summary'][args.phase]['assistant_targets']:
            raise ValueError('metadata target windows differ from actual selected targets')
        if args.mode == 'audit':
            original_window = args.out / 'metadata_target_windows.jsonl'
            if sha(original_window) != producer['metadata_target_windows']['sha256'] or sha(original_window) != sha(window_path):
                raise ValueError('source-derived metadata target windows differ from producer')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > args.rss_limit:
            raise MemoryError('whole-record phase exceeds RSS budget')
    finally:
        if records is not None:
            records.close()
        if windows is not None and not windows.handle.closed:
            windows.close()
        db.close()
    if any(sha(Path(p)) != h for p, h in {**pins, **inputs}.items()) or any(stamp(Path(p)) != s for p, s in stats.items()):
        raise ValueError('phase source/code/input/packed asset changed before terminal proof')
    result = {'status': PRODUCED if args.mode == 'produce' else AUDITED, 'checked_at': datetime.now(timezone.utc).isoformat(),
        'identity': identity, 'manifest_sha256': sha(manifest_path), 'result': result,
        'metadata_target_windows': {'path': str(window_path), 'sha256': sha(window_path), 'windows': windows.index,
            'assistant_targets': windows.total, 'interpretation': 'whole-record metadata-conditioned target weights, not exact language/code tokens; global phase constraints, per-window observational only'},
        'maximum_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'source_pins': pins, 'input_pins': inputs, 'memory_admission': admission,
        'final_recipe_frozen': False, 'final_data_release_issued': False}
    with receipt_path.open('x') as handle:
        handle.write(json.dumps(result, sort_keys=True, indent=2) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    return result


def main(args):
    os.nice(max(0, 15 - os.getpriority(os.PRIO_PROCESS, 0)))
    if any(os.environ.get(k) != v for k, v in [('CUDA_VISIBLE_DEVICES', ''), ('OMP_NUM_THREADS', '1'), ('OPENBLAS_NUM_THREADS', '1')]):
        raise ValueError('explicit CPU-only single-thread environment required')
    spec = importlib.util.spec_from_file_location('phase_original_guard', ROOT / 'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    admission = guard.headroom(json.loads(args.memory_config.read_text()))
    if not admission['admitted']:
        raise RuntimeError('original raw16/effective32GiB memory guard refused phase packing/audit')
    scratch = Path(os.environ['YUFORMER_POSTTRAIN_SCRATCH']).absolute()
    if any(p.is_symlink() for p in (args.out, *args.out.parents)) or not args.out.absolute().is_relative_to(scratch):
        raise ValueError('phase output requires declared local scratch without aliases')
    import subprocess
    if subprocess.check_output(['stat', '-f', '-c', '%T', str(scratch)], text=True).strip() in ('nfs', 'nfs4', 'cifs', 'smb2'):
        raise ValueError('phase SQLite output requires local filesystem')
    result = run(args, admission=admission)
    print(json.dumps({'status': result['status'], 'phase': args.phase, 'memory_admission': admission,
                      'assistant_targets': result['metadata_target_windows']['assistant_targets']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['produce', 'audit'], required=True)
    for name in ('selection', 'index', 'corpus', 'tokenizer', 'out', 'memory-config'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--phase', choices=CONTEXT, required=True)
    parser.add_argument('--rss-limit', type=int, default=3 << 30)
    main(parser.parse_args())

#!/usr/bin/env python3
"""Review science outputs against the original13 and authorized GPQA/HLE.

An isolated instance of the qualified science auditor retains its original
closed-source, whole-file, duplicate-ID and resource controls. References stay
private. New output is review-only, never a dataset or training release.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'sft/src'))
sys.path.insert(0, str(ROOT/'tools'))
from yuformer_sft.canonical_benchmarks import CanonicalBenchmarkIndex
from yuformer_sft.decontamination import benchmark_rows, question
from yuformer_sft.governance import stable_hash
from stream_jsonl_questions import iter_question_rows

FIELDS = {'gsm8k_eval': 'question', 'math500_eval': 'problem', 'humaneval_eval': 'prompt',
          'ifeval_eval': 'prompt', 'ceval_eval': 'question', 'cmmlu_eval': 'Question',
          'hellaswag_eval': 'ctx', 'arc_eval': 'question', 'apps_eval': 'question',
          'mbpp_eval': 'text', 'taco_eval': 'question', 'mmlu_eval': 'question',
          'mmlu_pro_eval': 'question'}
MAX_REFERENCES = 1000000
MAX_TEXT_BYTES = 128 << 20
MAX_QUESTION_BYTES = 1 << 20


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class CombinedIndex:
    def __init__(self, *indexes):
        self.indexes = indexes
        self.counts = sum((Counter(i.counts) for i in indexes), Counter())
        self.too_short = sum(i.too_short for i in indexes)

    def scan(self, messages):
        hits = [i.scan(messages) for i in self.indexes]
        hits = [h for h in hits if h['status'] != 'NO_MATCH_UNDER_DECLARED_POLICY']
        if not hits:
            return {'status': 'NO_MATCH_UNDER_DECLARED_POLICY', 'references': []}
        if len(hits) == 1:
            return hits[0]
        budget = any('BUDGET' in h['status'] for h in hits)
        return {'status': 'REVIEW_COMBINED_BENCHMARK_MATCH_BUDGET' if budget else
                         'REVIEW_COMBINED_DECLARED_BENCHMARK_OVERLAP',
                'references': sorted({r for h in hits for r in h['references']})[:32]}


def reference_rows(source, path):
    """Project only question fields; no native prebuffer across row groups."""
    if source not in FIELDS:
        raise ValueError('unsupported declared benchmark source')
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        options = dict(pre_buffer=False, memory_map=False, buffer_size=1 << 20)
        field = FIELDS[source]
        with pq.ParquetFile(path, **options) as footer:
            if field not in footer.schema_arrow.names:
                raise ValueError('missing benchmark question column')
            sizes = [footer.metadata.row_group(i).num_rows for i in range(footer.num_row_groups)]
            expected = footer.metadata.num_rows
        offset = 0
        for group, size in enumerate(sizes):
            count = 0
            with pq.ParquetFile(path, **options) as reader:
                for batch in reader.iter_batches(row_groups=[group], columns=[field], batch_size=4, use_threads=False):
                    for row in batch.to_pylist():
                        yield str(offset), row
                        offset += 1
                        count += 1
                    del batch
            if count != size:
                raise ValueError('benchmark row-group count mismatch')
        if offset != expected:
            raise ValueError('benchmark footer count mismatch')
    elif path.suffix == '.jsonl':
        yield from iter_question_rows(path, FIELDS[source])
    else:
        yield from benchmark_rows(source, path)


def original_references(root, acquisitions, expected_sources, io):
    if not acquisitions or len(set(acquisitions)) != len(acquisitions):
        raise ValueError('nonempty distinct benchmark acquisitions required')
    references, kinds, pins, seen_assets = [], {}, {}, set()
    text_bytes = 0
    counts = Counter()
    for relative in acquisitions:
        directory = io.safe_file(root, relative)
        state_path, lock_path = directory/'download_status.json', directory/'source_assets.lock.json'
        state, lock = json.loads(state_path.read_text()), json.loads(lock_path.read_text())
        if (state['status'] != 'VERIFIED_ALL_DOWNLOADS'
                or any(type(state[k]) is not int for k in ('completed', 'total'))
                or state['completed'] != len(lock['assets'])
                or state['total'] != len(lock['assets'])):
            raise ValueError('declared reference acquisition incomplete')
        pins.update({str(p): io.sha(p) for p in (state_path, lock_path)})
        for asset in lock['assets']:
            if asset['kind'] != 'data':
                continue
            source, revision = asset['source_id'], asset['revision']
            if (source not in expected_sources or source not in FIELDS
                    or asset['use'] not in ('benchmark_reference', 'decontamination_only')
                    or not isinstance(revision, str)
                    or len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision)):
                raise ValueError('reference source/revision/use mismatch')
            key = (asset['repo'], revision, asset['file'])
            if key in seen_assets:
                raise ValueError('duplicate declared benchmark asset')
            seen_assets.add(key)
            path = io.safe_file(directory/'raw'/source/revision, asset['file'])
            receipt_path = path.with_name(path.name+'.receipt.json')
            receipt = json.loads(receipt_path.read_text())
            before = io.stamp(path)
            fingerprint = io.sha(path)
            if (receipt['status'] != 'VERIFIED_DOWNLOAD' or type(asset['bytes']) is not int
                    or path.stat().st_size != asset['bytes']
                    or fingerprint != receipt['actual_sha256']
                    or (asset['sha256'] and fingerprint != asset['sha256'])):
                raise ValueError('reference receipt/bytes/SHA mismatch')
            pins[str(path)], pins[str(receipt_path)] = fingerprint, io.sha(receipt_path)
            for row_id, row in reference_rows(source, path):
                text = row['question'] if source == 'taco_eval' else question(source, row)
                if not isinstance(text, str) or not text.strip() or len(text.encode()) > MAX_QUESTION_BYTES:
                    raise ValueError('benchmark question empty/nontext/over1MiB')
                text_bytes += len(text.encode())
                if text_bytes > MAX_TEXT_BYTES or len(references) >= MAX_REFERENCES:
                    raise MemoryError('declared reference index text/row budget exceeded')
                identifier = stable_hash(['declared-heldout-reference-v1', *key, source, row_id,
                                          hashlib.sha256(text.encode()).hexdigest()])
                if identifier in kinds:
                    raise ValueError('duplicate declared reference identity')
                references.append((identifier, source, text)); kinds[identifier] = 'question'; counts[source] += 1
                if len(references) % 1024 == 0:
                    io.rss_guard()
            if io.stamp(path) != before:
                raise ValueError('reference changed while parsing')
    if set(counts) != set(expected_sources):
        raise ValueError('missing or unexpected declared benchmark source')
    index = CanonicalBenchmarkIndex(references)
    io.rss_guard()
    return index, kinds, pins


def configure(auditor, root, config_path):
    config = json.loads(config_path.read_text())
    if set(config['expected_original_sources']) != set(FIELDS):
        raise ValueError('all original13 benchmark sources are required')
    original = auditor.reference_index

    def combined(catalog):
        science, kinds, kind_counts, pins = original(catalog)
        previous, extra, declared_pins = original_references(root, config['benchmark_acquisitions'],
                                                            set(FIELDS), auditor.io)
        if set(kinds) & set(extra):
            raise ValueError('reference identity collision between catalogs')
        kinds = {**kinds, **extra}
        counts = Counter(kind_counts); counts['question'] += len(extra)
        pins.update(declared_pins)
        pins.update({str(p): auditor.io.sha(p) for p in (
            Path(__file__).resolve(), ROOT/'tools/stream_jsonl_questions.py', config_path)})
        return CombinedIndex(previous, science), kinds, dict(counts), pins

    auditor.reference_index = combined
    return config


def disjoint_inputs(targets, origins):
    for target in targets:
        for origin in origins:
            a, b = target.resolve(), origin.resolve()
            if a.is_relative_to(b) or b.is_relative_to(a):
                raise ValueError('new audit output/scratch must be disjoint from original references')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--catalog', required=True, type=Path)
    p.add_argument('--corpus', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--scratch', required=True, type=Path)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('explicit hidden CUDA required')
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    policy = module('all_reference_memory_policy', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    admission = policy.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not admission['admitted']:
        raise RuntimeError('original raw16/effective32GiB memory guard refused all-reference audit')
    auditor = module('isolated_all_reference_science_auditor', ROOT/'tools/audit_science_benchmark_overlaps.py')
    config = configure(auditor, ROOT, args.config.resolve())
    disjoint_inputs((args.out, args.scratch),
                    [auditor.io.safe_file(ROOT, p) for p in config['benchmark_acquisitions']])
    result = auditor.audit(args.catalog, args.corpus, args.out, args.scratch, kind='science_source')
    if set(result['reference_counts']) != set(FIELDS) | {'gpqa_eval', 'hle_eval'}:
        raise ValueError('actual audit did not cover all15 declared reference sources')
    result.update(status='ALL_DECLARED_BENCHMARK_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE',
        original_auditor_status='SCIENCE_BENCHMARK_REVIEW_COMPUTED_NOT_TRAINING_RELEASE',
        memory_admission=admission,
        scope='Full retained science outputs, original13 benchmark sources plus authorized GPQA/HLE '
              'stems/revisions/canaries under declared text matching. Image-containing references remain '
              'text-only. Review overlays require family quarantine and independent new selected-data '
              'audit. No semantic/pixel completeness, raw rejected-teacher coverage, benchmark scores '
              'or data/pack/training/GPU release. Original source and inner audit receipt retained.')
    auditor.io.atomic(args.out/'all_reference_status.json', result)
    print(json.dumps({'status': result['status'], 'counts': result['counts'],
                      'reference_counts': result['reference_counts']}), flush=True)


if __name__ == '__main__':
    main()

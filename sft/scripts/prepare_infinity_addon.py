#!/usr/bin/env python3
"""Pinned Infinity adapter with review-only short prompts; never a release."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'sft/scripts'), str(ROOT/'sft/src')]
import prepare_posttrain_corpus as base

REVISION = 'bddc39a8feadbd679c30623197f4e736b7e75b48'
SUBSETS = {'0625': ('infinity', 7), '7M_core': ('infinity_core', 15), 'Gen': ('infinity_gen', 15)}


def source_quality(record):
    from yuformer_sft.governance import quality
    decision, reasons = quality(record)
    if decision == 'drop' and set(reasons) == {'too_short_prompt'}:
        return 'review', ['short_prompt_requires_language_context_review']
    return decision, reasons


def main(args):
    import pyarrow.parquet as pq
    from jsonschema import Draft202012Validator
    if args.out.exists():
        raise ValueError('immutable preparation attempt already exists')
    state_path = args.acquisition/'download_status.json'
    lock_path = args.acquisition/'source_assets.lock.json'
    schema_path = ROOT/'sft/schemas/posttrain.schema.json'
    state = json.loads(state_path.read_text())
    subset = getattr(args, 'subset', '0625')
    source_id, shards = SUBSETS[subset]
    roster = json.loads(lock_path.read_text())['assets']
    assets = [a for a in roster if a['source_id'] == source_id]
    files = {f'{subset}/train-{i:05d}-of-{shards:05d}.parquet' for i in range(shards)}
    if (state['status'] != 'VERIFIED_ALL_DOWNLOADS' or state['completed'] != len(roster)
            or state['total'] != len(roster) or state.get('errors')):
        raise ValueError('entire pinned source acquisition must be verified')
    if (len(assets) != shards+1 or {a['file'] for a in assets if a['kind'] == 'data'} != files
            or [(a['file'], a['kind']) for a in assets if a['kind'] != 'data'] != [('README.md', 'provenance')]):
        raise ValueError('unexpected pinned source roster')
    expected_rows = 0
    for a in assets:
        if (a['source_id'], a['repo'], a['revision'], a['license'], a['use']) != (
                source_id, 'BAAI/Infinity-Instruct', REVISION, 'cc-by-sa-4.0', 'sft_bilingual'):
            raise ValueError('unqualified Infinity identity/license')
        path = args.acquisition/'raw'/a['source_id']/a['revision']/a['file']
        receipt = json.loads(path.with_name(path.name+'.receipt.json').read_text())
        digest = base.sha(path)
        if (path.is_symlink() or path.stat().st_size != a['bytes'] or (a['sha256'] and digest != a['sha256'])
                or receipt['status'] != 'VERIFIED_DOWNLOAD' or receipt['actual_sha256'] != digest
                or receipt['revision'] != a['revision'] or receipt['source_id'] != a['source_id']):
            raise ValueError('source asset/receipt changed')
        if a['kind'] == 'data':
            expected_rows += pq.ParquetFile(path).metadata.num_rows
    if expected_rows < 1:
        raise ValueError('empty Infinity source')
    dependencies = [Path(__file__).resolve(), ROOT/'sft/scripts/prepare_posttrain_corpus.py', schema_path,
        *[ROOT/'sft/src/yuformer_sft'/name for name in ('__init__.py', 'governance.py', 'packing.py', 'data_contract.py')]]
    pins = {str(p.relative_to(ROOT)): base.sha(p) for p in dependencies}
    identities = {p: base.sha(p) for p in (lock_path, state_path, args.tokenizer)}
    validator = Draft202012Validator(json.loads(schema_path.read_text()))
    args.out.mkdir(parents=True)
    owner = (args.out/'source.lock').open('x')
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    original_atomic, original_quality, original_adapt = base.atomic, base.quality, base.adapt

    def adapt_variant(raw, asset, row):
        # Dialogue semantics are the already qualified Infinity adapter; keep
        # the variant as a distinct source cohort and retain upstream metadata.
        record = original_adapt(raw, {**asset, 'source_id': 'infinity'}, row)
        record['metadata']['source_id'] = source_id
        record['metadata']['source_subset'] = subset
        record['metadata']['adapter_transformations'] = ['qualified_infinity_adapter_with_distinct_variant_source_id']
        return record

    def publish(path, value):
        if any(base.sha(ROOT/p) != digest for p, digest in pins.items()):
            raise ValueError('source implementation changed during preparation')
        if any(base.sha(p) != digest for p, digest in identities.items()):
            raise ValueError('source/tokenizer contract changed')
        value = {**value, 'source_pins': pins, 'source_subset': subset, 'expected_parquet_rows': expected_rows,
            'quality_policy': 'sole_length_drop_to_review_no_automatic_promotion'}
        if value['status'] == 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE':
            counts = value['counts']
            decisions = sum(counts.get('decision_'+key, 0) for key in ('candidate', 'review', 'drop'))
            if counts['source_rows'] != expected_rows or decisions + counts.get('adapter_review', 0) != expected_rows:
                raise ValueError('source row/decision accounting mismatch')
            audited = 0
            for entry in value['outputs'].values():
                output = args.out/entry['file']
                rows = 0
                with output.open('r+') as handle:
                    for line in handle:
                        validator.validate(json.loads(line)); rows += 1
                    handle.flush(); os.fsync(handle.fileno())
                if rows != entry['rows'] or base.sha(output) != entry['sha256']:
                    raise ValueError('output schema/row/hash audit failed')
                audited += rows
            value['full_output_schema_audited_rows'] = audited
            value['license_scope'] = 'CC-BY-SA-4.0 source attribution/share-alike cohort retained; no Apache relabeling'
        original_atomic(path, value)

    base.atomic, base.quality = publish, source_quality
    if subset != '0625':
        base.adapt = adapt_variant
    try:
        base.main(argparse.Namespace(acquisition=args.acquisition, out=args.out,
            tokenizer=args.tokenizer, source_id=source_id, lineage_stage='infinity_source_prepare'))
    finally:
        base.atomic, base.quality, base.adapt = original_atomic, original_quality, original_adapt
        owner.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acquisition', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--tokenizer', required=True, type=Path)
    parser.add_argument('--subset', choices=sorted(SUBSETS), default='0625')
    main(parser.parse_args())

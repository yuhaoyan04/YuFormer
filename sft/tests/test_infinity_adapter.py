import argparse
import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from yuformer_sft.packing import REQUIRED_SPECIAL_TOKENS

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('infinity_adapter', ROOT/'sft/scripts/prepare_infinity_addon.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path, subset='0625'):
    acquisition = tmp_path/'acquisition'
    source_id, shards = module.SUBSETS[subset]
    directory = acquisition/'raw'/source_id/module.REVISION
    directory.mkdir(parents=True)
    assets = []
    for i in range(shards+1):
        name = f'{subset}/train-{i:05d}-of-{shards:05d}.parquet' if i < shards else 'README.md'
        path = directory/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if i < shards:
            prompt = '写一本玄幻小说' if i == 0 else f'Explain sorting algorithm variant number {i}.'
            rows = [{'conversations': [{'from': 'human', 'value': prompt}, {'from': 'gpt', 'value': 'A detailed answer.'}],
                'id': str(i), 'langdetect': 'zh' if i == 0 else 'en'}]
            pq.write_table(pa.Table.from_pylist(rows), path)
        else:
            path.write_text('Pinned provenance')
        digest = module.base.sha(path)
        a = {'source_id': source_id, 'repo': 'BAAI/Infinity-Instruct', 'revision': module.REVISION,
            'license': 'cc-by-sa-4.0', 'use': 'sft_bilingual', 'file': name, 'bytes': path.stat().st_size,
            'sha256': digest if i < shards else None, 'kind': 'data' if i < shards else 'provenance'}
        assets.append(a)
        path.with_name(path.name+'.receipt.json').write_text(json.dumps({**a, 'status': 'VERIFIED_DOWNLOAD', 'actual_sha256': digest}))
    (acquisition/'download_status.json').write_text(json.dumps({'status': 'VERIFIED_ALL_DOWNLOADS', 'completed': shards+1, 'total': shards+1}))
    (acquisition/'source_assets.lock.json').write_text(json.dumps({'assets': assets}))
    vocab = {s: i for i, s in enumerate([*REQUIRED_SPECIAL_TOKENS, '[UNK]', 'user', 'assistant'])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(t, special=True) for t in REQUIRED_SPECIAL_TOKENS])
    token_path = tmp_path/'tokenizer.json'
    tokenizer.save(str(token_path))
    return argparse.Namespace(acquisition=acquisition, out=tmp_path/'prepared', tokenizer=token_path, subset=subset)


def test_real_parquet_adapter_full_accounting_license_schema_and_short_review(tmp_path):
    args = fixture(tmp_path)
    original = module.base.quality
    module.main(args)
    assert module.base.quality is original
    state = json.loads((args.out/'preparation_status.json').read_text())
    from yuformer_sft.source_lineage import validate_embedded
    binding = validate_embedded(ROOT, state, expected_stage='infinity_source_prepare')
    assert 'sft/scripts/prepare_infinity_addon.py' in binding['implementation_files']
    assert state['expected_parquet_rows'] == state['counts']['source_rows'] == state['full_output_schema_audited_rows'] == 7
    assert state['counts']['decision_candidate'] == 6 and state['counts']['decision_review'] == 1
    assert state['quality_policy'] == 'sole_length_drop_to_review_no_automatic_promotion'
    records = [json.loads(line) for path in args.out.glob('sft.*.jsonl') for line in path.read_text().splitlines()]
    assert all(r['license'] == 'cc-by-sa-4.0' and r['metadata']['upstream_metadata']['id'] for r in records)
    assert all(module.base.sha(ROOT/p) == digest for p, digest in state['source_pins'].items())
    with pytest.raises(ValueError, match='immutable'):
        module.main(args)


@pytest.mark.parametrize('fault', ['incomplete', 'license', 'changed_file', 'missing_shard'])
def test_incomplete_changed_or_wrong_license_source_never_publishes(tmp_path, fault):
    args = fixture(tmp_path)
    lock_path = args.acquisition/'source_assets.lock.json'
    lock = json.loads(lock_path.read_text())
    if fault == 'incomplete':
        (args.acquisition/'download_status.json').write_text(json.dumps({'status': 'DOWNLOAD_INCOMPLETE'}))
    elif fault == 'license':
        lock['assets'][0]['license'] = 'apache-2.0'
    elif fault == 'missing_shard':
        lock['assets'].pop(0)
    else:
        a = lock['assets'][0]
        (args.acquisition/'raw/infinity'/a['revision']/a['file']).write_bytes(b'corrupted')
    lock_path.write_text(json.dumps(lock))
    with pytest.raises(ValueError):
        module.main(args)
    assert not (args.out/'preparation_status.json').exists()


@pytest.mark.parametrize('subset', ['7M_core', 'Gen'])
def test_variants_keep_distinct_source_cohorts_and_upstream_labels(tmp_path, subset):
    args = fixture(tmp_path, subset)
    original = module.base.adapt
    module.main(args)
    assert module.base.adapt is original
    state = json.loads((args.out/'preparation_status.json').read_text())
    assert state['source_subset'] == subset and state['expected_parquet_rows'] == 15
    from yuformer_sft.source_lineage import validate_embedded
    binding = validate_embedded(ROOT, state, expected_stage='infinity_source_prepare')
    assert 'sft/scripts/prepare_infinity_addon.py' in binding['implementation_files']
    assert state['counts']['decision_candidate'] == 14 and state['counts']['decision_review'] == 1
    records = [json.loads(line) for path in args.out.glob('sft.*.jsonl') for line in path.read_text().splitlines()]
    assert len(records) == 15 and all(r['metadata']['source_id'] == module.SUBSETS[subset][0] for r in records)
    assert all(r['metadata']['source_subset'] == subset and r['metadata']['source_file'].startswith(subset+'/') for r in records)

import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'sft/src'), str(ROOT / 'sft/tests'), str(ROOT / 'tools')]
from test_packing import FixtureTokenizer
from yuformer_sft.packing import encode_chat

spec = importlib.util.spec_from_file_location('pilot_packs_tests', ROOT / 'tools/materialize_pilot_record_packs.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.fixture
def assets(tmp_path):
    corpus = tmp_path / 'corpus'
    corpus.mkdir()
    tok = FixtureTokenizer()
    tokenizer = tmp_path / 'tokenizer.json'
    tokenizer.write_text('fixture tokenizer identity only; actual injected fixture is used')
    rows = []
    # Stage concatenation would produce 1,3,5,2,4; global merge must interleave.
    for i in range(1, 6):
        stage = '8k' if i % 2 else '32k'
        record = {'schema_version': 'yuformer-posttrain-v2', 'sample_id': hashlib.sha256(str(i).encode()).hexdigest(),
            'split': 'train', 'messages': [{'role': 'user', 'content': 'Q' + str(i)}, {'role': 'assistant', 'content': '答案' + str(i)}],
            'metadata': {'source_id': 'source', 'selected_curriculum': stage,
                'use': 'sft', 'task': 'math', 'language': 'zh', 'quality': {'decision': 'candidate'},
                'curation': {'shuffle_key': f'{i:064x}', 'source_record_sha256': hashlib.sha256(('raw' + str(i)).encode()).hexdigest(), 'license_cohort': 'MIT'}}}
        encoded = encode_chat(record['messages'], tok)
        record['metadata'].update(token_count=len(encoded.input_ids), assistant_target_tokens=sum(t != -100 for t in encoded.labels[1:]))
        rows.append(record)
    outputs = {}
    for stage in ('8k', '32k'):
        path = corpus / f'sft/{stage}/train/source/part.jsonl'
        path.parent.mkdir(parents=True)
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows if r['metadata']['selected_curriculum'] == stage))
        outputs[str(path.relative_to(corpus))] = {'rows': sum(r['metadata']['selected_curriculum'] == stage for r in rows), 'bytes': path.stat().st_size, 'sha256': m.sha(path)}
    (corpus / 'curation_status.json').write_text(json.dumps({'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE', 'outputs': outputs, 'tokenizer_sha256': m.sha(tokenizer)}))
    registry = tmp_path / 'registry.sqlite'
    registry.write_bytes(b'identity placeholder; not reopened in phase packing')
    index = tmp_path / 'index_status.json'
    index.write_text(json.dumps({'status': 'INDEXED_ORIGIN_AUDITED_SFT_TRAIN_RECORDS_NOT_RECIPE_OR_RELEASE', 'curation_status_sha256': m.sha(corpus / 'curation_status.json'), 'database': {'path': str(registry), 'sha256': m.sha(registry)}}))
    database = tmp_path / 'selected.sqlite'
    db = sqlite3.connect(database)
    db.execute('CREATE TABLE selections(phase TEXT, sample_id TEXT PRIMARY KEY, stage TEXT, source TEXT, task TEXT, language TEXT, reasoning INTEGER, cjk_band TEXT, license_cohort TEXT, assistant_targets INTEGER, serialized_tokens INTEGER, shuffle_key TEXT, source_record_sha256 TEXT, pack INTEGER, span_start INTEGER, span_end INTEGER)')
    for i, r in enumerate(rows):
        meta = r['metadata']
        key, counts = m.record_metrics(r, f"sft/{meta['selected_curriculum']}/train/source/part.jsonl")
        db.execute('INSERT INTO selections VALUES(' + ','.join('?' for _ in range(16)) + ')',
            ('8k' if i == 0 else '32k', r['sample_id'], meta['selected_curriculum'], key[3], key[4], key[5], int(key[6]), key[7], key[8], counts['assistant_target_tokens'], counts['serialized_or_prompt_tokens'], meta['curation']['shuffle_key'], meta['curation']['source_record_sha256'], i, 0, meta['token_count']))
    db.commit()
    summary = m.summarize(db)
    db.close()
    total = sum(v['assistant_targets'] for v in summary.values())
    policy = dict(name='toy', mode='natural_bucket_proportions', target_budget=total,
        long_phase_target_fraction=summary['32k']['assistant_targets'] / total,
        long_phase_short_target_fraction=summary['32k']['stage_targets']['8k'] / summary['32k']['assistant_targets'],
        minimum_budget_fill_fraction=1, phase_target_fraction_tolerance=1e-8, short_target_fraction_tolerance=1e-8)
    selection = tmp_path / 'selection_status.json'
    selection.write_text(json.dumps({'status': m.SELECTED, 'spec': policy, 'summary': summary, 'cross_phase_duplicate_records': 0,
        'input_pins': {str(index): m.sha(index), str(registry): m.sha(registry)},
        'database': {'path': str(database), 'sha256': m.sha(database)}}))
    args = SimpleNamespace(mode='produce', selection=selection, index=index, corpus=corpus, tokenizer=tokenizer,
        phase='32k', out=tmp_path / 'out', memory_config=ROOT / 'sft/configs/posttrain_cpu_pipeline_v2.json', rss_limit=3 << 30)
    return args, tok, rows


def change_selection(args, edit):
    d = json.loads(args.selection.read_text())
    edit(d)
    args.selection.write_text(json.dumps(d))


def test_complete_mixed_phase_reencodes_originals_and_aligns_full_updates(assets):
    args, tok, rows = assets
    produced = m.run(args, tokenizer=tok)
    manifest = json.loads((args.out / 'packs/manifest.json').read_text())
    ids = [identity for line in (args.out / 'packs/pack_records.jsonl').read_text().splitlines() for identity in json.loads(line)['sample_ids']]
    assert ids == [r['sample_id'] for r in rows[1:]]
    assert manifest['alignment_packs'] == 128 and manifest['num_packs'] == 128
    assert manifest['counts']['overlength_records'] == 0
    assert produced['status'] == m.PRODUCED
    args.mode = 'audit'
    audited = m.run(args, tokenizer=tok)
    assert audited['status'] == m.AUDITED and not audited['final_data_release_issued']
    assert audited['result']['fresh_original_source_reencoding']['counts']['records'] == 4
    assert audited['metadata_target_windows']['sha256'] == produced['metadata_target_windows']['sha256']
    assert rows[2]['metadata']['selected_curriculum'] == '8k'


def test_stage_concatenation_mapping_even_if_self_consistently_rebound_is_rejected(assets):
    args, tok, _ = assets
    m.run(args, tokenizer=tok)
    path = args.out / 'packs/pack_records.jsonl'
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    lines[0]['sample_ids'][0], lines[0]['sample_ids'][1] = lines[0]['sample_ids'][1], lines[0]['sample_ids'][0]
    path.write_text(''.join(json.dumps(l) + '\n' for l in lines))
    manifest_path = args.out / 'packs/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['audit_files'][path.name].update(bytes=path.stat().st_size, sha256=m.sha(path))
    manifest_path.write_text(json.dumps(manifest))
    producer = args.out / 'materialization_status.json'
    proof = json.loads(producer.read_text())
    proof['manifest_sha256'] = m.sha(manifest_path)
    producer.write_text(json.dumps(proof))
    args.mode = 'audit'
    with pytest.raises(ValueError, match='identity/order differs'):
        m.run(args, tokenizer=tok)
    assert not (args.out / 'origin_audit_status.json').exists()
    proof = json.loads(args.selection.read_text())
    db = m.connect_closed_database(proof['database']['path'], proof['database']['sha256'], {})
    db.close()


@pytest.mark.parametrize('field', ['source_record_sha256', 'assistant_targets', 'shuffle_key'])
def test_self_rebound_selection_projection_is_checked_against_original_source(assets, field):
    args, tok, _ = assets
    d = json.loads(args.selection.read_text())
    db = sqlite3.connect(d['database']['path'])
    value = 99 if field == 'assistant_targets' else 'f' * 64
    db.execute('UPDATE selections SET ' + field + '=? WHERE phase=\'32k\'', (value,))
    db.commit()
    d['summary'] = m.summarize(db)
    db.close()
    d['database']['sha256'] = m.sha(Path(d['database']['path']))
    # Target mutation may fail the stricter phase policy before source walk.
    args.selection.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        m.run(args, tokenizer=tok)
    assert not (args.out / 'materialization_status.json').exists()


@pytest.mark.parametrize('mutation', ['index', 'tokenizer', 'source', 'summary', 'database'])
def test_wrong_identity_and_actual_metadata_totals_fail_closed(assets, mutation):
    args, tok, _ = assets
    if mutation == 'summary':
        change_selection(args, lambda d: d['summary']['32k'].update(rows=999))
    elif mutation == 'database':
        change_selection(args, lambda d: d['database'].update(sha256='0' * 64))
    else:
        p = {'index': args.index, 'tokenizer': args.tokenizer, 'source': args.corpus / 'curation_status.json'}[mutation]
        p.write_text(p.read_text() + ' ')
    with pytest.raises(ValueError):
        m.run(args, tokenizer=tok)
    assert not (args.out / 'materialization_status.json').exists()


def test_whole_record_windows_split_targets_and_only_last_is_partial(tmp_path):
    path = tmp_path / 'windows.jsonl'
    w = m.TargetWindows(path, width=7)
    records = [{'metadata': {'assistant_target_tokens': 10, 'source_id': 'a', 'task': 'code', 'language': 'zh', 'selected_curriculum': '8k'}},
               {'metadata': {'assistant_target_tokens': 5, 'source_id': 'b', 'task': 'math', 'language': 'en_or_other', 'selected_curriculum': '32k'}}]
    assert list(w.wrap(records)) == records
    w.close()
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert [r['assistant_targets'] for r in lines] == [7, 7, 1]
    assert [r['partial'] for r in lines] == [False, False, True]
    assert lines[1]['record_conditioned_targets']['source'] == {'a': 3, 'b': 4}


def test_original_shard_mutation_does_not_create_success_marker(assets):
    args, tok, _ = assets
    path = next((args.corpus / 'sft/8k/train/source').glob('*.jsonl'))
    before = path.read_bytes()
    path.write_bytes(before.replace(b'Q1', b'X1'))
    assert path.read_bytes() != before
    with pytest.raises(ValueError, match='shard identity changed'):
        m.run(args, tokenizer=tok)


def test_rss_and_immutable_attempt_fail_closed(assets):
    args, tok, _ = assets
    args.rss_limit = 0
    with pytest.raises(MemoryError):
        m.run(args, tokenizer=tok)
    assert not (args.out / 'materialization_status.json').exists()
    args.rss_limit = 3 << 30
    with pytest.raises(ValueError, match='immutable'):
        m.run(args, tokenizer=tok)


def test_actual_short_phase_only_consumes_its_selected_original_short_records(assets):
    args, tok, rows = assets
    args.phase = '8k'
    result = m.run(args, tokenizer=tok)
    assert result['result']['counts']['records'] == 1
    args.mode = 'audit'
    assert m.run(args, tokenizer=tok)['status'] == m.AUDITED

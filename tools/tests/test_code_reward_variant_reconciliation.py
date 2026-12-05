import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('reward_variants', ROOT/'tools/reconcile_code_reward_variants.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path):
    source = tmp_path/'source'
    source.mkdir()
    db = sqlite3.connect(source/'candidate_index.sqlite')
    db.executescript('''CREATE TABLE groups(id TEXT PRIMARY KEY,holdout INTEGER,rl INTEGER);
        CREATE TABLE records(id TEXT PRIMARY KEY,dialogue TEXT UNIQUE,group_id TEXT,decision TEXT,task TEXT,language TEXT,token_count INTEGER,record TEXT);''')
    raw = []
    settings = [('A', 'candidate', 1, 0), ('A', 'candidate', 2, 0),
        ('B', 'candidate', 1, 0), ('B', 'review', 1, 0),
        ('C', 'candidate', 1, 0), ('C', 'candidate', 1, 1), ('D', 'review', None, 0)]
    for i, (prompt, decision, test, reference) in enumerate(settings):
        m = {'quality': {'decision': decision, 'reasons': []}, 'source_file': f'part-{i%2}.jsonl',
            'source_row': i//2, 'upstream_split': 'train', 'use': 'rl_code', 'token_count': 5,
            'assistant_target_tokens': 0}
        if test is not None:
            bundle = {'kind': 'isolated_python_stdio_whitespace_v1', 'tests': [test], 'reference_solutions': [reference]}
            data = json.dumps(bundle).encode()
            digest = __import__('hashlib').sha256(data).hexdigest()
            name = f'verifier_assets/{digest[:2]}/{digest}.json'
            asset = source/name
            asset.parent.mkdir(parents=True, exist_ok=True)
            asset.write_bytes(data)
            m['reward_contract'] = {'asset': {'path': name, 'sha256': digest, 'bytes': len(data)},
                'calibration': {'status': 'PASS_GOLD_AND_THREE_NEGATIVE_CONTROLS'}}
        record = {'sample_id': module.stable(i), 'messages': [{'role': 'user', 'content': prompt}],
            'metadata': m, 'split': 'train', 'source_revision': 'a'*40}
        dialogue = module.stable(record['messages'])
        db.execute('INSERT OR IGNORE INTO groups VALUES(?,0,1)', (dialogue,))
        db.execute('INSERT OR IGNORE INTO records VALUES(?,?,?,?,?,?,?,?)',
            (record['sample_id'], dialogue, dialogue, decision, 'code', 'en_or_other', 5, json.dumps(record)))
        raw.append(record)
    db.commit()
    db.close()
    shard = source/'rl.train.raw.jsonl'
    shard.write_text(''.join(json.dumps(r)+'\n' for r in raw))
    status = {'status': 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE', 'tokenizer_sha256': 'b'*64,
        'counts': {'source_rows': 7}, 'outputs': {'raw': {'file': shard.name, 'rows': 7, 'sha256': module.sha(shard)}}}
    (source/'preparation_status.json').write_text(json.dumps(status))
    return source, raw, status


def test_conflicting_tests_and_decisions_review_but_reference_only_variants_preserved(tmp_path):
    source, raw, status = fixture(tmp_path)
    original_files = {p: module.sha(p) for p in source.rglob('*') if p.is_file()}
    result = module.reconcile(source, tmp_path/'out')
    assert result['status'] == 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE'
    assert result['variant_reconciliation_status'] == 'PASS_VARIANT_ACCOUNTING_CONFLICTS_QUARANTINED_NOT_TRAINING_RELEASE'
    assert result['counts'] == {'raw_input_rows': 7, 'unique_dialogues': 4, 'duplicate_rows': 3,
        'duplicate_groups': 3, 'conflict_groups': 2, 'candidate_to_review': 2,
        'emitted_candidate': 1, 'emitted_review': 3, 'source_rows': 7}
    db = sqlite3.connect(tmp_path/'out/candidate_index.sqlite')
    records = [json.loads(p) for p, in db.execute('SELECT record FROM records')]
    db.close()
    by_prompt = {r['messages'][0]['content']: r for r in records}
    for prompt in ('A', 'B'):
        assert by_prompt[prompt]['metadata']['quality']['decision'] == 'review'
        assert module.CONFLICT in by_prompt[prompt]['metadata']['quality']['reasons']
    assert by_prompt['C']['metadata']['quality']['decision'] == 'candidate'
    assert len(by_prompt['C']['metadata']['reward_source_variants']['variants']) == 2
    assert by_prompt['D']['metadata']['quality']['decision'] == 'review'
    variants = [v for r in records for v in r['metadata']['reward_source_variants']['variants']]
    assert {v['record_sha256'] for v in variants} == {module.stable(r) for r in raw}
    assert {p: module.sha(p) for p in original_files} == original_files
    assert sum(v['rows'] for v in result['outputs'].values()) == 4
    assert sum(v['rows'] for k, v in result['outputs'].items() if k.endswith('candidate')) == 1
    assert not (tmp_path/'out/candidate_index.sqlite-wal').exists()
    with pytest.raises(ValueError, match='immutable'):
        module.reconcile(source, tmp_path/'out')


@pytest.mark.parametrize('kind', ['shard_sha', 'database_payload', 'asset_sha', 'path_escape', 'duplicate_id', 'line_budget', 'asset_budget', 'row_budget'])
def test_corrupt_or_unbounded_source_is_fail_closed(tmp_path, monkeypatch, kind):
    source, raw, status = fixture(tmp_path)
    shard = source/'rl.train.raw.jsonl'
    if kind == 'shard_sha':
        shard.write_bytes(shard.read_bytes()+b'\n')
    elif kind == 'database_payload':
        db = sqlite3.connect(source/'candidate_index.sqlite')
        db.execute("UPDATE records SET record='{}' WHERE id=?", (raw[0]['sample_id'],))
        db.commit()
        db.close()
    elif kind == 'asset_sha':
        path = source/raw[0]['metadata']['reward_contract']['asset']['path']
        data = path.read_bytes()
        path.write_bytes(data.replace(b'python', b'PYTHON'))
    elif kind == 'path_escape':
        status['outputs']['raw']['file'] = '../unsafe.jsonl'
    elif kind == 'duplicate_id':
        raw[1]['sample_id'] = raw[0]['sample_id']
        shard.write_text(''.join(json.dumps(r)+'\n' for r in raw))
        status['outputs']['raw']['sha256'] = module.sha(shard)
    elif kind == 'line_budget':
        monkeypatch.setattr(module, 'MAX_LINE', 20)
    elif kind == 'asset_budget':
        monkeypatch.setattr(module, 'MAX_ASSET', 20)
    else:
        monkeypatch.setattr(module, 'MAX_ROWS', 3)
    (source/'preparation_status.json').write_text(json.dumps(status))
    with pytest.raises((ValueError, KeyError, MemoryError)):
        module.reconcile(source, tmp_path/'out')
    receipt = tmp_path/'out/preparation_status.json'
    if receipt.exists():
        assert json.loads(receipt.read_text())['status'] == 'FAIL_CODE_REWARD_VARIANT_RECONCILIATION_NO_RELEASE'


def test_active_wal_rejected_before_output(tmp_path):
    source, _, _ = fixture(tmp_path)
    (source/'candidate_index.sqlite-wal').write_bytes(b'active')
    with pytest.raises(ValueError, match='WAL'):
        module.reconcile(source, tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_empty_wal_from_closed_readonly_consumer_is_not_uncheckpointed_data(tmp_path):
    source, _, _ = fixture(tmp_path)
    (source/'candidate_index.sqlite-wal').touch()
    result = module.reconcile(source, tmp_path/'out')
    assert result['counts']['unique_dialogues'] == 4
    assert (source/'candidate_index.sqlite-wal').stat().st_size == 0


def test_external_test_asset_budget_is_separate_from_jsonl_record_budget(tmp_path, monkeypatch):
    source, raw, status = fixture(tmp_path)
    bundle = {'kind': 'isolated_python_stdio_whitespace_v1', 'tests': [1], 'reference_solutions': ['x'*10000]}
    data = json.dumps(bundle).encode()
    digest = __import__('hashlib').sha256(data).hexdigest()
    name = f'verifier_assets/{digest[:2]}/{digest}.json'
    asset = source/name
    asset.parent.mkdir(parents=True, exist_ok=True)
    asset.write_bytes(data)
    raw[0]['metadata']['reward_contract']['asset'] = {'path': name, 'sha256': digest, 'bytes': len(data)}
    shard = source/'rl.train.raw.jsonl'
    shard.write_text(''.join(json.dumps(r)+'\n' for r in raw))
    status['outputs']['raw']['sha256'] = module.sha(shard)
    (source/'preparation_status.json').write_text(json.dumps(status))
    db = sqlite3.connect(source/'candidate_index.sqlite')
    db.execute('UPDATE records SET record=? WHERE id=?', (json.dumps(raw[0]), raw[0]['sample_id']))
    db.commit()
    db.close()
    monkeypatch.setattr(module, 'MAX_LINE', 4096)
    assert len(data) > module.MAX_LINE
    result = module.reconcile(source, tmp_path/'out')
    assert result['counts']['unique_dialogues'] == 4 and result['counts']['conflict_groups'] == 2


@pytest.mark.parametrize('setup_conflict', [False, True])
def test_mbpp_literal_call_assertions_and_setup_are_reconciled(tmp_path, setup_conflict):
    source, raw, status = fixture(tmp_path)
    for i in (0, 1):
        bundle = {'kind': 'isolated_python_literal_calls_v1', 'assertions': ['assert f(1)==2'],
            'setup': 'OFFSET=2' if i and setup_conflict else 'OFFSET=1', 'reference_solutions': [str(i)]}
        data = json.dumps(bundle).encode()
        digest = __import__('hashlib').sha256(data).hexdigest()
        name = f'verifier_assets/{digest[:2]}/{digest}.json'
        asset = source/name
        asset.parent.mkdir(parents=True, exist_ok=True)
        asset.write_bytes(data)
        raw[i]['metadata']['reward_contract']['asset'] = {'path': name, 'sha256': digest, 'bytes': len(data)}
    shard = source/'rl.train.raw.jsonl'
    shard.write_text(''.join(json.dumps(r)+'\n' for r in raw))
    status['outputs']['raw']['sha256'] = module.sha(shard)
    (source/'preparation_status.json').write_text(json.dumps(status))
    db = sqlite3.connect(source/'candidate_index.sqlite')
    db.execute('UPDATE records SET record=? WHERE id=?', (json.dumps(raw[0]), raw[0]['sample_id']))
    db.commit()
    db.close()
    result = module.reconcile(source, tmp_path/'out')
    assert result['counts']['conflict_groups'] == (2 if setup_conflict else 1)
    db = sqlite3.connect(tmp_path/'out/candidate_index.sqlite')
    decision = db.execute('SELECT decision FROM records WHERE id=?', (raw[0]['sample_id'],)).fetchone()[0]
    db.close()
    assert decision == ('review' if setup_conflict else 'candidate')

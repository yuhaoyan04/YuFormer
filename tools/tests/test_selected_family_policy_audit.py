import copy
import importlib.util
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT/relative)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


m = module('independent_family_audit_tests', 'tools/audit_selected_family_policy.py')
f = module('independent_family_audit_fixture', 'tools/tests/test_family_policy_curation.py')
contract_tool = module('independent_family_original_contract', 'sft/scripts/audit_curated_candidates.py')


def write(path, value):path.write_text(json.dumps(value, sort_keys=True))


def fixture(tmp_path, monkeypatch):
    selection, held, science = f.fixture(tmp_path, monkeypatch);f.m.run(selection)
    controller = selection.out.with_suffix('.controller.json')
    write(controller, {'status': 'PASS_FULL_FAMILY_CURATION_CANDIDATE_NOT_TRAINING_RELEASE',
        'result_sha256': m.io.sha(selection.out/'curation_status.json')})
    contract = tmp_path/'contract.json'
    contract_tool.main(SimpleNamespace(corpus=selection.out, roster=tmp_path/'roster',
        schema=ROOT/'sft/schemas/posttrain_curated.schema.json',
        tokenizer=ROOT/'tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json',
        scratch=tmp_path/'contract-index', out=contract))
    return selection, contract, held, science


def run(tmp_path, selection, contract):
    return m.audit(selection.out, contract, selection.config, tmp_path/'audit-out', tmp_path/'audit-index', root=tmp_path)


def rebind_parents(selection, contract):
    marker = selection.out/'curation_status.json';value = json.loads(marker.read_text())
    for relative, entry in value['outputs'].items():
        path = selection.out/relative
        entry.update(bytes=path.stat().st_size, sha256=m.io.sha(path))
    write(marker, value)
    write(selection.out.with_suffix('.controller.json'), {'status': 'PASS_FULL_FAMILY_CURATION_CANDIDATE_NOT_TRAINING_RELEASE',
        'result_sha256': m.io.sha(marker)})
    c = json.loads(contract.read_text());c['curation_status_sha256'] = m.io.sha(marker);write(contract, c)


def test_full_independent_original_contract_payload_split_and_hold_chain(tmp_path, monkeypatch):
    selection, contract, _, _ = fixture(tmp_path, monkeypatch)
    result = run(tmp_path, selection, contract)
    assert result['status'] == m.STATUS and result['final_data_release_issued'] is False
    assert result['counts'] == {'raw_reference_rows': 3, 'raw_unreservable_rows': 0,
        'input_records': 6, 'input_unreservable_records': 0, 'selected_records': 3}
    assert result['cohort_rows'] == {'rl.train': 1, 'sft.train': 1, 'sft.test': 1}
    assert result['contract_audit_sha256'] == m.io.sha(contract)


@pytest.mark.parametrize('damage', ['source_sha', 'canonical', 'dropped_heldout_alias', 'policy_tag', 'duplicate',
    'input_changed', 'controller_running', 'stale_contract', 'wrong_roster', 'wrong_schema', 'config_changed', 'unlisted_input'])
def test_does_not_trust_declared_pass_or_selected_metadata_alone(tmp_path, monkeypatch, damage):
    selection, contract, _, science = fixture(tmp_path, monkeypatch)
    marker = selection.out/'curation_status.json';status = json.loads(marker.read_text())
    if damage in ('source_sha', 'canonical', 'dropped_heldout_alias', 'policy_tag', 'duplicate'):
        for relative in status['outputs']:
            if not relative.startswith('sft/'):continue
            path = selection.out/relative;rows = [json.loads(line) for line in path.read_text().splitlines()]
            record = rows[0]
            if damage == 'dropped_heldout_alias' and record['messages'][0]['content'] != science:continue
            if damage == 'source_sha':record['metadata']['curation']['source_record_sha256'] = '0'*64
            if damage == 'canonical':record['metadata']['curation']['canonical_question_sha256'] = '9'*64
            if damage == 'dropped_heldout_alias':record['split'] = 'train'
            if damage == 'policy_tag':record['metadata']['curation']['family_review_policy']['ledger_status_sha256'] = '0'*64
            if damage == 'duplicate':rows.append(copy.deepcopy(record))
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows));break
        rebind_parents(selection, contract)
    if damage == 'input_changed':
        p = tmp_path/'global/rows.jsonl';text = p.read_text();p.write_text(text.rstrip()+' \n')
    if damage == 'controller_running':
        p = selection.out.with_suffix('.controller.json');v = json.loads(p.read_text());v['status'] = 'RUNNING';write(p, v)
    if damage in ('stale_contract', 'wrong_roster', 'wrong_schema'):
        c = json.loads(contract.read_text());key = {'stale_contract': 'curation_status_sha256',
            'wrong_roster': 'reservation_roster_status_sha256', 'wrong_schema': 'schema_sha256'}[damage]
        c[key] = '0'*64;write(contract, c)
    if damage == 'config_changed':selection.config.write_text(selection.config.read_text()+' ')
    if damage == 'unlisted_input':
        status['inputs'].append({'source': 'unlisted-source'});write(marker, status);rebind_parents(selection, contract)
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        run(tmp_path, selection, contract)
    state = json.loads((tmp_path/'audit-out/family_audit_status.json').read_text())
    assert state['status'] == 'FAIL_SELECTED_FAMILY_PAYLOAD_AND_SPLIT_AUDIT_NO_RELEASE'
    assert state['final_data_release_issued'] is False


def test_exact_source_payload_and_canonical_binding_cannot_bypass_real_hold(tmp_path):
    db = m.local_index(tmp_path/'work/index.sqlite')
    raw = {'sample_id': '1'*64, 'split': 'train', 'messages': [{'role': 'user', 'content': 'A complete held science task?'}],
        'metadata': {'source_id': 'fixture', 'use': 'sft', 'upstream_metadata': {}}}
    m.index_input(db, copy.deepcopy(raw), {})
    family = m.canonical(raw, {});holds = sqlite3.connect(':memory:');holds.execute('CREATE TABLE holds(family TEXT,reason TEXT)')
    holds.execute('INSERT INTO holds VALUES(?,?)', (family, 'DECLARED_ALL15_BENCHMARK_FAMILY_REVIEW'))
    record = copy.deepcopy(raw);record['schema_version'] = 'yuformer-posttrain-v2'
    record['metadata'].update(quality={'decision': 'candidate'}, curation={'canonical_question_sha256': family,
        'source_record_sha256': m.stable_hash(raw), 'family_review_policy': {'ledger_status_sha256': 'a'*64,
            'status': 'NO_HOLD_UNDER_BOUND_POLICY_NOT_RELEASE', 'reason_codes': []}})
    with pytest.raises(ValueError, match='held family'):m.check_selected(db, holds, record, {}, 'a'*64)
    db.close();holds.close()


def test_multiple_input_variants_keep_strongest_split_and_exact_payload_identity(tmp_path):
    db = m.local_index(tmp_path/'work/index.sqlite')
    first = {'sample_id': '1'*64, 'split': 'train', 'messages': [{'role': 'user', 'content': 'A complete different task?'}],
        'metadata': {'source_id': 'fixture', 'use': 'sft', 'upstream_metadata': {}}}
    second = copy.deepcopy(first);second['split'] = 'test';second['metadata']['extra'] = 'distinct provenance'
    m.index_input(db, first, {});m.index_input(db, second, {})
    family = m.canonical(first, {})
    assert db.execute('SELECT split FROM expected WHERE family=?', (family,)).fetchone() == (2,)
    assert db.execute('SELECT count(*) FROM payloads').fetchone()[0] == 2
    db.close()


@pytest.mark.parametrize('retained_empty_wal', [False, True])
def test_complete_database_input_route_is_hashed_and_counted_even_if_not_selected(tmp_path, monkeypatch, retained_empty_wal):
    selection, contract, _, _ = fixture(tmp_path, monkeypatch)
    directory = tmp_path/'code-addon';directory.mkdir();database = directory/'candidate_index.sqlite'
    db = sqlite3.connect(database)
    if retained_empty_wal:assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
    db.execute('CREATE TABLE records(id TEXT PRIMARY KEY,record TEXT)')
    raw = {'sample_id': '7'*64, 'split': 'test', 'messages': [{'role': 'user', 'content': 'An isolated official programming problem for source review.'}],
        'metadata': {'source_id': 'taco_train', 'use': 'rl_code', 'upstream_metadata': {}}}
    db.execute('INSERT INTO records VALUES(?,?)', (raw['sample_id'], json.dumps(raw)));db.commit()
    if retained_empty_wal:
        assert db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0] == 0
        sidecars = {suffix: Path(str(database)+suffix).read_bytes() for suffix in ['-wal', '-shm']}
        assert not sidecars['-wal']
    db.close()
    if retained_empty_wal:
        for suffix, payload in sidecars.items():Path(str(database)+suffix).write_bytes(payload)
    source_marker = directory/'preparation_status.json'
    write(source_marker, {'status': 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE', 'database_sha256': m.io.sha(database)})
    config = json.loads(selection.config.read_text());config['code_reward_sources'] = ['code-addon'];write(selection.config, config)
    marker = selection.out/'curation_status.json';state = json.loads(marker.read_text())
    state['inputs'].append({'source': 'code-addon', 'status_sha256': m.io.sha(source_marker), 'database_sha256': m.io.sha(database)})
    state['counts']['processed'] += 1;state['config_sha256'] = m.io.sha(selection.config);write(marker, state)
    rebind_parents(selection, contract)
    result = run(tmp_path, selection, contract)
    assert result['status'] == m.STATUS and result['counts']['input_records'] == 7
    assert result['source_and_input_pins'][str(database)] == m.io.sha(database)


def test_raw_rl_reference_override_reproduces_family_without_using_actor_prompt_wrapper(tmp_path):
    db = m.local_index(tmp_path/'work/index.sqlite')
    raw = {'sample_id': '2'*64, 'split': 'train', 'messages': [{'role': 'user', 'content': 'Wrapped actor prompt with a function signature.'}],
        'metadata': {'source_id': 'fixture', 'use': 'rl_code', 'upstream_metadata': {}}}
    references = {raw['sample_id']: 'An unwrapped official programming task body.'}
    assert m.canonical(raw, references) != m.canonical(raw, {})
    m.index_input(db, raw, references, prepared_directory='code-source')
    assert db.execute('SELECT family,branch FROM payloads').fetchone() == (m.canonical(raw, references), 'rl')
    db.close()


@pytest.mark.parametrize('bad_bound', [0, -1, True, 2000001])
def test_raw_source_row_budget_is_explicit_and_not_inferred_from_selected_subset(tmp_path, bad_bound):
    db = m.local_index(tmp_path/'work/index.sqlite');raw = sqlite3.connect(':memory:')
    raw.execute('CREATE TABLE raw(source_row INTEGER,strict_group TEXT,family TEXT)')
    with pytest.raises(ValueError):m.seed_raw_splits(db, raw, bad_bound)
    db.close();raw.close()


@pytest.mark.parametrize('target', ['source', 'corpus', 'scratch_output'])
def test_audit_paths_cannot_modify_immutable_input_directories(tmp_path, monkeypatch, target):
    selection, contract, _, _ = fixture(tmp_path, monkeypatch)
    out, scratch = tmp_path/'audit-out', tmp_path/'audit-index'
    if target == 'source':out = tmp_path/'global/new-audit'
    if target == 'corpus':out = selection.out/'new-audit'
    if target == 'scratch_output':scratch = out/'scratch'
    with pytest.raises(ValueError):m.audit(selection.out, contract, selection.config, out, scratch, root=tmp_path)
    assert not out.exists()

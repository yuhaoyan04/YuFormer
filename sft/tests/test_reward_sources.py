import copy
import json
import sqlite3

import pytest

from yuformer_sft.reward_sources import (effective_tests_sha256, sha,
    validate_reward_source, validate_candidate_reward_variants, RewardFamilyContracts, load_reward_families, reward_family)


def source_fixture(tmp_path):
    db = sqlite3.connect(tmp_path/'candidate_index.sqlite')
    db.execute('CREATE TABLE records(id TEXT PRIMARY KEY,decision TEXT)')
    db.execute("INSERT INTO records VALUES('retained','candidate')")
    db.commit()
    db.close()
    path = tmp_path/'rl.train.candidate.jsonl'
    path.write_text('{}\n')
    return {'status': 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE',
        'variant_reconciliation_status': 'PASS_VARIANT_ACCOUNTING_CONFLICTS_QUARANTINED_NOT_TRAINING_RELEASE',
        'counts': {'raw_input_rows': 2, 'unique_dialogues': 1, 'duplicate_rows': 1, 'emitted_candidate': 1},
        'outputs': {'candidate': {'file': path.name, 'rows': 1, 'sha256': sha(path)}},
        'database_sha256': sha(tmp_path/'candidate_index.sqlite')}


def candidate_fixture():
    bundle = {'kind': 'isolated_python_stdio_whitespace_v1', 'tests': [{'input': '1', 'output': '2'}]}
    variant = {'sample_id': 'a'*64, 'decision': 'candidate', 'effective_tests_sha256': effective_tests_sha256(bundle),
        'split': 'train', 'upstream_split': 'train', 'source_file': 'part-0.parquet', 'source_row': 0,
        'source_revision': 'b'*40, 'asset': {'sha256': 'c'*64}}
    other = {**variant, 'sample_id': 'd'*64, 'source_file': 'part-1.parquet'}
    return {'sample_id': 'a'*64, 'source_revision': 'b'*40, 'split': 'validation',
        'metadata': {'source_file': 'part-0.parquet', 'source_row': 0,
            'quality': {'decision': 'candidate'},
            'reward_contract': {'asset': {'sha256': 'c'*64}},
            'reward_source_variants': {'status': 'CONSISTENT_UNDER_DECLARED_POLICY',
                'retained_sample_id': 'a'*64, 'variants': [variant, other]}}}, bundle


def test_raw_only_source_is_rejected_despite_structural_pass(tmp_path):
    state = source_fixture(tmp_path)
    del state['variant_reconciliation_status']
    with pytest.raises(ValueError, match='reconciliation'):
        validate_reward_source(tmp_path, state)


def test_reconciled_source_requires_actual_database_identity(tmp_path):
    state = source_fixture(tmp_path)
    validate_reward_source(tmp_path, state)
    db = sqlite3.connect(tmp_path/'candidate_index.sqlite')
    db.execute("UPDATE records SET decision='review'")
    db.commit()
    db.close()
    with pytest.raises(ValueError, match='database'):
        validate_reward_source(tmp_path, state)


def test_reconciled_source_unique_rows_must_equal_output_and_raw_minus_duplicates(tmp_path):
    state = source_fixture(tmp_path)
    state['counts']['raw_input_rows'] += 1
    with pytest.raises(ValueError, match='accounting'):
        validate_reward_source(tmp_path, state)


def test_candidate_tests_and_file_local_origin_are_verified_after_split_reassignment():
    record, bundle = candidate_fixture()
    validate_candidate_reward_variants(record, bundle)
    wrong = copy.deepcopy(record)
    wrong['metadata']['source_file'] = 'part-1.parquet'
    with pytest.raises(ValueError, match='source/asset'):
        validate_candidate_reward_variants(wrong, bundle)


@pytest.mark.parametrize('kind', ['tests', 'decision', 'split', 'upstream', 'no_variants'])
def test_claimed_consistency_cannot_override_actual_variant_conflicts(kind):
    record, bundle = candidate_fixture()
    variants = record['metadata']['reward_source_variants']['variants']
    if kind == 'tests':
        bundle['tests'][0]['output'] = 'wrong'
    elif kind == 'decision':
        variants[-1]['decision'] = 'review'
    elif kind == 'split':
        variants[-1]['split'] = 'test'
    elif kind == 'upstream':
        variants[-1]['upstream_split'] = 'test'
    else:
        variants.clear()
    with pytest.raises(ValueError):
        validate_candidate_reward_variants(record, bundle)


def test_cross_source_effective_test_conflicts_remain_blocked_after_later_matching_record():
    first, bundle = candidate_fixture()
    other = copy.deepcopy(first)
    for v in other['metadata']['reward_source_variants']['variants']:
        v['effective_tests_sha256'] = 'e'*64
    index = RewardFamilyContracts()
    assert not index.observe('f'*64, first)
    assert index.observe('f'*64, other)
    assert index.observe('f'*64, first)
    assert index.blocked == {'f'*64}


def test_quarantined_source_family_cannot_reenter_through_another_source():
    record, _ = candidate_fixture()
    quarantined = copy.deepcopy(record)
    quarantined['metadata']['quality'] = {'decision': 'review'}
    quarantined['metadata']['reward_source_variants']['status'] = 'CONFLICT_REVIEW_ONLY'
    record['metadata']['quality'] = {'decision': 'candidate'}
    index = RewardFamilyContracts()
    assert index.observe('f'*64, quarantined)
    assert index.observe('f'*64, record)


def test_literal_calls_include_assertions_and_setup_but_not_teacher_solution():
    bundle = {'kind': 'isolated_python_literal_calls_v1', 'assertions': ['assert f(1)==2'],
        'setup': 'OFFSET=1', 'reference_solutions': ['def f(x): return x+1']}
    different_teacher = {**bundle, 'reference_solutions': ['another solution']}
    assert effective_tests_sha256(bundle) == effective_tests_sha256(different_teacher)
    assert effective_tests_sha256(bundle) != effective_tests_sha256({**bundle, 'setup': 'OFFSET=2'})
    assert effective_tests_sha256(bundle) != effective_tests_sha256({**bundle, 'assertions': ['assert f(1)==3']})
    with pytest.raises(ValueError, match='unsupported'):
        effective_tests_sha256({'kind': 'unknown', 'tests': []})


@pytest.mark.parametrize('corrupt_binding', [False, True])
def test_independent_source_scan_uses_same_canonical_family_and_frozen_inputs(tmp_path, corrupt_binding):
    inputs = []
    records = []
    raw_references = {}
    for i, source_id in enumerate(('apps_train', 'taco_train')):
        directory = tmp_path/source_id
        directory.mkdir()
        r, _ = candidate_fixture()
        r['messages'] = [{'role': 'user', 'content': 'A sufficiently long shared task.\n\nWrite a Python program that reads standard input and writes standard output.'}]
        r['metadata']['source_id'] = source_id
        if i:
            r['sample_id'] = 'e'*64
            r['metadata']['reward_source_variants']['retained_sample_id'] = r['sample_id']
            r['metadata']['reward_source_variants']['variants'][0]['sample_id'] = r['sample_id']
            r['messages'][0]['content'] = 'A sufficiently long shared task.\n\nSource-specific starter code.\n\nWrite a Python program that reads standard input and writes standard output.'
            for v in r['metadata']['reward_source_variants']['variants']:
                v['effective_tests_sha256'] = 'e'*64
        raw_references[r['sample_id']] = 'A sufficiently long shared task.'
        db = sqlite3.connect(directory/'candidate_index.sqlite')
        db.execute('CREATE TABLE records(id TEXT,decision TEXT,record TEXT)')
        db.execute('INSERT INTO records VALUES(?,?,?)', (str(i), 'candidate', json.dumps(r)))
        db.commit()
        db.close()
        shard = directory/'candidate.jsonl'
        shard.write_text(json.dumps(r)+'\n')
        state = {'status': 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE',
            'variant_reconciliation_status': 'PASS_VARIANT_ACCOUNTING_CONFLICTS_QUARANTINED_NOT_TRAINING_RELEASE',
            'counts': {'raw_input_rows': 2, 'unique_dialogues': 1, 'duplicate_rows': 1, 'emitted_candidate': 1},
            'outputs': {'candidate': {'file': shard.name, 'rows': 1, 'sha256': sha(shard)}},
            'database_sha256': sha(directory/'candidate_index.sqlite')}
        status = directory/'preparation_status.json'
        status.write_text(json.dumps(state))
        inputs.append({'source': source_id, 'status_sha256': sha(status), 'database_sha256': state['database_sha256']})
        records.append(r)
    if corrupt_binding:
        inputs[0]['status_sha256'] = '0'*64
        with pytest.raises(ValueError, match='curation inputs'):
            load_reward_families(tmp_path, inputs, raw_task_references=raw_references)
    else:
        index = load_reward_families(tmp_path, inputs, raw_task_references=raw_references)
        assert reward_family(records[0]) != reward_family(records[1])
        expected = reward_family(records[0], raw_references[records[0]['sample_id']])
        assert index.blocked == {expected}

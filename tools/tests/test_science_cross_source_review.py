import copy
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('science_cross_review', ROOT/'tools/review_science_cross_source.py')
m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def record(n, question, answer='answer', *, source='source', split='train', decision='candidate', system=None):
    messages = [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer, 'reasoning_content': 'steps'}]
    if system:messages.insert(0, {'role': 'system', 'content': system})
    return {'sample_id': f'{n:064x}', 'schema_version': 'yuformer-posttrain-v2', 'split': split,
        'messages': messages, 'metadata': {'source_id': source, 'use': 'sft', 'selected_curriculum': '8k',
            'quality': {'decision': decision}, 'upstream_metadata': {}}}


def write(path, value):path.write_text(json.dumps(value, sort_keys=True))


def fixture(tmp_path):
    source, corpus = tmp_path/'science', tmp_path/'corpus'
    source.mkdir();corpus.mkdir()
    database = source/'candidate_index.sqlite'
    db = sqlite3.connect(database)
    db.executescript('''CREATE TABLE source_reference_contracts(source_row INTEGER PRIMARY KEY,group_id TEXT,expected_sha TEXT,reservable INTEGER);
        CREATE TABLE source_variants(id TEXT PRIMARY KEY);
        CREATE TABLE source_failures(source_row INTEGER PRIMARY KEY);
        CREATE TABLE records(id TEXT PRIMARY KEY,group_id TEXT,decision TEXT,record TEXT);
        CREATE TABLE source_expected_conflicts(group_id TEXT);''')
    q = 'A sufficiently complete science question?'
    q2 = 'Another sufficiently complete question?'
    refs = [(0, m.prompt_key(q), 'a'*64, 1), (1, m.prompt_key(q), 'b'*64, 1),
            (2, m.prompt_key(q2), 'c'*64, 1), (3, None, None, 0)]
    db.executemany('INSERT INTO source_reference_contracts VALUES(?,?,?,?)', refs)
    # Row1 failed teacher parsing but its conflicting reference remains.
    db.executemany('INSERT INTO source_variants VALUES(?)', [('0',), ('2',)])
    db.executemany('INSERT INTO source_failures VALUES(?)', [(1,), (3,)])
    source_rows = [record(101, q, decision='review'), record(102, q2, 'held teacher', decision='review')]
    db.executemany('INSERT INTO records VALUES(?,?,?,?)', [(r['sample_id'], m.prompt_key(r['messages'][0]['content']),
        r['metadata']['quality']['decision'], json.dumps(r)) for r in source_rows])
    db.execute('INSERT INTO source_expected_conflicts VALUES(?)', (m.prompt_key(q),));db.commit();db.close()
    status = {'status': m.SOURCE_STATUS, 'phase': 'complete', 'database': {'file': database.name,
        'sha256': m.io.sha(database), 'writer_closed': True}, 'tokenizer_sha256': 'e'*64,
        'expected_parquet_rows': 4, 'counts': {'source_rows': 4}, 'full_output_schema_audited_rows': 2,
        'variant_reconciliation': {'retained_reference_rows': 4, 'unreservable_reference_rows': 1,
            'retained_variant_rows': 2, 'expected_conflict_prompt_groups': 1, 'unique_records': 2}}
    write(source/'preparation_status.json', status)
    rows = [record(1, q, 'a different teacher'),
            record(2, q2, 'held teacher', source='second', system='changed system'),
            record(3, q2, 'independent good teacher'), record(4, 'Unrelated independent full question?')]
    parent = {'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE', 'tokenizer_sha256': 'e'*64,
              'counts': {'selected_sft_train': 4}, 'outputs': {}}
    for source_id in ('source', 'second'):
        name = f'sft/8k/train/{source_id}/part.jsonl';p = corpus/name;p.parent.mkdir(parents=True)
        values = [r for r in rows if r['metadata']['source_id'] == source_id]
        p.write_text(''.join(json.dumps(r)+'\n' for r in values))
        parent['outputs'][name] = {'rows': len(values), 'bytes': p.stat().st_size, 'sha256': m.io.sha(p)}
    write(corpus/'curation_status.json', parent)
    audit = tmp_path/'audit.json'
    write(audit, {'status': 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE', 'counts': {'sft.train': 4, 'rows': 4},
        'curation_status_sha256': m.io.sha(corpus/'curation_status.json'), 'tokenizer_sha256': 'e'*64})
    return source, corpus, audit, status, parent


def run(tmp_path, source, corpus, audit):
    return m.review(source, corpus, audit, tmp_path/'out', tmp_path/'scratch')


def rebind_database(source, status):
    status['database']['sha256'] = m.io.sha(source/'candidate_index.sqlite')
    write(source/'preparation_status.json', status)


def test_failed_teacher_gold_and_system_changed_held_teacher_propagate_review_only(tmp_path):
    source, corpus, audit, status, parent = fixture(tmp_path)
    before = {str(p): m.io.sha(p) for p in [source/'candidate_index.sqlite', source/'preparation_status.json', audit,
        corpus/'curation_status.json', *corpus.rglob('*.jsonl')]}
    result = run(tmp_path, source, corpus, audit)
    assert result['status'] == 'SCIENCE_CROSS_SOURCE_REVIEW_COMPUTED_NOT_TRAINING_RELEASE'
    assert result['counts']['rows_scanned'] == 4 and result['counts']['review_rows'] == 2
    assert result['counts']['source_unreservable_rows'] == 1 and result['final_data_release_issued'] is False
    held = [json.loads(line) for line in (tmp_path/'out/members.review-only.jsonl').read_text().splitlines()]
    assert {row['sample_id'] for row in held} == {f'{1:064x}', f'{2:064x}'}
    assert all(row['decision'] == 'REVIEW_ONLY_NO_AUTOMATIC_DROP_OR_RELEASE' for row in held)
    assert all(m.io.sha(Path(p)) == h for p, h in before.items())


@pytest.mark.parametrize('damage', ['running', 'not_closed', 'db_sha', 'sidecar', 'tokenizer', 'audit_sha'])
def test_incomplete_or_unbound_inputs_rejected_before_scratch_creation(tmp_path, damage):
    source, corpus, audit, status, parent = fixture(tmp_path)
    if damage == 'running':status['status'] = 'BUILDING_STRUCTURAL_SCIENCE_SOURCE_NOT_TRAINING_RELEASE'
    if damage == 'not_closed':status['database']['writer_closed'] = False
    if damage == 'db_sha':status['database']['sha256'] = '0'*64
    if damage == 'sidecar':(source/'candidate_index.sqlite-wal').write_bytes(b'live')
    if damage == 'tokenizer':status['tokenizer_sha256'] = '0'*64
    if damage == 'audit_sha':audit.write_text(audit.read_text().replace(m.io.sha(corpus/'curation_status.json'), '0'*64))
    write(source/'preparation_status.json', status)
    with pytest.raises(ValueError):run(tmp_path, source, corpus, audit)
    assert not (tmp_path/'scratch').exists()


@pytest.mark.parametrize('damage', ['missing_reference', 'row_gap', 'failure_count', 'conflicts', 'retained_count'])
def test_all_raw_reference_and_failure_ledgers_must_reconcile(tmp_path, damage):
    source, corpus, audit, status, parent = fixture(tmp_path)
    db = sqlite3.connect(source/'candidate_index.sqlite')
    if damage == 'missing_reference':db.execute('DELETE FROM source_reference_contracts WHERE source_row=3')
    if damage == 'row_gap':db.execute('UPDATE source_reference_contracts SET source_row=99 WHERE source_row=3')
    if damage == 'failure_count':db.execute('DELETE FROM source_failures WHERE source_row=1')
    if damage == 'conflicts':db.execute('DELETE FROM source_expected_conflicts')
    if damage == 'retained_count':db.execute("DELETE FROM records WHERE id=?", (f'{102:064x}',))
    db.commit();db.close();rebind_database(source, status)
    with pytest.raises(ValueError):run(tmp_path, source, corpus, audit)
    assert json.loads((tmp_path/'out/review_status.json').read_text())['status'].startswith('FAIL_')


def test_known_wrapper_alias_and_unrelated_good_teacher_are_distinct():
    from yuformer_sft.question_reservation import DAPO_PREFIX, DAPO_SUFFIX
    raw = record(1, 'Find the integer result of this long question?')
    wrapped = copy.deepcopy(raw);wrapped['metadata']['source_id'] = 'dapo_math'
    wrapped['messages'][0]['content'] = DAPO_PREFIX+raw['messages'][0]['content']+DAPO_SUFFIX
    a, ta = m.matching_keys(raw);b, tb = m.matching_keys(wrapped)
    assert a & b and ta & tb
    wrapped['messages'][1]['content'] = 'different independent teacher'
    assert not (ta & m.matching_keys(wrapped)[1])


def test_reasoning_difference_and_arbitrary_wrapper_are_not_claimed_matches():
    raw = record(1, 'A sufficiently complete science question?')
    changed = copy.deepcopy(raw);changed['messages'][1]['reasoning_content'] = 'other steps'
    assert not (m.matching_keys(raw)[1] & m.matching_keys(changed)[1])
    changed = copy.deepcopy(raw);changed['messages'][0]['content'] = 'UNKNOWN WRAPPER: '+changed['messages'][0]['content']
    assert not (m.matching_keys(raw)[0] & m.matching_keys(changed)[0])


def test_all_turns_and_nfkc_collision_are_review_candidates_not_equivalence():
    raw = record(1, 'A math question with x² in its expression?')
    changed = record(2, 'A different opening question?')
    changed['messages'] += [{'role': 'user', 'content': 'A math question with x2 in its expression?'},
        copy.deepcopy(raw['messages'][1])]
    assert m.matching_keys(raw)[0] & m.matching_keys(changed)[0]
    assert m.matching_keys(raw)[1] & m.matching_keys(changed)[1]


@pytest.mark.parametrize('damage', ['file_sha', 'audit_total', 'duplicate_id'])
def test_target_identity_and_whole_pool_accounting_fail_closed(tmp_path, damage):
    source, corpus, audit, status, parent = fixture(tmp_path)
    relative = next(iter(parent['outputs']));path = corpus/relative
    if damage == 'file_sha':path.write_bytes(path.read_bytes()+b' ')
    if damage == 'audit_total':
        value = json.loads(audit.read_text());value['counts']['rows'] += 1;write(audit, value)
    if damage == 'duplicate_id':
        lines = [json.loads(s) for s in path.read_text().splitlines()];lines[1]['sample_id'] = lines[0]['sample_id']
        path.write_text(''.join(json.dumps(r)+'\n' for r in lines))
        parent['outputs'][relative].update(bytes=path.stat().st_size, sha256=m.io.sha(path))
        write(corpus/'curation_status.json', parent)
        value = json.loads(audit.read_text());value['curation_status_sha256'] = m.io.sha(corpus/'curation_status.json');write(audit, value)
    with pytest.raises((ValueError, sqlite3.IntegrityError)):run(tmp_path, source, corpus, audit)


def test_refuses_input_output_overlap_and_network_scratch(tmp_path, monkeypatch):
    source, corpus, audit, status, parent = fixture(tmp_path)
    with pytest.raises(ValueError, match='disjoint'):
        m.review(source, corpus, audit, corpus/'new', tmp_path/'scratch')
    monkeypatch.setattr(m.subprocess, 'check_output', lambda *a, **k: 'nfs\n')
    with pytest.raises(ValueError, match='local filesystem'):run(tmp_path, source, corpus, audit)


def test_source_budget_is_fail_closed(tmp_path, monkeypatch):
    source, corpus, audit, status, parent = fixture(tmp_path);monkeypatch.setattr(m, 'MAX_ROWS', 3)
    with pytest.raises(MemoryError):run(tmp_path, source, corpus, audit)


@pytest.mark.parametrize('damage', ['conflict_candidate', 'held_payload_decision', 'held_prompt_family'])
def test_source_completed_marker_does_not_hide_internal_decision_inconsistency(tmp_path, damage):
    source, corpus, audit, status, parent = fixture(tmp_path)
    db = sqlite3.connect(source/'candidate_index.sqlite')
    if damage == 'conflict_candidate':
        db.execute("UPDATE records SET decision='candidate' WHERE id=?", (f'{101:064x}',))
    else:
        identifier = f'{102:064x}'
        payload = json.loads(db.execute('SELECT record FROM records WHERE id=?', (identifier,)).fetchone()[0])
        if damage == 'held_payload_decision':payload['metadata']['quality']['decision'] = 'candidate'
        if damage == 'held_prompt_family':payload['messages'][0]['content'] = 'Replaced mismatching science question?'
        db.execute('UPDATE records SET record=? WHERE id=?', (json.dumps(payload), identifier))
    db.commit();db.close();rebind_database(source, status)
    with pytest.raises(ValueError):run(tmp_path, source, corpus, audit)


def test_interruption_replaces_running_marker_with_failure(tmp_path, monkeypatch):
    source, corpus, audit, status, parent = fixture(tmp_path)
    def interrupt(*args):raise KeyboardInterrupt('synthetic stop')
    monkeypatch.setattr(m, 'matching_keys', interrupt)
    with pytest.raises(KeyboardInterrupt):run(tmp_path, source, corpus, audit)
    failure = json.loads((tmp_path/'out/review_status.json').read_text())
    assert failure['status'] == 'FAIL_SCIENCE_CROSS_SOURCE_REVIEW_NO_RELEASE'
    assert failure['error_type'] == 'KeyboardInterrupt'


def test_source_marker_change_during_scan_rejects_completion(tmp_path, monkeypatch):
    source, corpus, audit, status, parent = fixture(tmp_path)
    original = m.matching_keys;changed = False
    def mutate(record):
        nonlocal changed
        if not changed:
            changed = True;path = source/'preparation_status.json';path.write_text(path.read_text()+'\n')
        return original(record)
    monkeypatch.setattr(m, 'matching_keys', mutate)
    with pytest.raises(ValueError, match='changed during execution'):run(tmp_path, source, corpus, audit)

import importlib.util
import json
from pathlib import Path
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('canonical_science_reference_tests',
    ROOT/'tools/index_science_canonical_references.py')
m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture(tmp_path, monkeypatch):
    source, acquisition = tmp_path/'source', tmp_path/'acquisition'
    source.mkdir();acquisition.mkdir()
    rows = [
        {'input': 'Compute the SCIENCE number $123$ please?', 'output': 'good teacher', 'expected_answer': '1'},
        # A dropped teacher must still create a canonical reference conflict.
        {'input': 'compute the science number 123 please?', 'output': '', 'expected_answer': '2'},
        {'input': 'An independent complete science question?', 'output': 'bad teacher', 'expected_answer': '+3'},
        {'input': 'An independent complete science question?', 'output': 'good teacher', 'expected_answer': '03'},
        {'input': 'q', 'output': 'a teacher', 'expected_answer': 'A'},
        {'input': '', 'output': 'a teacher', 'expected_answer': None},
        {'input': 'Another complete unresolved science question?', 'output': 'a teacher', 'expected_answer': None},
    ]
    relative = f'raw/{m.adapter.SOURCE}/{m.adapter.REVISION}/{m.adapter.FILE}'
    raw = acquisition/relative;raw.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), raw, row_group_size=2)
    monkeypatch.setattr(m.adapter, 'ASSET_SHA', m.io.sha(raw))
    monkeypatch.setattr(m.adapter, 'EXPECTED_ROWS', len(rows))
    asset = {'kind': 'data', 'source_id': m.adapter.SOURCE, 'repo': m.adapter.REPO,
             'revision': m.adapter.REVISION, 'file': m.adapter.FILE, 'license': 'cc-by-4.0',
             'use': 'sft', 'sha256': m.io.sha(raw), 'bytes': raw.stat().st_size}
    lock = acquisition/'source_assets.lock.json';lock.write_text(json.dumps({'assets': [asset]}))
    database = source/'candidate_index.sqlite';db = m.adapter.create_index(database)
    for n, row in enumerate(rows):
        m.adapter.index_reference(db, row, n)
        if n == 1:db.execute('INSERT INTO source_failures VALUES(?,?)', (n, 'dropped teacher'))
        else:db.execute('INSERT INTO source_variants(id,source_row) VALUES(?,?)', (str(n), n))
    db.execute('CREATE TABLE source_expected_conflicts AS SELECT group_id FROM source_reference_contracts '
        'WHERE reservable=1 GROUP BY group_id HAVING count(DISTINCT expected_sha)>1')
    db.commit();db.close()
    status = {'status': 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE', 'phase': 'complete',
        'source_lock_sha256': m.io.sha(lock), 'database': {'file': database.name,
            'sha256': m.io.sha(database), 'writer_closed': True}, 'expected_parquet_rows': len(rows),
        'counts': {'source_rows': len(rows)}, 'variant_reconciliation': {
            'retained_reference_rows': len(rows), 'retained_variant_rows': len(rows)-1,
            'expected_conflict_prompt_groups': 0, 'unreservable_reference_rows': 1}}
    (source/'preparation_status.json').write_text(json.dumps(status))
    return source, acquisition, raw, status, rows


def rebind(source, status):
    status['database']['sha256'] = m.io.sha(source/'candidate_index.sqlite')
    (source/'preparation_status.json').write_text(json.dumps(status))


def test_full_raw_reference_conflict_includes_failed_teacher_without_quarantining_good_alternative(tmp_path, monkeypatch):
    source, acquisition, raw, status, rows = fixture(tmp_path, monkeypatch)
    originals = {p: m.io.sha(p) for p in [raw, source/'candidate_index.sqlite', source/'preparation_status.json']}
    result = m.build(source, acquisition, tmp_path/'out', tmp_path/'scratch')
    assert result['status'] == m.STATUS and result['final_data_release_issued'] is False
    c = result['counts']
    assert c['raw_rows'] == 7 and c['strict_conflict_families'] == 0
    assert c['canonical_conflict_families'] == 1 and c['canonical_conflict_raw_rows'] == 2
    assert c['canonical_alias_families'] == 1 and c['canonical_unreservable_rows'] == 2
    assert c['raw_unreservable_rows'] == 1 and c['unresolved_reference_rows'] == 1
    assert c['canonical_held_families'] == 2
    db = sqlite3.connect(result['database']['path'])
    family = m.canonical(rows[2], 1)[0]
    assert db.execute('SELECT 1 FROM canonical_holds WHERE family=?', (family,)).fetchone() is None
    assert db.execute('SELECT count(*) FROM raw').fetchone()[0] == len(rows)
    assert {r[1] for r in db.execute('PRAGMA table_info(raw)')} == {
        'source_row', 'sample_id', 'strict_group', 'expected_sha', 'reservable', 'family', 'state'}
    # Lookup is indexed, not one full source scan per reviewed sample.
    plans = db.execute('EXPLAIN QUERY PLAN SELECT family FROM raw WHERE sample_id=?', ('a'*64,)).fetchall()
    assert any('SEARCH' in row[-1] for row in plans) and not any('SCAN' in row[-1] for row in plans)
    db.close()
    assert all(m.io.sha(p) == digest for p, digest in originals.items())


def test_canonical_identity_matches_existing_curation_and_case_changes_are_review_evidence():
    text = 'Calculate the FULLWIDTH Ａ and $X$ value?'
    record = {'messages': [{'role': 'user', 'content': text}], 'metadata': {'source_id': m.adapter.SOURCE}}
    import hashlib
    expected = hashlib.sha256(m.normalized_question(m.task_body(record)).encode()).hexdigest()
    assert m.canonical({'input': text, 'expected_answer': 'A'}, 1)[0] == expected
    assert m.canonical({'input': text.lower(), 'expected_answer': 'B'}, 1)[0] == expected


def test_projection_preserves_complete_row_group_order_but_never_emits_teacher(tmp_path, monkeypatch):
    _, _, raw, _, rows = fixture(tmp_path, monkeypatch)
    actual = list(m.projected_rows(raw))
    assert actual == [{k: row[k] for k in ('input', 'expected_answer')} for row in rows]
    assert all('output' not in row for row in actual)


@pytest.mark.parametrize('damage', ['running', 'not_closed', 'sidecar', 'db_sha', 'raw_sha', 'lock_sha', 'raw_count'])
def test_unqualified_inputs_fail_closed_without_local_index(tmp_path, monkeypatch, damage):
    source, acquisition, raw, status, _ = fixture(tmp_path, monkeypatch)
    if damage == 'running':status['phase'] = 'running'
    if damage == 'not_closed':status['database']['writer_closed'] = False
    if damage == 'sidecar':Path(str(source/'candidate_index.sqlite')+'-wal').write_bytes(b'live')
    if damage == 'db_sha':status['database']['sha256'] = '0'*64
    if damage == 'raw_sha':raw.write_bytes(raw.read_bytes()+b'changed')
    if damage == 'lock_sha':status['source_lock_sha256'] = '0'*64
    if damage == 'raw_count':status['counts']['source_rows'] += 1
    (source/'preparation_status.json').write_text(json.dumps(status))
    with pytest.raises(ValueError):m.build(source, acquisition, tmp_path/'out', tmp_path/'scratch')
    assert not (tmp_path/'scratch').exists()
    failed = json.loads((tmp_path/'out/reference_index_status.json').read_text())
    assert failed['status'].startswith('FAIL_') and failed['final_data_release_issued'] is False


@pytest.mark.parametrize('damage', ['missing', 'wrong_expected', 'wrong_group', 'extra', 'wrong_conflict'])
def test_ledger_tampering_rejected_even_with_rebound_database_sha(tmp_path, monkeypatch, damage):
    source, acquisition, _, status, _ = fixture(tmp_path, monkeypatch)
    db = sqlite3.connect(source/'candidate_index.sqlite')
    if damage == 'missing':db.execute('DELETE FROM source_reference_contracts WHERE source_row=1')
    if damage == 'wrong_expected':db.execute("UPDATE source_reference_contracts SET expected_sha=? WHERE source_row=0", ('a'*64,))
    if damage == 'wrong_group':db.execute("UPDATE source_reference_contracts SET group_id=? WHERE source_row=0", ('b'*64,))
    if damage == 'extra':db.execute('INSERT INTO source_reference_contracts VALUES(7,NULL,NULL,0)')
    if damage == 'wrong_conflict':db.execute('INSERT INTO source_expected_conflicts VALUES(?)', ('c'*64,))
    db.commit();db.close();rebind(source, status)
    with pytest.raises(ValueError):m.build(source, acquisition, tmp_path/'out', tmp_path/'scratch')
    assert json.loads((tmp_path/'out/reference_index_status.json').read_text())['status'].startswith('FAIL_')


@pytest.mark.parametrize('damage', ['output_exists', 'scratch_exists', 'overlap', 'symlink'])
def test_new_attempt_and_path_isolation(tmp_path, monkeypatch, damage):
    source, acquisition, _, _, _ = fixture(tmp_path, monkeypatch)
    out, scratch = tmp_path/'out', tmp_path/'scratch'
    if damage == 'output_exists':out.mkdir()
    if damage == 'scratch_exists':scratch.mkdir()
    if damage == 'overlap':out = source/'out'
    if damage == 'symlink':
        alias = tmp_path/'alias';alias.symlink_to(source, target_is_directory=True);source = alias
    with pytest.raises(ValueError):m.build(source, acquisition, out, scratch)


def test_midstream_rss_guard_retains_failure_marker(tmp_path, monkeypatch):
    source, acquisition, _, _, _ = fixture(tmp_path, monkeypatch)
    def refuse():raise MemoryError('synthetic fixed RSS boundary')
    monkeypatch.setattr(m.io, 'rss_guard', refuse)
    with pytest.raises(MemoryError):m.build(source, acquisition, tmp_path/'out', tmp_path/'scratch')
    state = json.loads((tmp_path/'out/reference_index_status.json').read_text())
    assert state['error_type'] == 'MemoryError' and state['final_data_release_issued'] is False

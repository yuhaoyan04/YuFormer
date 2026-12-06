import copy
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

ROOT = Path(__file__).resolve().parents[2]


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT/relative)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


m = module('family_policy_tests', 'tools/posttrain_family_policy.py')
f = module('family_policy_parent_fixture', 'tools/tests/test_posttrain_family_review_ledger.py')


def fixture(tmp_path):
    args = f.fixture(tmp_path);science, canonical, benchmark, curated, audit, components = args
    global_marker = tmp_path/'global/merge_status.json';global_marker.parent.mkdir()
    f.write(global_marker, {'status': 'GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE'})
    p = curated/'curation_status.json';v = json.loads(p.read_text());v['global_pool_status_sha256'] = m.io.sha(global_marker);f.write(p, v)
    v = json.loads(audit.read_text());v['curation_status_sha256'] = m.io.sha(p);f.write(audit, v)
    p = components/'component_review_status.json';v = json.loads(p.read_text());v['source_and_input_pins'] = {
        str(curated/'curation_status.json'): m.io.sha(curated/'curation_status.json'), str(audit): m.io.sha(audit)};f.write(p, v)
    ledger = tmp_path/'ledger';f.m.build(*args, ledger, tmp_path/'ledger-index')
    marker = ledger/'family_review_status.json';f.write(ledger.with_suffix('.controller.json'), {
        'status': 'PASS_COMPLETE_FAMILY_REVIEW_LEDGER_NOT_TRAINING_RELEASE', 'result_sha256': m.io.sha(marker)})
    return ledger, canonical, global_marker


def record(family='1'*64, decision='candidate'):
    return {'metadata': {'quality': {'decision': decision, 'reasons': []},
        'curation': {'canonical_question_sha256': family}}}


def test_complete_policy_is_consumed_before_selection_and_never_promotes(tmp_path):
    policy = m.FamilyPolicy(*fixture(tmp_path))
    try:
        held = policy.apply(record());quality = held['metadata']['quality']
        assert quality['decision'] == 'review' and len(quality['reasons']) == 2
        evidence = held['metadata']['curation']['family_review_policy']
        assert evidence['status'] == 'HELD_FAMILY_REVIEW' and evidence['ledger_status_sha256'] == policy.ledger_sha256
        unflagged = policy.apply(record('3'*64))
        assert unflagged['metadata']['quality']['decision'] == 'candidate'
        assert unflagged['metadata']['curation']['family_review_policy']['status'] == 'NO_HOLD_UNDER_BOUND_POLICY_NOT_RELEASE'
        # Ordinary teacher quality never adds a new family hold.
        assert policy.apply(record('3'*64, 'review'))['metadata']['quality']['decision'] == 'review'
        assert policy.apply(record('3'*64))['metadata']['quality']['decision'] == 'candidate'
        assert policy.apply(record('1'*64, 'drop'))['metadata']['quality']['decision'] == 'drop'
        policy.verify()
        with pytest.raises(sqlite3.OperationalError):policy.db.execute('DELETE FROM holds')
    finally:policy.close()
    assert policy.db is None and policy.raw is None


@pytest.mark.parametrize('damage', ['running', 'owner_running', 'owner_sha', 'ledger_db_sha', 'ledger_sidecar',
    'canonical_marker', 'wrong_global', 'global_incomplete', 'changed_parent'])
def test_policy_refuses_incomplete_or_unbound_dependencies(tmp_path, damage):
    ledger, canonical, global_marker = fixture(tmp_path)
    marker = ledger/'family_review_status.json';value = json.loads(marker.read_text())
    if damage == 'running':value['status'] = 'BUILDING'
    if damage == 'ledger_db_sha':value['database']['sha256'] = '0'*64
    if damage == 'ledger_sidecar':Path(value['database']['path']+'-wal').write_bytes(b'live')
    f.write(marker, value)
    p = ledger.with_suffix('.controller.json');owner = json.loads(p.read_text());owner['result_sha256'] = m.io.sha(marker)
    if damage == 'owner_running':owner['status'] = 'RUNNING'
    if damage == 'owner_sha':owner['result_sha256'] = '0'*64
    f.write(p, owner)
    if damage == 'canonical_marker':
        p = canonical/'reference_index_status.json';p.write_text(p.read_text()+' ')
    if damage == 'wrong_global':global_marker.write_text(global_marker.read_text()+' ')
    if damage == 'global_incomplete':f.write(global_marker, {'status': 'BUILDING_GLOBAL'})
    if damage == 'changed_parent':
        p = tmp_path/'curated/curation_status.json';p.write_text(p.read_text()+' ')
    with pytest.raises(ValueError):m.FamilyPolicy(ledger, canonical, global_marker)


@pytest.mark.parametrize('decision', ['candidate', 'review', 'drop'])
def test_unreservable_never_becomes_selected_candidate(tmp_path, decision):
    policy = m.FamilyPolicy(*fixture(tmp_path))
    try:
        if decision == 'candidate':
            with pytest.raises(ValueError):policy.apply(record('UNRESERVABLE', decision))
        else:assert policy.apply(record('UNRESERVABLE', decision))['metadata']['quality']['decision'] == decision
    finally:policy.close()


def test_raw_fence_includes_dropped_teacher_and_preserves_existing_risk(tmp_path):
    # Pure fence calculation: row2 represents a dropped teacher in the complete
    # raw ledger, absent from retained outputs, with a heldout alias of row0.
    policy = m.FamilyPolicy.__new__(m.FamilyPolicy);policy.raw = sqlite3.connect(':memory:');policy.raw_rows = 3
    policy.raw.execute('CREATE TABLE raw(source_row INTEGER PRIMARY KEY,strict_group TEXT,family TEXT)')
    policy.raw.executemany('INSERT INTO raw VALUES(?,?,?)', [
        (0, '000000000100'+'0'*52, '1'*64), (1, '000000000003'+'0'*52, '2'*64),
        (2, '000000000006'+'0'*52, '1'*64)])
    policy.verify = lambda **kwargs: None
    db = sqlite3.connect(':memory:');db.execute('CREATE TABLE families(id TEXT PRIMARY KEY,split INTEGER,risk INTEGER)')
    db.execute('INSERT INTO families VALUES(?,0,4)', ('1'*64,))
    counts = policy.seed_raw_science_fences(db)
    assert counts == {'raw_reference_rows': 3, 'unreservable_rows': 0}
    assert db.execute('SELECT split,risk FROM families WHERE id=?', ('1'*64,)).fetchone() == (2, 4)
    assert db.execute('SELECT split FROM families WHERE id=?', ('2'*64,)).fetchone() == (1,)
    db.close();policy.raw.close()


@pytest.mark.parametrize('damage', ['gap', 'short', 'extra'])
def test_raw_fence_requires_exact_complete_contiguous_coverage(damage):
    policy = m.FamilyPolicy.__new__(m.FamilyPolicy);policy.raw = sqlite3.connect(':memory:');policy.raw_rows = 2
    policy.raw.execute('CREATE TABLE raw(source_row INTEGER PRIMARY KEY,strict_group TEXT,family TEXT)')
    indices = [0, 2] if damage == 'gap' else [0] if damage == 'short' else [0, 1, 2]
    policy.raw.executemany('INSERT INTO raw VALUES(?,?,?)', [(n, 'a'*64, '1'*64) for n in indices])
    policy.verify = lambda **kwargs: None
    db = sqlite3.connect(':memory:');db.execute('CREATE TABLE families(id TEXT PRIMARY KEY,split INTEGER,risk INTEGER)')
    with pytest.raises(ValueError):policy.seed_raw_science_fences(db)
    db.close();policy.raw.close()


def test_runtime_parent_change_refused_and_family_cache_is_bounded(tmp_path):
    ledger, canonical, global_marker = fixture(tmp_path);policy = m.FamilyPolicy(ledger, canonical, global_marker)
    try:
        for n in range(5010):assert policy.reasons(f'{n+100:064x}') == ()
        assert len(policy.cache) == 5000
        global_marker.write_text(global_marker.read_text()+' ')
        with pytest.raises(ValueError):policy.verify(full=False)
    finally:policy.close()

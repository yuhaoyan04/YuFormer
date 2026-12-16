"""Synthetic contracts for the V2 overlay/inheritance helper. SOURCE_ONLY_UNRUN."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

P = Path(__file__).resolve().parents[1] / 'manual_family_overlay.py'
spec = importlib.util.spec_from_file_location('family_overlay_v2_candidate', P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def _write(path, value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':')).encode() + b'\n'
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _profile(parent=('a'*64, 'b'*64, 'c'*64)):
    origins = {
        'historical_review': {
            'expected_rows': 2, 'source_evidence_kind': 'review_envelope',
            'source_evidence_sha256': '1'*64, 'mapping_receipt_sha256': '2'*64,
            'decisions': {'review': 1, 'block': 1}, 'reason_codes': ['prior_review', 'prior_block'],
        },
        'new_mapping': {
            'expected_rows': 1, 'source_evidence_kind': 'quarantine_mapping_receipt',
            'source_evidence_sha256': '3'*64, 'mapping_receipt_sha256': '4'*64,
            'decisions': {'block': 1}, 'reason_codes': ['confirmed_wrong'],
        },
    }
    return {'schema': m.PROFILE_SCHEMA, 'status': m.PROFILE_STATUS,
        'final_data_release_issued': False,
        'parent_status_pins': {'global': parent[0], 'canonical': parent[1], 'previous_ledger': parent[2]},
        'origins': origins,
        'evidence_bindings': [
            {'origin':'historical_review','source_evidence_kind':'review_envelope',
             'source_evidence_sha256':'1'*64,'mapping_receipt_sha256':'2'*64,'expected_rows':2},
            {'origin':'new_mapping','source_evidence_kind':'quarantine_mapping_receipt',
             'source_evidence_sha256':'3'*64,'mapping_receipt_sha256':'4'*64,'expected_rows':1},
        ],
        'expected_counts': {'rows': 3, 'unique_canonical_families': 3,
            'origins': {'historical_review': 2, 'new_mapping': 1},
            'decisions': {'review': 1, 'block': 2}},
        'canonical_semantics_sources': {
            'question_family': {'path': 'sft/src/yuformer_sft/curation.py', 'sha256': '5'*64},
            'benchmark_normalizer': {'path': 'sft/src/yuformer_sft/decontamination.py', 'sha256': '6'*64},
        }}


def _rows():
    return [
        {'finding_key_sha256': 'a1'*32, 'origin': 'historical_review', 'decision': 'review',
         'canonical_question_sha256': 'b1'*32, 'source_evidence_sha256': '1'*64,
         'source_evidence_kind': 'review_envelope', 'mapping_receipt_sha256': '2'*64,
         'reason_code': 'prior_review'},
        {'finding_key_sha256': 'a2'*32, 'origin': 'historical_review', 'decision': 'block',
         'canonical_question_sha256': 'b2'*32, 'source_evidence_sha256': '1'*64,
         'source_evidence_kind': 'review_envelope', 'mapping_receipt_sha256': '2'*64,
         'reason_code': 'prior_block'},
        {'finding_key_sha256': 'a3'*32, 'origin': 'new_mapping', 'decision': 'block',
         'canonical_question_sha256': 'b3'*32, 'source_evidence_sha256': '3'*64,
         'source_evidence_kind': 'quarantine_mapping_receipt', 'mapping_receipt_sha256': '4'*64,
         'reason_code': 'confirmed_wrong'},
    ]


def _publish_profile(tmp_path, profile):
    path = tmp_path/'manual_profile.json'
    sha = _write(path, profile)
    _write(path.with_suffix('.controller.json'), {
        'status': m.PROFILE_CONTROLLER, 'result_sha256': sha})
    return path, sha


def _publish_overlay(tmp_path, rows, profile_sha, parents=('a'*64, 'b'*64, 'c'*64)):
    directory = tmp_path/'overlay'; directory.mkdir()
    data = directory/'manual_family_overlay.jsonl'
    data.write_bytes(b''.join(json.dumps(row, sort_keys=True, separators=(',', ':')).encode()+b'\n'
                                for row in rows))
    status = {'schema': m.OVERLAY_SCHEMA, 'status': m.OVERLAY_STATUS,
        'final_data_release_issued': False, 'profile_sha256': profile_sha,
        'parent_status_pins': {'global': parents[0], 'canonical': parents[1], 'previous_ledger': parents[2]},
        'output': {'file': data.name, 'rows': len(rows), 'bytes': data.stat().st_size,
                   'sha256': m.sha256_file(data)}}
    status_sha = _write(directory/'manual_family_overlay_status.json', status)
    _write(directory.with_suffix('.controller.json'), {
        'status': m.OVERLAY_CONTROLLER, 'result_sha256': status_sha})
    return directory


def _load(tmp_path, rows=None, profile=None):
    profile = _profile() if profile is None else profile
    path, profile_sha = _publish_profile(tmp_path, profile)
    overlay_dir = _publish_overlay(tmp_path, _rows() if rows is None else rows, profile_sha)
    return m.load_manual_family_overlay(overlay_dir, path,
        expected_profile_sha256=profile_sha, expected_global_sha256='a'*64,
        expected_canonical_sha256='b'*64, expected_previous_status_sha256='c'*64)


def test_external_population_profile_is_generic_and_typed(tmp_path):
    rows, proof = _load(tmp_path)
    assert len(rows) == 3
    assert proof['origin_counts'] == {'historical_review': 2, 'new_mapping': 1}
    assert proof['decision_counts'] == {'review': 1, 'block': 2}
    assert 'source_record_sha256' not in rows[0]


@pytest.mark.parametrize('damage', ['unknown_origin', 'bad_evidence_kind', 'bad_evidence_sha',
    'bad_mapping_receipt', 'duplicate_family', 'missing_row', 'wrong_global', 'bad_profile_count'])
def test_overlay_rejects_unbound_or_incomplete_external_mapping(tmp_path, damage):
    rows = _rows(); profile = _profile()
    if damage == 'unknown_origin': rows[0]['origin'] = 'unlisted'
    elif damage == 'bad_evidence_kind': rows[0]['source_evidence_kind'] = 'record_sha'
    elif damage == 'bad_evidence_sha': rows[0]['source_evidence_sha256'] = '9'*64
    elif damage == 'bad_mapping_receipt': rows[0]['mapping_receipt_sha256'] = '9'*64
    elif damage == 'duplicate_family': rows[2]['canonical_question_sha256'] = rows[0]['canonical_question_sha256']
    elif damage == 'missing_row': rows.pop()
    elif damage == 'bad_profile_count': profile['expected_counts']['rows'] = 16
    path, profile_sha = _publish_profile(tmp_path, profile)
    overlay_dir = _publish_overlay(tmp_path, rows, profile_sha)
    with pytest.raises(ValueError):
        m.load_manual_family_overlay(overlay_dir, path,
            expected_profile_sha256=profile_sha,
            expected_global_sha256=('z'*64 if damage == 'wrong_global' else 'a'*64),
            expected_canonical_sha256='b'*64, expected_previous_status_sha256='c'*64)


def test_old_hold_pairs_are_explicitly_inherited_and_superset_checked(tmp_path):
    previous = sqlite3.connect(':memory:'); rebuilt = sqlite3.connect(':memory:')
    for db in (previous, rebuilt):
        db.execute('CREATE TABLE holds(family TEXT, reason TEXT, PRIMARY KEY(family,reason))')
    old = [('1'*64, 'benchmark'), ('1'*64, 'component'), ('2'*64, 'canonical')]
    previous.executemany('INSERT INTO holds VALUES(?,?)', old)
    provenance = {'status_sha256':'a'*64, 'controller_sha256':'b'*64,
        'database_sha256':'c'*64, 'canonical_semantics_sha256':'d'*64,
        'pair_count':3, 'family_count':2}
    def add(db, family, reason): db.execute('INSERT OR IGNORE INTO holds VALUES(?,?)', (family, reason))
    result = m.inherit_hold_pairs(previous, rebuilt, add, provenance=provenance)
    assert result == {'inherited_hold_reason_pairs':3, 'inherited_hold_families':2}
    add(rebuilt, '3'*64, 'manual')
    assert m.verify_previous_hold_pairs(previous, rebuilt) == 3
    rebuilt.execute('DELETE FROM holds WHERE family=? AND reason=?', old[1])
    with pytest.raises(ValueError, match='historical hold pair missing'):
        m.verify_previous_hold_pairs(previous, rebuilt)
    previous.close(); rebuilt.close()


def test_previous_closed_ledger_requires_old_and_current_semantic_roles(tmp_path, monkeypatch):
    repo = tmp_path/'repo'; tools = repo/'tools'; tools.mkdir(parents=True)
    (tools/'manual_family_overlay.py').write_text('# candidate module root marker\n')
    monkeypatch.setattr(m, '__file__', str(tools/'manual_family_overlay.py'))
    source_pins = {}
    roles = {}
    for role, rel in (('family', 'sft/src/yuformer_sft/curation.py'),
                      ('benchmark', 'sft/src/yuformer_sft/decontamination.py')):
        path = repo/rel; path.parent.mkdir(parents=True, exist_ok=True)
        raw = ('synthetic '+role+' source\n').encode(); path.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest(); source_pins[str(path)] = sha
        roles[role] = {'path':rel, 'sha256':sha}
    ledger = tmp_path/'old-ledger'; ledger.mkdir()
    dbpath = ledger/'family_index.sqlite'
    olddb = sqlite3.connect(dbpath)
    olddb.execute('CREATE TABLE holds(family TEXT,reason TEXT,PRIMARY KEY(family,reason))')
    olddb.executemany('INSERT INTO holds VALUES(?,?)', [('1'*64,'benchmark'),('2'*64,'component')])
    olddb.commit(); olddb.close()
    dbsha = m.sha256_file(dbpath)
    status = {'status':m.PREVIOUS_STATUS, 'final_data_release_issued':False,
        'database':{'path':str(dbpath),'bytes':dbpath.stat().st_size,'sha256':dbsha,'writer_closed':True},
        'counts':{'hold_reason_rows':2,'held_families':2}, 'source_and_input_pins':source_pins}
    status_sha = _write(ledger/'family_review_status.json', status)
    control_sha = _write(ledger.with_suffix('.controller.json'),
        {'status':m.PREVIOUS_CONTROLLER,'result_sha256':status_sha})
    profile = _profile(parent=('a'*64,'b'*64,status_sha)); profile['canonical_semantics_sources']=roles
    # Pins in current canonical status must independently match every profile role.
    current = source_pins
    previous_db, proof = m.open_previous_ledger(ledger, expected_status_sha256=status_sha,
        expected_controller_sha256=control_sha, profile=profile, current_semantic_pins=current,
        source_root=repo)
    assert proof['pair_count']==2 and proof['family_count']==2
    previous_db.close()
    current[str(repo/'sft/src/yuformer_sft/curation.py')] = '0'*64
    with pytest.raises(ValueError, match='canonical semantics differ'):
        m.open_previous_ledger(ledger, expected_status_sha256=status_sha,
            expected_controller_sha256=control_sha, profile=profile, current_semantic_pins=current,
            source_root=repo)


def test_profile_is_bound_to_exact_parent_status_hashes(tmp_path):
    profile = _profile(); path, digest = _publish_profile(tmp_path, profile)
    with pytest.raises(ValueError):
        m.load_manual_profile(path, expected_profile_sha256=digest,
            expected_global_sha256='0'*64, expected_canonical_sha256='b'*64,
            expected_previous_status_sha256='c'*64)

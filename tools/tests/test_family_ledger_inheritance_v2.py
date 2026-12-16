"""End-to-end synthetic builder contract; never run against private inputs."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3

import pytest

HERE = Path(__file__).resolve().parent
BASE_TEST = HERE/'test_posttrain_family_review_ledger.py'
spec = importlib.util.spec_from_file_location('official_family_ledger_synthetic_fixture', BASE_TEST)
base_tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base_tests)
m = base_tests.m


def _write(path, value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()+b'\n'
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _parents_with_current_curation_binding(tmp_path):
    os.environ['YUFORMER_ROOT'] = str(tmp_path)
    args = base_tests.fixture(tmp_path)
    science, canonical, benchmark, curated, audit, components = args
    global_dir=tmp_path/'global';global_dir.mkdir(exist_ok=True)
    global_binding=m.lineage.make_binding_from_closure('global_merge',
        m.lineage.implementation_closure(m.ROOT,'global_merge'))
    global_status={'status':'GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE',
        'lineage':global_binding}
    global_sha=_write(global_dir/'merge_status.json',global_status)
    marker = curated/'curation_status.json'
    curation = json.loads(marker.read_text())
    closure = m.lineage.implementation_closure(m.ROOT, 'curation')
    curation['lineage'] = m.lineage.make_binding_from_closure('curation', closure,
        upstream_statuses=[{'stage':'global_merge','artifact_id':'global_pool',
            'path':'global/merge_status.json','status_sha256':global_sha,
            'lineage_sha256':global_binding['binding_sha256']}])
    curation_sha = _write(marker, curation)
    audit_value = json.loads(audit.read_text());audit_value['curation_status_sha256'] = curation_sha
    audit_sha = _write(audit, audit_value)
    component_status = components/'component_review_status.json'
    component_value = json.loads(component_status.read_text())
    component_value['source_and_input_pins'] = {str(marker):curation_sha, str(audit):audit_sha}
    _write(component_status, component_value)
    return args


def _prior_ledger(tmp_path, semantic_pins):
    directory = tmp_path/'previous-ledger';directory.mkdir()
    database = directory/'family_index.sqlite'
    db = sqlite3.connect(database)
    db.execute('CREATE TABLE holds(family TEXT,reason TEXT,PRIMARY KEY(family,reason))')
    db.executemany('INSERT INTO holds VALUES(?,?)', [('1'*64,'old-benchmark'),
        ('1'*64,'old-component'),('2'*64,'old-canonical')])
    db.commit();db.close()
    status = {'status':m.overlay.PREVIOUS_STATUS,'final_data_release_issued':False,
        'database':{'path':str(database),'bytes':database.stat().st_size,
            'sha256':m.io.sha(database),'writer_closed':True},
        'counts':{'hold_reason_rows':3,'held_families':2},
        'source_and_input_pins':semantic_pins}
    status_sha = _write(directory/'family_review_status.json',status)
    controller = directory.with_suffix('.controller.json')
    controller_sha = _write(controller, {'status':m.overlay.PREVIOUS_CONTROLLER,
        'result_sha256':status_sha})
    return directory,status_sha,controller_sha


def _manual_files(tmp_path, canonical_sha, prior_sha, global_sha):
    profile = {'schema':m.overlay.PROFILE_SCHEMA,'status':m.overlay.PROFILE_STATUS,
        'final_data_release_issued':False,
        'parent_status_pins':{'global':global_sha,'canonical':canonical_sha,'previous_ledger':prior_sha},
        'origins':{'new_confirmed':{'expected_rows':1,'decisions':{'block':1},
            'reason_codes':['confirmed_wrong']}},
        'evidence_bindings':[{'origin':'new_confirmed','source_evidence_kind':'quarantine_mapping',
            'source_evidence_sha256':'3'*64,'mapping_receipt_sha256':'4'*64,'expected_rows':1}],
        'expected_counts':{'rows':1,'unique_canonical_families':1,'origins':{'new_confirmed':1},
            'decisions':{'block':1}},
        'canonical_semantics_sources':{
            'family':{'path':'sft/src/yuformer_sft/curation.py',
                'sha256':m.lineage.implementation_closure(m.ROOT,'curation')['implementation_files']['sft/src/yuformer_sft/curation.py']},
            'benchmark':{'path':'sft/src/yuformer_sft/decontamination.py',
                'sha256':m.lineage.implementation_closure(m.ROOT,'curation')['implementation_files']['sft/src/yuformer_sft/decontamination.py']}}}
    profile_path=tmp_path/'manual-profile.json';profile_sha=_write(profile_path,profile)
    _write(profile_path.with_suffix('.controller.json'),{'status':m.overlay.PROFILE_CONTROLLER,
        'result_sha256':profile_sha})
    overlay=tmp_path/'manual-overlay';overlay.mkdir()
    row={'finding_key_sha256':'5'*64,'origin':'new_confirmed','decision':'block',
        'canonical_question_sha256':'6'*64,'source_evidence_sha256':'3'*64,
        'source_evidence_kind':'quarantine_mapping','mapping_receipt_sha256':'4'*64,
        'reason_code':'confirmed_wrong'}
    data=overlay/'manual_family_overlay.jsonl';data.write_text(json.dumps(row,sort_keys=True)+'\n')
    status={'schema':m.overlay.OVERLAY_SCHEMA,'status':m.overlay.OVERLAY_STATUS,
        'final_data_release_issued':False,'profile_sha256':profile_sha,
        'parent_status_pins':profile['parent_status_pins'],
        'output':{'file':data.name,'rows':1,'bytes':data.stat().st_size,'sha256':m.io.sha(data)}}
    status_sha=_write(overlay/'manual_family_overlay_status.json',status)
    _write(overlay.with_suffix('.controller.json'),{'status':m.overlay.OVERLAY_CONTROLLER,
        'result_sha256':status_sha})
    return profile_path,profile_sha,overlay


def test_official_builder_unions_previous_pairs_and_external_manual_holds(tmp_path):
    args = _parents_with_current_curation_binding(tmp_path)
    closure=m.lineage.implementation_closure(m.ROOT,'curation')
    previous,previous_sha,previous_controller_sha=_prior_ledger(tmp_path,closure['implementation_files'])
    canonical_sha=m.io.sha(args[1]/'reference_index_status.json')
    global_sha=m.io.sha(tmp_path/'global/merge_status.json')
    profile_path,profile_sha,overlay=_manual_files(tmp_path,canonical_sha,previous_sha,global_sha)
    science,canonical,benchmark,curated,audit,components=args
    result=m.build(science,canonical,benchmark,curated,audit,components,
        tmp_path/'new-ledger',tmp_path/'scratch',previous_ledger_dir=previous,
        previous_status_sha256=previous_sha,previous_controller_sha256=previous_controller_sha,
        manual_overlay_dir=overlay,manual_profile_path=profile_path,manual_profile_sha256=profile_sha)
    assert result['final_data_release_issued'] is False
    assert result['counts']['inherited_hold_reason_pairs']==3
    assert result['counts']['inherited_hold_families']==2
    newdb=sqlite3.connect(result['database']['path'])
    assert newdb.execute('SELECT count(*) FROM inherited_ledger').fetchone()[0]==1
    assert newdb.execute('SELECT count(*) FROM manual_evidence').fetchone()[0]==1
    assert newdb.execute('SELECT 1 FROM holds WHERE family=? AND reason=?',
        ('1'*64,'old-component')).fetchone() is not None
    assert newdb.execute('SELECT 1 FROM holds WHERE family=? AND reason=?',
        ('6'*64,'MANUAL_FAMILY_REVIEW:confirmed_wrong')).fetchone() is not None
    newdb.close()


def test_builder_cannot_skip_inheritance_or_external_mapping(tmp_path):
    args=_parents_with_current_curation_binding(tmp_path)
    with pytest.raises(ValueError,match='previous validated ledger'):
        m.build(*args,tmp_path/'new-ledger',tmp_path/'scratch')

import copy
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys

import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'sft/scripts'))
import science_resume_prefix as m
spec=importlib.util.spec_from_file_location('science_resume_fixture_adapter',ROOT/'sft/scripts/prepare_science_addon.py')
adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)


def write(path,value):path.write_text(json.dumps(value,sort_keys=True))


def fixture(tmp_path):
    old_source=tmp_path/'old_source.py';current=tmp_path/'current_source.py'
    code=(ROOT/'sft/scripts/prepare_science_addon.py').read_text();old_source.write_text(code);current.write_text(code)
    guard=tmp_path/'memory.json';guard.write_text('{}')
    schema=tmp_path/'sft/schemas/posttrain.schema.json';schema.parent.mkdir(parents=True);schema.write_text('{}')
    folder=tmp_path/'failed';folder.mkdir();index=folder/'candidate_index.sqlite';db=adapter.create_index(index)
    for row,decision in enumerate(('candidate','drop','review')):
        group=m.stable_hash(['prompt',row]);expected=m.stable_hash(['gold',row]);identifier=m.stable_hash([adapter.REPO,adapter.REVISION,adapter.FILE,row]);dialogue=m.stable_hash(['dialogue',row])
        db.execute('INSERT INTO source_reference_contracts VALUES(?,?,?,1)',(row,group,expected))
        db.execute('INSERT INTO source_variants VALUES(?,?,?,?,?,?,?,?)',(identifier,dialogue,group,row,'a'*64,expected,'"gold"',decision))
        if decision!='drop':db.execute('INSERT INTO records VALUES(?,?,?,?,?,?,?,?)',(identifier,dialogue,group,decision,'science','en',5,'{}'))
    db.commit();db.execute('PRAGMA wal_checkpoint(TRUNCATE)');db.close()
    decisions=folder/'decisions.jsonl'
    decisions.write_text(''.join(json.dumps({'source_file':adapter.FILE,'source_row':row,'decision':decision,'reasons':[reason]})+'\n'
        for row,decision,reason in [(1,'drop','invalid_control'),(2,'review','unresolved_reference'),(3,'review','UNCOMMITTED_EVENT_MUST_NOT_RESTORE')]))
    failed=tmp_path/'failed_status.json';owner=tmp_path/'failed_owner.json';qualification=tmp_path/'reader_proof.json'
    status={'status':'FAIL_SCIENCE_SOURCE_PREPARATION_NO_RELEASE','phase':'raw_rows','error_type':'MemoryError',
        'counts':{'source_rows':4},'source_pins':{str(current.resolve()):m.sha(old_source),str(guard.resolve()):m.sha(guard),str(schema.resolve()):m.sha(schema)},
        'tokenizer_sha256':'b'*64,'source_lock_sha256':'c'*64,'content_review_ledger':{'sha256':'d'*64},'quality_policy':'fixture_same_policy'}
    write(failed,status)
    write(owner,{'status':'FAIL_SCIENCE_PREPARATION_CONTROLLER_NO_RELEASE','returncode':1,
        'child_pid':999999999,'child_start_ticks':1,'command':['worker','--scratch',str(folder),'--memory-config',str(guard)]})
    write(qualification,{'status':'PASS_FIXED_REAL_FULL_SCIENCE_READER_AND_ALL_DURABLE_RAW_HASHES',
        'rows':adapter.EXPECTED_ROWS,'committed_prefix_rows_compared':3,'raw_asset_sha256':adapter.ASSET_SHA,
        'source_pins':{str(ROOT/'sft/scripts/science_parquet_reader.py'):m.sha(ROOT/'sft/scripts/science_parquet_reader.py')}})
    return dict(failed_status=failed,owner_status=owner,index=index,decisions=decisions,
                old_source=old_source,current_source=current,reader_qualification=qualification,out=tmp_path/'receipt')


def test_restore_uses_sqlite_commit_not_failed_telemetry_and_drops_uncommitted_audit_tail(tmp_path):
    args=fixture(tmp_path);result=m.prepare_receipt(**args)
    assert result['durable_rows']==3 and result['observed_failed_rows_not_cursor']==4
    assert result['uncommitted_observed_rows_to_replay']==1
    assert result['stats']==dict(source_rows=3,adapter_review=0,exact_dialogue_duplicate=0,
        decision_candidate=1,decision_review=1,decision_drop=1)
    assert result['reasons']=={'invalid_control':1,'unresolved_reference':1}
    assert 'UNCOMMITTED' not in Path(result['prefix_decisions']).read_text()


@pytest.mark.parametrize('damage',['policy_function','per_record_loop','dependency','reader_count','reader_asset','source_owner','live_owner'])
def test_resume_requires_same_policy_inputs_real_reader_and_exited_owner(tmp_path,damage):
    args=fixture(tmp_path)
    if damage=='policy_function':args['current_source'].write_text(args['current_source'].read_text().replace('strict_science_columns_v1','different_transform'))
    if damage=='per_record_loop':args['current_source'].write_text(args['current_source'].read_text().replace("stats['source_rows'] += 1","stats['source_rows'] += 2"))
    if damage=='dependency':(tmp_path/'memory.json').write_text('changed')
    if damage in ('reader_count','reader_asset'):
        value=json.loads(args['reader_qualification'].read_text());value['committed_prefix_rows_compared' if damage=='reader_count' else 'raw_asset_sha256']=2 if damage=='reader_count' else '0'*64;write(args['reader_qualification'],value)
    if damage in ('source_owner','live_owner'):
        value=json.loads(args['owner_status'].read_text())
        if damage=='source_owner':value['command'][value['command'].index('--scratch')+1]=str(tmp_path/'unrelated')
        else:
            import os
            value['child_pid']=os.getpid();value['child_start_ticks']=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
        write(args['owner_status'],value)
    with pytest.raises(ValueError):m.prepare_receipt(**args)


@pytest.mark.parametrize('damage',['row_gap','missing_variant','null_reference','variant_id','already_reconciled','unqualified_failures'])
def test_partial_sqlite_must_be_contiguous_bound_and_in_raw_stage(tmp_path,damage):
    args=fixture(tmp_path);db=sqlite3.connect(args['index'])
    if damage=='row_gap':db.execute('DELETE FROM source_reference_contracts WHERE source_row=1')
    if damage=='missing_variant':db.execute('DELETE FROM source_variants WHERE source_row=1')
    if damage=='null_reference':db.execute('UPDATE source_variants SET expected_sha=NULL WHERE source_row=1')
    if damage=='variant_id':db.execute("UPDATE source_variants SET id=? WHERE source_row=1",('0'*64,))
    if damage=='already_reconciled':db.execute('CREATE TABLE source_expected_conflicts(group_id TEXT)')
    if damage=='unqualified_failures':db.execute('INSERT INTO source_failures VALUES(1,?)',('requires other qualification',))
    db.commit();db.close()
    with pytest.raises(ValueError):m.prepare_receipt(**args)


def test_read_only_prefix_clones_exactly_and_next_commit_never_changes_original(tmp_path):
    args=fixture(tmp_path);result=m.prepare_receipt(**args);original=m.sha(args['index']);scratch=tmp_path/'clone';scratch.mkdir()
    db,stats,reasons,restored=m.clone_receipt(args['out']/'resume_receipt.json',scratch,args['current_source'],
        protected_inodes=set(),active_contract=result['resume_contract'])
    assert m.sha(scratch/'candidate_index.sqlite')==original
    db.execute('INSERT INTO source_reference_contracts VALUES(3,?,?,1)',('e'*64,'f'*64));db.commit();db.close()
    assert m.sha(args['index'])==original and stats['source_rows']==3
    assert (scratch/'decisions.jsonl').read_bytes()==Path(result['prefix_decisions']).read_bytes()


@pytest.mark.parametrize('field',['tokenizer_sha256','source_lock_sha256','review_ledger_sha256','memory_config_sha256','schema_sha256','quality_policy'])
def test_shape_compatible_but_different_active_contract_is_rejected(tmp_path,field):
    args=fixture(tmp_path);result=m.prepare_receipt(**args);scratch=tmp_path/'clone';scratch.mkdir()
    active={**result['resume_contract'],field:'different'}
    with pytest.raises(ValueError,match='contract mismatch'):
        m.clone_receipt(args['out']/'resume_receipt.json',scratch,args['current_source'],protected_inodes=set(),active_contract=active)
    assert not (scratch/'candidate_index.sqlite').exists()


def test_active_reader_and_protected_inode_block_cache_advice_or_clone(tmp_path):
    args=fixture(tmp_path)
    with args['index'].open('rb'):
        with pytest.raises(ValueError,match='active reader'):m.prepare_receipt(**args)
    result=m.prepare_receipt(**args);scratch=tmp_path/'clone';scratch.mkdir()
    with pytest.raises(ValueError,match='protected'):
        m.clone_receipt(args['out']/'resume_receipt.json',scratch,args['current_source'],
            protected_inodes={tuple(m.stamp(args['index'])[:2])},active_contract=result['resume_contract'])


def test_each_decision_audit_uses_an_index_instead_of_rescanning_all_source_variants(tmp_path,monkeypatch):
    args=fixture(tmp_path);connect=sqlite3.connect;plans=[]
    class AuditedConnection(sqlite3.Connection):
        def execute(self,sql,parameters=()):
            if sql.startswith('SELECT decision FROM source_variants WHERE'):
                plan=super().execute('EXPLAIN QUERY PLAN '+sql,parameters).fetchall();plans.extend(plan)
                assert not any('SCAN source_variants' in row[3] for row in plan),plan
            return super().execute(sql,parameters)
    def audited_connect(*args,**kwargs):return connect(*args,**kwargs,factory=AuditedConnection)
    monkeypatch.setattr(m.sqlite3,'connect',audited_connect)
    result=m.prepare_receipt(**args)
    assert result['durable_rows']==3 and len(plans)==2

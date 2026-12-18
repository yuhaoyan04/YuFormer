"""Synthetic contract drafts. The authoring agent did not import or run these."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

HERE=Path(__file__).resolve()
CONTROLLER=HERE.parents[1]/'posttrain_data_dag_controller.py'
spec=importlib.util.spec_from_file_location('posttrain_data_dag_candidate',CONTROLLER)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def _ref(path,kind='control_file'):
    p=Path(path);st=p.lstat()
    return {'path':str(p),'kind':kind,'bytes':st.st_size,
        'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
        'stat':{'dev':st.st_dev,'ino':st.st_ino,'bytes':st.st_size,'mode':st.st_mode,
            'nlink':st.st_nlink,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns},
        'identity_receipt_sha256':'a'*64}


def _source_dir_ref(path):
    p=Path(path);st=p.stat()
    return {'path':str(p),'kind':'source_directory','bytes':st.st_size,'sha256':'a'*64,
        'stat':{'dev':st.st_dev,'ino':st.st_ino,'bytes':st.st_size,'mode':st.st_mode,
            'nlink':st.st_nlink,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns},
        'identity_receipt_sha256':'b'*64}

def _stat_asset_ref(path):
    p=Path(path);st=p.stat()
    return {'path':str(p),'kind':'data_asset','bytes':st.st_size,'sha256':'f'*64,
        'stat':{'dev':st.st_dev,'ino':st.st_ino,'bytes':st.st_size,'mode':st.st_mode,
            'nlink':st.st_nlink,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns},
        'identity_receipt_sha256':'e'*64}

_FIXTURE_COUNTER = 0

def _fixture(tmp_path):
    global _FIXTURE_COUNTER
    ordinal = _FIXTURE_COUNTER
    _FIXTURE_COUNTER += 1
    root=tmp_path/f'worktree-{ordinal}';root.mkdir()
    out=tmp_path/f'attempt-{ordinal}'
    names=['src_math','src_code','src_chat','src_infinity','reserve','merge','provisional',
           'candidate_audit','benchmarks','components','family_ledger','family_final','final_audit']
    kinds=['source_prepare']*3+['infinity_source_prepare','question_reservation','global_merge',
        'provisional_curation','candidate_audit','benchmark_audit','component_review','family_ledger',
        'family_curation','final_candidate_audit']
    deps=[[],[],[],[],names[:4],names[:4],[names[4],names[5]],[names[4],names[6]],
          [names[6],names[7]],[names[6],names[7]],[names[5],names[6],names[7],names[8],names[9]],
          [names[4],names[5],names[10]],[names[4],names[11]]]
    def file_ref(name,kind='control_file'):
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('synthetic '+name+'\n')
        return _ref(p,kind)
    science_benchmark=file_ref('science-benchmark-status.json');config=file_ref('config.json');schema=file_ref('schema.json');graph=file_ref('graph.json');memory=file_ref('memory.json')
    catalog=file_ref('catalog.json');contract=file_ref('contract.json');profile=file_ref('manual-profile.json')
    tokenizer=file_ref('tokenizer.bin','data_asset')
    acq=root/'acquisitions'/'source';acq.mkdir(parents=True)
    acquisition=_source_dir_ref(acq)
    prev=root/'previous-ledger';prev.mkdir()
    previous=_source_dir_ref(prev)
    overlay=root/'manual-overlay';overlay.mkdir()
    manual=_source_dir_ref(overlay)
    def dep(name):return {'path':str(out/'stages'/name),'kind':'dependency_output','producer_stage':name}
    stages=[]
    for n,k,d in zip(names,kinds,deps):
        entry={'name':n,'kind':k,'depends_on':sorted(d),'expected_status':mod.STAGE_STATUS[k],
            'inputs':{},'output_root':str(out/'stages'/n),'resource':{'wall_seconds':600,'cpu_seconds':600,
                'as_bytes':1024**3,'fsize_bytes':64<<20,'log_bytes':65536,'tree_bytes':16<<20,
                'read_charge_upper_bytes':1000,'db_journal_charge_upper_bytes':1000}}
        if k=='source_prepare':entry.update(source_id=n,inputs={'acquisition':acquisition,'tokenizer':tokenizer})
        elif k=='infinity_source_prepare':entry.update(source_id='infinity_core',subset='7M_core',inputs={'acquisition':acquisition,'tokenizer':tokenizer})
        elif k=='question_reservation':entry['inputs']={'config':config,**{n:dep(n) for n in d}}
        elif k=='global_merge':entry['inputs']={'config':config,**{n:dep(n) for n in d}}
        elif k=='provisional_curation':entry.update(inputs={'config':config,'global':dep('merge'),'reservation':dep('reserve')},scratch_root=str(out/'scratch'/n))
        elif k=='candidate_audit':entry.update(lineage_stage='curation',inputs={'corpus':dep('provisional'),'roster':dep('reserve'),'schema':schema,'tokenizer':tokenizer},scratch_root=str(out/'scratch'/n))
        elif k=='benchmark_audit':entry.update(inputs={'config':config,'catalog':catalog,'corpus':dep('provisional'),'contract':contract},scratch_root=str(out/'scratch'/n))
        elif k=='component_review':entry['inputs']={'corpus':dep('provisional'),'audit':dep('candidate_audit'),'graph':graph,'memory_config':memory}
        elif k=='family_ledger':entry.update(inputs={'science':acquisition,'canonical':config,'benchmark':science_benchmark,'selected_benchmark':dep('benchmarks'),'curated':dep('provisional'),
            'audit':dep('candidate_audit'),'components':dep('components'),'previous_ledger':previous,'manual_overlay':manual,'manual_profile':profile},
            scratch_root=str(out/'scratch'/n),previous_status_sha256='a'*64,previous_controller_sha256='b'*64,manual_profile_sha256='c'*64)
        elif k=='family_curation':entry.update(inputs={'config':config,'ledger':dep('family_ledger'),'global':dep('merge'),'reservation':dep('reserve')},scratch_root=str(out/'scratch'/n))
        else:entry.update(lineage_stage='family_curation',inputs={'corpus':dep('family_final'),'roster':dep('reserve'),'schema':schema,'tokenizer':tokenizer},scratch_root=str(out/'scratch'/n))
        stages.append(entry)
    pins=[]
    for rel,_mode in mod.SCRIPTS.values():
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# pinned synthetic source\n')
        pins.append(_ref(p))
    pins.append(_ref(CONTROLLER))
    pins=list({x['path']:x for x in pins}.values())
    plan={'schema':mod.PLAN_SCHEMA,'status':'ROOT_SCOPE_BOUND_CANDIDATE_DAG_NOT_RELEASE',
        'attempt_id':'synthetic-attempt-0001','attempt_root':str(out),'source_root':str(root),
        'runtime':{'python':str(Path(sys.executable).resolve()),'python_ref':_stat_asset_ref(Path(sys.executable).resolve()),
            'environment':{'YUFORMER_ROOT':str(root),'PATH':os.environ.get('PATH','')}},
        'source_pins':pins,'completed_stage_refs':[],'stages':stages,
        'final_data_release_issued':False,'semantic_release':False}
    encoded=json.dumps(plan,sort_keys=True,separators=(',',':')).encode();plan_sha=hashlib.sha256(encoded).hexdigest()
    scope={'schema':mod.SCOPE_SCHEMA,'status':mod.SCOPE_STATUS,'attempt_id':plan['attempt_id'],
        'plan_sha256':plan_sha,'source_root':str(root),'source_pins':pins,'runtime':plan['runtime'],'completed_stage_refs':[],
        'resource_admission':{'admitted':True,'raw_memory_bytes':17*1024**3,
            'effective_memory_bytes':32*1024**3,'evidence_sha256':'d'*64,'outer_limits_enforced':True,
            'total_input_read_cap_bytes':1<<20,'total_output_tree_cap_bytes':1<<30,
            'combined_read_db_cap_bytes':32*1024**3},
        'stage_grants':[{'name':s['name'],'stage':copy.deepcopy(s),'scope_sha256':'e'*64} for s in stages]}
    return plan,scope,plan_sha,root


def _rebind(plan,scope):
    raw=json.dumps(plan,sort_keys=True,separators=(',',':')).encode()
    digest=hashlib.sha256(raw).hexdigest();scope['plan_sha256']=digest
    return digest


def test_complete_candidate_dag_validates_without_marking_release(tmp_path):
    plan,scope,digest,root=_fixture(tmp_path)
    stages=mod.validate_plan_scope(plan,scope,digest,root)
    assert len(stages)==13
    assert plan['final_data_release_issued'] is False
    assert 'family_ledger' in stages and stages['family_final']['kind']=='family_curation'


def test_reservation_and_merge_require_every_standard_and_infinity_source(tmp_path):
    plan,scope,digest,root=_fixture(tmp_path)
    plan['stages'][5]['depends_on'].remove('src_infinity')
    digest=_rebind(plan,scope)
    with pytest.raises(mod.DagError):mod.validate_plan_scope(plan,scope,digest,root)


def test_scope_cannot_change_a_manual_or_previous_ledger_path(tmp_path):
    plan,scope,digest,root=_fixture(tmp_path)
    plan['stages'][10]['previous_status_sha256']='f'*64
    digest=_rebind(plan,scope)
    with pytest.raises(mod.DagError):mod.validate_plan_scope(plan,scope,digest,root)


def test_invalid_release_claim_and_unrequested_pack_fail_closed(tmp_path):
    plan,scope,digest,root=_fixture(tmp_path)
    plan['semantic_release']=True
    digest=_rebind(plan,scope)
    with pytest.raises(mod.DagError):mod.validate_plan_scope(plan,scope,digest,root)
    plan,scope,digest,root=_fixture(tmp_path)
    plan['stages'].append({'name':'pack','kind':'pack'})
    with pytest.raises(mod.DagError):mod.validate_plan_scope(plan,scope,digest,root)


def test_global_read_plus_db_charge_must_fit_original32gib(tmp_path):
    plan,scope,digest,root=_fixture(tmp_path)
    plan['stages'][5]['resource']['read_charge_upper_bytes']=32*1024**3
    scope['stage_grants'][5]['stage']=copy.deepcopy(plan['stages'][5])
    scope['resource_admission']['total_input_read_cap_bytes']=32*1024**3
    digest=_rebind(plan,scope)
    with pytest.raises(mod.DagError):mod.validate_plan_scope(plan,scope,digest,root)


def test_resume_requires_closed_prior_controller_and_exact_marker_hash(tmp_path):
    plan,_,_,_=_fixture(tmp_path)
    stage=plan['stages'][0];out=Path(stage['output_root']);out.mkdir(parents=True)
    marker=out/mod.MARKER_NAME[stage['kind']]
    marker.write_text(json.dumps({'status':stage['expected_status'],'final_data_release_issued':False,'semantic_release':False})+'\n')
    marker_sha=hashlib.sha256(marker.read_bytes()).hexdigest()
    marker_raw,marker_identity=mod._read_file(marker,mod.MAX_MARKER,marker_sha)
    marker_value=mod._json(marker_raw)
    prior_stage={'name':stage['name'],'kind':stage['kind'],'status':'CHILD_CLOSED_MARKER_BOUND_NOT_RELEASE',
        'returncode':0,'marker':marker_identity,'marker_status':stage['expected_status'],'output_root':str(out),
        'output_identity':mod._directory_identity(out),
        'marker_value_sha256':hashlib.sha256(json.dumps(marker_value,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
    prior={'status':'INCOMPLETE_DAG_NO_RELEASE','attempt_id':'old-attempt','final_data_release_issued':False,
        'semantic_release':False,'pack_created':False,'owned_child_tree_closed':True,'stages':[prior_stage]}
    status=tmp_path/'prior-controller.json';status.write_text(json.dumps(prior)+'\n')
    ref={'name':stage['name'],'kind':stage['kind'],'output_root':str(out),
        'controller_status_path':str(status),'controller_status_sha256':hashlib.sha256(status.read_bytes()).hexdigest(),
        'marker_path':str(marker),'marker_sha256':marker_sha,'previous_attempt_id':'old-attempt'}
    plan['completed_stage_refs']=[ref]
    plan['stages'][0]['output_root']=str(out)
    resumed,records=mod._resume_prefix(plan)
    assert list(resumed)==[stage['name']] and records[stage['name']]['marker']['sha256']==marker_sha
    prior['owned_child_tree_closed']=False;status.write_text(json.dumps(prior)+'\n')
    with pytest.raises(mod.DagError):mod._resume_prefix(plan)


def test_pipe_drain_caps_log_and_keeps_draining_child(tmp_path):
    child=subprocess.Popen([sys.executable,'-c','import os; os.write(1,b"x"*65536)'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    kept,dropped=mod._drain(child,tmp_path/'bounded.log',17,__import__('time').monotonic()+10)
    assert child.wait()==0 and kept==17 and dropped==65536-17
    assert (tmp_path/'bounded.log').stat().st_size==17


def test_real_controller_cli_runs_closed_children_and_binds_observed_markers(tmp_path):
    plan,scope,_,root=_fixture(tmp_path)
    marker_by_script={
        'sft/scripts/prepare_posttrain_corpus.py':('preparation_status.json',mod.STAGE_STATUS['source_prepare']),
        'sft/scripts/prepare_infinity_addon.py':('preparation_status.json',mod.STAGE_STATUS['infinity_source_prepare']),
        'sft/scripts/build_question_reservations.py':('reservation_status.json',mod.STAGE_STATUS['question_reservation']),
        'sft/scripts/merge_posttrain_corpus.py':('merge_status.json',mod.STAGE_STATUS['global_merge']),
        'sft/scripts/curate_posttrain_dataset.py':('curation_status.json',mod.STAGE_STATUS['provisional_curation']),
        'sft/scripts/audit_curated_candidates.py':('audit_status.json',mod.STAGE_STATUS['candidate_audit']),
        'tools/audit_curated_all_benchmarks.py':('all_reference_selected_status.json',mod.STAGE_STATUS['benchmark_audit']),
        'tools/review_posttrain_components.py':('component_review_status.json',mod.STAGE_STATUS['component_review']),
        'tools/build_posttrain_family_review_ledger.py':('family_review_status.json',mod.STAGE_STATUS['family_ledger']),
        'tools/curate_posttrain_with_family_policy.py':('curation_status.json',mod.STAGE_STATUS['family_curation']),
    }
    for rel,(marker,status) in marker_by_script.items():
        script=root/rel
        script.parent.mkdir(parents=True,exist_ok=True)
        script.write_text(
            'import json,sys\nfrom pathlib import Path\n'
            'args=sys.argv[1:]; out=Path(args[args.index("--out")+1])\n'
            f'marker={marker!r}; status={status!r}\n'
            'dest=out if out.suffix==".json" else out/marker\n'
            'dest.parent.mkdir(parents=True,exist_ok=True)\n'
            'dest.write_text(json.dumps({"status":status,"final_data_release_issued":False,"semantic_release":False})+"\\n")\n'
        )
    # The same candidate-audit script serves the final audit and emits the
    # same candidate-only marker contract.
    audit_script=root/'sft/scripts/audit_curated_candidates.py'
    audit_script.write_text(audit_script.read_text().replace(
        f"status={mod.STAGE_STATUS['candidate_audit']!r}",
        f"status={mod.STAGE_STATUS['final_candidate_audit']!r}"))
    plan['source_pins']=[]
    for rel,_mode in mod.SCRIPTS.values():
        p=root/rel
        plan['source_pins'].append(_ref(p))
    plan['source_pins'].append(_ref(CONTROLLER))
    plan['source_pins']=list({x['path']:x for x in plan['source_pins']}.values())
    scope['source_pins']=plan['source_pins']
    digest=_rebind(plan,scope)
    scope['stage_grants']=[{'name':s['name'],'stage':copy.deepcopy(s),'scope_sha256':'e'*64} for s in plan['stages']]
    scope['plan_sha256']=digest
    plan_path=tmp_path/'plan.json';scope_path=tmp_path/'scope.json'
    plan_path.write_text(json.dumps(plan,sort_keys=True,separators=(',',':')))
    scope_path.write_text(json.dumps(scope,sort_keys=True,separators=(',',':')))
    plan_file_sha=hashlib.sha256(plan_path.read_bytes()).hexdigest()
    scope_file_sha=hashlib.sha256(scope_path.read_bytes()).hexdigest()
    state_dir=Path(plan['attempt_root'])/'controller'
    proc=subprocess.run([sys.executable,str(CONTROLLER),'--plan',str(plan_path),'--plan-sha256',plan_file_sha,
        '--scope',str(scope_path),'--scope-sha256',scope_file_sha,'--state-dir',str(state_dir)],
        cwd=str(root),capture_output=True,text=True,timeout=120)
    assert proc.returncode==0,proc.stderr+proc.stdout
    terminal=json.loads((state_dir/'controller_status.json').read_text())
    assert terminal['status']=='DAG_CHILDREN_RECORDED_NOT_TRAINING_RELEASE'
    assert terminal['owned_child_tree_closed'] is True
    assert terminal['final_data_release_issued'] is False and terminal['semantic_release'] is False
    assert len(terminal['stages'])==len(plan['stages'])
    assert all(row['marker']['sha256'] and row['returncode']==0 for row in terminal['stages'])


def test_dependency_marker_and_output_identity_are_rechecked_before_use(tmp_path):
    out=tmp_path/'producer';out.mkdir()
    marker=out/mod.MARKER_NAME['source_prepare']
    marker.write_text(json.dumps({'status':mod.STAGE_STATUS['source_prepare'],
        'final_data_release_issued':False,'semantic_release':False},sort_keys=True)+'\n')
    raw,marker_id=mod._read_file(marker,mod.MAX_MARKER)
    value=mod._json(raw)
    producer={'status':'CHILD_CLOSED_MARKER_BOUND_NOT_RELEASE','output_root':str(out),
        'output_identity':mod._directory_identity(out),'marker':marker_id,
        'marker_status':value['status'],'marker_value_sha256':hashlib.sha256(
            json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
    ref={'path':str(out),'kind':'dependency_output','producer_stage':'src'}
    assert mod._verify_dependency(producer,ref,'source_prepare','downstream')['sha256']==marker_id['sha256']
    marker.write_text(json.dumps({'status':mod.STAGE_STATUS['source_prepare'],
        'final_data_release_issued':False,'semantic_release':False,'changed':True},sort_keys=True)+'\n')
    with pytest.raises(mod.DagError,match='sha_mismatch'):
        mod._verify_dependency(producer,ref,'source_prepare','downstream')


def test_dependency_marker_same_bytes_on_replacement_inode_is_rejected(tmp_path):
    out=tmp_path/'producer';out.mkdir()
    marker=out/mod.MARKER_NAME['source_prepare']
    payload=(json.dumps({'status':mod.STAGE_STATUS['source_prepare'],
        'final_data_release_issued':False,'semantic_release':False},sort_keys=True)+'\n').encode()
    marker.write_bytes(payload);raw,marker_id=mod._read_file(marker,mod.MAX_MARKER)
    value=mod._json(raw)
    producer={'status':'CHILD_CLOSED_MARKER_BOUND_NOT_RELEASE','output_root':str(out),
        'output_identity':mod._directory_identity(out),'marker':marker_id,
        'marker_status':value['status'],'marker_value_sha256':hashlib.sha256(
            json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
    ref={'path':str(out),'kind':'dependency_output','producer_stage':'src'}
    old_fd=os.open(marker,os.O_RDONLY)
    try:
        old_inode=os.fstat(old_fd).st_ino
        replacement=out/'replacement-marker.tmp'
        replacement.write_bytes(payload)
        assert replacement.stat().st_ino!=old_inode
        os.replace(replacement,marker)
        assert marker.stat().st_ino!=old_inode
    finally:
        os.close(old_fd)
    with pytest.raises(mod.DagError,match='dependency_output_identity_changed|dependency_marker_identity_changed'):
        mod._verify_dependency(producer,ref,'source_prepare','downstream')


def test_bootstrap_rejects_caller_supplied_arbitrary_argv(tmp_path):
    arbitrary={'argv':['/bin/sh','-c','touch /tmp/untrusted'],
        'env':{},'limits':{'as_bytes':1,'fsize_bytes':1,'cpu_seconds':1}}
    encoded=json.dumps(arbitrary).encode().hex()
    with pytest.raises(mod.DagError,match='bootstrap_payload_shape'):
        mod._resolve_stage_bootstrap(encoded)


def test_bootstrap_derives_only_the_next_stage_command_from_bound_plan(tmp_path):
    plan,scope,_,root=_fixture(tmp_path)
    plan_path=tmp_path/'plan.json';scope_path=tmp_path/'scope.json'
    plan_sha=_rebind(plan,scope);plan_raw=json.dumps(plan,sort_keys=True,separators=(',',':')).encode()
    scope['plan_sha256']=plan_sha
    scope_raw=json.dumps(scope,sort_keys=True,separators=(',',':')).encode()
    plan_path.write_bytes(plan_raw);scope_path.write_bytes(scope_raw)
    scope_sha=hashlib.sha256(scope_raw).hexdigest()
    state_dir=Path(plan['attempt_root'])/'controller';state_dir.mkdir(parents=True)
    state={'schema':'yuformer-posttrain-data-dag-run-v1','status':'RUNNING_NOT_RELEASE',
        'attempt_id':plan['attempt_id'],'plan_sha256':plan_sha,'root_scope_sha256':scope_sha,
        'owned_child_tree_closed':True,'stages':[]}
    (state_dir/'controller_status.json').write_text(json.dumps(state,sort_keys=True)+'\n')
    payload={'schema':'yuformer-posttrain-stage-bootstrap-v1','plan_path':str(plan_path),
        'plan_sha256':hashlib.sha256(plan_raw).hexdigest(),'scope_path':str(scope_path),
        'scope_sha256':scope_sha,'stage_name':plan['stages'][0]['name'],'state_dir':str(state_dir)}
    spec=mod._resolve_stage_bootstrap(json.dumps(payload,separators=(',',':')).encode().hex())
    assert spec['argv']==mod._argv(plan['stages'][0],root,plan['runtime']['python'])
    assert spec['limits']==plan['stages'][0]['resource']
    payload['stage_name']=plan['stages'][1]['name']
    with pytest.raises(mod.DagError,match='bootstrap_not_next_stage'):
        mod._resolve_stage_bootstrap(json.dumps(payload,separators=(',',':')).encode().hex())


@pytest.mark.parametrize('escape_session',[False,True])
def test_cleanup_reaps_owned_descendant_after_parent_exit_without_reaping_other_group(tmp_path,escape_session):
    mod._enable_child_subreaper()
    parent_pid_file=tmp_path/'parent.pid';child_pid_file=tmp_path/'child.pid'
    child=('import os,time; from pathlib import Path; Path('+repr(str(child_pid_file))+').write_text(str(os.getpid())); time.sleep(60)')
    parent=('import os,subprocess,sys,time; from pathlib import Path; '
        'Path('+repr(str(parent_pid_file))+').write_text(str(os.getpid())); '
        'subprocess.Popen([sys.executable,"-c",'+repr(child)+'],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session='+repr(escape_session)+'); '
        'deadline=time.monotonic()+5\n'
        'while not Path('+repr(str(child_pid_file))+').exists() and time.monotonic()<deadline: time.sleep(.01)\n'
        'sys.exit(9)')
    unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True,
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    proc=None
    try:
        baseline=mod._owned_children_baseline()
        proc=subprocess.Popen([sys.executable,'-c',parent],start_new_session=True,
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        pgid=proc.pid
        mod._bind_owned_tree(proc,baseline)
        assert proc.wait(timeout=10)==9
        child_pid=int(child_pid_file.read_text())
        closed,cleanup_error=mod._cleanup_owned_tree(proc,pgid)
        assert cleanup_error is None
        assert closed is True
        assert mod._group_alive(pgid) is False
        assert not Path(f'/proc/{child_pid}/stat').exists()
        assert unrelated.poll() is None
    finally:
        if proc is not None:
            mod._cleanup_owned_tree(proc,proc.pid)
        if unrelated.poll() is None:
            unrelated.terminate();unrelated.wait(timeout=10)


def test_real_controller_cli_reaps_stage_descendant_after_nonzero_parent_exit(tmp_path):
    plan,scope,_,worktree=_fixture(tmp_path)
    parent_pid_file=tmp_path/'stage-parent.pid';child_pid_file=tmp_path/'stage-child.pid'
    child=('import os,time; from pathlib import Path; Path('+repr(str(child_pid_file))+').write_text(str(os.getpid())); time.sleep(60)')
    first_script=worktree/mod.SCRIPTS['source_prepare'][0]
    first_script.parent.mkdir(parents=True,exist_ok=True)
    parent=('import os,subprocess,sys,time; from pathlib import Path; '
        'Path('+repr(str(parent_pid_file))+').write_text(str(os.getpid())); '
        'subprocess.Popen([sys.executable,"-c",'+repr(child)+'],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); '
        'deadline=time.monotonic()+5\n'
        'while not Path('+repr(str(child_pid_file))+').exists() and time.monotonic()<deadline: time.sleep(.01)\n'
        'sys.exit(9)')
    first_script.write_text(parent)
    pins=[]
    for rel,_mode in mod.SCRIPTS.values():pins.append(_ref(worktree/rel))
    pins.append(_ref(CONTROLLER))
    plan['source_pins']=list({x['path']:x for x in pins}.values())
    scope['source_pins']=plan['source_pins']
    digest=_rebind(plan,scope)
    plan_raw=json.dumps(plan,sort_keys=True,separators=(',',':')).encode()
    scope['plan_sha256']=digest
    scope_raw=json.dumps(scope,sort_keys=True,separators=(',',':')).encode()
    plan_path=tmp_path/'failure-plan.json';scope_path=tmp_path/'failure-scope.json'
    plan_path.write_bytes(plan_raw);scope_path.write_bytes(scope_raw)
    proc=subprocess.run([sys.executable,str(CONTROLLER),'--plan',str(plan_path),
        '--plan-sha256',hashlib.sha256(plan_raw).hexdigest(),'--scope',str(scope_path),
        '--scope-sha256',hashlib.sha256(scope_raw).hexdigest(),'--state-dir',str(Path(plan['attempt_root'])/'controller')],
        cwd=str(worktree),capture_output=True,text=True,timeout=30)
    assert proc.returncode!=0
    status=json.loads((Path(plan['attempt_root'])/'controller'/'controller_status.json').read_text())
    assert status['status']=='INCOMPLETE_DAG_NO_RELEASE'
    assert status['owned_child_tree_closed'] is True
    assert status['error']['message'].startswith('producer_nonzero:')
    child_pid=int(child_pid_file.read_text())
    stage_pid=int(parent_pid_file.read_text())
    assert not Path(f'/proc/{child_pid}/stat').exists()
    assert mod._group_alive(stage_pid) is False


def test_runtime_prefix_requires_exact_closed_receipt_not_just_existing_output(tmp_path):
    plan,scope,digest,root=_fixture(tmp_path)
    stage=plan['stages'][0];out=Path(stage['output_root']);out.mkdir(parents=True)
    marker=out/mod.MARKER_NAME[stage['kind']]
    value={'status':stage['expected_status'],'final_data_release_issued':False,'semantic_release':False}
    marker.write_text(json.dumps(value,sort_keys=True)+'\n')
    raw,ident=mod._read_file(marker,mod.MAX_MARKER)
    receipt={'name':stage['name'],'kind':stage['kind'],'status':'CHILD_CLOSED_MARKER_BOUND_NOT_RELEASE',
        'returncode':0,'marker':ident,'marker_status':stage['expected_status'],
        'output_root':str(out),'output_identity':mod._directory_identity(out),
        'marker_value_sha256':hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
    with pytest.raises(mod.DagError,match='new_stage_output_not_fresh_or_scoped'):
        mod.validate_plan_scope(plan,scope,digest,root)
    assert len(mod.validate_plan_scope(plan,scope,digest,root,runtime_completed=[receipt]))==13
    bad=copy.deepcopy(receipt);bad['marker']['sha256']='0'*64
    with pytest.raises(mod.DagError,match='sha_mismatch'):
        mod.validate_plan_scope(plan,scope,digest,root,runtime_completed=[bad])


def test_recycled_known_pid_fails_before_any_numeric_signal(monkeypatch):
    tree=mod._OwnedTree.__new__(mod._OwnedTree)
    tree.proc=type('Proc',(),{'pid':2})()
    tree.baseline={'owner':1,'owner_start':10,'children':{}}
    tree.known={2:{'pid':2,'start':20}}
    rows={1:{'pid':1,'start':10,'ppid':0,'pgid':1,'sid':1,'state':'S'},
          2:{'pid':2,'start':21,'ppid':1,'pgid':2,'sid':2,'state':'S'}}
    monkeypatch.setattr(mod,'_process_snapshot',lambda:rows)
    signals=[]
    monkeypatch.setattr(mod.os,'pidfd_open',lambda *args:signals.append(args))
    with pytest.raises(mod.DagError,match='owned_pid_reused'):
        tree.signal(__import__('signal').SIGTERM)
    assert signals==[]


def test_final_candidate_audit_requires_actual_family_curation_lineage(tmp_path):
    plan,scope,digest,root=_fixture(tmp_path)
    final=plan['stages'][-1]
    assert final['kind']=='final_candidate_audit' and final['lineage_stage']=='family_curation'
    final['lineage_stage']='curation'
    scope['stage_grants'][-1]['stage']=copy.deepcopy(final)
    digest=_rebind(plan,scope)
    with pytest.raises(mod.DagError,match='candidate_audit_lineage'):
        mod.validate_plan_scope(plan,scope,digest,root)


def test_family_ledger_requires_separate_selected_benchmark_proof(tmp_path):
    plan,scope,digest,root=_fixture(tmp_path)
    ledger=plan['stages'][10]
    assert ledger['inputs']['benchmark']['kind']=='control_file'
    assert ledger['inputs']['selected_benchmark']['producer_stage']=='benchmarks'
    del ledger['inputs']['selected_benchmark']
    scope['stage_grants'][10]['stage']=copy.deepcopy(ledger)
    digest=_rebind(plan,scope)
    with pytest.raises(mod.DagError,match='missing_input:selected_benchmark'):
        mod.validate_plan_scope(plan,scope,digest,root)

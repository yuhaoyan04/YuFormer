#!/usr/bin/env python3
"""Root-scope-bound CPU data DAG runner; records candidate work, never issues release."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import selectors
import signal
import stat
import subprocess
import sys
import time

PLAN_SCHEMA = 'yuformer-posttrain-data-dag-plan-v1'
SCOPE_SCHEMA = 'yuformer-root-posttrain-data-dag-scope-v1'
SCOPE_STATUS = 'ROOT_ISSUED_DATA_DAG_STAGE_SCOPES_NOT_TRAINING_RELEASE'
MAX_PLAN = MAX_SCOPE = MAX_MARKER = 1 << 20
STAGE_STATUS = {
    'source_prepare':'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE',
    'infinity_source_prepare':'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE',
    'question_reservation':'PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE',
    'global_merge':'GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE',
    'provisional_curation':'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE',
    'candidate_audit':'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE',
    'benchmark_audit':'ALL_DECLARED_BENCHMARK_SELECTED_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE',
    'component_review':'COMPONENT_REVIEW_FENCES_COMPUTED_NOT_TRAINING_RELEASE',
    'family_ledger':'COMPLETE_FAMILY_REVIEW_LEDGER_NOT_SELECTED_DATA_OR_TRAINING_RELEASE',
    'family_curation':'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE',
    'final_candidate_audit':'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE',
}
MARKER_NAME = {
    'source_prepare':'preparation_status.json','infinity_source_prepare':'preparation_status.json',
    'question_reservation':'reservation_status.json','global_merge':'merge_status.json',
    'provisional_curation':'curation_status.json','candidate_audit':'audit_status.json',
    'benchmark_audit':'all_reference_selected_status.json','component_review':'component_review_status.json',
    'family_ledger':'family_review_status.json','family_curation':'curation_status.json',
    'final_candidate_audit':'audit_status.json',
}
SCRIPTS = {
    'source_prepare':('sft/scripts/prepare_posttrain_corpus.py','source'),
    'infinity_source_prepare':('sft/scripts/prepare_infinity_addon.py','infinity'),
    'question_reservation':('sft/scripts/build_question_reservations.py','config_out'),
    'global_merge':('sft/scripts/merge_posttrain_corpus.py','config_out'),
    'provisional_curation':('sft/scripts/curate_posttrain_dataset.py','config_out_scratch'),
    'candidate_audit':('sft/scripts/audit_curated_candidates.py','audit'),
    'benchmark_audit':('tools/audit_curated_all_benchmarks.py','benchmark'),
    'component_review':('tools/review_posttrain_components.py','component'),
    'family_ledger':('tools/build_posttrain_family_review_ledger.py','family'),
    'family_curation':('tools/curate_posttrain_with_family_policy.py','config_out_scratch'),
    'final_candidate_audit':('sft/scripts/audit_curated_candidates.py','audit'),
}
REQUIRED_KINDS = set(STAGE_STATUS)
REQUIRED_EDGES = {
    'question_reservation':{'source_prepare','infinity_source_prepare'},
    'global_merge':{'source_prepare','infinity_source_prepare'},
    'provisional_curation':{'question_reservation','global_merge'},
    'candidate_audit':{'provisional_curation'},
    'benchmark_audit':{'provisional_curation','candidate_audit'},
    'component_review':{'provisional_curation','candidate_audit'},
    'family_ledger':{'global_merge','candidate_audit','benchmark_audit','component_review'},
    'family_curation':{'family_ledger','question_reservation','global_merge'},
    'final_candidate_audit':{'family_curation'},
}


class DagError(RuntimeError):
    pass


def _pairs_no_dupes(pairs):
    result={}
    for key,value in pairs:
        if key in result: raise DagError('duplicate_json_key')
        result[key]=value
    return result


def _json(raw):
    return json.loads(raw.decode('utf-8'),object_pairs_hook=_pairs_no_dupes,
                      parse_constant=lambda _: (_ for _ in ()).throw(DagError('nonfinite_json')))


def _read_file(path,cap,expected_sha=None):
    p=Path(path);before=p.lstat()
    if p.is_symlink() or not p.is_file() or before.st_nlink!=1 or before.st_size>cap:
        raise DagError('unsafe_or_oversize_control_file')
    fd=os.open(p,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0))
    try:
        a=os.fstat(fd)
        if (a.st_dev,a.st_ino,a.st_size)!=(before.st_dev,before.st_ino,before.st_size):raise DagError('file_changed_before_open')
        parts=[];remaining=cap+1
        while remaining:
            block=os.read(fd,min(65536,remaining))
            if not block:break
            parts.append(block);remaining-=len(block)
        raw=b''.join(parts);b=os.fstat(fd)
        if (a.st_dev,a.st_ino,a.st_size,a.st_mode,a.st_nlink,a.st_mtime_ns,a.st_ctime_ns)!=(b.st_dev,b.st_ino,b.st_size,b.st_mode,b.st_nlink,b.st_mtime_ns,b.st_ctime_ns):raise DagError('file_changed_during_read')
        if len(raw)!=a.st_size or len(raw)>cap:raise DagError('short_or_oversize_read')
        after=p.lstat()
        if p.is_symlink() or (after.st_dev,after.st_ino,after.st_size,after.st_mode,after.st_nlink,after.st_mtime_ns,after.st_ctime_ns)!=(a.st_dev,a.st_ino,a.st_size,a.st_mode,a.st_nlink,a.st_mtime_ns,a.st_ctime_ns):raise DagError('file_path_replaced_after_read')
        sha=hashlib.sha256(raw).hexdigest()
        if expected_sha is not None and sha!=expected_sha:raise DagError('sha_mismatch')
        return raw,{'path':str(p.resolve()),'dev':a.st_dev,'ino':a.st_ino,'bytes':a.st_size,
                    'mode':a.st_mode,'nlink':a.st_nlink,'mtime_ns':a.st_mtime_ns,'ctime_ns':a.st_ctime_ns,'sha256':sha}
    finally:os.close(fd)


def _stat_ref(ref):
    if not isinstance(ref,dict):raise DagError('input_ref_shape')
    p=Path(ref.get('path',''))
    if not p.is_absolute() or p.is_symlink() or str(p.resolve(strict=False))!=str(p):raise DagError('input_ref_path')
    kind=ref.get('kind')
    if kind=='control_file':
        required={'path','kind','bytes','sha256','stat','identity_receipt_sha256'}
        if (set(ref)!=required or type(ref['identity_receipt_sha256']) is not str
                or len(ref['identity_receipt_sha256'])!=64):raise DagError('control_ref_shape')
        _,ident=_read_file(p,MAX_SCOPE,ref['sha256'])
    elif kind in ('source_directory','data_asset'):
        required={'path','kind','bytes','sha256','stat','identity_receipt_sha256'}
        if (set(ref)!=required or type(ref['identity_receipt_sha256']) is not str or len(ref['identity_receipt_sha256'])!=64
                or type(ref['sha256']) is not str or len(ref['sha256'])!=64):
            raise DagError('source_ref_shape')
        st=p.lstat()
        if p.is_symlink():raise DagError('source_ref_symlink')
        if kind=='source_directory' and not stat.S_ISDIR(st.st_mode):raise DagError('source_directory_expected')
        if kind=='data_asset' and not stat.S_ISREG(st.st_mode):raise DagError('data_asset_expected')
        # Do not hash or traverse source payloads here. Root receipt and exact
        # inode metadata are bound; the official producer validates its inputs.
        ident={'path':str(p.resolve()),'dev':st.st_dev,'ino':st.st_ino,'bytes':st.st_size,
               'mode':st.st_mode,'nlink':st.st_nlink,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns,
               'sha256':ref['sha256']}
    elif kind=='dependency_output':
        # A producer marker cannot be pre-hashed into the immutable plan: it
        # does not exist until the producer runs. Bind the exact producer and
        # output path in the plan, then bind its observed marker SHA in the
        # closed stage receipt consumed below.
        required={'path','kind','producer_stage'}
        if set(ref)!=required:raise DagError('dependency_ref_shape')
        if not p.is_dir() or p.is_symlink():raise DagError('dependency_output_expected')
        st=p.stat()
        ident={'path':str(p.resolve()),'dev':st.st_dev,'ino':st.st_ino,'bytes':st.st_size,
               'mode':st.st_mode,'nlink':st.st_nlink,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns,
               'producer_stage':ref['producer_stage']}
    else:raise DagError('unknown_input_ref_kind')
    if kind!='dependency_output':
        if type(ref['bytes']) is not int or ref['bytes']!=ident['bytes'] or ref['stat']!={k:ident[k] for k in ('dev','ino','bytes','mode','nlink','mtime_ns','ctime_ns')}:
            raise DagError('input_stat_identity_mismatch')
    return ident


def _directory_identity(path):
    p=Path(path)
    st=p.lstat()
    if p.is_symlink() or not stat.S_ISDIR(st.st_mode) or str(p.resolve(strict=True))!=str(p):
        raise DagError('dependency_output_identity_unsafe')
    return {'path':str(p.resolve(strict=True)),'dev':st.st_dev,'ino':st.st_ino,'bytes':st.st_size,
            'mode':st.st_mode,'nlink':st.st_nlink,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns}


def _identity_matches(expected,observed,include_sha=False):
    fields=('path','dev','ino','bytes','mode','nlink','mtime_ns','ctime_ns')
    if not isinstance(expected,dict) or not isinstance(observed,dict):return False
    if any(expected.get(k)!=observed.get(k) for k in fields):return False
    return not include_sha or expected.get('sha256')==observed.get('sha256')


def _accept_candidate_marker(marker,kind):
    if kind not in STAGE_STATUS or not isinstance(marker,dict) or marker.get('status')!=STAGE_STATUS[kind]:
        return False
    return all(key not in marker or marker[key] is False
               for key in ('final_data_release_issued','semantic_release'))


def _verify_dependency(producer,ref,producer_kind,consumer_name):
    expected_path=(Path(ref['path'])/MARKER_NAME[producer_kind]).resolve(strict=True)
    marker_receipt=producer.get('marker')
    if (producer.get('status')!='CHILD_CLOSED_MARKER_BOUND_NOT_RELEASE'
            or producer.get('output_root')!=ref['path']
            or not _identity_matches(producer.get('output_identity'),_directory_identity(ref['path']))
            or not isinstance(marker_receipt,dict)
            or marker_receipt.get('path')!=str(expected_path)
            or type(marker_receipt.get('sha256')) is not str
            or len(marker_receipt['sha256'])!=64):
        raise DagError('dependency_output_identity_changed:'+consumer_name)
    raw,observed=_read_file(expected_path,MAX_MARKER,marker_receipt['sha256'])
    if not _identity_matches(marker_receipt,observed,include_sha=True):
        raise DagError('dependency_marker_identity_changed:'+consumer_name)
    marker=_json(raw)
    if (marker.get('status')!=producer.get('marker_status')
            or not _accept_candidate_marker(marker,producer_kind)):
        raise DagError('dependency_marker_contract_changed:'+consumer_name)
    value_sha=hashlib.sha256(json.dumps(marker,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if value_sha!=producer.get('marker_value_sha256'):
        raise DagError('dependency_marker_value_changed:'+consumer_name)
    return observed


def _validate_stages(stages,attempt_root,completed_names=()):
    if not isinstance(stages,list) or len(stages)<len(REQUIRED_KINDS) or len(stages)>64:raise DagError('stage_count')
    by_name={};kinds=set()
    for stage in stages:
        if not isinstance(stage,dict):raise DagError('stage_object')
        name,kind=stage.get('name'),stage.get('kind')
        if type(name) is not str or not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for c in name) or name in by_name or kind not in SCRIPTS:raise DagError('stage_name_or_kind')
        if stage.get('expected_status')!=STAGE_STATUS[kind]:raise DagError('official_status_contract')
        if not isinstance(stage.get('depends_on'),list) or stage['depends_on']!=sorted(stage['depends_on']) or len(set(stage['depends_on']))!=len(stage['depends_on']):raise DagError('dependencies_shape')
        if not isinstance(stage.get('inputs'),dict) or not stage['inputs']:raise DagError('stage_inputs')
        if not isinstance(stage.get('resource'),dict) or stage['resource'].get('wall_seconds',0)>600:raise DagError('stage_wall_cap')
        out=Path(stage.get('output_root',''))
        if not out.is_absolute() or str(out)!=os.path.normpath(str(out)):raise DagError('stage_output_path_normalization')
        if SCRIPTS[kind][1] in ('config_out_scratch','audit','benchmark','family'):
            scratch=Path(stage.get('scratch_root',''))
            if not scratch.is_absolute() or str(scratch)!=os.path.normpath(str(scratch)) or not scratch.is_relative_to(attempt_root) or scratch==out or (name not in completed_names and scratch.exists()) or scratch.is_symlink():
                raise DagError('stage_scratch_path')
        if name in completed_names:
            if not out.is_dir() or out.is_symlink():raise DagError('completed_output_missing_or_unsafe')
        elif not out.is_relative_to(attempt_root) or out.exists() or out.is_symlink():raise DagError('new_stage_output_not_fresh_or_scoped')
        if kind=='source_prepare' and not isinstance(stage.get('source_id'),str):raise DagError('source_id_required')
        if kind=='infinity_source_prepare' and stage.get('subset')!='7M_core':raise DagError('infinity_subset_explicit')
        if kind in ('candidate_audit','final_candidate_audit') and stage.get('lineage_stage')!=('family_curation' if kind=='final_candidate_audit' else 'curation'):raise DagError('candidate_audit_lineage')
        by_name[name]=stage;kinds.add(kind)
    if not REQUIRED_KINDS.issubset(kinds):raise DagError('required_stage_kind_missing')
    for kind in REQUIRED_KINDS-{'source_prepare'}:
        if sum(s['kind']==kind for s in stages)!=1:raise DagError('stage_kind_must_be_unique:'+kind)
    source_ids=[s['source_id'] for s in stages if s['kind']=='source_prepare']
    if not source_ids or len(source_ids)>32 or len(source_ids)!=len(set(source_ids)):raise DagError('source_stage_roster')
    output_roots=[s['output_root'] for s in stages]
    if len(output_roots)!=len(set(output_roots)):raise DagError('stage_output_root_collision')
    private_roots=[]
    for s in stages:
        private_roots.append(('output:'+s['name'],Path(s['output_root'])) )
        if 'scratch_root' in s:private_roots.append(('scratch:'+s['name'],Path(s['scratch_root'])))
    private_roots.append(('controller_state',attempt_root/'controller'))
    for i,(left_name,left) in enumerate(private_roots):
        for right_name,right in private_roots[i+1:]:
            if left==right or left.is_relative_to(right) or right.is_relative_to(left):
                raise DagError('owned_output_tree_overlap:'+left_name+':'+right_name)
    src={n for n,s in by_name.items() if s['kind'] in ('source_prepare','infinity_source_prepare')}
    pos={n:i for i,n in enumerate(by_name)}
    for name,s in by_name.items():
        if any(d not in by_name or pos[d]>=pos[name] for d in s['depends_on']):raise DagError('dependency_order_or_unknown')
        need=REQUIRED_EDGES.get(s['kind'],set())
        if not need.issubset({by_name[d]['kind'] for d in s['depends_on']}):raise DagError('required_dag_edge_missing')
        for ref in s['inputs'].values():
            if not isinstance(ref,dict) or ref.get('kind') not in ('control_file','source_directory','data_asset','dependency_output'):
                raise DagError('stage_input_ref_kind')
            if ref.get('kind') in ('control_file','source_directory','data_asset'):
                required={'path','kind','bytes','sha256','stat','identity_receipt_sha256'}
                if set(ref)!=required or type(ref.get('sha256')) is not str or len(ref['sha256'])!=64:
                    raise DagError('stage_input_ref_shape')
            if ref.get('kind')=='dependency_output':
                prod=ref.get('producer_stage')
                if (set(ref)!={'path','kind','producer_stage'} or prod not in s['depends_on']
                        or prod not in by_name or ref['path']!=by_name[prod]['output_root']):
                    raise DagError('dependency_path_not_bound')
    for kind in ('question_reservation','global_merge'):
        st=next(s for s in by_name.values() if s['kind']==kind)
        if not src.issubset(set(st['depends_on'])):raise DagError('all_sources_must_feed_reservation_and_global')
    if any(s['kind'] in {'pack','release','train'} for s in stages):raise DagError('release_or_pack_not_in_scope')
    return by_name


def validate_plan_scope(plan,scope,plan_sha,source_root,*,runtime_completed=()):
    if not isinstance(plan,dict) or not isinstance(scope,dict):raise DagError('plan_or_scope_object')
    if plan.get('schema')!=PLAN_SCHEMA or plan.get('status')!='ROOT_SCOPE_BOUND_CANDIDATE_DAG_NOT_RELEASE':raise DagError('plan_contract')
    if scope.get('schema')!=SCOPE_SCHEMA or scope.get('status')!=SCOPE_STATUS:raise DagError('root_scope_contract')
    if scope.get('plan_sha256')!=plan_sha or scope.get('attempt_id')!=plan.get('attempt_id') or scope.get('source_root')!=str(Path(source_root).resolve()):raise DagError('root_scope_binding')
    if plan.get('final_data_release_issued') is not False or plan.get('semantic_release') is not False:raise DagError('plan_must_not_claim_release')
    admission=scope.get('resource_admission')
    if (not isinstance(admission,dict) or admission.get('admitted') is not True
        or type(admission.get('raw_memory_bytes')) is not int or admission['raw_memory_bytes']<17*1024**3
        or type(admission.get('effective_memory_bytes')) is not int or admission['effective_memory_bytes']<32*1024**3
        or type(admission.get('evidence_sha256')) is not str or len(admission['evidence_sha256'])!=64
        or admission.get('outer_limits_enforced') is not True
        or type(admission.get('total_input_read_cap_bytes')) is not int or admission['total_input_read_cap_bytes']<=0
        or type(admission.get('total_output_tree_cap_bytes')) is not int or admission['total_output_tree_cap_bytes']<=0):raise DagError('original_17_32_admission_required')
    attempt_root=Path(plan.get('attempt_root',''))
    if (not attempt_root.is_absolute() or attempt_root.is_symlink()
            or str(attempt_root.resolve(strict=False))!=str(attempt_root)):
        raise DagError('attempt_root')
    if type(plan.get('attempt_id')) is not str or not plan['attempt_id'] or len(plan['attempt_id'])>96 or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for c in plan['attempt_id']):raise DagError('attempt_id')
    runtime=plan.get('runtime')
    if not isinstance(runtime,dict) or set(runtime)!={'python','python_ref','environment'}:raise DagError('runtime_shape')
    py=Path(runtime['python'])
    if not py.is_absolute() or py.is_symlink() or not py.is_file() or runtime['python_ref'].get('path')!=str(py):raise DagError('runtime_python_identity')
    _stat_ref(runtime['python_ref'])
    if scope.get('runtime')!=runtime:raise DagError('root_scope_runtime_binding')
    allowed_env={'PATH','PYTHONPATH','YUFORMER_ROOT','YUFORMER_POSTTRAIN_SCRATCH','YUFORMER_POSTTRAIN_DATA_DEPS','TMPDIR','HOME'}
    env=runtime['environment']
    if not isinstance(env,dict) or any(k not in allowed_env or type(v) is not str for k,v in env.items()) or env.get('YUFORMER_ROOT')!=str(Path(source_root).resolve()):raise DagError('runtime_environment_allowlist')
    completed_refs=plan.get('completed_stage_refs',[])
    if not isinstance(completed_refs,list):raise DagError('completed_stage_refs')
    if scope.get('completed_stage_refs')!=completed_refs:raise DagError('resume_refs_not_root_bound')
    completed_names=[]
    for ref in completed_refs:
        if not isinstance(ref,dict) or set(ref)!={'name','kind','output_root','controller_status_path','controller_status_sha256','marker_path','marker_sha256','previous_attempt_id'}:
            raise DagError('completed_stage_ref_shape')
        if ref['name'] in completed_names or ref['kind'] not in STAGE_STATUS:raise DagError('completed_stage_ref_duplicate_or_kind')
        completed_names.append(ref['name'])
    if type(runtime_completed) not in (tuple,list):raise DagError('runtime_completed_prefix_shape')
    runtime_names=[r.get('name') for r in runtime_completed if isinstance(r,dict)]
    planned=plan.get('stages',[])
    if (len(runtime_names)!=len(runtime_completed) or runtime_names!=[s.get('name') for s in planned[:len(runtime_names)]]
            or len(set(runtime_names))!=len(runtime_names)):
        raise DagError('runtime_completed_prefix_order')
    for record,stage in zip(runtime_completed,planned):
        if (record.get('kind')!=stage.get('kind') or record.get('returncode')!=0
                or type(record.get('returncode')) is not int):raise DagError('runtime_completed_receipt_shape')
        _verify_dependency(record,{'path':stage['output_root'],'kind':'dependency_output','producer_stage':stage['name']},
                           stage['kind'],stage['name'])
    stages=_validate_stages(planned,attempt_root,set(completed_names)|set(runtime_names))
    pins=plan.get('source_pins')
    if not isinstance(pins,list) or not pins:raise DagError('exact_source_pins_required')
    if scope.get('source_pins')!=pins:raise DagError('scope_source_pins_mismatch')
    for ref in pins:
        if ref.get('kind')!='control_file':raise DagError('source_pin_must_be_control_file')
        _stat_ref(ref)
    paths={str(Path(x['path']).resolve()):x['sha256'] for x in pins}
    if str(Path(__file__).resolve()) not in paths:raise DagError('controller_source_not_pinned')
    for script,_ in SCRIPTS.values():
        if str((Path(source_root)/script).resolve()) not in paths:raise DagError('producer_not_in_source_pins:'+script)
    for stage in stages.values():_argv(stage,source_root,runtime['python'])
    grants=scope.get('stage_grants')
    if not isinstance(grants,list) or len(grants)!=len(stages):raise DagError('stage_scope_count')
    grants_by_name={g.get('name'):g for g in grants if isinstance(g,dict)}
    if set(grants_by_name)!=set(stages):raise DagError('stage_scope_names')
    for name,stage in stages.items():
        for ref in stage['inputs'].values():
            if ref['kind']!='dependency_output':_stat_ref(ref)
        grant=grants_by_name[name]
        if grant.get('stage')!=stage:raise DagError('stage_scope_mismatch:'+name)
        res=stage['resource']
        for key in ('wall_seconds','cpu_seconds','as_bytes','fsize_bytes','log_bytes','tree_bytes'):
            if type(res.get(key)) is not int or res[key]<=0:raise DagError('resource_limit_type:'+key)
        for key in ('read_charge_upper_bytes','db_journal_charge_upper_bytes'):
            if type(res.get(key)) is not int or res[key]<0:raise DagError('resource_charge_type:'+key)
        if res['wall_seconds']>600 or res['log_bytes']>16*1024*1024:raise DagError('resource_limit_ceiling')
        if type(grant.get('scope_sha256')) is not str or len(grant['scope_sha256'])!=64:raise DagError('stage_scope_sha')
    read_charge=sum(s['resource']['read_charge_upper_bytes'] for s in stages.values())
    db_charge=sum(s['resource']['db_journal_charge_upper_bytes'] for s in stages.values())
    if read_charge>admission['total_input_read_cap_bytes'] or read_charge+db_charge>32*1024**3:
        raise DagError('global_read_or_read_plus_db_budget')
    if admission.get('combined_read_db_cap_bytes')!=32*1024**3:raise DagError('combined_read_db_original_ceiling_changed')
    return stages


def _resume_prefix(plan):
    refs=plan.get('completed_stage_refs',[])
    stages=plan['stages'];names=[s['name'] for s in stages]
    if names[:len(refs)]!=[r['name'] for r in refs]:raise DagError('resume_must_be_completed_prefix')
    completed={};records={}
    for stage,ref in zip(stages,refs):
        if ref['kind']!=stage['kind'] or ref['output_root']!=stage['output_root']:
            raise DagError('resume_stage_identity_mismatch')
        status_raw,status_ident=_read_file(ref['controller_status_path'],MAX_MARKER,ref['controller_status_sha256'])
        status=_json(status_raw)
        if (status.get('status') not in ('DAG_CHILDREN_RECORDED_NOT_TRAINING_RELEASE','INCOMPLETE_DAG_NO_RELEASE')
                or status.get('attempt_id')!=ref['previous_attempt_id']
                or status.get('final_data_release_issued') is not False
                or status.get('semantic_release') is not False
                or status.get('pack_created') is not False
                or status.get('owned_child_tree_closed') is not True):
            raise DagError('resume_controller_status_not_closed_candidate')
        found=[x for x in status.get('stages',[]) if x.get('name')==ref['name']]
        if len(found)!=1:raise DagError('resume_stage_receipt_missing_or_duplicate')
        record=found[0]
        expected_marker=Path(ref['output_root'])/MARKER_NAME[ref['kind']]
        if (ref['marker_path']!=str(expected_marker) or record.get('kind')!=ref['kind']
                or record.get('output_root')!=ref['output_root']
                or record.get('status')!='CHILD_CLOSED_MARKER_BOUND_NOT_RELEASE'
                or type(record.get('returncode')) is not int or record['returncode']!=0
                or record.get('marker_status')!=STAGE_STATUS[ref['kind']]
                or record.get('marker',{}).get('path')!=str(expected_marker.resolve())
                or record.get('marker',{}).get('sha256')!=ref['marker_sha256']):
            raise DagError('resume_stage_marker_receipt_mismatch')
        raw,ident=_read_file(ref['marker_path'],MAX_MARKER,ref['marker_sha256'])
        marker=_json(raw)
        if (not _accept_candidate_marker(marker,ref['kind'])):
            raise DagError('resume_marker_status')
        if (not _identity_matches(record.get('marker'),ident,include_sha=True)
                or not _identity_matches(record.get('output_identity'),_directory_identity(ref['output_root']))):
            raise DagError('resume_output_or_marker_identity_mismatch')
        value_sha=hashlib.sha256(json.dumps(marker,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if record.get('marker_value_sha256')!=value_sha:raise DagError('resume_marker_value_sha_mismatch')
        completed[ref['name']]=record
        records[ref['name']]=dict(record,marker=ident,marker_value=marker)
    return completed,records


def _argv(stage,root,python):
    kind=stage['kind'];inp=stage['inputs'];out=stage['output_root'];script,mode=SCRIPTS[kind];exe=str(Path(root)/script)
    def val(k,marker=None):
        if k not in inp:raise DagError('missing_input:'+k)
        path=inp[k]['path']
        return str(Path(path)/marker) if marker is not None and inp[k].get('kind')=='dependency_output' else path
    if mode=='source':return [python,exe,'--acquisition',val('acquisition'),'--out',out,'--tokenizer',val('tokenizer'),'--source-id',stage['source_id']]
    if mode=='infinity':return [python,exe,'--acquisition',val('acquisition'),'--out',out,'--tokenizer',val('tokenizer'),'--subset',stage['subset']]
    if mode=='config_out':return [python,exe,'--config',val('config'),'--out',out]
    if mode=='config_out_scratch':return [python,exe,'--config',val('config'),'--out',out,'--scratch',stage['scratch_root']]
    if mode=='audit':return [python,exe,'--corpus',val('corpus'),'--roster',val('roster'),'--schema',val('schema'),'--tokenizer',val('tokenizer'),'--scratch',stage['scratch_root'],'--out',str(Path(out)/MARKER_NAME[kind]),'--expected-lineage-stage',stage['lineage_stage']]
    if mode=='benchmark':return [python,exe,'--config',val('config'),'--catalog',val('catalog'),'--corpus',val('corpus'),'--contract',val('contract','audit_status.json'),'--out',out,'--scratch',stage['scratch_root'],'--candidate-lineage-parent']
    if mode=='component':return [python,exe,'--corpus',val('corpus'),'--audit',val('audit','audit_status.json'),'--graph',val('graph'),'--out',out,'--memory-config',val('memory_config')]
    if mode=='family':
        for key in ('previous_status_sha256','previous_controller_sha256','manual_profile_sha256'):
            if type(stage.get(key)) is not str or len(stage[key])!=64:raise DagError('family_parent_sha_shape:'+key)
        return [python,exe,'--science',val('science'),'--canonical',val('canonical'),'--benchmark',val('benchmark'),'--curated',val('curated'),'--audit',val('audit','audit_status.json'),'--components',val('components'),'--out',out,'--scratch',stage['scratch_root'],'--previous-ledger-dir',val('previous_ledger'),'--manual-overlay-dir',val('manual_overlay'),'--manual-profile',val('manual_profile'),'--previous-status-sha256',stage['previous_status_sha256'],'--previous-controller-sha256',stage['previous_controller_sha256'],'--manual-profile-sha256',stage['manual_profile_sha256'],'--selected-benchmark',val('selected_benchmark')]
    raise DagError('unsupported_stage')


def _proc_identity(pid):
    fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
    return int(fields[19]),fields[0]


def _resolve_stage_bootstrap(hex_payload):
    payload=_json(bytes.fromhex(hex_payload))
    required={'schema','plan_path','plan_sha256','scope_path','scope_sha256','stage_name','state_dir'}
    if not isinstance(payload,dict) or set(payload)!=required or payload.get('schema')!='yuformer-posttrain-stage-bootstrap-v1':
        raise DagError('bootstrap_payload_shape')
    plan_raw,_=_read_file(payload['plan_path'],MAX_PLAN,payload['plan_sha256'])
    scope_raw,_=_read_file(payload['scope_path'],MAX_SCOPE,payload['scope_sha256'])
    plan,scope=_json(plan_raw),_json(scope_raw);root=Path(plan.get('source_root',''))
    attempt=Path(plan['attempt_root']);state_dir=Path(payload['state_dir'])
    if state_dir!=attempt/'controller' or str(state_dir)!=os.path.normpath(str(state_dir)):
        raise DagError('bootstrap_state_path')
    status_path=state_dir/'controller_status.json'
    status_raw,_=_read_file(status_path,MAX_MARKER)
    state=_json(status_raw)
    if (state.get('schema')!='yuformer-posttrain-data-dag-run-v1'
            or state.get('status')!='RUNNING_NOT_RELEASE'
            or state.get('attempt_id')!=plan.get('attempt_id')
            or state.get('plan_sha256')!=payload['plan_sha256']
            or state.get('root_scope_sha256')!=payload['scope_sha256']
            or state.get('owned_child_tree_closed') is not True):
        raise DagError('bootstrap_controller_state')
    stages=validate_plan_scope(plan,scope,payload['plan_sha256'],root,runtime_completed=state.get('stages',()))
    names=list(stages);done=[x.get('name') for x in state.get('stages',[]) if isinstance(x,dict)]
    if names[:len(done)]!=done or len(set(done))!=len(done) or len(done)>=len(names):
        raise DagError('bootstrap_stage_prefix')
    name=payload['stage_name']
    if name!=names[len(done)]:raise DagError('bootstrap_not_next_stage')
    stage=stages[name]
    if any(dep not in done for dep in stage['depends_on']):raise DagError('bootstrap_dependencies_not_closed')
    done_records={x['name']:x for x in state['stages']}
    for ref in stage['inputs'].values():
        if ref.get('kind')=='dependency_output':
            producer_name=ref['producer_stage']
            _stat_ref(ref)
            _verify_dependency(done_records[producer_name],ref,stages[producer_name]['kind'],name)
    command=_argv(stage,root,plan['runtime']['python'])
    env=dict(plan['runtime']['environment'])
    env.update(CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    return {'argv':command,'env':env,'limits':stage['resource'],'cwd':str(root)}


def _bootstrap(hex_payload):
    spec=_resolve_stage_bootstrap(hex_payload);limits=spec['limits']
    for name,rid in (('as_bytes',resource.RLIMIT_AS),('fsize_bytes',resource.RLIMIT_FSIZE),('cpu_seconds',resource.RLIMIT_CPU)):
        value=limits[name];soft,hard=resource.getrlimit(rid)
        if hard!=resource.RLIM_INFINITY and value>hard:raise DagError('cannot_raise_child_hard_limit:'+name)
        resource.setrlimit(rid,(value,hard))
    if os.getpriority(os.PRIO_PROCESS,0)<15:os.nice(15-os.getpriority(os.PRIO_PROCESS,0))
    os.execvpe(spec['argv'][0],spec['argv'],spec['env'])


def _drain(proc,log_path,cap,deadline):
    sel=selectors.DefaultSelector();sel.register(proc.stdout,selectors.EVENT_READ);kept=dropped=0
    with open(log_path,'xb') as log:
        while sel.get_map() or proc.poll() is None:
            tree=getattr(proc,'_dag_owned_tree',None)
            if tree is not None:tree.capture()
            code=proc.poll()
            if code is not None and code!=0:raise DagError('producer_nonzero:'+str(code))
            if time.monotonic()>=deadline:raise TimeoutError('stage_wall_timeout')
            for key,_ in sel.select(timeout=min(.25,max(0.,deadline-time.monotonic()))):
                chunk=os.read(key.fd,65536)
                if not chunk:sel.unregister(key.fileobj);continue
                n=min(len(chunk),max(0,cap-kept))
                if n:log.write(chunk[:n]);kept+=n
                dropped+=len(chunk)-n
        log.flush();os.fsync(log.fileno())
    return kept,dropped


_PR_SET_CHILD_SUBREAPER = 36


def _enable_child_subreaper():
    if not hasattr(os, 'uname') or os.uname().sysname != 'Linux':
        raise DagError('linux_child_subreaper_required')
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.restype = ctypes.c_int
    if prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise DagError('child_subreaper_enable_failed:' + str(err))


def _process_snapshot():
    # Inspect the controller's own descendant tree, including subreaper-adopted
    # children. Host-wide /proc contains unrelated jobs and can exceed the
    # unchanged 8192-process cap before reaching this controller.
    records={};charged=0;count=0;pending=[os.getpid()];seen=set();tasks_seen=0
    def read_bounded(path,cap):
        nonlocal charged
        with path.open('rb') as stream:raw=stream.read(cap+1)
        charged+=len(raw)
        if len(raw)>cap or charged>8*1024**2:raise DagError('owned_proc_census_byte_cap')
        return raw
    while pending:
        pid=pending.pop()
        if pid in seen:continue
        seen.add(pid);count+=1
        if count>8192:raise DagError('owned_proc_census_count_cap')
        path=Path('/proc')/str(pid)
        try:
            raw=read_bounded(path/'stat',8192)
            children=set()
            for task in (path/'task').iterdir():
                if not task.name.isdigit():continue
                tasks_seen+=1
                if tasks_seen>8192:raise DagError('owned_proc_census_task_cap')
                try:child_raw=read_bounded(task/'children',65536)
                except (FileNotFoundError,ProcessLookupError):continue
                children.update(int(value) for value in child_raw.split())
            after=read_bounded(path/'stat',8192)
        except (FileNotFoundError,ProcessLookupError):continue
        fields=raw[raw.rfind(b')')+2:].split()
        after_fields=after[after.rfind(b')')+2:].split()
        if len(fields)<20:raise DagError('owned_proc_census_stat_shape')
        if len(after_fields)<20 or fields[19]!=after_fields[19]:raise DagError('owned_pid_reused_during_snapshot')
        records[pid]={'pid':pid,'state':fields[0].decode('ascii'),
            'ppid':int(fields[1]),'pgid':int(fields[2]),'sid':int(fields[3]),'start':int(fields[19])}
        pending.extend(children)
    return records


def _owned_children_baseline():
    owner=os.getpid();records=_process_snapshot()
    if owner not in records:raise DagError('owned_controller_identity_missing')
    return {'owner':owner,'owner_start':records[owner]['start'],
            'children':{pid:row['start'] for pid,row in records.items() if row['ppid']==owner}}


class _OwnedTree:
    def __init__(self,proc,baseline):
        if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
            raise DagError('linux_pidfd_signal_required')
        self.proc=proc;self.baseline=baseline;self.known={};self.reaped=[]
        proc._dag_owned_tree=self
        self.capture()
        row=self.known.get(proc.pid)
        if row is None or row['pgid']!=proc.pid or row['sid']!=proc.pid:
            raise DagError('owned_root_not_new_session')
        self.root_start=row['start']

    def capture(self):
        records=_process_snapshot();base=self.baseline;owner=records.get(base['owner'])
        if owner is None or owner['start']!=base['owner_start']:
            raise DagError('owned_controller_identity_changed')
        for pid,old in self.known.items():
            if pid in records and records[pid]['start']!=old['start']:
                raise DagError('owned_pid_reused')
        # This controller launches one stage at a time. Any newly adopted direct
        # child not present in the pre-launch baseline belongs to this stage,
        # even if it escaped the original session/group with setsid().
        owned={pid for pid,row in records.items() if pid in self.known}
        if self.proc.pid in records:
            if records[self.proc.pid]['ppid']==base['owner']:
                owned.add(self.proc.pid)
        for pid,row in records.items():
            if row['ppid']==base['owner'] and base['children'].get(pid)!=row['start']:
                owned.add(pid)
        while True:
            expanded=owned|{pid for pid,row in records.items() if row['ppid'] in owned}
            if expanded==owned:break
            owned=expanded
        for pid in owned:self.known[pid]=records[pid]
        return {pid:records[pid] for pid in owned}

    def reap(self):
        for pid,row in self.capture().items():
            if pid==self.proc.pid or row['state']!='Z':continue
            try:
                reaped,_status=os.waitpid(pid,os.WNOHANG)
            except ChildProcessError:continue
            if reaped:self.reaped.append((pid,row['start']))
        self.proc.poll()

    def signal(self,signum):
        for pid,row in self.capture().items():
            if row['state']=='Z':continue
            try:fd=os.pidfd_open(pid,0)
            except ProcessLookupError:continue
            try:
                fresh=_process_snapshot().get(pid)
                if fresh is None:continue
                if fresh['start']!=row['start']:raise DagError('owned_pid_reused_before_signal')
                signal.pidfd_send_signal(fd,signum,None,0)
            except ProcessLookupError:pass
            finally:os.close(fd)

    def close(self):
        for signum,seconds in ((signal.SIGTERM,10),(signal.SIGKILL,10)):
            deadline=time.monotonic()+seconds
            while True:
                self.reap()
                if not self.capture():
                    self.proc.wait(timeout=1)
                    return
                if time.monotonic()>=deadline:break
                self.signal(signum)
                time.sleep(.05)
        self.reap()
        if self.capture():raise DagError('owned_process_tree_not_closed')


def _bind_owned_tree(proc,baseline):
    proc._dag_owned_tree=_OwnedTree(proc,baseline)
    return proc._dag_owned_tree


def _terminate(proc,pgid):
    tree=getattr(proc,'_dag_owned_tree',None)
    if tree is None or proc.pid!=pgid:raise DagError('owned_process_tree_identity_missing')
    tree.close()


def _cleanup_owned_tree(proc,pgid):
    if pgid is None:return True,None
    tree=getattr(proc,'_dag_owned_tree',None)
    if tree is None or proc.pid!=pgid:return False,'MissingOwnedProcessIdentity'
    try:
        tree.close()
        return not tree.capture(),None
    except BaseException as exc:
        return False,type(exc).__name__


def _group_alive(pgid):
    try:os.killpg(pgid,0)
    except ProcessLookupError:return False
    except PermissionError:return True
    return True


def run(plan_path,plan_sha,scope_path,scope_sha,state_dir):
    plan_raw,plan_id=_read_file(plan_path,MAX_PLAN,plan_sha);scope_raw,scope_id=_read_file(scope_path,MAX_SCOPE,scope_sha)
    plan,scope=_json(plan_raw),_json(scope_raw);root=Path(plan['source_root'])
    stages=validate_plan_scope(plan,scope,plan_sha,root)
    attempt=Path(plan['attempt_root']);state_dir=Path(state_dir)
    if attempt.exists() or attempt.is_symlink() or state_dir!=attempt/'controller' or not attempt.parent.is_dir() or attempt.parent.is_symlink():raise DagError('attempt_path_not_fresh_owned')
    # mkdir is the shared-filesystem single-writer claim for an immutable attempt.
    attempt.mkdir(parents=True)
    state_dir.mkdir()
    state={'schema':'yuformer-posttrain-data-dag-run-v1','status':'RUNNING_NOT_RELEASE',
        'attempt_id':plan['attempt_id'],'plan_sha256':plan_sha,'root_scope_sha256':scope_sha,
        'plan_identity':plan_id,'scope_identity':scope_id,'source_pins':plan['source_pins'],'stages':[],
        'final_data_release_issued':False,'semantic_release':False,'pack_created':False,
        'owned_child_tree_closed':True}
    status_path=state_dir/'controller_status.json'
    def publish(status):
        state['status']=status;tmp=status_path.with_suffix('.tmp')
        with open(tmp,'x') as f:
            f.write(json.dumps(state,sort_keys=True,indent=2)+'\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,status_path)
        fd=os.open(state_dir,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try:os.fsync(fd)
        finally:os.close(fd)
    publish('RUNNING_NOT_RELEASE');resumed={};records={};complete=set();proc=None
    try:
        _enable_child_subreaper()
        resumed,records=_resume_prefix(plan)
        state['stages'].extend(resumed.values());complete=set(resumed)
        if resumed:publish('RUNNING_NOT_RELEASE')
        completed_refs={x['name'] for x in plan.get('completed_stage_refs',[])}
        for name,stage in stages.items():
            if name in completed_refs:continue
            if any(dep not in complete for dep in stage['depends_on']):raise DagError('dependency_not_closed:'+name)
            for ref in stage['inputs'].values():
                if ref['kind']=='dependency_output':
                    producer=records[ref['producer_stage']]
                    producer_kind=stages[ref['producer_stage']]['kind']
                    current_output=_stat_ref(ref)
                    if not _identity_matches(producer.get('output_identity'),current_output):
                        raise DagError('dependency_output_identity_changed:'+name)
                    _verify_dependency(producer,ref,producer_kind,name)
                else:_stat_ref(ref)
            out=Path(stage['output_root']);out.parent.mkdir(parents=True,exist_ok=True)
            if out.exists() or out.is_symlink():raise DagError('stage_output_already_exists:'+name)
            python=plan['runtime']['python']
            payload={'schema':'yuformer-posttrain-stage-bootstrap-v1',
                'plan_path':str(Path(plan_path).resolve(strict=True)),'plan_sha256':plan_sha,
                'scope_path':str(Path(scope_path).resolve(strict=True)),'scope_sha256':scope_sha,
                'stage_name':name,'state_dir':str(state_dir)}
            wrapper=[python,str(Path(__file__).resolve()),'--stage-bootstrap',json.dumps(payload,separators=(',',':')).encode().hex()]
            env=dict(plan['runtime']['environment']);env.update(CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            for ref in stage['inputs'].values():
                if ref.get('kind')=='dependency_output':
                    producer_name=ref['producer_stage']
                    _stat_ref(ref)
                    _verify_dependency(records[producer_name],ref,stages[producer_name]['kind'],name)
                else:_stat_ref(ref)
            log=state_dir/(name+'.log')
            baseline=_owned_children_baseline()
            proc=subprocess.Popen(wrapper,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  cwd=str(root),env=env,start_new_session=True,close_fds=True)
            pid=proc.pid;pgid=pid;state['owned_child_tree_closed']=False
            tree=_bind_owned_tree(proc,baseline)
            start=tree.root_start
            if os.getpgid(pid)!=pgid:raise DagError('child_not_session_leader')
            kept,dropped=_drain(proc,log,stage['resource']['log_bytes'],time.monotonic()+stage['resource']['wall_seconds'])
            code=proc.wait()
            try:
                ticks,pstate=_proc_identity(pid)
                if ticks==start and pstate!='Z':raise DagError('child_still_alive_after_wait')
            except FileNotFoundError:pass
            if code!=0:raise DagError('producer_nonzero:'+name+':'+str(code))
            tree.reap()
            if tree.capture():
                _terminate(proc,pgid)
                raise DagError('child_process_tree_not_closed')
            state['owned_child_tree_closed']=True
            marker_path=out/MARKER_NAME[stage['kind']]
            raw,marker_id=_read_file(marker_path,MAX_MARKER)
            marker=_json(raw)
            if (not _accept_candidate_marker(marker,stage['kind'])):
                raise DagError('producer_marker_not_expected_candidate_status:'+name)
            output_identity=_directory_identity(out)
            record={'name':name,'kind':stage['kind'],'status':'CHILD_CLOSED_MARKER_BOUND_NOT_RELEASE',
                'pid':pid,'start_ticks':start,'pgid':pgid,'returncode':code,'marker':marker_id,
                'output_root':stage['output_root'],'output_identity':output_identity,
                'marker_status':marker['status'],'marker_value_sha256':hashlib.sha256(json.dumps(marker,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                'log':str(log),'log_bytes_kept':kept,'log_bytes_discarded':dropped,
                'root_stage_scope_sha256':next(g['scope_sha256'] for g in scope['stage_grants'] if g['name']==name)}
            records[name]=record;state['stages'].append(record);complete.add(name);proc=None;pgid=None;publish('RUNNING_NOT_RELEASE')
        state['owned_child_tree_closed']=True
        state['summary']='All candidate producers closed with their expected non-release marker; no pack or release was issued.'
        publish('DAG_CHILDREN_RECORDED_NOT_TRAINING_RELEASE');return state
    except BaseException as exc:
        closed,cleanup_error_type=_cleanup_owned_tree(proc,pgid if 'pgid' in locals() else None)
        state['owned_child_tree_closed']=closed
        state['error']={'type':type(exc).__name__,'message':str(exc)[:400]}
        if cleanup_error_type is not None:state['error']['cleanup_error_type']=cleanup_error_type
        publish('INCOMPLETE_DAG_NO_RELEASE');raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path);p.add_argument('--plan-sha256');p.add_argument('--scope',type=Path);p.add_argument('--scope-sha256');p.add_argument('--state-dir',type=Path);p.add_argument('--stage-bootstrap')
    a=p.parse_args()
    if a.stage_bootstrap is not None:
        _bootstrap(a.stage_bootstrap)
        raise SystemExit(70)
    if any(x is None for x in (a.plan,a.plan_sha256,a.scope,a.scope_sha256,a.state_dir)):raise SystemExit('all plan/scope/state arguments required')
    result=run(a.plan,a.plan_sha256,a.scope,a.scope_sha256,a.state_dir)
    print(json.dumps({'status':result['status'],'attempt_id':result['attempt_id'],'stage_count':len(result['stages'])}),flush=True)

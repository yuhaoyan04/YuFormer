from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import subprocess
import sys
import time

BASE=Path('/opt/yuformer-build/xlam_call_completion_classification_v3')
ROOT=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer')
PLAN=BASE/'classification-plan.json'
INPUT=ROOT/'data/raw/posttrain_research_20261209/review/xlam_call_completion_review_v2/attempt-census-20261209-v10/review.jsonl'
PUBLISHER=ROOT/'sft/src/yuformer_sft/publication.py'
GUARD=ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
GUARD_CONFIG=ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json'
SUPERVISOR=Path('/opt/yuformer-build/xlam_fourrow_json_decode_v3/run_bounded_once.py')
SUPERVISOR_SHA256='9b546e0618e523a5be9244367f487e685ea0a996bf029c47a8dc0654cce414ec'
OBSERVER=Path('/opt/yuformer-build/qualify_postintegration_rl_cpu_20261209_v46_1.py')
OBSERVER_SHA256='67b19c61f3b7d4e30b9610c0e2f3eebacaa31a2effee083c84cc9fe5dcb88fa4'
PUBLISHER_SHA256='78fd3417797078b17127b0164bf6f97ec601a2a989b12843831e76ee303c0052'
AS_LIMIT=128<<20
TREE_RSS_LIMIT=128<<20
RAW_FLOOR=17<<30
EFFECTIVE_FLOOR=32<<30
ROOT_FREE_FLOOR=1<<30
OUTPUT_MARGIN=1<<30
FIXTURE_WALL=120
REAL_WALL=600
SMALL_CAP=1<<20

class ControllerFailure(RuntimeError):
    def __init__(self,code:str):super().__init__(code);self.code=code

def _load(path:Path,raw:bytes,name:str):
    import types
    module=types.ModuleType(name);module.__file__=str(path);exec(compile(raw,str(path),'exec'),module.__dict__);return module

def _status_attempt(mode:str)->Path:
    return BASE/{'fixtures':'fixture_attempt_v3','preflight':'preflight_attempt_v3','real':'controller_real_attempt_v3'}[mode]

def _expected_paths_and_pins(plan:dict):
    paths=plan.get('paths');pins=plan.get('source_pins')
    mapping={'worker':('worker_sha256',BASE/'worker.py'),'controller':('controller_sha256',BASE/'controller.py'),
      'tests':('tests_sha256',BASE/'test_classifier.py'),'publisher':('publisher_sha256',PUBLISHER),
      'guard':('guard_sha256',GUARD),'guard_config':('guard_config_sha256',GUARD_CONFIG),'observer':('observer_sha256',OBSERVER)}
    if not isinstance(paths,dict) or not isinstance(pins,dict):raise ControllerFailure('E_PLAN_PINS')
    entries=[];expected={}
    for name,(pin,path) in mapping.items():
        if Path(paths.get(name,''))!=path:raise ControllerFailure('E_PLAN_PATH_'+name.upper())
        digest=pins.get(pin)
        if not isinstance(digest,str) or len(digest)!=64:raise ControllerFailure('E_PLAN_PIN_'+name.upper())
        entries.append(path);expected[str(path)]=digest
    for name,item in plan['conversion_evidence'].items():
        path=Path(item['path']);entries.append(path);expected[str(path)]=item['sha256']
    return entries,expected

def _snapshot(runner,plan):
    entries,expected=_expected_paths_and_pins(plan);result={}
    for path in entries:
        raw,sha=runner.read_pinned_bytes(path,SMALL_CAP,expected[str(path)])
        identity=runner.file_identity(path)
        result[str(path)]={'identity':identity,'sha256':sha,'bytes':len(raw)}
    return result

def _supervisor_snapshot(runner):
    raw,sha=runner.read_pinned_bytes(SUPERVISOR,SMALL_CAP,SUPERVISOR_SHA256)
    return {'identity':runner.file_identity(SUPERVISOR),'sha256':sha,'bytes':len(raw)}

def _child_env(mode:str,plan_sha:str)->dict[str,str]:
    env={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','LC_ALL':'C.UTF-8','TZ':'UTC','CUDA_VISIBLE_DEVICES':'',
      'OMP_NUM_THREADS':'1','BLAS_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
      'VECLIB_MAXIMUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','PYTHONNOUSERSITE':'1',
      'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1'}
    if mode in {'preflight','real'}:env['XLAM_CLASSIFICATION_CONTROLLER_PLAN_SHA256']=plan_sha
    return env

def _write_once(path:Path,publisher,blob:bytes)->str:
    partial=path.with_name('.'+path.name+'.partial')
    fd=os.open(partial,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    try:
        view=memoryview(blob)
        while view:
            n=os.write(fd,view)
            if n<=0:raise OSError('short write')
            view=view[n:]
        os.fsync(fd)
    finally:os.close(fd)
    return publisher(partial,path)

def _output_fs(path:Path)->tuple[str,int]:
    if path.exists() or path.is_symlink():raise ControllerFailure('E_OUTPUT_ALREADY_EXISTS')
    probe=path
    while True:
        try:st=probe.lstat()
        except FileNotFoundError:
            if probe.parent==probe:raise ControllerFailure('E_OUTPUT_PARENT_MISSING')
            probe=probe.parent;continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):raise ControllerFailure('E_OUTPUT_PARENT_TYPE')
        break
    cursor=Path(probe.anchor)
    for part in probe.parts[1:]:
        cursor=cursor/part;st=cursor.lstat()
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):raise ControllerFailure('E_OUTPUT_ANCESTOR_TYPE')
    return str(probe),shutil.disk_usage(probe).free

def _safe_error(exc:BaseException)->str:
    code=getattr(exc,'code',None)
    if isinstance(code,str) and code.startswith('E_') and code.replace('_','').isalnum():return code
    return 'E_UNEXPECTED_'+type(exc).__name__.upper()

def _validate_result(receipt:dict,plan:dict)->bool:
    return bool(receipt.get('status')=='CLASSIFICATION_REVIEW_ONLY_NOT_TRAINING_RELEASE' and
      receipt.get('training_release') is False and receipt.get('classification',{}).get('source_rows')==60_000 and
      receipt.get('classification',{}).get('conserved') is True and
      receipt.get('conversion_input',{}).get('bytes')==plan['normalized_input']['bytes'] and
      receipt.get('conversion_input',{}).get('sha256')==plan['normalized_input']['sha256'] and
      receipt.get('conversion_input',{}).get('rows')==plan['normalized_input']['rows'] and
      receipt.get('outputs',{}).get('classification_jsonl_bytes',65<<20)<=64<<20 and
      receipt.get('outputs',{}).get('private_sqlite_index_bytes',65<<20)<=64<<20 and
      receipt.get('outputs',{}).get('private_sqlite_index_identity_phase')=='published_final')

def _published_regular_identity(path:Path)->dict:
    st=path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_nlink!=1:
        raise ControllerFailure('E_PUBLISHED_INDEX_IDENTITY')
    return {'device':st.st_dev,'inode':st.st_ino,'size_bytes':st.st_size,
      'mode':stat.S_IMODE(st.st_mode),'nlink':st.st_nlink,'mtime_ns':st.st_mtime_ns,
      'ctime_ns':st.st_ctime_ns,'regular':True,'symlink':False}

def run(mode:str,plan_path:Path,plan_sha:str)->dict:
    if mode not in {'fixtures','preflight','real'}:raise ControllerFailure('E_MODE')
    attempt=_status_attempt(mode);status_path=attempt/'status.json';log_path=attempt/'worker.log'
    status={'schema_version':1,'mode':mode,'status':'RUNNING','phase':'plan_preflight',
      'controller_pid':os.getpid(),'training_release':False,'input_read_started':False,
      'scope':{'fixtures':'synthetic fixtures only','preflight':'metadata only; no normalized review input read','real':'classification review only'}}
    created=False;runner=None;observer=None;root_identity=None;child=None;known={};child_rc=None
    input_read_started=False;cleanup_complete=False;timed_out=False;tree_over=False;peak=0;samples=0;status_sha=None;publish_method=None
    plan={}
    try:
        if attempt.exists() or attempt.is_symlink():raise ControllerFailure('E_ATTEMPT_EXISTS')
        attempt.mkdir(mode=0o700);created=True
        resource.setrlimit(resource.RLIMIT_AS,(AS_LIMIT,AS_LIMIT));resource.setrlimit(resource.RLIMIT_CPU,(REAL_WALL,REAL_WALL))
        if os.getpriority(os.PRIO_PROCESS,0)<15:os.setpriority(os.PRIO_PROCESS,0,15)
        if os.getpriority(os.PRIO_PROCESS,0)<15:raise ControllerFailure('E_CONTROLLER_NICE')
        supervisor_raw,supervisor_sha=read_small(SUPERVISOR,SUPERVISOR_SHA256)
        runner=_load(SUPERVISOR,supervisor_raw,'xlam_classification_supervisor')
        supervisor_before=_supervisor_snapshot(runner)
        observer=runner.load_pinned_module(OBSERVER,OBSERVER_SHA256,'xlam_classification_owned_observer')
        root_rec=observer.proc_record(os.getpid());root_identity={'pid':os.getpid(),'process_start_ticks':root_rec['process_start_ticks']}
        plan_before=runner.file_identity(plan_path)
        plan_raw,actual_plan_sha=runner.read_pinned_bytes(plan_path,SMALL_CAP,plan_sha)
        if actual_plan_sha!=plan_sha:raise ControllerFailure('E_PLAN_SHA')
        plan=json.loads(plan_raw.decode('utf-8','strict'))
        entries,expected=_expected_paths_and_pins(plan)
        expected[str(SUPERVISOR)]=SUPERVISOR_SHA256;expected[str(OBSERVER)]=OBSERVER_SHA256
        pins_before=_snapshot(runner,plan)
        worker_path=BASE/'worker.py';worker_raw,_=runner.read_pinned_bytes(worker_path,SMALL_CAP,plan['source_pins']['worker_sha256'])
        worker=_load(worker_path,worker_raw,'xlam_classification_worker_preflight')
        worker._validate_conversion_metadata(plan,plan_raw,plan_sha)
        if plan.get('execution_authorized') is True and plan.get('status')!='AUTHORIZED_ONE_PASS_NOT_RUN':raise ControllerFailure('E_PLAN_AUTH_STATUS')
        if mode=='real' and plan.get('execution_authorized') is not True:raise ControllerFailure('E_NOT_AUTHORIZED')
        if mode!='real' and plan.get('status') not in {'PREPARED_NOT_RUN','AUTHORIZED_ONE_PASS_NOT_RUN'}:raise ControllerFailure('E_PLAN_STATE')
        if Path(plan.get('controller_attempts',{}).get(mode,''))!=attempt:
            raise ControllerFailure('E_CONTROLLER_ATTEMPT_PATH')
        guard_raw,_=runner.read_pinned_bytes(GUARD,SMALL_CAP,plan['source_pins']['guard_sha256'])
        guard=_load(GUARD,guard_raw,'xlam_classification_guard')
        cfg_raw,_=runner.read_pinned_bytes(GUARD_CONFIG,SMALL_CAP,plan['source_pins']['guard_config_sha256'])
        guard_status=guard.headroom(json.loads(cfg_raw.decode('utf-8','strict')))
        root_free=shutil.disk_usage('/').free
        if (not guard_status.get('admitted') or guard_status.get('under_oom') or
            guard_status.get('raw_headroom_bytes',0)<17<<30 or guard_status.get('effective_headroom_bytes',0)<32<<30 or
            root_free<1<<30):raise ControllerFailure('E_RESOURCE_GUARD')
        output_parent=output_free=required_output=None
        input_before=None
        if mode=='real':
            output_parent,output_free=_output_fs(Path(plan['paths']['output_directory']))
            required_output=(64<<20)+(64<<20)+(1<<30)
            if output_free<required_output:raise ControllerFailure('E_OUTPUT_FILESYSTEM_SPACE')
            input_before=runner.file_identity(INPUT)
            if (not input_before.get('regular') or input_before.get('symlink') or input_before.get('nlink')!=1 or
                input_before.get('size_bytes')!=plan['normalized_input']['bytes']):raise ControllerFailure('E_INPUT_IDENTITY')
        if plan_before!=runner.file_identity(plan_path):raise ControllerFailure('E_PLAN_CHANGED_PREFLIGHT')
        status.update({'guard':guard_status,'root_mount':'/','root_free_bytes_before':root_free,
          'nice':os.getpriority(os.PRIO_PROCESS,0),'controller_start_ticks':root_identity['process_start_ticks'],
          'limits':{'address_space_bytes':AS_LIMIT,'aggregate_process_tree_rss_bytes':TREE_RSS_LIMIT,
            'raw_headroom_floor_bytes':17<<30,'effective_headroom_floor_bytes':32<<30,'root_free_floor_bytes':1<<30,
            'output_filesystem_required_bytes':required_output,'cuda_visible_devices':'','threads':1,
          'fixture_wall_seconds':120,'real_wall_seconds':600},'pins_before':pins_before,
          'supervisor_sha256':supervisor_sha,'supervisor_before':supervisor_before,'observer_sha256':OBSERVER_SHA256,
          'input_identity_before':input_before,'output_filesystem_parent':output_parent,
          'output_filesystem_free_bytes':output_free,'plan_identity_before':plan_before})
        if log_path.exists() or log_path.is_symlink():raise ControllerFailure('E_LOG_EXISTS')
        if mode=='fixtures':command=[sys.executable,'-m','unittest','-v','test_classifier']
        else:
            flag='--preflight-only' if mode=='preflight' else '--execute'
            command=[sys.executable,str(worker_path),flag,'--plan',str(plan_path),'--expected-plan-sha256',plan_sha]
        status['command']=command;status['phase']='spawn'
        wall=FIXTURE_WALL if mode=='fixtures' else REAL_WALL
        with log_path.open('xb') as log:
            child=subprocess.Popen(command,cwd=str(BASE),env=_child_env(mode,plan_sha),stdout=log,stderr=subprocess.STDOUT,
              start_new_session=True,preexec_fn=lambda:(resource.setrlimit(resource.RLIMIT_AS,(AS_LIMIT,AS_LIMIT)),
                resource.setrlimit(resource.RLIMIT_CPU,(wall,wall))))
            child_rec=observer.proc_record(child.pid);known[(child.pid,child_rec['process_start_ticks'])]={'pid':child.pid,'process_start_ticks':child_rec['process_start_ticks']}
            status['child_pid']=child.pid;status['child_start_ticks']=child_rec['process_start_ticks']
            status['child_nice']=os.getpriority(os.PRIO_PROCESS,child.pid)
            if mode=='real':input_read_started='UNKNOWN'
            status['input_read_started']=input_read_started;deadline=time.monotonic()+wall;status['phase']='observe'
            while child.poll() is None:
                descendants=runner.descendants(observer,root_identity['pid'],root_identity['process_start_ticks'],known)
                rss=observer.proc_record(os.getpid())['rss_bytes']+sum(item['rss_bytes'] for item in descendants)
                peak=max(peak,rss);samples+=1
                if rss>TREE_RSS_LIMIT:tree_over=True;status['failure_code']='E_TREE_RSS_LIMIT';break
                if time.monotonic()>=deadline:timed_out=True;status['failure_code']='E_TIMEOUT';break
                time.sleep(.05)
            if child.poll() is not None:child_rc=child.wait()
            log.flush();os.fsync(log.fileno())
        if child_rc==0 and not timed_out and not tree_over:
            if mode=='preflight':status['child_result']='METADATA_PREFLIGHT_PASS_NO_REVIEW_INPUT_READ';input_read_started=False
            elif mode=='fixtures':status['child_result']='SYNTHETIC_CLASSIFIER_FIXTURES_PASS';input_read_started=False
            else:
                receipt_path=Path(plan['paths']['output_directory'])/'receipt.json'
                receipt_raw=runner.read_pinned_bytes(receipt_path,SMALL_CAP)[0];receipt=json.loads(receipt_raw)
                if not _validate_result(receipt,plan):raise ControllerFailure('E_CLASSIFICATION_RECEIPT_INVALID')
                published_index=Path(plan['paths']['output_directory'])/'identity-index.sqlite'
                if _published_regular_identity(published_index)!=receipt.get('outputs',{}).get('private_sqlite_index_identity'):
                    raise ControllerFailure('E_PUBLISHED_INDEX_IDENTITY_MISMATCH')
                input_after=runner.file_identity(INPUT)
                if input_after!=input_before or receipt.get('conversion_input',{}).get('identity_before')!=input_before or receipt.get('conversion_input',{}).get('identity_after')!=input_after:
                    raise ControllerFailure('E_INPUT_IDENTITY_STABILITY')
                status['input_identity_after']=input_after
                status['classification_receipt_sha256']=hashlib.sha256(receipt_raw).hexdigest()
                status['classification_receipt_bytes']=len(receipt_raw)
                status['child_result']='CLASSIFICATION_REVIEW_ONLY_NOT_TRAINING_RELEASE';input_read_started=True
        status.update({'child_returncode':child_rc,'timed_out':timed_out,'tree_rss_over_limit':tree_over,
          'sampled_tree_rss_max_bytes':peak,'rss_samples':samples,'input_read_started':input_read_started})
    except BaseException as exc:
        status['exception_type']=type(exc).__name__;status['failure_code']=_safe_error(exc)
        status['failure_phase']=status.get('phase')
        if child is None:input_read_started=False
        elif mode=='real' and input_read_started is not True:input_read_started='UNKNOWN'
        status['input_read_started']=input_read_started
    finally:
        status['phase']='cleanup';cleanup={'termination_complete':False,'members_before':[],'members_after_term':[],
          'kill_signaled':[],'members_after_kill':[]}
        if observer is not None and root_identity is not None and runner is not None:
            try:
                cleanup=observer.terminate_owned_descendants(root_identity['pid'],root_identity['process_start_ticks'],known,
                  term_grace=1.0 if mode=='fixtures' else 2.0,kill_grace=2.0,poll_interval=.05)
                cleanup_complete=cleanup.get('termination_complete') is True
            except BaseException as exc:
                status['cleanup_exception_type']=type(exc).__name__;cleanup_complete=False
        if child is not None:
            try:
                if child.poll() is None:child.wait(timeout=3)
                child_rc=child.returncode
            except BaseException as exc:status['reap_exception_type']=type(exc).__name__;cleanup_complete=False
        if observer is not None and root_identity is not None and runner is not None:
            try:remaining=runner.descendants(observer,root_identity['pid'],root_identity['process_start_ticks'],known)
            except BaseException as exc:remaining=[{'observation_error_type':type(exc).__name__}];cleanup_complete=False
        else:remaining=[]
        status['cleanup']=cleanup;status['cleanup_complete']=cleanup_complete
        status['remaining_owned_descendants']=remaining;status['no_descendants']=not remaining and cleanup_complete
        status['owned_process_identities_seen']=[{'pid':pid,'process_start_ticks':ticks} for pid,ticks in sorted(known)]
        status['child_returncode']=child_rc;status['input_read_started']=input_read_started
        status['phase']='postflight'
        if runner is not None:
            try:
                status['pins_after']=_snapshot(runner,plan);status['pins_stable']=status.get('pins_before')==status['pins_after']
                status['supervisor_after']=_supervisor_snapshot(runner)
                status['supervisor_stable']=status.get('supervisor_before')==status['supervisor_after']
                status['plan_identity_after']=runner.file_identity(plan_path);status['plan_stable']=status.get('plan_identity_before')==status['plan_identity_after']
                if mode=='real':status['input_identity_after_controller']=runner.file_identity(INPUT)
            except BaseException as exc:status['postflight_exception_type']=type(exc).__name__;status['pins_stable']=False;status['plan_stable']=False
        else:status['pins_stable']=False;status['plan_stable']=False
        try:
            if log_path.exists() and not log_path.is_symlink():
                identity=runner.file_identity(log_path) if runner else None
                if identity and identity['size_bytes']<=1<<20:
                    raw,_=runner.read_pinned_bytes(log_path,1<<20);status['log_bytes']=len(raw);status['log_sha256']=hashlib.sha256(raw).hexdigest()
                else:status['log_error_code']='E_LOG_SIZE_OR_IDENTITY'
        except BaseException as exc:status['log_error_type']=type(exc).__name__
        passed=(child_rc==0 and not timed_out and not tree_over and cleanup_complete and status.get('no_descendants') is True and
          status.get('pins_stable') is True and status.get('supervisor_stable') is True and status.get('plan_stable') is True and status.get('nice',0)>=15 and
          status.get('child_nice',0)>=15 and not status.get('exception_type') and not status.get('cleanup_exception_type') and
          not status.get('postflight_exception_type') and not status.get('log_error_type') and not status.get('log_error_code') and
          not cleanup.get('members_before') and ((mode=='fixtures' and input_read_started is False) or
          (mode=='preflight' and input_read_started is False and status.get('child_result')=='METADATA_PREFLIGHT_PASS_NO_REVIEW_INPUT_READ') or
          (mode=='real' and input_read_started is True and status.get('child_result')=='CLASSIFICATION_REVIEW_ONLY_NOT_TRAINING_RELEASE')))
        status['status']=('PASS_FIXTURES_ONLY' if mode=='fixtures' else 'PASS_METADATA_PREFLIGHT_ONLY' if mode=='preflight' else 'PASS_CLASSIFICATION_REVIEW_ONLY') if passed else 'FAIL_CLOSED'
        status['controller_returncode']=0 if passed else 1;status['phase']='terminal'
        if created and not status_path.exists():
            try:
                publisher_raw=runner.read_pinned_bytes(PUBLISHER,SMALL_CAP,PUBLISHER_SHA256)[0] if runner else b''
                if publisher_raw:
                    publisher=_load(PUBLISHER,publisher_raw,'xlam_classification_status_publisher')
                    blob=(json.dumps(status,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
                    status_sha=hashlib.sha256(blob).hexdigest();publish_method=_write_once(status_path,publisher.publish_partial_once,blob)
                else:
                    blob=(json.dumps(status,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
                    status_sha=write_status_exclusive(status_path,blob);publish_method='exclusive-create'
            except BaseException as exc:status['status']='FAIL_STATUS_WRITE';status['controller_returncode']=1;status['status_write_exception_type']=type(exc).__name__
    print(json.dumps({'status':status.get('status'),'controller_returncode':status.get('controller_returncode'),
      'child_returncode':status.get('child_returncode'),'input_read_started':status.get('input_read_started'),
      'cleanup_complete':status.get('cleanup_complete'),'no_descendants':status.get('no_descendants'),
      'pins_stable':status.get('pins_stable'),'status_path':str(status_path),'status_sha256':status_sha,
      'status_publication_method':publish_method},sort_keys=True))
    return status

def read_small(path:Path,expected_sha:str)->tuple[bytes,str]:
    import stat
    before=path.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode) or before.st_size>SMALL_CAP:raise ControllerFailure('E_SMALL_PIN_SIZE')
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0));parts=[];total=0;digest=hashlib.sha256()
    try:
        ident=lambda s:(s.st_dev,s.st_ino,s.st_size,stat.S_IMODE(s.st_mode),s.st_nlink,s.st_mtime_ns,s.st_ctime_ns)
        if ident(os.fstat(fd))!=ident(before):raise ControllerFailure('E_SMALL_PIN_FD_PATH')
        while total<before.st_size:
            block=os.read(fd,min(65536,before.st_size-total))
            if not block:break
            total+=len(block);digest.update(block);parts.append(block)
        after=os.fstat(fd)
    finally:os.close(fd)
    if total!=before.st_size or ident(after)!=ident(before) or ident(path.lstat())!=ident(before) or digest.hexdigest()!=expected_sha:
        raise ControllerFailure('E_SMALL_PIN_CHANGED_OR_SHA')
    return b''.join(parts),digest.hexdigest()

def write_status_exclusive(path:Path,blob:bytes)->str:
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    try:
        view=memoryview(blob)
        while view:
            n=os.write(fd,view)
            if n<=0:raise OSError('short write')
            view=view[n:]
        os.fsync(fd);dfd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(dfd);os.close(dfd)
    finally:os.close(fd)
    return hashlib.sha256(blob).hexdigest()

def main(argv=None)->int:
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('fixtures','preflight','real'),required=True)
    parser.add_argument('--plan',type=Path,default=PLAN);parser.add_argument('--expected-plan-sha256',required=True)
    args=parser.parse_args(argv);result=run(args.mode,args.plan,args.expected_plan_sha256)
    return int(result.get('controller_returncode',1))

if __name__=='__main__':raise SystemExit(main())

"""Run SHA-pinned stdlib targets at 128MiB AS/tree; real asset reads require a separate pinned root ticket."""
from __future__ import annotations
import argparse,hashlib,json,os,re,resource,shutil,subprocess,sys,time,types
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');BUILD=Path('/opt/yuformer-build');SMALL=1<<20
OBS=BUILD/'qualify_postintegration_rl_cpu_20261209_v46_1.py';OBS_SHA='67b19c61f3b7d4e30b9610c0e2f3eebacaa31a2effee083c84cc9fe5dcb88fa4'
GUARD=ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py';GUARD_SHA='a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499';CFG=ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json';CFG_SHA='93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232'

def ident(p):
 import stat
 s=p.lstat();assert stat.S_ISREG(s.st_mode) and not stat.S_ISLNK(s.st_mode),p
 return [s.st_dev,s.st_ino,s.st_size,s.st_mode,s.st_nlink,s.st_mtime_ns,s.st_ctime_ns]
def bounded(p,h=None,cap=SMALL):
 p=Path(p);before=ident(p);assert before[2]<=cap,p;fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
 try:
  s=os.fstat(fd);assert [s.st_dev,s.st_ino,s.st_size,s.st_mode,s.st_nlink,s.st_mtime_ns,s.st_ctime_ns]==before
  parts=[];n=0
  while n<=cap:
   block=os.read(fd,min(65536,cap+1-n))
   if not block:break
   parts.append(block);n+=len(block)
  s=os.fstat(fd);after=[s.st_dev,s.st_ino,s.st_size,s.st_mode,s.st_nlink,s.st_mtime_ns,s.st_ctime_ns]
 finally:os.close(fd)
 assert n==before[2] and n<=cap and after==before==ident(p),p
 raw=b''.join(parts);actual=hashlib.sha256(raw).hexdigest();assert h is None or actual==h,(p,actual,h);return raw,actual,before

def module(p,h,name):
 raw,_,_=bounded(p,h);m=types.ModuleType(name);m.__file__=str(p);exec(compile(raw,str(p),'exec'),m.__dict__);return m

def snapshot(pins):return {p:{'sha256':bounded(Path(p),h)[1],'stat':ident(Path(p))}for p,h in pins.items()}

def write(p,value):
 raw=(json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode();assert len(raw)<2<<20
 with p.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 return hashlib.sha256(raw).hexdigest()

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--plan-sha256',required=True);parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
 # Parent remains a bounded stdlib helper; child may raise only its SOFT limit
 # within the explicitly inherited hard limit. Never raise an inherited hard cap.
 resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));os.setpriority(os.PRIO_PROCESS,0,15)
 plan_raw,plan_sha,plan_stat=bounded(args.plan,args.plan_sha256);plan=json.loads(plan_raw);assert plan['schema_version']==1
 assert plan['status']=='PREPARED_ROOT_AUTHORIZED_CPU_TARGET_NOT_RUN';assert plan['gpu_allowed'] is False and type(plan['corpus_reads_allowed']) is bool
 out=Path(plan['attempt_directory']);cwd=Path(plan['cwd']);command=plan['command'];timeout=plan['wall_timeout_seconds'];rss_cap=plan['tree_rss_cap_bytes']
 assert out.is_absolute() and out.is_relative_to(BUILD) and not out.exists() and not out.is_symlink();assert cwd.is_dir() and (cwd==ROOT or cwd.is_relative_to(BUILD))
 is_test = command[:3] == ['/usr/bin/python3','-m','unittest']
 is_script = (command[0]=='/usr/bin/python3' and command[1].endswith('.py') and str((cwd/command[1]).resolve()) in plan['source_pins'])
 assert is_test or is_script
 if plan['corpus_reads_allowed']:
  assert is_script and '--execute' in command
  auth=plan['asset_read_authorization'];assert set(auth)=={'ticket_path','ticket_sha256','worker_plan_path','worker_plan_sha256'}
  for key in ('ticket','worker_plan'):assert plan['source_pins'][auth[key+'_path']]==auth[key+'_sha256']
  ticket=json.loads(bounded(auth['ticket_path'],auth['ticket_sha256'])[0]);assert ticket['training_release'] is False and ticket['gpu_allowed'] is False
  if ticket.get('authorization_status')=='AUTHORIZED_ONE_ROW_PREAD_ONLY':
   assert set(ticket)=={'schema_version','ticket_id','authorized_at','authorization_status','plan_sha256','normalized_path','normalized_bytes','normalized_sha256','normalized_identity','row','max_read_bytes','index_reads','raw_source_reads','training_release','gpu_allowed'}
   assert ticket['schema_version']==1 and ticket['plan_sha256']==auth['worker_plan_sha256']
   assert type(ticket['max_read_bytes']) is int and 0<ticket['max_read_bytes']<=8192
   assert type(ticket['index_reads']) is int and ticket['index_reads']==0 and type(ticket['raw_source_reads']) is int and ticket['raw_source_reads']==0
   assert Path(ticket['normalized_path']).is_relative_to(ROOT/'data/raw/posttrain_research_20261209')
   assert type(ticket['row']['length']) is int and 0<ticket['row']['length']<=ticket['max_read_bytes']
   assert type(ticket['row']['offset']) is int and 0<=ticket['row']['offset'] and ticket['row']['offset']+ticket['row']['length']<=ticket['normalized_bytes']
   assert ticket['normalized_identity']['regular'] is True and ticket['normalized_identity']['symlink'] is False
  elif ticket.get('asset_kind','normalized_seek')=='normalized_seek':
   assert 0<ticket['normalized_input_pread_bytes_maximum']<=24<<20 and ticket['normalized_input_rows_maximum']<=24
   assert 0<ticket['new_index_hash_and_logical_bytes_maximum']<=64<<20
  else:
   assert ticket['asset_kind']=='private_envelope_only' and 0<ticket['private_envelope_bytes_maximum']<=8<<20
   assert ticket['normalized_or_index_reads_allowed'] is False and ticket['old_raw_reads_allowed'] is False
   assert Path(ticket['private_envelope_path']).is_relative_to(BUILD)
 else:assert not plan.get('asset_read_authorization')
 assert type(plan['minimum_passed']) is int and ((is_test and plan['minimum_passed']>=1) or (is_script and plan['minimum_passed']==0))
 pythonpath=plan.get('pythonpath',[])
 assert isinstance(pythonpath,list) and all(isinstance(x,str) and Path(x).is_absolute() and Path(x).is_dir() and (Path(x).is_relative_to(cwd) or Path(x)==Path('/opt/yuformer-posttrain-data-deps')) for x in pythonpath)
 assert type(timeout) is int and 1<=timeout<=600 and rss_cap==(128<<20)
 assert isinstance(plan['source_pins'],dict) and 1<=len(plan['source_pins'])<=512
 pins=dict(plan['source_pins']);pins.update({str(OBS):OBS_SHA,str(GUARD):GUARD_SHA,str(CFG):CFG_SHA,str(args.plan):plan_sha,str(Path(__file__).resolve()):bounded(Path(__file__).resolve())[1]})
 for p in pins:
  path=Path(p);assert path.is_absolute() and path.suffix in {'.py','.json','.md','.patch','.yaml','.toml'} and not path.is_relative_to(ROOT/'data/raw') and not path.is_relative_to(BUILD/'github-auth-yuhaoyan04') and not path.is_relative_to(BUILD/'huggingface-posttrain-auth'),p
 observer=module(OBS,OBS_SHA,'cpu_target_owned_tree_observer');guard=module(GUARD,GUARD_SHA,'cpu_target_memory_guard');cfg=json.loads(bounded(CFG,CFG_SHA)[0]);admission=guard.headroom(cfg)
 assert admission['admitted'] and admission['raw_headroom_bytes']>=17<<30 and admission['effective_headroom_bytes']>=32<<30 and observer.phase_census_complete()
 assert shutil.disk_usage('/').free>=1<<30 and shutil.disk_usage(out.parent).free>=2<<30
 before=snapshot(pins);assert ident(args.plan)==plan_stat
 if args.preflight_only:
  print(json.dumps({'status':'PASS_METADATA_ONLY_PREFLIGHT','source_pin_count':len(pins),'model_or_test_started':False,'corpus_reads':0}));return 0
 out.mkdir(mode=0o700);(out/'tmp').mkdir(mode=0o700);log=out/'worker.log';child=None;known={};own=observer.proc_record(os.getpid());peak=samples=0;timed_out=over=False
 status={'schema_version':1,'status':'RUNNING','scope':plan['scope'],'started_at':datetime.now(timezone.utc).isoformat(),'plan_sha256':plan_sha,'source_pins_before':before,'memory_admission':admission,'phase_census_ready':True,'child_started':False,'gpu_allowed':False,'corpus_reads_allowed':plan['corpus_reads_allowed'],'command':command,'cwd':str(cwd),'limits':{'parent_soft_AS_bytes':128<<20,'parent_hard_AS_and_child_AS_bytes':128<<20,'aggregate_parent_descendant_sampled_RSS_bytes':rss_cap,'wall_seconds':timeout,'raw_headroom_bytes':17<<30,'effective_headroom_bytes':32<<30,'log_bytes':2<<20,'each_child_output_file_bytes':8<<20}}
 env={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','LC_ALL':'C.UTF-8','TZ':'UTC','CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','PYTHONUNBUFFERED':'1','TMPDIR':str(out/'tmp')}
 if pythonpath:env['PYTHONPATH']=os.pathsep.join(pythonpath)
 env.update(TOKENIZERS_PARALLELISM='false',HF_HOME='/opt/yuformer-build/huggingface-posttrain-auth')
 if plan['corpus_reads_allowed']:
  env['XLAM_SEEK_AUDIT_PLAN_SHA256']=plan['asset_read_authorization']['worker_plan_sha256']
 try:
  def limits():
   resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));resource.setrlimit(resource.RLIMIT_CPU,(600,600));resource.setrlimit(resource.RLIMIT_FSIZE,(8<<20,8<<20))
  with log.open('xb') as f:
   child=subprocess.Popen(command,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=limits);status['child_started']=True;record=observer.proc_record(child.pid);known[(child.pid,record['process_start_ticks'])]=record;status['child_process']=record;status['child_nice']=os.getpriority(os.PRIO_PROCESS,child.pid);start=time.monotonic()
   while child.poll() is None:
    tree=observer.descendant_tree_snapshot(own['pid'],own['process_start_ticks'],known);rss=observer.proc_record(own['pid'])['rss_bytes']+sum(x['rss_bytes']for x in tree);peak=max(peak,rss);samples+=1
    if rss>rss_cap:over=True;raise RuntimeError('E_OWNED_TREE_RSS_CAP')
    if time.monotonic()-start>timeout:timed_out=True;raise RuntimeError('E_WALL_TIMEOUT')
    if log.stat().st_size>2<<20:raise RuntimeError('E_LOG_BYTE_CAP')
    try:child.wait(timeout=.1)
    except subprocess.TimeoutExpired:pass
   f.flush();os.fsync(f.fileno());status['child_returncode']=child.returncode
  assert child.returncode==0,'E_ACTUAL_TEST_EXIT_NONZERO'
 except BaseException as exc:status.update(exception_type=type(exc).__name__,failure_code=str(exc)[:200])
 finally:
  cleanup=observer.terminate_owned_descendants(own['pid'],own['process_start_ticks'],known,term_grace=1,kill_grace=2,poll_interval=.05);status['cleanup']=cleanup
  if child is not None:
   child.wait(timeout=5);status['child_returncode']=child.returncode
  status['no_descendants']=not observer.descendant_tree_snapshot(own['pid'],own['process_start_ticks'],known)
  status.update(sampled_parent_descendant_RSS_max_bytes=peak,rss_samples=samples,timed_out=timed_out,RSS_cap_exceeded=over)
  try:status['source_pins_after']=snapshot(pins);status['pins_stable']=status['source_pins_before']==status['source_pins_after']
  except BaseException as exc:status.update(pins_stable=False,postflight_error_type=type(exc).__name__)
  try:
   raw,log_sha,_=bounded(log,cap=2<<20);text=raw.decode('utf-8',errors='replace');status['log_sha256']=log_sha;status['log_bytes']=len(raw)
   if is_test and command[2]=='pytest':
    count=re.findall(r'(\d+) passed',text);status['passed']=int(count[-1]) if count else 0;sub=re.findall(r'(\d+) subtests passed',text);status['included_subtests']=int(sub[-1]) if sub else 0
   elif is_test:
    count=re.findall(r'Ran (\d+) tests? in ([0-9.]+)s',text);status['tests_run']=int(count[-1][0]) if count else 0;status['test_duration_seconds']=float(count[-1][1]) if count else None;status['passed']=status['tests_run'] if re.search(r'^OK$',text,re.M) else 0
   else:status['passed']=0;status['execution_kind']='SCRIPT_PROCESS_ONLY_RECEIPT_VALIDATION_REQUIRED_BY_OUTER_CONTROLLER'
  except BaseException as exc:status.update(log_error_type=type(exc).__name__)
  passed=status.get('child_returncode')==0 and status.get('passed',0)>=plan['minimum_passed'] and status['pins_stable'] and status['no_descendants'] and cleanup.get('termination_complete') is True and not cleanup.get('members_before') and not any(k in status for k in ['exception_type','log_error_type','postflight_error_type']) and status.get('child_nice',0)>=15 and not timed_out and not over
  status.update(status='PASS_CURRENT_SOURCE_CPU_TARGET_NOT_PRODUCTION_RELEASE' if passed else 'FAIL_PRESERVE_CPU_TARGET_EVIDENCE',controller_returncode=0 if passed else 1,completed_at=datetime.now(timezone.utc).isoformat());h=write(out/'status.json',status)
 print(json.dumps({k:status.get(k) for k in ['status','controller_returncode','child_returncode','passed','included_subtests','pins_stable','no_descendants','sampled_parent_descendant_RSS_max_bytes','rss_samples'] }|{'status_path':str(out/'status.json'),'status_sha256':h}));return status['controller_returncode']
if __name__=='__main__':raise SystemExit(main())

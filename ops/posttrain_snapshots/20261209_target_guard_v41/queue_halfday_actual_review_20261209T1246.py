"""One due-time review, never poll PT/GPU before the scheduled twelve-hour slot."""
import hashlib,importlib.util,json,os,signal,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
r=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');os.chdir(r);os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
due=datetime.fromisoformat('2026-12-09T12:46:12.619001+00:00');marker=r/'data/health/assistant-halfday-review-controller-20261209T1246.json';assert not marker.exists()
state={'status':'WAIT_DUE_NO_PT_OR_GPU_READS','due_at':due.isoformat(),'started_at':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'scope':'One existing source-pinned read-only12h operational review, no active training changes; original CPU memory floors and3GiB own tree cap.'}
def publish():
 state['updated_at']=datetime.now(timezone.utc).isoformat();tmp=marker.with_suffix('.tmp');tmp.write_text(json.dumps(state,sort_keys=True,indent=2)+'\n');os.replace(tmp,marker)
def proc(pid):
 a=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split();return {'pid':pid,'state':a[0],'process_start_ticks':int(a[19]),'rss_bytes':int(a[21])*os.sysconf('SC_PAGE_SIZE')}
def tree(pid):
 try:values=[proc(pid)];children=Path('/proc',str(pid),'task',str(pid),'children').read_text().split()
 except FileNotFoundError:return []
 for child in children:values+=tree(int(child))
 return values
state.update(proc(os.getpid()));publish();child=None;seen={}
try:
 while datetime.now(timezone.utc)<due:
  time.sleep(min(60,max(.01,(due-datetime.now(timezone.utc)).total_seconds())))
 cadence=read(r/'data/health/assistant-monitoring-cadence.json');review=r/'data/health/assistant-half-day-pretrain-review-20261209T1246.json'
 if datetime.fromisoformat(cadence['next_review_at'])>due:
  assert review.exists()and Path(cadence['last_review_evidence']).resolve()==review.resolve()
  state.update(status='ALREADY_COMPLETED_BY_EXISTING_DUE_REVIEW_NO_DUPLICATE',returncode=0,review_sha256=sha(review));publish();print(json.dumps({'status':state['status']}));raise SystemExit(0)
 assert datetime.fromisoformat(cadence['next_review_at'])==due
 spec=importlib.util.spec_from_file_location('guard',r/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
 while True:
  m=g.headroom(read(r/'sft/configs/posttrain_cpu_pipeline_v2.json'));state.update(status='WAIT_ORIGINAL_MEMORY_BEFORE_DUE_REVIEW',memory_admission=m);publish()
  if m['admitted'] and m['raw_headroom_bytes']>=17<<30:break
  time.sleep(60)
 script=Path(cadence['on_demand_readonly_review_script']);assert sha(script)==cadence['on_demand_readonly_review_script_sha256']=='ff104f2c5626f9fe0009e9599deda4e27706a54324b6fc6811f34a723ead0eca'
 env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
 log=r/'data/health/assistant-halfday-review-controller-20261209T1246.log';cmd=['/opt/yuformer-torchtitan/bin/python',str(script)]
 state.update(status='RUNNING_EXISTING_SOURCE_PINNED_DUE_REVIEW',command=cmd,review_script_sha256=sha(script),log=str(log),rss_limit_bytes=3<<30);publish();start=time.monotonic()
 with log.open('x')as handle:
  child=subprocess.Popen(cmd,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True);state['child']=proc(child.pid)
  while child.poll()is None:
   nodes=tree(child.pid)
   for n in nodes:seen[(n['pid'],n['process_start_ticks'])]=n
   rss=sum(n['rss_bytes']for n in nodes);state['sampled_maximum_child_tree_rss_bytes']=max(state.get('sampled_maximum_child_tree_rss_bytes',0),rss);assert rss<=3<<30;assert time.monotonic()-start<300
   publish()
   try:child.wait(timeout=1)
   except subprocess.TimeoutExpired:pass
 state.update(actual_child_returncode=child.returncode,log_sha256=sha(log),elapsed_seconds=time.monotonic()-start);publish();assert child.returncode==0,'Due review child failed; preserve actual evidence, no blind replay'
 lingering=[]
 for pid,ticks in seen:
  try:n=proc(pid)
  except FileNotFoundError:continue
  if n['process_start_ticks']==ticks and n['state']not in ['Z','X']:lingering.append(n)
 assert not lingering;state['lingering_owned_descendants']=lingering
 v=read(review);assert datetime.fromisoformat(v['reviewed_at'])>=due
 state.update(status='PASS_ACTUAL_DUE_OPERATIONAL_REVIEW_EXECUTION_NOT_FINAL_MODEL_QUALITY',returncode=0,review_path=str(review),review_sha256=sha(review),review_status=v['status']);publish();print(json.dumps({k:state[k]for k in ['status','actual_child_returncode','review_sha256','review_status']}))
except SystemExit:raise
except BaseException as e:
 if child is not None and child.poll()is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
 state.update(status='FAIL_DUE_REVIEW_CONTROLLER_NO_ACTIVE_TRAINING_MUTATION',returncode=1,error_type=type(e).__name__,error=str(e));publish();raise

import hashlib,importlib.util,json,os,signal,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
r=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');os.chdir(r);os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
d=Path('/opt/yuformer-build/sft-trainer-method-canary-20261209-v6');assert not d.exists();d.mkdir()
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def proc(pid):
 a=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split();return {'pid':pid,'state':a[0],'process_start_ticks':int(a[19]),'rss_bytes':int(a[21])*os.sysconf('SC_PAGE_SIZE')}
def tree(pid):
 try:values=[proc(pid)];children=Path('/proc',str(pid),'task',str(pid),'children').read_text().split()
 except FileNotFoundError:return []
 for child in children:values+=tree(int(child))
 return values
state={'status':'PREPARE_ORIGINAL_GUARD_AND_FROZEN_SOURCE',**proc(os.getpid()),'started_at':datetime.now(timezone.utc).isoformat(),'scope':'Actual inherited Trainer method body only, manual injected CPU attributes; not production constructor/FSDP2/NCCL/GPU qualification. No PT poll or PT/input/environment changes.'}
marker=d/'controller_status.json'
def publish():
 state['updated_at']=datetime.now(timezone.utc).isoformat();tmp=marker.with_suffix('.tmp');tmp.write_text(json.dumps(state,sort_keys=True,indent=2)+'\n');os.replace(tmp,marker)
publish();child=None;seen={}
try:
 spec=importlib.util.spec_from_file_location('guard',r/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
 m=g.headroom(read(r/'sft/configs/posttrain_cpu_pipeline_v2.json'));state['memory_admission']=m;assert m['admitted']and m['raw_headroom_bytes']>=17<<30
 core=read(r/'data/posttrain/qualifications/posttrain-cpu-tests-20261209-v40.json');pins={p:sha(r/p) for p in core['source_pins']};state['baseline_scope']='Current hashes, not historical v40 runtime qualification. This new canary does not relabel471 as current.'
 script=Path('/opt/yuformer-build/sft_trainer_train_step_canary_20261209_v6.py');state['script_sha256']=sha(script);state['source_pins']=pins
 def unchanged():
  assert sha(script)==state['script_sha256']
  for p,h in pins.items():assert sha(r/p)==h,p
 unchanged()
 cmd=['/opt/yuformer-cpu-tests/bin/python','-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(script),'--out',str(d/'experiment')]
 env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false','PYTHONPATH':'/opt/yuformer-posttrain-data-deps:sft/src:rl/src:tools'}
 log=d/'actual-child.log';state.update(command=cmd,log=str(log),rss_limit_bytes=4<<30,status='RUNNING_ACTUAL_INHERITED_METHOD_CPU_CHILD');publish();start=time.monotonic()
 with log.open('x') as handle:
  child=subprocess.Popen(cmd,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True);state['child']=proc(child.pid)
  while child.poll()is None:
   nodes=tree(child.pid)
   for n in nodes:seen[(n['pid'],n['process_start_ticks'])]=n
   rss=sum(n['rss_bytes']for n in nodes);state['sampled_maximum_child_tree_rss_bytes']=max(state.get('sampled_maximum_child_tree_rss_bytes',0),rss)
   assert rss<=4<<30,'Owned canary tree RSS exceeds4GiB';assert time.monotonic()-start<240,'Owned canary timeout'
   unchanged();publish()
   try:child.wait(timeout=1)
   except subprocess.TimeoutExpired:pass
 state.update(actual_child_returncode=child.returncode,elapsed_seconds=time.monotonic()-start,log_sha256=sha(log));publish()
 lingering=[]
 for pid,ticks in seen:
  try:n=proc(pid)
  except FileNotFoundError:continue
  if n['process_start_ticks']==ticks and n['state']not in ['Z','X']:lingering.append(n)
 state['lingering_owned_descendants']=lingering;assert not lingering;assert child.returncode==0,'Actual child failed; preserve source/log and no blind retry'
 unchanged();receipt=d/'experiment/receipt.json';v=read(receipt);assert v['status']=='PASS_INHERITED_TORCHTITAN_TRAIN_STEP_CPU_CANARY_NOT_CONSTRUCTOR_OR_FSDP_QUALIFICATION';assert v['script_sha256']==state['script_sha256']
 assert len(v['nonempty_two_rank_receipts'])==2
 for rank in v['nonempty_two_rank_receipts']:
  assert rank['actual_tt_denominators_per_microbatch']==[6,6] and rank['clip_calls']==1 and rank['adam_step_values']==[1]
 state.update(status=v['status'],returncode=0,receipt=str(receipt),receipt_sha256=sha(receipt));publish();print(json.dumps({'status':state['status'],'actual_child_returncode':child.returncode,'receipt_sha256':sha(receipt)}))
except BaseException as e:
 if child is not None and child.poll()is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
 state.update(status='FAIL_ACTUAL_INHERITED_METHOD_CPU_CANARY_PRESERVE_LOGS',returncode=1,error_type=type(e).__name__,error=str(e),actual_child_returncode=child.returncode if child is not None else None)
 log=d/'actual-child.log'
 if log.exists():state['log_sha256']=sha(log)
 publish();raise

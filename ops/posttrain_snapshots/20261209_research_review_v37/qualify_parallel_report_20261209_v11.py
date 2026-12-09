import hashlib,importlib.util,json,os,signal,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
r=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');os.chdir(r);os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def nodes(pid):
 try:
  x=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split();a=[{'pid':pid,'ticks':int(x[19]),'rss':int(x[21])*os.sysconf('SC_PAGE_SIZE')}];c=Path('/proc',str(pid),'task',str(pid),'children').read_text().split()
 except FileNotFoundError:return []
 for n in c:a+=nodes(int(n))
 return a
spec=importlib.util.spec_from_file_location('guard',r/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
out=r/'data/posttrain/qualifications/parallel-report-20261209-v11';out.mkdir(exist_ok=False)
paths=['tools/export_parallel_posttrain_progress.py','tools/export_pretrain_report.py','tools/export_posttrain_progress.py','tools/maintain_pretrain_repository.py','tools/tests/test_parallel_posttrain_report.py','tools/tests/test_report_export.py','tools/tests/test_repository_maintenance.py','sft/scripts/orchestrate_posttrain_cpu_pipeline.py','sft/configs/posttrain_cpu_pipeline_v2.json','tools/configs/posttrain_iteration_20261209_v32.json','tools/configs/posttrain_iteration_20261209_v36.json','tools/configs/posttrain_iteration_20261209_v37.json']
pins={p:sha(r/p) for p in paths};pins[str(Path(__file__))]=sha(__file__)
s={'status':'WAIT_ORIGINAL_MEMORY_GUARD','started_at':now(),'source_pins':pins,'stages':{},'scope':'Current report/publication controls plus additive real metadata export; no raw data or GPU polling, no historical audit mutation. Nice15/CUDAhidden/OMP1/raw16-effective32 plus1GiB import reserve; own tree sampledRSS<=1GiB.'};marker=out/'controller_status.json';child=None

def publish():
 s['updated_at']=now();p=marker.with_suffix('.tmp');p.write_text(json.dumps(s,sort_keys=True,ensure_ascii=False,indent=2)+'\n');os.replace(p,marker)
def unchanged():
 for p,h in pins.items():assert sha(r/p)==h,p
def run(name,cmd):
 global child
 while True:
  unchanged();m=g.headroom(read('sft/configs/posttrain_cpu_pipeline_v2.json'));s.update(status='WAIT_ORIGINAL_MEMORY_GUARD_'+name,memory_admission=m);publish()
  if m['admitted'] and m['raw_headroom_bytes']>=17<<30:break
  time.sleep(60)
 log=out/(name.lower()+'.log');stage={'command':cmd,'log':str(log),'status':'RUNNING'};s['stages'][name]=stage;start=time.monotonic();seen={}
 with log.open('x') as f:
  child=subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONPATH':str(r)},stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  while child.poll() is None:
   ns=nodes(child.pid)
   for n in ns:seen[(n['pid'],n['ticks'])]=n
   stage['sampled_tree_rss_bytes']=max(stage.get('sampled_tree_rss_bytes',0),sum(n['rss'] for n in ns));assert stage['sampled_tree_rss_bytes']<=1<<30;assert time.monotonic()-start<600;unchanged();s['status']='RUNNING_'+name;publish()
   try:child.wait(timeout=1)
   except subprocess.TimeoutExpired:pass
 stage.update(returncode=child.returncode,elapsed_seconds=time.monotonic()-start,log_sha256=sha(log),status='PASS_ACTUAL_CHILD_EXIT0' if child.returncode==0 else 'FAIL_ACTUAL_CHILD_EXIT_NONZERO');publish()
 assert child.returncode==0,'Actual child failure, preserve logs; noautomaticretry'
 return stage
try:
 while True:
  dependency=read(r/'data/posttrain/qualifications/parallel-data-qualified-20261209-v37/controller_status.json')
  assert not dependency['status'].startswith('FAIL_'),'Selected current data attempt failed; no success export'
  if dependency.get('returncode')==0 and dependency['status']=='PASS_CURRENT_CPU_AND_RESEARCH_REVIEW_WITH_QUARANTINE_NOT_TRAINING_RELEASE':break
  s.update(status='WAIT_CURRENT_V37_DATA_TERMINAL_SUCCESS',dependency_status=dependency['status']);publish();time.sleep(30)
 a=run('REPORT_AND_MAINTENANCE_TESTS',['/opt/yuformer-cpu-tests/bin/python','-m','pytest','-p','no:cacheprovider','-q','--tb=short','tools/tests/test_parallel_posttrain_report.py','tools/tests/test_report_export.py','tools/tests/test_repository_maintenance.py'])
 import re
 text=Path(a['log']).read_text();match=re.search(r'(\d+) passed',text);assert match and not re.search(r'\d+ (?:failed|error|skipped|xfailed)',text);s['actual_tests_run']=int(match[1])
 run('REAL_V37_BUNDLE_EXPORT',['/opt/yuformer-torchtitan/bin/python','tools/export_parallel_posttrain_progress.py','--root',str(r),'--bundle','tools/configs/posttrain_iteration_20261209_v37.json'])
 s.update(status='PASS_CURRENT_REPORT_CONTROLS_AND_REAL_V37_BUNDLE_EXPORT',returncode=0);publish();print(json.dumps({'status':s['status'],'actual_tests_run':s['actual_tests_run']}))
except BaseException as e:
 if child is not None and child.poll() is None:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30)
 s.update(status='FAIL_REPORT_QUALIFICATION_KEEP_ACTUAL_LOGS',error=str(e),error_type=type(e).__name__);publish();raise

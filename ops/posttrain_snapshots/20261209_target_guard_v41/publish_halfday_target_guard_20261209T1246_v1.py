import hashlib,importlib.util,json,os,signal,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
r=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');os.chdir(r);os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
state_path=r/'data/health/halfday-target-guard-publication-20261209T1246-v1.json';assert not state_path.exists()
state={'status':'WAIT_CURRENT_V41_COMPONENT_AND_ORIGINAL_MEMORY','started_at':now(),'pid':os.getpid(),'scope':'Publish actual current479 CPU and retained32 report-tool controls, review-only new data findings and reusable incidents; cached actual12:46 PT review retains its original date; no additional PT/GPU polling. Full391 protected check and staged release audit before normal authenticated push; no fresh GPU/PT poll or raw dataset publication.'}
def publish():
 state['updated_at']=now();tmp=state_path.with_suffix('.tmp');tmp.write_text(json.dumps(state,sort_keys=True,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,state_path)
spec=importlib.util.spec_from_file_location('guard',r/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
qpath=r/'data/posttrain/qualifications/parallel-report-20261209-v11/controller_status.json';publish()
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','GH_CONFIG_DIR':'/opt/yuformer-build/github-auth-yuhaoyan04','YUFORMER_GH_CLI':'/opt/yuformer-build/github-cli-2.105.0/gh'}
def proc(pid):
 x=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split();return {'pid':pid,'process_start_ticks':int(x[19]),'state':x[0],'rss_bytes':int(x[21])*os.sysconf('SC_PAGE_SIZE')}
def tree(pid):
 try:a=[proc(pid)];children=Path('/proc',str(pid),'task',str(pid),'children').read_text().split()
 except FileNotFoundError:return []
 for child in children:a+=tree(int(child))
 return a
state.update(proc(os.getpid()));publish()
def run(name,cmd,timeout=180):
 log=r/('data/health/halfday-target-guard-publication-20261209T1246-v1-'+name+'.log');stage={'log':str(log),'command':cmd,'rss_limit_bytes':1<<30};state.setdefault('children',{})[name]=stage;state.update(status='RUNNING_'+name);publish();p=None;start=time.monotonic();seen={}
 try:
  with log.open('x') as f:
   p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);stage['child']=proc(p.pid)
   while p.poll() is None:
    ns=tree(p.pid)
    for node in ns:seen[(node['pid'],node['process_start_ticks'])]=node
    stage['sampled_maximum_tree_rss_bytes']=max(stage.get('sampled_maximum_tree_rss_bytes',0),sum(n['rss_bytes'] for n in ns));assert stage['sampled_maximum_tree_rss_bytes']<=1<<30,'OwnpublicationtreeRSSbudget';assert time.monotonic()-start<timeout,'Ownpublicationchildtimeout';publish()
    try:p.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
  stage.update(returncode=p.returncode,elapsed_seconds=time.monotonic()-start,log_sha256=sha(log));publish();assert p.returncode==0,name
  for pid,ticks in seen:
   try:node=proc(pid)
   except FileNotFoundError:continue
   assert node['process_start_ticks']!=ticks or node['state'] in ['Z','X'],'Ownedpublicationdescendantstilllive'
 except BaseException:
  if p is not None and p.poll() is None:
   os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(timeout=30)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=10)
  stage.update(returncode=p.returncode if p is not None else None,elapsed_seconds=time.monotonic()-start,log_sha256=sha(log) if log.exists() else None);publish();raise

try:
 memory=g.headroom(read('sft/configs/posttrain_cpu_pipeline_v2.json'));state['memory_admission']=memory;publish()
 assert memory['admitted'] and memory['raw_headroom_bytes']>=17<<30,'Original memory floor'
 q=read(qpath);assert q['status']=='PASS_CURRENT_REPORT_CONTROLS_AND_REAL_V37_BUNDLE_EXPORT' and q['returncode']==0 and q['actual_tests_run']==32
 for p,h in q['source_pins'].items():assert sha(r/p)==h,p
 core=r/'data/posttrain/qualifications/posttrain-cpu-tests-20261209-v41.json';c=read(core)
 assert c['status']=='PASS_CPU_TESTS' and c['returncode']==0 and c['passed']==479 and c['included_subtests']==7
 for p,h in c['source_pins'].items():assert sha(r/p)==h,p
 controller=r/'data/posttrain/qualifications/sft-target-guard-20261209-v41/controller_status.json';d=read(controller)
 assert d['status']=='PASS_CURRENT_SFT_TARGET_GUARD_CPU_WITH_REUSED_RL_OWN_DEPENDENCIES_NOT_TRAINING_RELEASE' and d['returncode']==0
 assert len(d['stages'])==2 and all(v['returncode']==0 and v['lingering_owned_descendants']==[] for v in d['stages'].values())
 for v in d['stages'].values():assert sha(v['log'])==v['log_sha256']
 assert d['source_pins']==c['source_pins'] and d['core_qualification_sha256']==sha(core)
 metrics=r/'report/metrics/posttrain_parallel_integration_20261209_v41.json';m=read(metrics)
 assert m['status']==d['status'] and m['controller']['sha256']==sha(controller) and m['core_cpu_suite']['sha256']==sha(core)
 assert sha(m['producer']['path'])==m['producer']['sha256']
 cc=read(m['fresh_trainer_method_cpu_canary']['controller_path']);assert cc['returncode']==0 and cc['actual_child_returncode']==0 and not cc['lingering_owned_descendants']
 for p,h in cc['source_pins'].items():assert sha(r/p)==h,p
 assert sha(cc['receipt'])==cc['receipt_sha256']==m['fresh_trainer_method_cpu_canary']['receipt_sha256']
 assert sha(cc['log'])==cc['log_sha256']
 for ref in d['native_current_reports']:
  n=read(r/ref['path']);assert sha(r/ref['path'])==ref['sha256'] and n['source_pins']==c['source_pins'] and n['qualifying_full_suite_sha256']==sha(core)
  assert sha(n['qualification_report_origin'])==n['actual_report_sha256']
 assert len(d['reused_rl_measurements'])==5
 for ref in d['reused_rl_measurements']:
  v=read(r/ref['path']);assert sha(r/ref['path'])==ref['sha256'] and v['checked_at']==ref['original_checked_at']
  for p,h in v['source_pins'].items():assert sha(r/p)==h,p
 for name,path in [('posttrain_cpu_qualification_20261209_v41.json',core),('posttrain_sft_target_guard_execution_20261209_v41.json',controller)]:assert sha(r/'report/metrics'/name)==sha(path)
 review=r/'data/health/assistant-half-day-pretrain-review-20261209T1246.json';rv=read(review);interpretation=r/'data/health/half-day-independent-interpretation-20261209T1246.json';iv=read(interpretation)
 assert rv['training_metrics']['step']==192520 and iv['review_sha256']==sha(review)=='3ac41d34ba817c1e65523f9d2804d8f0f675fdb81998e3e61931ea497b682b79'
 note=Path('/opt/yuformer-build/halfday-observation-20261209T1246.txt');assert note.read_text().strip()==iv['observation'] and rv['reviewed_at']in iv['observation']
 state.update(actual_review_sha256=sha(review),independent_interpretation_sha256=sha(interpretation));publish()
 baseline=r/'data/repository_maintenance/20261123-protected-before-cleanup.json';assert sha(baseline)=='ebb30981b3e7fea7f3914559c71dd1fd88f351dfba0a4fcaffd176685e9024d5'
 check=r/'data/repository_maintenance/halfday-target-guard-20261209T1246-v1-protected-check.json';assert not check.exists()
 run('PROTECTED391',['/opt/yuformer-torchtitan/bin/python','/opt/yuformer-build/check_protected_391.py','--out',str(check)],timeout=600)
 state['protected_check_sha256']=sha(check)
 changed=set()
 for cmd in [['git','diff','HEAD','--name-only','-z'],['git','ls-files','--others','--exclude-standard','-z']]:changed.update(x for x in subprocess.check_output(cmd).decode().split('\0') if x)
 state['reviewed_changed_paths']=sorted(changed);publish()
 command=['/opt/yuformer-torchtitan/bin/python','tools/maintain_pretrain_repository.py','--publish','--gh','/opt/yuformer-build/github-cli-2.105.0/gh','--plot-python','/usr/bin/python','--observation-note',str(note)]
 for p in sorted(changed):command.extend(['--include-path',p])
 run('STAGED_AUDIT_COMMIT_PUSH_VERIFY',command,timeout=1800)
 canonical_path=r/'data/health/repository-publication-20261123.json';canonical=read(canonical_path)
 head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip();assert canonical['remote_verified_commit']==head
 assert any(row['review']=='report/PRETRAIN_HALF_DAY_REVIEW_20261209T1246.md'and row['commit']==head for row in canonical['published_reviews'])
 canonical.update(main_sha=head,remote_main_sha=head,latest_posttrain_commit=head);canonical_path.write_text(json.dumps(canonical,sort_keys=True,ensure_ascii=False,indent=2)+'\n')
 state.update(status='REMOTE_V41_TARGET_GUARD_AND_ACTUAL_12H_REVIEW_VERIFIED',returncode=0,remote_verified_commit=head,protected_inputs=391,current_core_tests=479,retained_report_tool_controls=32,production_sft_started=False,production_rl_started=False)
 publish();print(json.dumps({k:state[k]for k in ['status','returncode','remote_verified_commit','protected_inputs','current_core_tests','retained_report_tool_controls']}))
except BaseException as e:
 state.update(status='FAIL_HALF_DAY_PUBLICATION_PRESERVE_ACTUAL_LOGS_NO_BLIND_RETRY',error=str(e),error_type=type(e).__name__);publish();raise

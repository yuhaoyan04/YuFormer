import hashlib,json,os,resource,subprocess
from pathlib import Path
from datetime import datetime,timezone
R=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');B=Path('/opt/yuformer-build');M=R/'report/metrics';SN=R/'ops/posttrain_snapshots/20261210_recovery_dispatch_v50'
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));os.setpriority(os.PRIO_PROCESS,0,15)
def sha(p):
 p=Path(p);assert p.is_file() and not p.is_symlink() and p.stat().st_size<=1<<20,p;return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):sha(p);return json.loads(Path(p).read_text())
def ref(p):return {'path':str(p.relative_to(R)),'sha256':sha(p),'bytes':p.stat().st_size}
def write(p,d):
 assert not p.exists() or read(p)==d,p;p.write_text(json.dumps(d,indent=2,sort_keys=True,ensure_ascii=False)+'\n');return ref(p)
def checkpins(pins):
 for f,h in pins.items():assert sha(Path(f) if Path(f).is_absolute() else R/f)==h,f
def evidence(name,origin,outer,require_pass=False):
 d=read(origin)
 if require_pass:assert d['controller_returncode']==d['child_returncode']==0 and d['pins_stable'] and d['no_descendants'] and not d['timed_out'] and not d['RSS_cap_exceeded'];checkpins({p:v['sha256'] for p,v in d['source_pins_after'].items()})
 s={k:v for k,v in d.items() if k not in ('source_pins_before','source_pins_after')}
 s.update(actual_tool_outer_returncode=outer,original_receipt_path=str(origin),original_receipt_sha256=sha(origin),source_pins_before_count=len(d.get('source_pins_before',{})),source_pins_after_count=len(d.get('source_pins_after',{})))
 return write(M/f'{name}_20261210_v50.json',s)
refs={}
for name,attempt in [('native','main-v50-native-a2'),('driver','main-v50-driver-a1'),('durable','main-v50-durable-a1'),('zero_infra','main-v50-zero-infra-a1'),('prefill','main-v50-prefill-a1')]:
 refs[name+'_execution']=evidence(name+'_execution',B/attempt/'status.json',0,True)
 if name!='driver':
  filename={'native':'native_qualification.json','durable':'qualification.json','zero_infra':'qualification.json','prefill':'benchmark_status.json'}[name];p=B/attempt/'artifacts'/filename;d=read(p);assert (str(d['status']).startswith('PASS') if name!='prefill' else d['status']=='MEASURED_CPU_GROUP_PREFILL_REUSE_NOT_GPU_OR_RUNTIME_RELEASE' and len(d['cases'])==5 and all(c['seeded_response_tokens_equal'] and c['max_behavior_logprob_delta']<1e-5 and c['max_prefill_or_decode_logit_delta']<1e-5 for c in d['cases'])),(name,d['status']);checkpins(d.get('source_pins',{}));refs[name+'_receipt']=write(M/f'{name}_receipt_20261210_v50.json',d)
native=read(R/refs['native_receipt']['path']);assert native['actual_sigkills']==4 and native['durable_optimizer_updates_per_case']==8 and native['final_policy_version']==9
durable=read(R/refs['durable_receipt']['path']);assert durable['actual_sigkills']==4 and durable['durable_optimizer_updates_per_case']==8
zero=read(R/refs['zero_infra_receipt']['path']);assert zero['actual_sigkills']==2 and zero['durable_optimizer_updates_per_positive_case']==4 and zero['actual_zero_variance_groups_after_bootstrap']==11
assert read(R/refs['driver_execution']['path'])['passed']==21
refs['native_previous_outer_unknown']=evidence('native_previous_outer_unknown',B/'main-v50-native-a1/status.json','UNKNOWN_TOOL_RESULT_UNAVAILABLE_AFTER_COMPACTION')
for stem in ('posttrain_cpu_qualification','sft_native_distributed_current','native_rl_actor_current'):refs[stem]=ref(M/f'{stem}_20261210_v50.json')
core=read(R/refs['posttrain_cpu_qualification']['path']);assert (core['passed'],core['included_subtests'],core['actual_tool_outer_returncode'],core['returncode'],core['source_pin_count'])==(585,14,0,0,292);checkpins(core['source_pins'])
lineage=[]
for name,rel,outer in [('sft_virgin_adam_reproduction','sft-virgin-optimizer-probe-a2',0),('rl_nan_moment_reproduction','rl-nonfinite-moment-probe-a1',0),('zero_fixture_v4_failure','zero-dispatch-v4-target-a1',1),('zero_fixture_v5_failure','zero-dispatch-v5-target-a1',1),('zero_fixture_v6_pass','zero-dispatch-v6-target-a1',0),*[(f'composed_a{i}',f'posttrain-v50-composed-target-a{i}',0 if i==5 else 1) for i in range(1,6)],('main_first_full_failure','main-postintegration-v50-full-a1',1),('sft_context_v8_target_pass','main-v50-sft-context-v8-target-a1',0)]:
 lineage.append(evidence(name,B/rel/'status.json',outer))
refs['failure_lineage']=write(M/'recovery_dispatch_failure_lineage_20261210_v50.json',{'scope':'Actual tiny CPU probes and qualification attempts; reproduction exit0 proves a bug, not a training release. Failed fixture/production attempts are immutable historical evidence. Final current Main is separate585/14.','attempts':lineage,'native_first_outer':'UNKNOWN; independent native-a2 obtained actual outer0, not retroactive repair.'})
SN.mkdir(exist_ok=False);snaps=[]
for p in [B/'posttrain_v50_qualified_production.patch',B/'posttrain_v50_main_apply_receipt.json',B/'sft_lr_restore_context_v8/candidate.patch',B/'sft_lr_restore_context_v8/manifest.json',B/'run_reviewed_cpu_target_v2.py',B/'run_reviewed_stdlib_target_v3.py',B/'xlam_call_completion_recovery_v7/recovery_worker.py',B/'xlam_call_completion_seek_audit_v3/seek_audit_worker.py',B/'xlam_call_completion_type_alias_profile_v1/type_alias_profile.py']:
 h=sha(p);q=SN/(p.parent.name+'__'+p.name);q.write_bytes(p.read_bytes());assert sha(q)==h;snaps.append({**ref(q),'origin':str(p)})
# Canonical final production diff includes untracked source, without staging Main.
sources=sorted(set(subprocess.check_output(['git','diff','HEAD','--name-only','--','rl','sft'],cwd=R,text=True).splitlines())|set(subprocess.check_output(['git','ls-files','--others','--exclude-standard','--','rl','sft'],cwd=R,text=True).splitlines()))
assert len(sources)==20 and all(f.endswith('.py') for f in sources),sources
patch=[]
for f in sources:
 q=R/f;tracked=subprocess.run(['git','ls-files','--error-unmatch','--',f],cwd=R,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
 cmd=['git','diff','--binary','HEAD','--',f] if tracked else ['git','diff','--no-index','--binary','--','/dev/null',f]
 p=subprocess.run(cmd,cwd=R,capture_output=True);assert p.returncode in ([0] if tracked else [1]);patch.append(p.stdout)
q=SN/'current_main_final20_sources.patch';q.write_bytes(b''.join(patch));snaps.append(ref(q));refs['final_source_derivation']=write(M/'final_source_derivation_20261210_v50.json',{'parent':'97b4719dc7759b28c565a0fe5ac840cac3c87762','files':{f:sha(R/f) for f in sources},'count':20,'final_patch':ref(q),'source_closure':'Full Main585/14 includes initial18-file integration plus V8delta, including two pre-existing tests; PT sources untouched.'})
result={'bundle_type':'component_status_snapshot','checked_at':datetime.now(timezone.utc).isoformat(),'historical_parent':'97b4719dc7759b28c565a0fe5ac840cac3c87762','new_PT_observation_by_posttrain_publisher':False,'already_completed_PT_review':{'path':'data/health/assistant-half-day-pretrain-review-20261210T0046.json','sha256':'6e7eb466a26288b7ace38ffae10b1705eac227cfd954ffe6a7594fe46775a94a','scope':'Actual due operation executed separately; existing three report documents preserved; no exporter/published_reviews replay.'},'production_sft_started':False,'production_rl_started':False,'core_cpu_suite':{**refs['posttrain_cpu_qualification'],'outer_actual_returncode':0,'passed':585,'included_subtests':14,'source_pin_count':292},'component_evidence':refs,'source_snapshots':snaps,'producer':{'path':str(Path(__file__)),'sha256':sha(Path(__file__))},'scope':'Fresh current Main CPU mechanisms and separately rerun controls. No production Trainer constructor/FSDP/NCCL/full-size asynchronous DCP/online weights/GPU/capability release. Synthetic CPU recovery does not qualify new production journal V3 complete transaction.','data_release':{'V5_unchanged':True,'xlam_typed_review_rows':60000,'xlam_original_classifier_exit':1,'xlam_original_error_cause':'UNKNOWN','xlam_recovery':'BOUND_EXISTING_PROJECTION_NOT_FULL_EQUAL','xlam_seek_rows':18,'xlam_alias_subset_rows':8,'training_release':False},'remaining_blockers':['full selected-data release/content/contamination/use-rights and recipe','dedicated production RL builder/actual Trainer constructor','DCP-complete marker and exactly-once journal commit/structured worker ACK/cursor activation','full-size sharded model install/transport and asynchronous recovery','eight-rank numerical/HBM/throughput/restart qualification after PT/context/capability/resource handoff','held-out capability evaluation']}
print(write(M/'posttrain_parallel_integration_20261210_v50.json',result))

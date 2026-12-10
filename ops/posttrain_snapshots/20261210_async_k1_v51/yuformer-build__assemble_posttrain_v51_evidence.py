import hashlib,importlib.util,json,os,resource
from pathlib import Path
from datetime import datetime,timezone
R=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');B=Path('/opt/yuformer-build');M=R/'report/metrics';SN=R/'ops/posttrain_snapshots/20261210_async_k1_v51'
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));os.setpriority(os.PRIO_PROCESS,0,15)
def sha(p):assert p.is_file() and not p.is_symlink() and p.stat().st_size<=1<<20,p;return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):sha(p);return json.loads(p.read_text())
def ref(p):return {'path':str(p.relative_to(R)),'sha256':sha(p),'bytes':p.stat().st_size}
def write(p,d):assert not p.exists(),p;p.write_text(json.dumps(d,sort_keys=True,ensure_ascii=False,indent=2)+'\n');return ref(p)
def pins(items):
 for f,h in items.items():assert sha(Path(f) if Path(f).is_absolute() else R/f)==h,f
sp=importlib.util.spec_from_file_location('guard',R/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g);a=g.headroom(read(R/'sft/configs/posttrain_cpu_pipeline_v2.json'));assert a['admitted'] and a['raw_headroom_bytes']>=17<<30 and a['effective_headroom_bytes']>=32<<30
def evidence(name,path,outer,qualified=False):
 d=read(path)
 if qualified:
  assert d['controller_returncode']==d['child_returncode']==outer==0 and d['pins_stable'] and d['no_descendants'] and not d['timed_out'] and not d['RSS_cap_exceeded']
  pins({p:v['sha256'] for p,v in d['source_pins_after'].items()});assert sha(path.parent/'worker.log')==d['log_sha256']
 result={k:v for k,v in d.items() if k not in ('source_pins_before','source_pins_after')};result.update(actual_tool_outer_returncode=outer,original_receipt_path=str(path),original_receipt_sha256=sha(path),source_pins_before_count=len(d.get('source_pins_before',{})),source_pins_after_count=len(d.get('source_pins_after',{})))
 return write(M/f'{name}_20261210_v51.json',result)
refs={}
for key in ['native','driver','durable','zero-infra','prefill']:
 p=B/f'main-v51-{key}-a1';name=key.replace('-','_');refs[name+'_execution']=evidence(name+'_execution',p/'status.json',0,True)
 if key!='driver':
  filename={'native':'native_qualification.json','durable':'qualification.json','zero-infra':'qualification.json','prefill':'benchmark_status.json'}[key];d=read(p/'artifacts'/filename)
  if key=='prefill':assert d['status']=='MEASURED_CPU_GROUP_PREFILL_REUSE_NOT_GPU_OR_RUNTIME_RELEASE' and len(d['cases'])==5 and all(c['seeded_response_tokens_equal'] and c['max_behavior_logprob_delta']<1e-5 and c['max_prefill_or_decode_logit_delta']<1e-5 for c in d['cases'])
  else:assert d['status'].startswith('PASS')
  pins(d.get('source_pins',{}));refs[name+'_receipt']=write(M/f'{name}_receipt_20261210_v51.json',d)
assert read(R/refs['driver_execution']['path'])['passed']==21
n=read(R/refs['native_receipt']['path']);assert n['actual_sigkills']==4 and n['durable_optimizer_updates_per_case']==8 and n['final_policy_version']==9
d=read(R/refs['durable_receipt']['path']);assert d['actual_sigkills']==4 and d['durable_optimizer_updates_per_case']==8
z=read(R/refs['zero_infra_receipt']['path']);assert z['actual_sigkills']==2 and z['durable_optimizer_updates_per_positive_case']==4 and z['actual_zero_variance_groups_after_bootstrap']==11
for name in ['posttrain_cpu_qualification','sft_native_distributed_current','native_rl_actor_current']:refs[name]=ref(M/f'{name}_20261210_v51.json')
core=read(R/refs['posttrain_cpu_qualification']['path']);assert core['passed']==595 and core['included_subtests']==14 and core['actual_tool_outer_returncode']==0;assert refs['posttrain_cpu_qualification']['sha256']=='fd74cb45a6c1a00d3fe235e5611458f665f46e33dccd5daf2ec7aaa75876d193';pins(core['source_pins'])
lineage=[]
attempts=[('stage_hook_reproduction','sft-async-stage-reproduction-a1',0),('sft_v3_fixture_failure','sft-async-v3-target-a1',1),('sft_v4_target','sft-async-v4-target-a1',0),('pinned_cpu_original_failure','sft-async-pinned-cpu-a1',1),('pinned_cpu_accelerator_blocked','sft-async-pinned-cpu-a2',1),('rl_v3_3_failure','rl-dcp-v3_3-target-a1',1),('rl_v3_5_failure','rl-dcp-v3_5-target-a1',1),('rl_v6_failure','rl-dcp-v6-target-a1',1),('rl_v7_fixture_failure','rl-dcp-v7-target-a1',1),('composed10_target','posttrain-v51-composed-target-a1',0),('isolated593_failure','posttrain-v51-isolated-full-a1',1),('isolated595_pass','posttrain-v51-isolated-full-a2',0)]
for name,directory,outer in attempts:lineage.append(evidence(name,B/directory/'status.json',outer))
refs['failure_lineage']=write(M/'async_k1_failure_lineage_20261210_v51.json',{'attempts':lineage,'scope':'Actual CPU mechanisms/failures, not GPU or complete production training. New RL bridge fault cases use controlled injected exceptions and fresh objects, not SIGKILL/power loss; five native controls have their separately stated actual SIGKILL scope.','pinned_original_failure_cause':'UNKNOWN','pinned_second_failure':'DefaultStager AssertionError: non-blocking copy requires available accelerator, CUDA hidden.','root_preflight_rejections':[{'kind':'typed_SHA_mismatch','child_started':False,'scope':'Mistyped plan SHA refused before the second pinned attempt; corrected distinct execution retained.'},{'kind':'nonproduction_reference_path','source_mutated':False,'scope':'Candidate patch included a copied PT reference; root derivation excluded it by explicit six-production-file scope.'}]})
for key,path in [('main_apply','posttrain_v51_main_apply_receipt.json')]:refs[key]=write(M/f'{key}_20261210_v51.json',read(B/path))
draft=B/'xlam_missing_parameter_single_row_v2/publication_draft/xlam_missing_parameter_single_row_v2.json';assert sha(draft)=='dc04b709ee18e5c2538829ad71ad33b96bf56d5581b587cecdd4ed0c9767b13d';refs['xlam_missing_parameter']=write(M/'xlam_missing_parameter_20261210_v51.json',read(draft))
for stem in ['v5_exact_candidate_inventory','v5_candidate_pack_metrics','v5_release_execution_plan_candidate']:
 p=B/f'v5_release_readiness_20261210/{stem}_20261210.json';refs[stem]=write(M/f'{stem}_20261210_v51.json',read(p))
SN.mkdir(exist_ok=False);snaps=[]
for p in [B/'posttrain_v51_qualified_production.patch',B/'posttrain_v51_main_apply_receipt.json',B/'rl_dcp_recovery_v7_root/delta.patch',B/'rl_dcp_owner_marker_v8_root/delta.patch',B/'rl_intent_protocol_fixture_v9_root/delta.patch',B/'sft_async_exception_chain_v5_root/delta.patch',B/'run_reviewed_stdlib_target_v4.py',B/'xlam_missing_row_root_worker_v1.py',B/'xlam_missing_parameter_single_row_v2/single_row_audit.py',B/'w51_framework_experience_draft_v2/REPORT.md',B/'POSTTRAIN_ASYNC_INDUSTRY_COMPARISON_20261210.md']:
 q=SN/(p.parent.name+'__'+p.name);h=sha(p);q.write_bytes(p.read_bytes());assert sha(q)==h;snaps.append({**ref(q),'origin':str(p)})
result={'bundle_type':'component_status_snapshot','checked_at':datetime.now(timezone.utc).isoformat(),'historical_parent':'dadb7a493eeb1ad7bf58b7e876de8bc2a6dd6db1','new_PT_observation':False,'production_sft_started':False,'production_rl_started':False,'scope':'Current Main complete standard CPU suite, ten targeted composed tests and five independent freshly rerun CPU controls; not data release, complete production Trainer/policy-gradient+native-DCP loop, full-size transport/FSDP/NCCL/CUDA pinned/8GPU or capability qualification.','core_cpu_suite':{**refs['posttrain_cpu_qualification'],'outer_actual_returncode':0,'passed':595,'included_subtests':14,'source_pin_count':len(core['source_pins'])},'component_evidence':refs,'source_snapshots':snaps,'producer':{'path':str(Path(__file__)),'sha256':sha(Path(__file__))},'data_release':{'V5_unchanged':True,'six_natural_candidate_packs_present':True,'candidate_pack_training_release':False,'actual_new_binary_hash_scan':False,'new_xlam_read_scope':'One3086B pread only; optional/default markers observed, semantics still review; no source/index rescans.','training_release':False},'remaining_blockers':['actual V5 roster/36 scope-bound SFT gate evidence and separate RL release','production prompt source and typed launcher/full Trainer construction','actual policy-gradient train_step coupled to DCP/journal/worker lifecycle','full-size sharded worker install plus measured per-update checkpoint manifest I/O','real CUDA pinned PROCESS completion and 8GPU numeric/HBM/throughput/recovery after complete PT/context/resource handoff','held-out capability evaluation']}
print(write(M/'posttrain_parallel_integration_20261210_v51.json',result))

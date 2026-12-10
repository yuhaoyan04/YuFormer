import argparse,hashlib,importlib.util,json,os,resource
from pathlib import Path
from datetime import datetime,timezone
R=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');B=Path('/opt/yuformer-build');M=R/'report/metrics'
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));os.setpriority(os.PRIO_PROCESS,0,15)
def sha(p):assert p.is_file() and not p.is_symlink() and p.stat().st_size<=1<<20,p;return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):sha(p);return json.loads(p.read_text())
def write(p,d):assert not p.exists(),p;p.write_text(json.dumps(d,sort_keys=True,ensure_ascii=False,indent=2)+'\n');return {'path':str(p.relative_to(R)),'sha256':sha(p),'bytes':p.stat().st_size}
sp=importlib.util.spec_from_file_location('guard',R/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g);a=g.headroom(read(R/'sft/configs/posttrain_cpu_pipeline_v2.json'));assert a['admitted'] and a['raw_headroom_bytes']>=17<<30 and a['effective_headroom_bytes']>=32<<30
p=argparse.ArgumentParser();p.add_argument('--status-sha256',required=True);p.add_argument('--actual-exec-session',type=int,required=True);p.add_argument('--actual-tool-outer-returncode',type=int,required=True);args=p.parse_args();assert args.actual_tool_outer_returncode==0
status_path=B/'main-postintegration-v51-full-a1/status.json';assert sha(status_path)==args.status_sha256;s=read(status_path)
assert s['passed']==595 and s['included_subtests']==14 and s['controller_returncode']==s['child_returncode']==0 and s['pins_stable'] and s['no_descendants']
pins={p:v['sha256'] for p,v in s['source_pins_after'].items()}
for p,h in pins.items():assert sha(Path(p))==h,p
log=Path(status_path.parent/'worker.log').read_text();assert '595 passed' in log and '14 subtests passed' in log
import re
match=re.findall(r'595 passed.*? in ([0-9.]+)s',log);assert len(match)==1
checked=datetime.now(timezone.utc).isoformat()
core={'status':'PASS_CURRENT_MAIN_COMPLETE_CPU_SUITE_NOT_GPU_RELEASE','checked_at':checked,'passed':595,'included_subtests':14,'duration_seconds':float(match[0]),'returncode':0,'actual_exec_session_id':args.actual_exec_session,'actual_tool_outer_returncode':0,'full_status_path':str(status_path),'full_status_sha256':sha(status_path),'log_sha256':s['log_sha256'],'source_pin_count':len(pins),'source_pins':pins,'maximum_observed_parent_descendant_rss_bytes':s['sampled_parent_descendant_RSS_max_bytes'],'owned_descendant_sample_count':s['rss_samples'],'resource_scope':'Parent plus recursively sampled owned descendants; discrete samples, not continuous kernel peak.','scope':'Fresh Main complete standard SFT/RL CPU suite after exact13-source application: SFT async Future fences/finalize and real CPU ASYNC DCP, opt-in schema4 synchronous K1 native DCP/journal/tiny installer persistence. Actual Trainer state methods and synthetic gradients do not qualify production RL train_step, complete Trainer constructor, FSDP/NCCL, full-size transport or GPU.','broader_rl_controls':'Five distinct fresh controls are separate evidence and are not presumed complete by this full-suite result.','separate_hardware_scope':'sft/qualification/test_async_pinned_hardware.py is separate from standard CPU suite. Its real CPU attempt failed because non-blocking copy requires an available accelerator; CUDA/PROCESS qualification remains OPEN, not skipped PASS.'}
core_ref=write(M/'posttrain_cpu_qualification_20261210_v51.json',core);refs={'core':core_ref}
for stem in ['sft_native_distributed_current','native_rl_actor_current']:
 old=read(M/f'{stem}_20261210_v50.json');origin=Path(old['raw_artifact_origin'].replace('main-postintegration-v50-full-a2','main-postintegration-v51-full-a1'));d=read(origin)
 d.update(checked_at=checked,raw_artifact_origin=str(origin),raw_artifact_sha256=sha(origin),raw_artifact_identity_preserved=True,qualifying_full_suite_sha256=core_ref['sha256'],postintegration_source_pins=pins,collection_scope='Collected from the same actual Main V51 full pytest process; no separate repeated run, production constructor/GPU/capability qualification.')
 refs[stem]=write(M/f'{stem}_20261210_v51.json',d)
print(json.dumps(refs,sort_keys=True))

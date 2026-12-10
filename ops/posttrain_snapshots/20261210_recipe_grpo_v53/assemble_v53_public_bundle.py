#!/usr/bin/env python3
"""Fail-closed V53 bundle assembler. Prepared only; not run."""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, resource, stat, subprocess
from pathlib import Path

ROOT=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer')
BUILD=Path('/opt/yuformer-build')
METRICS=ROOT/'report/metrics'
PARENT='862a816'
EXPECTED_STATUS_SHA={
 'full':'07964181d2c10a217cf7d7d5a7ef206611303f3006bdcc05123302281216e5ae',
 'native':'f4344979d3345b628312e6b84562dde1fed3b7b57c311b87ea2fcb927f5777ed',
 'driver':'77e4de5f694aa18b454eda7081370713514eddcb5bb0e089e99406e200ada6ca',
 'durable':'d4c8372b6cefaec6551c37adbc7a31473f5205b28f89e946862781d1c4cc4d76',
 'zero_infra':'335159eb09791ac6ce926944019b3f9162a2bc3f6ac59b4564ef83c73881be51',
 'prefill':'5a9424092efbc0104283d9b96c1028549e0514afa2c6b79f3e2d28fc1dfae8c2',
}
EXPECTED_SESSION={'full':47592,'native':20199,'driver':77875,'durable':86462,'zero_infra':73049,'prefill':29203}
LIMIT_JSON=1<<20
LIMIT_LOG=2<<20
STAGES={
 'full':(BUILD/'main-postintegration-v53-full-a1-plan.json',[]),
 'native':(BUILD/'main-v53-native-a1-plan.json',['native_qualification.json','qualification.json']),
 'driver':(BUILD/'main-v53-driver-a1-plan.json',[]),
 'durable':(BUILD/'main-v53-durable-a1-plan.json',['qualification.json']),
 'zero_infra':(BUILD/'main-v53-zero-infra-a1-plan.json',['qualification.json']),
 'prefill':(BUILD/'main-v53-prefill-a1-plan.json',['benchmark_status.json']),
}
V52={
 'report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md':'8362eb2ff2514f2abe4c487627a18580d8356510794d0b404e72b33401d704b3',
 'report/metrics/posttrain_data_identity_20261210_v52.json':'f4bd40060e06650800c13b1e7f1e6190ee33e80651bb904d99b6707fc8ef7a3f',
 'report/metrics/posttrain_data_identity_lineage_20261210_v52.json':'f27a4e6f6cb21b5adb3bc6582d4c9a193f2f823637462bb4a1e1da68ee6f428d',
}

def need(ok,msg):
 if not ok: raise RuntimeError(msg)
def ident(s): return (s.st_dev,s.st_ino,s.st_size,s.st_mode,s.st_nlink,s.st_mtime_ns,s.st_ctime_ns)
def read_bytes(p,cap):
 p=Path(p); need(not p.is_symlink(),f'symlink refused: {p}')
 fd=os.open(p,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0))
 try:
  a=os.fstat(fd); need(stat.S_ISREG(a.st_mode) and a.st_size<=cap,f'file type/size refused: {p}')
  chunks=[]; total=0
  while True:
   b=os.read(fd,min(1<<20,cap+1-total))
   if not b: break
   chunks.append(b); total+=len(b)
   need(total<=cap,f'read cap exceeded: {p}')
  z=os.fstat(fd); data=b''.join(chunks)
  need(ident(a)==ident(z) and total==a.st_size,f'file changed during read: {p}')
  return data
 finally: os.close(fd)
def jread(p,cap=LIMIT_JSON):
 raw=read_bytes(Path(p),cap)
 def unique(pairs):
  out={}
  for k,v in pairs:
   if k in out: raise ValueError(f'duplicate JSON key: {k}')
   out[k]=v
  return out
 def finite_float(value):
  number=float(value)
  if not math.isfinite(number): raise ValueError('nonfinite JSON number')
  return number
 def bad_constant(value): raise ValueError(f'nonfinite JSON token: {value}')
 try: x=json.loads(raw.decode('utf-8'),object_pairs_hook=unique,parse_float=finite_float,parse_constant=bad_constant)
 except (UnicodeDecodeError,json.JSONDecodeError) as e: raise RuntimeError(f'invalid JSON: {p}') from e
 need(isinstance(x,dict),f'expected JSON object: {p}')
 return x,hashlib.sha256(raw).hexdigest(),len(raw)
def sha_stream(p,cap=64<<20):
 p=Path(p); need(p.is_absolute() and not p.is_symlink(),f'nonabsolute/symlink pin refused: {p}')
 fd=os.open(p,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0)); h=hashlib.sha256(); n=0
 try:
  a=os.fstat(fd); need(stat.S_ISREG(a.st_mode) and a.st_size<=cap,f'pin size/type refused: {p}')
  while True:
   b=os.read(fd,1<<20)
   if not b: break
   n+=len(b); need(n<=cap,f'pin hash cap exceeded: {p}'); h.update(b)
  z=os.fstat(fd); need(ident(a)==ident(z) and n==a.st_size,f'pin changed during hash: {p}')
  return h.hexdigest(),n,list(ident(z))
 finally: os.close(fd)
def pinned_sha(p):
 global PIN_BYTES
 digest,n,_=sha_stream(p)
 PIN_BYTES+=n
 need(PIN_BYTES<=1<<30,'aggregate pinned-read budget exceeded 1 GiB')
 return digest
def hash_value(v,path):
 h=v.get('sha256') if isinstance(v,dict) else v
 need(isinstance(h,str) and re.fullmatch(r'[0-9a-f]{64}',h),f'bad source pin: {path}')
 return h

def verify_sources(before,after,plan_pins):
 global PIN_BYTES
 need(isinstance(before,dict) and before==after,'before/after source pins differ')
 out={str(p):hash_value(v,str(p)) for p,v in after.items()}
 for p,h in plan_pins.items(): need(out.get(p)==h,f'plan source not represented by status pin: {p}')
 for p,h in out.items():
  actual,n,st=sha_stream(p); PIN_BYTES+=n
  need(PIN_BYTES<=1<<30,'aggregate source-pinning reads exceeded 1 GiB')
  need(actual==h,f'current source SHA differs: {p}')
  if isinstance(after[p],dict) and isinstance(after[p].get('stat'),list):
   need(st==after[p]['stat'],f'current source stat differs: {p}')
 return out

def stage(name,outer):
 plan_path,artifacts=STAGES[name]; plan,plan_sha,_=jread(plan_path)
 attempt_name='main-postintegration-v53-full-a1' if name=='full' else 'main-v53-'+name.replace('_','-')+'-a1'
 expected=BUILD/attempt_name
 attempt=Path(plan.get('attempt_directory',''))
 need(attempt==expected,f'unexpected {name} attempt dir: {attempt}')
 sp=attempt/'status.json'; s,status_sha,status_bytes=jread(sp)
 need(status_sha==EXPECTED_STATUS_SHA[name],f'{name} status is not the root-reported V53 attempt')
 need(s.get('plan_sha256')==plan_sha,f'{name} plan SHA mismatch')
 need(s.get('command')==plan.get('command') and s.get('cwd')==plan.get('cwd'),f'{name} command/cwd mismatch')
 need(s.get('status')=='PASS_CURRENT_SOURCE_CPU_TARGET_NOT_PRODUCTION_RELEASE',f'{name} is not terminal current-source CPU PASS')
 need(s.get('controller_returncode')==s.get('child_returncode')==0,f'{name} child/controller failed')
 need(outer.get('status_path')==str(sp) and outer.get('status_sha256')==status_sha,f'{name} outer receipt does not bind this exact terminal status')
 need(outer.get('returncode')==0 and type(outer.get('session_id')) is int and outer['session_id']==EXPECTED_SESSION[name],f'{name} lacks the expected successful outer session receipt')
 need(s.get('pins_stable') is True and s.get('no_descendants') is True,f'{name} pins/cleanup not verified')
 need(not s.get('timed_out') and not s.get('RSS_cap_exceeded') and not s.get('gpu_allowed') and not s.get('corpus_reads_allowed'),f'{name} violated scope/resource gate')
 pins=verify_sources(s.get('source_pins_before'),s.get('source_pins_after'),plan.get('source_pins',{}))
 lp=attempt/'worker.log'; log=read_bytes(lp,LIMIT_LOG); logsha=hashlib.sha256(log).hexdigest()
 need(logsha==s.get('log_sha256'),f'{name} log SHA mismatch')
 result={'status':s,'status_path':str(sp),'status_sha256':status_sha,'status_bytes':status_bytes,'log_path':str(lp),'log_sha256':logsha,'plan_path':str(plan_path),'plan_sha256':plan_sha,'source_pins':pins,'outer':outer,'artifacts':{}}
 if name=='full':
  m=re.findall(rb'(\d+) passed, .*?(\d+) subtests passed in ([0-9.]+)s',log)
  need(s.get('passed')>=plan.get('minimum_passed') and s.get('included_subtests')==14 and len(m)==1,'full count/subtest summary invalid')
  a,b,c=m[0]; need(int(a)==s['passed'] and int(b)==14,'full log/status count mismatch')
  result.update(passed=int(a),subtests=int(b),duration_seconds=float(c.decode()),log_bytes=len(log))
 elif name=='driver': need(s.get('passed')==21,'driver did not pass 21 tests')
 for fn in artifacts:
  p=attempt/'artifacts'/fn; d,h,n=jread(p)
  for src,expect in d.get('source_pins',{}).items():
   spath=Path(src); need(spath.is_absolute() or '..' not in spath.parts,'unsafe relative source pin'); spath=spath if spath.is_absolute() else ROOT/spath
   need(pinned_sha(spath)==expect,f'{name} receipt source pin mismatch: {src}')
  result['artifacts'][fn]={'value':d,'path':str(p),'sha256':h,'bytes':n}
 return result

def validate_control_semantics(r):
 n=r['native']['artifacts']['native_qualification.json']['value']; ns=r['native']['artifacts']['qualification.json']['value']
 for d,st in [(n,'PASS_NATIVE_KEY_CPU_JOURNALED_ONLINE_RESTART_NOT_GPU_RELEASE'),(ns,'PASS_MULTISTEP_CPU_JOURNALED_ONLINE_RESTART_CONTROLS_NOT_GPU_RELEASE')]:
  need(d.get('status')==st and d.get('actual_sigkills')==4 and d.get('durable_optimizer_updates_per_case')==8 and d.get('final_policy_version')==9,'native control semantic receipt mismatch')
 d=r['durable']['artifacts']['qualification.json']['value']
 need(d.get('status')=='PASS_MULTISTEP_CPU_JOURNALED_ONLINE_RESTART_CONTROLS_NOT_GPU_RELEASE' and d.get('actual_sigkills')==4 and d.get('durable_optimizer_updates_per_case')==8 and d.get('final_policy_version')==9,'durable control receipt mismatch')
 z=r['zero_infra']['artifacts']['qualification.json']['value']
 need(z.get('status')=='PASS_CPU_DIRECTED_ZERO_VARIANCE_RECOVERY_AND_VERIFIER_INFRA_CONTROLS_NOT_GPU_RELEASE' and z.get('actual_sigkills')==2 and z.get('durable_optimizer_updates_per_positive_case')==4 and z.get('actual_zero_variance_groups_after_bootstrap')==11,'zero/infra control receipt mismatch')
 p=r['prefill']['artifacts']['benchmark_status.json']['value']; cs=p.get('cases')
 need(p.get('status')=='MEASURED_CPU_GROUP_PREFILL_REUSE_NOT_GPU_OR_RUNTIME_RELEASE' and isinstance(cs,list) and len(cs)==5 and all(c.get('seeded_response_tokens_equal') and c.get('max_behavior_logprob_delta',1)<1e-5 and c.get('max_prefill_or_decode_logit_delta',1)<1e-5 for c in cs),'prefill measurement receipt mismatch')

def outbytes(x): return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
def create_new(p,b):
 need(not p.exists() and not p.is_symlink(),f'refuse overwrite: {p}')
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o644)
 try:
  v=memoryview(b); n=0
  while n<len(v): n+=os.write(fd,v[n:])
  os.fsync(fd)
 finally: os.close(fd)
 return {'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}

def main():
 resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20)); os.setpriority(os.PRIO_PROCESS,0,15)
 ap=argparse.ArgumentParser(); ap.add_argument('--outer-receipts',required=True); ap.add_argument('--publish',action='store_true'); args=ap.parse_args()
 outer,outer_sha,_=jread(Path(args.outer_receipts)); need(outer.get('schema')=='posttrain-v53-outer-receipts-v1' and outer.get('parent_commit')==PARENT,'wrong outer receipts schema/parent')
 need(set(outer.get('stages',{}))==set(STAGES),'outer receipt must cover full + all five controls')
 need(hashlib.sha256(read_bytes(BUILD/'v53_assembly_git_safe_directory.txt',256)).hexdigest()=='ef94ebf1b4fe4652a51877345c3b9f7d514aa66098945a6e6d2245d2cd2511c3','task-local Git safe.directory config changed'); git_result=subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD'],env={**os.environ,'GIT_CONFIG_GLOBAL':str(BUILD/'v53_assembly_git_safe_directory.txt')},capture_output=True,text=True); need(git_result.returncode==0,'Git parent check failed: '+git_result.stderr[-600:]); head=git_result.stdout.strip(); need(head=='862a8168340d1b8a452e3966b7cc00506db8d65a','Main parent changed')
 global PIN_BYTES; PIN_BYTES=0
 runs={k:stage(k,outer['stages'][k]) for k in STAGES}; validate_control_semantics(runs)
 inc,inc_sha,_=jread(ROOT/'docs/engineering/incidents.json'); need(len(inc.get('recent',[]))==166 and len(inc.get('historical',[]))==44 and inc['recent'][-1].get('id')=='P166','incident baseline changed')
 for rel,expect in V52.items(): need(pinned_sha(ROOT/rel)==expect,f'V52 report/metrics changed: {rel}')
 candidates,can_sha,_=jread(Path(__file__).with_name('incident_candidates.json')); need(candidates.get('schema')=='posttrain-incident-candidates-v53-v1' and candidates.get('first_id')=='P167' and candidates.get('last_id')=='P173','candidate incident range mismatch')
 need(len(candidates.get('candidates',[]))==7,'incident candidate count mismatch')
 for candidate in candidates['candidates']:
  for ref in candidate.get('evidence',[]):
   need(isinstance(ref,dict) and isinstance(ref.get('path'),str) and isinstance(ref.get('sha256'),str),'incident evidence reference malformed')
   need(pinned_sha(ref['path'])==ref['sha256'],f'incident evidence source changed: {ref["path"]}')
 f=runs['full']; s=f['status']; need(len(f['source_pins'])>=390,'unexpectedly small full source closure')
 core={'status':'PASS_CURRENT_MAIN_COMPLETE_CPU_SUITE_NOT_GPU_RELEASE','checked_at':s['completed_at'],'passed':f['passed'],'included_subtests':14,'duration_seconds':f['duration_seconds'],'returncode':0,'actual_tool_outer_returncode':outer['stages']['full']['returncode'],'actual_exec_session_id':outer['stages']['full']['session_id'],'full_status_path':f['status_path'],'full_status_sha256':f['status_sha256'],'log_sha256':f['log_sha256'],'source_pin_count':len(f['source_pins']),'source_pins':f['source_pins'],'maximum_observed_parent_descendant_rss_bytes':s['sampled_parent_descendant_RSS_max_bytes'],'owned_descendant_sample_count':s['rss_samples'],'resource_scope':'Discrete recursively owned parent+descendant samples; not continuous kernel peak.','parent_commit':PARENT,'scope':'Fresh Main SFT/RL standard CPU suite only; no formal data release, production constructor, FSDP/NCCL or GPU qualification.','v52_data_identity_refs':{k:{'path':k,'sha256':v} for k,v in V52.items()},'broader_controls':'Five fresh controls are separate evidence and not added to the full-suite count.'}
 controls={}
 for name in ('native','driver','durable','zero_infra','prefill'):
  a=runs[name]; controls[name]={'status':a['status']['status'],'status_path':a['status_path'],'status_sha256':a['status_sha256'],'log_path':a['log_path'],'log_sha256':a['log_sha256'],'plan_sha256':a['plan_sha256'],'outer_session_id':a['outer']['session_id'],'source_pins':a['source_pins'],'receipts':{fn:{'path':v['path'],'sha256':v['sha256'],'bytes':v['bytes'],'status':v['value'].get('status')} for fn,v in a['artifacts'].items()}}
 component={'schema_version':1,'status':'PASS_CURRENT_CPU_FULL_SUITE_AND_FIVE_FRESH_CONTROLS_NOT_PRODUCTION_RELEASE','checked_at':s['completed_at'],'parent_commit':PARENT,'full_suite':{k:core[k] for k in ('passed','included_subtests','duration_seconds','source_pin_count','full_status_sha256')},'fresh_controls':controls,'data_identity_v52':{k:{'path':k,'sha256':v} for k,v in V52.items()},'data_release':False,'formal_sft_training_release':False,'formal_rl_training_release':False,'production_gpu_started':False,'scope':'CPU framework, recipe and checkpoint controls only; stages retain individual scope and are not combined as model capability.'}
 candidate_payload={'schema':'posttrain-incident-candidates-v53-v1','status':'DRAFT_NOT_APPENDED_TO_SHARED_INCIDENTS','baseline_recent_count':166,'baseline_historical_count':44,'baseline_last_id':'P166','first_id':'P167','last_id':'P173','candidates':candidates['candidates']}
 metrics={METRICS/'posttrain_cpu_qualification_20261210_v53.json':outbytes(core),METRICS/'posttrain_parallel_integration_20261210_v53.json':outbytes(component),METRICS/'posttrain_incident_candidates_20261210_v53.json':outbytes(candidate_payload)}
 # Rendered markdown is intentionally generated only after all terminal receipts pass.
 report=render_report(core,controls)
 outputs={**metrics,ROOT/'report/POSTTRAIN_PREPARATION_STATUS_20261210_v53.md':report.encode(),ROOT/'report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md':render_framework(core).encode()}
 for p in outputs: need(p.parent.is_dir() and not p.parent.is_symlink() and not p.exists() and not p.is_symlink(),f'output path unavailable: {p}')
 if not args.publish:
  print(json.dumps({'status':'VALIDATED_NOT_WRITTEN_USE_--publish_AFTER_ROOT_REVIEW','outer_receipts_sha256':outer_sha,'full_status_sha256':f['status_sha256'],'control_statuses':{k:v['status_sha256'] for k,v in runs.items() if k!='full'},'outputs':[str(p) for p in outputs]},sort_keys=True,indent=2)); return
 refs=[create_new(p,b) for p,b in outputs.items()]
 print(json.dumps({'status':'PUBLISHED','artifacts':refs,'source_pin_bytes_hashed':PIN_BYTES,'outer_receipts_sha256':outer_sha},sort_keys=True,indent=2))

def render_report(c, controls):
 names={'native':'native durability','driver':'driver regression','durable':'durable checkpoint','zero_infra':'zero/infra','prefill':'CPU prefill'}
 rows='\n'.join(f"| {names[k]} | `{controls[k]['status']}` | Separate CPU control; see component metrics for scope and receipt. |" for k in names)
 return f'''# 后训练准备状态：2026-12-10 v53\n\nMain完整标准CPU套件实际 **{c['passed']} passed / {c['included_subtests']} subtests / {c['duration_seconds']:.2f}s**，{c['source_pin_count']}源码与证据pins稳定；outer/controller/child均为0，无自有后代残留。parent+descendant RSS离散采样最大{c['maximum_observed_parent_descendant_rss_bytes']:,}B（{c['owned_descendant_sample_count']}次），非连续峰值。完整证据见[主资格](metrics/posttrain_cpu_qualification_20261210_v53.json)和[五项独立控制](metrics/posttrain_parallel_integration_20261210_v53.json)。\n\n此结果为当前源码CPU回归，不是训练release。\n\n## 独立fresh controls\n\n| 控制 | 终态 | 范围 |\n|---|---|---|\n{rows}\n\n五项控制与全套分开统计，不加到{c['passed']}项中。native/durable的SIGKILL边界只归属于各自回执；bridge的恢复失败注入不是SIGKILL或断电实验。prefill结果是CPU测量，不外推GPU。\n\n## 数据身份与release\n\n沿用[V52 source/roster身份核验](POSTTRAIN_DATA_IDENTITY_20261210_v52.md)及[metrics](metrics/posttrain_data_identity_20261210_v52.json)。该核验没有证明监督答案正确、去污染、teacher质量或许可证使用权；候选pack不视为release。六个SFT scope的typed evidence和独立RL release仍OPEN。\n\n框架tiny V5实际跑了生产`RLActionTrainer.train_step`方法、真实actor/GRPO/Adam与非恒定cosine LR、同步native DCP及独立tiny worker ACK，比较连续两步与一次恢复后的继续训练。它使用method shell、teacher-forced固定回复与合成奖励，不证明完整Trainer构造/训练loop、KV rollout、外部worker、生产verifier或任务质量。\n\n正式prompt源/可信run origin、生产完整Trainer、policy-gradient与journal/DCP服务的完整在线闭环、1.52B分片安装、CUDA/FSDP/NCCL、8卡HBM/吞吐/恢复及held-out能力均OPEN。未开始生产GPU训练；PT review/exporter/published_reviews保持不变。\n'''

def render_framework(c):
 return f'''# Framework qualification — V53\n\nActual Main CPU regression: **{c['passed']} passed / {c['included_subtests']} subtests**, {c['source_pin_count']} stable pins. This is not a production training release.\n\n## RL train-step/DCP evidence\n\nThe tiny V5 target runs actual `RLActionTrainer.train_step`, actor forward and behavior-logprob scoring, GRPO backward, guarded Adam and a nonconstant TorchTitan cosine schedule. It performs step-zero baseline and per-update synchronous native DCP, installs into a separate tiny worker model and requires the worker ACK before dispatch advancement. The test compares two continuous updates against one update, close, a fresh same-run restore and continuation; it checks parameters, optimizer moments/clocks, used and next LR, RNG and schema-4 cursor.\n\nThe test is a Trainer method shell, not a full constructor or `Trainer.train()` loop. Responses are fixed teacher-forced token sequences; rewards are synthetic parity values. No actual cache sampling, external rollout service, production verifier, multi-rank training, FSDP, NCCL, production-size sharded install, GPU, or task capability is covered. The origin identity is fixture-generated.\n\n## Failure chain and reusable fixes\n\n- V2 was correctly rejected before update because `DispatchLimits` requires a positive total replacement cap.\n- V3 baseline install ACK correctly rejected a fixture digest using the wrong serialization. V5 uses production canonical metadata serialization plus tensor bytes, and passes the concrete worker model instead of assuming the resolved loader callable is an installer object.\n- V4 exposed a real optimizer typed-identity mismatch at runtime binding. V10 tuple normalization and drift negatives subsequently passed.\n- Tiny test cleanup owns both checkpoint manager and journal on failure. A failed attempt must not leave handles open or hide the original exception.\n- Native DCP persistence, manifest commit, independent worker ACK and cursor activation remain separate boundaries. Controlled RECOVERING/ACK tests prove only their local fixture branches; they are not production service crash tests.\n\n## Separate controls and remaining gates\n\nThe five fresh CPU controls have individual receipts in the component metrics. They are not summed into the full-suite count or called capability metrics. V52 source/roster identity evidence is preserved, but semantic quality, rights and held-out contamination remain open. Production launcher/origin, full Trainer, live rollout, complete online DCP installation, full-size transport, CUDA/FSDP/NCCL, eight-GPU recovery and capability remain open.\n'''
if __name__=='__main__': main()

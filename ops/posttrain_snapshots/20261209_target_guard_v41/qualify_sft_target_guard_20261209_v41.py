"""Frozen-source CPU/data integration; original resource floors, no GPU or publish."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from datetime import datetime, timezone

root=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer')
os.chdir(root);os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while block:=f.read(1<<20):h.update(block)
    return h.hexdigest()
def encoded(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2)+'\n'
def proc(pid):
    a=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
    return {'pid':pid,'state':a[0],'process_start_ticks':int(a[19]),'rss_bytes':int(a[21])*os.sysconf('SC_PAGE_SIZE')}
def tree(pid):
    values=[]
    try:
        p=proc(pid);values.append(p)
        children=Path('/proc',str(pid),'task',str(pid),'children').read_text().split()
    except (FileNotFoundError,ProcessLookupError):return values
    for value in children:values.extend(tree(int(value)))
    return values
def atomic(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(encoded(value));os.replace(temporary,path)

spec=importlib.util.spec_from_file_location('original_memory',root/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
tag='sft-target-guard-20261209-v41'
state_dir=root/'data/posttrain/qualifications'/tag;assert not state_dir.exists();state_dir.mkdir()
scratch=Path('/opt/yuformer-posttrain-scratch')/tag;assert not scratch.exists();scratch.mkdir()
baseline=read('data/posttrain/qualifications/posttrain-cpu-tests-20261209-v40.json')
directories=['sft/src','sft/backends/torchtitan','sft/scripts','sft/tests','rl/src','rl/backends/torchtitan','rl/scripts','rl/tests','rl/experiments']
fixed={Path(p).resolve() if Path(p).is_absolute() else root/p for p in baseline['source_pins']}
fixed.update(root/p for p in ['tools/qualify_sft_eos_guard_compatibility.py','tools/tests/test_sft_eos_guard_compatibility.py',
    'tools/qualify_native_rl_online.py','tools/qualify_rl_durable_online.py','tools/qualify_rl_durable_zero_and_infra.py',
    'tools/benchmark_group_prefill_reuse.py','tools/collect_cpu_stage_result.py','tools/tests/test_durable_cpu_online.py',
    'sft/configs/data_research_20261209_v1.json','sft/configs/sft_torchtitan_candidate_v1.json',
    'sft/configs/posttrain_cpu_pipeline_v2.json','sft/scripts/orchestrate_posttrain_cpu_pipeline.py',
    'rl/configs/native_online_cpu_tiny.yaml'])
fixed.add(Path('/opt/yuformer-build/recheck_toolace_v2_20261209_v35.py'))
fixed.add(Path('/opt/yuformer-build/ultraif_output_budget_v37_1_result.json'))
fixed.update([Path(__file__).resolve(),Path('/opt/yuformer-build/probe_workspace_publication_20261209_v1.py')])
def inventory():
    files=set(fixed)
    for directory in directories:files.update(p.resolve() for p in (root/directory).rglob('*.py'))
    return files
files=inventory();pins={str(p.relative_to(root)) if p.is_relative_to(root) else str(p):sha(p) for p in sorted(files)}
state={'status':'WAIT_ORIGINAL_MEMORY_GUARD_BEFORE_SMALL_CONTROLS',**proc(os.getpid()),
       'started_at':datetime.now(timezone.utc).isoformat(),'source_pins':pins,'stages':{},
       'scope':'One integration child at a time; source content and inventory membership immutable. Original raw16/effective32 admission, nice15/CUDAhidden/OMP1. Full2rank suite is exclusive after existing phase census owners/children and other CPU tasks are terminal; max2heavy otherwise. New RL observability/current CPU qualification only; no candidate data conversion, GPU/PT/env/lease changes or Git publication. Independent actual Trainer method v6 has passed and remains separate from these guard units.'}
marker=state_dir/'controller_status.json';child=None
def publish():state['updated_at']=datetime.now(timezone.utc).isoformat();atomic(marker,state)
def unchanged():
    assert inventory()==files,'Source inventory changed during qualification'
    for p,h in pins.items():assert sha(root/p)==h,p
def phase_complete():
    complete=True
    for tag,expected in [('20261208T1246','PASS_EXACT_PHASE_SPLIT_CENSUS_AND_SEVEN_CONTROLS_NOT_CAUSAL_QUALITY_RELEASE'),
                         ('20261209T0046','PASS_EXACT_ANNEAL_CENSUS_WITH_REUSED_SEVEN_CONTROLS_NOT_QUALITY_RELEASE')]:
        value=read(root/('data/health/domain-census-'+tag+'-controller.json'))
        assert not value['status'].startswith('FAIL'),'Phase diagnostic dependency failed; inspect actual evidence'
        if value['status']!=expected:complete=False;continue
        for role in [value,value['child']]:
            try:p=proc(role['pid'])
            except FileNotFoundError:continue
            if p['process_start_ticks']==role['process_start_ticks'] and p['state'] not in ['Z','X']:complete=False
    return complete
def admission(name,exclusive):
    while True:
        unchanged();memory=guard.headroom(read(root/'sft/configs/posttrain_cpu_pipeline_v2.json'))
        ready=phase_complete() if exclusive else True
        state.update(status='WAIT_ORIGINAL_MEMORY_GUARD_'+name,memory_admission=memory,exclusive_phase_dependencies_complete=ready)
        publish()
        # Retain the original floors and reserve another1GiB for child imports.
        if memory['admitted'] and memory['raw_headroom_bytes']>=(17<<30) and ready:return memory
        time.sleep(60)
base_env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
          'HF_HOME':'/opt/yuformer-build/huggingface-posttrain-auth','TOKENIZERS_PARALLELISM':'false','PYTHONPATH':'/opt/yuformer-posttrain-data-deps:sft/src:rl/src:tools'}
data_python='/opt/yuformer-torchtitan/bin/python';test_python='/opt/yuformer-cpu-tests/bin/python'
def run(name,command,*,rss_limit=1<<30,exclusive=False,timeout=1800):
    global child
    memory=admission(name,exclusive);began=time.monotonic();log=state_dir/(name.lower()+'.log');seen={}
    stage={'status':'RUNNING','command':command,'memory_admission':memory,'log':str(log),'rss_limit_bytes':rss_limit}
    state['stages'][name]=stage
    with log.open('x') as f:
        child=subprocess.Popen(command,env=base_env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        stage['child']=proc(child.pid)
        while child.poll() is None:
            unchanged();nodes=tree(child.pid)
            for p in nodes:seen[(p['pid'],p['process_start_ticks'])]=p
            stage['observed_child_identities']=[{'pid':p['pid'],'process_start_ticks':p['process_start_ticks']} for p in seen.values()]
            rss=sum(p['rss_bytes'] for p in nodes)
            stage['sampled_maximum_child_tree_rss_bytes']=max(stage.get('sampled_maximum_child_tree_rss_bytes',0),rss)
            assert rss<=rss_limit,'Own integration child tree RSS budget exceeded'
            assert time.monotonic()-began<=timeout,'Own integration child timeout'
            state.update(status='RUNNING_'+name);publish()
            try:child.wait(timeout=1)
            except subprocess.TimeoutExpired:pass
    stage.update(returncode=child.returncode,elapsed_seconds=time.monotonic()-began,log_sha256=sha(log),status='PASS_ACTUAL_CHILD_EXIT0' if child.returncode==0 else 'FAIL_ACTUAL_CHILD_EXIT_NONZERO')
    publish();unchanged()
    lingering=[]
    for pid,ticks in seen:
        try:p=proc(pid)
        except FileNotFoundError:continue
        if p['process_start_ticks']==ticks and p['state'] not in ['Z','X']:lingering.append(p)
    stage['lingering_owned_descendants']=lingering;publish()
    assert not lingering,'Own integration descendants still live after child terminal; preserve identities for scoped cleanup'
    assert child.returncode==0,'Child failed; keep actual code/log and partial outputs, no automatic retry'
    return stage
def pytest_summary(stage,*,minimum):
    output=Path(stage['log']).read_text();match=re.search(r'(\d+) passed',output)
    assert match and int(match[1])>=minimum,'Actual pytest pass summary missing/too small'
    assert not re.search(r'\d+ (?:failed|error|skipped|xfailed|xpassed)',output),'Unexpected nonpass test disposition'
    seconds=re.search(r' in ([0-9.]+)s',output);subs=re.search(r'(\d+) subtests passed',output)
    return int(match[1]),float(seconds[1]) if seconds else stage['elapsed_seconds'],int(subs[1]) if subs else 0
def evidence(name,value):
    path=root/'data/posttrain/qualifications'/name;assert not path.exists();path.write_text(encoded(value));return path
def collected(stage,directory,filename,status,name):
    sys_path=str(root/'tools')
    import sys
    sys.path.insert(0,sys_path)
    try:
        from collect_cpu_stage_result import collect_result
        value,artifact_sha256=collect_result(directory,filename,expected_status=status,exit_code=stage['returncode'],source_root=root)
    finally:sys.path.pop(0)
    return evidence(name,{**value,'actual_artifact_sha256':artifact_sha256,'current_integration_stage':stage,'source_requalification_scope':'Actual fresh current-source CPU measurement; no GPU, full-size convergence or capability qualification.'})
def interrupted(s,f):raise RuntimeError('Own posttrain integration owner interrupted')
signal.signal(signal.SIGTERM,interrupted);publish()
try:
    stage=run('TARGETED_SFT_TARGET_GUARD',[test_python,'-m','pytest','-p','no:cacheprovider','-q','--tb=short',
        'sft/tests/test_runtime_target_guard.py','--basetemp',str(scratch/'targeted-pytest')],rss_limit=4<<30,exclusive=True)
    passed,seconds,subs=pytest_summary(stage,minimum=8)
    targeted=evidence('sft-target-guard-targeted-20261209-v1.json',{'status':'PASS_SFT_POSITIVE_GLOBAL_TARGET_AND_UPDATE_RESET_GUARD_CPU_CONTROLS',
        'checked_at':datetime.now(timezone.utc).isoformat(),'returncode':0,'passed':passed,'included_subtests':subs,
        'duration_seconds':seconds,'stage':stage,'source_pins':pins,
        'scope':'Eight guard-only fixtures including malformed/zero count and reset across updates. Overlaps full suite; actual inherited TT method arithmetic has a separate real canary.'})
    stage=run('FULL_CURRENT_SFT_RL_CPU_SUITE',[test_python,'-m','pytest','-p','no:cacheprovider','-q','--tb=short','sft/tests','rl/tests',
        '--basetemp',str(scratch/'full-pytest')],rss_limit=8<<30,exclusive=True,timeout=7200)
    passed,seconds,subs=pytest_summary(stage,minimum=479)
    core=evidence('posttrain-cpu-tests-20261209-v41.json',{'status':'PASS_CPU_TESTS',
        'checked_at':datetime.now(timezone.utc).isoformat(),'returncode':0,'passed':passed,'included_subtests':subs,
        'duration_seconds':seconds,'process_wall_seconds':stage['elapsed_seconds'],'command':stage['command'],
        'source_pins':pins,'maximum_observed_pytest_tree_rss_bytes':stage['sampled_maximum_child_tree_rss_bytes'],
        'memory_admission':stage['memory_admission'],'log_sha256':stage['log_sha256'],
        'scope':'Actual full current SFT/RL CPU suite after SFT positive-global-target guard/reset and prior pack use allowlist; includes current RL observability/agentic mask arithmetic/two-rank CPU native controls. Not full Trainer/FSDP2/NCCL/GPU/recipe/quality release or capability proof.'})
    state.update(core_qualification=str(core),core_qualification_sha256=sha(core),targeted_receipt={'path':str(targeted.relative_to(root)),'sha256':sha(targeted)});publish()
    admission('COLLECT_ACTUAL_INCLUDED_NATIVE_REPORTS',False)
    native=[]
    for directory,name,status in [
      ('test_two_real_cpu_ranks_native0','sft-native-distributed-cpu-20261209-v10.json','PASS_TWO_RANK_GLOO_DDP_SFT_AND_NATIVE_DCP_CPU_RESUME'),
      ('test_two_actual_cpu_ranks_acti0','native-rl-actor-two-rank-20261209-v10.json','PASS_NATIVE_RL_ACTOR_TWO_RANK_CPU_ONLY')]:
        raw_path=scratch/'full-pytest'/directory/'qualification/qualification.json'
        assert raw_path.is_file() and not raw_path.is_symlink();raw=read(raw_path);assert raw['status']==status
        if 'qualifier_source' in raw:assert sha(raw['qualifier_source'])==raw['qualifier_source_sha256']
        for p,h in raw.get('source_pins',{}).items():assert sha(root/p)==h,p
        output=evidence(name,{**raw,'actual_report_sha256':sha(raw_path),'qualification_report_origin':str(raw_path),
          'collected_at':datetime.now(timezone.utc).isoformat(),'qualifying_full_suite_path':str(core.relative_to(root)),
          'qualifying_full_suite_sha256':sha(core),'qualifying_full_suite_tests':passed,'source_pins':pins,
          'current_integration_stage':stage,'collection_scope':'Actual included current full-suite child artifact, original checked_at retained; not an additional model experiment.'})
        native.append({'path':str(output.relative_to(root)),'sha256':sha(output),'status':status});state['native_current_reports']=native;publish()
    previous=read(root/'data/posttrain/qualifications/rl-observability-20261209-v39/controller_status.json')
    assert previous['returncode']==0
    reused=[]
    for item in previous['fresh_rl_experiments']+[previous['fresh_driver_receipt']]:
        path=root/item['path'];assert sha(path)==item['sha256'];value=read(path)
        for p,h in value['source_pins'].items():assert sha(root/p)==h,p
        reused.append({**item,'original_checked_at':value['checked_at'],'execution_kind':'OWN_DEPENDENCY_PINS_RECHECKED_ORIGINAL_V39_MEASUREMENT_RETAINED'})
    reuse=evidence('rl-dependency-recheck-20261209-v41.json',{'status':'PASS_ORIGINAL_V39_RL_EXPERIMENTS_AND_DRIVER_OWN_DEPENDENCIES_UNCHANGED',
        'checked_at':datetime.now(timezone.utc).isoformat(),'returncode':0,'reused_measurements':reused,
        'scope':'No new SIGKILL/online/prefill/driver rerun; SFT packer edit is outside their own recorded dependency closure. Current full suite is fresh separately.'})
    state.update(status='PASS_CURRENT_SFT_TARGET_GUARD_CPU_WITH_REUSED_RL_OWN_DEPENDENCIES_NOT_TRAINING_RELEASE',returncode=0,
      reused_rl_measurements=reused,rl_dependency_recheck={'path':str(reuse.relative_to(root)),'sha256':sha(reuse)})
    unchanged();publish();print(encoded({'status':state['status'],'core':str(core),'returncode':0,'passed':passed}),flush=True)
except BaseException as error:
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
    state.update(status='FAIL_CURRENT_SFT_PACK_GATE_QUALIFICATION_PRESERVE_ACTUAL_LOGS',error_type=type(error).__name__,error=str(error)[:700]);publish();raise

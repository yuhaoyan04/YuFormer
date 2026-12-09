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
tag='parallel-data-qualified-20261209-v37'
state_dir=root/'data/posttrain/qualifications'/tag;assert not state_dir.exists();state_dir.mkdir()
scratch=Path('/opt/yuformer-posttrain-scratch')/tag;assert not scratch.exists();scratch.mkdir()
research=read('sft/configs/data_research_20261209_v1.json')
assert {x['id'] for x in research['sources']}=={'team_ace_toolace','ultraif_sft_175k'}
assert research['max_total_bytes']==541000000
execution=read('sft/configs/data_research_20261209_v1.json')
execution['download_plan']['authorized_to_execute']=True
execution['acquisition_policy']['full_asset_downloads']='Authorized by user20261209 parallel posttrain data acquisition; isolated candidates only, not V5/train release'
execution['authorization_scope']='20261209 user explicitly requests parallel data research/download/clean/metadata preparation; no external code execution or training promotion'
execution_path=state_dir/'isolated_download_execution_config.json';execution_path.write_text(encoded(execution))
baseline=read('data/posttrain/qualifications/posttrain-cpu-tests-20261209-v33.json')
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
fixed.update([Path(__file__).resolve(),execution_path,Path('/opt/yuformer-build/probe_workspace_publication_20261209_v1.py')])
def inventory():
    files=set(fixed)
    for directory in directories:files.update(p.resolve() for p in (root/directory).rglob('*.py'))
    return files
files=inventory();pins={str(p.relative_to(root)) if p.is_relative_to(root) else str(p):sha(p) for p in sorted(files)}
state={'status':'WAIT_ORIGINAL_MEMORY_GUARD_BEFORE_SMALL_CONTROLS',**proc(os.getpid()),
       'started_at':datetime.now(timezone.utc).isoformat(),'source_pins':pins,'stages':{},
       'scope':'One integration child at a time; source content and inventory membership immutable. Original raw16/effective32 admission, nice15/CUDAhidden/OMP1. Full2rank suite is exclusive after existing phase census owners/children and other CPU tasks are terminal; max2heavy otherwise. New data isolated review only; no GPU/PT/source/env/lease changes or Git publication.'}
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
    workflow_source_pins={str(Path(__file__).resolve()):sha(__file__),
        '/opt/yuformer-build/recheck_toolace_v2_20261209_v35.py':sha('/opt/yuformer-build/recheck_toolace_v2_20261209_v35.py')}
    state['workflow_source_pins']=workflow_source_pins;publish()
    stage=run('SMALL_CURRENT_DATA_AST_CONTROLS',[test_python,'-m','pytest','-p','no:cacheprovider','-q','--tb=short',
        'sft/tests/test_audit_instruction_agentic_samples.py','sft/tests/test_toolace_research.py',
        'sft/tests/test_ultraif_research.py','rl/tests/test_torchtitan_agentic_masks.py',
        'tools/tests/test_sft_eos_guard_compatibility.py','sft/tests/test_publication.py',
        '--basetemp',str(scratch/'small-pytest')])
    passed,seconds,subs=pytest_summary(stage,minimum=44)
    evidence('parallel-data-ast-controls-20261209-v6.json',{'status':'PASS_CURRENT_DATA_AND_NARROW_AST_CONTROLS',
        'checked_at':datetime.now(timezone.utc).isoformat(),'returncode':0,'passed':passed,'included_subtests':subs,
        'duration_seconds':seconds,'stage':stage,'source_pins':pins,
        'scope':'Small current parser, quarantine, agentic action-mask and publication CPU controls; overlaps core, not additive. No raw semantics or training release.'})
    stage=run('FULL_CURRENT_SFT_RL_CPU_SUITE',[test_python,'-m','pytest','-p','no:cacheprovider','-q','--tb=short','sft/tests','rl/tests',
        '--basetemp',str(scratch/'full-pytest')],rss_limit=8<<30,exclusive=True,timeout=7200)
    passed,seconds,subs=pytest_summary(stage,minimum=431)
    core=evidence('posttrain-cpu-tests-20261209-v37.json',{'status':'PASS_CPU_TESTS',
        'checked_at':datetime.now(timezone.utc).isoformat(),'returncode':0,'passed':passed,'included_subtests':subs,
        'duration_seconds':seconds,'process_wall_seconds':stage['elapsed_seconds'],'command':stage['command'],
        'source_pins':pins,'maximum_observed_pytest_tree_rss_bytes':stage['sampled_maximum_child_tree_rss_bytes'],
        'memory_admission':stage['memory_admission'],'log_sha256':stage['log_sha256'],
        'scope':'Actual full current SFT/RL CPU suite including native2rank and discontiguous-action scoring. No GPU, tool-runtime integration, semantic truth, recipe/data release or capability qualification.'})
    state.update(core_qualification=str(core),core_qualification_sha256=sha(core));publish()
    admission('COLLECT_ACTUAL_INCLUDED_NATIVE_REPORTS',False)
    native=[]
    for directory,name,status in [
      ('test_two_real_cpu_ranks_native0','sft-native-distributed-cpu-20261209-v7.json','PASS_TWO_RANK_GLOO_DDP_SFT_AND_NATIVE_DCP_CPU_RESUME'),
      ('test_two_actual_cpu_ranks_acti0','native-rl-actor-two-rank-20261209-v7.json','PASS_NATIVE_RL_ACTOR_TWO_RANK_CPU_ONLY')]:
        raw_path=scratch/'full-pytest'/directory/'qualification/qualification.json'
        assert raw_path.is_file() and not raw_path.is_symlink()
        raw=read(raw_path);assert raw['status']==status
        if 'qualifier_source' in raw:assert sha(raw['qualifier_source'])==raw['qualifier_source_sha256']
        for p,h in raw.get('source_pins',{}).items():assert sha(root/p)==h,p
        output=evidence(name,{**raw,'actual_report_sha256':sha(raw_path),'qualification_report_origin':str(raw_path),
          'collected_at':datetime.now(timezone.utc).isoformat(),'qualifying_full_suite_path':str(core.relative_to(root)),
          'qualifying_full_suite_sha256':sha(core),'qualifying_full_suite_tests':passed,'source_pins':pins,
          'current_integration_stage':stage,'collection_scope':'Actual included full-suite child artifact; original checked_at preserved. Metadata collection, not an additional model experiment.'})
        native.append({'path':str(output.relative_to(root)),'sha256':sha(output),'status':status});state['native_current_reports']=native;publish()
    original_names=['native-online-20261209-v1.json','durable-online-20261209-v1.json','zero-infra-recovery-20261209-v1.json','prefill-reuse-20261209-v1.json']
    originals={};driver_pins={}
    for name in original_names:
        path=root/'data/posttrain/qualifications'/name;value=read(path)
        for p,h in value['source_pins'].items():
            assert sha(root/p)==h,p
            assert pins.get(p)==h,'Aux dependency absent from tested current source closure: '+p
            driver_pins[p]=h
        originals[name]={'path':str(path),'sha256':sha(path),'status':value['status'],
            'original_checked_at':value['checked_at'],'source_pins':value['source_pins'],
            'execution_kind':'REUSED_UNCHANGED_PRIOR','scope':'Prior actual experiment retained, dependency hashes unchanged; not rerun or redated.'}
    driver_pins['tools/tests/test_durable_cpu_online.py']=pins['tools/tests/test_durable_cpu_online.py']
    stage=run('FRESH_DURABLE_DRIVER_CONTROLS',[test_python,'-m','pytest','-p','no:cacheprovider','-q','--tb=short',
        'tools/tests/test_durable_cpu_online.py','--basetemp',str(scratch/'driver-pytest')],rss_limit=4<<30,exclusive=True)
    passed,seconds,subs=pytest_summary(stage,minimum=21);assert passed==21
    driver=evidence('rl-durable-online-unit-controls-20261209-v5.json',{'status':'PASS_DURABLE_DRIVER_CURRENT_CPU_CONTROLS',
        'checked_at':datetime.now(timezone.utc).isoformat(),'returncode':0,'passed':passed,'included_subtests':subs,
        'duration_seconds':seconds,'source_pins':driver_pins,'stage':stage,'current_integration_stage':stage,
        'execution_kind':'FRESH_DRIVER_UNIT_RERUN','scope':'Actual fresh21 CPU driver tests only; exact RL/model/helper dependency subset of current full-suite core source closure. No data adapter dependency or new GPU qualification.'})
    dv=read(driver);originals[driver.name]={'path':str(driver),'sha256':sha(driver),'status':dv['status'],
        'original_checked_at':dv['checked_at'],'source_pins':driver_pins,'execution_kind':'FRESH_DRIVER_UNIT_RERUN','actual_tests_run':21}
    compatibility=root/'data/posttrain/qualifications/sft-eos-guard-compatibility-20261209-v3.json';compat=read(compatibility)
    assert compat['status']=='PASS_EOS_GUARD_COMPATIBILITY_NARROW_NOT_REENCODING'
    for key in ['tool','test','current_packing']:
        item=compat[key];assert sha(root/item['path'])==item['sha256']
    publisher=compat['receipt_publisher'];assert sha(root/publisher['path'])==publisher['sha256']
    assert sha(root/publisher['test_path'])==publisher['test_sha256']
    for p,h in compat['pilot_history']['other_historical_sources_verified'].items():assert sha(root/p)==h
    probe=compat['tokenizer_probe'];assert sha(root/probe['tokenizer_json'])==probe['tokenizer_json_sha256']
    assert sha(probe['rust_extension_path'])==probe['rust_extension_sha256']
    recheck=evidence('rl-eos-dependency-recheck-20261209-v37.json',{
        'status':'VALID_FOUR_ORIGINAL_RL_PROOFS_AND_FRESH_DRIVER_CONTROL_EOS_UNCHANGED',
        'checked_at':datetime.now(timezone.utc).isoformat(),'source_pins':pins,'workflow_source_pins':workflow_source_pins,
        'prior_proofs':originals,'eos_compatibility':{'path':str(compatibility),'sha256':sha(compatibility),
            'original_checked_at':compat.get('checked_at'),'scope':compat['scope']},
        'scope':'Four actual prior RL experiments and the Rust EOS bridge retain their original dates and unchanged dependencies; only21 driver unit tests freshly ran. Original overbroad driver-v2 proof stays historical.'})
    state.update(reused_dependency_proofs=str(recheck),reused_dependency_proofs_sha256=sha(recheck));publish()

    data_root=root/'data/raw/posttrain_research_20261209'
    toolace=data_root/'review/toolace/toolace-review-v2.jsonl'
    tr_path=toolace.with_suffix('.status.json')
    tr_recheck=state_dir/'toolace-v2-existing-output-recheck.json'
    run('TOOLACE_V2_EXISTING_REVIEW_RECHECK',[data_python,'/opt/yuformer-build/recheck_toolace_v2_20261209_v35.py',
        '--root',str(root),'--out',str(tr_recheck)],rss_limit=128<<20)
    assert read(tr_recheck)['status']=='PASS_EXISTING_TOOLACE_V2_BYTES_AND_NARROW_DEPS_NOT_FRESH_CONVERSION'
    state.update(toolace_v2_receipt={'path':str(tr_path),'sha256':sha(tr_path)},
        toolace_v2_recheck_receipt={'path':str(tr_recheck),'sha256':sha(tr_recheck)});publish()
    raw_ultraif=data_root/'raw/ultraif_sft_175k/1c14ef537756de2a41ee75a61c34711719f18d74/UltraIF_llama31_8B_generated_sft_175k.jsonl'
    asset=read(raw_ultraif.with_name(raw_ultraif.name+'.receipt.json'))
    assert asset['status']=='VERIFIED_DOWNLOAD' and asset['bytes']==503664171
    assert asset['actual_sha256']=='a79953464e7ccdb8f83ef9b603b87532142f6cbd20c61a4b555c4ce04fe5cc9d'
    ultraif=data_root/'review/ultraif/attempt-20261209-v37/ultraif-review-v2.jsonl'
    quarantine=data_root/'review/ultraif/attempt-20261209-v37/ultraif-quarantine-v2.jsonl'
    ur_path=data_root/'review/ultraif/attempt-20261209-v37/ultraif-v2.status.json'
    run('ULTRAIF_V2_STREAMED_REVIEW',[data_python,'-m','yuformer_sft.ultraif_research','--input',str(raw_ultraif),
        '--output',str(ultraif),'--quarantine',str(quarantine),'--receipt',str(ur_path)],rss_limit=512<<20,timeout=3600)
    ur=read(ur_path);assert ur['status']=='ISOLATED_ULTRAIF_V2_REVIEW_CANDIDATE_NOT_TRAINING_RELEASE'
    assert ur['release_status']=='REVIEW_CANDIDATE_NOT_RELEASED' and ur['schema_version']==2
    assert ur['source']['bytes']==503664171 and ur['source']['sha256']==asset['actual_sha256']
    c=ur['counts'];assert c['source_rows_total']==c['review_rows']+c['quarantined_rows']>0
    assert c['review_plus_quarantine_equals_source'] is True
    assert sum(c['quarantine_rows_by_reason'].values())==c['quarantined_rows']
    diagnosis_path=Path('/opt/yuformer-build/ultraif_output_budget_v37_1_result.json')
    expected_review={'rows':181138,'bytes':1083397819,'sha256':'106b66b3640f7bb1c63f740c8553c894893719e7406d57581d5bd7bf4f2156d8'}
    expected_quarantine={'rows':9,'bytes':5698,'sha256':'848d67def01489b4321a93e4dee1fff718eda72b11d0d28a70658ecf8b8b3194'}
    assert c['source_rows_total']==181147 and c['review_rows']==expected_review['rows'] and c['quarantined_rows']==expected_quarantine['rows']
    for section,expected in [(ur['review_output'],expected_review),(ur['quarantine_ledger'],expected_quarantine)]:
        assert section['bytes']==expected['bytes'] and section['sha256']==expected['sha256']
    state['measured_serialization_dryrun']={'path':str(diagnosis_path),'sha256':sha(diagnosis_path),
        'scope':'Prior read-only exact serialization measurement; new actual output bytes/SHA match it, not a semantic release.'}
    state['ultraif_v2_receipt']={'path':str(ur_path),'sha256':sha(ur_path)};publish()
    samples={}
    for name,path in [('toolace-v2',toolace),('ultraif-v2',ultraif)]:
        sample=state_dir/(name+'-bounded-shape-audit.json')
        run(name.upper().replace('-','_')+'_BOUNDED_SHAPE',[data_python,'sft/scripts/audit_instruction_agentic_samples.py',
            '--input',str(path),'--out',str(sample),'--max-records','1000','--max-bytes','10485760'],rss_limit=256<<20)
        assert read(sample)['status']=='SAMPLE_AUDIT_ONLY'
        samples[name]={'path':str(sample),'sha256':sha(sample)}
    state.update(status='PASS_CURRENT_CPU_AND_RESEARCH_REVIEW_WITH_QUARANTINE_NOT_TRAINING_RELEASE',returncode=0,
        bounded_samples=samples,compatibility_receipt=str(compatibility),compatibility_receipt_sha256=sha(compatibility))
    unchanged();publish();print(encoded({'status':state['status'],'returncode':0,'core_qualification':str(core),'samples':samples}),flush=True)
except BaseException as error:
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
    state.update(status='FAIL_CURRENT_DATA_ITERATION_PRESERVE_ACTUAL_LOGS_NO_RELEASE',error_type=type(error).__name__,error=str(error)[:700]);publish();raise

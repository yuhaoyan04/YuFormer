import hashlib, importlib.util, json, os, resource, subprocess
from pathlib import Path
R=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');B=Path('/opt/yuformer-build');W=B/'posttrain_v52_candidate_worktree'
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));os.setpriority(os.PRIO_PROCESS,0,15)
def sha(p):
 assert p.is_file() and not p.is_symlink() and p.stat().st_size<=1<<20,p
 return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):sha(p);return json.loads(p.read_text())
def git(cwd,args,allowed=(0,)):
 p=subprocess.run(['git',*args],cwd=cwd,capture_output=True,timeout=60)
 assert p.returncode in allowed,(args,p.stderr[-600:])
 return p.stdout
sp=importlib.util.spec_from_file_location('guard',R/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g)
a=g.headroom(read(R/'sft/configs/posttrain_cpu_pipeline_v2.json'));assert a['admitted'] and a['raw_headroom_bytes']>=17<<30 and a['effective_headroom_bytes']>=32<<30
parent='862a8168340d1b8a452e3966b7cc00506db8d65a'
assert git(R,['rev-parse','HEAD']).decode().strip()==parent
assert not git(R,['status','--porcelain']).strip()
s=B/'posttrain-v53-isolated-full-a1/status.json';assert sha(s)=='c3e4f6210f5f520d732cfd29b8da4c0d7d2380efc20355f1a5fd89f517046f93';status=read(s)
assert status['passed']==651 and status['included_subtests']==14 and status['controller_returncode']==status['child_returncode']==0 and status['pins_stable'] and status['no_descendants']
for path,pin in status['source_pins_after'].items():assert sha(Path(path))==pin['sha256'],path
m=read(B/'rl_recipe_identity_full_v10/SOURCE_PINS.json');paths=sorted([*m['candidate_sources'],'rl/tests/test_tiny_actual_grpo_trainstep_dcp.py']);assert len(paths)==14
for f in paths:
 expected=m['baseline_sources_at_head'].get(f)
 assert (sha(R/f) if (R/f).exists() else None)==expected,f
 expected_candidate=m['candidate_sources'].get(f,'d973e85c53145b0c43fffc6b7a40a942a220e11f654f04ce151ecfadec9dd160')
 assert sha(W/f)==expected_candidate,f
chunks=[]
for f in paths:
 tracked=bool(git(W,['ls-files','--',f]).strip())
 chunks.append(git(W,['diff','--binary','HEAD','--',f]) if tracked else git(W,['diff','--no-index','--binary','--','/dev/null',f],(1,)))
patch=B/'posttrain_v53_qualified_production.patch';assert not patch.exists();patch.write_bytes(b''.join(chunks))
git(R,['apply','--check',str(patch)]);git(R,['apply',str(patch)])
assert all(sha(R/f)==sha(W/f) for f in paths)
receipt={'status':'APPLIED_EXACT_QUALIFIED_14_SOURCES_NOT_MAIN_TESTED','parent':parent,'isolated_actual_tool_outer_returncode':0,'isolated_status_sha256':sha(s),'isolated_tests':651,'isolated_subtests':14,'production_patch_sha256':sha(patch),'files':{f:sha(R/f) for f in paths},'scope':'Complete RL recipe/tokenizer identity and typed startup/rank/live config checks + actual tiny CPU GRPO/Adam/nonconstantLR/nativeDCP journal resume. No PT/GPU/data release.'}
rp=B/'posttrain_v53_main_apply_receipt.json';assert not rp.exists();rp.write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
plan=read(B/'posttrain-v53-isolated-full-a1-plan.json');pins={}
for key in plan['source_pins']:
 p=Path(key);p=R/p.relative_to(W) if p.is_relative_to(W) else p;pins[str(p)]=sha(p)
for p in [patch,rp,Path(__file__)]:pins[str(p)]=sha(p)
plan.update(cwd=str(R),attempt_directory=str(B/'main-postintegration-v53-full-a1'),minimum_passed=651,source_pins=pins,pythonpath=[str(R/Path(p).relative_to(W)) if Path(p).is_relative_to(W) else p for p in plan['pythonpath']],scope='Fresh Main complete SFT/RL CPU suite after exact isolated651/14 source application. Actual tiny GRPO+nonconstantLR+DCP/journal; full constructor, real cache rollout coupling, fullsize/GPU and data release remain open.')
plan['command'][-1]=str(B/'main-postintegration-v53-full-a1/pytest')
p=B/'main-postintegration-v53-full-a1-plan.json';assert not p.exists();p.write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
print(json.dumps({'applied_files':len(paths),'receipt_sha256':sha(rp),'patch_sha256':sha(patch),'plan_sha256':sha(p),'source_pins':len(pins)}))

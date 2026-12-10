"""Verify bounded produced metadata only; never reopen source/roster/arrays/SQLite."""
import hashlib,json,os,resource,types,datetime
from pathlib import Path
B=Path('/opt/yuformer-build');C=B/'run_reviewed_v5_streaming_target_v4.py';CS='e1203f7c5d9484504bb5816c48b3a3295bbd0013a6681a76df161eb4af3f5c67'
base=B/'v5_binder_candidate_20261210_v6_root/actual-a2';out=base/'worker-output'
def require(ok,code):
 if not ok:raise RuntimeError(code)
def main():
 soft,hard=resource.getrlimit(resource.RLIMIT_AS);require(hard==resource.RLIM_INFINITY or hard>=128<<20,'inherited AS too small');resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));os.setpriority(os.PRIO_PROCESS,0,max(15,os.getpriority(os.PRIO_PROCESS,0)))
 raw=C.read_bytes();require(len(raw)<1<<20 and hashlib.sha256(raw).hexdigest()==CS,'controller pin');m=types.ModuleType('verified_v5_controller');m.__file__=str(C);exec(compile(raw,str(C),'exec'),m.__dict__)
 guard=m.module(m.GUARD,m.GUARD_SHA,'receipt_original_guard');cfg=json.loads(m.bounded(m.CFG,m.CFG_SHA)[0]);admission=guard.headroom(cfg);require(admission['admitted'] and admission['raw_headroom_bytes']>=17<<30 and admission['effective_headroom_bytes']>=32<<30,'original headroom')
 sr,sh,_=m.bounded(base/'status.json','3ae2de305581c3c0e19ab197ff1ec6767d031836338debfafbeac621f8068abe');s=json.loads(sr)
 require(s['controller_returncode']==s['child_returncode']==0 and s['pins_stable'] and s['no_descendants'],'actual controller status')
 require(s['cleanup']['termination_complete'] and not s['cleanup'].get('members_before'),'cleanup');require(not s['RSS_cap_exceeded'] and not s['timed_out'],'limits')
 log,_,_=m.bounded(base/'worker.log',s['log_sha256']);result=json.loads(log.decode().strip().splitlines()[-1])
 rr,rh,_=m.bounded(out/'binder_receipt.json','8ba5e60ab2990565fa9733aaca425ed0aa67e288bdd34e0ce1b8f09c692789dc');r=json.loads(rr)
 require(result['receipt_sha256']==rh and result['receipt_path']==str(out/'binder_receipt.json'),'stdout receipt binding')
 require(r['status']=='BOUND_CANDIDATE_SOURCE_ROSTER_NOT_RELEASE' and r['formal_training_release'] is False and r['quality_or_rights_gate_pass'] is False,'candidate-only boundary')
 plan_path=out.parents[1]/'v5_binder_execution_plan_root_authorized_a2.json';plan=json.loads(m.bounded(plan_path,r['plan_sha256'])[0])
 require(r['worker_sha256']==plan['worker_sha256']=='d39345efa0d4d7d0d118d4f7e7d6dd23e9bf6004587ff7b598b7d32eca80b852','worker identity')
 io=r['io'];expected={'pack_roster_bytes_read':125107652,'pack_roster_lines_read':283664,'pack_roster_passes':1,'packed_array_bytes_read':0,'payload_fields_emitted':False,'record_rows_read':1626453,'source_bytes_read':14540436463,'source_passes':1,'sqlite_bytes_read':0}
 require(io==expected,'exact IO/counters')
 verified=[];content={}
 for a in [r['source_artifact_identities'],r['scope_roster_bindings'],r['progress'],*r['scope_receipts']]:
  p=Path(a['path']);require(p.is_relative_to(out) and p.resolve(strict=True).is_relative_to(out.resolve(strict=True)),'output containment');raw,h,st=m.bounded(p,a['sha256']);require(len(raw)==a['bytes'] and st[4]==1,'output bytes/single-link');verified.append({'relative_path':str(p.relative_to(out)),'bytes':len(raw),'sha256':h});content[str(p)]=raw
 source=[json.loads(x) for x in content[r['source_artifact_identities']['path']].splitlines()];scopes=[json.loads(x) for x in content[r['scope_roster_bindings']['path']].splitlines()]
 require(len(source)==90 and len(scopes)==9 and len(r['scope_receipts'])==9,'output roster sizes')
 inputs={str(Path(plan['source_root'])/x['relative_path']):x for x in plan['source_entries']};require({x['path'] for x in source}==set(inputs) and len({x['path'] for x in source})==90,'exact source path set')
 for row in source:
  x=inputs[row['path']];require(row['expected_sha256']==row['observed_sha256']==x['expected_sha256'] and row['rows']==x['rows'] and row['bytes']==x['bytes'],'source SHA/count');require(row['content_sha_verified'] and row['stat_before']==row['stat_after'] and row['stat_after_matches_before'],'source stable identity')
 expected_keys={('sft',stage,split) for stage in ('8k','32k') for split in ('train','validation','test')}|{('rl','initial8k',split) for split in ('train','validation','test')}
 require({tuple(x['scope'][k] for k in ('branch','stage','split')) for x in scopes}==expected_keys,'exact nine scopes')
 packs={(x['stage'],x['split']):x for x in plan['candidate_packs']};public_scopes=[]
 for x in scopes:
  scope=x['scope'];require(x['release_authorized'] is False and x['release_gates']=='NOT_EVALUATED' and x['source_asset_sha256s_complete'] is True and x['missing_source_asset_sha256_rows']==0,'scope candidate/asset binding')
  require(x['packed_binary_contents_hashed'] is False and x['sqlite_index_opened'] is False,'binary/SQLite scope')
  if scope['branch']=='sft':
   pack=packs[(scope['stage'],scope['split'])];require(x['packed_record_roster_matches_source_order'] is True and x['packed_record_roster_sha256']==pack['pack_records_sha256'] and x['candidate_pack_manifest_sha256']==pack['manifest_sha256'] and x['record_count']==pack['record_count'],'SFT flattened coverage binding')
  public_scopes.append({'scope':scope,'record_count':x['record_count'],'source_assets_complete':True,'source_asset_count':len(x['source_asset_sha256s']),'training_uses':x['training_uses'],'source_order_roster_sha256':x['source_order_roster_sha256'],'pack_roster_sha256':x['packed_record_roster_sha256'],'formal_training_release':False})
 require(sum(x['record_count'] for x in scopes if x['scope']['branch']=='sft')==1608542 and sum(x['record_count'] for x in scopes if x['scope']['branch']=='rl')==17911,'branch totals')
 for a in r['scope_receipts']:
  d=json.loads(content[a['path']]);require(d['plan_sha256']==r['plan_sha256'] and d['scope']['scope']==a['scope'] and d['formal_training_release'] is False,'scope receipt link')
 duration=(datetime.datetime.fromisoformat(s['completed_at'])-datetime.datetime.fromisoformat(s['started_at'])).total_seconds()
 output={'schema_version':1,'status':'PASS_ROOT_VERIFIED_CANDIDATE_IDENTITY_NOT_TRAINING_RELEASE','actual_outer_controller_child_returncodes':[0,0,0],'controller_status_sha256':sh,'worker_receipt_sha256':rh,'worker_plan_sha256':r['plan_sha256'],'worker_sha256':r['worker_sha256'],'controller_sha256':CS,'io':io,'source_artifacts_verified':90,'SFT_scopes_verified':6,'RL_scopes_verified':3,'scope_receipts_verified':9,'verified_output_artifacts':verified,'scopes':public_scopes,'sampled_parent_descendant_RSS_max_bytes':s['sampled_parent_descendant_RSS_max_bytes'],'rss_samples':s['rss_samples'],'RSS_is_continuous_peak':False,'duration_seconds':duration,'no_descendants':True,'packed_array_content_SHA_freshly_verified':False,'sample_id_uniqueness_freshly_verified':False,'quality_or_rights_gate_pass':False,'formal_training_release':False,'verified_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 target=B/'v5-binder-a2-root-verification.json';h=m.write(target,output);print(json.dumps({'status':output['status'],'path':str(target),'sha256':h,'source_artifacts':90,'scopes':9,'duration_seconds':duration,'sampled_parent_descendant_RSS_max_bytes':output['sampled_parent_descendant_RSS_max_bytes'],'fresh_array_hash':False,'training_release':False},sort_keys=True))
if __name__=='__main__':main()

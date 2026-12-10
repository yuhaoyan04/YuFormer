"""Execute only a SHA-bound one-row ticket; never scan or hash the source."""
import argparse,hashlib,importlib.util,json,os,sys
from pathlib import Path

def bounded(path,expected=None):
 path=Path(path);assert path.is_file() and not path.is_symlink() and path.stat().st_size<=1<<20
 raw=path.read_bytes();h=hashlib.sha256(raw).hexdigest();assert expected is None or h==expected
 return raw,h
def write_once(path,value):
 raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
 assert len(raw)<=64<<10
 with path.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 path.chmod(0o600);return {'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
def main():
 p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--ticket-sha256',required=True);a=p.parse_args();assert a.execute
 raw,ph=bounded(a.plan,a.plan_sha256);plan=json.loads(raw)
 assert os.environ.get('XLAM_SEEK_AUDIT_PLAN_SHA256')==ph
 assert plan['status']=='ROOT_AUTHORIZED_ONE_ROW_ONLY_NOT_RUN' and plan['execution_authorized'] is True
 assert not plan['training_release'] and plan['read_budget']['index_reads']==plan['read_budget']['old_raw_source_reads']==0
 module_path=Path(plan['paths']['worker']);bounded(module_path,plan['source_pins']['worker_sha256'])
 spec=importlib.util.spec_from_file_location('authorized_single_row_module',module_path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 fixture_path=Path(plan['fixture_execution']['status_path']);fixture_raw,_=bounded(fixture_path,plan['fixture_execution']['status_sha256']);fixture=json.loads(fixture_raw)
 assert fixture['passed']==9 and fixture['controller_returncode']==fixture['child_returncode']==0 and fixture['pins_stable'] and fixture['no_descendants']
 assert plan['fixture_execution']['observed_root_actual_tool_outer_returncode']==0
 assert str(module_path)==plan['paths']['worker'] and module.OUTPUT_DIRECTORY==plan['paths']['output_directory'] and module.TICKET_PATH==plan['paths']['ticket']
 ticket_raw,th=bounded(module.TICKET_PATH,a.ticket_sha256);ticket=json.loads(ticket_raw)
 module.validate_ticket(ticket,ticket_raw=ticket_raw,expected_ticket_sha256=th,expected_plan_sha256=ph)
 out=Path(module.OUTPUT_DIRECTORY);assert out.is_relative_to(Path('/opt/yuformer-build')) and not out.exists();out.mkdir(mode=0o700)
 io={'phase':'PRE_PREAD','input_read_started':False,'pread_calls':0,'actual_returned_bytes':0}
 def one_pread(fd,length,offset):
  assert io['pread_calls']==0 and length==module.TARGET_ROW['length'] and offset==module.TARGET_ROW['offset']
  io.update(phase='PREAD_STARTED',input_read_started=True,pread_calls=1,actual_returned_bytes=None)
  data=os.pread(fd,length,offset);io.update(phase='ROW_RETURNED_VALIDATION_PENDING',actual_returned_bytes=len(data));return data
 try:
  result=module.execute_authorized_one_row(ticket,ticket_raw=ticket_raw,ticket_sha256=th,plan_sha256=ph,pread=one_pread)
  assert io['pread_calls']==1 and io['actual_returned_bytes']==3086
  files={}
  for name,key in [('aggregate.json','public_aggregate'),('private-detail.json','private_detail')]:files[name]=write_once(out/name,result[key])
  receipt={**result['receipt'],'worker_sha256':plan['source_pins']['worker_sha256'],'ticket_sha256':th,'fixture_execution':plan['fixture_execution'],'io_observation':{**io,'phase':'COMPLETE'},'outputs':files,'scope':'Exact one 3086B normalized-row seek; no full normalized hash, index/raw reads, tool execution or training release. Private detail remains private.'}
  r=write_once(out/'receipt.json',receipt);print(json.dumps({'status':receipt['status'],'receipt_sha256':r['sha256'],'read_bytes':3086,'row_count':1,'training_release':False}))
 except (KeyboardInterrupt,SystemExit):raise
 except BaseException as exc:
  chain=exc;seen=set();errno=None
  while chain is not None and id(chain) not in seen:
   seen.add(id(chain));candidate=getattr(chain,'errno',None)
   if type(candidate) is int:errno=candidate;break
   chain=chain.__cause__ or chain.__context__
  failure={'status':'FAIL_PRESERVE_ONE_ROW_ATTEMPT','error_type':type(exc).__name__,'error_code':getattr(exc,'code',None),'safe_errno':errno,'io_observation':io,'training_release':False}
  write_once(out/'failure.json',failure);print(json.dumps(failure,sort_keys=True));return 1
 return 0
if __name__=='__main__':sys.exit(main())

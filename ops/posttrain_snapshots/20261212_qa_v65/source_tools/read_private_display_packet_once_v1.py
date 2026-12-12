import argparse,json,hashlib,os,resource,importlib.util
from pathlib import Path
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));os.setpriority(os.PRIO_PROCESS,0,15)
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
a=argparse.ArgumentParser();a.add_argument('--manifest',required=True);a.add_argument('--manifest-sha256',required=True);a.add_argument('--packet-index',required=True,type=int);v=a.parse_args();mp=Path(v.manifest);assert mp.is_absolute() and mp.resolve()==mp and mp.is_relative_to(Path('/opt/yuformer-build/private-semantic-reviews')) and mp.stat().st_size<=16384;mb=mp.read_bytes();assert hashlib.sha256(mb).hexdigest()==v.manifest_sha256;m=json.loads(mb);assert m['schema']=='root_private_semantic_display_files_v1' and m['formal_release'] is False and 0<=v.packet_index<m['packet_count'];e=next(x for x in m['files'] if x['name']==f'packet-{v.packet_index:05d}.json');assert type(e['bytes']) is int and 1<=e['bytes']<=4096;p=mp.parent/'view-bundle'/e['name'];assert p.resolve()==p
R=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');gp=R/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py';gb=gp.read_bytes();assert hashlib.sha256(gb).hexdigest()=='a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499';s=importlib.util.spec_from_file_location('guard',gp);g=importlib.util.module_from_spec(s);s.loader.exec_module(g);h=g.headroom(json.loads((R/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()));assert h['admitted'] and h['raw_headroom_bytes']>=17<<30 and h['effective_headroom_bytes']>=32<<30
receipt=mp.parent/f'display-read-receipt-{v.packet_index:05d}.json';state={'status':'STARTING','packet_index':v.packet_index,'logical_bytes_returned':0};f=receipt.open('x');f.write(json.dumps(state)+'\n');f.close()
def ident(s):return(s.st_dev,s.st_ino,s.st_size,s.st_mode,s.st_nlink,s.st_mtime_ns,s.st_ctime_ns)
try:
 before=ident(p.lstat());assert before[2]==e['bytes'] and before[4]==1;fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
 try:
  assert ident(os.fstat(fd))==before;raw=os.read(fd,e['bytes']+1);state['logical_bytes_returned']=len(raw);assert ident(os.fstat(fd))==before
 finally:os.close(fd)
 assert len(raw)==e['bytes'] and hashlib.sha256(raw).hexdigest()==e['sha256'] and ident(p.lstat())==before
 q=json.loads(raw);assert q['packet_index']==v.packet_index and q['packet_count']==m['packet_count'] and q['projection_sha256']==m['source_projection_sha256'];state.update(status='VERIFIED_PACKET_STDOUT_PENDING',sha256=e['sha256']);receipt.write_text(json.dumps(state,sort_keys=True)+'\n');print(raw.decode('utf-8',errors='strict'),flush=True);state['status']='VERIFIED_PACKET_FULL_STDOUT_WRITTEN_TOOL_COMPLETENESS_REVIEWER_REQUIRED'
except BaseException as ex:state.update(status='FAIL_NO_AUTOMATIC_REREAD',error_type=type(ex).__name__);raise
finally:receipt.write_text(json.dumps(state,sort_keys=True)+'\n')

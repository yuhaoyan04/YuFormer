import argparse,hashlib,json,os,resource,sys,types
from pathlib import Path
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));os.setpriority(os.PRIO_PROCESS,0,15)
B=Path('/opt/yuformer-build');PRIVATE=B/'private-semantic-reviews'
def raw(p,cap=1048576):
 p=Path(p);assert p.is_file() and not p.is_symlink() and p.stat().st_size<=cap;return p.read_bytes()
def sha(b):return hashlib.sha256(b).hexdigest()
def module(p,h,name):
 b=raw(p);assert sha(b)==h;m=types.ModuleType(name);m.__file__=str(p);sys.modules[name]=m;exec(compile(b,str(p),'exec'),m.__dict__);return m
args=argparse.ArgumentParser();args.add_argument('--execute',action='store_true',required=True);args.add_argument('--plan',required=True);args.add_argument('--expected-plan-sha256',required=True);a=args.parse_args();pb=raw(a.plan,16384);assert sha(pb)==a.expected_plan_sha256==os.environ['XLAM_SEEK_AUDIT_PLAN_SHA256'];plan=json.loads(pb)
assert plan['gpu_allowed'] is False and plan['formal_release'] is False and plan['source_read_bytes']==48538 and plan['output_bytes_maximum']<=131072
P=Path(plan['input_path']);O=Path(plan['output_root']);assert P.is_relative_to(PRIVATE) and O.is_relative_to(PRIVATE) and '..' not in P.parts and '..' not in O.parts and O.is_dir() and not O.is_symlink()
assert not list(O.iterdir());state={'status':'STARTING','projection_bytes_returned':0,'stage':'load_qualified_sources'};status=O/'producer-status.json'
def save():status.write_text(json.dumps(state,indent=2,sort_keys=True)+'\n')
def once(p,b):
 with p.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 p.chmod(0o400)
try:
 save();c=module(B/'offline_semantic_review_controller_v4/controller.py','399909e9d08bc4cbf33109a159dc2f8b3f811fb42ce93d0bd9a406d734145d3d','display_qualified_reader');pkt=module(B/'semantic_review_display_packets_v3/packetizer.py','2d91a77f0fae7f25bb509c0eca1839eba17bddab9c741137f8ec5f0f61c9f866','display_qualified_packetizer')
 c._reject_symlink_ancestors(P);c._reject_symlink_ancestors(O);state['stage']='source_read';save();source,meta=c._read_exact_once(P,plan['source_read_bytes'],48538,'source_read',returned_counter=state,returned_counter_key='projection_bytes_returned');assert meta['sha256']==plan['source_raw_sha256'];d=c._strict_json(source,'projection_parse');encoded=pkt.packetize_projection(d,packet_byte_cap=4096);reconstructed=pkt.reconstruct_projection(encoded['manifest_bytes'],encoded['packets'],expected_projection_sha256=plan['source_projection_sha256']);assert reconstructed==d
 total=len(encoded['manifest_bytes'])+sum(map(len,encoded['packets']));assert total<=plan['output_bytes_maximum'];state.update(stage='write_views',packet_count=len(encoded['packets']),view_bytes=total);save();view=O/'view-bundle';view.mkdir(mode=0o700);entries=[]
 for name,b in [('manifest.json',encoded['manifest_bytes']),*[(f'packet-{i:05d}.json',b) for i,b in enumerate(encoded['packets'])]]:
  once(view/name,b);entries.append({'name':name,'bytes':len(b),'sha256':sha(b)})
 index={'schema':'root_private_semantic_display_files_v1','source_projection_sha256':plan['source_projection_sha256'],'identity':encoded['manifest']['identity'],'files':entries,'packet_count':len(encoded['packets']),'total_view_bytes':total,'packet_byte_cap':4096,'all_display_reads_allowed_once':True,'no_original_source_reads_for_reviewer':True,'source_read_bytes':meta['bytes'],'formal_release':False};once(O/'view-file-manifest.json',(json.dumps(index,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode())
 for directory in [view,O]:
  fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
 state.update(status='PASS_PRIVATE_DISPLAY_WRITTEN_RECONSTRUCTED_NOT_SEMANTIC_REVIEW',stage='complete',source_raw_sha256=meta['sha256'],source_projection_sha256=plan['source_projection_sha256'],original_source_read_bytes=meta['bytes'],formal_release=False);save();print(json.dumps({k:state[k]for k in ['status','projection_bytes_returned','packet_count','view_bytes','formal_release']}))
except BaseException as e:
 state.update(status='FAIL_PRESERVE_DISPLAY_EVIDENCE',error_type=type(e).__name__,error=str(e)[:120]);save();raise

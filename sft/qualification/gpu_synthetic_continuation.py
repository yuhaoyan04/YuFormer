"""Synthetic8GPU actualSFTTrainer controlled interruption and state comparison."""
import argparse,hashlib,json,os,stat,sys
from pathlib import Path
class ControlledProbeStop(Exception):pass

def tree_hash(value):
 import torch
 h=hashlib.sha256()
 def visit(x):
  if hasattr(x,'to_local'):x=x.to_local()
  if isinstance(x,torch.Tensor):
   t=x.detach().cpu().contiguous();h.update(json.dumps([str(t.dtype),list(t.shape)]).encode());h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
  elif isinstance(x,dict):
   for k in sorted(x):h.update(str(k).encode()+b'\0');visit(x[k])
  elif isinstance(x,(list,tuple)):
   for y in x:visit(y)
  else:h.update(json.dumps(x,sort_keys=True,allow_nan=False).encode()+b'\0')
 visit(value);return h.hexdigest()

def main():
 a=argparse.ArgumentParser();a.add_argument('--contract',required=True);a.add_argument('--phase',choices=['probe','resume','capture'],required=True);a.add_argument('--receipt-dir',required=True);args=a.parse_args()
 c=json.loads(Path(args.contract).read_bytes());assert c['mode']=='qualification' and c['model']['base_checkpoint'] is None
 assert c['parallel']=={'world_size':8,'replicate_degree':2,'shard_degree':4}
 assert c['model']['preset']=='tiny' and c['model']['vocab_size']==64
 assert c['train']['save_every']==1 and c['compile']['enable'] is False
 tmp=Path(os.environ['TMPDIR']);st=tmp.lstat();assert stat.S_ISDIR(st.st_mode) and not tmp.is_symlink() and st.st_uid==os.getuid() and st.st_mode&0o077==0 and len(os.fsencode(str(tmp)))<=48
 sys.path[:0]=c['source_roots']
 import torch
 import torch.distributed as dist
 from yuformer_sft_ext.config import build_config
 cfg=build_config(c);assert cfg.training.steps==2 and cfg.training.global_batch_size==8
 cfg.checkpoint.async_mode='disabled';cfg.checkpoint.interval=1;cfg.checkpoint.last_save_model_only=False;cfg.checkpoint.initial_load_path=None;cfg.checkpoint.initial_load_model_only=False
 trainer=None
 try:
  trainer=cfg.build()
  if args.phase=='probe':
   save=trainer.checkpointer.save
   def stop_after_first(step,**kwargs):
    saved=save(step,**kwargs)
    if step==1:
     assert saved is True;trainer.checkpointer.finalize_async();raise ControlledProbeStop()
    return saved
   trainer.checkpointer.save=stop_after_first
   try:trainer.train()
   except ControlledProbeStop:pass
   else:raise AssertionError('controlled step1 stop branch not reached')
   assert trainer.step==1 and trainer.dataloader.state_dict()['consumed_global_packs']==8 and trainer.lr_schedulers.state_dict()['last_epoch']==1
  elif args.phase=='resume':
   # Actual Trainer.train performs its own native full-state checkpoint load.
   trainer.train();assert trainer.step==2 and trainer.dataloader.state_dict()['consumed_global_packs']==16
  else:
   assert trainer.checkpointer.load(step=-1) is True
   assert trainer.step==2 and trainer.dataloader.state_dict()['consumed_global_packs']==16
  trainer.checkpointer.finalize_async()
  state={'step':trainer.step,'scheduler':tree_hash(trainer.lr_schedulers.state_dict()),'cursor':tree_hash(trainer.dataloader.state_dict()),'model':tree_hash({str(i):m.state_dict() for i,m in enumerate(trainer.model_parts)}),'optimizer':tree_hash(trainer.optimizers.state_dict()),'cpu_rng':tree_hash(torch.get_rng_state()),'cuda_rng':tree_hash(torch.cuda.get_rng_state(torch.cuda.current_device())),'input_positions':trainer.ntokens_seen,'assistant_targets':getattr(trainer,'_assistant_targets',0)}
  target=Path(args.receipt_dir);target.mkdir(parents=True,exist_ok=True);p=target/f'rank-{dist.get_rank()}.json'
  result={'status':'ACTUAL_GPU8_SYNTHETIC_CONTINUATION_STATE_NOT_CAPABILITY','phase':args.phase,'rank':dist.get_rank(),'world_size':dist.get_world_size(),'state':state,'formal_release':False}
  with p.open('x') as f:json.dump(result,f,sort_keys=True);f.flush();os.fsync(f.fileno())
  dist.barrier()
  if dist.get_rank()==0:print(json.dumps({'status':result['status'],'phase':args.phase,'step':trainer.step,'world_size':8,'formal_release':False}),flush=True)
 finally:
  if trainer is not None:trainer.close()
  if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()

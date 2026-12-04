#!/usr/bin/env python3
"""Low-frequency CPU orchestration; never starts GPU training or issues a release."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path,value):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n');os.replace(temp,path)


def headroom(config,root=Path('/sys/fs/cgroup')):
    if (root/'memory.current').exists():
        limit=(root/'memory.max').read_text().strip()
        if limit=='max':return {'admitted':False,'reason':'unbounded cgroup needs an explicit host/ancestor budget'}
        limit=int(limit);usage=int((root/'memory.current').read_text());directory=root
        stats=dict(line.split() for line in (directory/'memory.stat').read_text().splitlines())
        inactive=int(stats.get('inactive_file',0));cache=int(stats.get('file',0));shmem=int(stats.get('shmem',0))
        dirty=int(stats.get('file_dirty',0));writeback=int(stats.get('file_writeback',0));under_oom=False
        version=2
    else:
        directory=root/'memory';usage_path=directory/'memory.usage_in_bytes';limit_path=directory/'memory.limit_in_bytes'
        if not usage_path.exists():return {'admitted':False,'reason':'cgroup memory accounting unavailable'}
        limit=int(limit_path.read_text());usage=int(usage_path.read_text())
        stats=dict(line.split() for line in (directory/'memory.stat').read_text().splitlines())
        def value(name):return int(stats.get('total_'+name,stats.get(name,0)))
        inactive=value('inactive_file');cache=value('cache');shmem=value('shmem');dirty=value('dirty');writeback=value('writeback')
        oom_path=directory/'memory.oom_control'
        oom=dict(line.split() for line in oom_path.read_text().splitlines()) if oom_path.exists() else {}
        under_oom=int(oom.get('under_oom',0))!=0;version=1
    raw=limit-usage
    # No active/mapped cache is discounted and no cache is forcibly evicted.
    # Only a configured fraction of clean inactive file pages earns a bounded
    # admission credit; a separate raw margin remains mandatory.
    clean=max(0,min(inactive,max(0,cache-shmem))-dirty-writeback)
    credit=min(config['maximum_reclaim_credit_bytes'],clean//config['inactive_file_credit_divisor'])
    effective=raw+credit
    return {'admitted':not under_oom and raw>=config['minimum_unreclaimed_headroom_bytes']
                and effective>=config['minimum_cgroup_headroom_bytes'],
        'version':version,'limit_bytes':limit,'usage_bytes':usage,'raw_headroom_bytes':raw,
        'clean_inactive_file_bytes':clean,'conservative_reclaim_credit_bytes':credit,
        'effective_headroom_bytes':effective,'under_oom':under_oom}


def main(args):
    root=Path(os.environ['YUFORMER_ROOT']).resolve();config=json.loads(args.config.read_text())
    args.state.mkdir(parents=True,exist_ok=True);lock=(args.state/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (args.state/'pipeline_status.json').exists():raise ValueError('orchestrator attempt exists; inspect/adopt existing workers before a new attempt')
    deps=[Path(__file__).resolve(),args.config.resolve(),root/config['curation_config'],root/config['schema'],
        *[root/'sft/scripts'/name for name in ['curate_posttrain_dataset.py','audit_curated_candidates.py','materialize_curated_packs.py']],
        *list((root/'sft/src/yuformer_sft').glob('*.py'))]
    pins={str(p):sha(p) for p in deps}
    scratch=Path(os.environ['YUFORMER_POSTTRAIN_SCRATCH'])/args.state.name
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':os.environ['YUFORMER_POSTTRAIN_DATA_DEPS'],
        'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}
    corpus=root/config['curated_output'];tokenizer=root/config['tokenizer'];roster=root/config['reservation_roster']
    tasks={
        'curation':{'dependencies':[],'command':[str(root/'sft/scripts/curate_posttrain_dataset.py'),'--config',str(root/config['curation_config']),
            '--out',str(corpus),'--scratch',str(scratch/'selection')],
            'artifact':str(corpus/'curation_status.json'),'expected':'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'},
        'audit':{'dependencies':['curation'],'command':[str(root/'sft/scripts/audit_curated_candidates.py'),'--corpus',str(corpus),'--roster',str(roster),
            '--schema',str(root/config['schema']),'--tokenizer',str(tokenizer),'--scratch',str(scratch/'audit'),'--out',str(root/config['candidate_audit'])],
            'artifact':str(root/config['candidate_audit']),'expected':'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'}}
    for spec in config['pack_tasks']:
        name='pack_'+spec['stage']+'_'+spec['split'];out=root/config['packed_output']/spec['stage']/spec['split']
        tasks[name]={'dependencies':['audit'],'command':[str(root/'sft/scripts/materialize_curated_packs.py'),'--corpus',str(corpus),
            '--tokenizer',str(tokenizer),'--stage',spec['stage'],'--split',spec['split'],'--seq-len',str(spec['seq_len']),
            '--alignment-packs',str(spec['alignment_packs']),'--out',str(out)],
            'artifact':str(out/'manifest.json'),'expected':'PACKED_CANDIDATE_NOT_TRAINING_RELEASE'}
    progress={name:{'status':'PENDING'} for name in tasks};children={};began=datetime.now(timezone.utc).isoformat();memory=None
    def publish(status,error=None):
        atomic(args.state/'pipeline_status.json',{'status':status,'started_at':began,'updated_at':datetime.now(timezone.utc).isoformat(),
            'pid':os.getpid(),'source_pins':pins,'tasks':progress,'error':error,'memory_admission':memory,'scope':config['scope']})
    def terminate(signum, frame):
        raise KeyboardInterrupt('CPU orchestrator received termination signal')
    signal.signal(signal.SIGTERM,terminate)
    publish('WAITING_FOR_COMPLETE_GLOBAL_POOL')
    try:
        while True:
            if any(sha(Path(p))!=v for p,v in pins.items()):raise ValueError('pipeline sources changed; inspect before continuing')
            parent=json.loads((root/config['global_status']).read_text())
            if parent['status']!='GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE':
                pid=json.loads((root/config['global_process']).read_text())['pid'];proc=Path('/proc')/str(pid)
                if not proc.exists() or (proc/'stat').read_text().split()[2]=='Z':raise RuntimeError('global pool worker exited without complete receipt')
                if b'merge_posttrain_corpus.py' not in (proc/'cmdline').read_bytes():raise RuntimeError('global pool PID identity changed')
                publish('WAITING_FOR_COMPLETE_GLOBAL_POOL');time.sleep(60);continue
            failed=[]
            for name,process in list(children.items()):
                code=process.poll()
                if code is None:continue
                del children[name];progress[name]['returncode']=code
                artifact=Path(tasks[name]['artifact'])
                if code!=0 or not artifact.is_file() or json.loads(artifact.read_text()).get('status')!=tasks[name]['expected']:
                    progress[name]['status']='FAILED_REQUIRES_REVIEW';failed.append(name)
                else:
                    progress[name].update(status='PASS_CANDIDATE_STAGE',artifact_sha256=sha(artifact))
            if failed:raise RuntimeError('CPU preparation stage failed: '+','.join(failed))
            memory=headroom(config);resource_ok=memory['admitted']
            for name,task in tasks.items():
                if len(children)>=config['max_cpu_workers'] or not resource_ok:break
                if progress[name]['status']!='PENDING' or not all(progress[d]['status']=='PASS_CANDIDATE_STAGE' for d in task['dependencies']):continue
                artifact=Path(task['artifact'])
                if artifact.exists():raise ValueError('preexisting output requires identity review: '+name)
                logfile=args.state/(name+'.log');log=logfile.open('xb')
                process=subprocess.Popen(['nice','-n','15',sys.executable,*task['command']],cwd=root,env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();children[name]=process
                progress[name]={'status':'RUNNING','pid':process.pid,'started_at':datetime.now(timezone.utc).isoformat(),
                    'source_pins':pins,'command':task['command'],'log':str(logfile)}
            if all(p['status']=='PASS_CANDIDATE_STAGE' for p in progress.values()):publish('PASS_CPU_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE');return
            publish('CPU_PREPARATION_RUNNING' if resource_ok else 'WAITING_FOR_MEMORY_HEADROOM');time.sleep(60)
    except BaseException as exc:
        # Only the new sessions launched by this owner are terminated. Never
        # leave an unowned curation/packing writer after a failed source fence.
        for name,process in children.items():
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=3)
                progress[name].update(status='ABORTED_WITH_OWNER',returncode=process.returncode)
        publish('CPU_PIPELINE_FAILED_REQUIRES_REVIEW',str(exc)[:500]);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--state',type=Path,required=True);main(p.parse_args())

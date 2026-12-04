#!/usr/bin/env python3
"""Detached CPU source-worker queue, with a bounded shared concurrency budget."""
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/posttrain/prepared-20261204-v1'
MAIN=ROOT/'data/posttrain/preparation-20261204-v1'
ADDON=ROOT/'data/posttrain/chinese-addon-20261204-v1'
TASKS=[('smoltalk','smoltalk',MAIN),('openr1_math','openr1_math',MAIN),
    ('openthoughts','openthoughts-v2',MAIN),('opencoder','opencoder',MAIN),
    ('ultrachat','ultrachat',MAIN),('alpaca_zh','alpaca_zh',ADDON),('belle_zh','belle_zh',ADDON),
    ('dapo_math','dapo_math',MAIN),('codeforces','codeforces',MAIN),('coig','coig-review',MAIN)]


def atomic(path,payload):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2)+'\n');os.replace(temp,path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'orchestrator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).resolve(),
        ROOT/'sft/scripts/prepare_posttrain_corpus.py',ROOT/'sft/src/yuformer_sft/governance.py']}
    while True:
        if any(hashlib.sha256(Path(p).read_bytes()).hexdigest()!=sha for p,sha in pins.items()):
            raise ValueError('posttrain worker sources changed; inspect before starting additional jobs')
        status={};running=0
        for source,name,acquisition in TASKS:
            directory=OUT/name;receipt=directory/'preparation_status.json';proc_file=directory/'process.json'
            if receipt.exists() and json.loads(receipt.read_text())['status']=='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE':
                status[source]='SOURCE_CANDIDATE_COMPLETE';continue
            if proc_file.exists():
                state=json.loads(proc_file.read_text());proc=Path('/proc')/str(state['pid'])
                if proc.exists() and (proc/'stat').read_text().split()[2]!='Z':
                    cmd=(proc/'cmdline').read_bytes().decode().replace('\0',' ')
                    if 'prepare_posttrain_corpus.py' not in cmd or f'--source-id {source}' not in cmd:
                        raise ValueError('worker PID identity mismatch')
                    status[source]='RUNNING';running+=1
                else:status[source]='FAILED_REQUIRES_REVIEW'
            else:status[source]='PENDING'
        for source,name,acquisition in TASKS:
            if running>=4:break
            if status[source]!='PENDING':continue
            manifest=json.loads((acquisition/'source_assets.lock.json').read_text())
            assets=[a for a in manifest['assets'] if a['source_id']==source]
            if not assets or not all((acquisition/'raw'/source/a['revision']/a['file']).with_name(Path(a['file']).name+'.receipt.json').exists() for a in assets):
                status[source]='WAITING_FOR_FULL_SOURCE_DOWNLOAD';continue
            directory=OUT/name;directory.mkdir(parents=True,exist_ok=True)
            log=(directory/'worker.log').open('ab')
            child=subprocess.Popen(['nice','-n','15','/opt/yuformer-torchtitan/bin/python',
                str(ROOT/'sft/scripts/prepare_posttrain_corpus.py'),'--acquisition',str(acquisition),
                '--out',str(directory),'--tokenizer',str(ROOT/'tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json'),
                '--source-id',source],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2',
                    'OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'})
            log.close()
            atomic(directory/'process.json',{'pid':child.pid,'source':source,'source_pins':pins,
                'status':'SOURCE_WORKER_STARTED_NOT_RELEASED'})
            status[source]='RUNNING';running+=1
        payload={'status':'SOURCE_WORKERS_RUNNING','updated_at':datetime.now(timezone.utc).isoformat(),
            'pid':os.getpid(),'workers':status,'max_concurrent_workers':4,'source_pins':pins,
            'scope':'Per-source structural candidates only. Global dedup/decontamination/quality and training release still pending.'}
        if all(v=='SOURCE_CANDIDATE_COMPLETE' for v in status.values()):payload['status']='ALL_SOURCE_CANDIDATES_COMPLETE_GLOBAL_MERGE_PENDING'
        elif any(v=='FAILED_REQUIRES_REVIEW' for v in status.values()):payload['status']='SOURCE_WORKER_FAILURE_REQUIRES_REVIEW'
        atomic(OUT/'orchestrator_status.json',payload)
        if payload['status']!='SOURCE_WORKERS_RUNNING':break
        time.sleep(30)


if __name__=='__main__':main()

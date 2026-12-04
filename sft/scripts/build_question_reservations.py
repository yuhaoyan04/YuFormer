#!/usr/bin/env python3
"""Seal a teacher-answer-free RL task roster before final SFT/RL curation."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'sft/src'))
from yuformer_sft.governance import stable_hash
from yuformer_sft.question_reservation import normalized_question, task_body, QuestionReservations


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        while block:=handle.read(1<<20):h.update(block)
    return h.hexdigest()


def read_questions(asset,path):
    field='text' if asset['source_id']=='mbpp_train' else 'question'
    if path.suffix=='.parquet':
        import pyarrow as pa
        import pyarrow.parquet as pq
        pa.set_cpu_count(2);pa.set_io_thread_count(2);offset=0
        for batch in pq.ParquetFile(path).iter_batches(columns=[field],batch_size=128,use_threads=False):
            for row in batch.to_pylist():yield offset,row[field];offset+=1
    elif path.suffix=='.jsonl':
        with path.open() as handle:
            for i,line in enumerate(handle):
                if line.strip():yield i,json.loads(line)[field]
    else:raise ValueError('unknown raw question format')


def main(args):
    if args.out.exists():raise ValueError('immutable task roster already exists')
    root=Path(os.environ['YUFORMER_ROOT']);config=json.loads(args.config.read_text());args.out.mkdir(parents=True)
    db=sqlite3.connect(args.out/'question_roster.sqlite');db.execute('CREATE TABLE questions(id TEXT PRIMARY KEY, source TEXT, record TEXT)')
    counts=Counter();unreservable=Counter();inputs=[];pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'sft/src/yuformer_sft/question_reservation.py']}
    rejected=(args.out/'unreservable-tasks.review.jsonl').open('x')
    for relative in config['prepared_sources']:
        directory=root/relative;state=json.loads((directory/'preparation_status.json').read_text())
        if state['status']!='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE':raise ValueError('incomplete prepared RL source')
        path=directory/'candidate_index.sqlite';before=path.stat();digest=sha(path)
        src=sqlite3.connect('file:'+str(path.resolve())+'?mode=ro',uri=True)
        for payload,holdout in src.execute('SELECT r.record,g.holdout FROM records r JOIN groups g ON r.group_id=g.id'):
            r=json.loads(payload);source=r['metadata']['source_id'];counts[source]+=1
            try:body=task_body(r)
            except ValueError as exc:
                unreservable[source]+=1
                rejected.write(json.dumps({'sample_id':r['sample_id'],'source_id':source,'decision':'review',
                    'reason':str(exc),'full_user_sha256':stable_hash(r['messages'])},sort_keys=True)+'\n');continue
            if holdout:r['split']='test'
            # Only task identity/source fields, never teacher answers/tests.
            r['messages']=[{'role':'user','content':body}]
            if r['metadata']['source_id']=='dapo_math':r['metadata']['source_id']='dapo_body'
            r['metadata']['upstream_metadata']={}
            r['metadata']['canonical_task_reference_only']=True
            db.execute('INSERT INTO questions VALUES(?,?,?)',(r['sample_id'],r['metadata']['source_id'],json.dumps(r,ensure_ascii=False,sort_keys=True)))
        src.close()
        after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('RL source database changed')
        inputs.append({'path':relative,'database_sha256':digest,'status_sha256':sha(directory/'preparation_status.json')});db.commit()
    for relative in config['raw_code_acquisitions']:
        acquisition=root/relative
        if json.loads((acquisition/'download_status.json').read_text())['status']!='VERIFIED_ALL_DOWNLOADS':raise ValueError('raw code acquisition incomplete')
        lock=json.loads((acquisition/'source_assets.lock.json').read_text())
        for asset in lock['assets']:
            if asset['kind']!='data':continue
            path=acquisition/'raw'/asset['source_id']/asset['revision']/asset['file']
            receipt=json.loads(path.with_name(path.name+'.receipt.json').read_text());before=path.stat();digest=sha(path)
            if digest!=receipt['actual_sha256']:raise ValueError('raw code asset differs from download receipt')
            for row,body in read_questions(asset,path):
                identity=stable_hash([asset['repo'],asset['revision'],asset['file'],row])
                counts[asset['source_id']]+=1
                if not isinstance(body,str) or len(normalized_question(body))<8:
                    unreservable[asset['source_id']]+=1
                    rejected.write(json.dumps({'sample_id':identity,'source_id':asset['source_id'],'decision':'review',
                        'reason':'empty/nontext/too-short raw task body'},sort_keys=True)+'\n');continue
                question_hash=stable_hash(' '.join(body.split()));ratio=int(question_hash[:12],16)%1000
                split='test' if 'validation-' in asset['file'] else ('validation' if ratio<5 else ('test' if ratio<10 else 'train'))
                r={'sample_id':identity,'split':split,'source':asset['repo'],'source_revision':asset['revision'],
                    'license':asset['license'],'messages':[{'role':'user','content':body}],
                    'metadata':{'source_id':asset['source_id'],'source_file':asset['file'],'source_row':row,
                        'source_asset_sha256':digest,'use':'rl_code','task':'code','upstream_metadata':{},'canonical_task_reference_only':True}}
                db.execute('INSERT INTO questions VALUES(?,?,?)',(identity,asset['source_id'],json.dumps(r,ensure_ascii=False,sort_keys=True)))
            after=path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('raw question asset changed')
            inputs.append({'path':str(path.relative_to(root)),'sha256':digest});db.commit()
    aliases=0
    for relative in config['prepared_code_aliases']:
        path=root/relative/'candidate_index.sqlite';status=root/relative/'preparation_status.json'
        if json.loads(status.read_text())['status']!='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE':raise ValueError('code alias source incomplete')
        src=sqlite3.connect('file:'+str(path.resolve())+'?mode=ro',uri=True)
        for payload,holdout in src.execute('SELECT r.record,g.holdout FROM records r JOIN groups g ON r.group_id=g.id'):
            record=json.loads(payload);found=db.execute('SELECT record FROM questions WHERE id=?',(record['sample_id'],)).fetchone()
            if not found:
                rejected.write(json.dumps({'sample_id':record['sample_id'],'source_id':record['metadata']['source_id'],
                    'decision':'review','reason':'prepared code alias has no reservable raw task body'},sort_keys=True)+'\n');continue
            r=json.loads(found[0]);order={'train':0,'validation':1,'test':2}
            r['split']=max([r['split'],'test' if holdout else record['split']],key=order.get)
            db.execute('UPDATE questions SET record=? WHERE id=?',(json.dumps(r,ensure_ascii=False,sort_keys=True),record['sample_id']));aliases+=1
        src.close();inputs.append({'path':relative,'database_sha256':sha(path),'status_sha256':sha(status)});db.commit()
    output=args.out/'questions.reference-only.jsonl'
    with output.open('x') as handle:
        for payload, in db.execute('SELECT record FROM questions ORDER BY id'):handle.write(payload+'\n')
        handle.flush();os.fsync(handle.fileno())
    db.close();rejected.close()
    with output.open() as handle:index=QuestionReservations(json.loads(line) for line in handle)
    if any(sha(ROOT/p)!=v for p,v in pins.items()):raise ValueError('reservation code changed while building')
    status={'status':'PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE','checked_at':datetime.now(timezone.utc).isoformat(),
        'config_sha256':sha(args.config),'source_pins':pins,'counts':dict(counts),'unreservable_counts':dict(unreservable),'prepared_code_split_aliases':aliases,
        'unique_canonical_tasks':len(index.groups),'canonical_alias_count':index.aliases,'inputs':inputs,
        'output':{'file':output.name,'sha256':sha(output),'bytes':output.stat().st_size},
        'unreservable_audit':{'file':'unreservable-tasks.review.jsonl','sha256':sha(args.out/'unreservable-tasks.review.jsonl')},
        'scope':'All configured rows accounted as reserved or explicitly unreservable/review. Unreservable tasks cannot enter RL training. Includes uncalibrated code tasks; raw references are NEVER training records. Final SFT cross-match/semantic near-duplicate review and finished TACO calibrated aliases remain required.'}
    (args.out/'reservation_status.json').write_text(json.dumps(status,ensure_ascii=False,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in status.items() if k not in ('inputs','source_pins')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())

#!/usr/bin/env python3
"""Immutable global structural pool; all selected sources must be complete first."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'sft/src'))
from yuformer_sft.decontamination import BenchmarkIndex, benchmark_rows, question
from yuformer_sft.global_corpus import (initialize, ingest, inspect_record, emit,
    ingest_family_fences, SOURCE_FAMILY_FENCE_SCHEMA)
from yuformer_sft.packing import encode_chat
from yuformer_sft.source_lineage import implementation_closure, add_lineage, validate_embedded, status_upstream
from yuformer_sft.asset_shards import (resolve_sharded_source, VerifiedShardSource,
    source_wide_rows, AssetShardError)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        while piece:=handle.read(1<<20):h.update(piece)
    return h.hexdigest()


def atomic(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n');os.replace(temp,path)


def main(args):
    lineage_stage = "global_merge"
    lineage_start = implementation_closure(ROOT, lineage_stage)
    if args.out.exists():raise ValueError('immutable output already exists; use a new attempt')
    config=json.loads(args.config.read_text())
    from tokenizers import Tokenizer
    tokenizer_path=Path(os.environ['YUFORMER_ROOT'])/config['tokenizer']
    tokenizer=Tokenizer.from_file(str(tokenizer_path));tokenizer_sha=sha(tokenizer_path)
    sources=[];parent_refs=[]
    has_shards=any('asset_shards' in entry for entry in config['sources'])
    logical_claims=set()
    for entry in config['sources']:
        if 'asset_shards' in entry:
            key=(entry['asset_shards']['source_lock_sha256'],entry['source_id'])
            if key in logical_claims:raise AssetShardError('E_ASSET_SHARD_DUPLICATE_LOGICAL_SOURCE')
            logical_claims.add(key)
            verified,refs=resolve_sharded_source(entry,Path(os.environ['YUFORMER_ROOT']),tokenizer_sha,
                validate_status=lambda status,stage:validate_embedded(ROOT,status,expected_stage=stage),
                upstream_ref=status_upstream,sha_file=sha)
            sources.append((entry,None,verified));parent_refs.extend(refs)
            continue
        directory=Path(os.environ['YUFORMER_ROOT'])/entry['directory']
        status_path=directory/'preparation_status.json';status_raw=status_path.read_bytes();status=json.loads(status_raw)
        if status['status']!='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE':
            raise ValueError('selected source not complete: '+entry['id'])
        stage=entry.get('lineage_stage')
        if stage not in ('source_prepare','rl_source_prepare','infinity_source_prepare'):
            raise ValueError('merge config must explicitly pin each source lineage_stage')
        if status.get('lineage',{}).get('stage')!=stage:
            raise ValueError('selected source lineage differs from configured stage')
        validate_embedded(ROOT,status,expected_stage=stage)
        if status.get('family_fence_schema')!=SOURCE_FAMILY_FENCE_SCHEMA:
            raise ValueError('source family fence generation missing; rebuild from original source')
        parent_refs.append(status_upstream(stage,entry['id'],str(Path(entry['directory'])/'preparation_status.json'),status_raw,status))
        if status['tokenizer_sha256']!=tokenizer_sha:raise ValueError('source tokenizer differs from final tokenizer')
        if has_shards:
            for source_id in status.get('sources',{}):
                key=(status['source_lock_sha256'],source_id)
                if key in logical_claims:raise AssetShardError('E_ASSET_SHARD_DUPLICATE_LOGICAL_SOURCE')
                logical_claims.add(key)
        sources.append((entry,directory,status))
    references=[];benchmarks=[]
    for relative in config['benchmark_acquisitions']:
        directory=Path(os.environ['YUFORMER_ROOT'])/relative
        if json.loads((directory/'download_status.json').read_text())['status']!='VERIFIED_ALL_DOWNLOADS':
            raise ValueError('benchmark download incomplete')
        lock=json.loads((directory/'source_assets.lock.json').read_text())
        for asset in lock['assets']:
            if asset['kind']!='data':continue
            path=directory/'raw'/asset['source_id']/asset['revision']/asset['file']
            receipt=json.loads(path.with_name(path.name+'.receipt.json').read_text())
            if sha(path)!=receipt['actual_sha256']:raise ValueError('benchmark asset changed')
            benchmarks.append({'source':asset['source_id'],'file':asset['file'],'sha256':receipt['actual_sha256']})
            for row_id,row in benchmark_rows(asset['source_id'],path):
                references.append((f"{asset['source_id']}:{asset['file']}:{row_id}",asset['source_id'],question(asset['source_id'],row)))
    index=BenchmarkIndex(references)
    args.out.mkdir(parents=True)
    db=sqlite3.connect(args.out/'global_index.sqlite');initialize(db)
    started=datetime.now(timezone.utc).isoformat();counts=Counter();source_counts=Counter()
    pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'sft/src/yuformer_sft/global_corpus.py',ROOT/'sft/src/yuformer_sft/decontamination.py']}
    status={'status':'BUILDING_GLOBAL_CANDIDATE','started_at':started,'config_sha256':sha(args.config),
        'source_pins':pins,'tokenizer_sha256':tokenizer_sha,'benchmark_counts':dict(index.counts),'benchmark_assets':benchmarks,'sources':[]}
    def consume(entry,group_rows,family_rows,record_rows):
        for group,holdout,rl in group_rows:
            db.execute('INSERT INTO groups VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET holdout=max(holdout,excluded.holdout),rl=max(rl,excluded.rl)',(group,holdout,rl))
        ingest_family_fences(db,family_rows)
        for serialized,holdout,rl,prepared_directory in record_rows:
            record=inspect_record(json.loads(serialized),index)
            if record['metadata']['global_governance']['transformations']:
                encoded=encode_chat(record['messages'],tokenizer);n=len(encoded.input_ids)
                record['metadata'].update(token_count=n,assistant_target_tokens=sum(v!=-100 for v in encoded.labels[1:]),
                    length_bucket='le8k' if n<=8192 else ('8k_32k' if n<=32768 else 'over32k'))
            # External verifier paths are resolved relative to this immutable source attempt.
            record['metadata']['prepared_source_directory']=str(prepared_directory.relative_to(Path(os.environ['YUFORMER_ROOT'])))
            duplicate=ingest(db,record,holdout=bool(holdout),reserved_rl=bool(rl))
            counts['input_unique_records']+=1;counts['cross_source_exact_dialogue_duplicates']+=int(duplicate);source_counts[entry['id']]+=1
            if counts['input_unique_records']%1000==0:
                db.commit()
                atomic(args.out/'merge_status.json',{**status,'updated_at':datetime.now(timezone.utc).isoformat(),'counts':dict(counts),'source_counts':dict(source_counts)})
                for line in Path('/proc/self/status').read_text().splitlines():
                    if line.startswith('VmRSS:') and int(line.split()[1])>8*1024**2:raise MemoryError('global merge exceeds8GiB RSS')
    for entry,directory,source_status in sources:
        if type(source_status) is VerifiedShardSource:
            with source_wide_rows(source_status,args.out,sha_file=sha) as (group_rows,family_rows,record_rows,metadata):
                consume(entry,group_rows,family_rows,record_rows)
                db.commit();status['sources'].extend(metadata)
            continue
        source_db=directory/'candidate_index.sqlite';before=source_db.stat()
        source_db_sha=sha(source_db)
        src=sqlite3.connect('file:'+str((directory/'candidate_index.sqlite').resolve())+'?mode=ro',uri=True)
        query='SELECT r.record,g.holdout,g.rl FROM records r JOIN groups g ON r.group_id=g.id ORDER BY r.id'
        consume(entry,src.execute('SELECT id,holdout,rl FROM groups'),
                src.execute('SELECT id,split,rl FROM family_fences'),
                ((serialized,holdout,rl,directory) for serialized,holdout,rl in src.execute(query)))
        src.close();db.commit()
        after=source_db.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('source database changed while merging')
        status['sources'].append({'id':entry['id'],'status_sha256':sha(directory/'preparation_status.json'),
            'source_lock_sha256':source_status['source_lock_sha256'],'candidate_database_sha256':source_db_sha,
            'rows':source_status['counts']['source_rows']})
    outputs={};output_counts=Counter();reasons=Counter();cohorts=Counter();tokens=Counter()
    for record in emit(db):
        meta=record['metadata'];branch='rl' if meta['use'].startswith('rl_') else 'sft'
        key=f"{branch}.{record['split']}.{meta['quality']['decision']}"
        if key not in outputs:outputs[key]=(args.out/(key+'.jsonl')).open('x')
        outputs[key].write(json.dumps(record,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
        output_counts[key]+=1;tokens[key]+=meta.get('token_count',0);reasons.update(meta['quality']['reasons'])
        cohorts[f"{key}/{meta['source_id']}/{meta['task']}/{meta['language']}/{meta.get('length_bucket','unknown')}"]+=1
    for handle in outputs.values():handle.close()
    db.close()
    if any(sha(ROOT/p)!=digest for p,digest in pins.items()):raise ValueError('merge code changed during run; no final status')
    status.update(status='GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE',updated_at=datetime.now(timezone.utc).isoformat(),
        counts=dict(counts),source_counts=dict(source_counts),cohorts=dict(cohorts),reasons=dict(reasons),
        outputs={key:{'file':key+'.jsonl','rows':output_counts[key],'serialized_chat_tokens':tokens[key],
            'sha256':sha(args.out/(key+'.jsonl'))} for key in outputs},
        remaining_gates=['independent semantic quality/content review and mixture selection',
            'near duplicates beyond NFKC whitespace variants and three-of-four benchmark anchors',
            'local code reward gold calibration and adversarial grader tests',
            'final packed release identity and full-size GPU/distributed training qualification'])
    add_lineage(ROOT, 'global_merge', status, lineage_start, input_bindings=[{'name':'merge_config','sha256':sha(args.config)},{'name':'tokenizer','sha256':tokenizer_sha},{'name':'benchmark_assets','sha256':hashlib.sha256(json.dumps(benchmarks,sort_keys=True,separators=(',',':')).encode()).hexdigest()}],upstream_statuses=parent_refs)
    atomic(args.out/'merge_status.json',status)
    print(json.dumps({'status':status['status'],'counts':dict(counts),'outputs':status['outputs']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())

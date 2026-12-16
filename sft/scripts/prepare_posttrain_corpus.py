#!/usr/bin/env python3
"""Stream verified source files into a disk-deduplicated candidate corpus.

Structural preparation never claims semantic correctness, decontamination or a
production training release. Every rejection keeps source identity and reason.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'sft/src'))
from yuformer_sft.governance import adapt, quality, stable_hash
from yuformer_sft.packing import encode_chat
from yuformer_sft.source_lineage import implementation_closure, add_lineage




class SourceIdentityConflict(RuntimeError):
    """A stable sample identity was reused for different record content."""


def _abort_source_identity_conflict(db, rejects, code):
    """Close this owned partial attempt before surfacing a fatal identity error."""
    try:
        db.rollback()
    finally:
        try:
            rejects.close()
        finally:
            db.close()
    raise SourceIdentityConflict(code)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()


def atomic(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    os.replace(temp,path)


def source_rows(path):
    if path.suffix=='.parquet':
        import pyarrow as pa
        import pyarrow.parquet as pq
        pa.set_cpu_count(2);pa.set_io_thread_count(2)
        offset=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16,use_threads=False):
            for row in batch.to_pylist(): yield offset,row;offset+=1
    elif path.suffix=='.jsonl':
        with path.open() as handle:
            for i,line in enumerate(handle):
                if line.strip(): yield i,json.loads(line)
    elif path.suffix=='.json':
        yield from json_records(path)
    else: raise ValueError('unqualified source file format')


def json_records(path):
    decoder=json.JSONDecoder()
    with path.open(encoding='utf-8-sig') as handle:
        buffer=handle.read(1<<20);eof=False;index=0;after_value=False
        def ensure():
            nonlocal buffer,eof
            buffer=buffer.lstrip()
            while not buffer and not eof:
                piece=handle.read(1<<20);eof=not piece;buffer+=piece;buffer=buffer.lstrip()
        ensure();array=buffer.startswith('[')
        if array:buffer=buffer[1:]
        while True:
            ensure()
            if array and buffer.startswith(']'):
                buffer=buffer[1:];ensure()
                if buffer:raise ValueError('trailing JSON after array')
                return
            if array and after_value:
                if not buffer.startswith(','):raise ValueError('missing JSON array delimiter or closing bracket')
                buffer=buffer[1:];ensure()
                if buffer.startswith(']'):raise ValueError('trailing comma in JSON array')
            if not buffer:
                if array:raise ValueError('unterminated JSON array')
                return
            while True:
                try:value,end=decoder.raw_decode(buffer);break
                except json.JSONDecodeError:
                    if eof:raise ValueError('incomplete JSON record')
                    piece=handle.read(1<<20);eof=not piece;buffer+=piece
                    if len(buffer.encode())>8<<20:raise ValueError('single JSON record exceeds8MiB budget')
            if not isinstance(value,dict):raise ValueError('posttrain JSON record must be an object')
            yield index,value;index+=1;buffer=buffer[end:];after_value=True


def main(args):
    lineage_stage = getattr(args, "lineage_stage", "source_prepare")
    lineage_start = implementation_closure(ROOT, lineage_stage)
    from tokenizers import Tokenizer
    os.environ['TOKENIZERS_PARALLELISM']='false'
    raw=json.loads((args.acquisition/'source_assets.lock.json').read_text())
    state=json.loads((args.acquisition/'download_status.json').read_text())
    selected=[a for a in raw['assets'] if not args.source_id or a['source_id']==args.source_id]
    if not selected:raise ValueError('source selection contains no assets')
    if not args.source_id and state['status']!='VERIFIED_ALL_DOWNLOADS':
        raise ValueError('acquisition incomplete; do not count missing shards as success')
    # Explicit per-source preparation is allowed once its ENTIRE pinned roster
    # is present, even while unrelated sources download. Global split/dedup and
    # contamination gates remain pending until a later cross-source merge.
    for a in selected:
        source_path=args.acquisition/'raw'/a['source_id']/a['revision']/a['file']
        if not source_path.is_file() or not source_path.with_name(source_path.name+'.receipt.json').is_file():
            raise ValueError('selected source has missing assets: '+a['source_id']+'/'+a['file'])
    args.out.mkdir(parents=True,exist_ok=True)
    db_path=args.out/'candidate_index.sqlite'
    if db_path.exists(): raise ValueError('output exists; resume needs source/transaction qualification, use a new attempt directory')
    db=sqlite3.connect(db_path)
    db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA cache_size=-65536;
      CREATE TABLE groups(id TEXT PRIMARY KEY, holdout INTEGER NOT NULL, rl INTEGER NOT NULL);
      CREATE TABLE records(id TEXT PRIMARY KEY, dialogue TEXT UNIQUE, group_id TEXT, decision TEXT, task TEXT, language TEXT, token_count INTEGER, record TEXT);
      CREATE INDEX record_group ON records(group_id);
      CREATE TABLE completed_assets(path TEXT PRIMARY KEY, sha TEXT, rows INTEGER);
    ''')
    tokenizer=Tokenizer.from_file(str(args.tokenizer))
    stats=Counter();sources=Counter();reasons=Counter();verified_assets=[]
    status={'status':'BUILDING_STRUCTURAL_CANDIDATE','started_at':datetime.now(timezone.utc).isoformat(),
            'source_lock_sha256':sha(args.acquisition/'source_assets.lock.json'),'tokenizer_sha256':sha(args.tokenizer)}
    rejects=(args.out/'decisions.jsonl').open('w')
    for asset in selected:
        if asset['kind']!='data':continue
        path=args.acquisition/'raw'/asset['source_id']/asset['revision']/asset['file']
        receipt=json.loads(path.with_name(path.name+'.receipt.json').read_text())
        if receipt['status']!='VERIFIED_DOWNLOAD' or receipt['revision']!=asset['revision'] or path.stat().st_size!=asset['bytes']:
            raise ValueError('download receipt/file geometry mismatch')
        digest=sha(path)
        verified_assets.append({'source_id':asset['source_id'],'revision':asset['revision'],'file':asset['file'],'sha256':digest,'bytes':path.stat().st_size})
        if digest!=receipt['actual_sha256'] or (asset['sha256'] and digest!=asset['sha256']):raise ValueError('source file changed')
        rows=0
        for i,row in source_rows(path):
            rows+=1;stats['source_rows']+=1;sources[asset['source_id']]+=1
            try:
                if asset['source_id']=='codeforces':
                    # Large tests/checkers remain external, content-addressed
                    # assets; JSONL metadata stores references, never code to run.
                    row=dict(row)
                    for field in ('official_tests','generated_tests','generated_checker','editorial'):
                        if row.get(field) is None:continue
                        payload=json.dumps(row[field],ensure_ascii=False,sort_keys=True,allow_nan=False).encode()
                        identity=hashlib.sha256(payload).hexdigest()
                        blob=args.out/'verifier_assets'/identity[:2]/(identity+'.json')
                        blob.parent.mkdir(parents=True,exist_ok=True)
                        if not blob.exists():
                            with blob.open('xb') as handle:handle.write(payload)
                        row[field]={'artifact_sha256':identity,'bytes':len(payload),'path':str(blob.relative_to(args.out)),
                                    'status':'UPSTREAM_ASSET_NOT_EXECUTED_OR_LOCALLY_VERIFIED'}
                record=adapt(row,{**asset,'actual_sha256':digest},i)
                decision,why=quality(record)
                if decision!='drop':
                    if record['metadata']['use'].startswith('rl_'):
                        n=len(tokenizer.encode('\n'.join(m['content'] for m in record['messages'])).ids)
                        supervised=0
                    else:
                        encoded=encode_chat(record['messages'],tokenizer)
                        n=len(encoded.input_ids);supervised=sum(v!=-100 for v in encoded.labels[1:])
                        if not supervised:decision,why='drop',['no_shifted_assistant_targets']
                    record['metadata'].update(token_count=n,assistant_target_tokens=supervised,
                        length_bucket='le8k' if n<=8192 else ('8k_32k' if n<=32768 else 'over32k'))
                    if n>32768:decision,why='review',why+['over32k_no_truncation']
                else:n=0
                record['metadata']['quality'].update(decision=decision,reasons=why)
                group=record['metadata']['prompt_group_id']
                holdout=int(record['metadata']['upstream_split']=='test')
                is_rl=int(record['metadata']['use'].startswith('rl_'))
                db.execute('INSERT INTO groups VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET holdout=max(holdout,excluded.holdout),rl=max(rl,excluded.rl)',(group,holdout,is_rl))
                if decision!='drop':
                    dialogue=stable_hash(record['messages'])
                    serialized=json.dumps(record,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))
                    by_id=db.execute('SELECT dialogue,record FROM records WHERE id=?',(record['sample_id'],)).fetchone()
                    if by_id is not None:
                        if by_id[0]!=dialogue or by_id[1]!=serialized:
                            _abort_source_identity_conflict(db,rejects,'E_SOURCE_SAMPLE_ID_CONTENT_CONFLICT')
                        stats['exact_dialogue_duplicate']+=1
                    else:
                        by_dialogue=db.execute('SELECT record FROM records WHERE dialogue=?',(dialogue,)).fetchone()
                        if by_dialogue is not None:
                            prior=json.loads(by_dialogue[0])
                            if prior.get('messages')!=record['messages']:
                                _abort_source_identity_conflict(db,rejects,'E_SOURCE_DIALOGUE_HASH_COLLISION')
                            stats['exact_dialogue_duplicate']+=1
                        else:
                            db.execute('INSERT INTO records VALUES(?,?,?,?,?,?,?,?)',(record['sample_id'],dialogue,group,decision,record['metadata']['task'],record['metadata']['language'],n,serialized))
                            stats['indexed_'+decision]+=1
                stats['decision_'+decision]+=1;reasons.update(why)
                if why:rejects.write(json.dumps({'source':asset['source_id'],'file':asset['file'],'row':i,'decision':decision,'reasons':why})+'\n')
            except (KeyError,ValueError,TypeError) as exc:
                stats['adapter_review']+=1;reasons['source_adapter_or_record_error']+=1
                rejects.write(json.dumps({'source':asset['source_id'],'file':asset['file'],'row':i,'decision':'review','error':str(exc)[:600]})+'\n')
            if stats['source_rows']%1000==0:
                for line in Path('/proc/self/status').read_text().splitlines():
                    if line.startswith('VmRSS:') and int(line.split()[1])>8*1024**2:
                        raise MemoryError('posttrain worker exceeds8GiB RSS budget; no release issued')
                db.commit();rejects.flush();atomic(args.out/'preparation_status.json',{**status,'updated_at':datetime.now(timezone.utc).isoformat(),'counts':dict(stats),'sources':dict(sources),'current_asset':asset['file']})
        if rows==0:raise ValueError('selected source file contained no records')
        db.execute('INSERT INTO completed_assets VALUES(?,?,?)',(str(path),digest,rows));db.commit()
    rejects.close()
    outputs={};out_counts=Counter()
    for row in db.execute('SELECT r.record,g.holdout,g.rl,r.decision FROM records r JOIN groups g ON r.group_id=g.id ORDER BY r.id'):
        record=json.loads(row[0]);holdout,has_rl,decision=row[1:]
        is_rl=record['metadata']['use'].startswith('rl_')
        if holdout:record['split']='test'
        # Prevent a prompt reserved for RL from first leaking its reference SFT answer.
        if has_rl and not is_rl and record['split']=='train':
            decision='review';record['metadata']['quality']['reasons'].append('prompt_reserved_for_rl')
        record['metadata']['quality']['decision']=decision
        branch='rl' if is_rl else 'sft'
        key=f"{branch}.{record['split']}.{decision}"
        if key not in outputs:outputs[key]=(args.out/(key+'.jsonl')).open('w')
        outputs[key].write(json.dumps(record,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n');out_counts[key]+=1
    for f in outputs.values():f.close()
    db.close()
    status.update(status='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE',updated_at=datetime.now(timezone.utc).isoformat(),counts=dict(stats),sources=dict(sources),reasons=dict(reasons),outputs={k:{'rows':out_counts[k],'file':k+'.jsonl','sha256':sha(args.out/(k+'.jsonl'))} for k in outputs},
        source_selection=args.source_id or 'ALL_PINNED_SOURCES',
        remaining_gates=['cross-source global prompt split protection/dedup and SFT/RL separation','semantic answer correctness/local verifiers','public benchmark decontamination including near duplicates','independent content review and source/license scope','actual packed training and resume qualifications'],
        scope='Full selected source assets processed; exact dialogue dedup and normalized prompt-group split protection. No claim of semantic quality, near dedup, certified contamination freedom or full production readiness.')
    add_lineage(ROOT, lineage_stage, status, lineage_start, input_bindings=[{'name':'source_lock','sha256':sha(args.acquisition/'source_assets.lock.json')},{'name':'download_status','sha256':sha(args.acquisition/'download_status.json')},{'name':'tokenizer','sha256':sha(args.tokenizer)},{'name':'verified_asset_set','sha256':hashlib.sha256(json.dumps(verified_assets,sort_keys=True,separators=(',',':')).encode()).hexdigest()}])
    atomic(args.out/'preparation_status.json',status);print(json.dumps(status,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--acquisition',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--source-id');main(p.parse_args())

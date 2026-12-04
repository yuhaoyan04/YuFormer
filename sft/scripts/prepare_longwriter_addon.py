#!/usr/bin/env python3
"""Independent, pinned long-output source adapter; no training release."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'sft/src'),str(ROOT/'sft/scripts')]
from prepare_posttrain_corpus import source_rows, sha, atomic
from yuformer_sft.governance import canonical_messages, normalized_prompt, stable_hash, classify, quality
from yuformer_sft.packing import encode_chat

REPO='zai-org/LongWriter-6k'
REVISION='0db15c0624f19d63e2efe1021595af933cc5b6cc'


def validate_asset(asset):
    if (asset['source_id'],asset['repo'],asset['revision'],asset['license'])!=('longwriter',REPO,REVISION,'apache-2.0'):
        raise ValueError('unqualified longwriter source identity/license')


def adapt_longwriter(raw,asset,row):
    validate_asset(asset)
    messages=canonical_messages(raw['messages'])
    if [m['role'] for m in messages]!=['user','assistant']:raise ValueError('unexpected longwriter dialogue geometry')
    allowed={'role','content','reasoning_content'}
    if any(set(m)-allowed for m in raw['messages']):raise ValueError('unqualified source message fields')
    prompt=next(m['content'] for m in normalized_prompt(messages) if m['role']=='user')
    group=stable_hash(prompt);bucket=int(group[:12],16)%1000
    split='validation' if bucket<5 else ('test' if bucket<10 else 'train')
    return {'schema_version':'yuformer-posttrain-v1','sample_id':stable_hash([REPO,REVISION,asset['file'],row]),
        'source':REPO,'source_revision':REVISION,'license':'apache-2.0','split':split,'messages':messages,
        'metadata':{'source_id':'longwriter','source_file':asset['file'],'source_row':row,
            'source_asset_sha256':asset['actual_sha256'],'upstream_split':'train','prompt_group_id':group,
            'task':classify(messages,'longwriter',raw),
            'language':'zh' if sum('\u4e00'<=c<='\u9fff' for m in messages for c in m['content'])>=20 else 'en_or_other',
            'use':'sft_bilingual','source_declared_use':asset['use'],
            'adapter_transformations':['canonical_messages_v1','source_purpose_to_canonical_sft_bilingual'],
            'upstream_metadata':{k:v for k,v in raw.items() if k!='messages'},
            'quality':{'decision':'candidate','reasons':[],'answer_verification':'NOT_LOCALLY_VERIFIED',
                'classification':'SOURCE_OR_RULE_NOT_LEARNED_CLASSIFIER'}}}


def source_quality(record):
    decision,reasons=quality(record)
    # Character length alone cannot judge Chinese instruction validity. Keep
    # ambiguous short prompts for review without promoting them to candidates.
    if decision=='drop' and set(reasons)=={'too_short_prompt'}:
        return 'review',['short_prompt_requires_language_context_review']
    return decision,reasons


def main(args):
    from tokenizers import Tokenizer
    if args.out.exists():raise ValueError('immutable preparation attempt already exists')
    parent=json.loads((args.acquisition/'download_status.json').read_text())
    if parent['status']!='VERIFIED_ALL_DOWNLOADS':raise ValueError('source acquisition incomplete')
    lock_path=args.acquisition/'source_assets.lock.json';lock=json.loads(lock_path.read_text())
    selected=[a for a in lock['assets'] if a['kind']=='data']
    if len(selected)!=1 or selected[0]['file']!='long.jsonl':raise ValueError('unexpected source roster')
    asset=selected[0];validate_asset(asset)
    path=args.acquisition/'raw'/asset['source_id']/asset['revision']/asset['file']
    receipt=json.loads(path.with_name(path.name+'.receipt.json').read_text());digest=sha(path)
    if (path.is_symlink() or receipt['status']!='VERIFIED_DOWNLOAD' or path.stat().st_size!=asset['bytes']
            or receipt['revision']!=asset['revision'] or receipt['source_id']!=asset['source_id']
            or digest!=asset['sha256'] or digest!=receipt['actual_sha256']):raise ValueError('source asset changed')
    pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'sft/scripts/prepare_posttrain_corpus.py',
        *sorted((ROOT/'sft/src/yuformer_sft').glob('*.py'))]}
    args.out.mkdir(parents=True);owner=(args.out/'source.lock').open('x');fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tokenizer=Tokenizer.from_file(str(args.tokenizer));stats=Counter();reasons=Counter();targets=Counter()
    status={'status':'BUILDING_STRUCTURAL_CANDIDATE','started_at':datetime.now(timezone.utc).isoformat(),
        'source_lock_sha256':sha(lock_path),'tokenizer_sha256':sha(args.tokenizer),'source_pins':pins,
        'scope':'Independent source adapter; over32K remains review. No full-pool benchmark, semantic or training admission.'}
    db=sqlite3.connect(args.out/'candidate_index.sqlite')
    db.executescript('''PRAGMA journal_mode=WAL;PRAGMA synchronous=FULL;PRAGMA cache_size=-32768;
        CREATE TABLE groups(id TEXT PRIMARY KEY,holdout INTEGER,rl INTEGER);
        CREATE TABLE records(id TEXT PRIMARY KEY,dialogue TEXT UNIQUE,group_id TEXT,decision TEXT,task TEXT,language TEXT,token_count INTEGER,record TEXT);
        CREATE TABLE completed_assets(path TEXT PRIMARY KEY,sha TEXT,rows INTEGER);''')
    with (args.out/'decisions.jsonl').open('x') as decisions:
        for index,raw in source_rows(path):
            stats['source_rows']+=1
            try:
                r=adapt_longwriter(raw,{**asset,'actual_sha256':digest},index);m=r['metadata'];decision,why=source_quality(r)
                encoded=encode_chat(r['messages'],tokenizer) if decision!='drop' else None
                n=len(encoded.input_ids) if encoded else 0;count=sum(t!=-100 for t in encoded.labels[1:]) if encoded else 0
                if decision!='drop' and not count:decision='drop';why.append('no_shifted_assistant_targets')
                if n>32768 and decision!='drop':decision='review';why.append('over32k_no_truncation')
                m.update(token_count=n,assistant_target_tokens=count,length_bucket='le8k' if n<=8192 else ('8k_32k' if n<=32768 else 'over32k'))
                m['quality'].update(decision=decision,reasons=why)
                serialized=json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
                if decision!='drop':
                    group=m['prompt_group_id']
                    db.execute('INSERT OR IGNORE INTO groups VALUES(?,0,0)',(group,))
                    before=db.total_changes
                    db.execute('INSERT OR IGNORE INTO records VALUES(?,?,?,?,?,?,?,?)',(r['sample_id'],stable_hash(r['messages']),group,
                        decision,m['task'],m['language'],n,serialized))
                    if db.total_changes==before:stats['exact_dialogue_duplicate']+=1
                    else:stats['indexed_'+decision]+=1;targets[decision+'/'+m['language']]+=count
                stats['decision_'+decision]+=1;reasons.update(why)
                if why:decisions.write(json.dumps({'row':index,'decision':decision,'reasons':why})+'\n')
            except (KeyError,ValueError,TypeError) as exc:
                stats['decision_review']+=1;stats['adapter_review']+=1;reasons['source_adapter_or_record_error']+=1
                decisions.write(json.dumps({'row':index,'decision':'review','reason':'source_adapter_or_record_error',
                    'exception_type':type(exc).__name__})+'\n')
            if stats['source_rows']%100==0:
                db.commit();decisions.flush();atomic(args.out/'preparation_status.json',{**status,'updated_at':datetime.now(timezone.utc).isoformat(),'counts':dict(stats)})
                for line in Path('/proc/self/status').read_text().splitlines():
                    if line.startswith('VmRSS:') and int(line.split()[1])>8*1024**2:raise MemoryError('source worker exceeds8GiB RSS budget')
        decisions.flush();os.fsync(decisions.fileno())
    if not stats['source_rows']:raise ValueError('empty longwriter data')
    db.execute('INSERT INTO completed_assets VALUES(?,?,?)',(str(path),digest,stats['source_rows']));db.commit()
    handles={};counts=Counter()
    for payload, in db.execute('SELECT record FROM records ORDER BY id'):
        r=json.loads(payload);key='sft.'+r['split']+'.'+r['metadata']['quality']['decision']
        if key not in handles:handles[key]=(args.out/(key+'.jsonl')).open('x')
        handles[key].write(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n');counts[key]+=1
    for h in handles.values():h.flush();os.fsync(h.fileno());h.close()
    db.close()
    if any(sha(ROOT/p)!=v for p,v in pins.items()):raise ValueError('source implementation changed during preparation')
    if sha(args.tokenizer)!=status['tokenizer_sha256'] or sha(lock_path)!=status['source_lock_sha256']:raise ValueError('source/tokenizer contract changed')
    status.update(status='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE',updated_at=datetime.now(timezone.utc).isoformat(),
        counts=dict(stats),sources={'longwriter':stats['source_rows']},reasons=dict(reasons),assistant_targets=dict(targets),
        outputs={k:{'file':k+'.jsonl','rows':counts[k],'sha256':sha(args.out/(k+'.jsonl'))} for k in handles},
        remaining_gates=['global canonical split/benchmark/RL reservation','semantic/content and broader near duplicates',
            'final tokenizer length and token-mixture/curriculum qualification','actual packed GPU SFT and recovery'])
    atomic(args.out/'preparation_status.json',status);print(json.dumps({'status':status['status'],'counts':dict(stats),'assistant_targets':dict(targets)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--acquisition',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--tokenizer',type=Path,required=True);main(p.parse_args())

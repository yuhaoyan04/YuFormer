#!/usr/bin/env python3
"""Build code-RL prompts only after isolated gold and negative-control calibration."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'rl/src'),str(ROOT/'sft/src'),str(ROOT/'sft/scripts')]
from yuformer_rl.verifiers import grade_stdio, grade_literal_calls, literal_call_cases, validate_stdio_tests
from yuformer_sft.governance import stable_hash
from yuformer_sft.global_corpus import record_family_fence, SOURCE_FAMILY_FENCE_SCHEMA
from yuformer_sft.packing import REQUIRED_SPECIAL_TOKENS
from prepare_posttrain_corpus import source_rows
from yuformer_sft.source_lineage import implementation_closure, add_lineage


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        while block:=handle.read(1<<20):h.update(block)
    return h.hexdigest()


def atomic(path,value):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n');os.replace(temp,path)


def calibrate(job):
    asset,index,row=job
    source=asset['source_id'];reasons=[];trials=[];negative=[];bundle={};kind='unknown';prompt=''
    try:
        raw_prompt=row.get('question',row.get('text',''))
        if not isinstance(raw_prompt,str) or len(raw_prompt.encode())>1<<20 or not raw_prompt.strip():raise ValueError('invalid/overbudget code prompt')
        if any(t in raw_prompt for t in REQUIRED_SPECIAL_TOKENS) or '\x00' in raw_prompt or '\ufffd' in raw_prompt:raise ValueError('control token or invalid text in raw prompt')
        if source in ('apps_train','taco_train'):
            prompt=row['question']+'\n\n'+row.get('starter_code','')
            data=json.loads(row['input_output']);golds=json.loads(row['solutions'])
            if data.get('fn_name'):raise ValueError('APPS function-call task needs a separate adapter')
            inputs,outputs=data['inputs'],data['outputs']
            if len(inputs)!=len(outputs):raise ValueError('test input/output length mismatch')
            tests=[{'input':a,'output':b} for a,b in zip(inputs,outputs)];validate_stdio_tests(tests)
            kind='isolated_python_stdio_whitespace_v1';bundle={'kind':kind,'tests':tests,
                'reference_solutions':golds[:3],'upstream_reference_solution_count':len(golds)}
            grade=lambda code:grade_stdio(code,tests,wall_seconds=3,total_wall_seconds=120)
            controls=["raise SystemExit(0)","print('')",'print('+repr(tests[0]['output'])+')']
            prompt+='\n\nWrite a Python program that reads standard input and writes standard output.'
        elif source=='mbpp_train':
            prompt=row['text'];assertions=row['test_list'];cases=literal_call_cases(assertions)
            if len({repr(c['expected']) for c in cases})<2:raise ValueError('constant-answer callable suite requires review')
            setup=row.get('test_setup_code') or '';golds=[row['code']]
            kind='isolated_python_literal_calls_v2';bundle={'kind':kind,'assertions':assertions,'setup':setup,'reference_solutions':golds}
            grade=lambda code:grade_literal_calls(code,cases,setup=setup,wall_seconds=3)
            if len({c['function'] for c in cases})!=1:raise ValueError('multiple callable entry points need review')
            function=cases[0]['function'];prompt+=f'\n\nImplement the Python function `{function}`.'
            controls=['raise SystemExit(0)',f'def {function}(*a,**k): return None',
                f"def {function}(*a,**k): return {cases[0]['expected']!r}"]
        else:raise ValueError('unsupported code reward source')
        if not isinstance(golds,list) or not golds:raise ValueError('no gold solutions')
        passed=None
        for candidate in golds[:3]:
            if not isinstance(candidate,str):raise ValueError('nontext gold solution')
            result=grade(candidate);trials.append(result)
            if result.get('status')=='GRADER_BLOCKED':
                raise ValueError('literal-call grader disabled; function-code RL capability remains OPEN; review only')
            if result['reward'] is None:
                if result.get('status')=='UNVERIFIABLE_RESULT_TYPE':
                    raise ValueError('unverifiable callable return type; review instead of labeling wrong')
                raise ValueError('sandbox infrastructure/budget failure; do not label wrong')
            if result['reward']==1:passed=hashlib.sha256(candidate.encode()).hexdigest();break
        if passed is None:raise ValueError('none of first three gold solutions passes every declared test')
        negative=[grade(code) for code in controls]
        if any(r['reward'] is None for r in negative):raise ValueError('negative-control infrastructure failure')
        if any(r['reward']!=0 for r in negative):raise ValueError('grader accepts a negative control')
        calibration={'status':'PASS_GOLD_AND_THREE_NEGATIVE_CONTROLS','gold_sha256':passed,
            'gold_trials':trials,'negative_controls':negative,'scope':'All declared upstream tests; not a proof of full correctness or grader security'}
    except (KeyError,ValueError,TypeError,SyntaxError) as exc:
        reasons.append(str(exc)[:400]);calibration={'status':'REVIEW_UNSUPPORTED_OR_FAILED_CALIBRATION','gold_trials':trials}
        if negative:calibration['negative_controls']=negative
    # Even unsupported rows retain an auditable prompt. Teacher code is never in messages.
    if not prompt:prompt=str(row.get('question',row.get('text','')))
    group=stable_hash(' '.join(prompt.split()));ratio=int(group[:12],16)%1000
    upstream_split='test' if 'validation-' in asset['file'] else 'train'
    split='test' if upstream_split=='test' else ('validation' if ratio<5 else ('test' if ratio<10 else 'train'))
    decision='review' if reasons else 'candidate'
    record={'schema_version':'yuformer-posttrain-v1','sample_id':stable_hash([asset['repo'],asset['revision'],asset['file'],index]),
        'source':asset['repo'],'source_revision':asset['revision'],'license':asset['license'],'split':split,
        'messages':[{'role':'user','content':prompt}],
        'metadata':{'source_id':source,'source_file':asset['file'],'source_row':index,'source_asset_sha256':asset['actual_sha256'],
            'upstream_split':upstream_split,'prompt_group_id':group,'task':'code','language':'en_or_other','use':'rl_code',
            'upstream_metadata':{'id':row.get('id',row.get('task_id')),'difficulty':row.get('difficulty'),'url':row.get('url')},
            'quality':{'decision':decision,'reasons':reasons,'answer_verification':'NOT_LOCALLY_VERIFIED','classification':'SOURCE_OR_RULE_NOT_LEARNED_CLASSIFIER'},
            'reward_contract':{'grader':kind,'calibration':calibration}}}
    return record,bundle


def main(args):
    lineage_stage = "rl_source_prepare"
    lineage_start = implementation_closure(ROOT, lineage_stage)
    from tokenizers import Tokenizer
    if args.out.exists():raise ValueError('immutable output already exists')
    lock=json.loads((args.acquisition/'source_assets.lock.json').read_text())
    if json.loads((args.acquisition/'download_status.json').read_text())['status']!='VERIFIED_ALL_DOWNLOADS':raise ValueError('incomplete code downloads')
    assets=[a for a in lock['assets'] if a['kind']=='data'];verified=[]
    for a in assets:
        path=args.acquisition/'raw'/a['source_id']/a['revision']/a['file']
        receipt=json.loads(path.with_name(path.name+'.receipt.json').read_text());digest=sha(path)
        if receipt['status']!='VERIFIED_DOWNLOAD' or digest!=receipt['actual_sha256']:raise ValueError('source checksum mismatch')
        verified.append(({**a,'actual_sha256':digest},path))
    pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'rl/src/yuformer_rl/verifiers.py',ROOT/'rl/src/yuformer_rl/python_sandbox.py',ROOT/'sft/scripts/prepare_posttrain_corpus.py']}
    args.out.mkdir(parents=True);db=sqlite3.connect(args.out/'candidate_index.sqlite')
    db.executescript('''PRAGMA journal_mode=WAL;PRAGMA synchronous=FULL;
        CREATE TABLE groups(id TEXT PRIMARY KEY,holdout INTEGER,rl INTEGER);
        CREATE TABLE family_fences(id TEXT PRIMARY KEY,split INTEGER NOT NULL,rl INTEGER NOT NULL);
        CREATE TABLE records(id TEXT PRIMARY KEY,dialogue TEXT UNIQUE,group_id TEXT,decision TEXT,task TEXT,language TEXT,token_count INTEGER,record TEXT);
        CREATE INDEX record_group ON records(group_id);''')
    tokenizer=Tokenizer.from_file(str(args.tokenizer));stats=Counter();reasons=Counter();outputs={};out_counts=Counter()
    status={'status':'BUILDING_CODE_REWARD_CALIBRATED_CANDIDATE','started_at':datetime.now(timezone.utc).isoformat(),
        'source_lock_sha256':sha(args.acquisition/'source_assets.lock.json'),'tokenizer_sha256':sha(args.tokenizer),
        'family_fence_schema':SOURCE_FAMILY_FENCE_SCHEMA,
        'source_pins':pins,'workers':2,'scope':'CPU gold calibration; global benchmark/split fencing and final training release still required'}
    def jobs():
        for asset,path in verified:
            for index,row in source_rows(path):yield asset,index,row
    stream=iter(jobs());pending=deque()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(4):
            try:pending.append(pool.submit(calibrate,next(stream)))
            except StopIteration:break
        while pending:
            record,bundle=pending.popleft().result();meta=record['metadata'];decision=meta['quality']['decision']
            family, family_split, family_rl = record_family_fence(record)
            db.execute('INSERT INTO family_fences VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET split=max(split,excluded.split),rl=max(rl,excluded.rl)',
                       (family, family_split, family_rl))
            if bundle:
                payload=json.dumps(bundle,ensure_ascii=False,sort_keys=True,allow_nan=False).encode();digest=hashlib.sha256(payload).hexdigest()
                path=args.out/'verifier_assets'/digest[:2]/(digest+'.json');path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():path.write_bytes(payload)
                meta['reward_contract']['asset']={'path':str(path.relative_to(args.out)),'sha256':digest,'bytes':len(payload)}
            n=len(tokenizer.encode(record['messages'][0]['content']).ids);meta.update(token_count=n,assistant_target_tokens=0,
                length_bucket='le8k' if n<=8192 else ('8k_32k' if n<=32768 else 'over32k'))
            if n>32768:decision='review';meta['quality']['decision']=decision;meta['quality']['reasons'].append('over32k_no_truncation')
            group=meta['prompt_group_id'];db.execute('INSERT INTO groups VALUES(?,?,1) ON CONFLICT(id) DO UPDATE SET holdout=max(holdout,excluded.holdout)',(group,int(meta['upstream_split']=='test')))
            serialized=json.dumps(record,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
            db.execute('INSERT OR IGNORE INTO records VALUES(?,?,?,?,?,?,?,?)',(record['sample_id'],stable_hash(record['messages']),group,decision,'code','en_or_other',n,serialized))
            stats['source_rows']+=1;stats['decision_'+decision]+=1;stats['source_'+meta['source_id']]+=1;reasons.update(meta['quality']['reasons'])
            key=f"rl.{record['split']}.{decision}"
            if key not in outputs:outputs[key]=(args.out/(key+'.jsonl')).open('x')
            outputs[key].write(serialized+'\n');out_counts[key]+=1
            if stats['source_rows']%10==0:
                for line in Path('/proc/self/status').read_text().splitlines():
                    if line.startswith('VmRSS:') and int(line.split()[1])>8*1024**2:raise MemoryError('code preparation exceeds8GiB RSS; no release issued')
                db.commit();atomic(args.out/'preparation_status.json',{**status,'updated_at':datetime.now(timezone.utc).isoformat(),'counts':dict(stats)})
            try:pending.append(pool.submit(calibrate,next(stream)))
            except StopIteration:pass
    db.commit();db.close()
    for h in outputs.values():h.close()
    if any(sha(ROOT/p)!=v for p,v in pins.items()):raise ValueError('code grader/preparation sources changed; no final receipt')
    status.update(status='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE',updated_at=datetime.now(timezone.utc).isoformat(),counts=dict(stats),reasons=dict(reasons),
        outputs={k:{'rows':out_counts[k],'file':k+'.jsonl','sha256':sha(args.out/(k+'.jsonl'))} for k in outputs})
    add_lineage(ROOT, 'rl_source_prepare', status, lineage_start, input_bindings=[{'name':'source_lock','sha256':sha(args.acquisition/'source_assets.lock.json')},{'name':'download_status','sha256':sha(args.acquisition/'download_status.json')},{'name':'tokenizer','sha256':sha(args.tokenizer)},{'name':'verified_asset_set','sha256':hashlib.sha256(json.dumps([{'source_id':a['source_id'],'revision':a['revision'],'file':a['file'],'sha256':a['actual_sha256'],'bytes':path.stat().st_size} for a,path in verified],sort_keys=True,separators=(',',':')).encode()).hexdigest()}])
    atomic(args.out/'preparation_status.json',status);print(json.dumps(status),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--acquisition',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tokenizer',type=Path,required=True);main(p.parse_args())

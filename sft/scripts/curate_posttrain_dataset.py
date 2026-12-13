#!/usr/bin/env python3
"""Select a bounded, audited SFT/RL candidate mix using local scratch storage."""
import argparse
from collections import Counter, OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'sft/src')]
from yuformer_sft.curation import curate_record
from yuformer_sft.decontamination import benchmark_rows, question
from yuformer_sft.canonical_benchmarks import CanonicalBenchmarkIndex
from yuformer_sft.generation import generation_prompt
from yuformer_sft.packing import encode_chat
from yuformer_sft.governance import stable_hash
from yuformer_sft.question_reservation import QuestionReservations
from yuformer_sft.source_lineage import implementation_closure, add_lineage, validate_embedded, status_upstream


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        while block:=handle.read(1<<20):h.update(block)
    return h.hexdigest()


def atomic(path,value):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n');os.replace(temp,path)


class Shards:
    def __init__(self,root,limit):self.root=root;self.limit=limit;self.handles=OrderedDict();self.counts=Counter();self.files=Counter()
    def write(self,cohort,record):
        n=self.counts[cohort];relative=f'{cohort}/part-{n//self.limit:05d}.jsonl';path=self.root/relative
        if relative not in self.handles:
            path.parent.mkdir(parents=True,exist_ok=True)
            if len(self.handles)>=32:
                _,h=self.handles.popitem(last=False);h.flush();os.fsync(h.fileno());h.close()
            self.handles[relative]=path.open('a')
        handle=self.handles[relative];handle.write(json.dumps(record,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
        self.handles.move_to_end(relative);self.counts[cohort]+=1;self.files[relative]+=1
    def close(self):
        for h in self.handles.values():h.flush();os.fsync(h.fileno());h.close()
        self.handles.clear()
        return {name:{'rows':n,'bytes':(self.root/name).stat().st_size,'sha256':sha(self.root/name)} for name,n in self.files.items()}


def main(args):
    lineage_stage = "curation"
    lineage_start = implementation_closure(ROOT, lineage_stage)
    from tokenizers import Tokenizer
    if args.out.exists() or args.scratch.exists():raise ValueError('immutable output/scratch attempt already exists')
    root=Path(os.environ['YUFORMER_ROOT']);c=json.loads(args.config.read_text())
    parent=root/c['global_pool'];parent_status_path=parent/'merge_status.json';parent_raw=parent_status_path.read_bytes();parent_status=json.loads(parent_raw)
    if parent_status['status']!='GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE':raise ValueError('global pool not complete')
    validate_embedded(ROOT,parent_status,expected_stage='global_merge')
    roster=root/c['reservation_roster'];roster_status_path=roster/'reservation_status.json';roster_raw=roster_status_path.read_bytes();roster_status=json.loads(roster_raw)
    if roster_status['status']!='PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE':raise ValueError('RL task roster incomplete')
    validate_embedded(ROOT,roster_status,expected_stage='question_reservation')
    roster_path=roster/roster_status['output']['file']
    if sha(roster_path)!=roster_status['output']['sha256']:raise ValueError('RL question roster changed')
    with roster_path.open() as h:reservations=QuestionReservations(json.loads(line) for line in h)
    # Raw task text is a matching reference only. It never becomes a model example.
    from yuformer_sft.reward_sources import raw_task_reference_map
    raw_lookup=raw_task_reference_map(roster_path)
    references=[];benchmark_inputs=[]
    for relative in c['all_benchmarks']:
        acquisition=root/relative
        if json.loads((acquisition/'download_status.json').read_text())['status']!='VERIFIED_ALL_DOWNLOADS':raise ValueError('benchmark acquisition incomplete')
        lock=json.loads((acquisition/'source_assets.lock.json').read_text())
        for asset in lock['assets']:
            if asset['kind']!='data':continue
            path=acquisition/'raw'/asset['source_id']/asset['revision']/asset['file']
            receipt=json.loads(path.with_name(path.name+'.receipt.json').read_text())
            if sha(path)!=receipt['actual_sha256']:raise ValueError('benchmark reference changed')
            benchmark_inputs.append({'source':asset['source_id'],'file':asset['file'],'sha256':receipt['actual_sha256']})
            for row_id,row in benchmark_rows(asset['source_id'],path):
                text=row['question'] if asset['source_id']=='taco_eval' else question(asset['source_id'],row)
                references.append((f"{asset['source_id']}:{asset['file']}:{row_id}",asset['source_id'],text))
    full_index=CanonicalBenchmarkIndex(references)
    tokenizer_path=root/c['tokenizer'];tokenizer=Tokenizer.from_file(str(tokenizer_path));tokenizer_sha=sha(tokenizer_path)
    if tokenizer_sha!=parent_status['tokenizer_sha256']:raise ValueError('curation tokenizer differs from global pool')
    from yuformer_sft.reward_sources import validate_reward_source, validate_candidate_reward_variants, RewardFamilyContracts
    reward_families=RewardFamilyContracts()
    addons=[];addon_refs=[]
    for relative in c['code_reward_sources']:
        directory=root/relative;addon_status_path=directory/'preparation_status.json';addon_raw=addon_status_path.read_bytes();state=json.loads(addon_raw)
        if state['status']!='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE':raise ValueError('code reward source incomplete')
        if state.get('lineage',{}).get('stage')!='rl_source_prepare':raise ValueError('code reward source lacks configured RL preparation lineage')
        validate_embedded(ROOT,state,expected_stage='rl_source_prepare')
        addon_refs.append(status_upstream('rl_source_prepare',relative,str(Path(relative)/'preparation_status.json'),addon_raw,state))
        validate_reward_source(directory,state)
        addons.append((relative,directory,state))
    args.out.mkdir(parents=True);args.scratch.mkdir(parents=True)
    db=sqlite3.connect(args.scratch/'candidate_selection.sqlite')
    db.executescript('''PRAGMA journal_mode=WAL;PRAGMA synchronous=FULL;PRAGMA cache_size=-65536;
        CREATE TABLE families(id TEXT PRIMARY KEY,split INTEGER,risk INTEGER);
        CREATE TABLE candidates(id TEXT PRIMARY KEY,family TEXT,branch TEXT,priority TEXT,selection_key TEXT,source TEXT,stage TEXT,record TEXT);
        CREATE INDEX candidate_source ON candidates(branch,source,selection_key);
        CREATE TABLE selected(id TEXT PRIMARY KEY,shuffle_key TEXT,split INTEGER);
    ''')
    pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'sft/src/yuformer_sft/curation.py',
        ROOT/'sft/src/yuformer_sft/reward_sources.py',
        ROOT/'sft/src/yuformer_sft/question_reservation.py',ROOT/'sft/src/yuformer_sft/decontamination.py',
        ROOT/'sft/src/yuformer_sft/canonical_benchmarks.py',
        ROOT/'sft/src/yuformer_sft/generation.py',ROOT/'sft/src/yuformer_sft/packing.py']}
    stats=Counter();reasons=Counter();inputs=[];decisions=(args.out/'curation_decisions.jsonl').open('x')
    status={'status':'CURATING_FINAL_CANDIDATE_NOT_RELEASED','started_at':datetime.now(timezone.utc).isoformat(),
        'config_sha256':sha(args.config),'source_pins':pins,'global_pool_status_sha256':sha(parent/'merge_status.json'),
        'reservation_roster_status_sha256':sha(roster/'reservation_status.json'),'tokenizer_sha256':tokenizer_sha,
        'benchmark_inputs':benchmark_inputs,'benchmark_counts':dict(full_index.counts)}
    def accept(raw,index,origin):
        r=curate_record(raw,reservations,benchmark_index=index,raw_task_reference=raw_lookup.get(raw['sample_id']))
        m=r['metadata'];q=m['quality'];branch='rl' if m['use'].startswith('rl_') else 'sft'
        if branch=='rl':
            prefix=generation_prompt(r['messages'],tokenizer);n=len(prefix)
            m.update(token_count=n,prompt_tokens=n,assistant_target_tokens=0)
            if n>c['rl_prompt_token_cap']:q['decision']='review';q['reasons'].append('rl_prompt_exceeds_initial_context_budget')
            if m['use']=='rl_code' and q['decision']=='candidate':
                directory=root/m['prepared_source_directory'];asset=m['reward_contract']['asset'];path=directory/asset['path']
                if not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink():raise ValueError('unsafe verifier asset path')
                if not 0<asset['bytes']<=64<<20 or path.stat().st_size!=asset['bytes'] or sha(path)!=asset['sha256']:raise ValueError('calibrated verifier asset changed/over64MiB')
                validate_candidate_reward_variants(r,json.loads(path.read_text()))
            stage='initial8k'
        else:
            if m['curation']['text_transformations']:
                encoded=encode_chat(r['messages'],tokenizer);n=len(encoded.input_ids)
                m.update(token_count=n,assistant_target_tokens=sum(t!=-100 for t in encoded.labels[1:]),
                    length_bucket='le8k' if n<=8192 else ('8k_32k' if n<=32768 else 'over32k'))
            n=m['token_count']
            if n-1>c['max_sft_context_tokens']:q['decision']='review';q['reasons'].append('sft_context_over_budget_no_truncation')
            stage='8k' if n-1<=c['short_sft_context_tokens'] else '32k'
        family=m['curation']['canonical_question_sha256'];split={'train':0,'validation':1,'test':2}[r['split']]
        risk=int(any('benchmark' in reason for reason in q['reasons']))
        if branch=='sft' and any('rl_task_body_reserved' in reason or 'reservation_unresolved' in reason for reason in q['reasons']):risk|=2
        if (family!='UNRESERVABLE' and m['use']=='rl_code' and m.get('reward_source_variants')
                and reward_families.observe(family,raw)):risk|=4
        db.execute('INSERT INTO families VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET split=max(split,excluded.split),risk=risk|excluded.risk',(family,split,risk))
        stats['processed']+=1;stats['decision_'+q['decision']]+=1;reasons.update(q['reasons'])
        if q['decision']=='candidate':
            literal=m['curation']['local_integer_answer_check']['status']=='FINAL_INTEGER_MATCH_ONLY'
            upstream=m['upstream_metadata'].get('selected_correctness_math_verify') is True
            priority=f"{0 if literal else (1 if upstream else 2)}:{c['source_priority'].get(m['source_id'],50):03d}:{stable_hash([c['seed'],r['sample_id']])}"
            key=branch+'/'+family;before=db.execute('SELECT priority FROM candidates WHERE id=?',(key,)).fetchone()
            if before is None or priority<before[0]:
                db.execute('INSERT OR REPLACE INTO candidates VALUES(?,?,?,?,?,?,?,?)',(key,family,branch,priority,stable_hash([c['seed'],family]),m['source_id'],stage,json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'))))
            if before is not None:stats['same_canonical_question_variants']+=1
        decisions.write(json.dumps({'sample_id':r['sample_id'],'source_id':m['source_id'],'decision':q['decision'],
            'reasons':q['reasons'],'canonical_question':family,'input':origin},sort_keys=True)+'\n')
        if stats['processed']%1000==0:
            db.commit();decisions.flush();atomic(args.out/'curation_status.json',{**status,'updated_at':datetime.now(timezone.utc).isoformat(),'counts':dict(stats)})
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:') and int(line.split()[1])>8*1024**2:raise MemoryError('curation exceeds8GiB RSS budget')
    for key,entry in sorted(parent_status['outputs'].items()):
        path=parent/entry['file']
        if sha(path)!=entry['sha256']:raise ValueError('global output changed')
        rows=0
        with path.open() as h:
            for line in h:accept(json.loads(line),full_index,str(path.relative_to(root)));rows+=1
        if rows!=entry['rows']:raise ValueError('global row count mismatch')
        inputs.append({'file':str(path.relative_to(root)),'sha256':entry['sha256'],'rows':rows})
    for relative,directory,state in addons:
        src=sqlite3.connect('file:'+str((directory/'candidate_index.sqlite').resolve())+'?mode=ro',uri=True)
        for payload, in src.execute('SELECT record FROM records ORDER BY id'):
            r=json.loads(payload);r['metadata']['prepared_source_directory']=relative;accept(r,full_index,relative)
        src.close();inputs.append({'source':relative,'status_sha256':sha(directory/'preparation_status.json'),'database_sha256':sha(directory/'candidate_index.sqlite')})
    db.commit();decisions.flush();os.fsync(decisions.fileno());decisions.close()
    shards=Shards(args.out,c['rows_per_shard']);selected=Counter();cohorts=Counter();tokens=Counter();targets=Counter();heldout=Counter()
    query='''SELECT c.id,c.branch,c.source,c.stage,f.split,f.risk FROM candidates c JOIN families f ON c.family=f.id ORDER BY c.branch,c.source,c.selection_key'''
    for identity,branch,source,stage,split,risk in db.execute(query):
        if risk&1 or (branch=='sft' and risk&2) or (branch=='rl' and risk&4):stats['family_risk_quarantined']+=1;continue
        split_name=('train','validation','test')[split]
        if branch=='sft' and split==0:
            if selected['sft_train/'+source]>=c['sft_train_source_caps'].get(source,0):stats['unselected_by_source_cap']+=1;continue
            selected['sft_train/'+source]+=1
        holdkey=f'{branch}/{stage}/{split_name}/{source}'
        if split:
            if heldout[holdkey]>=c['heldout_max_per_source_stage_split']:stats['heldout_bounded_subsample']+=1;continue
            heldout[holdkey]+=1
        # Selection and ordering MUST use independent hash domains. Sorting
        # capped samples by the selection hash front-loads heavily capped sources.
        db.execute('INSERT INTO selected VALUES(?,?,?)',(identity,stable_hash([c['seed'],'global-training-shuffle',identity]),split))
        stats['selected_'+branch+'_'+split_name]+=1
    db.commit()
    emit_query='''SELECT c.record,c.branch,c.source,c.stage,s.split,s.shuffle_key
        FROM selected s JOIN candidates c ON c.id=s.id ORDER BY s.shuffle_key'''
    for payload,branch,source,stage,split,shuffle_key in db.execute(emit_query):
        r=json.loads(payload);r['split']=('train','validation','test')[split]
        m=r['metadata'];m['selected_curriculum']=stage;m['curation']['shuffle_key']=shuffle_key
        cohort=f'{branch}/{stage}/{r["split"]}/{source}';shards.write(cohort,r)
        cohorts[f'{cohort}/{m["task"]}/{m["language"]}']+=1;tokens[cohort]+=m.get('token_count',0);targets[cohort]+=m.get('assistant_target_tokens',0)
    outputs=shards.close();db.close()
    stats['code_reward_conflict_families']=len(reward_families.blocked)
    if any(sha(ROOT/p)!=digest for p,digest in pins.items()):raise ValueError('curation source changed during run')
    status.update(status='CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE',updated_at=datetime.now(timezone.utc).isoformat(),
        counts=dict(stats),reasons=dict(reasons),source_train_counts=dict(selected),cohorts=dict(cohorts),serialized_tokens=dict(tokens),
        assistant_targets=dict(targets),inputs=inputs,outputs=outputs,
        decision_audit_sha256=sha(args.out/'curation_decisions.jsonl'),
        shuffle_policy='Independent SHA256 domain after source caps; each cohort stream sorted by shuffle_key; merge streams before packing',
        remaining_gates=['independent semantic/content and broader near-duplicate review','independent full selected-pool schema/hash/split/reservation audit',
            'actual offline packed release and qualified GPU training','broader adversarial code verifier qualification beyond local gold/negative controls'],
        scope=c['scope'])
    add_lineage(ROOT, 'curation', status, lineage_start, input_bindings=[{'name':'curation_config','sha256':sha(args.config)},{'name':'tokenizer','sha256':tokenizer_sha},{'name':'curation_external_inputs','sha256':hashlib.sha256(json.dumps(status.get('inputs',[]),sort_keys=True,separators=(',',':')).encode()).hexdigest()}], upstream_statuses=[status_upstream('global_merge','global_pool',str(Path(c['global_pool'])/'merge_status.json'),parent_raw,parent_status),status_upstream('question_reservation','reservation_roster',str(Path(c['reservation_roster'])/'reservation_status.json'),roster_raw,roster_status),*addon_refs])
    atomic(args.out/'curation_status.json',status);print(json.dumps({'status':status['status'],'counts':dict(stats),'source_train_counts':dict(selected)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True);main(p.parse_args())

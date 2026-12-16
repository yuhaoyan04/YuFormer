#!/usr/bin/env python3
"""Re-curate the complete global pool with full family holds and science input.

Fork of the qualified baseline selector; source decisions are never promoted.
Screening row caps are not an assistant-target-token recipe or training release.
"""
import argparse
from collections import Counter, OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import signal
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'sft/src'),str(ROOT/'tools')]
from yuformer_sft.curation import curate_record
from yuformer_sft.decontamination import benchmark_rows, question
from yuformer_sft.canonical_benchmarks import CanonicalBenchmarkIndex
from yuformer_sft.generation import generation_prompt
from yuformer_sft.packing import encode_chat
from yuformer_sft.governance import stable_hash
from yuformer_sft.question_reservation import QuestionReservations
from posttrain_family_policy import FamilyPolicy, io
import audit_all_posttrain_benchmarks as all_references
from yuformer_sft.source_lineage import implementation_closure,add_lineage,status_upstream,validate_embedded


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



def cpu_admission():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('curation requires CUDA hidden')
    os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
    memory=all_references.module('new_curator_memory',ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    value=memory.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not value['admitted']:raise RuntimeError('original raw16/effective32GiB guard refused new curation')
    return value


def build_reference_index(root,c):
    auditor=all_references.module('new_curator_all15_reference_auditor',ROOT/'tools/audit_science_benchmark_overlaps.py')
    config=all_references.configure(auditor,root,root/c['all_reference_config'])
    if config['benchmark_acquisitions']!=c['all_benchmarks']:raise ValueError('curation/reference acquisition list mismatch')
    index,_,_,pins=auditor.reference_index(root/c['science_reference_catalog'])
    expected=set(all_references.FIELDS)|{'gpqa_eval','hle_eval'}
    if set(index.counts)!=expected:raise ValueError('new curation requires all15 declared benchmark sources')
    return index,pins


def load_science_sources(root,c,policy,tokenizer_sha):
    result=[]
    if len(c['science_sources'])!=1:raise ValueError('exactly the qualified scientific source is supported')
    for relative in c['science_sources']:
        directory=io.safe_file(root,relative);marker=directory/'preparation_status.json';state=json.loads(marker.read_text())
        if (state['status']!='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE' or state.get('phase')!='complete'
                or not state['database']['writer_closed'] or state['tokenizer_sha256']!=tokenizer_sha
                or policy.pins.get(str(marker.absolute()))!=sha(marker)
                or state['full_output_schema_audited_rows']!=sum(v['rows'] for v in state['outputs'].values())):
            raise ValueError('science input not complete, source-bound and schema-reconciled')
        result.append((relative,directory,state))
    return result


def main(args):
    lineage_start=implementation_closure(ROOT,'family_curation')
    from tokenizers import Tokenizer
    admission=cpu_admission()
    if args.out.exists() or args.scratch.exists():raise ValueError('immutable output/scratch attempt already exists')
    root=Path(os.environ['YUFORMER_ROOT']);c=json.loads(args.config.read_text())
    for target in (args.out,args.scratch):
        if any(p.is_symlink() for p in (target,*target.parents)):raise ValueError('nonsymlink output/scratch required')
    origins=[root/c[k] for k in ('global_pool','reservation_roster','family_review_ledger','canonical_science_references','science_reference_catalog')]
    origins += [root/p for p in c['science_sources']+c['code_reward_sources']]
    for target in (args.out,args.scratch):
        for origin in origins:
            if target.resolve().is_relative_to(origin.resolve()) or origin.resolve().is_relative_to(target.resolve()):
                raise ValueError('selection outputs must be disjoint from immutable inputs')
    if args.out.resolve().is_relative_to(args.scratch.resolve()) or args.scratch.resolve().is_relative_to(args.out.resolve()):
        raise ValueError('selection output/scratch overlap')
    ancestor=next(p for p in (args.scratch.parent,*args.scratch.parents) if p.exists())
    if subprocess.check_output(['stat','-f','-c','%T',str(ancestor)],text=True).strip() in ('nfs','nfs4','cifs','smb2'):
        raise ValueError('selection scratch must be local')
    parent=root/c['global_pool'];parent_raw=(parent/'merge_status.json').read_bytes();parent_status=json.loads(parent_raw)
    validate_embedded(ROOT,parent_status,expected_stage='global_merge')
    if parent_status['status']!='GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE':raise ValueError('global pool not complete')
    roster=root/c['reservation_roster'];roster_raw=(roster/'reservation_status.json').read_bytes();roster_status=json.loads(roster_raw)
    validate_embedded(ROOT,roster_status,expected_stage='question_reservation')
    if roster_status['status']!='PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE':raise ValueError('RL task roster incomplete')
    roster_path=roster/roster_status['output']['file']
    if sha(roster_path)!=roster_status['output']['sha256']:raise ValueError('RL question roster changed')
    with roster_path.open() as h:reservations=QuestionReservations(json.loads(line) for line in h)
    # Raw task text is a matching reference only. It never becomes a model example.
    from yuformer_sft.reward_sources import raw_task_reference_map
    raw_lookup=raw_task_reference_map(roster_path)
    policy=FamilyPolicy(root/c['family_review_ledger'],root/c['canonical_science_references'],parent/'merge_status.json')
    full_index,reference_pins=build_reference_index(root,c)
    benchmark_inputs=[{'file':p,'sha256':h} for p,h in sorted(reference_pins.items())]
    science_sources=load_science_sources(root,c,policy,parent_status['tokenizer_sha256'])
    tokenizer_path=root/c['tokenizer'];tokenizer=Tokenizer.from_file(str(tokenizer_path));tokenizer_sha=sha(tokenizer_path)
    if tokenizer_sha!=parent_status['tokenizer_sha256']:raise ValueError('curation tokenizer differs from global pool')
    from yuformer_sft.reward_sources import validate_reward_source, validate_candidate_reward_variants, RewardFamilyContracts
    reward_families=RewardFamilyContracts()
    addons=[]
    for relative in c['code_reward_sources']:
        directory=root/relative;state=json.loads((directory/'preparation_status.json').read_text())
        if state['status']!='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE':raise ValueError('code reward source incomplete')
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
    raw_science_fences=policy.seed_raw_science_fences(db)
    pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'sft/src/yuformer_sft/curation.py',
        ROOT/'sft/src/yuformer_sft/reward_sources.py',
        ROOT/'sft/src/yuformer_sft/question_reservation.py',ROOT/'sft/src/yuformer_sft/decontamination.py',
        ROOT/'sft/src/yuformer_sft/canonical_benchmarks.py',
        ROOT/'sft/src/yuformer_sft/generation.py',ROOT/'sft/src/yuformer_sft/packing.py',
        ROOT/'tools/posttrain_family_policy.py',ROOT/'tools/audit_all_posttrain_benchmarks.py',
        ROOT/'tools/audit_science_benchmark_overlaps.py',ROOT/'tools/stream_jsonl_questions.py',
        ROOT/'tools/prepare_science_benchmark_catalog.py',ROOT/'tools/review_posttrain_components.py']}
    input_pins={**reference_pins,**policy.pins}
    config_sha=sha(args.config)
    stats=Counter();reasons=Counter();inputs=[];decisions=(args.out/'curation_decisions.jsonl').open('x')
    status={'status':'CURATING_FINAL_CANDIDATE_NOT_RELEASED','started_at':datetime.now(timezone.utc).isoformat(),
        'config_sha256':sha(args.config),'memory_admission':admission,'source_pins':pins,'global_pool_status_sha256':sha(parent/'merge_status.json'),
        'reservation_roster_status_sha256':sha(roster/'reservation_status.json'),'tokenizer_sha256':tokenizer_sha,
        'benchmark_inputs':benchmark_inputs,'benchmark_counts':dict(full_index.counts),
        'family_review_ledger_status_sha256':policy.ledger_sha256,'raw_science_split_fences':raw_science_fences,
        'selector_baseline_sha256':sha(ROOT/'sft/scripts/curate_posttrain_dataset.py')}
    def accept(raw,index,origin):
        r=curate_record(raw,reservations,benchmark_index=index,raw_task_reference=raw_lookup.get(raw['sample_id']))
        r=policy.apply(r)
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
            policy.verify(full=False)
    for key,entry in sorted(parent_status['outputs'].items()):
        path=parent/entry['file']
        if sha(path)!=entry['sha256']:raise ValueError('global output changed')
        rows=0
        entry={**entry,'bytes':path.stat().st_size}
        for raw in io.records(path,entry,max_rows=8000000):
            accept(raw,full_index,str(path.relative_to(root)));rows+=1
        if rows!=entry['rows']:raise ValueError('global row count mismatch')
        input_pins[str(path)]=entry['sha256']
        inputs.append({'file':str(path.relative_to(root)),'sha256':entry['sha256'],'rows':rows})
    for relative,directory,state in addons:
        src=sqlite3.connect('file:'+str((directory/'candidate_index.sqlite').resolve())+'?mode=ro',uri=True)
        for payload, in src.execute('SELECT record FROM records ORDER BY id'):
            r=json.loads(payload);r['metadata']['prepared_source_directory']=relative;accept(r,full_index,relative)
        src.close();inputs.append({'source':relative,'status_sha256':sha(directory/'preparation_status.json'),'database_sha256':sha(directory/'candidate_index.sqlite')})
    for relative,directory,source_state in science_sources:
        for entry in source_state['outputs'].values():
            path=io.safe_file(directory,entry['file'])
            for raw in io.records(path,entry):
                raw['metadata']['prepared_source_directory']=relative
                accept(raw,full_index,str(path.relative_to(root)))
            input_pins[str(path)]=entry['sha256']
            inputs.append({'file':str(path.relative_to(root)),'sha256':entry['sha256'],'rows':entry['rows']})
        input_pins[str(directory/'preparation_status.json')]=sha(directory/'preparation_status.json')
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
    policy.verify()
    if sha(args.config)!=config_sha or any(sha(Path(p))!=h for p,h in input_pins.items()):raise ValueError('curation config/input byte identity changed')
    status.update(status='CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE',updated_at=datetime.now(timezone.utc).isoformat(),
        counts=dict(stats),reasons=dict(reasons),source_train_counts=dict(selected),cohorts=dict(cohorts),serialized_tokens=dict(tokens),
        assistant_targets=dict(targets),inputs=inputs,outputs=outputs,
        decision_audit_sha256=sha(args.out/'curation_decisions.jsonl'),
        family_policy_applied=dict(policy.applied),input_pins=input_pins,
        shuffle_policy='Independent SHA256 domain after source caps; each cohort stream sorted by shuffle_key; merge streams before packing',
        remaining_gates=['independent semantic/content and broader near-duplicate review','independent full selected-pool schema/hash/split/reservation audit',
            'actual offline packed release and qualified GPU training','broader adversarial code verifier qualification beyond local gold/negative controls'],
        scope=c['scope'])
    add_lineage(ROOT,'family_curation',status,lineage_start,
        input_bindings=[{'name':'curation_config','sha256':config_sha},
                        {'name':'actual_family_policy_and_external_inputs','sha256':hashlib.sha256(json.dumps(input_pins,sort_keys=True,separators=(',',':')).encode()).hexdigest()}],
        upstream_statuses=[status_upstream('global_merge','global_pool',str(Path(c['global_pool'])/'merge_status.json'),parent_raw,parent_status),
                           status_upstream('question_reservation','reservation_roster',str(Path(c['reservation_roster'])/'reservation_status.json'),roster_raw,roster_status)])
    policy.close()
    atomic(args.out/'curation_status.json',status);print(json.dumps({'status':status['status'],'counts':dict(stats),'source_train_counts':dict(selected)}),flush=True)


def run(args):
    if args.out.exists() or args.scratch.exists():raise ValueError('immutable selection attempt exists')
    try:
        return main(args)
    except BaseException as exc:
        marker=args.out/'curation_status.json'
        if args.out.exists():
            state=json.loads(marker.read_text()) if marker.exists() else {}
            state.update(status='FAIL_FAMILY_POLICY_CURATION_NO_RELEASE',updated_at=datetime.now(timezone.utc).isoformat(),
                error_type=type(exc).__name__,error=str(exc),final_data_release_issued=False)
            atomic(marker,state)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True)
    signal.signal(signal.SIGTERM,lambda signum,frame:(_ for _ in ()).throw(KeyboardInterrupt('curation SIGTERM')))
    run(p.parse_args())

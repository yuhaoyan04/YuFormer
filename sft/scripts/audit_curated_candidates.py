#!/usr/bin/env python3
"""Fresh full selected-pool contract/split/reservation audit; not semantic release."""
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
from yuformer_sft.curation import integer_literal
from yuformer_sft.data_contract import validate_record
from yuformer_sft.generation import generation_prompt
from yuformer_sft.packing import encode_chat
from yuformer_sft.question_reservation import QuestionReservations
from yuformer_sft.reward_sources import validate_candidate_reward_variants, load_reward_families, raw_task_reference_map
from yuformer_sft.source_lineage import implementation_closure, add_lineage, validate_embedded, status_upstream


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        while data:=handle.read(1<<20):digest.update(data)
    return digest.hexdigest()


def main(args):
    lineage_stage = "candidate_audit"
    lineage_start = implementation_closure(ROOT, lineage_stage)
    import jsonschema
    from tokenizers import Tokenizer
    if args.out.exists() or args.scratch.exists():raise ValueError('immutable candidate audit attempt already exists')
    root=Path(os.environ['YUFORMER_ROOT']);curation_path=args.corpus/'curation_status.json';curation_raw=curation_path.read_bytes();state=json.loads(curation_raw)
    if state['status']!='CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE':raise ValueError('candidate curation is incomplete')
    candidate_stage=args.expected_lineage_stage
    if candidate_stage not in ('curation','scoped_candidate','family_curation'):
        raise ValueError('expected lineage stage must be explicitly pinned by the invocation')
    if state.get('lineage',{}).get('stage')!=candidate_stage:
        raise ValueError('candidate lineage stage differs from invocation pin')
    validate_embedded(ROOT,state,expected_stage=candidate_stage)
    roster_path=args.roster/'reservation_status.json';roster_raw=roster_path.read_bytes();roster=json.loads(roster_raw)
    validate_embedded(ROOT,roster,expected_stage='question_reservation')
    path=args.roster/roster['output']['file']
    if sha(path)!=roster['output']['sha256']:raise ValueError('task roster changed')
    with path.open() as handle:index=QuestionReservations(json.loads(line) for line in handle)
    reward_families=load_reward_families(root,state['inputs'],raw_task_references=raw_task_reference_map(path))
    schema=json.loads(args.schema.read_text());jsonschema.Draft202012Validator.check_schema(schema)
    validator=jsonschema.Draft202012Validator(schema)
    tokenizer=Tokenizer.from_file(str(args.tokenizer));tokenizer_sha=sha(args.tokenizer)
    if tokenizer_sha!=state['tokenizer_sha256']:raise ValueError('candidate audit tokenizer mismatch')
    args.scratch.mkdir(parents=True);db=sqlite3.connect(args.scratch/'selected_ids.sqlite')
    db.executescript('''PRAGMA journal_mode=WAL;PRAGMA synchronous=FULL;PRAGMA cache_size=-32768;
        CREATE TABLE ids(sample TEXT PRIMARY KEY,family TEXT,split TEXT,branch TEXT);
        CREATE INDEX family_idx ON ids(family);''')
    counts=Counter();cohorts=Counter();token_samples=Counter();source_tokens=Counter();source_targets=Counter()
    source_pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'sft/src/yuformer_sft/question_reservation.py',ROOT/'sft/src/yuformer_sft/generation.py',ROOT/'sft/src/yuformer_sft/packing.py',ROOT/'sft/src/yuformer_sft/reward_sources.py']}
    for relative,entry in sorted(state['outputs'].items()):
        path=args.corpus/relative
        if not path.resolve().is_relative_to(args.corpus.resolve()) or path.is_symlink():raise ValueError('unsafe selected candidate path')
        if path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:raise ValueError('selected candidate shard changed')
        rows=0;previous=None
        with path.open() as handle:
            for line in handle:
                if len(line.encode())>8<<20:raise ValueError('selected record exceeds8MiB')
                record=json.loads(line);error=next(validator.iter_errors(record),None)
                if error is not None:raise ValueError('selected schema violation at '+str(list(error.path))+' rule='+str(error.validator))
                rows+=1;counts['rows']+=1
                m=record['metadata'];quality=m['quality'];branch='rl' if m['use'].startswith('rl_') else 'sft'
                if quality['decision']!='candidate' or m.get('canonical_task_reference_only'):raise ValueError('review/reference entered candidate output')
                if m['curation']['additional_benchmark_scan']['status']!='NO_MATCH_UNDER_DECLARED_POLICY':raise ValueError('benchmark hit entered selected output')
                old=m.get('global_governance',{}).get('benchmark_overlap')
                if old and old['status']!='NO_MATCH_UNDER_DECLARED_POLICY':raise ValueError('earlier benchmark hit was silently promoted')
                if record['license'].startswith('UNKNOWN'):raise ValueError('unresolved source license entered selected output')
                key=m['curation']['shuffle_key']
                if previous is not None and key<=previous:raise ValueError('selected shard order is not independently shuffled/sorted')
                previous=key;family=m['curation']['canonical_question_sha256']
                try:db.execute('INSERT INTO ids VALUES(?,?,?,?)',(record['sample_id'],family,record['split'],branch))
                except sqlite3.IntegrityError:raise ValueError('duplicate selected sample ID') from None
                if branch=='sft':
                    errors=validate_record(record)
                    if errors:raise ValueError('invalid selected SFT message state: '+str(errors[:3]))
                    if record['split']=='train':
                        view={**record,'messages':list(record['messages'])+[{'role':'user','content':message[k]}
                            for message in record['messages'] if message['role']=='assistant'
                            for k in ('content','reasoning_content') if message.get(k)]}
                        result=index.scan(view)
                        if result['question_ids'] or result['status'].startswith('REVIEW_'):raise ValueError('reserved/unresolved RL question entered SFT train')
                    sample=f'{m["source_id"]}/{m["selected_curriculum"]}/{record["split"]}'
                    if token_samples[sample]<8 or int(record['sample_id'][:10],16)%1000==0:
                        encoded=encode_chat(record['messages'],tokenizer)
                        if len(encoded.input_ids)!=m['token_count'] or sum(t!=-100 for t in encoded.labels[1:])!=m['assistant_target_tokens']:
                            raise ValueError('sampled SFT encoded counts differ from selected metadata')
                        token_samples[sample]+=1
                    if quality['answer_verification']=='FINAL_INTEGER_MATCH_ONLY':
                        gold=integer_literal(m['upstream_metadata']['answer']);prediction=integer_literal(record['messages'][-1]['content'])
                        if gold is None or prediction!=gold:raise ValueError('claimed final integer match does not reproduce')
                else:
                    if family not in index.groups:raise ValueError('selected RL task lacks canonical reservation')
                    if len(generation_prompt(record['messages'],tokenizer))!=m['token_count']:raise ValueError('RL prompt token count mismatch')
                    if m['use']=='rl_code':
                        contract=m['reward_contract'];asset=contract['asset'];directory=root/m['prepared_source_directory'];verifier=directory/asset['path']
                        if contract['calibration']['status']!='PASS_GOLD_AND_THREE_NEGATIVE_CONTROLS':raise ValueError('uncalibrated RL code task selected')
                        if not 0<asset['bytes']<=64<<20 or verifier.stat().st_size!=asset['bytes'] or not verifier.resolve().is_relative_to(directory.resolve()) or verifier.is_symlink() or sha(verifier)!=asset['sha256']:raise ValueError('code verifier asset identity mismatch/over64MiB')
                        validate_candidate_reward_variants(record,json.loads(verifier.read_text()))
                        if family in reward_families.blocked:raise ValueError('code reward conflict family entered selected output')
                counts[f'{branch}.{record["split"]}']+=1;cohorts[f'{branch}/{m["source_id"]}/{m["task"]}/{m["language"]}/{record["split"]}']+=1
                source_tokens[f'{branch}/{m["source_id"]}/{record["split"]}']+=m['token_count']
                source_targets[f'{branch}/{m["source_id"]}/{record["split"]}']+=m.get('assistant_target_tokens',0)
                if counts['rows']%1000==0:db.commit()
        if rows!=entry['rows']:raise ValueError('selected shard row count differs from manifest')
    db.commit()
    mixed=db.execute('SELECT family FROM ids GROUP BY family HAVING count(DISTINCT split)>1 LIMIT 1').fetchone()
    overlap=db.execute("SELECT family FROM ids WHERE split='train' GROUP BY family HAVING count(DISTINCT branch)>1 LIMIT 1").fetchone()
    if mixed or overlap:raise ValueError('canonical task leaked across splits or SFT/RL training branches')
    db.close()
    for branch in ['sft','rl']:
        for split in ['train','validation','test']:
            if counts[f'{branch}.{split}']!=state['counts'].get(f'selected_{branch}_{split}',0):raise ValueError('aggregate selected counts disagree')
    if any(sha(ROOT/p)!=digest for p,digest in source_pins.items()):raise ValueError('candidate audit implementation changed during run')
    if sha(curation_path)!=hashlib.sha256(curation_raw).hexdigest():
        raise ValueError('candidate status changed while auditing')
    if sha(roster_path)!=hashlib.sha256(roster_raw).hexdigest():
        raise ValueError('reservation status changed while auditing')
    result={'status':'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE' ,'checked_at':datetime.now(timezone.utc).isoformat(),
        'candidate_lineage_stage':candidate_stage,'curation_status_sha256':hashlib.sha256(curation_raw).hexdigest(),'reservation_roster_status_sha256':hashlib.sha256(roster_raw).hexdigest(),
        'schema_sha256':sha(args.schema),'tokenizer_sha256':tokenizer_sha,'source_pins':source_pins,'counts':dict(counts),'cohorts':dict(cohorts),
        'serialized_tokens':dict(source_tokens),'assistant_targets':dict(source_targets),'sft_token_count_samples':dict(token_samples),
        'scope':'Full selected schema/identity/count/message state/canonical split/reservation check, full RL prompt counts, stratified SFT count sample and integer metadata check. Full SFT token counts are recomputed during packing. Same declared task-matching policy, not independent semantic/paraphrase contamination proof.',
        'remaining_gates':['semantic/content and broader near-duplicate review','packed stream qualification','full-size GPU parity/throughput/native SIGKILL resume']}
    add_lineage(ROOT, 'candidate_audit', result, lineage_start, input_bindings=[{'name':'schema','sha256':sha(args.schema)},{'name':'tokenizer','sha256':tokenizer_sha}], upstream_statuses=[status_upstream(candidate_stage,'candidate',str(Path(args.corpus.name)/'curation_status.json'),curation_raw,state),status_upstream('question_reservation','reservation',str(Path(args.roster.name)/'reservation_status.json'),roster_raw,roster)])
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+'\n');print(json.dumps({'status':result['status'],'counts':dict(counts)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--corpus',required=True,type=Path);p.add_argument('--roster',required=True,type=Path)
    p.add_argument('--schema',required=True,type=Path);p.add_argument('--tokenizer',required=True,type=Path);p.add_argument('--scratch',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--expected-lineage-stage',required=True,choices=['curation','scoped_candidate','family_curation']);main(p.parse_args())

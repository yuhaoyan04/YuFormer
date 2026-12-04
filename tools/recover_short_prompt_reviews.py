#!/usr/bin/env python3
"""Replay pinned drop references into a canonical REVIEW-ONLY side pool."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'sft/scripts'),str(ROOT/'sft/src')]
from prepare_posttrain_corpus import source_rows,sha,atomic
from yuformer_sft.governance import adapt,quality,canonical_messages
from yuformer_sft.packing import encode_chat


def main(args):
    from jsonschema import Draft202012Validator
    from tokenizers import Tokenizer
    root=Path(os.environ['YUFORMER_ROOT']).resolve();config=json.loads(args.config.read_text())
    census_path=root/config['census'];census=json.loads(census_path.read_text());ref_path=root/census['reference_rows_file']
    if sha(ref_path)!=census['reference_rows_sha256']:raise ValueError('drop reference roster changed')
    for entry in census['inputs']:
        if sha(root/entry['file'])!=entry['sha256']:raise ValueError('original source decision audit changed')
    wanted=defaultdict(set);roster=Counter()
    with ref_path.open() as h:
        for line in h:
            r=json.loads(line);key=(r['source_attempt'],r['source_file']);index=r['row']
            if type(index) is not int or index<0 or index in wanted[key]:raise ValueError('invalid/duplicate row reference')
            wanted[key].add(index);roster[r['source_attempt']]+=1
    if dict(roster)!=census['counts'] or sum(roster.values())!=census['total']:raise ValueError('drop reference counts disagree')
    if args.out.exists():raise ValueError('recovery attempt already exists')
    tokenizer_path=root/config['tokenizer'];tokenizer=Tokenizer.from_file(str(tokenizer_path))
    schema_path=root/config['schema'];schema=Draft202012Validator(json.loads(schema_path.read_text()))
    pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'sft/scripts/prepare_posttrain_corpus.py',
        *sorted((ROOT/'sft/src/yuformer_sft').glob('*.py'))]}
    args.out.mkdir(parents=True);output=args.out/'short-prompts.review-only.jsonl';counts=Counter();targets=Counter();inputs=[]
    status={'status':'RECONSTRUCTING_REVIEW_ONLY_NOT_RELEASED','started_at':datetime.now(timezone.utc).isoformat(),
        'source_pins':pins,'config_sha256':sha(args.config),'census_sha256':sha(census_path),
        'reference_sha256':sha(ref_path),'tokenizer_sha256':sha(tokenizer_path),'schema_sha256':sha(schema_path),'scope':config['scope']}
    atomic(args.out/'recovery_status.json',status)
    with output.open('x') as out:
        for (attempt,filename),indices in sorted(wanted.items()):
            source=config['source_attempts'][attempt];acquisition=root/source['acquisition']
            lock_path=acquisition/'source_assets.lock.json';lock=json.loads(lock_path.read_text())
            matches=[a for a in lock['assets'] if a['source_id']==source['source_id'] and a['kind']=='data' and a['file']==filename]
            if len(matches)!=1:raise ValueError('recovery source asset missing/ambiguous')
            asset=matches[0];path=acquisition/'raw'/asset['source_id']/asset['revision']/asset['file']
            receipt=json.loads(path.with_name(path.name+'.receipt.json').read_text());digest=sha(path)
            if (path.is_symlink() or path.stat().st_size!=asset['bytes'] or receipt['status']!='VERIFIED_DOWNLOAD'
                    or receipt['revision']!=asset['revision'] or digest!=receipt['actual_sha256']
                    or (asset['sha256'] and digest!=asset['sha256'])):raise ValueError('recovery source identity differs')
            seen=set();scanned=0
            for index,raw in source_rows(path):
                scanned+=1
                if index not in indices:continue
                r=adapt(raw,{**asset,'actual_sha256':digest},index);prior,reasons=quality(r)
                if prior!='drop' or set(reasons)!={'too_short_prompt'}:raise ValueError('original length-only decision does not replay')
                r['messages']=canonical_messages(r['messages']);m=r['metadata'];encoded=encode_chat(r['messages'],tokenizer)
                m['quality'].update(decision='review',reasons=['short_prompt_requires_language_context_review'])
                m.update(token_count=len(encoded.input_ids),assistant_target_tokens=sum(t!=-100 for t in encoded.labels[1:]),
                    length_bucket='le8k' if len(encoded.input_ids)<=8192 else ('8k_32k' if len(encoded.input_ids)<=32768 else 'over32k'),
                    review_recovery={'original_source_attempt':attempt,'original_decision':'drop','original_reasons':reasons,
                        'source_decision_audit_bound_by_census':True,'automatic_training_admission':False})
                if list(schema.iter_errors(r)):raise ValueError('reconstructed review does not satisfy canonical schema')
                out.write(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
                seen.add(index);counts[attempt]+=1;targets[attempt]+=m['assistant_target_tokens']
                if len(seen)==len(indices):break
            if seen!=indices:raise ValueError('referenced source rows were not all found')
            inputs.append({'source_attempt':attempt,'file':filename,'sha256':digest,'rows_scanned':scanned,'rows_recovered':len(seen),
                'source_lock_sha256':sha(lock_path)})
            out.flush();atomic(args.out/'recovery_status.json',{**status,'updated_at':datetime.now(timezone.utc).isoformat(),'counts':dict(counts)})
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:') and int(line.split()[1])>8*1024**2:raise MemoryError('review recovery exceeds8GiB RSS budget')
        out.flush();os.fsync(out.fileno())
    if dict(counts)!=dict(roster) or any(sha(ROOT/p)!=v for p,v in pins.items()):raise ValueError('recovery counts/source identity differs')
    if sha(args.config)!=status['config_sha256'] or sha(tokenizer_path)!=status['tokenizer_sha256']:raise ValueError('recovery contract changed')
    status.update(status='SHORT_PROMPT_REVIEW_POOL_RECONSTRUCTED_NOT_TRAINING_RELEASE',updated_at=datetime.now(timezone.utc).isoformat(),
        counts=dict(counts),assistant_targets=dict(targets),inputs=inputs,
        output={'file':output.name,'rows':sum(counts.values()),'bytes':output.stat().st_size,'sha256':sha(output)},
        remaining_gates=['independent language/context/content review','global split/benchmark/RL reservation before any promotion'])
    atomic(args.out/'recovery_status.json',status);print(json.dumps({'status':status['status'],'counts':dict(counts),'rows':sum(counts.values())}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True,type=Path);p.add_argument('--out',required=True,type=Path);main(p.parse_args())

#!/usr/bin/env python3
"""Materialize one declared SFT context/split with an independently shuffled mix."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'sft/src'))
from yuformer_sft.curated_reader import curated_records, family_policy_identity
from yuformer_sft.offline_dataset import build_packs, file_sha
from yuformer_sft.source_lineage import implementation_closure, add_lineage, validate_embedded, status_upstream, validate_candidate_audit
from yuformer_sft.tool_context import RECIPE_BINDING

HEX64=re.compile(r"^[0-9a-f]{64}$")
BLOCKER_IDENTITY_FIELDS=(
    "release_blocker_selector_kind", "release_blocker_source_output_sha256",
    "release_blocker_source_recipe_sha256", "release_blocker_source_implementation_sha256",
    "release_blocker_root_review_inventory_sha256")


BLOCKER_RECIPE_FIELDS=frozenset({
    'release_blocker_registry_sha256', *BLOCKER_IDENTITY_FIELDS})


def blocker_identity_fields(source, registry_path, registry_sha256):
    """Preserve genuinely unbound legacy statuses; never drop a source binding."""
    if 'scoped_recipe' not in source:
        return {}
    recipe=source['scoped_recipe']
    if not isinstance(recipe,dict):
        raise ValueError('curation scoped_recipe must be an object')
    declared={key for key in recipe if isinstance(key,str) and key.startswith('release_blocker_')}
    if not declared:
        return {}
    unknown=declared-BLOCKER_RECIPE_FIELDS
    if unknown:
        raise ValueError('scoped recipe has unsupported blocker binding field: '+sorted(unknown)[0])
    # The V5 producer writes these keys as explicit nulls when no registry was
    # consumed. Treat only the complete all-null set as an unbound legacy state.
    if declared == BLOCKER_RECIPE_FIELDS and all(recipe[key] is None for key in BLOCKER_RECIPE_FIELDS):
        return {}
    if registry_path is None or registry_sha256 is None:
        raise ValueError('source-bound blocker recipe requires CLI registry path and SHA')
    source_sha=recipe.get('release_blocker_registry_sha256')
    if not isinstance(source_sha,str) or not HEX64.fullmatch(source_sha):
        raise ValueError('source-bound blocker recipe has an invalid registry SHA pin')
    if source_sha != registry_sha256:
        raise ValueError('CLI blocker registry SHA differs from source-bound recipe')
    if not isinstance(registry_sha256,str) or not HEX64.fullmatch(registry_sha256):
        raise ValueError('CLI blocker registry SHA must be lowercase 64-hex')
    values={key:recipe.get(key) for key in BLOCKER_IDENTITY_FIELDS}
    if values['release_blocker_selector_kind'] != 'source_byte_v1':
        raise ValueError('source-bound blocker recipe has incompatible selector kind')
    for key,value in values.items():
        if key == 'release_blocker_selector_kind':
            continue
        if not isinstance(value,str) or not HEX64.fullmatch(value):
            raise ValueError('source-bound blocker recipe lacks complete valid pin: '+key)
    return values


def build_parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--stage',required=True,choices=['8k','32k']);p.add_argument('--split',required=True,choices=['train','validation','test'])
    p.add_argument('--seq-len',required=True,type=int);p.add_argument('--alignment-packs',required=True,type=int);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--blocker-registry',type=Path);p.add_argument('--blocker-registry-sha256');p.add_argument('--candidate-audit-status',type=Path,required=True);p.add_argument('--candidate-lineage-stage',required=True,choices=['curation','scoped_candidate','family_curation']);return p


def main(args):
    lineage_start=implementation_closure(ROOT,'materialize')
    from tokenizers import Tokenizer
    if args.stage not in ('8k','32k') or args.seq_len!={'8k':8192,'32k':32768}[args.stage]:raise ValueError('SFT stage/context mismatch')
    source_path=args.corpus/'curation_status.json';source_raw=source_path.read_bytes();source=json.loads(source_raw)
    lineage_stage=args.candidate_lineage_stage
    if source.get('lineage',{}).get('stage')!=lineage_stage:raise ValueError('candidate lineage stage differs from invocation pin')
    validate_embedded(ROOT,source,expected_stage=lineage_stage)
    audit_raw=args.candidate_audit_status.read_bytes();audit=json.loads(audit_raw)
    digest=file_sha(args.tokenizer)
    audit_binding=validate_candidate_audit(
        ROOT,audit,candidate=source,candidate_status_sha256=hashlib.sha256(source_raw).hexdigest(),
        candidate_stage=lineage_stage,tokenizer_sha256=digest)
    records=curated_records(args.corpus,branch='sft',stage=args.stage,split=args.split,expected_lineage_stage=lineage_stage)
    if (args.blocker_registry is None) != (args.blocker_registry_sha256 is None):
        raise ValueError('blocker registry path and SHA-256 must be supplied together')
    identity={'curation_status_sha256':hashlib.sha256(source_raw).hexdigest(),'stage':args.stage,'candidate_lineage_stage':lineage_stage,'split':args.split,
        'order':'global independent shuffle SHA k-way merge; no source concatenation',
        'materializer_sha256':file_sha(Path(__file__)),'reader_sha256':file_sha(ROOT/'sft/src/yuformer_sft/curated_reader.py'),
        'packing_implementation_sha256':file_sha(ROOT/'sft/src/yuformer_sft/offline_dataset.py'),
        'release_blocker_registry_sha256':args.blocker_registry_sha256,
        'candidate_audit_status_sha256':hashlib.sha256(audit_raw).hexdigest(),
        'record_to_messages_recipe':RECIPE_BINDING,
        'record_to_messages_recipe_implementation_sha256':lineage_start['implementation_files']['sft/src/yuformer_sft/tool_context.py'],
        'scope':'One declared stage/split only; 32K curriculum short replay needs a separately frozen mixture before production.'}
    lineage=add_lineage(ROOT,'materialize',{},lineage_start,
        input_bindings=[{'name':'curation_status','sha256':hashlib.sha256(source_raw).hexdigest()},{'name':'candidate_audit_status','sha256':hashlib.sha256(audit_raw).hexdigest()},{'name':'tokenizer','sha256':digest}],
        upstream_statuses=[status_upstream(lineage_stage,'curation',str(Path(args.corpus.name)/'curation_status.json'),source_raw,source),status_upstream('candidate_audit','audit',str(Path(args.candidate_audit_status.name)),audit_raw,audit)])['lineage']
    identity['posttrain_lineage']=lineage
    identity.update(family_policy_identity(source,lineage_stage))
    identity.update(blocker_identity_fields(source,args.blocker_registry,args.blocker_registry_sha256))
    manifest=build_packs(records,args.out,tokenizer=Tokenizer.from_file(str(args.tokenizer)),
        tokenizer_sha256=digest,input_identity=identity,seq_len=args.seq_len,alignment_packs=args.alignment_packs,split=args.split,
        blocker_registry_path=args.blocker_registry,blocker_registry_sha256=args.blocker_registry_sha256)
    if manifest['counts']['overlength_records']!=0:raise ValueError('stage selection contained overlength records; packed candidate is not qualified')
    print(json.dumps({'status':manifest['status'],'counts':manifest['counts'],'num_packs':manifest['num_packs'],
        'scope':'Actual full stream token/assistant-target counts checked against final tokenizer; candidate only, no training release.'},sort_keys=True))


if __name__=='__main__':
    main(build_parser().parse_args())

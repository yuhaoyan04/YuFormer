#!/usr/bin/env python3
"""Materialize one declared SFT context/split with an independently shuffled mix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'sft/src'))
from yuformer_sft.curated_reader import curated_records
from yuformer_sft.offline_dataset import build_packs, file_sha


def main(args):
    from tokenizers import Tokenizer
    if args.stage not in ('8k','32k') or args.seq_len!={'8k':8192,'32k':32768}[args.stage]:raise ValueError('SFT stage/context mismatch')
    source=json.loads((args.corpus/'curation_status.json').read_text())
    digest=file_sha(args.tokenizer)
    if digest!=source['tokenizer_sha256']:raise ValueError('packing tokenizer differs from curated corpus')
    records=curated_records(args.corpus,branch='sft',stage=args.stage,split=args.split)
    if (args.blocker_registry is None) != (args.blocker_registry_sha256 is None):
        raise ValueError('blocker registry path and SHA-256 must be supplied together')
    identity={'curation_status_sha256':file_sha(args.corpus/'curation_status.json'),'stage':args.stage,'split':args.split,
        'order':'global independent shuffle SHA k-way merge; no source concatenation',
        'materializer_sha256':file_sha(Path(__file__)),'reader_sha256':file_sha(ROOT/'sft/src/yuformer_sft/curated_reader.py'),
        'packing_implementation_sha256':file_sha(ROOT/'sft/src/yuformer_sft/offline_dataset.py'),
        'release_blocker_registry_sha256':args.blocker_registry_sha256,
        'scope':'One declared stage/split only; 32K curriculum short replay needs a separately frozen mixture before production.'}
    manifest=build_packs(records,args.out,tokenizer=Tokenizer.from_file(str(args.tokenizer)),
        tokenizer_sha256=digest,input_identity=identity,seq_len=args.seq_len,alignment_packs=args.alignment_packs,split=args.split,
        blocker_registry_path=args.blocker_registry,blocker_registry_sha256=args.blocker_registry_sha256)
    if manifest['counts']['overlength_records']!=0:raise ValueError('stage selection contained overlength records; packed candidate is not qualified')
    print(json.dumps({'status':manifest['status'],'counts':manifest['counts'],'num_packs':manifest['num_packs'],
        'scope':'Actual full stream token/assistant-target counts checked against final tokenizer; candidate only, no training release.'},sort_keys=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--stage',required=True,choices=['8k','32k']);p.add_argument('--split',required=True,choices=['train','validation','test'])
    p.add_argument('--seq-len',required=True,type=int);p.add_argument('--alignment-packs',required=True,type=int);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--blocker-registry',type=Path);p.add_argument('--blocker-registry-sha256');main(p.parse_args())

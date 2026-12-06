#!/usr/bin/env python3
"""Review frozen candidate text against authorized GPQA/HLE references.

Questions and answers are never printed. Results are review overlays, not
semantic/pixel decontamination certificates or data/training releases.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sft/src'))
from yuformer_sft.canonical_benchmarks import CanonicalBenchmarkIndex
from yuformer_sft.governance import stable_hash

spec=importlib.util.spec_from_file_location('science_benchmark_audit_io',ROOT/'tools/review_posttrain_components.py')
io=importlib.util.module_from_spec(spec);spec.loader.exec_module(io)
spec=importlib.util.spec_from_file_location('science_benchmark_catalog_contract',ROOT/'tools/prepare_science_benchmark_catalog.py')
catalog_contract=importlib.util.module_from_spec(spec);spec.loader.exec_module(catalog_contract)
MAX_ROWS=4000000
MAX_REFERENCE_TEXT_BYTES=16 << 20


def reference_index(catalog):
    marker=catalog/'catalog_status.json';state=json.loads(marker.read_text())
    if state['status']!='PREPARED_SCIENCE_BENCHMARK_REFERENCE_CATALOG_NEVER_TRAIN' or state['training_allowed'] is not False:
        raise ValueError('science reference catalog incomplete or trainable')
    if any(io.sha(Path(p))!=h for p,h in state['source_and_input_pins'].items()):
        raise ValueError('catalog preparation source/input binding changed')
    references=[];kinds={};fields={};reference_sources={};text_bytes=0;source_counts=Counter();kind_counts=Counter()
    entry=state['outputs']['text.references-only.jsonl'];path=io.safe_file(catalog,'text.references-only.jsonl')
    for row in io.records(path,entry,catalog_contract.MAX_REFERENCES):
        source=row['source_id'];identifier=io.identity(row['reference_id']);kind=row['reference_kind']
        if (row['schema_version']!='yuformer-heldout-text-reference-v1' or row['use']!='benchmark_reference'
                or row['training_allowed'] is not False or kind not in ('question','canary') or identifier in kinds
                or source not in catalog_contract.SOURCES
                or (row['repo'],row['revision'],row['license'].casefold())!=catalog_contract.SOURCES[source]):
            raise ValueError('reference row identity/use/license mismatch')
        body=catalog_contract.text(row['text'],'reference text')
        import hashlib
        if (hashlib.sha256(body.encode()).hexdigest()!=row['text_sha256']
                or stable_hash(['science-heldout-text-v1',source,row['repo'],row['revision'],
                    row['upstream_item_id'],kind,row['source_field'],body])!=identifier):
            raise ValueError('reference content/identity hash mismatch')
        text_bytes+=len(body.encode())
        if text_bytes>MAX_REFERENCE_TEXT_BYTES:raise MemoryError('reference text index exceeds16MiB')
        references.append((identifier,source,body));kinds[identifier]=kind
        fields[identifier]=row['source_field'];reference_sources[identifier]=source
        source_counts[source]+=1;kind_counts[kind]+=1
    if (not references or len(references)!=state['counts']['unique_references']
            or dict(source_counts)!=state['reference_counts']):raise ValueError('reference catalog count mismatch')
    # Variants remain part of the frozen provenance even though lookup uses the
    # deduplicated text table. Never rewrite either input.
    variants=io.safe_file(catalog,'variants.references-only.jsonl');v=state['outputs'][variants.name]
    variants_seen=set();variant_kinds=Counter()
    for row in io.records(variants,v,4*catalog_contract.MAX_SOURCE_ROWS):
        identifier=row['reference_id'];key=(row['asset'],row['source_row'],row['field'])
        if (identifier not in kinds or key in variants_seen or type(row['source_row']) is not int
                or row['source_row']<0 or row['field']!=fields[identifier]
                or row['asset'].split('/',1)[0]!=reference_sources[identifier]):
            raise ValueError('reference variant provenance/identity mismatch')
        variants_seen.add(key);variant_kinds[kinds[identifier]]+=1
    if (len(variants_seen)!=state['counts']['reference_variants']
            or variant_kinds['question']!=state['counts']['question_variants']
            or variant_kinds['canary']!=state['counts']['canary_variants']):raise ValueError('reference variant counts differ')
    index=CanonicalBenchmarkIndex(references);io.rss_guard()
    return index,kinds,dict(kind_counts),{str(marker):io.sha(marker),str(path):io.sha(path),str(variants):io.sha(variants)}


def audit(catalog,corpus,out,scratch,*,kind,independent_audit=None):
    catalog,corpus,out,scratch=map(Path,(catalog,corpus,out,scratch))
    if kind not in ('curated','science_source'):raise ValueError('explicit supported candidate kind required')
    if out.exists() or scratch.exists():raise ValueError('new immutable audit output/scratch required')
    for target in (out,scratch):
        for origin in (catalog,corpus):
            if target.resolve().is_relative_to(origin.resolve()) or origin.resolve().is_relative_to(target.resolve()):
                raise ValueError('audit output/scratch must be disjoint from inputs')
    if out.resolve().is_relative_to(scratch.resolve()) or scratch.resolve().is_relative_to(out.resolve()):
        raise ValueError('audit publication and scratch must be disjoint')
    marker=corpus/('curation_status.json' if kind=='curated' else 'preparation_status.json')
    parent=json.loads(marker.read_text());pins={str(marker):io.sha(marker)}
    if kind=='curated':
        if parent['status']!='CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE' or independent_audit is None:
            raise ValueError('completed independently audited candidate pool required')
        independent_audit=Path(independent_audit);control=json.loads(independent_audit.read_text())
        if (control['status']!='PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
                or control['curation_status_sha256']!=pins[str(marker)]
                or control['tokenizer_sha256']!=parent['tokenizer_sha256']):raise ValueError('independent audit binding mismatch')
        pins[str(independent_audit)]=io.sha(independent_audit)
        expected=control['counts']['rows']
    else:
        if (parent['status']!='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE'
                or parent['phase']!='complete' or not parent['database']['writer_closed']):
            raise ValueError('science source incomplete; never read a live database')
        expected=parent['variant_reconciliation']['unique_records']
        if expected!=parent['full_output_schema_audited_rows']:raise ValueError('science output accounting differs')
    if type(expected) is not int or not 0<expected<=MAX_ROWS:raise ValueError('candidate row budget invalid')
    index,kinds,kind_counts,reference_pins=reference_index(catalog);pins.update(reference_pins)
    for p in [Path(__file__).resolve(),ROOT/'tools/prepare_science_benchmark_catalog.py',
              ROOT/'tools/review_posttrain_components.py',*sorted((ROOT/'sft/src').rglob('*.py'))]:pins[str(p)]=io.sha(p)
    scratch.parent.mkdir(parents=True,exist_ok=True)
    filesystem=subprocess.check_output(['stat','-f','-c','%T',str(scratch.parent)],text=True).strip()
    if filesystem in ('nfs','nfs4','cifs','smb2'):raise ValueError('benchmark audit scratch must be local')
    scratch.mkdir();out.mkdir(parents=True)
    db=sqlite3.connect(scratch/'seen.sqlite');db.execute('PRAGMA cache_size=-16384');db.execute('CREATE TABLE seen(id TEXT PRIMARY KEY)')
    counts=Counter(records=0,files=0,review_required=0,matched_records=0,budget_review_records=0)
    cohorts=Counter();hit_cohorts=Counter();started=datetime.now(timezone.utc).isoformat();last_publish=0.
    def unchanged():
        if any(io.sha(Path(p))!=h for p,h in pins.items()):raise ValueError('benchmark audit source/input changed')
        io.rss_guard()
    def progress(status='SCANNING_SCIENCE_BENCHMARK_REFERENCES_NOT_RELEASED',**extra):
        nonlocal last_publish
        io.atomic(out/'audit_status.json',{'status':status,'started_at':started,
            'updated_at':datetime.now(timezone.utc).isoformat(),'candidate_kind':kind,'counts':dict(counts),
            'cohort_rows':dict(cohorts),'overlap_cohorts':dict(hit_cohorts),'final_data_release_issued':False,**extra})
        last_publish=time.monotonic()
    try:
        progress()
        output=out/'overlaps.review-only.jsonl'
        with output.open('x') as hits:
            for relative,entry in sorted(parent['outputs'].items()):
                name=relative if kind=='curated' else entry['file'];path=io.safe_file(corpus,name)
                parts=Path(name).parts
                if kind=='curated' and (len(parts)!=5 or parts[0] not in ('sft','rl') or parts[2] not in ('train','validation','test')):
                    raise ValueError('candidate cohort path invalid')
                for row in io.records(path,entry,MAX_ROWS):
                    identifier=io.identity(row['sample_id']);meta=row['metadata'];split=row['split'];decision=meta['quality']['decision']
                    if split not in ('train','validation','test') or not isinstance(row['messages'],list):raise ValueError('invalid candidate record')
                    if kind=='curated':
                        branch,stage,declared_split,source=parts[:4]
                        if (row['schema_version']!='yuformer-posttrain-v2' or decision!='candidate' or split!=declared_split
                                or meta['source_id']!=source or meta['selected_curriculum']!=stage
                                or (meta['use'].startswith('rl_'))!=(branch=='rl')):raise ValueError('selected cohort/metadata mismatch')
                    else:
                        branch='sft';source=meta['source_id']
                        if (row['schema_version']!='yuformer-posttrain-v1' or source!='open_science_reasoning_2'
                                or meta['use']!='sft' or decision not in ('candidate','review')
                                or name!=f'sft.{split}.{decision}.jsonl'):raise ValueError('science source output/metadata mismatch')
                    db.execute('INSERT INTO seen VALUES(?)',(identifier,))
                    result=index.scan(row['messages']);cohort=f'{branch}.{split}'
                    counts['records']+=1;cohorts[cohort]+=1
                    if counts['records']>MAX_ROWS:raise MemoryError('whole pool row budget exceeded')
                    if result['status']!='NO_MATCH_UNDER_DECLARED_POLICY':
                        counts['review_required']+=1;hit_cohorts[cohort]+=1
                        ids=result['references']
                        if any(value not in kinds for value in ids):raise ValueError('unknown matched reference ID')
                        counts['matched_records']+=bool(ids)
                        # A scan can retain exact hits before exhausting its
                        # retrieval budget; the two counters may overlap.
                        counts['budget_review_records']+=('BUDGET' in result['status'] or not bool(ids))
                        hits.write(json.dumps({'sample_id':identifier,'file':name,'split':split,'source_id':source,
                            'original_decision':decision,'overlap':result,'matched_reference_kinds':sorted({kinds[v] for v in ids}),
                            'decision':'REVIEW_ONLY_NO_AUTOMATIC_DROP_OR_RELEASE'},sort_keys=True)+'\n')
                    if counts['records']%5000==0:
                        hits.flush();db.commit();unchanged()
                        if time.monotonic()-last_publish>=300:progress()
                counts['files']+=1
            hits.flush();os.fsync(hits.fileno())
        if counts['records']!=expected:raise ValueError('whole candidate pool count differs')
        if kind=='curated':
            for branch in ('sft','rl'):
                for split in ('train','validation','test'):
                    if (cohorts[f'{branch}.{split}']!=control['counts'].get(f'{branch}.{split}',0)
                            or cohorts[f'{branch}.{split}']!=parent['counts'].get(f'selected_{branch}_{split}',0)):
                        raise ValueError('whole candidate branch/split count differs')
        unchanged();db.commit()
        progress('SCIENCE_BENCHMARK_REVIEW_COMPUTED_NOT_TRAINING_RELEASE',
            output={'file':output.name,'rows':counts['review_required'],'bytes':output.stat().st_size,'sha256':io.sha(output)},
            source_and_input_pins=pins,reference_counts=dict(index.counts),reference_kind_counts=kind_counts,
            too_short_for_task_body_index=index.too_short,pixel_contamination_covered=False,
            scope='Frozen full declared candidate outputs, all user/assistant/reasoning text; authorized GPQA revision stems/HLE '
                'stems/canaries under existing exact/canonical/multi-anchor policy. Hits and budgets require review, never automatic '
                'drop/promotion. No semantic/paraphrase/pixel completeness, raw rejected science teacher coverage, benchmark scoring, '
                'complement cleanliness, data/pack/training release or GPU claim. Existing candidate metadata is unchanged.')
        return json.loads((out/'audit_status.json').read_text())
    except BaseException as exc:
        progress('FAIL_SCIENCE_BENCHMARK_AUDIT_NO_RELEASE',error_type=type(exc).__name__)
        raise
    finally:
        db.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('catalog','corpus','out','scratch'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--kind',choices=('curated','science_source'),required=True)
    parser.add_argument('--independent-audit',type=Path)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('benchmark audit requires CUDA hidden')
    os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
    spec=importlib.util.spec_from_file_location('science_benchmark_audit_memory',ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    memory=importlib.util.module_from_spec(spec);spec.loader.exec_module(memory)
    admission=memory.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not admission['admitted']:raise RuntimeError('original raw16/effective32GiB guard refused science benchmark audit')
    signal.signal(signal.SIGTERM,lambda signum,frame: (_ for _ in ()).throw(KeyboardInterrupt('benchmark audit SIGTERM')))
    result=audit(args.catalog,args.corpus,args.out,args.scratch,kind=args.kind,independent_audit=args.independent_audit)
    print(json.dumps({'status':result['status'],'counts':result['counts']}),flush=True)

"""Real synthetic family-policy method -> reader -> CLI packer integration draft.

The author did not run/import/compile this file. It exercises the production
FamilyPolicy.apply/reasons methods over a tiny indexed SQLite holds table,
actual lineage API, actual reader, tokenizer and materializer subprocess.
It does not claim a full science/curation producer or actual hold DB audit.
"""
from collections import Counter, OrderedDict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from lineage_test_fixtures import (
    copy_full_materialize_closure, load_lineage_api, write_bound_status,
    make_audit_status,
)
from test_materializer_cli import write_tokenizer
from yuformer_sft.curated_reader import curated_records

ROOT=Path(__file__).resolve().parents[2]
LEDGER_SHA='f'*64


def digest(raw):return hashlib.sha256(raw).hexdigest()


def canonical(value):
 return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def family_policy():
 path=ROOT/'tools/posttrain_family_policy.py'
 spec=importlib.util.spec_from_file_location('actual_family_policy_for_synthetic_pack',path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 policy=module.FamilyPolicy.__new__(module.FamilyPolicy)
 policy.db=sqlite3.connect(':memory:')
 policy.db.execute('CREATE TABLE holds(family TEXT,reason TEXT,PRIMARY KEY(family,reason))')
 policy.raw=None;policy.cache=OrderedDict();policy.applied=Counter();policy.ledger_sha256=LEDGER_SHA
 return policy


def prepare(tmp_path,*,mutation=None):
 project=tmp_path/'project'
 copy_full_materialize_closure(ROOT,project)
 tokenizer=tmp_path/'tokenizer.json';tokenizer_sha=write_tokenizer(tokenizer)
 tokenizer_raw=tokenizer.read_bytes()
 corpus=tmp_path/'corpus';corpus.mkdir()
 policy=family_policy();outputs={};all_records=[]
 try:
  for source,keys in [('a',['1','7']),('b',['2','5'])]:
   for key in keys:
    family=digest(('synthetic family '+source+key).encode())
    if mutation=='held'and source+key=='a1':
     policy.db.execute('INSERT INTO holds VALUES(?,?)',(family,'SYNTHETIC_MANUAL_HOLD'))
    record={'schema_version':'yuformer-posttrain-v1','sample_id':digest((source+key).encode()),
     'source':'synthetic/repo','source_revision':'b'*40,'license':'MIT','split':'train',
     'messages':[{'role':'user','content':'synthetic question '+source+key},
                 {'role':'assistant','content':'synthetic answer '+source+key}],
     'metadata':{'source_id':source,'use':'sft_math','task':'math','language':'en',
      'source_asset_sha256':'e'*64,'quality':{'decision':'candidate','reasons':[]},
      'curation':{'shuffle_key':key*64,'canonical_question_sha256':family}}}
    # These are actual production policy lookup and mutation calls, not mocks.
    policy.apply(record)
    proof=record['metadata']['curation']['family_review_policy']
    assert proof['ledger_status_sha256']==LEDGER_SHA
    if source+key=='a1':
     if mutation=='held':
      assert record['metadata']['quality']['decision']=='review'
      assert proof['status']=='HELD_FAMILY_REVIEW'
      # Model a downstream selector bug which incorrectly promotes a held row.
      # The new reader must independently reject its surviving policy evidence.
      record['metadata']['quality']['decision']='candidate'
     elif mutation=='wrong-ledger':proof['ledger_status_sha256']='0'*64
     elif mutation=='missing-proof':del record['metadata']['curation']['family_review_policy']
     elif mutation=='reason-code':proof['reason_codes']=['SYNTHETIC_UNRESOLVED']
     elif mutation=='unreservable':record['metadata']['curation']['canonical_question_sha256']='UNRESERVABLE'
    all_records.append(record)
  assert policy.applied['rows']==4
 finally:policy.close()
 for source in ('a','b'):
  selected=[row for row in all_records if row['metadata']['source_id']==source]
  relative='sft/8k/train/'+source+'/part-00000.jsonl'
  raw=b''.join(canonical(record)+b'\n'for record in selected)
  path=corpus/relative;path.parent.mkdir(parents=True);path.write_bytes(raw)
  outputs[relative]={'file':relative,'rows':len(selected),'bytes':len(raw),'sha256':digest(raw)}
 status={'status':'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE','tokenizer_sha256':tokenizer_sha,
         'family_review_ledger_status_sha256':LEDGER_SHA,'outputs':outputs}
 payload=b''.join(canonical(row)+b'\n'for row in all_records)
 status,raw,_=write_bound_status(corpus/'curation_status.json',project,status,'family_curation',
   inputs={'synthetic_selected_rows':payload,'tokenizer':tokenizer_raw,'synthetic_family_hold_db_contract':b'indexed synthetic SQLite holds'})
 roster_payload=b'{"synthetic":"reservation"}\n'
 reservation,reservation_raw,_=write_bound_status(tmp_path/'reservation_status.json',project,
  {'status':'PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE',
   'output':{'file':'synthetic-roster.jsonl','sha256':digest(roster_payload)}},
  'question_reservation',inputs={'synthetic_roster':roster_payload})
 audit_path=tmp_path/'candidate-audit.json'
 audit,audit_raw,_=make_audit_status(project,tokenizer_raw=tokenizer_raw,candidate_status=status,
  candidate_raw=raw,candidate_path='corpus/curation_status.json',reservation_status=reservation,
  reservation_raw=reservation_raw,reservation_path='reservation_status.json',audit_path=audit_path,
  fixture_payload=payload)
 return {'project':project,'corpus':corpus,'tokenizer':tokenizer,'audit_path':audit_path,
         'status':status,'audit':audit,'candidate_raw':raw,'audit_raw':audit_raw}


def run_cli(bundle,tmp_path,*,lineage_stage='family_curation'):
 out=tmp_path/'packs'
 command=[sys.executable,str(bundle['project']/'sft/scripts/materialize_curated_packs.py'),
 '--corpus',str(bundle['corpus']),'--tokenizer',str(bundle['tokenizer']),
 '--stage','8k','--split','train','--seq-len','8192','--alignment-packs','1',
 '--candidate-audit-status',str(bundle['audit_path']),'--candidate-lineage-stage',lineage_stage,
 '--out',str(out)]
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
          OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 return subprocess.run(command,capture_output=True,text=True,timeout=120,env=env),out


def test_actual_family_policy_rows_reader_merge_and_materializer_cli_retain_family_identity(tmp_path):
 bundle=prepare(tmp_path)
 rows=list(curated_records(bundle['corpus'],branch='sft',stage='8k',split='train',expected_lineage_stage='family_curation'))
 assert [row['metadata']['curation']['shuffle_key']for row in rows]==[key*64 for key in ('1','2','5','7')]
 assert all(row['metadata']['curation']['family_review_policy']['ledger_status_sha256']==LEDGER_SHA for row in rows)
 result,out=run_cli(bundle,tmp_path)
 assert result.returncode==0,result.stderr
 manifest=json.loads((out/'manifest.json').read_text())
 assert manifest['status']=='PACKED_CANDIDATE_NOT_TRAINING_RELEASE'
 assert manifest['counts']['records']==4
 identity=manifest['input_identity']
 assert identity['candidate_lineage_stage']=='family_curation'
 assert identity['family_review_ledger_status_sha256']==LEDGER_SHA
 assert identity['candidate_audit_status_sha256']==digest(bundle['audit_raw'])
 parents=identity['posttrain_lineage']['upstream_statuses']
 assert any(row['stage']=='family_curation'and row['artifact_id']=='curation'for row in parents)
 assert any(row['stage']=='candidate_audit'and row['artifact_id']=='audit'for row in parents)
 assert all(row['stage']!='curation'for row in parents)


@pytest.mark.parametrize('mutation',['held','wrong-ledger','missing-proof','reason-code','unreservable'])
def test_actual_reader_rejects_held_or_unbound_family_candidate_before_yield(mutation,tmp_path):
 bundle=prepare(tmp_path,mutation=mutation)
 with pytest.raises(ValueError,match='family'):
  list(curated_records(bundle['corpus'],branch='sft',stage='8k',split='train',expected_lineage_stage='family_curation'))


def test_actual_cli_rejects_promoted_held_row_without_packed_manifest(tmp_path):
 bundle=prepare(tmp_path,mutation='held')
 result,out=run_cli(bundle,tmp_path)
 assert result.returncode!=0
 assert 'held' in result.stderr
 assert not(out/'manifest.json').exists()


def test_family_candidate_cannot_be_invoked_as_legacy_curation(tmp_path):
 bundle=prepare(tmp_path)
 result,out=run_cli(bundle,tmp_path,lineage_stage='curation')
 assert result.returncode!=0
 assert 'lineage stage differs' in result.stderr
 assert not(out/'manifest.json').exists()


def test_family_audit_selector_cannot_be_replaced_by_baseline_audit_claim(tmp_path):
 bundle=prepare(tmp_path)
 api=load_lineage_api(bundle['project'])
 audit=bundle['audit'];audit['candidate_lineage_stage']='curation'
 # Rebind real current candidate_audit closure so this tests the selector,
 # rather than failing first on a stale source/receipt digest.
 audit['lineage']=api.make_binding(bundle['project'],'candidate_audit',
  input_bindings=audit['lineage']['input_bindings'],upstream_statuses=audit['lineage']['upstream_statuses'])
 bundle['audit_path'].write_bytes(canonical(audit)+b'\n')
 result,out=run_cli(bundle,tmp_path)
 assert result.returncode!=0
 assert 'candidate audit stage differs' in result.stderr
 assert not(out/'manifest.json').exists()


def test_materializer_and_family_closures_include_each_required_source_and_reject_selector_mutation(tmp_path):
 bundle=prepare(tmp_path);api=load_lineage_api(bundle['project'])
 expected={'sft/scripts/materialize_curated_packs.py','sft/src/yuformer_sft/curated_reader.py',
           'tools/curate_posttrain_with_family_policy.py','tools/posttrain_family_policy.py',
           'tools/stream_jsonl_questions.py','tools/prepare_science_benchmark_catalog.py',
           'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'}
 assert expected.issubset(set(api.STAGE_FILES['materialize']))
 assert set(api.STAGE_FILES['family_curation']).issubset(set(api.STAGE_FILES['materialize']))
 altered=bundle['project']/'tools/curate_posttrain_with_family_policy.py'
 altered.write_bytes(altered.read_bytes()+b'\n# synthetic source identity mutation\n')
 result,out=run_cli(bundle,tmp_path)
 assert result.returncode!=0
 assert 'source implementation/policy closure mismatch' in result.stderr
 assert not(out/'manifest.json').exists()

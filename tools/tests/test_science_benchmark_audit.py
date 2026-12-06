import copy
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('science_benchmark_audit',ROOT/'tools/audit_science_benchmark_overlaps.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
spec=importlib.util.spec_from_file_location('science_benchmark_catalog_fixtures',ROOT/'tools/tests/test_science_benchmark_catalog.py')
fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)


def write(path,value):path.write_text(json.dumps(value,sort_keys=True))


def record(n,*,split='train',branch='sft',messages=None):
    return {'schema_version':'yuformer-posttrain-v2','sample_id':f'{n:064x}','split':split,
        'messages':messages or [{'role':'user','content':'Independent unrelated prompt with no shared reference stem.'}],
        'metadata':{'source_id':'source','use':'sft' if branch=='sft' else 'rl_math',
            'selected_curriculum':'8k' if branch=='sft' else 'initial8k','quality':{'decision':'candidate'}}}


def setup(tmp_path):
    acquisition,assets=fixtures.fixture(tmp_path)
    catalog=tmp_path/'catalog';m.catalog_contract.prepare(acquisition,catalog,tmp_path/'catalog_scratch')
    corpus=tmp_path/'corpus';corpus.mkdir()
    rows=[record(1,messages=[{'role':'user','content':'Please analyze this.'},
        {'role':'assistant','content':'An answer.','reasoning_content':'Earlier scientific question with complete text?'}]),
        record(2,branch='rl',split='validation',messages=[{'role':'user','content':'Synthetic HLE canary sentinel.'}]),
        record(3,split='test'),
        record(4,messages=[{'role':'user','content':'Final scientific question'},
            {'role':'assistant','content':'with complete text?'}])]
    parent={'status':'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE','outputs':{},'counts':{},'tokenizer_sha256':'a'*64}
    grouped={}
    for row in rows:
        meta=row['metadata'];branch='rl' if meta['use'].startswith('rl_') else 'sft'
        name=f"{branch}/{meta['selected_curriculum']}/{row['split']}/source/part.jsonl"
        grouped.setdefault(name,[]).append(row)
        key=f"selected_{branch}_{row['split']}";parent['counts'][key]=parent['counts'].get(key,0)+1
    for name,values in grouped.items():
        path=corpus/name;path.parent.mkdir(parents=True);path.write_text(''.join(json.dumps(r)+'\n' for r in values))
        parent['outputs'][name]={'rows':len(values),'bytes':path.stat().st_size,'sha256':m.io.sha(path)}
    write(corpus/'curation_status.json',parent)
    audit=tmp_path/'independent.json'
    write(audit,{'status':'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE','curation_status_sha256':m.io.sha(corpus/'curation_status.json'),
        'tokenizer_sha256':'a'*64,'counts':{'rows':4,'sft.train':2,'sft.test':1,'rl.validation':1}})
    return catalog,corpus,audit,parent


def run(tmp_path,catalog,corpus,audit):
    return m.audit(catalog,corpus,tmp_path/'out',tmp_path/'scratch',kind='curated',independent_audit=audit)


def test_all_fields_revision_and_canary_review_without_cross_message_false_match_or_input_edits(tmp_path):
    catalog,corpus,audit,parent=setup(tmp_path)
    before={str(p):m.io.sha(p) for folder in (catalog,corpus) for p in folder.rglob('*') if p.is_file()}
    result=run(tmp_path,catalog,corpus,audit)
    assert result['status']=='SCIENCE_BENCHMARK_REVIEW_COMPUTED_NOT_TRAINING_RELEASE'
    assert result['counts']['records']==4 and result['counts']['review_required']==2
    assert result['final_data_release_issued'] is False and result['pixel_contamination_covered'] is False
    hits=[json.loads(s) for s in (tmp_path/'out/overlaps.review-only.jsonl').read_text().splitlines()]
    assert {r['sample_id'] for r in hits}=={f'{1:064x}',f'{2:064x}'}
    assert {k for r in hits for k in r['matched_reference_kinds']}=={'question','canary'}
    assert all(m.io.sha(Path(p))==h for p,h in before.items())


def test_budget_exhaustion_with_retained_exact_hits_counts_both_match_and_unresolved_budget(tmp_path,monkeypatch):
    catalog,corpus,audit,parent=setup(tmp_path)
    original=m.reference_index
    def index_with_known_hit_and_budget(path):
        index,kinds,counts,pins=original(path)
        reference=next(iter(kinds))
        index.scan=lambda messages:{'status':'REVIEW_MATCH_BUDGET_EXCEEDED','references':[reference]}
        return index,kinds,counts,pins
    monkeypatch.setattr(m,'reference_index',index_with_known_hit_and_budget)
    result=run(tmp_path,catalog,corpus,audit)
    assert result['counts']['matched_records']==4 and result['counts']['review_required']==4
    assert result['counts']['budget_review_records']==4


@pytest.mark.parametrize('damage',['incomplete_catalog','reference_hash','variant_hash','variant_identity','count','parent_audit','tokenizer'])
def test_catalog_and_independent_input_bindings_fail_before_candidate_scan(tmp_path,damage):
    catalog,corpus,audit,parent=setup(tmp_path);path=catalog/'catalog_status.json';state=json.loads(path.read_text())
    if damage=='incomplete_catalog':state['status']='PREPARING_HELDOUT_REFERENCES_NEVER_TRAIN'
    if damage=='reference_hash':(catalog/'text.references-only.jsonl').write_text('tamper')
    if damage=='variant_hash':(catalog/'variants.references-only.jsonl').write_text('tamper')
    if damage=='variant_identity':
        p=catalog/'variants.references-only.jsonl';rows=[json.loads(s) for s in p.read_text().splitlines()]
        rows[0]['reference_id']='0'*64;p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        state['outputs'][p.name].update(bytes=p.stat().st_size,sha256=m.io.sha(p))
    if damage=='count':state['counts']['unique_references']+=1
    if damage=='parent_audit':
        value=json.loads(audit.read_text());value['curation_status_sha256']='0'*64;write(audit,value)
    if damage=='tokenizer':
        value=json.loads(audit.read_text());value['tokenizer_sha256']='0'*64;write(audit,value)
    write(path,state)
    with pytest.raises((ValueError,json.JSONDecodeError)):run(tmp_path,catalog,corpus,audit)
    assert not (tmp_path/'scratch').exists()


@pytest.mark.parametrize('damage',['row_sha','duplicate_id','total_count'])
def test_candidate_full_identity_and_accounting_are_not_only_prefix_checks(tmp_path,damage):
    catalog,corpus,audit,parent=setup(tmp_path);name=next(n for n in parent['outputs'] if n.startswith('sft/8k/train'))
    path=corpus/name
    if damage=='row_sha':path.write_text(path.read_text()+' ')
    if damage=='duplicate_id':
        rows=[json.loads(s) for s in path.read_text().splitlines()];rows[1]['sample_id']=rows[0]['sample_id'];path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        parent['outputs'][name].update(bytes=path.stat().st_size,sha256=m.io.sha(path));write(corpus/'curation_status.json',parent)
        value=json.loads(audit.read_text());value['curation_status_sha256']=m.io.sha(corpus/'curation_status.json');write(audit,value)
    if damage=='total_count':
        value=json.loads(audit.read_text());value['counts']['rows']+=1;write(audit,value)
    with pytest.raises((ValueError,sqlite3.IntegrityError)):run(tmp_path,catalog,corpus,audit)
    assert json.loads((tmp_path/'out/audit_status.json').read_text())['status'].startswith('FAIL_')


def test_closed_prepared_source_scans_published_jsonls_without_opening_sqlite(tmp_path):
    catalog,corpus,control,parent=setup(tmp_path);source=tmp_path/'prepared';source.mkdir()
    rows=[record(11),record(12,split='validation',messages=[{'role':'user','content':'Synthetic GPQA canary sentinel.'}])]
    status={'status':'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE','phase':'complete',
        'database':{'writer_closed':True,'file':'not-present-and-must-not-be-read.sqlite'},
        'variant_reconciliation':{'unique_records':2},'full_output_schema_audited_rows':2,'outputs':{}}
    for row in rows:
        row['schema_version']='yuformer-posttrain-v1';row['metadata']['source_id']='open_science_reasoning_2'
        decision='review' if row['split']=='validation' else 'candidate';row['metadata']['quality']['decision']=decision
        name=f"sft.{row['split']}.{decision}.jsonl";p=source/name;p.write_text(json.dumps(row)+'\n')
        status['outputs'][name.removesuffix('.jsonl')]={'file':name,'rows':1,'bytes':p.stat().st_size,'sha256':m.io.sha(p)}
    write(source/'preparation_status.json',status)
    result=m.audit(catalog,source,tmp_path/'out',tmp_path/'scratch',kind='science_source')
    assert result['counts']['records']==2 and result['counts']['review_required']==1


def test_active_source_is_rejected_before_reference_index_or_database_reads(tmp_path):
    catalog,corpus,control,parent=setup(tmp_path);source=tmp_path/'prepared';source.mkdir()
    write(source/'preparation_status.json',{'status':'BUILDING_STRUCTURAL_SCIENCE_SOURCE_NOT_TRAINING_RELEASE'})
    with pytest.raises(ValueError,match='incomplete'):
        m.audit(catalog,source,tmp_path/'out',tmp_path/'scratch',kind='science_source')
    assert not (tmp_path/'scratch').exists()


def test_reference_memory_budget_and_network_scratch_are_admission_failures(tmp_path,monkeypatch):
    catalog,corpus,audit,parent=setup(tmp_path);monkeypatch.setattr(m,'MAX_REFERENCE_TEXT_BYTES',1)
    with pytest.raises(MemoryError):run(tmp_path,catalog,corpus,audit)
    monkeypatch.setattr(m,'MAX_REFERENCE_TEXT_BYTES',16<<20)
    monkeypatch.setattr(m.subprocess,'check_output',lambda *a,**kw:'nfs\n')
    with pytest.raises(ValueError,match='local'):run(tmp_path,catalog,corpus,audit)


def test_source_marker_change_during_scan_is_recorded(tmp_path,monkeypatch):
    catalog,corpus,audit,parent=setup(tmp_path);original=m.CanonicalBenchmarkIndex.scan;changed=False
    def mutate(self,messages):
        nonlocal changed
        if not changed:
            changed=True;p=corpus/'curation_status.json';p.write_text(p.read_text()+'\n')
        return original(self,messages)
    monkeypatch.setattr(m.CanonicalBenchmarkIndex,'scan',mutate)
    with pytest.raises(ValueError,match='changed'):run(tmp_path,catalog,corpus,audit)
    assert json.loads((tmp_path/'out/audit_status.json').read_text())['status'].startswith('FAIL_')


def test_interruption_replaces_running_marker_with_failure(tmp_path,monkeypatch):
    catalog,corpus,audit,parent=setup(tmp_path)
    def interrupt(*args):raise KeyboardInterrupt('synthetic benchmark stop')
    monkeypatch.setattr(m.CanonicalBenchmarkIndex,'scan',interrupt)
    with pytest.raises(KeyboardInterrupt):run(tmp_path,catalog,corpus,audit)
    assert json.loads((tmp_path/'out/audit_status.json').read_text())['error_type']=='KeyboardInterrupt'


def test_match_budget_is_review_not_an_empty_clean_result(tmp_path,monkeypatch):
    catalog,corpus,audit,parent=setup(tmp_path)
    monkeypatch.setattr(m.CanonicalBenchmarkIndex,'scan',lambda *a:{'status':'REVIEW_MATCH_BUDGET_EXCEEDED','references':[]})
    result=run(tmp_path,catalog,corpus,audit)
    assert result['counts']['review_required']==result['counts']['budget_review_records']==4
    assert result['counts']['matched_records']==0 and result['final_data_release_issued'] is False

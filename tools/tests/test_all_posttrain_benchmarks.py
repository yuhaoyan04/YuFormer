import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[2]


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


m=module('all_reference_audit_tests',ROOT/'tools/audit_all_posttrain_benchmarks.py')
io=module('all_reference_audit_test_io',ROOT/'tools/review_posttrain_components.py')
fixtures=module('all_reference_catalog_test_fixtures',ROOT/'tools/tests/test_science_benchmark_catalog.py')


def write(path,value):path.write_text(json.dumps(value,sort_keys=True))


def acquisition(root,sources=('math500_eval',)):
    folder=root/'declared';folder.mkdir()
    assets=[]
    for source in sources:
        revision='d'*40;name=source+'.jsonl';path=folder/'raw'/source/revision/name
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({m.FIELDS[source]:'Complete independent benchmark question for '+source+'?',
                                    'answer':'GOLD_MUST_NOT_APPEAR_IN_OUTPUT'})+'\n')
        asset={'repo':'synthetic/'+source,'revision':revision,'source_id':source,'file':name,
               'kind':'data','use':'benchmark_reference','bytes':path.stat().st_size,'sha256':io.sha(path)}
        assets.append(asset)
        write(path.with_name(path.name+'.receipt.json'),{'status':'VERIFIED_DOWNLOAD','actual_sha256':io.sha(path)})
    write(folder/'source_assets.lock.json',{'assets':assets})
    write(folder/'download_status.json',{'status':'VERIFIED_ALL_DOWNLOADS','completed':len(assets),'total':len(assets)})
    return folder,assets


def load(root,sources=('math500_eval',)):
    return m.original_references(root,['declared'],set(sources),io)


def test_verified_original_references_have_stable_ids_and_no_gold_in_index_metadata(tmp_path):
    folder,assets=acquisition(tmp_path)
    index,kinds,pins=load(tmp_path)
    assert index.counts=={'math500_eval':1} and len(kinds)==1
    assert all(len(x)==64 for x in kinds)
    hit=index.scan([{'role':'assistant','reasoning_content':'Complete independent benchmark question for math500_eval?'}])
    assert hit['status'].startswith('REVIEW_') and set(hit['references'])==set(kinds)
    assert all(io.sha(Path(p))==h for p,h in pins.items())


def test_legacy_decontamination_only_assets_are_reference_only_without_rewriting_original_lock(tmp_path):
    folder,assets=acquisition(tmp_path)
    assets[0]['use']='decontamination_only'
    write(folder/'source_assets.lock.json',{'assets':assets})
    before=io.sha(folder/'source_assets.lock.json')
    index,kinds,pins=load(tmp_path)
    assert index.counts=={'math500_eval':1} and kinds
    assert io.sha(folder/'source_assets.lock.json')==before


@pytest.mark.parametrize('damage',['receipt','sha','bytes','use','revision','unknown_source','missing_source','boolean_count'])
def test_bad_source_assets_or_incomplete_source_roster_fail_closed(tmp_path,damage):
    folder,assets=acquisition(tmp_path);asset=assets[0]
    path=folder/'raw'/asset['source_id']/asset['revision']/asset['file']
    if damage=='receipt':write(path.with_name(path.name+'.receipt.json'),{'status':'INCOMPLETE','actual_sha256':io.sha(path)})
    if damage=='sha':path.write_text(path.read_text()+' ')
    if damage=='bytes':asset['bytes']+=1
    if damage=='use':asset['use']='sft'
    if damage=='revision':asset['revision']='../unsafe'
    if damage=='unknown_source':asset['source_id']='unapproved'
    if damage=='boolean_count':write(folder/'download_status.json',{'status':'VERIFIED_ALL_DOWNLOADS','completed':True,'total':True})
    write(folder/'source_assets.lock.json',{'assets':assets})
    with pytest.raises(ValueError):
        load(tmp_path,('math500_eval','gsm8k_eval') if damage=='missing_source' else ('math500_eval',))


def test_projected_parquet_disables_prebuffer_and_never_decodes_answer_or_tests(tmp_path,monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path=tmp_path/'questions.parquet'
    pq.write_table(pa.table({'question':['First original question?','Second original question?'],
                             'answer':['PRIVATE_GOLD','PRIVATE_GOLD'],'tests':['unused','unused']}),path,row_group_size=1)
    real=pq.ParquetFile;calls=[]
    class Checked:
        def __init__(self,*args,**kwargs):
            assert kwargs==dict(pre_buffer=False,memory_map=False,buffer_size=1<<20)
            self.actual=real(*args,**kwargs);calls.append(self)
        def __enter__(self):return self
        def __exit__(self,*args):self.actual.close();self.closed=True
        def __getattr__(self,key):return getattr(self.actual,key)
        def iter_batches(self,**kwargs):
            assert kwargs['columns']==['question'] and kwargs['batch_size']==4 and kwargs['use_threads'] is False
            return self.actual.iter_batches(**kwargs)
    monkeypatch.setattr(pq,'ParquetFile',Checked)
    rows=list(m.reference_rows('taco_eval',path))
    assert rows==[('0',{'question':'First original question?'}),('1',{'question':'Second original question?'})]
    assert len(calls)==3 and all(x.closed for x in calls)


@pytest.mark.parametrize('budget',['question','total','rows'])
def test_reference_budgets_never_silently_skip_rows(tmp_path,monkeypatch,budget):
    acquisition(tmp_path)
    monkeypatch.setattr(m,{'question':'MAX_QUESTION_BYTES',
                           'total':'MAX_TEXT_BYTES','rows':'MAX_REFERENCES'}[budget],1 if budget!='rows' else 0)
    with pytest.raises((ValueError,MemoryError)):load(tmp_path)


def test_combined_index_preserves_budget_with_known_hits_and_never_joins_messages():
    known=SimpleNamespace(counts={'one':1},too_short=0,
        scan=lambda messages:{'status':'REVIEW_EXACT_BENCHMARK_OVERLAP','references':['a'*64]})
    budget=SimpleNamespace(counts={'two':1},too_short=1,
        scan=lambda messages:{'status':'REVIEW_MATCH_BUDGET_EXCEEDED','references':['b'*64]})
    index=m.CombinedIndex(known,budget);hit=index.scan([])
    assert 'BUDGET' in hit['status'] and hit['references']==['a'*64,'b'*64]
    assert index.counts=={'one':1,'two':1} and index.too_short==1
    a=m.CanonicalBenchmarkIndex([('a'*64,'one','A complete long scientific benchmark question?')])
    b=m.CanonicalBenchmarkIndex([('b'*64,'two','Another completely distinct reference task?')])
    assert m.CombinedIndex(a,b).scan([{'role':'user','content':'A complete long scientific'},
                                    {'role':'assistant','content':' benchmark question?'}])['status']=='NO_MATCH_UNDER_DECLARED_POLICY'


def test_all_fifteen_sources_scan_real_tiny_science_artifacts_in_an_isolated_auditor(tmp_path):
    acq,assets=acquisition(tmp_path,tuple(m.FIELDS))
    acquisition_science,_=fixtures.fixture(tmp_path)
    baseline=module('unmodified_reference_auditor',ROOT/'tools/audit_science_benchmark_overlaps.py')
    auditor=module('isolated_extended_reference_auditor',ROOT/'tools/audit_science_benchmark_overlaps.py')
    catalog=tmp_path/'catalog';auditor.catalog_contract.prepare(acquisition_science,catalog,tmp_path/'catalog_scratch')
    original=baseline.reference_index
    config=tmp_path/'all.json';write(config,{'benchmark_acquisitions':['declared'],'expected_original_sources':list(m.FIELDS)})
    m.configure(auditor,tmp_path,config)
    assert baseline.reference_index is original and auditor.reference_index is not original
    corpus=tmp_path/'science';corpus.mkdir();file=corpus/'sft.train.candidate.jsonl'
    records=[{'schema_version':'yuformer-posttrain-v1','sample_id':f'{i:064x}','split':'train',
              'messages':[{'role':'assistant','content':text}],
              'metadata':{'source_id':'open_science_reasoning_2','use':'sft','quality':{'decision':'candidate'}}}
             for i,text in enumerate(['Complete independent benchmark question for apps_eval?',
                                      'Earlier scientific question with complete text?',
                                      'Unrelated independent example without any reference stem.'],1)]
    file.write_text(''.join(json.dumps(r)+'\n' for r in records))
    write(corpus/'preparation_status.json',{'status':'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE','phase':'complete',
        'database':{'writer_closed':True},'variant_reconciliation':{'unique_records':3},'full_output_schema_audited_rows':3,
        'outputs':{'sft.train.candidate':{'file':file.name,'rows':3,'bytes':file.stat().st_size,'sha256':io.sha(file)}}})
    result=auditor.audit(catalog,corpus,tmp_path/'out',tmp_path/'scratch',kind='science_source')
    assert set(result['reference_counts'])==set(m.FIELDS)|{'gpqa_eval','hle_eval'}
    assert result['counts']['records']==3 and result['counts']['matched_records']==2
    assert result['final_data_release_issued'] is False
    assert str(config) in result['source_and_input_pins']
    assert 'GOLD_MUST_NOT_APPEAR' not in (tmp_path/'out/overlaps.review-only.jsonl').read_text()


def test_config_cannot_omit_any_original_benchmark_source(tmp_path):
    p=tmp_path/'config.json';write(p,{'benchmark_acquisitions':['declared'],'expected_original_sources':['math500_eval']})
    with pytest.raises(ValueError,match='original13'):
        m.configure(SimpleNamespace(reference_index=None),tmp_path,p)


@pytest.mark.parametrize('target',['inside','ancestor'])
def test_output_or_scratch_must_not_contain_original_reference_assets(tmp_path,target):
    origin=tmp_path/'references'
    output=origin/'new' if target=='inside' else tmp_path
    with pytest.raises(ValueError,match='disjoint'):
        m.disjoint_inputs((output,),[origin])

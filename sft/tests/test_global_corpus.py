import copy
import sqlite3

from yuformer_sft.decontamination import BenchmarkIndex
from yuformer_sft.governance import stable_hash
from yuformer_sft.global_corpus import emit, family_id, ingest, initialize, inspect_record


def record(prompt='Question about twelve ships?', source='a', use='sft', split='train'):
    return {'sample_id':stable_hash([source,use,prompt]),'source':source,'source_revision':'a'*40,
        'license':'MIT','split':split,'messages':[{'role':'user','content':prompt}]+(
        [] if use.startswith('rl_') else [{'role':'assistant','content':'A clear answer.'}]),
        'metadata':{'source_id':source,'source_file':'train.jsonl','source_row':0,'use':use,
            'task':'instruction','language':'en_or_other','token_count':20,
            'prompt_group_id':stable_hash(prompt),'upstream_metadata':{},
            'quality':{'decision':'candidate','reasons':[]}}}


def test_global_holdout_and_rl_reservation_apply_across_sources_and_format_variants():
    db=sqlite3.connect(':memory:');initialize(db);index=BenchmarkIndex([])
    one=record();two=record('Question  about twelve ships?',source='b',split='test')
    assert family_id(one['messages'])==family_id(two['messages'])
    ingest(db,inspect_record(one,index));ingest(db,inspect_record(two,index))
    assert all(r['split']=='test' for r in emit(db))
    db=sqlite3.connect(':memory:');initialize(db)
    ingest(db,inspect_record(record(),index));ingest(db,inspect_record(record(source='rl',use='rl_math'),index))
    sft=next(r for r in emit(db) if r['metadata']['use']=='sft')
    assert sft['metadata']['quality']['decision']=='review'
    assert 'prompt_reserved_for_rl_across_sources' in sft['metadata']['quality']['reasons']


def test_dropped_source_flags_still_fence_surviving_dialogue():
    db=sqlite3.connect(':memory:');initialize(db);r=record();index=BenchmarkIndex([])
    ingest(db,inspect_record(r,index))
    db.execute('UPDATE groups SET holdout=1,rl=1')
    assert next(emit(db))['split']=='test'


def test_dedup_keeps_provenance_and_benchmark_risk_propagates_to_all_answers():
    db=sqlite3.connect(':memory:');initialize(db)
    question='A benchmark asks about twelve ships carrying thirty four crates over a river.'
    index=BenchmarkIndex([('ref','math',question)])
    one=record();two=record(source='b')
    two['metadata']['quality']={'decision':'review','reasons':['license_scope_unresolved']}
    ingest(db,inspect_record(two,index));ingest(db,inspect_record(one,index))
    r=next(emit(db));assert r['source']=='a'
    assert len(r['metadata']['global_governance']['provenance'])==2
    three=record(source='c');three['messages'][1]['content']=question
    ingest(db,inspect_record(three,index))
    assert all(r['metadata']['quality']['decision']=='review' for r in emit(db))


def test_legacy_source_system_is_preserved_as_metadata_and_current_output_is_consistent():
    r=record(source='openthoughts');r['messages'].insert(0,{'role':'system','content':'Use <|begin_of_thought|> old format'})
    prepared=inspect_record(r,BenchmarkIndex([]))
    assert '<|begin_of_thought|>' not in prepared['messages'][0]['content']
    assert prepared['metadata']['original_source_system_prompt']==r['messages'][0]['content']
    assert prepared['metadata']['global_governance']['transformations']

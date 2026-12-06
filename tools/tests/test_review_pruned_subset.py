import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('review_pruned_subset_tests',ROOT/'tools/refine_curated_candidates.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,sort_keys=True)+'\n')


def manifest(path):
    return {'bytes':path.stat().st_size,'rows':len(path.read_bytes().splitlines()),'sha256':m.sha(path)}


def fixture(tmp_path):
    base=tmp_path/'data/posttrain';parent=base/'parent';outputs={};totals=m.counters();records={}
    for i in range(1,7):
        branch='rl' if i in [4,5] else 'sft';stage='initial8k' if branch=='rl' else '32k' if i==6 else '8k'
        split='validation' if i==5 else 'train';relative=f'{branch}/{stage}/{split}/fixture/part-00000.jsonl'
        r={'sample_id':f'{i:064x}','split':split,'license':'MIT','messages':[{'role':'user','content':f'Task {i}'},{'role':'assistant','content':'Original answer'}],
           'metadata':{'source_id':'fixture','selected_curriculum':stage,'use':'rl_math' if branch=='rl' else 'sft','task':'math','language':'zh',
                       'quality':{'decision':'candidate'},'token_count':10+i,'assistant_target_tokens':0 if branch=='rl' else i}}
        p=parent/relative;p.parent.mkdir(parents=True,exist_ok=True)
        raw=(json.dumps(r,sort_keys=True)+'\n').encode()
        with p.open('ab') as f:f.write(raw)
        records[i]=(relative,raw,r);m.account(r,relative,totals)
    for p in parent.rglob('*.jsonl'):outputs[str(p.relative_to(parent))]=manifest(p)
    counts={'processed':6}
    for b in ['sft','rl']:
        for s in ['train','validation','test']:counts[f'selected_{b}_{s}']=totals['selected'][f'selected_{b}_{s}']
    state={'status':'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE','config_sha256':'b'*64,'tokenizer_sha256':'c'*64,'inputs':[],
           'source_pins':{},'counts':counts,'outputs':outputs,**{k:dict(totals[k]) for k in ['cohorts','serialized_tokens','assistant_targets','source_train_counts']}}
    marker=parent/'curation_status.json';write(marker,state);proofs=base/'proofs';contract=proofs/'contract.json';family=proofs/'family.json';all15=proofs/'all15.json'
    write(contract,{'status':'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE','curation_status_sha256':m.sha(marker),'counts':{'rows':6}})
    write(family,{'status':'PASS_SELECTED_PAYLOAD_IDENTITY_ALL_INPUT_SPLIT_AND_FAMILY_HOLD_AUDIT_NOT_RELEASE','curation_status_sha256':m.sha(marker),
                  'contract_audit_sha256':m.sha(contract),'counts':{'input_records':6,'selected_records':6}})
    bindings={str(marker.resolve()):m.sha(marker),str(contract.resolve()):m.sha(contract)}
    write(all15,{'status':'ALL_DECLARED_BENCHMARK_SELECTED_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE','counts':{'records':6,'review_required':0,'matched_records':0,'budget_review_records':0},'source_and_input_pins':bindings})
    component=base/'components/component_review_status.json';members=component.parent/'component_members.review-only.jsonl';members.parent.mkdir()
    members.write_text(''.join(json.dumps({'sample_id':f'{i:064x}','component_id':'a'*64,'reasons':['SFT_RL_FENCE_REVIEW'],
                       'decision':'REVIEW_ONLY_NO_AUTOMATIC_DROP_OR_RELEASE'})+'\n' for i in [2,4]))
    write(component,{'status':'COMPONENT_REVIEW_FENCES_COMPUTED_NOT_TRAINING_RELEASE','source_and_input_pins':bindings,'counts':{'review_member_rows':2},'outputs':{members.name:manifest(members)}})
    owner=component.parent/'controller_status.json';write(owner,{'status':'PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE','stages':{'component':{'status':'PASS_CANDIDATE_STAGE','returncode':0,'artifact_sha256':m.sha(component),'dependency_sha256':{str(p.resolve()):m.sha(p) for p in [contract,family,all15]}}}})
    cfg={'review_policy':m.POLICY,'expected_parent_rows':6,**{k:str(p.relative_to(tmp_path)) for k,p in [('parent_corpus',parent),('parent_contract',contract),('parent_family',family),('parent_all15',all15),('components',component),('component_owner',owner)]}}
    config=tmp_path/'config.json';write(config,cfg)
    return config,base/'subset',records


def produce(tmp_path):
    config,corpus,records=fixture(tmp_path);result=m.materialize(config,corpus,tmp_path/'produce-scratch',root=tmp_path)
    assert result['kept_rows']==4 and result['excluded_rows']==2
    return config,corpus,records


def audit(tmp_path,config,corpus):return m.audit(config,corpus,tmp_path/'data/posttrain/audit',tmp_path/'audit-scratch',root=tmp_path)


def test_whole_cross_branch_review_excluded_and_every_retained_raw_byte_preserved(tmp_path):
    config,corpus,records=produce(tmp_path);result=audit(tmp_path,config,corpus)
    assert result['status']=='PASS_EXACT_BYTE_SUBSET_AND_WHOLE_REVIEW_EXCLUSION_NOT_TRAINING_RELEASE'
    actual={r['sample_id']:raw for p in corpus.rglob('*.jsonl') for raw in p.read_bytes().splitlines(keepends=True) for r in [json.loads(raw)]}
    assert actual=={f'{i:064x}':records[i][1] for i in [1,3,5,6]}


@pytest.mark.parametrize('damage',['answer','license','targets','reviewed','missing','duplicate','reordered'])
def test_rebound_child_file_sha_does_not_hide_non_exact_subset(tmp_path,damage):
    config,corpus,records=produce(tmp_path);relative=records[1][0];p=corpus/relative;rows=p.read_bytes().splitlines(keepends=True)
    if damage in ['answer','license','targets']:
        r=json.loads(rows[0])
        if damage=='answer':r['messages'][-1]['content']='Rewritten answer'
        elif damage=='license':r['license']='Apache-2.0'
        else:r['metadata']['assistant_target_tokens']+=1
        rows[0]=(json.dumps(r,sort_keys=True)+'\n').encode()
    elif damage=='reviewed':rows.insert(1,records[2][1])
    elif damage=='missing':rows.pop(0)
    elif damage=='duplicate':rows.append(rows[0])
    else:rows.reverse()
    p.write_bytes(b''.join(rows));marker=corpus/'curation_status.json';s=m.read(marker);s['outputs'][relative]=manifest(p);write(marker,s)
    with pytest.raises(ValueError):audit(tmp_path,config,corpus)
    assert m.read(tmp_path/'data/posttrain/audit/subset_audit_status.json')['status']=='FAIL_EXACT_BYTE_SUBSET_AUDIT_NO_RELEASE'


@pytest.mark.parametrize('field',['tokenizer_sha256','inputs','processed','assistant_targets','excluded','derivation'])
def test_manifest_only_changes_cannot_forge_inherited_evidence_or_counts(tmp_path,field):
    config,corpus,_=produce(tmp_path);marker=corpus/'curation_status.json';s=m.read(marker)
    if field=='tokenizer_sha256':s[field]='0'*64
    elif field=='inputs':s[field]=[{'source':'unlisted'}]
    elif field=='processed':s['counts'][field]=7
    elif field=='assistant_targets':s[field][next(iter(s[field]))]+=1
    elif field=='excluded':s['counts']['review_excluded_rows']=0
    else:s['derivation']['parent_curation_status_sha256']='0'*64
    write(marker,s)
    with pytest.raises(ValueError):audit(tmp_path,config,corpus)


@pytest.mark.parametrize('damage',['wrong_parent_binding','positive_all15','unfinished_owner','missing_member','duplicate_member','partial_policy'])
def test_invalid_parent_or_partial_review_cannot_create_admitted_subset(tmp_path,damage):
    config,corpus,_=fixture(tmp_path);cfg=m.read(config)
    if damage=='partial_policy':cfg['review_policy']='DROP_ONLY_CROSS_SPLIT';write(config,cfg)
    elif damage in ['wrong_parent_binding','positive_all15']:
        p=tmp_path/cfg['parent_all15'];d=m.read(p)
        if damage=='wrong_parent_binding':d['source_and_input_pins'][str((tmp_path/cfg['parent_corpus']/'curation_status.json').resolve())]='0'*64
        else:d['counts']['review_required']=1
        write(p,d)
    elif damage=='unfinished_owner':
        p=tmp_path/cfg['component_owner'];d=m.read(p);d['status']='RUNNING';write(p,d)
    else:
        component=tmp_path/cfg['components'];d=m.read(component);members=component.parent/'component_members.review-only.jsonl';rows=[json.loads(line) for line in members.read_text().splitlines()]
        if damage=='missing_member':rows[0]['sample_id']='f'*64
        else:rows.append(copy.deepcopy(rows[0]))
        members.write_text(''.join(json.dumps(row)+'\n' for row in rows));d['outputs'][members.name]=manifest(members);d['counts']['review_member_rows']=len(rows);write(component,d)
        owner=tmp_path/cfg['component_owner'];d=m.read(owner);d['stages']['component']['artifact_sha256']=m.sha(component);write(owner,d)
    with pytest.raises((ValueError,m.sqlite3.IntegrityError)):m.materialize(config,corpus,tmp_path/'scratch',root=tmp_path)


def test_independent_audit_cannot_write_inside_derived_corpus(tmp_path):
    config,corpus,_=produce(tmp_path)
    with pytest.raises(ValueError,match='overlaps derived corpus'):m.audit(config,corpus,corpus/'audit',tmp_path/'work',root=tmp_path)
    assert not (corpus/'audit').exists()


def test_producer_refuses_existing_output_and_input_overlap(tmp_path):
    config,corpus,_=produce(tmp_path)
    with pytest.raises(ValueError):m.materialize(config,corpus,tmp_path/'other-work',root=tmp_path)
    parent=tmp_path/m.read(config)['parent_corpus']
    with pytest.raises(ValueError):m.materialize(config,parent/'new',tmp_path/'third-work',root=tmp_path)

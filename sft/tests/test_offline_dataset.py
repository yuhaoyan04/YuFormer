import copy
import json

import pytest
import torch

from test_packing import FixtureTokenizer
from yuformer_sft.offline_dataset import build_packs, PackedDataset, PackedCursor
from yuformer_sft.training import batch_from_pack


def records(count):
    return [{'sample_id':str(i),'split':'train','messages':[{'role':'user','content':'Question?'+str(i)},
        {'role':'assistant','content':'Answer.'+str(i)}],
        'metadata':{'use':'sft','quality':{'decision':'candidate'}}} for i in range(count)]


def test_binary_packs_shift_eos_boundaries_and_dummy_alignment(tmp_path):
    path=tmp_path/'data';manifest=build_packs(iter(records(3)),path,tokenizer=FixtureTokenizer(),
        tokenizer_sha256='a'*64,input_identity={'source':'fixture'},seq_len=49,alignment_packs=4)
    dataset=PackedDataset(path/'manifest.json')
    assert len(dataset)==4
    assert manifest['counts']['real_packs']==3 and manifest['counts']['padding_packs']==1
    x,y=dataset.item(0)
    assert bool((y==0).any())  # EOS=0 stays a supervised target.
    bounds=dataset.boundaries[:dataset.offsets[1]].tolist()
    ref={'tokens':dataset.tokens[0].tolist(),'targets':dataset.targets[0].tolist(),'cu_seqlens':bounds}
    xx,yy,mask,positions=batch_from_pack(ref)
    torch.testing.assert_close(x['input'],xx[0]);torch.testing.assert_close(y,yy[0]);torch.testing.assert_close(x['position_ids'],positions[0])
    assert not bool((dataset.item(3)[1]!=-100).any())
    assert sum(int((dataset.item(i)[1]!=-100).sum()) for i in range(4))==manifest['counts']['assistant_targets']
    assert sum(manifest['source_assistant_targets'].values())==manifest['counts']['assistant_targets']
    mix=[json.loads(line) for line in (path/'assistant_target_mix_windows.jsonl').read_text().splitlines()]
    assert sum(row['assistant_targets'] for row in mix)==manifest['counts']['assistant_targets']


def test_rank_cursor_union_exact_resume_and_identity_tamper(tmp_path):
    path=tmp_path/'data';build_packs(records(5),path,tokenizer=FixtureTokenizer(),tokenizer_sha256='a'*64,
        input_identity={'source':'fixture'},seq_len=49,alignment_packs=4)
    dataset=PackedDataset(path/'manifest.json')
    a=PackedCursor(dataset,rank=0,world_size=2,local_batch_size=1)
    b=PackedCursor(dataset,rank=1,world_size=2,local_batch_size=1)
    torch.testing.assert_close(next(a)[0]['input'][0],dataset.item(0)[0]['input'])
    torch.testing.assert_close(next(b)[0]['input'][0],dataset.item(1)[0]['input'])
    saved=a.state_dict();expected=next(a)
    restored=PackedCursor(dataset,rank=0,world_size=2,local_batch_size=1);restored.load_state_dict(saved)
    for key in expected[0]:torch.testing.assert_close(next_value:=restored.dataset.item(saved['consumed_global_packs'])[0][key],expected[0][key][0])
    torch.testing.assert_close(next(restored)[1],expected[1])
    saved['manifest_sha256']='wrong'
    with pytest.raises(ValueError,match='identity'):restored.load_state_dict(saved)
    with (path/'tokens.u32').open('r+b') as handle:handle.write(b'BAD!')
    with pytest.raises(ValueError,match='identity'):PackedDataset(path/'manifest.json')


def test_overlength_is_recorded_without_truncation_and_bad_selection_rejected(tmp_path):
    values=records(2);values[0]['messages'][0]['content']='long '*100
    m=build_packs(values,tmp_path/'ok',tokenizer=FixtureTokenizer(),tokenizer_sha256='a'*64,
        input_identity={'source':'fixture'},seq_len=49,alignment_packs=1)
    assert m['counts']['overlength_records']==1 and m['counts']['records']==1
    assert json.loads((tmp_path/'ok/overlength.jsonl').read_text())['reason'].endswith('NO_TRUNCATION')
    bad=records(1);bad[0]['metadata']['use']='rl_math'
    with pytest.raises(ValueError,match='SFT candidates'):build_packs(bad,tmp_path/'bad',tokenizer=FixtureTokenizer(),tokenizer_sha256='a'*64,input_identity={},seq_len=49,alignment_packs=1)


def test_final_tokenizer_counts_are_checked_during_full_materialization(tmp_path):
    values=records(1);values[0]['metadata']['token_count']=1
    with pytest.raises(ValueError,match='token count differs'):
        build_packs(values,tmp_path/'bad-count',tokenizer=FixtureTokenizer(),tokenizer_sha256='a'*64,input_identity={},seq_len=49,alignment_packs=1)


@pytest.mark.parametrize('use', ['sft', 'sft_math', 'sft_code', 'sft_bilingual'])
def test_formal_sft_training_uses_remain_packable(tmp_path, use):
    values=records(1);values[0]['metadata']['use']=use
    manifest=build_packs(values,tmp_path/use,tokenizer=FixtureTokenizer(),tokenizer_sha256='a'*64,
        input_identity={'source':'fixture'},seq_len=49,alignment_packs=1)
    assert manifest['counts']['real_packs']==1


@pytest.mark.parametrize('use', ['review_only', 'rl_math', 'rl_code', 'sft_long_bilingual', 'unknown'])
def test_nontraining_or_unknown_use_is_rejected_even_when_promoted_to_candidate(tmp_path, use):
    values=records(1);values[0]['metadata']['use']=use
    with pytest.raises(ValueError,match='allowed training use'):
        build_packs(values,tmp_path/use,tokenizer=FixtureTokenizer(),tokenizer_sha256='a'*64,
            input_identity={'source':'fixture'},seq_len=49,alignment_packs=1)


@pytest.mark.parametrize(('key','value'), [
    ('candidate_status','isolated_review_candidate_not_released'),
    ('training_release_status','NOT_ISSUED'),
    ('diagnostic_packing_status','requires_explicit_parent_authorization'),
    ('review_status','pending'),
    ('review_registry',{'status':'BLOCKED'}),
])
def test_explicit_review_metadata_is_rejected_even_if_quality_is_promoted(tmp_path, key, value):
    values=records(1);values[0]['metadata'][key]=value
    values[0]['metadata']['quality']['decision']='candidate'
    with pytest.raises(ValueError,match='explicit review/reference metadata'):
        build_packs(values,tmp_path/key,tokenizer=FixtureTokenizer(),tokenizer_sha256='a'*64,
            input_identity={'source':'fixture'},seq_len=49,alignment_packs=1)


def test_reference_roster_flag_is_rejected_even_if_quality_is_promoted(tmp_path):
    values=records(1);values[0]['metadata']['canonical_task_reference_only']=True
    with pytest.raises(ValueError,match='explicit review/reference metadata'):
        build_packs(values,tmp_path/'reference',tokenizer=FixtureTokenizer(),tokenizer_sha256='a'*64,
            input_identity={'source':'fixture'},seq_len=49,alignment_packs=1)

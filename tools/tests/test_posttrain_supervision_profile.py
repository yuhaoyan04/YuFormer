import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('supervision_profile', ROOT/'tools/profile_curated_supervision.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def record(source='bilingual', language='zh', stage='8k', use='sft', targets=10, tokens=20,
        content='中文回答', reasoning=None):
    messages = [{'role': 'user', 'content': '中文问题，不能据此推断回答语言。'}]
    if use == 'sft':
        answer = {'role': 'assistant', 'content': content}
        if reasoning is not None:
            answer['reasoning_content'] = reasoning
        messages.append(answer)
    return {'schema_version': 'yuformer-posttrain-v2', 'split': 'train', 'messages': messages,
        'metadata': {'source_id': source, 'task': 'math', 'language': language, 'use': use,
            'selected_curriculum': stage, 'token_count': tokens, 'assistant_target_tokens': targets,
            'quality': {'decision': 'candidate'}, 'curation': {'license_cohort': 'MIT'}}}


def fixture(tmp_path):
    corpus = tmp_path/'corpus'
    corpus.mkdir()
    fixtures = {
        'sft/8k/train/bilingual/part-00000.jsonl': [record(),
            record(targets=200, tokens=250, content='An English final answer.', reasoning='English thoughts. '*20)],
        'sft/32k/validation/other/part-00000.jsonl': [record(source='other', language='en_or_other',
            stage='32k', targets=30, tokens=40, content='中文abcdeabcde', reasoning='')],
        'rl/initial8k/train/rl_math/part-00000.jsonl': [record(source='rl_math', stage='initial8k',
            use='rl_math', targets=0, tokens=7)]}
    fixtures['sft/32k/validation/other/part-00000.jsonl'][0]['split'] = 'validation'
    parent = {'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE', 'tokenizer_sha256': 'a'*64,
        'outputs': {}, 'counts': {'selected_sft_train': 2, 'selected_sft_validation': 1, 'selected_rl_train': 1},
        'serialized_tokens': {'sft/8k/train/bilingual': 270, 'sft/32k/validation/other': 40, 'rl/initial8k/train/rl_math': 7},
        'assistant_targets': {'sft/8k/train/bilingual': 210, 'sft/32k/validation/other': 30, 'rl/initial8k/train/rl_math': 0}}
    for name, records in fixtures.items():
        path = corpus/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
        parent['outputs'][name] = {'rows': len(records), 'bytes': path.stat().st_size, 'sha256': module.sha(path)}
    audit = {'status': 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE', 'tokenizer_sha256': 'a'*64,
        'counts': {'rows': 4, 'sft.train': 2, 'sft.validation': 1, 'rl.train': 1},
        'serialized_tokens': {'sft/bilingual/train': 270, 'sft/other/validation': 40, 'rl/rl_math/train': 7},
        'assistant_targets': {'sft/bilingual/train': 210, 'sft/other/validation': 30, 'rl/rl_math/train': 0}}
    audit_path = tmp_path/'audit.json'
    write_receipts(corpus, parent, audit_path, audit)
    return corpus, parent, audit_path, audit


def write_receipts(corpus, parent, audit_path, audit):
    (corpus/'curation_status.json').write_text(json.dumps(parent))
    audit['curation_status_sha256'] = module.sha(corpus/'curation_status.json')
    audit_path.write_text(json.dumps(audit))


def test_full_scan_keeps_record_conditioned_language_mode_and_targets_distinct(tmp_path):
    corpus, parent, audit_path, audit = fixture(tmp_path)
    result = module.profile(corpus, audit_path, tmp_path/'profile')
    assert result['status'] == 'PROFILED_RECORD_CONDITIONED_SUPERVISION_NOT_TRAINING_RELEASE'
    assert result['rows_scanned'] == 4 and len(result['groups']) == 4
    zh = [g for g in result['groups'] if g['branch'] == 'sft' and g['metadata_language'] == 'zh']
    assert sum(g['assistant_target_tokens'] for g in zh) == 210
    english_answer = next(g for g in zh if g['explicit_reasoning_field'])
    assert english_answer['assistant_target_tokens'] == 200
    assert english_answer['assistant_basic_cjk_characters'] == 0
    assert english_answer['assistant_cjk_character_band'] == 'CJK_BASIC_LT_2_PERCENT'
    empty_reasoning = next(g for g in result['groups'] if g['source'] == 'other')
    assert empty_reasoning['explicit_reasoning_field'] is False
    assert empty_reasoning['assistant_cjk_character_band'] == 'CJK_BASIC_GE_2_LT_20_PERCENT'
    assert next(g for g in result['groups'] if g['branch'] == 'rl')['assistant_target_tokens'] == 0
    assert 'not language identification or token shares' in result['character_scope']
    assert 'Absent explicit field does not establish' in result['mode_scope']
    assert module.sha(corpus/'curation_status.json') == audit['curation_status_sha256']
    with pytest.raises(ValueError, match='immutable'):
        module.profile(corpus, audit_path, tmp_path/'profile')


@pytest.mark.parametrize('field', ['serialized_tokens', 'assistant_targets', 'counts'])
@pytest.mark.parametrize('which', ['parent', 'audit'])
def test_wrong_independent_aggregate_is_fail_closed(tmp_path, field, which):
    corpus, parent, audit_path, audit = fixture(tmp_path)
    data = parent if which == 'parent' else audit
    key = next(iter(data[field]))
    data[field][key] += 1
    write_receipts(corpus, parent, audit_path, audit)
    with pytest.raises(ValueError, match='aggregate'):
        module.profile(corpus, audit_path, tmp_path/'profile')
    assert json.loads((tmp_path/'profile/supervision_profile_status.json').read_text())['status'] == 'FAIL_SUPERVISION_PROFILE_NO_RELEASE'


def test_stale_audit_and_incomplete_parent_rejected_before_output(tmp_path):
    corpus, parent, audit_path, audit = fixture(tmp_path)
    audit['curation_status_sha256'] = '0'*64
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match='identity-matching'):
        module.profile(corpus, audit_path, tmp_path/'profile')
    assert not (tmp_path/'profile').exists()
    parent['status'] = 'CURATING_FINAL_CANDIDATE_NOT_RELEASED'
    write_receipts(corpus, parent, audit_path, audit)
    with pytest.raises(ValueError, match='complete pool'):
        module.profile(corpus, audit_path, tmp_path/'profile')


def test_shard_changed_while_reading_cannot_pass_even_with_same_size(tmp_path):
    corpus, parent, audit_path, audit = fixture(tmp_path)
    path = corpus/'sft/8k/train/bilingual/part-00000.jsonl'
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b'English', b'ENGLISH'))
    assert path.stat().st_size == len(raw)
    with pytest.raises(ValueError, match='identity/row count'):
        module.profile(corpus, audit_path, tmp_path/'profile')


@pytest.mark.parametrize('kind', ['escape', 'symlink', 'oversized', 'group_budget'])
def test_resource_and_path_guards(tmp_path, monkeypatch, kind):
    corpus, parent, audit_path, audit = fixture(tmp_path)
    name = next(iter(parent['outputs']))
    if kind == 'escape':
        parent['outputs']['../escape.jsonl'] = parent['outputs'].pop(name)
    elif kind == 'symlink':
        path = corpus/name
        renamed = tmp_path/'linked-shard.jsonl'
        path.rename(renamed)
        path.symlink_to(renamed)
    elif kind == 'oversized':
        monkeypatch.setattr(module, 'MAX_LINE', 20)
    else:
        monkeypatch.setattr(module, 'MAX_GROUPS', 1)
    write_receipts(corpus, parent, audit_path, audit)
    with pytest.raises((ValueError, MemoryError)):
        module.profile(corpus, audit_path, tmp_path/'profile')


@pytest.mark.parametrize('field,value', [('token_count', True), ('assistant_target_tokens', -1),
    ('assistant_target_tokens', 20), ('source_id', 'wrong'), ('selected_curriculum', '32k')])
def test_bad_record_token_or_cohort_metadata(field, value):
    r = record()
    r['metadata'][field] = value
    with pytest.raises(ValueError):
        module.record_metrics(r, 'sft/8k/train/bilingual/part-00000.jsonl')


def test_tool_call_text_and_cjk_extensions_are_not_misreported_as_covered():
    r = record(content='\U00020000')
    r['messages'][-1]['tool_calls'] = [{'function': {'arguments': '{"中文":1}'}}]
    _, metrics = module.record_metrics(r, 'sft/8k/train/bilingual/part-00000.jsonl')
    assert metrics['assistant_text_characters'] == 1
    assert metrics['assistant_basic_cjk_characters'] == 0


@pytest.mark.parametrize('changed', ['source', 'prior_shard'])
def test_mid_scan_dependency_or_previously_verified_file_change_fails(tmp_path, monkeypatch, changed):
    corpus, parent, audit_path, audit = fixture(tmp_path)
    original = module.record_metrics
    first_shard = corpus/sorted(parent['outputs'])[0]
    def mutate(record, relative):
        result = original(record, relative)
        if relative.startswith('sft/8k/'):
            path = audit_path if changed == 'source' else first_shard
            path.write_bytes(path.read_bytes()+b' ')
        return result
    monkeypatch.setattr(module, 'record_metrics', mutate)
    with pytest.raises(ValueError, match='changed'):
        module.profile(corpus, audit_path, tmp_path/'profile')

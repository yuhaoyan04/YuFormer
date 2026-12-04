import importlib.util
from pathlib import Path
import pytest
from yuformer_sft.data_contract import validate_record

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('longwriter',ROOT/'sft/scripts/prepare_longwriter_addon.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def asset():return {'source_id':'longwriter','repo':module.REPO,'revision':module.REVISION,
    'license':'apache-2.0','file':'long.jsonl','actual_sha256':'a'*64,'use':'sft_long_bilingual'}


def test_pinned_source_maps_purpose_to_schema_and_keeps_reasoning_and_provenance():
    raw={'messages':[{'role':'user','content':'Explain the following mathematical problem.'},
        {'role':'assistant','content':'<think>Analyze carefully.</think>Final answer.\r\n'}],'custom':'retained'}
    r=module.adapt_longwriter(raw,asset(),4)
    assert not validate_record(r)
    assert r['metadata']['use']=='sft_bilingual' and r['metadata']['source_declared_use']=='sft_long_bilingual'
    assert r['metadata']['upstream_metadata']['custom']=='retained'
    assert r['messages'][1]['reasoning_content']=='Analyze carefully.'
    assert r['messages'][1]['content']=='Final answer.\n'


def test_source_identity_change_is_not_accepted_as_the_qualified_adapter():
    wrong=asset();wrong['revision']='b'*40
    with pytest.raises(ValueError,match='identity/license'):module.adapt_longwriter({},wrong,0)


def test_question_variants_share_split_and_unparsed_message_fields_fail_closed():
    raw={'messages':[{'role':'user','content':'Explain    an algorithm.'},{'role':'assistant','content':'Answer.'}]}
    first=module.adapt_longwriter(raw,asset(),0);raw['messages'][0]['content']='Explain an algorithm.'
    other=module.adapt_longwriter(raw,asset(),1)
    assert first['metadata']['prompt_group_id']==other['metadata']['prompt_group_id'] and first['split']==other['split']
    raw['messages'][1]['unparsed']='must not be silently lost'
    with pytest.raises(ValueError,match='unqualified source message fields'):module.adapt_longwriter(raw,asset(),2)


def test_full_adapter_accounts_bad_rows_deduplicates_and_writes_schema_valid_candidates(tmp_path):
    import argparse
    import hashlib
    import json
    import sqlite3
    from jsonschema import Draft202012Validator
    from tokenizers import Tokenizer,models,pre_tokenizers,AddedToken
    from yuformer_sft.packing import REQUIRED_SPECIAL_TOKENS
    raw={'messages':[{'role':'user','content':'Explain a simple sorting algorithm.'},{'role':'assistant','content':'Compare the values.'}]}
    bad={'messages':[{'role':'user','content':'Explain an algorithm.'},{'role':'assistant','content':'Answer.','unparsed':True}]}
    nonfinite={**raw,'custom':float('nan')}
    acquisition=tmp_path/'acquisition';a=asset();directory=acquisition/'raw'/a['source_id']/a['revision'];directory.mkdir(parents=True)
    path=directory/'long.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in [raw,raw,bad,nonfinite]))
    digest=hashlib.sha256(path.read_bytes()).hexdigest();a.update(bytes=path.stat().st_size,sha256=digest,kind='data')
    path.with_name(path.name+'.receipt.json').write_text(json.dumps({**a,'status':'VERIFIED_DOWNLOAD','actual_sha256':digest}))
    (acquisition/'download_status.json').write_text(json.dumps({'status':'VERIFIED_ALL_DOWNLOADS'}))
    (acquisition/'source_assets.lock.json').write_text(json.dumps({'assets':[a]}))
    vocab={s:i for i,s in enumerate([*REQUIRED_SPECIAL_TOKENS,'[UNK]','user','assistant'])}
    tokenizer=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'));tokenizer.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(t,special=True) for t in REQUIRED_SPECIAL_TOKENS]);token_path=tmp_path/'tokenizer.json';tokenizer.save(str(token_path))
    out=tmp_path/'prepared';module.main(argparse.Namespace(acquisition=acquisition,out=out,tokenizer=token_path))
    s=json.loads((out/'preparation_status.json').read_text());counts=s['counts']
    assert counts['source_rows']==4 and counts['decision_candidate']==2 and counts['decision_review']==2
    assert counts['indexed_candidate']==1 and counts['exact_dialogue_duplicate']==1
    schema=Draft202012Validator(json.loads((ROOT/'sft/schemas/posttrain.schema.json').read_text()))
    db=sqlite3.connect(out/'candidate_index.sqlite');records=[json.loads(row[0]) for row in db.execute('SELECT record FROM records')];db.close()
    assert len(records)==1 and not list(schema.iter_errors(records[0]))


def test_short_chinese_instruction_is_reviewed_instead_of_silently_dropped():
    raw={'messages':[{'role':'user','content':'写一本玄幻小说'},{'role':'assistant','content':'从前有一个少年。'}]}
    r=module.adapt_longwriter(raw,asset(),0)
    decision,reasons=module.source_quality(r)
    assert decision=='review' and reasons==['short_prompt_requires_language_context_review']
    r['messages'][1]['content']='bad\x00text'
    assert module.source_quality(r)[0]=='drop'

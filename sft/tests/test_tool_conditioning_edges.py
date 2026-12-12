"""Independent default-packer, no-op guards, and schema-input edge regressions."""
import copy
import pytest
from test_tool_context import _row,_plain_row,_kwargs,TinyTokenizer
from yuformer_sft.offline_dataset import build_packs
from yuformer_sft.packing import encode_chat,IGNORE_INDEX
from yuformer_sft.tool_context import record_to_messages,UnsupportedToolSchema,MARKER

def test_plain_assistant_target_mismatch_still_rejected(tmp_path):
    r=_plain_row();r['metadata']['assistant_target_tokens']=999
    with pytest.raises(ValueError,match='assistant target'):build_packs([r],tmp_path/'bad',**_kwargs(TinyTokenizer()))

def test_idempotent_conditioned_count_mismatch_still_rejected(tmp_path):
    r,_=_row();r['messages']=record_to_messages(r);r['metadata']['token_count']=999
    with pytest.raises(ValueError,match='curated token count'):build_packs([r],tmp_path/'bad',**_kwargs(TinyTokenizer()))

def test_new_context_invalidates_old_counts_without_mutating_source(tmp_path):
    r,_=_row();r['metadata'].update(token_count=999,assistant_target_tokens=999);before=copy.deepcopy(r)
    m=build_packs([r],tmp_path/'new',**_kwargs(TinyTokenizer()))
    assert m['counts']['records']==1 and m['counts']['assistant_targets']>0
    assert r==before and 'record_to_messages_recipe' in m['input_identity']

def test_unknown_schema_type_is_review_error_not_unhashable_exception():
    r,_=_row();r['metadata']['source_tool_schemas'][0]['function']['parameters']['properties']['key']['type']=[]
    with pytest.raises(UnsupportedToolSchema):record_to_messages(r)

def test_unhashable_call_name_is_review_error():
    r,_=_row();r['messages'][2]['tool_calls'][0]['function']['name']=[]
    with pytest.raises(UnsupportedToolSchema):record_to_messages(r)

def test_schema_context_system_tokens_are_all_unscored():
    r,marker=_row();messages=record_to_messages(r);t=TinyTokenizer();e=encode_chat(messages,t)
    prefix=encode_chat([messages[0]],TinyTokenizer(),append_eos=False)
    assert marker in messages[0]['content'] and all(x==IGNORE_INDEX for x in e.labels[:len(prefix.input_ids)])
    assert any(x!=IGNORE_INDEX for x in e.labels[len(prefix.input_ids):])

def test_existing_source_system_without_supplement_is_preserved():
    messages=[{'role':'system','content':'Declared tools already supplied by source.'},{'role':'user','content':'q'}]
    assert record_to_messages({'messages':messages,'metadata':{}})==messages

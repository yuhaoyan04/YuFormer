"""Focused V3 regressions; synthetic only; NOT RUN."""
import pytest
from yuformer_sft.governance import adapt, quality
from yuformer_sft.offline_dataset import build_packs
from yuformer_sft.tool_context import record_to_messages, UnsupportedToolSchema, RECIPE
from yuformer_sft.generation import generation_prompt
from yuformer_sft.packing import encode_chat, TOOL_CALL_START
from yuformer_sft.toolace_research import adapt_row
from test_tool_context import TinyTokenizer, _kwargs, _plain_row

ASSET={"source_id":"smoltalk","repo":"synthetic/repo","revision":"a"*40,"file":"train.jsonl","license":"apache-2.0","sha256":"b"*64,"use":"sft"}

def _toolace():
    schema=[{"type":"function","function":{"name":"lookup","description":"fixture schema marker","parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"],"additionalProperties":False}}}]
    raw={"system":"Use available tools.","tools":schema,"conversations":[{"from":"user","value":"Find a value for key x."},{"from":"assistant","value":"[lookup(key=\"x\")]"},{"from":"tool","value":"{\"name\":\"lookup\",\"value\":\"ok\"}"},{"from":"assistant","value":"The result is ok."}]}
    row,_=adapt_row(raw,row_index=0,source_row_sha256="c"*64);row['metadata']['use']='sft';row['metadata']['quality']['decision']='candidate';return row

def _minimal_candidate():
    row=_plain_row();row['metadata']['quality']['reasons']=['unrelated_noncontext_annotation'];return row

def test_adapt_review_marker_blocks_direct_build_packs(tmp_path):
    raw={"messages":[{"role":"user","content":"Describe this.","image_url":{"fixture":"payload"}},{"role":"assistant","content":"A circle."}]}
    row=adapt(raw,ASSET,0)
    assert row['metadata']['quality']['decision']=='review'
    with pytest.raises(ValueError,match='explicitly selected'):
        build_packs([row],tmp_path/'review',**_kwargs(TinyTokenizer()))

def test_manual_candidate_with_pending_context_code_still_blocked(tmp_path):
    raw={"messages":[{"role":"user","content":"Describe this.","image_url":{"fixture":"payload"}},{"role":"assistant","content":"A circle."}]}
    row=adapt(raw,ASSET,0);row['metadata']['quality']['decision']='candidate'
    with pytest.raises(ValueError,match='pending missing-context'):
        build_packs([row],tmp_path/'pending',**_kwargs(TinyTokenizer()))

def test_manual_message_modality_field_blocked_at_pack_gate(tmp_path):
    row=_minimal_candidate();row['messages'][0]['image_url']={"fixture":"payload"}
    with pytest.raises(ValueError,match='structured message context'):
        build_packs([row],tmp_path/'direct',**_kwargs(TinyTokenizer()))

def test_short_context_reason_and_unknown_license_are_all_preserved():
    raw={"messages":[{"role":"user","content":"x","image_url":{"fixture":"payload"}},{"role":"assistant","content":"ok"}]}
    row=adapt(raw,{**ASSET,"license":"UNKNOWN_UNREVIEWED"},0)
    decision,reasons=quality(row)
    assert decision=='review'
    assert {'short_prompt_requires_language_context_review','license_scope_unresolved','message_has_nontext_context'}<=set(reasons)

def test_short_prompt_reference_reason_is_preserved():
    raw={"messages":[{"role":"user","content":"见附件"},{"role":"assistant","content":"ok"}]}
    row=adapt(raw,ASSET,0);decision,reasons=quality(row)
    assert decision=='review' and 'explicit_external_context_reference' in reasons

def test_drop_reason_does_not_mask_pending_context():
    raw={"messages":[{"role":"user","content":"<|im_start|>bad","image_url":{"fixture":"payload"}},{"role":"assistant","content":"ok"}]}
    row=adapt(raw,ASSET,0);decision,reasons=quality(row)
    assert decision=='drop' and 'raw_control_token_injection' in reasons and 'message_has_nontext_context' in reasons

def test_problem_alias_document_reference_review_and_file_attribution_ignored():
    raw={"problem":"Read the attached document for the diagram.","file":"source.jsonl","repo":"synthetic/repo"}
    row=adapt(raw,{**ASSET,"source_id":"codeforces","use":"rl_code"},0)
    assert 'explicit_external_context_reference' in row['metadata']['quality']['reasons']
    assert 'file' not in row['metadata']['quality']['reasons']

def test_adapted_schema_less_structured_call_is_review_and_pack_refuses(tmp_path):
    raw={"messages":[{"role":"user","content":"Find the value for x."},{"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"lookup","arguments":{}}}]},{"role":"tool","tool_call_id":"c","content":"ok"},{"role":"assistant","content":"The value is ok."}]}
    row=adapt(raw,ASSET,1)
    assert row['metadata']['quality']['decision']=='review'
    assert quality(row)[0]=='review'
    with pytest.raises(ValueError,match='require bound source_tool_schemas'):
        build_packs([row],tmp_path/'no-schema',**_kwargs(TinyTokenizer()))
    with pytest.raises(UnsupportedToolSchema,match='require bound'):
        record_to_messages(row)

@pytest.mark.parametrize('calls', [{"bad":1},"call",0,False])
def test_all_present_nonlist_tool_call_values_are_rejected(calls):
    with pytest.raises(UnsupportedToolSchema):record_to_messages({"messages":[{"role":"assistant","content":"","tool_calls":calls}],"metadata":{}})

@pytest.mark.parametrize('calls',[[],None])
def test_empty_or_null_calls_remain_valid(calls):
    assert record_to_messages({"messages":[{"role":"user","content":"q","tool_calls":calls}],"metadata":{}})

def test_generation_user_ended_prefix_still_renders():
    messages=[{"role":"system","content":"sys"},{"role":"user","content":"continue"}]
    ids=generation_prompt(messages,TinyTokenizer(),tool_definitions=None)
    assert ids

def test_valid_toolace_adapter_records_pack_with_schema(tmp_path):
    row=_toolace();tokenizer=TinyTokenizer()
    manifest=build_packs([row],tmp_path/'valid-tools',**_kwargs(tokenizer))
    rendered=''.join(tokenizer.seen)
    assert manifest['counts']['records']==1 and 'fixture schema marker' in rendered and TOOL_CALL_START in rendered
    assert RECIPE.endswith('-v5')

def test_pack_gate_rejects_nonterminal_assistant_sft_conversation(tmp_path):
    row=_minimal_candidate();row['messages'][-1]['role']='user'
    with pytest.raises(ValueError,match='complete valid SFT conversation'):
        build_packs([row],tmp_path/'bad-ending',**_kwargs(TinyTokenizer()))

def test_noncontext_quality_reason_remains_packable(tmp_path):
    row=_minimal_candidate();manifest=build_packs([row],tmp_path/'noncontext',**_kwargs(TinyTokenizer()))
    assert manifest['counts']['records']==1

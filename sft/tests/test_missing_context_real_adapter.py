"""Synthetic regressions for the real adapter and record-to-message boundary; NOT RUN."""
from yuformer_sft.governance import adapt, quality
from yuformer_sft.tool_context import record_to_messages, UnsupportedToolSchema
from yuformer_sft.packing import encode_chat, TOOL_CALL_START
from yuformer_sft.toolace_research import adapt_row

class TinyTokenizer:
    specials=("<|endoftext|>","<|im_start|>","<|im_end|>","<|think_start|>","<|think_end|>","<|tool_call_start|>","<|tool_call_end|>")
    def __init__(self): self.ids={s:i for i,s in enumerate(self.specials)}; self.seen=[]
    def token_to_id(self,s): return self.ids.get(s)
    def encode(self,text,add_special_tokens=False):
        self.seen.append(text)
        return [self.ids[text]] if text in self.ids else [1000+ord(c) for c in text]

def _asset():
    return {"source_id":"smoltalk","repo":"synthetic/repo","revision":"a"*40,
            "file":"train.jsonl","license":"cc-by-4.0","sha256":"b"*64,"use":"sft"}

def test_real_governance_adapter_routes_unknown_image_payload_to_review():
    raw={"messages":[{"role":"user","content":"Describe this object.","image_url":{"fixture":"nonempty"}},
                     {"role":"assistant","content":"A circle."}]}
    record=adapt(raw,_asset(),0)
    assert quality(record)==("review",["message_has_nontext_context"])
    assert "image_url" not in record["messages"][0]

def test_real_governance_adapter_keeps_image_discussion_candidate():
    raw={"messages":[{"role":"user","content":"Explain image processing in simple terms."},
                     {"role":"assistant","content":"It transforms pixel data."}]}
    assert quality(adapt(raw,_asset(),0))[0]=="candidate"

def test_inline_markdown_table_is_not_external_context_signal():
    raw={"messages":[{"role":"user","content":"|x|y|\n|1|2|"},
                     {"role":"assistant","content":"The entry is 1,2."}]}
    assert quality(adapt(raw,_asset(),0))[0]=="candidate"

def test_explicit_missing_attachment_routes_to_review_not_drop():
    raw={"messages":[{"role":"user","content":"Use the attached diagram to answer."},
                     {"role":"assistant","content":"A triangle."}]}
    assert quality(adapt(raw,_asset(),0))[0]=="review"

def test_real_record_gate_rejects_structured_call_without_bound_schema():
    record={"messages":[{"role":"system","content":"<tools>lookup</tools>"},
                       {"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"lookup","arguments":{}}}]},
                       {"role":"tool","tool_call_id":"c","content":"ok"}],"metadata":{}}
    try: record_to_messages(record)
    except UnsupportedToolSchema: pass
    else: raise AssertionError("schema-less structured call must not reach packer")

def test_real_toolace_adapter_binds_definitions_before_encode():
    schema=[{"type":"function","function":{"name":"lookup","description":"fixture schema marker",
            "parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"],"additionalProperties":False}}}]
    raw={"system":"Use available tools.","tools":schema,"conversations":[
         {"from":"user","value":"Find a value for key x."},
         {"from":"assistant","value":"[lookup(key=\"x\")]"},
         {"from":"tool","value":"{\"name\":\"lookup\",\"value\":\"ok\"}"},
         {"from":"assistant","value":"The result is ok."}]}
    record,_issues=adapt_row(raw,row_index=0,source_row_sha256="c"*64)
    messages=record_to_messages(record); tokenizer=TinyTokenizer(); encode_chat(messages,tokenizer)
    joined="".join(tokenizer.seen)
    assert "fixture schema marker" in joined and "lookup" in joined and TOOL_CALL_START in joined

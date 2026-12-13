import importlib.util
from pathlib import Path
import pytest
from yuformer_sft.governance import adapt, quality
from yuformer_sft.missing_context import inspect_source
from yuformer_sft.tool_context import UnsupportedToolSchema, prepare_record, RECIPE
from yuformer_sft.offline_dataset import build_packs

ASSET={"source_id":"smoltalk","repo":"synthetic/repo","revision":"a"*40,"file":"train.parquet",
       "license":"apache-2.0","sha256":"b"*64,"use":"sft"}

def plain(): return {"messages":[{"role":"user","content":"Describe a circle in simple terms."},
                                {"role":"assistant","content":"A closed round shape."}]}

def fixture():
    path=Path(__file__).with_name("test_tool_context.py")
    spec=importlib.util.spec_from_file_location("synthetic_existing_tool_fixture_only",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def test_top_level_explicit_image_context_cannot_be_silently_ignored():
    raw=plain();raw["image_url"]={"url":"synthetic://not-provided"}
    assert quality(adapt(raw,ASSET,0))==("review",["message_has_nontext_context"])

def test_attribution_and_json_schema_property_names_are_not_missing_context():
    raw=plain();raw.update(repo="synthetic/repo",file="source.jsonl",
        metadata={"attachments":"source annotation only"},
        tools=[{"type":"function","function":{"name":"open","parameters":{"type":"object",
               "properties":{"file":{"type":"string"},"image":{"type":"string"}}}}}])
    assert inspect_source(raw,raw["messages"])==[]
    assert quality(adapt(raw,ASSET,0))==("candidate",[])

def test_real_prompt_alias_reference_routes_to_review():
    raw={"prompt":"Use the attached diagram to answer the question.","response":"A triangle."}
    result=quality(adapt(raw,{**ASSET,"source_id":"alpaca_zh"},0))
    assert result==("review",["explicit_external_context_reference"])

def test_actual_materializer_rejects_structured_calls_without_definitions(tmp_path):
    fx=fixture();record,_=fx._row();del record["metadata"]["source_tool_schemas"]
    with pytest.raises(UnsupportedToolSchema,match="require bound"):
        build_packs([record],tmp_path/"bad-pack",**fx._kwargs(fx.TinyTokenizer()))
    assert not (tmp_path/"bad-pack/manifest.json").exists()

def test_old_v4_recipe_cannot_inherit_new_v5_qualification():
    fx=fixture();record,_=fx._row();record["metadata"]["record_to_messages_recipe"]={
        "name":"yuformer-tool-context-record-to-messages-v4", "hash_kind":"canonical_recipe_spec_sha256",
        "sha256":"0"*64}
    assert RECIPE.endswith("-v5")
    with pytest.raises(ValueError,match="incompatible"): prepare_record(record,{"source":"synthetic"})

def test_over_budget_message_inspection_is_explicit_review():
    rows=[{"role":"user","content":"Text"} for _ in range(4097)]
    assert inspect_source({"messages":rows},rows)==["message_context_inspection_over_limit"]


def test_unrelated_candidate_reason_is_not_a_context_review_flag():
    record=adapt(plain(),ASSET,0)
    record["metadata"]["quality"]["reasons"]=["retained_source_annotation"]
    assert quality(record)[0]=="candidate"


def test_preexisting_review_reasons_remain_reviewable():
    record=adapt(plain(),ASSET,0)
    record["metadata"]["quality"]={"decision":"review","reasons":["manual_context_review_pending"]}
    decision,reasons=quality(record)
    assert decision=="review" and "manual_context_review_pending" in reasons


def test_malformed_reason_objects_never_become_pack_candidates(tmp_path):
    record=adapt(plain(),ASSET,0)
    record["metadata"]["quality"]["reasons"]=[{"not":"a reason code"}]
    assert quality(record)==("review",["context_review_state_malformed"])
    fx=fixture()
    with pytest.raises(ValueError,match="string quality reason"):
        build_packs([record],tmp_path/"bad-reasons",**fx._kwargs(fx.TinyTokenizer()))

"""Synthetic shared SFT/generation context regression tests."""

import copy
import hashlib
import json

import pytest

from yuformer_sft.generation import generation_prompt
from yuformer_sft.offline_dataset import build_packs
from yuformer_sft.packing import (EOS_TOKEN, IGNORE_INDEX, IM_START, TOOL_CALL_START,
                                  encode_chat, validate_tokenizer_contract)
from yuformer_sft.toolace_research import adapt_row

from yuformer_sft.tool_context import (END_MARKER, MARKER, RECIPE, RECIPE_BINDING, RECIPE_SPEC,
                          UnsupportedToolSchema, prepare_record, record_to_messages)


class TinyTokenizer:
    specials = (EOS_TOKEN, IM_START, "<|im_end|>", "<|think_start|>",
                "<|think_end|>", "<|tool_call_start|>", "<|tool_call_end|>")

    def __init__(self):
        self.ids = {token: index for index, token in enumerate(self.specials)}
        self.seen = []

    def token_to_id(self, token):
        return self.ids.get(token)

    def encode(self, text, add_special_tokens=False):
        self.seen.append(text)
        if text in self.ids:
            return [self.ids[text]]
        return [1000 + ord(char) for char in text]


def _row(system="Use available tools."):
    marker = "SCHEMA_ONLY_NOT_IN_DIALOGUE_7f32"
    definitions = [{"type": "function", "function": {
        "name": "lookup", "description": marker,
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                       "required": ["key"], "additionalProperties": False},
    }}]
    raw = {"system": system, "tools": definitions, "conversations": [
        {"from": "user", "value": "Find a value for key x."},
        {"from": "assistant", "value": '[lookup(key="x")]'},
        {"from": "tool", "value": '{"name":"lookup","value":"ok"}'},
        {"from": "assistant", "value": "The result is ok."},
    ]}
    record, _issues = adapt_row(raw, row_index=0, source_row_sha256="c" * 64)
    record["metadata"]["use"] = "sft"
    record["metadata"]["quality"]["decision"] = "candidate"
    return record, marker


def _kwargs(tokenizer, identity=None):
    return {"tokenizer": tokenizer, "tokenizer_sha256": "d" * 64,
            "input_identity": identity or {"source": "synthetic"},
            "seq_len": 4095, "alignment_packs": 1}


def _plain_row():
    return {"sample_id": "ordinary", "split": "train",
            "messages": [{"role": "user", "content": "Question?"},
                         {"role": "assistant", "content": "Answer."}],
            "metadata": {"use": "sft", "quality": {"decision": "candidate"}}}


def test_current_encode_chat_baseline_omits_supplemental_definition():
    record, marker = _row()
    tokenizer = TinyTokenizer()
    encode_chat(record["messages"], tokenizer)
    rendered_inputs = "".join(tokenizer.seen)
    assert marker not in rendered_inputs
    assert TOOL_CALL_START in rendered_inputs


def test_default_build_packs_injects_context_and_binds_recipe(tmp_path):
    """Expected to pass after the proposed Main build_packs hook is copied in."""
    record, marker = _row()
    tokenizer = TinyTokenizer()
    manifest = build_packs([record], tmp_path / "tool-pack", **_kwargs(tokenizer))
    schema_index = next(i for i, text in enumerate(tokenizer.seen) if marker in text)
    call_index = next(i for i, text in enumerate(tokenizer.seen)
                      if TOOL_CALL_START in text and '"name": "lookup"' in text)
    assert schema_index < call_index
    assert manifest["input_identity"]["record_to_messages_recipe"] == RECIPE_BINDING


def test_preconditioned_nonempty_schema_binds_recipe_without_losing_valid_counts(tmp_path):
    record, _marker = _row()
    record["messages"] = record_to_messages(record)
    tokenizer = TinyTokenizer()
    encoded = encode_chat(record["messages"], tokenizer)
    record["metadata"]["token_count"] = len(encoded.input_ids)
    record["metadata"]["assistant_target_tokens"] = sum(x != IGNORE_INDEX for x in encoded.labels[1:])
    prepared, identity = prepare_record(record, {"source": "synthetic"})
    assert prepared["messages"] == record["messages"]
    assert prepared["metadata"]["token_count"] == record["metadata"]["token_count"]
    assert prepared["metadata"]["assistant_target_tokens"] == record["metadata"]["assistant_target_tokens"]
    assert identity["record_to_messages_recipe"] == RECIPE_BINDING
    manifest = build_packs([prepared], tmp_path / "preconditioned", **_kwargs(TinyTokenizer(), identity))
    assert manifest["input_identity"]["record_to_messages_recipe"] == RECIPE_BINDING


@pytest.mark.parametrize("where", ["metadata", "identity"])
def test_incompatible_existing_recipe_fails_closed(where):
    record, _marker = _row()
    identity = {"source": "synthetic"}
    bad = {"name": "different-recipe", "hash_kind": "canonical_recipe_spec_sha256", "sha256": "0" * 64}
    if where == "metadata":
        record["metadata"]["record_to_messages_recipe"] = bad
    else:
        identity["record_to_messages_recipe"] = bad
    with pytest.raises(ValueError, match="incompatible"):
        prepare_record(record, identity)


def test_duplicate_conflicting_or_nonfinal_existing_context_is_rejected():
    record, _marker = _row()
    valid_messages = record_to_messages(record)
    system = valid_messages[0]["content"]
    prefix, context = system.split(MARKER, 1)
    context = MARKER + context
    malformed_contents = [prefix + context + context,
                          prefix + MARKER + "conflict" + END_MARKER + context,
                          prefix + context + " trailing text"]
    for content in malformed_contents:
        candidate = copy.deepcopy(record)
        candidate["messages"][0]["content"] = content
        with pytest.raises(UnsupportedToolSchema):
            record_to_messages(candidate)

    collision, _marker = _row()
    collision["metadata"]["source_tool_schemas"][0]["function"]["description"] = MARKER
    with pytest.raises(UnsupportedToolSchema, match="reserved context markers"):
        record_to_messages(collision)


def test_recipe_sha256_is_canonical_spec_digest_not_name_digest():
    canonical = json.dumps(RECIPE_SPEC, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode("utf-8")
    assert RECIPE_BINDING["hash_kind"] == "canonical_recipe_spec_sha256"
    assert RECIPE_BINDING["sha256"] == hashlib.sha256(canonical).hexdigest()
    assert RECIPE_BINDING["sha256"] != hashlib.sha256(RECIPE.encode("utf-8")).hexdigest()


def test_generation_prompt_uses_training_context_ids_without_mutating_messages():
    record, _marker = _row()
    messages = copy.deepcopy(record["messages"][:2])  # system plus final user turn
    original = copy.deepcopy(messages)
    definitions = record["metadata"]["source_tool_schemas"]
    training_record = {"messages": messages, "metadata": {"source_tool_schemas": definitions}}
    normalized = record_to_messages(training_record)
    training_ids = encode_chat(normalized, TinyTokenizer(), append_eos=False).input_ids

    generation_tokenizer = TinyTokenizer()
    generation_ids = generation_prompt(messages, generation_tokenizer, tool_definitions=definitions)
    assistant_header = generation_tokenizer.encode(IM_START + "assistant\n", add_special_tokens=False)
    assistant_header_ids = assistant_header.ids if hasattr(assistant_header, "ids") else list(assistant_header)
    assert generation_ids[:len(training_ids)] == training_ids
    assert generation_ids[len(training_ids):] == assistant_header_ids
    assert messages == original
    with pytest.raises(ValueError, match="user-ended"):
        generation_prompt(messages + [{"role": "assistant", "content": "not a prefix"}],
                          generation_tokenizer, tool_definitions=definitions)


def test_no_schema_keeps_old_count_and_recipe_checks(tmp_path):
    tokenizer = TinyTokenizer()
    record = _plain_row()
    encoded = encode_chat(record["messages"], tokenizer)
    record["metadata"]["token_count"] = len(encoded.input_ids)
    record["metadata"]["assistant_target_tokens"] = sum(x != IGNORE_INDEX for x in encoded.labels[1:])
    manifest = build_packs([record], tmp_path / "plain", **_kwargs(tokenizer))
    assert "record_to_messages_recipe" not in manifest["input_identity"]
    assert record["metadata"]["token_count"] == len(encoded.input_ids)


def test_nonfinite_arguments_fail_closed():
    record, _marker = _row()
    record["metadata"]["source_tool_schemas"] = [{"type": "function", "function": {
        "name": "measure", "parameters": {"type": "object",
        "properties": {"value": {"type": "number"}}, "required": ["value"],
        "additionalProperties": False}}}]
    for args in ['{"value":NaN}', '{"value":1e999}', {"value": float("inf")}]:
        candidate = copy.deepcopy(record)
        candidate["messages"][2] = {"role": "assistant", "content": "", "tool_calls": [{
            "id": "n", "function": {"name": "measure", "arguments": args}}]}
        with pytest.raises(UnsupportedToolSchema):
            record_to_messages(candidate)


def test_tiny_tokenizer_uses_frozen_eos_zero():
    assert validate_tokenizer_contract(TinyTokenizer())[EOS_TOKEN] == 0

"""Regression: supplemental declarations must reach actual default training input."""
from yuformer_sft.offline_dataset import build_packs
from yuformer_sft.packing import TOOL_CALL_START
from yuformer_sft.toolace_research import adapt_row

class TinyTokenizer:
    specials = (
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|think_start|>",
        "<|think_end|>", "<|tool_call_start|>", "<|tool_call_end|>",
    )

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

def _adapter_record(system="Use available tools."):
    marker = "SCHEMA_ONLY_NEVER_IN_DIALOGUE_74a1"
    schema = [{"type": "function", "function": {
        "name": "lookup", "description": marker,
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                       "required": ["key"], "additionalProperties": False},
    }}]
    raw = {
        "system": system,
        "tools": schema,
        "conversations": [
            {"from": "user", "value": "Find a value for key x."},
            {"from": "assistant", "value": '[lookup(key="x")]'},
            {"from": "tool", "value": '{"name":"lookup","value":"ok"}'},
            {"from": "assistant", "value": "The result is ok."},
        ],
    }
    record, _issues = adapt_row(raw, row_index=0, source_row_sha256="a" * 64)
    # This is an isolated packing fixture, not a claim that the source row is
    # semantically approved. Exercise the real pack candidate interface.
    record["metadata"]["use"] = "sft"
    record["metadata"]["quality"]["decision"] = "candidate"
    return record, marker

def _pack_kwargs(tokenizer, identity):
    return dict(tokenizer=tokenizer, tokenizer_sha256="b" * 64,
                input_identity=identity, seq_len=4095, alignment_packs=1)

def test_supplemental_declarations_must_reach_real_packer_input(tmp_path):
    record, marker = _adapter_record()
    tokenizer = TinyTokenizer()
    manifest = build_packs([record], tmp_path / 'baseline', **_pack_kwargs(tokenizer, {'source':'synthetic'}))
    assert manifest['counts']['records'] == 1
    joined = ''.join(tokenizer.seen)
    assert any(TOOL_CALL_START in text and '"name": "lookup"' in text for text in tokenizer.seen), 'fixture must render actual assistant tool call'
    assert marker in joined, 'supplemental tool declaration never reached the training input'

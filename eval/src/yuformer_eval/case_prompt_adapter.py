"""Explicit raw and SFT-chat prompt construction for frozen eval cases."""
from __future__ import annotations

import hashlib
import json
import re

RAW_PROTOCOL="repoqa_raw_case_input_v1"
SFT_CHAT_PROTOCOL="yuformer_sft_chat_history_v1"

def prompt_ids(case,tokenizer,protocol):
    if not isinstance(case,dict): raise ValueError("case must be an object")
    if protocol==RAW_PROTOCOL:
        text=case.get("input");prefix=case.get("answer_prefix","")
        if not isinstance(text,str) or not isinstance(prefix,str): raise ValueError("raw protocol requires text input and prefix")
        encoded=tokenizer.encode(text+prefix,add_special_tokens=False)
        return list(encoded.ids if hasattr(encoded,"ids") else encoded)
    if protocol!=SFT_CHAT_PROTOCOL: raise ValueError("explicit supported eval prompt protocol required")
    prefix=case.get("answer_prefix","")
    if not isinstance(prefix,str) or prefix: raise ValueError("SFT chat forbids a nonempty case answer_prefix")
    messages=case.get("messages")
    if messages is None:
        text=case.get("input")
        if not isinstance(text,str): raise ValueError("chat case requires messages or string input")
        messages=[{"role":"user","content":text}]
    if (not isinstance(messages,list) or not messages or any(not isinstance(m,dict) for m in messages)
            or messages[-1].get("role")!="user"):
        raise ValueError("SFT eval history must end at a user turn")
    metadata=case.get("metadata")
    tool_defs=metadata.get("source_tool_schemas") if isinstance(metadata,dict) else None
    from yuformer_sft.generation import generation_prompt
    return list(generation_prompt(messages,tokenizer,tool_definitions=tool_defs))


def protocol_receipt(*,protocol,case_manifest_sha256,roster_seed,decoding,answer_prefixes,answer_prefix_policy):
    if protocol not in {RAW_PROTOCOL,SFT_CHAT_PROTOCOL}: raise ValueError("unknown prompt protocol")
    if not isinstance(case_manifest_sha256,str) or not re.fullmatch(r"[0-9a-f]{64}",case_manifest_sha256):
        raise ValueError("sealed case manifest SHA256 required")
    if type(roster_seed) is not int or roster_seed<0: raise ValueError("explicit nonnegative case seed required")
    if (not isinstance(decoding,dict) or decoding.get("method")!="greedy_argmax"
            or type(decoding.get("max_new_tokens")) is not int or decoding["max_new_tokens"]<1
            or type(decoding.get("eos_token_id")) is not int or decoding["eos_token_id"]<0):
        raise ValueError("greedy decode contract must pin token budget and EOS")
    expected=("append_case_answer_prefix_as_raw_text" if protocol==RAW_PROTOCOL else "reject_nonempty_case_answer_prefix")
    if answer_prefix_policy!=expected: raise ValueError("answer prefix policy differs from protocol")
    if (not isinstance(answer_prefixes,(list,tuple)) or not answer_prefixes
            or any(not isinstance(value,str) for value in answer_prefixes)):
        raise ValueError("ordered answer-prefix roster required")
    if protocol==SFT_CHAT_PROTOCOL and any(answer_prefixes): raise ValueError("chat protocol forbids answer prefixes")
    prefixes=json.dumps(list(answer_prefixes),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    canonical=json.dumps(decoding,sort_keys=True,separators=(",",":"),allow_nan=False)
    return {"schema":"posttrain_eval_prompt_protocol_v1","prompt_protocol":protocol,
        "case_manifest_sha256":case_manifest_sha256,"roster_seed":roster_seed,"decoding":json.loads(canonical),
        "answer_prefix_policy":answer_prefix_policy,"answer_prefix_count":len(answer_prefixes),
        "ordered_answer_prefixes_sha256":hashlib.sha256(prefixes.encode("utf-8")).hexdigest()}

"""Use the SAME segmented chat tokenization for SFT and online generation."""
from .packing import encode_chat, validate_tokenizer_contract, REQUIRED_SPECIAL_TOKENS, IM_START, IM_END, THINK_START, THINK_END, EOS_TOKEN

from .tool_context import record_to_messages


def generation_prompt(messages,tokenizer,*,thinking_prefix=False,tool_definitions=None):
    if not messages or messages[-1]['role']!='user':raise ValueError('generation prefix requires a user-ended dialogue')
    record={'messages':messages}
    if tool_definitions is not None:record['metadata']={'source_tool_schemas':tool_definitions}
    messages=record_to_messages(record)
    encoded=encode_chat(messages,tokenizer,append_eos=False)
    header=tokenizer.encode(IM_START+'assistant\n',add_special_tokens=False)
    ids=encoded.input_ids+(header.ids if hasattr(header,'ids') else list(header))
    if thinking_prefix:ids.append(validate_tokenizer_contract(tokenizer)[THINK_START])
    return ids


def parse_generated_response(response_ids,tokenizer,*,thinking_prefix=False):
    special=validate_tokenizer_contract(tokenizer);ids=list(response_ids);eos=special[EOS_TOKEN]
    if not ids or ids[-1]!=eos or eos in ids[:-1]:raise ValueError('response is truncated or contains an early EOS')
    text=tokenizer.decode(ids[:-1],skip_special_tokens=False).rstrip()
    if not text.endswith(IM_END):raise ValueError('missing assistant end boundary')
    text=text[:-len(IM_END)].strip()
    if thinking_prefix:text=THINK_START+text
    reasoning=''
    if text.startswith(THINK_START):
        if text.count(THINK_START)!=1 or text.count(THINK_END)!=1:raise ValueError('ambiguous generated reasoning boundary')
        reasoning,text=text[len(THINK_START):].split(THINK_END);text=text.strip()
    if any(t in text or t in reasoning for t in REQUIRED_SPECIAL_TOKENS):raise ValueError('unexpected generated control token')
    if not text:raise ValueError('empty generated final answer')
    return {'content':text,'reasoning_content':reasoning.strip(),'terminated':True}

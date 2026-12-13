"""Lossless source adapters and explicit quality decisions for post-training."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata

from .data_contract import validate_record
from .packing import REQUIRED_SPECIAL_TOKENS
from .missing_context import has_structured_tool_calls, inspect_source
from .tool_context import UnsupportedToolSchema, record_to_messages

SCHEMA = 'yuformer-posttrain-v1'


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def normalized_prompt(messages):
    # Hashing only; do not rewrite original code/math whitespace in stored text.
    return [{'role':m['role'], 'content':' '.join(unicodedata.normalize('NFKC',m['content']).split())}
            for m in messages if m['role'] in ('system','user')]


def canonical_messages(rows):
    if not isinstance(rows, list) or not rows: raise ValueError('source has no dialogue list')
    result = []
    roles = {'human':'user','gpt':'assistant','system':'system','user':'user','assistant':'assistant','tool':'tool'}
    for raw in rows:
        role = raw.get('role',raw.get('from'))
        if role not in roles: raise ValueError('unsupported source role')
        content = raw.get('content',raw.get('value'))
        if not isinstance(content,str): raise ValueError('nontext or missing source content')
        row = {'role':roles[role], 'content':content.replace('\r\n','\n')}
        for key in ('reasoning_content','tool_calls','tool_call_id'):
            if raw.get(key) is not None: row[key] = raw[key]
        if row['role']=='assistant' and '<think>' in row['content']:
            match = re.fullmatch(r'\s*<think>(.*?)</think>\s*(.*)',row['content'],re.S)
            if not match or row.get('reasoning_content'):
                raise ValueError('ambiguous or incomplete source reasoning boundary')
            row['reasoning_content'],row['content'] = match.groups()
        if row['role']=='assistant' and '<|begin_of_thought|>' in row['content']:
            match=re.fullmatch(r'\s*<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>\s*<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>\s*',row['content'],re.S)
            if not match or row.get('reasoning_content'):
                raise ValueError('ambiguous or incomplete OpenThoughts reasoning boundary')
            row['reasoning_content'],row['content']=match.groups()
        result.append(row)
    return result


def classify(messages, source_id, raw):
    task = str(raw.get('domain',raw.get('task',raw.get('category','')))).lower()
    if source_id in ('opencoder','codeforces') or any(t in task for t in ['code','coding','program']): return 'code'
    if source_id in ('openr1_math','dapo_math') or 'math' in task: return 'math'
    if any(t in task for t in ['science','physics','chemistry','biology']): return 'science'
    if 'reason' in task or 'logic' in task or source_id=='openthoughts': return 'reasoning'
    text = '\n'.join(m['content'] for m in messages if m['role']=='user')
    if '```' in text or re.search(r'\b(def |class |SELECT |std::|function\s*\()',text): return 'code'
    if re.search(r'\\(?:frac|sqrt|sum|int)\b|求解|方程|证明|calculate|equation',text,re.I): return 'math'
    return 'instruction'


def adapt(raw, asset, row_index):
    source_id = asset['source_id']
    extra = {}
    raw_rows = next((raw.get(key) for key in ('messages', 'conversations', 'prompt')
                     if isinstance(raw.get(key), list)), [])
    context_review_reasons = inspect_source(raw, raw_rows)
    if has_structured_tool_calls(raw_rows) and not raw.get('source_tool_schemas'):
        context_review_reasons = sorted(set(context_review_reasons + ['structured_tool_calls_without_bound_schema']))
    if source_id in ('smoltalk','ultrachat','openr1_math'):
        messages = canonical_messages(raw['messages'])
        extra = {k:raw[k] for k in ('problem','answer','solution','problem_type','source','correctness_math_verify','correctness_llama','is_reasoning_complete') if k in raw}
        if source_id=='openr1_math':
            assistants=[m['content'] for m in raw['messages'] if m['role']=='assistant']
            matches=[i for i,g in enumerate(raw.get('generations',[])) if len(assistants)==1 and g==assistants[0]]
            if len(matches)!=1:raise ValueError('cannot bind selected answer to per-generation verifier')
            selected=matches[0]
            for key in ('is_reasoning_complete','correctness_math_verify'):
                flags=raw.get(key)
                if not isinstance(flags,list) or selected>=len(flags) or type(flags[selected]) is not bool:
                    raise ValueError('missing selected-answer completeness/correctness flag')
                extra['selected_'+key]=flags[selected]
            extra['selected_generation_index']=selected
    elif source_id in ('openthoughts','infinity'):
        messages = canonical_messages(raw['conversations'])
        if raw.get('system'):
            if not isinstance(raw['system'],str) or messages[0]['role']=='system':
                raise ValueError('ambiguous separate source system prompt')
            messages.insert(0,{'role':'system','content':raw['system']})
        extra = {k:v for k,v in raw.items() if k!='conversations'}
    elif source_id in ('opencoder','coig','alpaca_zh','belle_zh'):
        user = raw.get('instruction',raw.get('prompt'))
        answer = raw.get('output',raw.get('response'))
        if not isinstance(user,str) or not isinstance(answer,str): raise ValueError('instruction/answer adapter mismatch')
        if raw.get('input'):
            if not isinstance(raw['input'],str): raise ValueError('nontext instruction input')
            user += '\n\n'+raw['input']
        messages = [{'role':'user','content':user},{'role':'assistant','content':answer}]
        extra = {k:v for k,v in raw.items() if k not in ('instruction','prompt','input','output','response')}
    elif source_id=='dapo_math':
        messages = canonical_messages(raw['prompt'])
        extra = {k:v for k,v in raw.items() if k!='prompt'}
    elif source_id=='codeforces':
        problem = raw.get('description',raw.get('problem',raw.get('prompt')))
        if not isinstance(problem,str): raise ValueError('code problem adapter mismatch')
        for key in ('input_format','output_format','interaction_format','examples','note'):
            value=raw.get(key)
            if value:
                problem+='\n\n'+key+':\n'+(value if isinstance(value,str) else json.dumps(value,ensure_ascii=False))
        messages = [{'role':'user','content':problem}]
        extra = {k:v for k,v in raw.items() if k not in ('description','problem','prompt')}
    else: raise ValueError('unqualified source adapter')
    prompt = normalized_prompt(messages)
    if not prompt: raise ValueError('no source prompt')
    # Share a split across system-prompt variants and follow-up completions of
    # the same first user question. Do not hash the teacher answer into a split.
    group = stable_hash(next(m['content'] for m in prompt if m['role']=='user'))
    upstream_split = 'test' if re.search(r'(^|[/_-])test([/_-]|\b)',asset['file']) else 'train'
    source_split = upstream_split
    if source_id=='codeforces' and any(str(extra.get(k,'')).lower()=='test' for k in ['split','source_split']): source_split='test'
    ratio = int(group[:12],16)%1000
    split = 'test' if source_split=='test' else ('validation' if ratio<5 else ('test' if ratio<10 else 'train'))
    record = {'schema_version':SCHEMA,'sample_id':stable_hash([asset['repo'],asset['revision'],asset['file'],row_index]),
        'source':asset['repo'],'source_revision':asset['revision'],'license':asset['license'],'split':split,
        'messages':messages,'metadata':{'source_id':source_id,'source_file':asset['file'],'source_row':row_index,
            'source_asset_sha256':asset['sha256'] or asset.get('actual_sha256'),
            'upstream_split':source_split,'prompt_group_id':group,'task':classify(messages,source_id,raw),
            'language':'zh' if sum('\u4e00'<=c<='\u9fff' for m in messages for c in m['content'])>=20 else 'en_or_other',
            'use':asset['use'],'upstream_metadata':extra,'quality':{'decision':'review' if context_review_reasons else 'candidate','reasons':context_review_reasons,
                'answer_verification':'NOT_LOCALLY_VERIFIED','classification':'SOURCE_OR_RULE_NOT_LEARNED_CLASSIFIER'}}}
    if source_id in ('dapo_math','codeforces'):
        record['metadata']['use']='rl_math' if source_id=='dapo_math' else 'rl_code'
        if any(m['role']=='assistant' for m in messages): raise ValueError('RL prompt includes teacher answer')
    return record


def quality(record):
    messages = record['messages']
    is_rl = record['metadata']['use'].startswith('rl_')
    meta_quality = record.get('metadata', {}).get('quality', {})
    if not isinstance(meta_quality, dict):
        meta_quality = {'reasons': ['context_review_state_malformed']}
    pending_context = meta_quality.get('reasons', []) if isinstance(meta_quality, dict) else []
    if not isinstance(pending_context, list):
        pending_context = ['context_review_state_malformed']
    context_codes = {
        'message_has_nontext_context', 'message_context_inspection_over_limit',
        'message_context_text_over_limit', 'explicit_external_context_reference',
        'structured_tool_calls_without_bound_schema', 'context_review_state_malformed',
    }
    if any(not isinstance(reason, str) for reason in pending_context):
        pending_context = ['context_review_state_malformed']
    elif meta_quality.get('decision') != 'review':
        pending_context = [reason for reason in pending_context if reason in context_codes]
    pending_context = list(pending_context)
    if has_structured_tool_calls(messages) and not record.get('metadata', {}).get('source_tool_schemas'):
        pending_context.append('structured_tool_calls_without_bound_schema')
    pending_context = list(dict.fromkeys(pending_context))
    def combine(values):
        return list(dict.fromkeys([*values, *pending_context]))
    message_errors = [] if is_rl else validate_record(record)
    reasons = list(message_errors)
    if is_rl and messages[-1]['role']!='user': reasons.append('rl_prompt_must_end_user')
    strings = [str(m.get(k,'')) for m in messages for k in ('content','reasoning_content')]
    text = '\n'.join(strings)
    assistant_text = ''
    action_present = False
    if not is_rl:
        assistant_text = ''.join(m['content']+str(m.get('reasoning_content','')) for m in messages
                                 if m['role']=='assistant').strip()
        action_present = has_structured_tool_calls(messages)
        action_supervised = False
        if action_present:
            if not message_errors:
                try:
                    record_to_messages(record)
                except (UnsupportedToolSchema, ValueError, TypeError, RecursionError, OverflowError):
                    pending_context.append('structured_tool_action_unverified')
                else:
                    action_supervised = True
            else:
                pending_context.append('structured_tool_action_unverified')
            pending_context = list(dict.fromkeys(pending_context))
    if len(text.encode())>1024*1024: reasons.append('over_1MiB_record')
    if any(t in text for t in REQUIRED_SPECIAL_TOKENS): reasons.append('raw_control_token_injection')
    if '\x00' in text or '\ufffd' in text: reasons.append('invalid_text_or_replacement_character')
    if len(''.join(m['content'] for m in messages if m['role']=='user').strip())<8: reasons.append('too_short_prompt')
    upstream = record['metadata']['upstream_metadata']
    if not is_rl and len(assistant_text) < 2:
        if assistant_text:
            verified_single_digit = (record['metadata'].get('task')=='math' and len(assistant_text)==1
                                     and assistant_text in '0123456789'
                                     and upstream.get('answer')==assistant_text)
            if not verified_single_digit:
                pending_context.append('single_character_answer_requires_review')
        elif not action_supervised and not action_present:
            reasons.append('empty_answer')
        pending_context = list(dict.fromkeys(pending_context))
    if upstream.get('is_reasoning_complete') is False: reasons.append('upstream_reasoning_incomplete')
    if upstream.get('correctness_math_verify') is False: reasons.append('upstream_math_verifier_rejected')
    if upstream.get('selected_is_reasoning_complete') is False: reasons.append('selected_reasoning_incomplete')
    if upstream.get('selected_correctness_math_verify') is False: reasons.append('selected_math_verifier_rejected')
    if any(len(re.findall(r'(.)\1{63,}',s)) for s in strings): reasons.append('extreme_character_repetition')
    if set(reasons)=={'too_short_prompt'}:
        review=['short_prompt_requires_language_context_review']
        if record['license'].startswith('UNKNOWN'):review.append('license_scope_unresolved')
        return 'review',combine(review)
    if reasons: return 'drop',combine(reasons)
    if record['license'].startswith('UNKNOWN'): return 'review',combine(['license_scope_unresolved'])
    if pending_context: return 'review',pending_context
    return 'candidate',[]

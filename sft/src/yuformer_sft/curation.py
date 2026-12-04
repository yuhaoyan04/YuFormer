"""Explicit final-candidate quality checks; no claim of proof/semantic judging."""
import ast
import copy
import hashlib
import re

from .governance import stable_hash, canonical_messages
from .question_reservation import normalized_question, task_body


def integer_literal(text):
    text=text.strip().strip('$').strip()
    if re.fullmatch(r'[+-]?\d{1,12}',text):return int(text)
    match=re.fullmatch(r'Answer\s*:\s*\$?([+-]?\d{1,12})\$?\.?',text,re.I)
    if match:return int(match[1])
    boxes=list(re.finditer(r'\\boxed\{([+-]?\d{1,12})\}',text))
    if len(boxes)==1 and not re.search(r'\d',text[boxes[0].end():]):return int(boxes[0][1])
    return None


def curate_record(record,reservations,*,benchmark_index=None,raw_task_reference=None):
    r=copy.deepcopy(record);m=r['metadata'];q=m['quality'];reasons=list(q['reasons'])
    r['schema_version']='yuformer-posttrain-v2'
    original=stable_hash(record)
    transformations=[]
    if not m['use'].startswith('rl_'):
        try:
            normalized=canonical_messages(r['messages'])
            if normalized!=r['messages']:
                r['messages']=normalized;transformations.append('canonical_reasoning_and_line_endings')
        except (ValueError,TypeError):reasons.append('ambiguous_legacy_reasoning_format_requires_review')
        legacy=('<think>','</think>','<|begin_of_thought|>','<|end_of_thought|>','<|begin_of_solution|>','<|end_of_solution|>')
        if any(token in str(message.get(k,'')) for message in r['messages'] for k in ('content','reasoning_content') for token in legacy):
            reasons.append('residual_legacy_reasoning_marker_requires_review')
    if m['source_id']=='openthoughts' and m['task']=='reasoning':
        prompt='\n'.join(message['content'] for message in r['messages'] if message['role']=='user')
        if re.search(r'```|\b(?:write a program|input format|output format|standard input|std::|def\s+\w+\()',prompt,re.I):
            m['task']='code'
        elif re.search(r'\b(?:physics|chemistry|biology|quantum|molecule)\b',prompt,re.I):m['task']='science'
        elif re.search(r'\\(?:frac|sqrt|sum|int)\b|\b(?:triangle|polynomial|integer|equation|probability)\b',prompt,re.I):m['task']='math'
        m['upstream_task_classification']='reasoning'
    payload='\n'.join(str(message.get(k,'')) for message in r['messages'] for k in ('content','reasoning_content'))
    if re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}|\bhf_[A-Za-z0-9]{30,}',payload):
        reasons.append('possible_secret_material_quarantine')
    if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',payload):
        reasons.append('email_requires_privacy_context_review')
    if m.get('canonical_task_reference_only'):reasons.append('reference_roster_is_never_training_data')
    body=raw_task_reference if raw_task_reference is not None else None
    try:
        if body is None:body=task_body(r)
        body_id=hashlib.sha256(normalized_question(body).encode()).hexdigest()
    except (ValueError,StopIteration):
        reasons.append('unreservable_task_body');body_id='UNRESERVABLE'
    # Teacher examples can leak a reserved problem even when the user asks a
    # different question. Scan final answers and reasoning as separate messages.
    scan={**r,'messages':list(r['messages'])+[{'role':'user','content':message[key]}
        for message in r['messages'] if message['role']=='assistant'
        for key in ('content','reasoning_content') if message.get(key)]}
    try:reservation=reservations.scan(scan)
    except (ValueError,StopIteration):reservation={'status':'REVIEW_UNRESERVABLE_TASK','question_ids':[],'split':0}
    if reservation['status'].startswith('REVIEW_'):reasons.append('task_reservation_unresolved')
    if reservation['question_ids']:
        if reservation['split']>0:r['split']=max([r['split'],('train','validation','test')[reservation['split']]],key={'train':0,'validation':1,'test':2}.get)
        if not m['use'].startswith('rl_'):reasons.append('rl_task_body_reserved_sft_answer_quarantine')
    if m['use'].startswith('rl_') and body_id not in reservations.groups:
        reasons.append('rl_task_missing_canonical_reservation')
    overlap=benchmark_index.scan(r['messages']) if benchmark_index is not None else None
    if overlap is not None and overlap['status']!='NO_MATCH_UNDER_DECLARED_POLICY':reasons.append('additional_benchmark_overlap_quarantine')
    assistants=[message for message in r['messages'] if message['role']=='assistant']
    if not m['use'].startswith('rl_') and (not assistants or
        (not assistants[-1]['content'].strip() and not assistants[-1].get('tool_calls'))):
        reasons.append('missing_final_assistant_answer')
    teacher='\n'.join(str(message.get(k,'')) for message in assistants for k in ('content','reasoning_content'))
    if re.search(r"(?:\bi am\b|\bi'm\b|我是|作为).{0,48}(?:chatgpt|openai|gpt-4|claude|anthropic)",teacher,re.I):
        reasons.append('upstream_teacher_identity_claim_requires_review')
    literal={'status':'NOT_APPLICABLE'}
    if m['task']=='math' and assistants:
        target=m['upstream_metadata'].get('answer')
        gold=integer_literal(target) if isinstance(target,str) else None
        prediction=integer_literal(assistants[-1]['content'])
        if gold is None or prediction is None:literal={'status':'UNSUPPORTED_LITERAL_FORMAT_NOT_GRADED'}
        else:
            literal={'status':'FINAL_INTEGER_MATCH_ONLY' if prediction==gold else 'FINAL_INTEGER_MISMATCH',
                'scope':'Final integer only, not proof or reasoning verification'}
            if prediction!=gold:reasons.append('local_final_integer_mismatch')
            else:q['answer_verification']='FINAL_INTEGER_MATCH_ONLY'
    syntax={'status':'NOT_APPLICABLE'}
    if m['task']=='code' and assistants:
        blocks=[];openings=0
        for message in assistants:
            openings+=len(re.findall(r'(?m)^\s*```[ \t]*(?:python|py)[ \t]*$',message['content'],re.I))
            blocks.extend(re.findall(r'```[ \t]*(?:python|py)[ \t]*\n(.*?)```',message['content'],re.S|re.I))
        parsed=0
        try:
            if openings>len(blocks):raise ValueError('unterminated Python markdown fence')
            for block in blocks:
                if len(block.encode())>128<<10:raise ValueError('Python fence exceeds syntax review budget')
                ast.parse(block);parsed+=1
            syntax={'status':'PYTHON_SYNTAX_ONLY_NOT_EXECUTED' if parsed else 'NO_LABELED_PYTHON_FENCES','parsed_blocks':parsed}
        except (SyntaxError,ValueError,RecursionError):
            syntax={'status':'REVIEW_INVALID_OR_UNSUPPORTED_PYTHON_FENCE'};reasons.append('python_fence_syntax_requires_review')
    if m['use']=='rl_code':
        contract=m.get('reward_contract',{})
        if contract.get('calibration',{}).get('status')!='PASS_GOLD_AND_THREE_NEGATIVE_CONTROLS':
            reasons.append('code_reward_not_locally_calibrated')
    if m['use']=='rl_math':
        contract=m.get('reward_contract',{})
        ground=contract.get('ground_truth')
        if contract.get('grader')!='strict_integer_final_v1' or not isinstance(ground,str) or not re.fullmatch(r'[+-]?\d{1,12}',ground):
            reasons.append('math_reward_contract_not_supported')
    q['decision']='review' if reasons or q['decision']!='candidate' else 'candidate';q['reasons']=sorted(set(reasons))
    m['curation']={'version':'final-candidate-v1','source_record_sha256':original,
        'canonical_question_sha256':body_id,'reservation':reservation,'additional_benchmark_scan':overlap,
        'local_integer_answer_check':literal,'local_python_syntax_check':syntax,
        'text_transformations':transformations,
        'license_cohort':r['license'],'selection_priority_kind':'SOURCE_AND_RULE_NOT_LEARNED_JUDGE'}
    return r

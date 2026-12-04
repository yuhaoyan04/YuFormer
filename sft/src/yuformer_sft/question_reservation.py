"""Fence known RL task bodies against SFT answers, including prompt wrappers."""
from collections import defaultdict
import hashlib
import re
import unicodedata

DAPO_PREFIX='Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n'
DAPO_SUFFIX='\n\nRemember to put your answer on its own line after "Answer:".'
CODE_SUFFIX='\n\nWrite a Python program that reads standard input and writes standard output.'


def normalized_question(text):
    # Matching identity only. Original text, numeric values and actual code stay
    # untouched. Dollar/LaTeX display delimiters are conservative split fences.
    text=unicodedata.normalize('NFKC',text).casefold()
    for value in ('\\(','\\)','\\[','\\]','$'):text=text.replace(value,'')
    return ''.join(text.split())


def task_body(record):
    meta=record['metadata'];source=meta['source_id']
    text=next(m['content'] for m in record['messages'] if m['role']=='user')
    if source=='dapo_math':
        if not text.startswith(DAPO_PREFIX) or not text.rstrip().endswith(DAPO_SUFFIX):
            raise ValueError('unknown DAPO prompt wrapper; no task-body reservation claim')
        text=text[len(DAPO_PREFIX):].rstrip()[:-len(DAPO_SUFFIX)]
    elif source=='codeforces':
        text=re.split(r'\n\n(?:input_format|output_format|interaction_format|examples|note):\n',text,maxsplit=1)[0]
    elif source in ('apps_train','taco_train'):
        if text.endswith(CODE_SUFFIX):text=text[:-len(CODE_SUFFIX)]
    elif source=='mbpp_train':
        text=re.sub(r'\n\nImplement the Python function `[A-Za-z_]\w*`\.$','',text)
    elif source=='openr1_math':
        value=meta['upstream_metadata'].get('problem')
        if isinstance(value,str) and value.strip():text=value
    text=text.strip()
    if len(normalized_question(text))<8:raise ValueError('empty/too-short canonical task body')
    return text


class QuestionReservations:
    def __init__(self,records,*,max_normalized_bytes=512<<20,max_questions=500000):
        import ahocorasick
        self.index=ahocorasick.Automaton();self.groups={};self.aliases=0;self.bodies={};size=0
        for record in records:
            if not record['metadata']['use'].startswith('rl_'):raise ValueError('reservation index accepts only RL records')
            body=normalized_question(task_body(record));identity=hashlib.sha256(body.encode()).hexdigest()
            split={'train':0,'validation':1,'test':2}[record['split']]
            if identity in self.groups:self.aliases+=1
            else:
                size+=len(body.encode())
                if size>max_normalized_bytes or len(self.bodies)>=max_questions:raise MemoryError('RL question reservation index exceeds configured byte/count budget')
                self.bodies[identity]=body
            self.groups[identity]={'split':max(split,self.groups.get(identity,{}).get('split',0)),
                'task':record['metadata']['task']}
        # Index a rare 64-character anchor, then verify the ENTIRE task body.
        # Full long questions in a trie cost one C node per character and can
        # require many GiB even when the source files look small.
        def anchors(body):
            middle=max(0,(len(body)-64)//2)
            return {body[:64],body[middle:middle+64],body[-64:]}
        frequency=defaultdict(int)
        for body in self.bodies.values():
            for anchor in anchors(body):frequency[anchor]+=1
        patterns=defaultdict(list)
        for identity,body in self.bodies.items():
            anchor=min(anchors(body),key=lambda value:(frequency[value],value));patterns[anchor].append(identity)
        for anchor,identities in patterns.items():self.index.add_word(anchor,tuple(identities))
        self.has_patterns=len(self.index)>0
        if self.has_patterns:self.index.make_automaton()

    def scan(self,record):
        found=set();count=0
        messages=[m['content'] for m in record['messages'] if m['role']=='user']
        # Canonical bodies additionally catch source-specific formatting of the
        # first task. Unknown wrappers never silently become a clean RL prompt.
        messages.append(task_body(record))
        for value in messages:
            norm=normalized_question(value);checked=set()
            if not self.has_patterns:continue
            for _,identities in self.index.iter(norm):
                for identity in identities:
                    if identity in checked:continue
                    checked.add(identity);count+=1
                    if count>10000:return {'status':'REVIEW_RESERVATION_MATCH_BUDGET','question_ids':sorted(found)[:32],'split':2}
                    if self.bodies[identity] in norm:found.add(identity)
        split=max((self.groups[k]['split'] for k in found),default=0)
        return {'status':'RL_TASK_BODY_MATCH' if found else 'NO_MATCH_UNDER_DECLARED_POLICY',
            'question_ids':sorted(found)[:32],'split':split}

    def fence(self,record):
        result=self.scan(record);meta=record['metadata'];reasons=meta['quality']['reasons']
        meta['task_body_reservation']=result
        if result['question_ids'] or result['status']=='REVIEW_RESERVATION_MATCH_BUDGET':
            if result['split']>0:record['split']=('train','validation','test')[result['split']]
            if not meta['use'].startswith('rl_'):
                reasons.append('rl_task_body_reserved_sft_answer_quarantine')
                meta['quality']['decision']='review'
        return record

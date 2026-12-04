"""Additional exact task-body benchmark fences, including short wrapped tasks."""
from collections import defaultdict
import hashlib

from .decontamination import BenchmarkIndex
from .question_reservation import QuestionReservations, normalized_question


def strip_math_delimiters(text):
    for value in ('\\(','\\)','\\[','\\]','$'):text=text.replace(value,'')
    return text


class CanonicalBenchmarkIndex:
    def __init__(self,references):
        references=list(references)
        self.primary=BenchmarkIndex([(i,s,strip_math_delimiters(t)) for i,s,t in references])
        self.counts=self.primary.counts;self.reference_ids=defaultdict(list);records=[];self.too_short=0
        for identity,source,text in references:
            normalized=normalized_question(text)
            if len(normalized)<8:self.too_short+=1;continue
            key=hashlib.sha256(normalized.encode()).hexdigest();self.reference_ids[key].append(identity)
            records.append({'split':'test','messages':[{'role':'user','content':text}],
                'metadata':{'source_id':'benchmark_body','use':'rl_math','task':'math','upstream_metadata':{}}})
        self.task_index=QuestionReservations(records)

    def scan(self,messages):
        normalized=[{**m,**{k:strip_math_delimiters(m[k]) for k in ('content','reasoning_content') if isinstance(m.get(k),str)}} for m in messages]
        primary=self.primary.scan(normalized)
        if primary['status']!='NO_MATCH_UNDER_DECLARED_POLICY':return primary
        values=[{'role':'user','content':m[k]} for m in messages for k in ('content','reasoning_content')
            if isinstance(m.get(k),str) and len(normalized_question(m[k]))>=8]
        if not values:return primary
        result=self.task_index.scan({'messages':values,'metadata':{'source_id':'benchmark_body','upstream_metadata':{}}})
        if result['status'].startswith('REVIEW_'):return {'status':'REVIEW_CANONICAL_BENCHMARK_MATCH_BUDGET','references':[]}
        if result['question_ids']:
            ids=sorted({identity for key in result['question_ids'] for identity in self.reference_ids[key]})
            return {'status':'REVIEW_CANONICAL_FULL_BENCHMARK_OVERLAP','references':ids[:32]}
        return primary

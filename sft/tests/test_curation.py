from test_global_corpus import record
from yuformer_sft.curation import curate_record, integer_literal
from yuformer_sft.decontamination import BenchmarkIndex
from yuformer_sft.question_reservation import QuestionReservations


def test_reserved_rl_problem_quoted_inside_teacher_answer_is_quarantined():
    body='A boat travels 34 kilometers upstream and 21 kilometers downstream. Calculate its average speed.'
    rl=record(body,source='math_pool',use='rl_math');index=QuestionReservations([rl])
    r=record('Give one example of an interesting math word problem.')
    r['messages'][-1]['content']='For example, '+body+' Here is the solution.'
    out=curate_record(r,index)
    assert out['metadata']['quality']['decision']=='review'
    assert 'rl_task_body_reserved_sft_answer_quarantine' in out['metadata']['quality']['reasons']


def test_integer_match_is_limited_and_mismatch_goes_to_review():
    r=record();r['metadata']['task']='math';r['metadata']['upstream_metadata']['answer']='34'
    r['messages'][-1]['content']='Hence the answer is $\\boxed{34}$.'
    out=curate_record(r,QuestionReservations([]))
    assert out['schema_version']=='yuformer-posttrain-v2'
    assert out['metadata']['quality']['answer_verification']=='FINAL_INTEGER_MATCH_ONLY'
    r['messages'][-1]['content']='Answer: 35'
    assert curate_record(r,QuestionReservations([]))['metadata']['quality']['decision']=='review'
    assert integer_literal('The answer might be 34 or 35') is None


def test_python_fences_are_parsed_not_executed_and_teacher_identity_is_reviewed():
    r=record();r['metadata']['task']='code';r['messages'][-1]['content']='```python\nimport os\nos.remove("/never-run")\n```'
    out=curate_record(r,QuestionReservations([]))
    assert out['metadata']['curation']['local_python_syntax_check']['status']=='PYTHON_SYNTAX_ONLY_NOT_EXECUTED'
    r['messages'][-1]['content']='```python\ndef broken(:\n```'
    assert curate_record(r,QuestionReservations([]))['metadata']['quality']['decision']=='review'
    r['messages'][-1]['content']='I am ChatGPT, trained by OpenAI.'
    assert curate_record(r,QuestionReservations([]))['metadata']['quality']['decision']=='review'


def test_benchmark_extra_and_uncalibrated_rl_are_not_silently_promoted():
    body='A benchmark asks about twelve ships carrying thirty four crates over a river.'
    r=record(body)
    out=curate_record(r,QuestionReservations([]),benchmark_index=BenchmarkIndex([('extra','taco',body)]))
    assert out['metadata']['quality']['decision']=='review'
    rl=record(body,source='code_pool',use='rl_code')
    assert curate_record(rl,QuestionReservations([rl]))['metadata']['quality']['decision']=='review'


def test_explicit_openthoughts_code_cues_enable_final_code_syntax_check():
    r=record('Write a program. Input format: two integers. Output format: their sum.',source='openthoughts')
    r['metadata']['task']='reasoning';r['messages'][-1]['content']='```python\ndef broken(:\n```'
    result=curate_record(r,QuestionReservations([]))
    assert result['metadata']['task']=='code' and result['metadata']['upstream_task_classification']=='reasoning'
    assert result['metadata']['quality']['decision']=='review'


def test_instruction_output_source_thinking_is_canonicalized_and_requires_reencoding():
    r=record('Write a simple Python program printing the number34.',source='opencoder');r['metadata']['task']='code'
    r['messages'][-1]['content']='<think>Consider the requested constant.</think>\n```python\nprint(34)\n```'
    out=curate_record(r,QuestionReservations([]))
    assert out['metadata']['quality']['decision']=='candidate'
    assert out['messages'][-1]['reasoning_content']=='Consider the requested constant.'
    assert out['metadata']['curation']['text_transformations']==['canonical_reasoning_and_line_endings']
    r['messages'][-1]['content']='<|begin_of_solution|>34<|end_of_solution|>'
    assert curate_record(r,QuestionReservations([]))['metadata']['quality']['decision']=='review'


def test_reasoning_only_and_unterminated_final_python_are_quarantined():
    r=record();r['messages'][-1].update(content='',reasoning_content='Reasoning without any final result.')
    assert 'missing_final_assistant_answer' in curate_record(r,QuestionReservations([]))['metadata']['quality']['reasons']
    r['metadata']['task']='code';r['messages'][-1]={'role':'assistant','content':'```python\nprint(34)\n'}
    assert curate_record(r,QuestionReservations([]))['metadata']['quality']['decision']=='review'

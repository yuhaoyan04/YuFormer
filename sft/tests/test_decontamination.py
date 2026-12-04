import io
import zipfile

import pytest
from yuformer_sft.decontamination import BenchmarkIndex, benchmark_rows, question


def test_overlap_scans_late_answer_and_reasoning_but_does_not_join_messages():
    text = 'A benchmark asks about twelve different ships carrying thirty four crates over a river.'
    index = BenchmarkIndex([('a','math',text), ('b','zh','求出下列方程的解。')])
    result = index.scan([{'content':'unrelated'}, {'content':'x'*20000, 'reasoning_content':text.upper()}])
    assert result['status'] == 'REVIEW_EXACT_BENCHMARK_OVERLAP'
    assert index.scan([{'content':'求出下列方程的解。'}])['references'] == ['b']
    assert index.scan([{'content':text[:40]},{'content':text[40:]}])['status'] == 'NO_MATCH_UNDER_DECLARED_POLICY'


def test_anchor_edits_repetition_and_numeric_variants():
    text = ''.join(chr(0x4e00+i) for i in range(240))
    index = BenchmarkIndex([('a','math',text)])
    edited = text[:100]+' added text '+text[100:]
    assert index.scan([{'content':edited}])['status'] == 'REVIEW_MULTI_ANCHOR_BENCHMARK_OVERLAP'
    short = BenchmarkIndex([('b','math','What is the product of 12345 and 67890 under modular arithmetic?')])
    assert short.scan([{'content':'What is the product of 12346 and 67890 under modular arithmetic?'}])['status'] == 'NO_MATCH_UNDER_DECLARED_POLICY'
    repetitive = BenchmarkIndex([('r','math','x'*160)])
    assert repetitive.scan([{'content':'x'*20000}])['status'] == 'REVIEW_MATCH_BUDGET_EXCEEDED'


def test_zip_paths_and_budget_are_checked_without_extracting(tmp_path):
    path = tmp_path/'bad.zip'
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('../test/a.csv','Question\nabc\n')
    with pytest.raises(ValueError,match='unsafe'):
        list(benchmark_rows('cmmlu_eval',path))
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('test/a.csv','Question,A,B,C,D,Answer\nabc,a,b,c,d,A\n')
    assert list(benchmark_rows('cmmlu_eval',path))[0][1]['Question'] == 'abc'


@pytest.mark.parametrize('source', ['mmlu_eval', 'mmlu_pro_eval'])
def test_new_heldout_sources_are_question_references_and_catch_answer_embedded_copy(source):
    prompt = 'Which of these molecules has the largest dipole moment under the stated conditions?'
    value = question(source, {'question': prompt, 'answer': 'C', 'cot_content': 'Never use this as SFT.'})
    assert value == prompt
    index = BenchmarkIndex([('heldout:1', source, value)])
    assert index.scan([{'role': 'assistant', 'content': 'For example, '+prompt}])['status'] == 'REVIEW_EXACT_BENCHMARK_OVERLAP'
    with pytest.raises(ValueError, match='empty/nontext'):
        question(source, {'question': ''})

import importlib.util
import json
from pathlib import Path
import tracemalloc

import pytest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('stream_question_tests',ROOT/'tools/stream_jsonl_questions.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


@pytest.mark.parametrize('chunk',[1,2,7,65536])
def test_chunk_boundaries_escapes_unicode_nested_values_and_original_line_ids(tmp_path,chunk):
    path=tmp_path/'reference.jsonl'
    first={'unused':{'values':[None,True,False,-2,1.5,1e20,{'key':'ignore\\"\n'}]},
           'question':'数学 "quote" \\ newline\n🚀'}
    second={'question':'Second question?','tail':[{},[],{'nested':'still validated'}]}
    path.write_bytes(('\n'+json.dumps(first)+'\r\n\r\n'+json.dumps(second)).encode())
    assert list(m.iter_question_rows(path,'question',chunk_chars=chunk))==[
        ('1',{'question':first['question']}),('3',{'question':second['question']})]


@pytest.mark.parametrize('raw',[
    '{"question":"valid","aux":"bad\\q"}',
    '{"question":"valid","aux":"bad\\u0Z00"}',
    '{"question":"valid","aux":"bad\tcontrol"}',
    '{"question":"valid","aux":[1,]}',
    '{"question":"valid","aux":{"nested":true,}}',
    '{"question":"valid","aux":01}',
    '{"question":"valid","aux":1e}',
    '{"question":"valid","aux":NaN}',
    '{"question":"valid","aux":falsex}',
    '{"question":"valid","aux":"unterminated}',
    '{"question":"valid"',
    '{"question":"a","question":"b"}',
    r'{"question":"a","\u0071uestion":"b"}',
    '{"question":null}',
    '{"missing":"no question"}',
    '{"question":"a"}{"question":"b"}',
    '{"question":"valid",\n"aux":1}',
])
def test_ignored_tails_and_ambiguous_question_fields_cannot_be_partially_accepted(tmp_path,raw):
    path=tmp_path/'bad.jsonl';path.write_text(raw+'\n')
    with pytest.raises(ValueError):list(m.iter_question_rows(path,'question',chunk_chars=3))


def test_over64mib_ignored_string_is_streamed_with_small_python_heap_and_late_question(tmp_path):
    path=tmp_path/'large.jsonl'
    with path.open('wb') as f:
        f.write(b'{"unused":"')
        block=b'x'*65536
        for _ in range(1040):f.write(block)
        f.write(b'","question":"Only retain this question?","end":true}\n')
    assert path.stat().st_size>64<<20
    tracemalloc.start()
    try:
        rows=list(m.iter_question_rows(path,'question'))
        _,maximum=tracemalloc.get_traced_memory()
    finally:tracemalloc.stop()
    assert rows==[('0',{'question':'Only retain this question?'})]
    assert maximum<8<<20


@pytest.mark.parametrize('limit',['capture','depth','number'])
def test_streaming_still_has_capture_depth_and_numeric_token_budgets(tmp_path,monkeypatch,limit):
    raw='{"question":"Long enough question?","aux":100000}'
    if limit=='capture':monkeypatch.setattr(m,'MAX_CAPTURE_BYTES',8)
    if limit=='depth':
        monkeypatch.setattr(m,'MAX_DEPTH',2);raw='{"question":"x","aux":[[[1]]]}'
    if limit=='number':monkeypatch.setattr(m,'MAX_NUMBER_CHARS',3)
    path=tmp_path/'budget.jsonl';path.write_text(raw+'\n')
    with pytest.raises(ValueError):list(m.iter_question_rows(path,'question',chunk_chars=2))


def test_invalid_utf8_is_rejected_even_inside_an_ignored_field(tmp_path):
    path=tmp_path/'encoding.jsonl';path.write_bytes(b'{"question":"ok","aux":"\xff"}\n')
    with pytest.raises(UnicodeDecodeError):list(m.iter_question_rows(path,'question',chunk_chars=1))

from pathlib import Path

import pytest
from tokenizers import Tokenizer
from yuformer_sft.generation import generation_prompt, parse_generated_response
from yuformer_sft.packing import encode_chat


def test_final_tokenizer_sft_prefix_matches_generation_and_reasoning_roundtrips():
    path=Path(__file__).resolve().parents[2]/'tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json'
    tokenizer=Tokenizer.from_file(str(path))
    messages=[{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':'求出 2+3 的结果。'}]
    answer={'role':'assistant','content':'Answer: 5','reasoning_content':'Compute 2+3=5.'}
    encoded=encode_chat(messages+[answer],tokenizer)
    for thinking in [False,True]:
        prefix=generation_prompt(messages,tokenizer,thinking_prefix=thinking)
        assert encoded.input_ids[:len(prefix)]==prefix
        response=encoded.input_ids[len(prefix):]
        result=parse_generated_response(response,tokenizer,thinking_prefix=thinking)
        assert result['content']==answer['content'] and result['reasoning_content']==answer['reasoning_content']
        with pytest.raises(ValueError,match='truncated'):parse_generated_response(response[:-1],tokenizer,thinking_prefix=thinking)
    with pytest.raises(ValueError,match='user-ended'):generation_prompt(messages+[answer],tokenizer)

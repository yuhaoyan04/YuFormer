"""Regression tests for UTF-8 byte offsets and builder-only character conversion."""
from types import SimpleNamespace

import pytest

from yuformer_eval.repoqa_adapter import paired_contexts, reference_function


def _unicode_repo():
    text = "π before\r\n  def f():\r\n    return 'λ'\r\nΩ after\r\n"
    raw = text.encode('utf8')
    start = raw.index(b'def f():')
    end = raw.index(b"\n\xce\xa9 after")
    needle = {'path': 'src.py', 'name': 'f', 'start_byte': start,
              'end_byte': end, 'start_line': 1, 'end_line': 3,
              'description': 'return the value'}
    return text, raw, needle, {'content': {'src.py': text}, 'dependency': {'src.py': []},
                               'needles': [needle]}


def test_reference_uses_byte_offsets_with_utf8_crlf_and_first_line_indent():
    _, _, needle, repo = _unicode_repo()
    assert reference_function(repo, needle) == "def f():\r\n    return 'λ'\r"


def test_reference_rejects_split_codepoint_and_out_of_bounds_offsets():
    text = 'π\nf()\n'
    raw = text.encode('utf8')
    base = {'path': 'a.py', 'start_byte': 0, 'end_byte': 2,
            'start_line': 0, 'end_line': 1}
    repo = {'content': {'a.py': text}}
    split = dict(base, start_byte=1, end_byte=2)
    with pytest.raises(ValueError, match='splits a UTF-8 codepoint'):
        reference_function(repo, split)
    overrun = dict(base, end_byte=len(raw) + 1, end_line=2)
    with pytest.raises(ValueError, match='invalid original RepoQA reference byte range'):
        reference_function(repo, overrun)


def test_reference_rejects_bool_or_out_of_range_lines_and_line_mismatch():
    text = 'before\ndef f():\n    return 1\nafter\n'
    raw = text.encode('utf8')
    start = raw.index(b'def f')
    end = raw.index(b'\nafter')
    needle = {'path': 'a.py', 'start_byte': start, 'end_byte': end,
              'start_line': 1, 'end_line': 3}
    repo = {'content': {'a.py': text}}
    assert reference_function(repo, needle).startswith('def f')
    with pytest.raises(ValueError, match='invalid original RepoQA reference line range'):
        reference_function(repo, dict(needle, start_line=True))
    with pytest.raises(ValueError, match='invalid original RepoQA reference line range'):
        reference_function(repo, dict(needle, end_line=99))
    with pytest.raises(ValueError, match='byte and line references disagree'):
        reference_function(repo, dict(needle, start_line=0))


class _CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(range(len(text))), tokens=list(text))


def test_paired_contexts_converts_only_builder_copy_and_preserves_source_needle():
    text, raw, needle, repo = _unicode_repo()
    original = dict(needle)
    expected_start = len(raw[:needle['start_byte']].decode('utf8'))
    expected_end = len(raw[:needle['end_byte']].decode('utf8'))
    observed = []

    def make_context(builder_needle, files, position, requested_budget, language):
        assert builder_needle is not needle
        assert builder_needle['start_byte'] == expected_start
        assert builder_needle['end_byte'] == expected_end
        assert files == [('src.py', text)]
        observed.append((builder_needle, position, language))
        reference = text[builder_needle['start_byte']:builder_needle['end_byte']]
        context = 'x' * (requested_budget - len(reference)) + reference
        return {'code_context': context, 'needle_token_start': len(context) - len(reference)}

    env = {'topological_sort': lambda graph: ['src.py'],
           'TEMPLATE': 'instruction\ncode_context\ndescription\ninstruction',
           'INSTRUCTION': 'I', 'make_code_context': make_context}
    pairs = paired_contexts(env, _CharacterTokenizer(), repo, needle,
                            language='python', contexts=(4096,), generation_tokens=768)
    assert len(pairs) == 1 and pairs[0]['reference'] == reference_function(repo, needle)
    assert pairs[0]['reference'] in pairs[0]['input']
    assert observed and needle == original


def test_ascii_offsets_are_unchanged_for_upstream_builder_interface():
    text = 'def f():\n    return 1\n'
    raw = text.encode('utf8')
    start, end = raw.index(b'def'), raw.index(b'\n')
    needle = {'path': 'a.py', 'start_byte': start, 'end_byte': end,
              'start_line': 0, 'end_line': 1, 'description': 'f'}
    repo = {'content': {'a.py': text}, 'dependency': {'a.py': []}, 'needles': [needle]}
    observed = []
    def make_context(clone, files, position, budget, language):
        observed.append((clone['start_byte'], clone['end_byte']))
        reference = text[clone['start_byte']:clone['end_byte']]
        context = 'x' * (budget - len(reference)) + reference
        return {'code_context': context, 'needle_token_start': len(context)-len(reference)}
    env = {'topological_sort': lambda graph: ['a.py'],
           'TEMPLATE': 'instruction\ncode_context\ndescription\ninstruction',
           'INSTRUCTION': 'I', 'make_code_context': make_context}
    paired_contexts(env, _CharacterTokenizer(), repo, needle, language='python',
                    contexts=(4096,), generation_tokens=768)
    assert observed == [(start, end)]

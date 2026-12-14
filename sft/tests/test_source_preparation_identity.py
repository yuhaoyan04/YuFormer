"""Synthetic source identity failures and valid exact-dialogue deduplication."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer, models, pre_tokenizers
from yuformer_sft.packing import REQUIRED_SPECIAL_TOKENS, validate_tokenizer_contract

ROOT = Path(__file__).resolve().parents[2]

def _prepare_module():
    path = ROOT / 'sft/scripts/prepare_posttrain_corpus.py'
    spec = importlib.util.spec_from_file_location('source_identity_regression_worker', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def _write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path

def _json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)+'\n').encode()

def _inputs(root, *, repos, answers):
    vocab = {token: i for i, token in enumerate(REQUIRED_SPECIAL_TOKENS)}
    vocab['[UNK]'] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(list(REQUIRED_SPECIAL_TOKENS))
    assert validate_tokenizer_contract(tokenizer)['<|endoftext|>'] == 0
    token_path = _write(root/'tokenizer.json', tokenizer.to_str().encode())
    acquisition = root/'acquisition'
    assets = []
    for index, source in enumerate(('alpaca_zh', 'belle_zh')):
        raw = _json({'instruction': 'A shared synthetic question about stable source identities',
                     'output': answers[index]})
        revision = '3' * 40
        path = _write(acquisition/'raw'/source/revision/'train.jsonl', raw)
        digest = hashlib.sha256(raw).hexdigest()
        _write(path.with_name(path.name+'.receipt.json'), _json({
            'status': 'VERIFIED_DOWNLOAD', 'revision': revision, 'actual_sha256': digest}))
        assets.append({'kind': 'data', 'source_id': source, 'revision': revision,
            'file': 'train.jsonl', 'bytes': len(raw), 'sha256': digest,
            'license': 'SYNTHETIC_TEST_ONLY', 'repo': repos[index], 'use': 'sft_instruction'})
    _write(acquisition/'source_assets.lock.json', _json({'assets': assets}))
    _write(acquisition/'download_status.json', _json({'status': 'VERIFIED_ALL_DOWNLOADS'}))
    return argparse.Namespace(acquisition=acquisition, out=root/'prepared',
                              tokenizer=token_path, source_id=None)

def test_conflicting_sample_identity_aborts_and_closes_owned_writers(tmp_path):
    worker = _prepare_module()
    args = _inputs(tmp_path, repos=('synthetic/shared',)*2,
                   answers=('first independent answer', 'different independent answer'))
    captured = {'db': [], 'decisions': []}
    class DB:
        def __init__(self, inner): self.inner, self.closed = inner, False
        def __getattr__(self, name): return getattr(self.inner, name)
        def close(self): self.closed = True; return self.inner.close()
    class File:
        def __init__(self, inner): self.inner, self.closed = inner, False
        def __getattr__(self, name): return getattr(self.inner, name)
        def close(self): self.closed = True; return self.inner.close()
    original_connect, original_open = worker.sqlite3.connect, Path.open
    def connect(*a, **kw):
        db = DB(original_connect(*a, **kw)); captured['db'].append(db); return db
    def open_path(path, *a, **kw):
        f = original_open(path, *a, **kw)
        if path.name == 'decisions.jsonl':
            f = File(f); captured['decisions'].append(f)
        return f
    import pytest
    with patch.object(worker.sqlite3, 'connect', connect), patch.object(Path, 'open', open_path):
        with contextlib.redirect_stdout(io.StringIO()):
            with pytest.raises(RuntimeError, match='E_SOURCE_SAMPLE_ID_CONTENT_CONFLICT'):
                worker.main(args)
    assert len(captured['db']) == len(captured['decisions']) == 1
    assert captured['db'][0].closed and captured['decisions'][0].closed
    assert not (args.out/'preparation_status.json').exists()

def test_same_dialogue_with_distinct_upstream_identities_remains_deduplicated(tmp_path):
    worker = _prepare_module()
    args = _inputs(tmp_path, repos=('synthetic/source-a','synthetic/source-b'),
                   answers=('the same answer in both sources',)*2)
    with contextlib.redirect_stdout(io.StringIO()): worker.main(args)
    status = json.loads((args.out/'preparation_status.json').read_text())
    assert status['status'] == 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE'
    assert status['counts']['source_rows'] == 2
    assert status['counts']['exact_dialogue_duplicate'] == 1
    assert status['counts']['indexed_candidate'] == 1
    assert sum(item['rows'] for item in status['outputs'].values()) == 1
    for item in status['outputs'].values():
        records = [json.loads(line) for line in (args.out/item['file']).read_text().splitlines()]
        assert len(records) == 1 and records[0]['metadata']['assistant_target_tokens'] > 0

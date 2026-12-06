import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'sft/src'), str(ROOT / 'sft/tests'), str(ROOT / 'tools')]
from test_packing import FixtureTokenizer
from yuformer_sft.offline_dataset import PackedDataset, build_packs, file_sha
from yuformer_sft.packing import encode_chat

spec = importlib.util.spec_from_file_location('pack_origin', ROOT / 'tools/audit_candidate_pack_origin.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.fixture
def assets(tmp_path):
    tokenizer = FixtureTokenizer()
    records = []
    for i in range(4):
        record = {'sample_id': hashlib.sha256(str(i).encode()).hexdigest(), 'split': 'train',
                  'messages': [{'role': 'user', 'content': 'Q' + str(i)}, {'role': 'assistant', 'content': 'A' + str(i)}],
                  'metadata': {'source_id': 'source' + str(i % 2), 'use': 'sft', 'quality': {'decision': 'candidate'},
                               'curation': {'shuffle_key': f'{i:064x}'}}}
        encoded = encode_chat(record['messages'], tokenizer)
        record['metadata'].update(token_count=len(encoded.input_ids), assistant_target_tokens=sum(t != -100 for t in encoded.labels[1:]))
        records.append(record)
    corpus = tmp_path / 'corpus'
    outputs = {}
    for source in ('source0', 'source1'):
        rel = f'sft/32k/train/{source}/part-00000.jsonl'
        path = corpus / rel
        path.parent.mkdir(parents=True)
        path.write_text(''.join(json.dumps(r) + '\n' for r in records if r['metadata']['source_id'] == source))
        outputs[rel] = {'rows': 2, 'bytes': path.stat().st_size, 'sha256': file_sha(path)}
    (corpus / 'curation_status.json').write_text(json.dumps({'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE',
        'outputs': outputs, 'tokenizer_sha256': 'a' * 64}))
    out = tmp_path / 'packed'
    build_packs(records, out, tokenizer=tokenizer, tokenizer_sha256='a' * 64,
                input_identity={'curation_status_sha256': file_sha(corpus / 'curation_status.json'), 'stage': '32k', 'split': 'train'},
                seq_len=32768, alignment_packs=8)
    return out / 'manifest.json', corpus, tokenizer, records


def rebind(path):
    manifest = json.loads(path.read_text())
    for e in manifest['files'].values():
        p = path.parent / e['path']
        e.update(bytes=p.stat().st_size, sha256=file_sha(p))
    for name, e in manifest['audit_files'].items():
        p = path.parent / name
        e.update(bytes=p.stat().st_size, sha256=file_sha(p))
    path.write_text(json.dumps(manifest))


def test_full_source_stream_matches_exact_payload_labels_and_padding(assets):
    path, corpus, tokenizer, records = assets
    r = m.audit_origin(path, corpus, tokenizer, 'a' * 64)
    assert r['fresh_source_reencoding']['counts']['records'] == 4
    assert r['full_binary_accounting']['counts']['padding_packs'] == 7
    assert r['fresh_source_reencoding']['source_target_windows'] == 1


def test_rebound_valid_payload_passes_accounting_but_source_check_rejects(assets):
    path, corpus, tokenizer, records = assets
    dataset = PackedDataset(path)
    at = int(np.flatnonzero(dataset.targets[0] != -100)[0])
    old = int(dataset.tokens[0, at])
    replacement = tokenizer.vocab['Q']
    assert old != replacement
    for name, dtype in [('tokens.u32', '<u4'), ('targets.i32', '<i4')]:
        array = np.memmap(path.parent / name, dtype=dtype, mode='r+')
        array[at] = replacement
        array.flush()
        del array
    rebind(path)
    assert m.accounting_audit(path)['counts']['records'] == 4
    with pytest.raises(ValueError, match='input payload differs'):
        m.audit_origin(path, corpus, tokenizer, 'a' * 64)


def test_rebound_mapping_and_own_sqlite_are_not_original_source_identity(assets):
    path, corpus, tokenizer, records = assets
    mapping = path.parent / 'pack_records.jsonl'
    rows = [json.loads(line) for line in mapping.read_text().splitlines()]
    old = rows[0]['sample_ids'][0]
    new = 'f' * 64
    rows[0]['sample_ids'][0] = new
    mapping.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with sqlite3.connect(path.parent / 'sample_ids.sqlite') as db:
        db.execute('UPDATE ids SET id=? WHERE id=?', (new, old))
    rebind(path)
    assert m.accounting_audit(path)['counts']['records'] == 4
    with pytest.raises(ValueError, match='identity/order'):
        m.audit_origin(path, corpus, tokenizer, 'a' * 64)


@pytest.mark.parametrize('kind', ['extra', 'missing', 'reorder', 'answer', 'count', 'source', 'split', 'rl'])
def test_original_record_mutations_are_refused(assets, kind):
    path, _, tokenizer, records = assets
    changed = copy.deepcopy(records)
    if kind == 'extra': changed.append(changed[0])
    if kind == 'missing': changed.pop()
    if kind == 'reorder': changed[0], changed[1] = changed[1], changed[0]
    if kind == 'answer': changed[0]['messages'][1]['content'] = 'Q0'
    if kind == 'count': changed[0]['metadata']['assistant_target_tokens'] -= 1
    if kind == 'source': changed[0]['metadata']['source_id'] = 'other'
    if kind == 'split': changed[0]['split'] = 'test'
    if kind == 'rl': changed[0]['metadata']['use'] = 'rl_math'
    with pytest.raises(ValueError):
        m.exact_origin(PackedDataset(path), changed, tokenizer)


def test_wrong_tokenizer_or_curated_manifest_binding_refused(assets):
    path, corpus, tokenizer, _ = assets
    with pytest.raises(ValueError, match='tokenizer mismatch'):
        m.audit_origin(path, corpus, tokenizer, 'b' * 64)
    p = corpus / 'curation_status.json'
    p.write_text(p.read_text() + '\n')
    with pytest.raises(ValueError, match='curated source manifest'):
        m.audit_origin(path, corpus, tokenizer, 'a' * 64)


def test_rebound_source_window_assignment_requires_source_order(assets):
    path, _, tokenizer, records = assets
    windows = path.parent / 'assistant_target_mix_windows.jsonl'
    row = json.loads(windows.read_text())
    row['source_targets']['source0'] -= 1
    row['source_targets']['source1'] += 1
    windows.write_text(json.dumps(row) + '\n')
    rebind(path)
    with pytest.raises(ValueError, match='ordered target window'):
        m.exact_origin(PackedDataset(path), records, tokenizer)


def test_reader_page_release_preserves_all_bytes_and_has_no_cache_eviction(assets, monkeypatch):
    path, corpus, tokenizer, records = assets
    before = {p.name: file_sha(p) for p in path.parent.iterdir()}
    calls = []
    original = m.release_read_pages

    def release(dataset):
        calls.append(len(dataset))
        original(dataset)

    monkeypatch.setattr(m, 'release_read_pages', release)
    m.exact_origin(PackedDataset(path), records, tokenizer)
    assert calls == [8]
    m.accounting_audit(path, release_mmap_pages=True)
    assert {p.name: file_sha(p) for p in path.parent.iterdir()} == before

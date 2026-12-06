from collections import Counter, defaultdict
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
from yuformer_sft.offline_dataset import build_packs
from yuformer_sft.packing import encode_chat
from profile_curated_supervision import DIMENSIONS, record_metrics

spec = importlib.util.spec_from_file_location('encoding_index', ROOT / 'tools/index_sft_candidate_encodings.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.fixture
def assets(tmp_path):
    corpus, baselines = tmp_path / 'corpus', tmp_path / 'baselines'
    tokenizer = FixtureTokenizer()
    outputs, by_stage, groups = {}, {}, defaultdict(Counter)
    for stage in ('8k', '32k'):
        rows = []
        for i in range(4):
            record = {'schema_version': 'yuformer-posttrain-v2', 'sample_id': hashlib.sha256((stage + str(i)).encode()).hexdigest(),
                'split': 'train', 'messages': [{'role': 'user', 'content': 'Q' + str(i)}, {'role': 'assistant', 'content': '答案' + str(i) if i == 0 else 'A' + str(i)}],
                'metadata': {'source_id': 'source' + str(i % 2), 'selected_curriculum': stage,
                    'use': 'sft', 'task': 'math', 'language': 'zh' if i == 0 else 'en_or_other',
                    'quality': {'decision': 'candidate'}, 'curation': {'shuffle_key': f'{i + (10 if stage == "32k" else 0):064x}',
                        'source_record_sha256': hashlib.sha256((stage + 'raw' + str(i)).encode()).hexdigest(), 'license_cohort': 'MIT'}}}
            encoded = encode_chat(record['messages'], tokenizer)
            record['metadata'].update(token_count=len(encoded.input_ids), assistant_target_tokens=sum(t != -100 for t in encoded.labels[1:]))
            rows.append(record)
            key, metrics = record_metrics(record, f"sft/{stage}/train/{record['metadata']['source_id']}/part.jsonl")
            groups[key].update(metrics)
        by_stage[stage] = rows
        for source in ('source0', 'source1'):
            rel = f'sft/{stage}/train/{source}/part-00000.jsonl'
            path = corpus / rel
            path.parent.mkdir(parents=True)
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows if r['metadata']['source_id'] == source))
            outputs[rel] = {'rows': 2, 'bytes': path.stat().st_size, 'sha256': m.sha(path)}
    source_path = corpus / 'curation_status.json'
    source_path.write_text(json.dumps({'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE', 'outputs': outputs, 'tokenizer_sha256': 'a' * 64}))
    proof = {'stages': {}}
    for stage, rows in by_stage.items():
        out = baselines / (stage + '_train')
        build_packs(rows, out, tokenizer=tokenizer, tokenizer_sha256='a' * 64,
            input_identity={'curation_status_sha256': m.sha(source_path), 'stage': stage, 'split': 'train'},
            seq_len={'8k': 8192, '32k': 32768}[stage], alignment_packs=8)
        proof['stages'][stage + '_train'] = {'manifest_sha256': m.sha(out / 'manifest.json')}
    profile = {'tokenizer_sha256': 'a' * 64, 'groups': [{**dict(zip(DIMENSIONS, key)), **dict(counts)} for key, counts in groups.items()]}
    return corpus, baselines, tmp_path / 'index', proof, profile


def refresh_manifest(assets, stage):
    directory = assets[1] / (stage + '_train')
    path = directory / 'manifest.json'
    manifest = json.loads(path.read_text())
    for name in ('boundaries', 'offsets'):
        entry = manifest['files'][name]
        asset = directory / entry['path']
        entry.update(bytes=asset.stat().st_size, sha256=m.sha(asset))
    entry = manifest['audit_files']['pack_records.jsonl']
    asset = directory / 'pack_records.jsonl'
    entry.update(bytes=asset.stat().st_size, sha256=m.sha(asset))
    path.write_text(json.dumps(manifest))
    assets[3]['stages'][stage + '_train']['manifest_sha256'] = m.sha(path)


def test_index_exact_train_metadata_and_source_spans_without_token_arrays(assets, monkeypatch):
    original = m.np.memmap

    def guarded(path, *a, **kw):
        assert Path(path).name not in ('tokens.u32', 'targets.i32')
        return original(path, *a, **kw)

    monkeypatch.setattr(m.np, 'memmap', guarded)
    result = m.build_index(*assets)
    assert result['counts']['rows'] == 8 and not result['token_arrays_reencoded_or_loaded']
    with sqlite3.connect(assets[2] / 'candidate_encodings.sqlite') as db:
        assert db.execute('SELECT count(*) FROM candidates').fetchone()[0] == 8
        assert db.execute('SELECT sum(assistant_targets) FROM candidates').fetchone()[0] == result['counts']['assistant_targets']
        assert db.execute('SELECT count(*) FROM candidates WHERE span_end-span_start != serialized_tokens').fetchone()[0] == 0


def test_existing_output_refused(assets):
    assets[2].mkdir()
    with pytest.raises(ValueError, match='immutable'):
        m.build_index(*assets)


def test_modified_original_cohort_refused(assets):
    path = next(assets[0].glob('sft/8k/train/*/*.jsonl'))
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='identity changed'):
        m.build_index(*assets)


def test_mapping_file_hash_refused(assets):
    path = assets[1] / '8k_train/pack_records.jsonl'
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='differs from audited'):
        m.build_index(*assets)


def test_rebound_mapping_ids_are_compared_to_original_stream(assets):
    path = assets[1] / '8k_train/pack_records.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]['sample_ids'][0] = 'f' * 64
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    refresh_manifest(assets, '8k')
    with pytest.raises(ValueError, match='identity/order'):
        m.build_index(*assets)


def test_rebound_span_lengths_are_compared_to_original_metadata(assets):
    path = assets[1] / '8k_train/boundaries.u32'
    values = np.fromfile(path, dtype='<u4')
    values[1] += 1
    values.tofile(path)
    refresh_manifest(assets, '8k')
    with pytest.raises(ValueError, match='lengths differ'):
        m.build_index(*assets)


def test_profile_counts_must_reconcile(assets):
    assets[4]['groups'][0]['assistant_target_tokens'] += 1
    with pytest.raises(ValueError, match='reconcile'):
        m.build_index(*assets)


def test_duplicate_profile_groups_refused(assets):
    assets[4]['groups'].append(dict(assets[4]['groups'][0]))
    with pytest.raises(ValueError, match='duplicate profile'):
        m.build_index(*assets)


@pytest.mark.parametrize('field,value', [('tokenizer_sha256', 'b' * 64), ('split', 'test'), ('stored_width', 7), ('seq_len', 16)])
def test_rebound_bad_identity_geometry_refused(assets, field, value):
    path = assets[1] / '8k_train/manifest.json'
    d = json.loads(path.read_text())
    d[field] = value
    path.write_text(json.dumps(d))
    assets[3]['stages']['8k_train']['manifest_sha256'] = m.sha(path)
    with pytest.raises(ValueError, match='identity mismatch'):
        m.build_index(*assets)


def test_source_pin_drift_cannot_write_terminal_marker(assets):
    with pytest.raises(ValueError, match='changed before completion'):
        m.build_index(*assets, extra_pins={str(assets[0] / 'curation_status.json'): 'wrong'})
    assert not (assets[2] / 'index_status.json').exists()


def test_rss_budget_cannot_write_terminal_marker(assets):
    with pytest.raises(MemoryError, match='RSS budget'):
        m.build_index(*assets, rss_limit=0)
    assert not (assets[2] / 'index_status.json').exists()


def test_rebound_extra_mapping_line_refused(assets):
    path = assets[1] / '8k_train/pack_records.jsonl'
    with path.open('a') as handle:
        handle.write(json.dumps({'pack': 8, 'sample_ids': [], 'padding_only': True}) + '\n')
    refresh_manifest(assets, '8k')
    with pytest.raises(ValueError, match='extra mapping'):
        m.build_index(*assets)

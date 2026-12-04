import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('near_review', ROOT/'tools/review_posttrain_near_duplicates.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def identity(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def test_unicode_normalization_keeps_numeric_operators_and_case():
    assert module.normalize('题目 Ａ １ + ２') == '题目A1+2'
    assert module.normalize('A+1') != module.normalize('a+1')
    assert module.normalize('A+1') != module.normalize('A-1')
    assert module.normalize('A+1') != module.normalize('A+2')
    with pytest.raises(ValueError, match='empty'):
        module.jaccard(set(), set())


def test_minhash_matches_independent_python_bigint_reference(tmp_path):
    c = module.Config()
    index = module.NearIndex(tmp_path/'index.sqlite', c)
    grams = module.shingles(module.normalize('中文与English mathematical operators + - 123.'), c.shingle_size)
    hashes = [int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8,
        person=b'yf-near-shingle').digest(), 'little') % module.PRIME for g in grams]
    expected = [min((int(a)*h+int(b)) % module.PRIME for h in hashes) for a, b in zip(index.a, index.b)]
    np.testing.assert_array_equal(index.signature(grams), expected)
    np.testing.assert_array_equal(index.signature(grams), index.signature(set(reversed(sorted(grams)))))
    index.close()


def test_different_numeric_task_is_review_only_and_cross_split_and_branch_marked(tmp_path):
    index = module.NearIndex(tmp_path/'index.sqlite', module.Config(cache_bytes=100))
    common = 'A train carries passengers through several cities at constant speed. ' * 8
    first = common+'Its speed is 123 kilometers per hour; calculate its elapsed time for a fixed route.'
    second = common+'Its speed is 124 kilometers per hour; calculate its elapsed time for a fixed route.'
    assert index.add(identity(1), first, 'train', 'sft') == ([], None)
    edges, reason = index.add(identity(2), second, 'test', 'rl')
    assert reason is None and len(edges) == 1 and edges[0]['jaccard'] >= .85
    assert edges[0]['cross_split'] and edges[0]['cross_branch']
    assert edges[0]['decision'] == 'REVIEW_LEXICAL_SIMILARITY_NOT_SEMANTIC_EQUIVALENCE'
    assert index.cache_bytes <= 100
    assert index.db.execute('SELECT count(*) FROM nodes').fetchone()[0] == 2
    index.close()


def test_unicode_compatibility_can_conflate_math_notation_and_still_only_requests_review(tmp_path):
    index = module.NearIndex(tmp_path/'index.sqlite', module.Config())
    first = 'Compute x² for the specified value and explain the notation.'
    second = 'Compute x2 for the specified value and explain the notation.'
    assert first != second and module.normalize(first) == module.normalize(second)
    index.add(identity(1), first, 'train', 'sft')
    edges, reason = index.add(identity(2), second, 'test', 'sft')
    assert reason is None and edges[0]['jaccard'] == 1
    assert edges[0]['decision'] == 'REVIEW_LEXICAL_SIMILARITY_NOT_SEMANTIC_EQUIVALENCE'
    assert index.db.execute('SELECT count(*) FROM nodes').fetchone()[0] == 2
    index.close()


def test_hash_collision_cannot_create_edge_without_full_jaccard_verification(tmp_path, monkeypatch):
    index = module.NearIndex(tmp_path/'index.sqlite', module.Config())
    monkeypatch.setattr(index, 'signature', lambda grams: np.zeros(32, dtype='<u4'))
    index.add(identity(1), 'apples bananas cherries dates', 'train', 'sft')
    edges, reason = index.add(identity(2), '量子力学中的波函数表示测量概率分布', 'train', 'sft')
    assert not edges and reason is None and index.counts['candidate_pairs_checked'] == 1
    index.close()


def test_hot_bucket_includes_prior_members_and_long_short_bodies_are_unresolved(tmp_path):
    index = module.NearIndex(tmp_path/'index.sqlite', module.Config(max_bucket=1, max_body_bytes=100))
    for i in range(3):
        index.add(identity(i), 'An identical repeated task prompt for budget checking.', 'train', 'sft')
    unresolved = list(index.unresolved_members())
    assert {i for i, reason in unresolved if reason == 'HOT_BUCKET_MEMBER_REVIEW'} == {identity(i) for i in range(3)}
    assert index.add(identity('long'), '中'*101, 'train', 'sft')[1] == 'BODY_BYTE_BUDGET_REVIEW'
    assert index.add(identity('short'), '短', 'test', 'rl')[1] == 'TOO_SHORT_FOR_SHINGLES_REVIEW'
    with pytest.raises(sqlite3.IntegrityError):
        index.add(identity(0), 'another task with duplicate ID', 'train', 'sft')
    index.close()


def test_total_candidate_budget_is_unresolved_and_does_not_silently_drop_records(tmp_path, monkeypatch):
    index = module.NearIndex(tmp_path/'index.sqlite', module.Config(permutations=4, bands=4, max_candidates=1))
    signatures = iter([[0, 1, 2, 3], [4, 5, 6, 7], [0, 5, 99, 99]])
    monkeypatch.setattr(index, 'signature', lambda grams: np.asarray(next(signatures), dtype='<u4'))
    for i in range(2):
        index.add(identity(i), 'Original task number '+str(i), 'train', 'sft')
    edges, reason = index.add(identity(2), 'Third task hits two different bands.', 'test', 'rl')
    assert reason == 'CANDIDATE_BUDGET_REVIEW' and not edges
    assert index.db.execute('SELECT count(*) FROM nodes').fetchone()[0] == 3
    assert (identity(2), reason) in list(index.unresolved_members())
    index.close()


def test_record_budget_cannot_round_up_or_admit_an_extra_record(tmp_path):
    index = module.NearIndex(tmp_path/'index.sqlite', module.Config(max_records=1))
    index.add(identity(0), 'First valid task body.', 'train', 'sft')
    with pytest.raises(MemoryError, match='record budget'):
        index.add(identity(1), 'Second valid task body.', 'train', 'sft')
    assert index.db.execute('SELECT count(*) FROM nodes').fetchone()[0] == 1
    index.close()


@pytest.mark.parametrize('values', [{'bands': 7}, {'threshold': float('nan')}, {'max_bucket': True},
    {'max_records': 2000001}, {'cache_bytes': 1 << 30}, {'permutations': 512}])
def test_unbounded_or_invalid_geometry_is_rejected(values):
    with pytest.raises(ValueError):
        module.Config(**values)


def fixture(tmp_path):
    corpus = tmp_path/'corpus'
    corpus.mkdir()
    prompt = 'A train travels between cities at a constant speed under the stated conditions. '*5
    records = [{'schema_version': 'yuformer-posttrain-v2', 'sample_id': identity(i), 'split': split,
        'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': 'Result.'}],
        'metadata': {'use': 'sft_general', 'source_id': 'fixture', 'task': 'reasoning',
            'upstream_metadata': {}, 'quality': {'decision': 'candidate'}}} for i, split in enumerate(['train', 'test'])]
    path = corpus/'records.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in records))
    parent = {'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE', 'outputs': {
        path.name: {'rows': 2, 'bytes': path.stat().st_size, 'sha256': module.sha(path)}}}
    (corpus/'curation_status.json').write_text(json.dumps(parent))
    config = tmp_path/'config.json'
    config.write_text(json.dumps(asdict(module.Config())))
    return argparse.Namespace(corpus=corpus, config=config, out=tmp_path/'review', scratch=tmp_path/'scratch')


def test_actual_full_file_scan_emits_only_review_graph_and_hashes(tmp_path):
    args = fixture(tmp_path)
    module.main(args)
    state = json.loads((args.out/'near_review_status.json').read_text())
    assert state['status'] == 'LEXICAL_REVIEW_GRAPH_COMPUTED_NOT_TRAINING_RELEASE'
    assert state['counts']['records'] == 2 and state['counts']['cross_split_edges'] == 1
    assert state['scratch_index_sha256'] == module.sha(args.scratch/'lexical_index.sqlite')
    assert state['outputs']['near_edges.review-only.jsonl']['sha256'] == module.sha(args.out/'near_edges.review-only.jsonl')
    with pytest.raises(ValueError, match='immutable'):
        module.main(args)


def test_changed_corpus_never_gets_completed_graph_marker(tmp_path):
    args = fixture(tmp_path)
    with (args.corpus/'records.jsonl').open('a') as handle:
        handle.write((args.corpus/'records.jsonl').read_text().splitlines()[0]+'\n')
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        module.main(args)
    state = json.loads((args.out/'near_review_status.json').read_text())
    assert state['status'] == 'FAIL_LEXICAL_NEAR_REVIEW_NO_RELEASE'

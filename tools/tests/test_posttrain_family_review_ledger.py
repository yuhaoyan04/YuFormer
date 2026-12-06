import copy
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('posttrain_family_review_tests', ROOT/'tools/build_posttrain_family_review_ledger.py')
m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def write(path, value):path.write_text(json.dumps(value, sort_keys=True))


def artifact(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, sort_keys=True)+'\n' for row in rows))
    return {'file': path.name, 'rows': len(rows), 'bytes': path.stat().st_size, 'sha256': m.io.sha(path)}


def overlay(n=1):
    return {'sample_id': f'{n:064x}', 'source_id': 'open_science_reasoning_2', 'split': 'train',
        'original_decision': 'candidate', 'file': 'sft.train.candidate.jsonl', 'decision': m.REVIEW,
        'overlap': {'status': 'REVIEW_CANONICAL_FULL_BENCHMARK_OVERLAP', 'references': ['a'*64]}}


def member(n=3):
    return {'sample_id': f'{n:064x}', 'component_id': 'b'*64, 'cohort': 'sft/8k/train/source',
        'branch': 'sft', 'stage': '8k', 'split': 'train', 'source': 'source',
        'reasons': ['LEXICAL_COMPONENT_REVIEW'], 'decision': m.REVIEW}


def selected(n, family):
    return {'sample_id': f'{n:064x}', 'schema_version': 'yuformer-posttrain-v2', 'split': 'train',
        'metadata': {'source_id': 'source', 'selected_curriculum': '8k', 'use': 'sft',
            'quality': {'decision': 'candidate'}, 'curation': {'canonical_question_sha256': family}}}


def fixture(tmp_path):
    directories = [tmp_path/name for name in ('science', 'canonical', 'benchmark', 'curated', 'components')]
    science, canonical, benchmark, curated, components = directories
    for path in directories:path.mkdir()
    science_marker = science/'preparation_status.json'
    write(science_marker, {'status': 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE', 'phase': 'complete',
        'database': {'writer_closed': True, 'sha256': 'e'*64}, 'expected_parquet_rows': 3,
        'full_output_schema_audited_rows': 2, 'tokenizer_sha256': 'f'*64})
    raw, path = m.paths.new_index(tmp_path/'raw-index')
    raw.executemany('INSERT INTO raw VALUES(?,?,?,?,?,?,?)', [(n, f'{n+1:064x}', 'a'*64, 'b'*64, 1,
        '1'*64 if n != 1 else '2'*64, 'INDEXED_REFERENCE_NOT_CORRECTNESS') for n in range(3)])
    raw.execute('CREATE TABLE canonical_holds(family TEXT,reason TEXT)')
    raw.execute('INSERT INTO canonical_holds VALUES(?,?)', ('1'*64, 'CANONICAL_REFERENCE_DISAGREEMENT_REVIEW'))
    raw.commit();raw.close()
    canonical_marker = canonical/'reference_index_status.json'
    write(canonical_marker, {'status': m.paths.STATUS, 'counts': {'raw_rows': 3},
        'source_database_sha256': 'e'*64, 'source_and_input_pins': {str(science_marker): m.io.sha(science_marker)},
        'database': {'path': str(path), 'writer_closed': True, 'bytes': path.stat().st_size, 'sha256': m.io.sha(path)}})
    write(canonical.with_suffix('.controller.json'), {'status': 'PASS_COMPLETE_CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_NOT_TRAINING_RELEASE',
        'result_sha256': m.io.sha(canonical_marker)})
    entry = artifact(benchmark/'overlaps.review-only.jsonl', [overlay()])
    benchmark_marker = benchmark/'all_reference_status.json'
    write(benchmark_marker, {'status': 'ALL_DECLARED_BENCHMARK_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE',
        'counts': {'records': 2, 'review_required': 1, 'matched_records': 1, 'budget_review_records': 0},
        'reference_counts': {source: 1 for source in m.BENCHMARK_SOURCES}, 'output': entry,
        'source_and_input_pins': {str(science_marker): m.io.sha(science_marker)}})
    write(benchmark.with_suffix('.controller.json'), {'status': 'PASS_ALL15_REFERENCE_SCIENCE_REVIEW_NOT_TRAINING_RELEASE',
        'result_sha256': m.io.sha(benchmark_marker)})
    name = 'sft/8k/train/source/part.jsonl'
    entry = artifact(curated/name, [selected(3, '2'*64), selected(4, '3'*64)])
    curated_marker = curated/'curation_status.json'
    write(curated_marker, {'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE', 'tokenizer_sha256': 'f'*64,
        'counts': {'selected_sft_train': 2}, 'outputs': {name: entry}})
    audit = tmp_path/'audit.json'
    write(audit, {'status': 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE', 'tokenizer_sha256': 'f'*64,
        'curation_status_sha256': m.io.sha(curated_marker), 'counts': {'rows': 2, 'sft.train': 2}})
    entry = artifact(components/'component_members.review-only.jsonl', [member()])
    write(components/'component_review_status.json', {'status': 'COMPONENT_REVIEW_FENCES_COMPUTED_NOT_TRAINING_RELEASE',
        'counts': {'rows_scanned': 2, 'review_member_rows': 1}, 'outputs': {entry['file']: entry},
        'source_and_input_pins': {str(curated_marker): m.io.sha(curated_marker), str(audit): m.io.sha(audit)}})
    return science, canonical, benchmark, curated, audit, components


def test_complete_parent_bound_family_union_does_not_release_unflagged_complement(tmp_path):
    args = fixture(tmp_path)
    result = m.build(*args, tmp_path/'out', tmp_path/'ledger')
    assert result['status'] == m.STATUS and result['final_data_release_issued'] is False
    assert result['counts'] == {'benchmark_overlay_rows': 1, 'benchmark_matched_rows': 1,
        'benchmark_budget_rows': 0, 'component_members': 1, 'curated_records': 2,
        'component_members_bound': 1, 'held_families': 2, 'hold_reason_rows': 3}
    db = sqlite3.connect(result['database']['path'])
    assert db.execute('SELECT 1 FROM holds WHERE family=?', ('3'*64,)).fetchone() is None
    assert db.execute('SELECT count(*) FROM evidence').fetchone()[0] == 2
    assert all(row[1] not in ('question', 'gold', 'teacher', 'record') for row in db.execute('PRAGMA table_info(holds)'))
    db.close()
    assert 'unflagged complement' in result['scope']


@pytest.mark.parametrize('damage', ['running_source', 'running_benchmark', 'missing_source_kind', 'raw_count',
    'tokenizer', 'audit_hash', 'wrong_source_pin', 'controller_running', 'controller_hash', 'index_sha', 'sidecar',
    'component_count', 'overlay_count', 'missing_member', 'duplicate_selected', 'changed_shard'])
def test_parent_or_whole_pool_integrity_failure_retains_no_release_marker(tmp_path, damage):
    args = fixture(tmp_path);science, canonical, benchmark, curated, audit, components = args
    if damage in ('running_source', 'raw_count', 'tokenizer'):
        path = science/'preparation_status.json';v = json.loads(path.read_text())
        if damage == 'running_source':v['phase'] = 'running'
        if damage == 'raw_count':v['expected_parquet_rows'] += 1
        if damage == 'tokenizer':v['tokenizer_sha256'] = '0'*64
        write(path, v)
    if damage in ('running_benchmark', 'missing_source_kind', 'wrong_source_pin', 'overlay_count'):
        path = benchmark/'all_reference_status.json';v = json.loads(path.read_text())
        if damage == 'running_benchmark':v['status'] = 'RUNNING'
        if damage == 'missing_source_kind':v['reference_counts'].pop('hle_eval')
        if damage == 'wrong_source_pin':v['source_and_input_pins'][str(science/'preparation_status.json')] = '0'*64
        if damage == 'overlay_count':v['counts']['review_required'] += 1
        write(path, v);p = benchmark.with_suffix('.controller.json');c = json.loads(p.read_text());c['result_sha256'] = m.io.sha(path);write(p, c)
    if damage == 'audit_hash':
        v = json.loads(audit.read_text());v['curation_status_sha256'] = '0'*64;write(audit, v)
    if damage in ('controller_running', 'controller_hash'):
        path = benchmark.with_suffix('.controller.json');v = json.loads(path.read_text())
        if damage == 'controller_running':v['status'] = 'RUNNING'
        else:v['result_sha256'] = '0'*64
        write(path, v)
    if damage in ('index_sha', 'sidecar'):
        path = canonical/'reference_index_status.json';v = json.loads(path.read_text())
        if damage == 'index_sha':v['database']['sha256'] = '0'*64
        else:Path(v['database']['path']+'-wal').write_bytes(b'live')
        write(path, v);c = canonical.with_suffix('.controller.json');write(c, {'status': 'PASS_COMPLETE_CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_NOT_TRAINING_RELEASE', 'result_sha256': m.io.sha(path)})
    if damage == 'component_count':
        path = components/'component_review_status.json';v = json.loads(path.read_text());v['counts']['review_member_rows'] += 1;write(path, v)
    if damage == 'missing_member':
        entry = artifact(components/'component_members.review-only.jsonl', [member(100)])
        path = components/'component_review_status.json';v = json.loads(path.read_text());v['outputs'] = {entry['file']: entry};write(path, v)
    if damage in ('duplicate_selected', 'changed_shard'):
        p = curated/'sft/8k/train/source/part.jsonl'
        entry = artifact(p, [selected(3, '2'*64), selected(3, '3'*64)])
        if damage == 'duplicate_selected':
            path = curated/'curation_status.json';v = json.loads(path.read_text());v['outputs'] = {'sft/8k/train/source/part.jsonl': entry};write(path, v)
            v = json.loads(audit.read_text());v['curation_status_sha256'] = m.io.sha(path);write(audit, v)
            p = components/'component_review_status.json';v = json.loads(p.read_text());v['source_and_input_pins'] = {str(path): m.io.sha(path), str(audit): m.io.sha(audit)};write(p, v)
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        m.build(*args, tmp_path/'out', tmp_path/'ledger')
    state = json.loads((tmp_path/'out/family_review_status.json').read_text())
    assert state['status'] == 'FAIL_FAMILY_REVIEW_LEDGER_NO_RELEASE' and state['final_data_release_issued'] is False


@pytest.mark.parametrize('damage', ['unknown_sample', 'duplicate', 'not_review', 'wrong_file'])
def test_overlay_rejects_unknown_ids_duplicates_and_invalid_metadata(tmp_path, damage):
    db, _ = m.create_index(tmp_path/'ledger');raw, _ = m.paths.new_index(tmp_path/'raw')
    raw.execute('INSERT INTO raw VALUES(0,?,?,?,?,?,?)', ('0'*63+'1', 'a'*64, 'b'*64, 1, '1'*64, 'INDEXED'))
    row = overlay();rows = [row]
    if damage == 'unknown_sample':row['sample_id'] = '9'*64
    if damage == 'duplicate':rows.append(copy.deepcopy(row))
    if damage == 'not_review':row['decision'] = 'candidate'
    if damage == 'wrong_file':row['file'] = 'sft.test.candidate.jsonl'
    with pytest.raises((ValueError, sqlite3.IntegrityError)):m.benchmark_holds(db, raw, rows, 'e'*64)
    db.close();raw.close()


def test_exact_hit_and_budget_are_both_retained_and_counted(tmp_path):
    db, _ = m.create_index(tmp_path/'ledger');raw, _ = m.paths.new_index(tmp_path/'raw')
    raw.execute('INSERT INTO raw VALUES(0,?,?,?,?,?,?)', ('0'*63+'1', 'a'*64, 'b'*64, 1, '1'*64, 'INDEXED'))
    row = overlay();row['overlap']['status'] = 'REVIEW_COMBINED_BENCHMARK_MATCH_BUDGET'
    result = m.benchmark_holds(db, raw, [row], 'e'*64)
    assert result == {'benchmark_overlay_rows': 1, 'benchmark_matched_rows': 1, 'benchmark_budget_rows': 1}
    assert db.execute('SELECT reason FROM holds').fetchone()[0] == 'DECLARED_BENCHMARK_MATCH_BUDGET_FAMILY_REVIEW'
    db.close();raw.close()


def test_changed_component_cohort_cannot_be_silently_rebound(tmp_path):
    db, _ = m.create_index(tmp_path/'ledger');row = member();row['cohort'] = 'sft/8k/test/source';row['split'] = 'test'
    m.component_roster(db, [row], 'a'*64)
    with pytest.raises(ValueError):m.consume_curated(db, [selected(3, '2'*64)], 'sft/8k/train/source')
    db.close()

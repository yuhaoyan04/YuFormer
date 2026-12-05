import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('science_addon_tests', ROOT/'sft/scripts/prepare_science_addon.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def asset():
    return dict(source_id=m.SOURCE, repo=m.REPO, revision=m.REVISION, file=m.FILE,
        license='cc-by-4.0', use='sft', actual_sha256=m.ASSET_SHA)


def raw(expected='C', answer='C'):
    return {'input': 'Which quantum physics option applies?\nA: first\nB: second\nC: third\nD: fourth',
        'output': '<think>Check the specified assumptions and each possible case.</think>Final: \\boxed{'+answer+'}',
        'expected_answer': expected}


def prepared(row, number=0):
    result = m.adapt_science(row, asset(), number)
    decision, why = m.source_quality(result)
    result['metadata']['quality'].update(decision=decision, reasons=why)
    result['metadata'].update(token_count=20, assistant_target_tokens=15, length_bucket='le8k')
    return result


def test_reasoning_final_reference_and_source_provenance_remain_separate():
    row = raw();row['output'] = '<think>A discarded possibility was \\boxed{D}.</think>Final: \\boxed{C}'
    r = prepared(row)
    assert r['messages'][1]['content'] == 'Final: \\boxed{C}'
    assert 'boxed{D}' in r['messages'][1]['reasoning_content']
    assert r['metadata']['upstream_metadata']['expected_answer'] == 'C'
    assert r['metadata']['quality']['answer_verification'] == 'NOT_LOCALLY_VERIFIED'
    assert r['metadata']['quality']['decision'] == 'candidate' and r['metadata']['task'] == 'science'
    assert r['metadata']['source_asset_sha256'] == m.ASSET_SHA
    assert row['output'].startswith('<think>')  # adapter did not rewrite raw source


@pytest.mark.parametrize('field', ['revision', 'repo', 'license', 'actual_sha256', 'file', 'use'])
def test_wrong_source_or_license_refused(field):
    a = asset();a[field] = 'unqualified'
    with pytest.raises(ValueError, match='source identity'):m.adapt_science(raw(), a, 0)


@pytest.mark.parametrize('which', ['missing_column', 'extra_column', 'input_none', 'output_none', 'expected_list', 'row_bool'])
def test_unqualified_row_geometry_is_reviewable_adapter_failure(which):
    r = raw();row = 0
    if which == 'missing_column':del r['expected_answer']
    elif which == 'extra_column':r['unexpected'] = 'retention cannot be guessed'
    elif which == 'input_none':r['input'] = None
    elif which == 'output_none':r['output'] = None
    elif which == 'expected_list':r['expected_answer'] = ['C']
    else:row = True
    with pytest.raises(ValueError):m.adapt_science(r, asset(), row)


@pytest.mark.parametrize('output', ['plain unseparated reasoning and answer', '<think>incomplete',
    '<think>one</think><think>two</think>\\boxed{C}', '<think>only reasoning</think>'])
def test_incomplete_or_ambiguous_thinking_is_not_silently_rewritten(output):
    r = raw();r['output'] = output
    with pytest.raises(ValueError):m.adapt_science(r, asset(), 0)


def test_oversize_raw_text_requires_external_review_before_tokenizing():
    r = raw();r['output'] = 'x'*(m.MAX_TEXT_BYTES+1)
    with pytest.raises(ValueError, match='external_review_no_tokenization'):
        m.adapt_science(r, asset(), 0)


@pytest.mark.parametrize('expected,final,matched', [
    ('C', r'\boxed{C}', True), ('C', r'\boxed{\text{C}}', True),
    ('3', r'\boxed{+003}', True), ('-0', r'\boxed{0}', True),
    (r'\frac{1}{2}', r'\boxed{\frac{1}{2}}', True),
    ('0.5', r'\boxed{\frac{1}{2}}', False), ('C', r'\boxed{C} or \boxed{D}', False),
    ('C', r'\boxed{C', False), ('C', 'answer C without required box', False),
    (None, r'\boxed{C}', False)])
def test_reference_agreement_has_narrow_explicit_scope(expected, final, matched):
    a = m.final_agreement(final, expected)
    assert (a['status'] == 'MATCH_UPSTREAM_REFERENCE_NOT_CORRECTNESS') is matched
    assert 'not scientific truth' in a['scope']


def test_reference_mismatch_and_missing_option_review_never_promote_drop():
    assert prepared(raw(expected='D'))['metadata']['quality']['decision'] == 'review'
    assert prepared(raw(expected='Z', answer='Z'))['metadata']['quality']['decision'] == 'review'
    r = raw();r['output'] = r['output'].replace('Check', 'Check\x00')
    assert prepared(r)['metadata']['quality']['decision'] == 'drop'


def test_exact_dialogue_duplicates_retain_all_reference_and_source_variants(tmp_path):
    db = m.create_index(tmp_path/'candidate.sqlite')
    try:
        assert m.index_record(db, prepared(raw(), 0)) is True
        assert m.index_record(db, prepared(raw(expected=' C '), 1)) is False
        q = m.reconcile(db)
        assert q['unique_records'] == 1 and q['retained_variant_rows'] == 2
        assert q['expected_conflict_prompt_groups'] == 0
        r = json.loads(db.execute('SELECT record FROM records').fetchone()[0])
        ledger = r['metadata']['source_variant_ledger']
        assert ledger['variant_rows'] == 2 and ledger['inline_preview_complete']
        assert {v['source_row'] for v in ledger['inline_variants']} == {0, 1}
        assert r['metadata']['quality']['decision'] == 'candidate'
        assert [json.loads(v[0]) for v in db.execute('SELECT expected_json FROM source_variants ORDER BY source_row')] == ['C', ' C ']
    finally:db.close()


def test_expected_disagreement_quarantines_entire_prompt_across_different_teacher_replies(tmp_path):
    db = m.create_index(tmp_path/'candidate.sqlite')
    try:
        m.index_record(db, prepared(raw(), 0));m.index_record(db, prepared(raw('D', 'D'), 1))
        q = m.reconcile(db)
        assert q['unique_records'] == q['quarantined_unique_records'] == 2
        assert q['expected_conflict_prompt_groups'] == 1
        for decision, payload in db.execute('SELECT decision,record FROM records'):
            assert decision == 'review'
            assert 'source_expected_answer_variants_require_review' in json.loads(payload)['metadata']['quality']['reasons']
    finally:db.close()


def test_bad_teacher_with_same_reference_does_not_quarantine_good_teacher(tmp_path):
    db = m.create_index(tmp_path/'candidate.sqlite')
    try:
        m.index_record(db, prepared(raw(), 0));m.index_record(db, prepared(raw('C', 'D'), 1))
        q = m.reconcile(db)
        assert q['expected_conflict_prompt_groups'] == 0
        assert sorted(v[0] for v in db.execute('SELECT decision FROM records')) == ['candidate', 'review']
    finally:db.close()


def test_inline_budget_keeps_full_variants_in_ledger(tmp_path):
    db = m.create_index(tmp_path/'candidate.sqlite')
    try:
        for i in range(33):m.index_record(db, prepared(raw(), i))
        q = m.reconcile(db)
        r = json.loads(db.execute('SELECT record FROM records').fetchone()[0])
        ledger = r['metadata']['source_variant_ledger']
        assert q['retained_variant_rows'] == ledger['variant_rows'] == 33
        assert not ledger['inline_preview_complete'] and len(ledger['inline_variants']) == 32
        assert db.execute('SELECT count(*) FROM source_variants').fetchone()[0] == 33
    finally:db.close()


@pytest.mark.parametrize('rate', [0, True, 33 << 20])
def test_publication_rate_configuration_rejected_early(rate):
    with pytest.raises(ValueError, match='publication rate'):m.PublicationLimiter(rate)


def test_publication_limiter_does_not_accumulate_unbounded_idle_credit(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(m.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(m.time, 'sleep', lambda seconds: now.__setitem__(0, now[0]+seconds))
    limiter = m.PublicationLimiter(1 << 20)
    limiter.account(1 << 20);assert now[0] == 1
    now[0] = 100
    limiter.account(1 << 20);assert now[0] == 101


@pytest.mark.parametrize('failure', ['malformed', 'overbudget'])
def test_rejected_teacher_still_fences_conflicting_reference_of_valid_sibling(tmp_path, failure):
    db = m.create_index(tmp_path/'candidate.sqlite')
    try:
        m.index_record(db, prepared(raw(), 0))
        rejected = raw('D', 'D')
        rejected['output'] = '<think>incomplete' if failure == 'malformed' else 'x'*(m.MAX_TEXT_BYTES+1)
        m.index_reference(db, rejected, 1)
        with pytest.raises(ValueError):m.adapt_science(rejected, asset(), 1)
        db.execute('INSERT INTO source_failures VALUES(?,?)', (1, failure))
        q = m.reconcile(db)
        assert q['retained_reference_rows'] == 2 and q['retained_variant_rows'] == 1
        assert q['expected_conflict_prompt_groups'] == 1 and q['quarantined_unique_records'] == 1
        assert db.execute('SELECT decision FROM records').fetchone()[0] == 'review'
    finally:db.close()


def test_unreservable_reference_is_counted_without_inventing_a_prompt(tmp_path):
    db = m.create_index(tmp_path/'candidate.sqlite')
    try:
        m.index_reference(db, {'input': None, 'expected_answer': 'C'}, 0)
        q = m.reconcile(db)
        assert q['retained_reference_rows'] == q['unreservable_reference_rows'] == 1
        assert q['unique_records'] == q['expected_conflict_prompt_groups'] == 0
    finally:db.close()


def test_raw_reference_row_cannot_be_rebound_to_another_gold(tmp_path):
    db = m.create_index(tmp_path/'candidate.sqlite')
    try:
        m.index_reference(db, raw(), 0)
        with pytest.raises(RuntimeError, match='identity mismatch'):
            m.index_reference(db, raw('D', 'D'), 0)
    finally:db.close()


def ledger_fixture(path, record):
    value = {'schema_version': 1, 'source': m.REPO, 'revision': m.REVISION, 'file': m.FILE,
        'asset_sha256': m.ASSET_SHA, 'entries': [{'source_row': record['metadata']['source_row'],
            'sample_id': record['sample_id'], 'raw_record_sha256': record['metadata']['raw_record_sha256'],
            'scope': 'record', 'decision': 'review', 'reason_codes': ['explicit_test_content_hold']}]}
    path.write_text(json.dumps(value))
    return value


def test_explicit_content_review_hold_and_exact_raw_identity(tmp_path):
    r = prepared(raw());path = tmp_path/'review.json';ledger_fixture(path, r)
    holds = m.load_review_ledger(path)
    decision, why = m.source_quality(r, holds)
    assert decision == 'review' and 'explicit_test_content_hold' in why
    assert r['metadata']['content_review_ledger']['sha256'] == m.sha(path)
    wrong = copy.deepcopy(holds);wrong[r['sample_id']]['raw_record_sha256'] = '0'*64
    with pytest.raises(RuntimeError, match='raw row identity mismatch'):
        m.source_quality(r, wrong)


@pytest.mark.parametrize('change', ['source', 'row', 'duplicate'])
def test_content_review_ledger_cannot_be_rebound_or_duplicate(tmp_path, change):
    r = prepared(raw());path = tmp_path/'review.json';value = ledger_fixture(path, r)
    if change == 'source':value['revision'] = '0'*40
    elif change == 'row':value['entries'][0]['source_row'] = 1
    else:value['entries'].append(copy.deepcopy(value['entries'][0]))
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='identity mismatch'):
        m.load_review_ledger(path)


@pytest.mark.parametrize('held_first', [True, False])
def test_identical_teacher_content_hold_survives_duplicate_order(tmp_path, held_first):
    held, unheld = prepared(raw(), 0), prepared(raw(), 1)
    path = tmp_path/'review.json';ledger_fixture(path, held)
    decision, why = m.source_quality(held, m.load_review_ledger(path))
    held['metadata']['quality'].update(decision=decision, reasons=why)
    db = m.create_index(tmp_path/'candidate.sqlite')
    try:
        for r in ((held, unheld) if held_first else (unheld, held)):m.index_record(db, r)
        q = m.reconcile(db)
        assert q['expected_conflict_prompt_groups'] == 0
        assert q['exact_dialogue_decision_conflicts'] == q['quarantined_unique_records'] == 1
        assert db.execute('SELECT decision FROM records').fetchone()[0] == 'review'
    finally:db.close()

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('selected_all15_wrapper_tests', ROOT/'tools/audit_curated_all_benchmarks.py')
m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
io = m.refs.module('selected_all15_wrapper_test_io', ROOT/'tools/review_posttrain_components.py')


def write(path, value):path.write_text(json.dumps(value, sort_keys=True))


def fixture(tmp_path, monkeypatch):
    corpus = tmp_path/'corpus';corpus.mkdir();catalog = tmp_path/'catalog';catalog.mkdir()
    marker = corpus/'curation_status.json'
    write(marker, {'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE', 'tokenizer_sha256': 'f'*64,
        'reservation_roster_status_sha256': 'e'*64})
    write(corpus.with_suffix('.controller.json'), {'status': 'PASS_FULL_FAMILY_CURATION_CANDIDATE_NOT_TRAINING_RELEASE', 'result_sha256': io.sha(marker)})
    contract = tmp_path/'contract.json'
    write(contract, {'status': 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE', 'curation_status_sha256': io.sha(marker),
        'reservation_roster_status_sha256': 'e'*64, 'tokenizer_sha256': 'f'*64, 'counts': {'rows': 3}})
    config = tmp_path/'config.json';write(config, {'benchmark_acquisitions': []})
    options = {'counts': {'records': 3, 'files': 1, 'matched_records': 0, 'budget_review_records': 0, 'review_required': 0},
        'sources': {source: 1 for source in m.EXPECTED}, 'called': False}
    def reference_index(path):return SimpleNamespace(), {}, {}, {}
    auditor = SimpleNamespace(io=io, reference_index=reference_index)
    def audit(catalog_path, corpus_path, out, scratch, *, kind, independent_audit):
        assert catalog_path == catalog and corpus_path == corpus and kind == 'curated' and independent_audit == contract
        options['called'] = True
        _, _, _, pins = auditor.reference_index(catalog)
        assert pins[str(ROOT/'tools/audit_curated_all_benchmarks.py')] == io.sha(ROOT/'tools/audit_curated_all_benchmarks.py')
        assert pins[str(corpus.with_suffix('.controller.json'))] == io.sha(corpus.with_suffix('.controller.json'))
        out.mkdir()
        return {'status': 'SCIENCE_BENCHMARK_REVIEW_COMPUTED_NOT_TRAINING_RELEASE', 'counts': options['counts'],
            'reference_counts': options['sources'], 'source_and_input_pins': pins}
    auditor.audit = audit
    original = m.refs.module
    monkeypatch.setattr(m.refs, 'module', lambda name, path: auditor if name == 'isolated_selected_all15_auditor' else original(name, path))
    monkeypatch.setattr(m.refs, 'configure', lambda a, root, path: {'benchmark_acquisitions': []})
    return config, catalog, corpus, contract, options


def test_selected_scope_parent_contract_and_extra_source_pins_are_routed(tmp_path, monkeypatch):
    config, catalog, corpus, contract, options = fixture(tmp_path, monkeypatch)
    result = m.review(config, catalog, corpus, contract, tmp_path/'out', tmp_path/'scratch', root=tmp_path)
    assert result['status'] == 'ALL_DECLARED_BENCHMARK_SELECTED_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE'
    assert options['called'] and result['counts']['records'] == 3
    assert result['final_data_release_issued'] is False and result['admission_requires_zero_review_records'] is True


@pytest.mark.parametrize('damage', ['running_owner', 'owner_sha', 'stale_contract', 'wrong_roster', 'wrong_tokenizer'])
def test_incomplete_or_unbound_parent_never_reaches_legacy_auditor(tmp_path, monkeypatch, damage):
    config, catalog, corpus, contract, options = fixture(tmp_path, monkeypatch)
    path = corpus.with_suffix('.controller.json')
    if damage in ('running_owner', 'owner_sha'):
        state = json.loads(path.read_text());state['status' if damage == 'running_owner' else 'result_sha256'] = 'RUNNING' if damage == 'running_owner' else '0'*64;write(path, state)
    else:
        state = json.loads(contract.read_text());key = {'stale_contract': 'curation_status_sha256',
            'wrong_roster': 'reservation_roster_status_sha256', 'wrong_tokenizer': 'tokenizer_sha256'}[damage];state[key] = '0'*64;write(contract, state)
    with pytest.raises(ValueError):m.review(config, catalog, corpus, contract, tmp_path/'out', tmp_path/'scratch', root=tmp_path)
    assert not options['called'] and not (tmp_path/'out').exists()


@pytest.mark.parametrize('damage', ['missing_source', 'wrong_count'])
def test_full_selected_count_and_all15_sources_required_for_outer_terminal(tmp_path, monkeypatch, damage):
    config, catalog, corpus, contract, options = fixture(tmp_path, monkeypatch)
    if damage == 'missing_source':options['sources'].pop('hle_eval')
    else:options['counts']['records'] = 2
    with pytest.raises(ValueError):m.review(config, catalog, corpus, contract, tmp_path/'out', tmp_path/'scratch', root=tmp_path)
    assert not (tmp_path/'out/all_reference_selected_status.json').exists()


def test_review_matches_are_preserved_and_never_reported_as_release(tmp_path, monkeypatch):
    config, catalog, corpus, contract, options = fixture(tmp_path, monkeypatch)
    options['counts'].update(matched_records=1, review_required=1)
    result = m.review(config, catalog, corpus, contract, tmp_path/'out', tmp_path/'scratch', root=tmp_path)
    assert result['counts']['review_required'] == 1 and result['final_data_release_issued'] is False
    assert result['admission_requires_zero_review_records'] is True


def test_selected_review_cannot_write_into_reference_catalog(tmp_path, monkeypatch):
    config, catalog, corpus, contract, options = fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError):m.review(config, catalog, corpus, contract, catalog/'out', tmp_path/'scratch', root=tmp_path)
    assert not options['called'] and not (catalog/'out').exists()


@pytest.mark.parametrize('reviews', [0, 1])
def test_strict_gate_keeps_evidence_and_only_admits_zero_review(tmp_path, monkeypatch, reviews):
    config, catalog, corpus, contract, options = fixture(tmp_path, monkeypatch)
    options['counts'].update(matched_records=reviews, review_required=reviews)
    if reviews:
        with pytest.raises(ValueError, match='block admission'):
            m.review(config, catalog, corpus, contract, tmp_path/'out', tmp_path/'scratch', root=tmp_path, require_zero=True)
        artifact = json.loads((tmp_path/'out/all_reference_selected_status.json').read_text())
        assert artifact['counts']['review_required'] == 1 and artifact['strict_zero_review_enforced'] is True
        assert artifact['final_data_release_issued'] is False
    else:
        result = m.review(config, catalog, corpus, contract, tmp_path/'out', tmp_path/'scratch', root=tmp_path, require_zero=True)
        assert result['strict_zero_review_enforced'] is True and result['counts']['review_required'] == 0

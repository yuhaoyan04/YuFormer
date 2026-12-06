import hashlib
import importlib.util
from pathlib import Path

import pytest

from yuformer_rl import verifiers


def grade(kind):
    if kind == 'stdio':
        return verifiers.grade_stdio('unused', [{'input': str(i), 'output': str(i)} for i in range(3)])
    cases = verifiers.literal_call_cases(['assert add(2,3)==5', 'assert add(3,9)==12', 'assert add(-2,9)==7'])
    return verifiers.grade_literal_calls('unused', cases)


@pytest.mark.parametrize('kind', ['stdio', 'callable'])
@pytest.mark.parametrize('status', ['INFRA_ERROR', 'RUNTIME_ERROR', 'TIMEOUT'])
def test_failure_evidence_is_bounded_and_does_not_change_reward_class(monkeypatch, kind, status):
    # An untrusted candidate can print this prefix. Classification must still
    # come from sandbox status/readiness, never the stderr text.
    stderr = 'SANDBOX_SETUP_FAILURE:spoof\n' + '界' * 3000
    result = {'status': status, 'returncode': -9, 'wall_seconds': 3.01, 'stderr': stderr, 'stdout': 'do-not-copy'}
    monkeypatch.setattr(verifiers, 'run_python', lambda *a, **kw: dict(result))
    outcome = grade(kind)
    assert outcome['reward'] is None if status == 'INFRA_ERROR' else outcome['reward'] == 0
    assert outcome['status'] == ('INFRA_ERROR' if status == 'INFRA_ERROR' else 'INCORRECT_' + status)
    evidence = outcome['sandbox_diagnostics']
    assert evidence['returncode'] == -9 and evidence['wall_seconds'] == 3.01
    assert evidence['stderr_sha256'] == hashlib.sha256(stderr.encode()).hexdigest()
    assert len(evidence['stderr_excerpt']) == 1024 and evidence['stderr_excerpt_truncated']
    assert 'stdout' not in evidence


@pytest.mark.parametrize('kind', ['stdio', 'callable'])
def test_missing_sandbox_runtime_reason_is_preserved_without_invented_fields(monkeypatch, kind):
    monkeypatch.setattr(verifiers, 'run_python', lambda *a, **kw: {'status': 'INFRA_ERROR', 'reason': 'required sandbox runtime missing: fixture'})
    result = grade(kind)
    assert result['reward'] is None
    evidence = result['sandbox_diagnostics']
    assert evidence['reason'].endswith('fixture')
    assert 'returncode' not in evidence and 'wall_seconds' not in evidence
    assert evidence['stderr_excerpt'] == '' and not evidence['stderr_excerpt_truncated']


def test_actual_calibration_record_preserves_infrastructure_trial_evidence(monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'scripts/prepare_code_rewards.py'
    spec = importlib.util.spec_from_file_location('calibration_with_failure_evidence', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(verifiers, 'run_python', lambda *a, **kw: {'status': 'INFRA_ERROR', 'returncode': 99,
        'wall_seconds': .2, 'stderr': 'SANDBOX_SETUP_FAILURE:fixture capability failure'})
    asset = {'source_id': 'mbpp_train', 'repo': 'fixture/repo', 'revision': 'a' * 40,
             'file': 'full/validation-fixture.parquet', 'actual_sha256': 'b' * 64, 'license': 'MIT'}
    row = {'text': 'Add two integers.', 'code': 'def add(a,b): return a+b',
           'test_list': ['assert add(2,3)==5', 'assert add(3,9)==12', 'assert add(-2,9)==7']}
    record, _ = module.calibrate((asset, 0, row))
    assert record['metadata']['quality']['decision'] == 'review'
    assert record['split'] == 'test'
    trials = record['metadata']['reward_contract']['calibration']['gold_trials']
    assert len(trials) == 1 and trials[0]['reward'] is None
    assert trials[0]['sandbox_diagnostics']['returncode'] == 99
    assert 'fixture capability failure' in trials[0]['sandbox_diagnostics']['stderr_excerpt']


@pytest.mark.parametrize('failed_control', [0, 2])
def test_calibration_retains_negative_control_failure_evidence(monkeypatch, failed_control):
    path = Path(__file__).resolve().parents[1] / 'scripts/prepare_code_rewards.py'
    spec = importlib.util.spec_from_file_location('calibration_negative_evidence', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(verifiers, 'run_python', lambda *a, **kw: {'status': 'INFRA_ERROR',
        'returncode': 99, 'wall_seconds': .2, 'stderr': 'SANDBOX_SETUP_FAILURE:negative fixture'})
    calls = []

    def calibrated_trial(code, cases, **kwargs):
        index = len(calls)
        calls.append(index)
        if index == 0:
            return {'status': 'ALL_DECLARED_TESTS_PASS', 'reward': 1.}
        if index - 1 == failed_control:
            return verifiers.grade_literal_calls(code, cases, **kwargs)
        return {'status': 'INCORRECT_OUTPUT', 'reward': 0.}

    monkeypatch.setattr(module, 'grade_literal_calls', calibrated_trial)
    asset = {'source_id': 'mbpp_train', 'repo': 'fixture/repo', 'revision': 'a' * 40,
             'file': 'full/validation-fixture.parquet', 'actual_sha256': 'b' * 64, 'license': 'MIT'}
    row = {'text': 'Add two integers.', 'code': 'def add(a,b): return a+b',
           'test_list': ['assert add(2,3)==5', 'assert add(3,9)==12', 'assert add(-2,9)==7']}
    record, _ = module.calibrate((asset, 0, row))
    assert record['metadata']['quality']['decision'] == 'review'
    calibration = record['metadata']['reward_contract']['calibration']
    assert calibration['gold_trials'][0]['reward'] == 1
    assert len(calibration['negative_controls']) == 3
    failed = calibration['negative_controls'][failed_control]
    assert failed['reward'] is None and failed['sandbox_diagnostics']['returncode'] == 99
    assert 'negative fixture' in failed['sandbox_diagnostics']['stderr_excerpt']

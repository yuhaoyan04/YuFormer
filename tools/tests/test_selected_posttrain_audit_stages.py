import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('selected_audit_stage_tests', ROOT/'tools/run_selected_posttrain_audit_stages.py')
m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture(tmp_path, monkeypatch, consumer='audit_selected_family_policy.py', fault='none'):
    scripts = tmp_path/'sft/scripts';scripts.mkdir(parents=True)
    (scripts/'orchestrate_posttrain_cpu_pipeline.py').write_text('# memory fixture\n')
    tools = tmp_path/'tools';tools.mkdir();(tools/'run_selected_posttrain_audit_stages.py').write_text('# bound adapter fixture\n')
    (tmp_path/'memory.json').write_text('{}');(tmp_path/'guard.json').write_text('{}')
    (tmp_path/'dependency.json').write_text(json.dumps({'status': 'READY'}))
    body = "import json,os\nfrom pathlib import Path\nassert os.environ['CUDA_VISIBLE_DEVICES']==''\nassert os.environ['OMP_NUM_THREADS']=='1'\n"
    counts = {'review_required': 0, 'matched_records': 0, 'budget_review_records': 0}
    if fault in counts:counts[fault] = 1
    body += "Path('artifact.json').write_text(json.dumps("+repr({'status': 'WRONG' if fault == 'wrong_status' else 'REVIEW_COMPUTED', 'counts': counts})+"))\n"
    if fault == 'changed_source':body += "Path('guard.json').write_text('changed')\n"
    if fault == 'changed_dependency':body += "Path('dependency.json').write_text('changed')\n"
    if fault == 'nonzero':body += 'raise SystemExit(7)\n'
    (scripts/consumer if consumer == 'audit_curated_candidates.py' else tools/consumer).write_text(body)
    stage = {'name': 'audit', 'script': consumer, 'args': ['--require-zero-review'] if consumer == 'audit_curated_all_benchmarks.py' else [],
        'artifact': 'artifact.json', 'expected': 'REVIEW_COMPUTED', 'dependencies': [{'path': 'dependency.json', 'expected': 'READY'}]}
    config = {'status_scope': 'CANDIDATES_ONLY_NO_PACK_OR_GPU_RELEASE', 'memory_policy_config': 'memory.json',
        'bound_files': ['guard.json', 'tools/run_selected_posttrain_audit_stages.py'], 'stages': [stage]}
    path = tmp_path/'config.json';path.write_text(json.dumps(config))
    monkeypatch.setattr(m.controller.memory_policy, 'headroom', lambda config: {'admitted': True})
    monkeypatch.setenv('YUFORMER_POSTTRAIN_DATA_DEPS', str(tmp_path));monkeypatch.setenv('YUFORMER_POSTTRAIN_SCRATCH', str(tmp_path/'local'))
    return argparse.Namespace(config=path, state=tmp_path/'state')


@pytest.mark.parametrize('consumer', ['audit_curated_candidates.py', 'audit_selected_family_policy.py', 'audit_curated_all_benchmarks.py'])
def test_real_cpu_allowed_roles_enforce_hidden_cuda_one_omp_and_source_pinned_terminal(tmp_path, monkeypatch, consumer):
    args = fixture(tmp_path, monkeypatch, consumer);m.run(args, root=tmp_path)
    result = json.loads((args.state/'controller_status.json').read_text())
    assert result['status'] == 'PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE'
    assert result['process_start_ticks'] > 0
    assert result['stages']['audit']['artifact_sha256'] == m.controller.sha(tmp_path/'artifact.json')


@pytest.mark.parametrize('fault', ['nonzero', 'wrong_status', 'changed_source', 'changed_dependency'])
def test_failed_child_or_changed_inputs_stop_before_stage_admission(tmp_path, monkeypatch, fault):
    args = fixture(tmp_path, monkeypatch, fault=fault)
    with pytest.raises((RuntimeError, ValueError)):m.run(args, root=tmp_path)
    result = json.loads((args.state/'controller_status.json').read_text())
    assert result['status'] == 'FAIL_CPU_CANDIDATE_CONTROLLER_NO_RELEASE'
    assert result['stages']['audit']['status'] != 'PASS_CANDIDATE_STAGE'


@pytest.mark.parametrize('counter', ['review_required', 'matched_records', 'budget_review_records'])
def test_controller_independently_rejects_nonzero_benchmark_counters_even_if_child_exits_zero(tmp_path, monkeypatch, counter):
    args = fixture(tmp_path, monkeypatch, 'audit_curated_all_benchmarks.py', counter)
    with pytest.raises(ValueError, match='unresolved'):m.run(args, root=tmp_path)
    result = json.loads((args.state/'controller_status.json').read_text())
    assert result['status'] == 'FAIL_CPU_CANDIDATE_CONTROLLER_NO_RELEASE'
    assert result['stages']['audit']['status'] != 'PASS_CANDIDATE_STAGE'


@pytest.mark.parametrize('fault', ['training_script', 'missing_strict_flag'])
def test_adapter_rejects_training_and_optional_only_review_in_formal_pipeline(tmp_path, monkeypatch, fault):
    args = fixture(tmp_path, monkeypatch, 'audit_curated_all_benchmarks.py')
    config = json.loads(args.config.read_text())
    if fault == 'training_script':config['stages'][0]['script'] = 'launch_torchtitan_sft.py'
    else:config['stages'][0]['args'] = []
    args.config.write_text(json.dumps(config))
    with pytest.raises(ValueError):m.run(args, root=tmp_path)
    assert not args.state.exists()


def test_adapter_never_changes_original_controller_or_global_subprocess_module(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('original_unmodified_candidate_stage', ROOT/'tools/run_posttrain_candidate_stages.py')
    original = importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    popen = subprocess.Popen;original_sha = m.controller.sha
    args = fixture(tmp_path, monkeypatch);m.run(args, root=tmp_path)
    assert subprocess.Popen is popen and original.subprocess.Popen is popen
    assert m.controller.sha is original_sha
    assert original.ALLOWED == {'merge_posttrain_corpus.py', 'curate_posttrain_dataset.py', 'audit_curated_candidates.py'}
    assert original.TOOLS_ALLOWED == {'review_science_cross_source.py'}


def test_complete_artifact_survives_owner_exit_but_unfinished_dead_owner_is_refused(tmp_path):
    item = {'path': 'artifact.json', 'expected': 'READY', 'owner': 'owner.json'}
    (tmp_path/'owner.json').write_text(json.dumps({'pid': 999999999, 'process_start_ticks': 1}))
    with pytest.raises(RuntimeError):m.controller.dependency(tmp_path, item)
    (tmp_path/'artifact.json').write_text(json.dumps({'status': 'READY'}))
    assert m.controller.dependency(tmp_path, item) == m.controller.sha(tmp_path/'artifact.json')


def test_original_memory_refusal_waits_before_any_child_launch(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch);calls = [];admissions = iter([False, True])
    monkeypatch.setattr(m.controller.memory_policy, 'headroom', lambda config: {'admitted': next(admissions)})
    monkeypatch.setattr(m.controller, 'time', SimpleNamespace(sleep=lambda seconds: calls.append(seconds)))
    m.run(args, root=tmp_path)
    assert calls == [60]
    result = json.loads((args.state/'controller_status.json').read_text())
    assert result['status'] == 'PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE'

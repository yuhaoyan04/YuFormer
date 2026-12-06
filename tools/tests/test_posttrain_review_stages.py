import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('posttrain_review_stage_tests', ROOT/'tools/run_posttrain_review_stages.py')
m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture(tmp_path, monkeypatch, consumer='profile_curated_supervision.py', fault='none'):
    scripts = tmp_path/'sft/scripts';scripts.mkdir(parents=True)
    (scripts/'orchestrate_posttrain_cpu_pipeline.py').write_text('# memory fixture\n')
    tools = tmp_path/'tools';tools.mkdir()
    (tools/'run_posttrain_review_stages.py').write_text('# bound adapter fixture\n')
    (tmp_path/'memory.json').write_text('{}');(tmp_path/'guard.json').write_text('{}')
    parents = ['a/controller_status.json', 'b/controller_status.json']
    for rel in parents:
        path = tmp_path/rel;path.parent.mkdir()
        path.write_text(json.dumps({'status': m.AUDIT_PARENT_STATUS, 'pid': 999999999, 'process_start_ticks': 1}))
    body = "import json,os\nfrom pathlib import Path\nassert os.environ['CUDA_VISIBLE_DEVICES']==''\nassert os.environ['OMP_NUM_THREADS']=='1'\n"
    body += "Path('artifact.json').write_text(json.dumps({'status': '"+('WRONG' if fault == 'wrong_status' else 'DIAGNOSTIC_DONE')+"'}))\n"
    if fault == 'changed_source':body += "Path('guard.json').write_text('changed')\n"
    if fault == 'changed_dependency':body += "Path('a/controller_status.json').write_text('changed')\n"
    if fault == 'nonzero':body += 'raise SystemExit(7)\n'
    (tools/consumer).write_text(body)
    stage = {'name': 'diagnostic', 'script': consumer, 'args': [], 'artifact': 'artifact.json', 'expected': 'DIAGNOSTIC_DONE',
        'dependencies': [{'path': p, 'owner': p, 'expected': m.AUDIT_PARENT_STATUS} for p in parents]}
    config = {'status_scope': 'CANDIDATES_ONLY_NO_PACK_OR_GPU_RELEASE', 'memory_policy_config': 'memory.json',
        'completed_audit_parents': parents, 'bound_files': ['guard.json', 'tools/run_posttrain_review_stages.py'], 'stages': [stage]}
    path = tmp_path/'config.json';path.write_text(json.dumps(config))
    monkeypatch.setattr(m.controller.memory_policy, 'headroom', lambda config: {'admitted': True})
    monkeypatch.setenv('YUFORMER_POSTTRAIN_DATA_DEPS', str(tmp_path));monkeypatch.setenv('YUFORMER_POSTTRAIN_SCRATCH', str(tmp_path/'local'))
    return argparse.Namespace(config=path, state=tmp_path/'state')


@pytest.mark.parametrize('consumer', sorted(m.controller.TOOLS_ALLOWED))
def test_three_readonly_roles_run_real_child_only_after_both_parents(tmp_path, monkeypatch, consumer):
    args = fixture(tmp_path, monkeypatch, consumer);m.run(args, root=tmp_path)
    result = json.loads((args.state/'controller_status.json').read_text())
    assert result['status'] == m.AUDIT_PARENT_STATUS
    assert result['process_start_ticks'] > 0
    assert len(result['stages']['diagnostic']['dependency_sha256']) == 2


@pytest.mark.parametrize('fault', ['nonzero', 'wrong_status', 'changed_source', 'changed_dependency'])
def test_failure_and_mutated_evidence_do_not_admit_stage(tmp_path, monkeypatch, fault):
    args = fixture(tmp_path, monkeypatch, fault=fault)
    with pytest.raises((RuntimeError, ValueError)):m.run(args, root=tmp_path)
    result = json.loads((args.state/'controller_status.json').read_text())
    assert result['status'] == 'FAIL_CPU_CANDIDATE_CONTROLLER_NO_RELEASE'
    assert result['stages']['diagnostic']['status'] != 'PASS_CANDIDATE_STAGE'


@pytest.mark.parametrize('fault', ['training', 'one_parent', 'same_parent', 'missing_dependency', 'wrong_expected', 'wrong_owner', 'missing_binding'])
def test_training_or_missing_independent_parent_fences_refused_before_launch(tmp_path, monkeypatch, fault):
    args = fixture(tmp_path, monkeypatch);config = json.loads(args.config.read_text());stage = config['stages'][0]
    if fault == 'training':stage['script'] = 'launch_torchtitan_sft.py'
    elif fault == 'one_parent':config['completed_audit_parents'].pop()
    elif fault == 'same_parent':config['completed_audit_parents'][1] = config['completed_audit_parents'][0]
    elif fault == 'missing_dependency':stage['dependencies'].pop()
    elif fault == 'wrong_expected':stage['dependencies'][1]['expected'] = 'WAITING_FOR_DEPENDENCIES'
    elif fault == 'wrong_owner':stage['dependencies'][1]['owner'] = 'unrelated.json'
    else:config['bound_files'].remove('tools/run_posttrain_review_stages.py')
    args.config.write_text(json.dumps(config))
    with pytest.raises(ValueError):m.run(args, root=tmp_path)
    assert not args.state.exists() and not (tmp_path/'artifact.json').exists()


def test_original_memory_guard_waits_and_second_parent_failure_never_launches(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch);calls = [];admissions = iter([False, True])
    monkeypatch.setattr(m.controller.memory_policy, 'headroom', lambda config: {'admitted': next(admissions)})
    monkeypatch.setattr(m.controller, 'time', SimpleNamespace(sleep=lambda seconds: calls.append(seconds)))
    m.run(args, root=tmp_path);assert calls == [60]
    # A completed first parent does not allow the lane to ignore the other failure.
    args.state = tmp_path/'second-state';(tmp_path/'artifact.json').unlink()
    (tmp_path/'b/controller_status.json').write_text(json.dumps({'status': 'FAIL_CPU_CANDIDATE_CONTROLLER_NO_RELEASE'}))
    with pytest.raises(RuntimeError, match='dependency failed'):m.run(args, root=tmp_path)
    assert not (tmp_path/'artifact.json').exists()


def test_adapter_keeps_original_and_other_controllers_unchanged(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('original_candidate_review_test', ROOT/'tools/run_posttrain_candidate_stages.py')
    original = importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    popen, atomic = subprocess.Popen, m.controller.atomic
    args = fixture(tmp_path, monkeypatch);m.run(args, root=tmp_path)
    assert subprocess.Popen is popen and original.subprocess.Popen is popen
    assert m.controller.atomic is atomic
    assert original.TOOLS_ALLOWED == {'review_science_cross_source.py'}

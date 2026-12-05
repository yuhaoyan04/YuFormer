import argparse
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('candidate_controller', ROOT/'tools/run_posttrain_candidate_stages.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_completed_dependency_and_dead_owner_before_completion(tmp_path):
    item = {'path': 'status.json', 'expected': 'READY', 'owner': 'owner.json'}
    assert module.dependency(tmp_path, item) is None
    (tmp_path/'owner.json').write_text(json.dumps({'pid': 999999999, 'process_start_ticks': 1}))
    with pytest.raises(RuntimeError, match='owner exited'):
        module.dependency(tmp_path, item)
    (tmp_path/'status.json').write_text(json.dumps({'status': 'READY'}))
    assert module.dependency(tmp_path, item) == module.sha(tmp_path/'status.json')


@pytest.mark.parametrize('fault', ['none', 'nonzero', 'wrong_status', 'changed_source', 'changed_dependency'])
@pytest.mark.parametrize('consumer', ['merge_posttrain_corpus.py', 'review_science_cross_source.py'])
def test_real_cpu_child_is_admitted_only_after_artifact_and_source_checks(tmp_path, monkeypatch, fault, consumer):
    scripts = tmp_path/'sft/scripts'
    scripts.mkdir(parents=True)
    (scripts/'orchestrate_posttrain_cpu_pipeline.py').write_text('# pinned memory policy fixture\n')
    (tmp_path/'memory.json').write_text('{}')
    (tmp_path/'guard.json').write_text('{}')
    (tmp_path/'dependency.json').write_text(json.dumps({'status': 'READY'}))
    (tmp_path/'tools').mkdir()
    script = (tmp_path/'tools' if consumer == 'review_science_cross_source.py' else scripts)/consumer
    body = "import json,os\nfrom pathlib import Path\nassert os.environ['CUDA_VISIBLE_DEVICES']==''\n"
    body += "Path('artifact.json').write_text(json.dumps({'status': '"+('WRONG' if fault == 'wrong_status' else 'CANDIDATE')+"'}))\n"
    if fault == 'changed_source':
        body += "Path('guard.json').write_text('changed')\n"
    if fault == 'changed_dependency':
        body += "Path('dependency.json').write_text('changed')\n"
    if fault == 'nonzero':
        body += 'raise SystemExit(7)\n'
    script.write_text(body)
    config = {'status_scope': 'CANDIDATES_ONLY_NO_PACK_OR_GPU_RELEASE', 'memory_policy_config': 'memory.json',
        'bound_files': ['guard.json'], 'stages': [{'name': 'merge', 'script': script.name, 'args': [],
            'artifact': 'artifact.json', 'expected': 'CANDIDATE',
            'dependencies': [{'path': 'dependency.json', 'expected': 'READY'}]}]}
    path = tmp_path/'config.json'
    path.write_text(json.dumps(config))
    monkeypatch.setattr(module.memory_policy, 'headroom', lambda c: {'admitted': True})
    monkeypatch.setenv('YUFORMER_POSTTRAIN_DATA_DEPS', str(tmp_path))
    monkeypatch.setenv('YUFORMER_POSTTRAIN_SCRATCH', str(tmp_path/'scratch'))
    args = argparse.Namespace(config=path, state=tmp_path/'state')
    if fault == 'none':
        module.run(args, root=tmp_path)
        result = json.loads((args.state/'controller_status.json').read_text())
        assert result['status'] == 'PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE'
        assert result['stages']['merge']['artifact_sha256'] == module.sha(tmp_path/'artifact.json')
    else:
        with pytest.raises((RuntimeError, ValueError)):
            module.run(args, root=tmp_path)
        result = json.loads((args.state/'controller_status.json').read_text())
        assert result['status'] == 'FAIL_CPU_CANDIDATE_CONTROLLER_NO_RELEASE'
        assert result['stages']['merge']['status'] != 'PASS_CANDIDATE_STAGE'

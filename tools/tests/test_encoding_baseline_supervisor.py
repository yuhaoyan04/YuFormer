"""Isolated controller failures; synthetic receipts never qualify real data."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[2] / 'sft/scripts/encode_candidate_baselines.py'


@pytest.fixture
def setup(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('encoding_supervisor', SOURCE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m.os, 'nice', lambda n: None)
    monkeypatch.setattr(m, 'proc', lambda pid: {'pid': pid, 'process_start_ticks': 42, 'rss_bytes': 100})
    monkeypatch.setenv('YUFORMER_POSTTRAIN_SCRATCH', str(tmp_path))
    monkeypatch.setattr(m.subprocess, 'check_output', lambda *a, **kw: 'overlayfs\n')

    def write(rel, value):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value) if isinstance(value, dict) else value)
        return p

    write('sft/scripts/orchestrate_posttrain_cpu_pipeline.py', 'def headroom(c): return {"admitted": True}\n')
    for name in ['__init__', 'data_contract', 'packing', 'offline_dataset', 'curated_reader']:
        write('sft/src/yuformer_sft/' + name + '.py', '# synthetic fixture\n')
    write('sft/scripts/materialize_curated_packs.py', '# synthetic fixture\n')
    write('corpus/curation_status.json', {'outputs': {'sft/32k/train/a/x.jsonl': {'rows': 2}}})
    profile = write('profile.json', {'assistant_targets': {'sft/32k/train/a': 3_000_000_000}})
    write('checks.json', {'status': 'ACTUAL_COMPLETE_V5_BYTE_SUBSET_CONTRACT_PROFILE_AND_ZERO_LEXICAL_CHECKS_NOT_RECIPE_PACK_GPU_RELEASE',
                         'curation_status_sha256': m.sha(tmp_path / 'corpus/curation_status.json'),
                         'evidence': {'profile': {'path': 'profile.json', 'sha256': m.sha(profile)}}})
    deps = [*tmp_path.glob('sft/src/yuformer_sft/*.py'), tmp_path / 'sft/scripts/materialize_curated_packs.py']
    write('qualification.json', {'passed': 308, 'returncode': 0, 'source_pins': {str(p.relative_to(tmp_path)): m.sha(p) for p in deps}})
    write('tokenizer.json', {})
    write('memory.json', {})
    config = write('config.json', {'corpus': 'corpus', 'profile': 'profile.json', 'complete_checks': 'checks.json',
                                  'core_qualification': 'qualification.json', 'tokenizer': 'tokenizer.json',
                                  'memory_config': 'memory.json', 'output_name': 'encoded',
                                  'maximum_worker_rss_bytes': 1000, 'tasks': [['32k', 'train']]})
    args = SimpleNamespace(config=config, state=tmp_path / 'state')
    context = SimpleNamespace(m=m, args=args, write=write, children=[], mode='ok')

    class Child:
        pid = 12345

        def __init__(self, command, **kw):
            self.returncode = 0 if context.mode != 'exit7' else 7
            self.stopped = False
            context.children.append(self)
            out = Path(command[-1])
            manifest = {'status': 'PACKED_CANDIDATE_NOT_TRAINING_RELEASE',
                        'counts': {'records': 2, 'assistant_targets': 3_000_000_000, 'overlength_records': 0},
                        'input_identity': {'curation_status_sha256': m.sha(tmp_path / 'corpus/curation_status.json')}}
            if context.mode == 'bad_targets':
                manifest['counts']['assistant_targets'] -= 1
            if context.mode == 'overlength':
                manifest['counts']['overlength_records'] = 1
            write(str((out / 'manifest.json').relative_to(tmp_path)), manifest)
            if context.mode == 'drift':
                write('sft/src/yuformer_sft/packing.py', '# changed after worker launch\n')

        def poll(self):
            if context.mode in ('drift', 'rss') and not self.stopped:
                return None
            return self.returncode

        def terminate(self):
            self.stopped = True
            self.returncode = -15

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(m.subprocess, 'Popen', Child)
    return context


def test_actual_complete_controller_path_preserves_64_bit_targets(setup):
    setup.m.main(setup.args)
    state = json.loads((setup.args.state / 'controller_status.json').read_text())
    assert state['status'] == 'PASS_FULL_SFT_REENCODING_NATURAL_BASELINES_NOT_RECIPE_OR_TRAINING_RELEASE'
    assert state['stages']['32k_train']['counts']['assistant_targets'] == 3_000_000_000
    assert state['stages']['32k_train']['returncode'] == 0


@pytest.mark.parametrize('mode', ['bad_targets', 'overlength', 'exit7', 'drift', 'rss'])
def test_worker_failure_never_releases_or_leaves_owned_child(setup, monkeypatch, mode):
    setup.mode = mode
    if mode == 'rss':
        monkeypatch.setattr(setup.m, 'proc', lambda pid: {'pid': pid, 'process_start_ticks': 42, 'rss_bytes': 1001})
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        setup.m.main(setup.args)
    state = json.loads((setup.args.state / 'controller_status.json').read_text())
    assert state['status'] == 'FAIL_FULL_REENCODING_NO_RELEASE'
    assert setup.children and setup.children[0].poll() is not None


def test_qualified_source_change_refused_before_child(setup):
    setup.write('sft/src/yuformer_sft/packing.py', '# unqualified source\n')
    with pytest.raises(AssertionError):
        setup.m.main(setup.args)
    assert setup.children == []


def test_input_receipt_rebinding_refused_before_child(setup):
    setup.write('profile.json', {'assistant_targets': {}})
    with pytest.raises(AssertionError):
        setup.m.main(setup.args)
    assert setup.children == []


def test_existing_attempt_is_not_overwritten(setup):
    setup.args.state.mkdir()
    sentinel = setup.args.state / 'original'
    sentinel.write_text('preserve')
    with pytest.raises(AssertionError):
        setup.m.main(setup.args)
    assert sentinel.read_text() == 'preserve'
    assert setup.children == []

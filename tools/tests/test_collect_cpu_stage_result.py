import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('stage_result', Path(__file__).resolve().parents[1] / 'collect_cpu_stage_result.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.fixture
def assets(tmp_path):
    source = tmp_path / 'src'
    source.mkdir()
    (source / 'impl.py').write_text('# explicit source fixture\n')
    output = tmp_path / 'benchmark.json'
    output.mkdir()  # CLI --out is a directory despite its suffix.
    result = {'status': 'MEASURED_CPU_ONLY', 'source_pins': {'impl.py': m.sha(source / 'impl.py')}}
    (output / 'benchmark_status.json').write_text(json.dumps(result))
    return output, source


def collect(assets, **changes):
    output, source = assets
    options = dict(expected_status='MEASURED_CPU_ONLY', exit_code=0, source_root=source)
    options.update(changes)
    return m.collect_result(output, 'benchmark_status.json', **options)


def test_directory_suffix_does_not_define_artifact_kind_or_status(assets):
    result, digest = collect(assets)
    assert result['status'] == 'MEASURED_CPU_ONLY'
    assert digest == m.sha(assets[0] / 'benchmark_status.json')


@pytest.mark.parametrize('code', [1, -9, None, True])
def test_nonzero_unknown_or_boolean_exit_code_is_refused(assets, code):
    with pytest.raises(ValueError):
        collect(assets, exit_code=code)


def test_measurement_is_not_automatically_pass(assets):
    with pytest.raises(ValueError, match='terminal status'):
        collect(assets, expected_status='PASS')


def test_directory_as_result_is_refused(assets):
    (assets[0] / 'nested').mkdir()
    with pytest.raises(ValueError, match='regular JSON'):
        m.collect_result(assets[0], 'nested', expected_status='MEASURED_CPU_ONLY', exit_code=0, source_root=assets[1])


@pytest.mark.parametrize('name', ['../outside.json', '.', '..', '', 'nested/file.json'])
def test_escaping_or_indirect_filename_is_refused(assets, name):
    with pytest.raises(ValueError):
        m.collect_result(assets[0], name, expected_status='MEASURED_CPU_ONLY', exit_code=0, source_root=assets[1])


def test_rebound_or_missing_source_pin_is_refused(assets):
    (assets[1] / 'impl.py').write_text('# changed\n')
    with pytest.raises(ValueError, match='source identity'):
        collect(assets)


def test_symlink_result_is_refused(assets):
    path = assets[0] / 'benchmark_status.json'
    original = path.read_bytes()
    path.unlink()
    target = assets[0].parent / 'elsewhere.json'
    target.write_bytes(original)
    path.symlink_to(target)
    with pytest.raises(ValueError, match='regular JSON'):
        collect(assets)


def test_oversized_result_is_refused(assets):
    (assets[0] / 'benchmark_status.json').write_bytes(b' ' * ((4 << 20) + 1))
    with pytest.raises(ValueError, match='4MiB'):
        collect(assets)

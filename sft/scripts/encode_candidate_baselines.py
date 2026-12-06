#!/usr/bin/env python3
"""Supervise full SFT reencoding of immutable natural-stage candidates, on CPU."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def proc(pid):
    fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'process_start_ticks': int(fields[19]),
            'rss_bytes': int(fields[21]) * os.sysconf('SC_PAGE_SIZE'),
            'user_ticks': int(fields[11]), 'system_ticks': int(fields[12])}


def main(args):
    os.chdir(ROOT)
    os.nice(max(0, 15 - os.getpriority(os.PRIO_PROCESS, 0)))
    spec = importlib.util.spec_from_file_location('original_cpu_guard', ROOT / 'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    config = read(args.config)
    corpus = ROOT / config['corpus']
    profile = read(ROOT / config['profile'])
    complete = read(ROOT / config['complete_checks'])
    assert complete['status'] == 'ACTUAL_COMPLETE_V5_BYTE_SUBSET_CONTRACT_PROFILE_AND_ZERO_LEXICAL_CHECKS_NOT_RECIPE_PACK_GPU_RELEASE'
    assert complete['curation_status_sha256'] == sha(corpus / 'curation_status.json')
    for entry in complete['evidence'].values():
        assert sha(ROOT / entry['path']) == entry['sha256'], entry['path']
    output = Path(os.environ['YUFORMER_POSTTRAIN_SCRATCH']).resolve() / config['output_name']
    assert not output.exists() and not args.state.exists(), 'immutable attempt already exists'
    mount = subprocess.check_output(['stat', '-f', '-c', '%T', str(output.parent)], text=True).strip()
    assert mount not in ('nfs', 'nfs4', 'cifs', 'smb2'), 'SQLite scratch must be local'
    usage = os.statvfs(output.parent)
    assert usage.f_bavail * usage.f_frsize >= 100 << 30, 'insufficient scratch space'
    modules = [ROOT / 'sft/src/yuformer_sft' / (name + '.py') for name in
               ['__init__', 'data_contract', 'packing', 'offline_dataset', 'curated_reader']]
    qualification = read(ROOT / config['core_qualification'])
    assert qualification['passed'] == 308 and qualification['returncode'] == 0
    for path in modules + [ROOT / 'sft/scripts/materialize_curated_packs.py']:
        assert sha(path) == qualification['source_pins'][str(path.relative_to(ROOT))], path
    dependencies = [Path(__file__), args.config, ROOT / config['core_qualification'],
                    ROOT / config['profile'], ROOT / config['complete_checks'],
                    corpus / 'curation_status.json', ROOT / config['tokenizer'],
                    ROOT / config['memory_config'], ROOT / 'sft/scripts/orchestrate_posttrain_cpu_pipeline.py',
                    ROOT / 'sft/scripts/materialize_curated_packs.py', *modules]
    pins = {str(path.resolve()): sha(path) for path in dependencies}
    state = {'status': 'STARTING_CPU_FULL_REENCODING_NOT_TRAINING_RELEASE',
             **proc(os.getpid()), 'started_at': datetime.now(timezone.utc).isoformat(),
             'source_pins': pins, 'stages': {}, 'output_root': str(output),
             'scope': 'One nice15/CUDA-hidden/OMP1 child at a time; full final-tokenizer encoding and counts. Natural-stage baseline, no final recipe, short replay or GPU release.'}
    args.state.mkdir(parents=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false'}
    child = None

    def unchanged():
        for path, digest in pins.items():
            assert sha(path) == digest, path

    def publish():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        path = args.state / 'controller_status.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(state, sort_keys=True, indent=2) + '\n')
        os.replace(temp, path)

    def interrupted(signum, frame):
        raise RuntimeError('CPU candidate supervisor interrupted: ' + str(signum))

    signal.signal(signal.SIGTERM, interrupted)
    publish()
    try:
        for stage, split in config['tasks']:
            name = stage + '_' + split
            unchanged()
            state['current_stage'] = name
            while True:
                state['memory_admission'] = guard.headroom(read(ROOT / config['memory_config']))
                if state['memory_admission']['admitted']:
                    break
                state['status'] = 'WAIT_ORIGINAL_MEMORY_GUARD_NO_CHILD'
                publish()
                import time
                time.sleep(60)
                unchanged()
            command = [sys.executable, str(ROOT / 'sft/scripts/materialize_curated_packs.py'),
                       '--corpus', str(corpus), '--tokenizer', str(ROOT / config['tokenizer']),
                       '--stage', stage, '--split', split, '--seq-len', str({'8k': 8192, '32k': 32768}[stage]),
                       '--alignment-packs', '8', '--out', str(output / name)]
            with (args.state / (name + '.log')).open('x') as log:
                child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                entry = {'status': 'RUNNING', **proc(child.pid), 'command': command,
                         'started_at': datetime.now(timezone.utc).isoformat()}
                state['stages'][name] = entry
                while child.poll() is None:
                    unchanged()
                    try:
                        observed = proc(child.pid)
                    except FileNotFoundError:
                        continue
                    assert observed['process_start_ticks'] == entry['process_start_ticks']
                    assert observed['rss_bytes'] <= config['maximum_worker_rss_bytes'], 'candidate worker RSS budget exceeded'
                    entry['observation'] = observed
                    state['status'] = 'RUNNING_CPU_FULL_REENCODING_NOT_TRAINING_RELEASE'
                    publish()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        pass
            if child.returncode:
                entry['returncode'] = child.returncode
                raise RuntimeError(name + ' worker failed; inspect original log')
            unchanged()
            path = output / name / 'manifest.json'
            manifest = read(path)
            prefix = f'sft/{stage}/{split}/'
            source = read(corpus / 'curation_status.json')
            rows = sum(e['rows'] for p, e in source['outputs'].items() if p.startswith(prefix))
            targets = sum(n for p, n in profile['assistant_targets'].items() if p.startswith(prefix))
            assert manifest['status'] == 'PACKED_CANDIDATE_NOT_TRAINING_RELEASE'
            assert manifest['counts']['records'] == rows
            assert manifest['counts']['assistant_targets'] == targets
            assert manifest['counts']['overlength_records'] == 0
            assert manifest['input_identity']['curation_status_sha256'] == complete['curation_status_sha256']
            entry.update(status='PASS_FULL_REENCODING_CANDIDATE_NOT_RELEASE', returncode=0,
                         manifest=str(path), manifest_sha256=sha(path), counts=manifest['counts'],
                         completed_at=datetime.now(timezone.utc).isoformat())
            child = None
            publish()
        state['status'] = 'PASS_FULL_SFT_REENCODING_NATURAL_BASELINES_NOT_RECIPE_OR_TRAINING_RELEASE'
        publish()
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        state.update(status='FAIL_FULL_REENCODING_NO_RELEASE', error_type=type(error).__name__, error=str(error)[:500])
        publish()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--state', required=True, type=Path)
    main(parser.parse_args())

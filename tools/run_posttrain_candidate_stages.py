#!/usr/bin/env python3
"""Source-pinned CPU candidate stages; never consumes GPUs or issues release."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('posttrain_memory_policy', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
memory_policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory_policy)
ALLOWED = {'merge_posttrain_corpus.py', 'curate_posttrain_dataset.py', 'audit_curated_candidates.py'}
TOOLS_ALLOWED = {'review_science_cross_source.py'}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    os.replace(temporary, path)


def dependency(root, item):
    path = root/item['path']
    if path.exists():
        state = json.loads(path.read_text())
        if state['status'] == item['expected']:
            return sha(path)
        if 'FAIL' in state['status'] or state['status'].startswith(('ERROR', 'ABORT', 'STOPPED')):
            raise RuntimeError('dependency failed: '+item['path'])
    if item.get('owner'):
        receipt = root/item['owner']
        if receipt.exists():
            owner = json.loads(receipt.read_text())
            proc = Path('/proc')/str(owner['pid'])/'stat'
            if not proc.exists():
                raise RuntimeError('dependency owner exited without expected completion: '+item['path'])
            fields = proc.read_text().rsplit(')', 1)[1].split()
            ticks = owner.get('process_start_ticks', owner.get('start_ticks'))
            if fields[0] == 'Z' or ticks is None or int(fields[19]) != int(ticks):
                raise RuntimeError('dependency owner dead or reused before completion: '+item['path'])
    return None


def run(args, root=ROOT):
    config = json.loads(args.config.read_text())
    if (config['status_scope'] != 'CANDIDATES_ONLY_NO_PACK_OR_GPU_RELEASE' or not config['stages']
            or not config['bound_files'] or any(not s['dependencies'] for s in config['stages'])):
        raise ValueError('candidate-only scope required')
    scripts = [root/('tools' if stage['script'] in TOOLS_ALLOWED else 'sft/scripts')/stage['script']
               for stage in config['stages']]
    if any(p.name not in ALLOWED | TOOLS_ALLOWED
           or p.parent != root/('tools' if p.name in TOOLS_ALLOWED else 'sft/scripts')
           or p.is_symlink() for p in scripts):
        raise ValueError('unqualified CPU consumer script')
    if args.state.exists():
        raise ValueError('immutable controller attempt exists')
    bound = [Path(__file__), args.config, root/config['memory_policy_config'],
        root/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py', *scripts,
        *[root/p for p in config['bound_files']], *sorted((root/'sft/src').rglob('*.py'))]
    pins = {str(p.resolve()): sha(p) for p in bound}
    args.state.mkdir(parents=True)
    lock = (args.state/'owner.lock').open('x')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    memory_config = json.loads((root/config['memory_policy_config']).read_text())
    env = {**os.environ, 'YUFORMER_ROOT': str(root), 'CUDA_VISIBLE_DEVICES': '',
        'PYTHONPATH': os.environ['YUFORMER_POSTTRAIN_DATA_DEPS'], 'OMP_NUM_THREADS': '2',
        'OPENBLAS_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false'}
    scratch = os.environ['YUFORMER_POSTTRAIN_SCRATCH']
    state = {'status': 'WAITING_FOR_DEPENDENCIES', 'started_at': datetime.now(timezone.utc).isoformat(),
        'pid': os.getpid(), 'source_pins': pins, 'stages': {}, 'scope': config['status_scope']}
    child = None
    def publish(status):
        state.update(status=status, updated_at=datetime.now(timezone.utc).isoformat())
        atomic(args.state/'controller_status.json', state)
    def unchanged():
        if any(sha(Path(p)) != digest for p, digest in pins.items()):
            raise ValueError('controller/consumer source or config changed')
    try:
        for stage, script in zip(config['stages'], scripts):
            name = stage['name']
            if name in state['stages']:
                raise ValueError('duplicate stage')
            state['current_stage'] = name
            while True:
                unchanged()
                ready = [dependency(root, d) for d in stage['dependencies']]
                memory = memory_policy.headroom(memory_config)
                state['memory_admission'] = memory
                if all(ready) and memory['admitted']:
                    break
                publish('WAITING_FOR_DEPENDENCIES' if not all(ready) else 'WAITING_FOR_MEMORY_ADMISSION')
                time.sleep(60)
            bindings = {str(root/d['path']): digest for d, digest in zip(stage['dependencies'], ready)}
            command = [sys.executable, str(script), *[v.format(root=root, scratch=scratch) for v in stage['args']]]
            logfile = args.state/(name+'.log')
            with logfile.open('x') as log:
                child = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
                ticks = int((Path('/proc')/str(child.pid)/'stat').read_text().rsplit(')', 1)[1].split()[19])
                state['stages'][name] = {'status': 'RUNNING', 'pid': child.pid, 'process_start_ticks': ticks,
                    'command': command, 'dependency_sha256': bindings, 'log': str(logfile),
                    'started_at': datetime.now(timezone.utc).isoformat()}
                while child.poll() is None:
                    unchanged()
                    if any(sha(Path(p)) != v for p, v in bindings.items()):
                        raise ValueError('complete dependency changed during consumer run')
                    publish('RUNNING_CPU_CANDIDATE_STAGE')
                    try:
                        child.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        pass
            if child.returncode != 0:
                raise RuntimeError('candidate stage failed: '+name+' code='+str(child.returncode))
            unchanged()
            if any(sha(Path(p)) != v for p, v in bindings.items()):
                raise ValueError('complete dependency changed before stage admission')
            artifact = root/stage['artifact']
            receipt = json.loads(artifact.read_text())
            if receipt['status'] != stage['expected']:
                raise ValueError('stage artifact is not qualified: '+name)
            state['stages'][name].update(status='PASS_CANDIDATE_STAGE', returncode=child.returncode,
                artifact_sha256=sha(artifact), completed_at=datetime.now(timezone.utc).isoformat())
            child = None
        publish('PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE')
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait(timeout=10)
        state['error'] = {'type': type(exc).__name__, 'message': str(exc)[:500]}
        publish('FAIL_CPU_CANDIDATE_CONTROLLER_NO_RELEASE')
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    args = parser.parse_args()
    current = os.getpriority(os.PRIO_PROCESS, 0)
    if current < 15:
        os.nice(15-current)
    def stop(signum, frame):
        raise KeyboardInterrupt('CPU candidate controller stopped')
    signal.signal(signal.SIGTERM, stop)
    run(args)

#!/usr/bin/env python3
"""Read-only diagnostics after both independently qualified selected audit lanes.

Each instance runs one child at a time. Two configured instances may run only
after both original audit parents completed, preserving the two-worker budget.
Review fences and accounting never imply a training-ready complement.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('isolated_posttrain_review_controller', ROOT/'tools/run_posttrain_candidate_stages.py')
controller = importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)
controller.ALLOWED = set()
controller.TOOLS_ALLOWED = {'review_posttrain_near_duplicates.py', 'review_posttrain_components.py', 'profile_curated_supervision.py'}
AUDIT_PARENT_STATUS = 'PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE'


def run(args, root=ROOT):
    config = json.loads(args.config.read_text())
    parents = config.get('completed_audit_parents', [])
    if (len(parents) != 2 or len(set(parents)) != 2
            or any(not isinstance(p, str) or not p.endswith('/controller_status.json') for p in parents)
            or 'tools/run_posttrain_review_stages.py' not in config['bound_files']
            or not config['stages']):
        raise ValueError('requires two distinct completed audit parents and bound diagnostic adapter')
    for stage in config['stages']:
        dependencies = stage['dependencies']
        if (stage['script'] not in controller.TOOLS_ALLOWED
                or any(sum(d['path'] == p and d['expected'] == AUDIT_PARENT_STATUS
                           and d.get('owner') == p for d in dependencies) != 1 for p in parents)):
            raise ValueError('only diagnostics after both audit parents are allowed')
    original_subprocess, original_atomic = controller.subprocess, controller.atomic
    ticks = int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])

    def launch(*positional, **keywords):
        keywords['env'] = {**keywords['env'], 'OMP_NUM_THREADS': '1'}
        return subprocess.Popen(*positional, **keywords)

    def atomic(path, value):
        if path.name == 'controller_status.json':value['process_start_ticks'] = ticks
        return original_atomic(path, value)

    controller.subprocess = SimpleNamespace(Popen=launch, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired)
    controller.atomic = atomic
    try:
        return controller.run(args, root=root)
    finally:
        controller.subprocess, controller.atomic = original_subprocess, original_atomic


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True);p.add_argument('--state', type=Path, required=True)
    a = p.parse_args()
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt('review controller SIGTERM')))
    run(a)

#!/usr/bin/env python3
"""Isolated allowlist for selected-pool contract/family/all15 CPU audit stages.

Reuses the source-pinned dependency controller without changing its module or
any running process. Two separately configured lanes can share a completed
contract receipt; each lane runs at most one child at a time.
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
spec = importlib.util.spec_from_file_location('isolated_selected_audit_controller', ROOT/'tools/run_posttrain_candidate_stages.py')
controller = importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)
controller.ALLOWED = {'audit_curated_candidates.py'}
controller.TOOLS_ALLOWED = {'audit_selected_family_policy.py', 'audit_curated_all_benchmarks.py'}


def run(args, root=ROOT):
    config = json.loads(args.config.read_text())
    allowed = controller.ALLOWED | controller.TOOLS_ALLOWED
    if (not config['stages'] or 'tools/run_selected_posttrain_audit_stages.py' not in config['bound_files']
            or any(s['script'] not in allowed for s in config['stages'])):
        raise ValueError('only source-bound selected CPU audit stages are allowed')
    if any(s['script'] == 'audit_curated_all_benchmarks.py' and '--require-zero-review' not in s['args'] for s in config['stages']):
        raise ValueError('formal selected all15 stage requires strict zero-review gate')
    # Replace only this isolated controller's references; subprocess's global
    # module and every other controller keep their original behavior.
    def launch(*positional, **keywords):
        keywords['env'] = {**keywords['env'], 'OMP_NUM_THREADS': '1'}
        return subprocess.Popen(*positional, **keywords)
    original_subprocess = controller.subprocess
    original_atomic = controller.atomic
    original_sha = controller.sha
    strict_artifacts = {(root/stage['artifact']).resolve() for stage in config['stages']
                        if stage['script'] == 'audit_curated_all_benchmarks.py'}
    ticks = int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])

    def atomic(path, value):
        if path.name == 'controller_status.json':value['process_start_ticks'] = ticks
        return original_atomic(path, value)

    def sha(path):
        if Path(path).resolve() in strict_artifacts:
            receipt = json.loads(Path(path).read_text())
            if any(receipt.get('counts', {}).get(key) != 0 for key in ('review_required', 'matched_records', 'budget_review_records')):
                raise ValueError('selected all15 artifact contains unresolved review/matches/budgets')
        return original_sha(path)

    controller.subprocess = SimpleNamespace(Popen=launch, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired)
    controller.atomic = atomic
    controller.sha = sha
    try:
        return controller.run(args, root=root)
    finally:
        controller.subprocess = original_subprocess;controller.atomic = original_atomic;controller.sha = original_sha


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True);p.add_argument('--state', type=Path, required=True)
    a = p.parse_args()
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt('selected audit controller SIGTERM')))
    run(a)

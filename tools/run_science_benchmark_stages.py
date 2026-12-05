#!/usr/bin/env python3
"""Isolated allowlist adapter for the existing source-pinned CPU controller.

Loads its own module instance. Does not edit the existing controller source or
the namespace of any running source/cross-source process.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('isolated_science_benchmark_controller',ROOT/'tools/run_posttrain_candidate_stages.py')
controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)
controller.ALLOWED=set()
controller.TOOLS_ALLOWED={'audit_science_benchmark_overlaps.py'}


def run(args,root=ROOT):
    config=json.loads(args.config.read_text())
    if (not config['stages'] or any(s['script']!='audit_science_benchmark_overlaps.py' for s in config['stages'])
            or 'tools/run_science_benchmark_stages.py' not in config['bound_files']):
        raise ValueError('only source-bound science benchmark audit stages are allowed')
    return controller.run(args,root=root)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--state',type=Path,required=True)
    args=parser.parse_args()
    os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
    signal.signal(signal.SIGTERM,lambda signum,frame: (_ for _ in ()).throw(KeyboardInterrupt('science benchmark controller SIGTERM')))
    run(args)

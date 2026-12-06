#!/usr/bin/env python3
"""Independently review a completed selected pool against all15 references."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import audit_all_posttrain_benchmarks as refs

EXPECTED = set(refs.FIELDS) | {'gpqa_eval', 'hle_eval'}


def review(config, catalog, corpus, contract, out, scratch, *, root=ROOT, admission=None, require_zero=False):
    config, catalog, corpus, contract, out, scratch, root = [Path(p).absolute() for p in
        (config, catalog, corpus, contract, out, scratch, root)]
    if out.exists() or scratch.exists():raise ValueError('new immutable selected benchmark review required')
    refs.disjoint_inputs((out, scratch), (catalog, corpus))
    auditor = refs.module('isolated_selected_all15_auditor', ROOT/'tools/audit_science_benchmark_overlaps.py')
    io = auditor.io;marker = corpus/'curation_status.json'
    state = json.loads(marker.read_text());owner_path = corpus.with_suffix('.controller.json')
    owner = json.loads(owner_path.read_text());control = json.loads(contract.read_text())
    if (state['status'] != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'
            or owner['status'] != 'PASS_FULL_FAMILY_CURATION_CANDIDATE_NOT_TRAINING_RELEASE'
            or owner['result_sha256'] != io.sha(marker)
            or control['status'] != 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
            or control['curation_status_sha256'] != io.sha(marker)
            or control['reservation_roster_status_sha256'] != state['reservation_roster_status_sha256']
            or control['tokenizer_sha256'] != state['tokenizer_sha256']):
        raise ValueError('actual complete selected pool and fresh independent contract audit required')
    declared = refs.configure(auditor, root, config)
    refs.disjoint_inputs((out, scratch), [io.safe_file(root, p) for p in declared['benchmark_acquisitions']])
    original = auditor.reference_index
    own_pins = {str(p): io.sha(p) for p in (Path(__file__).resolve(), owner_path, contract)}

    def reference_index(directory):
        index, kinds, counts, pins = original(directory)
        return index, kinds, counts, {**pins, **own_pins}

    auditor.reference_index = reference_index
    result = auditor.audit(catalog, corpus, out, scratch, kind='curated', independent_audit=contract)
    if set(result['reference_counts']) != EXPECTED or result['counts']['records'] != control['counts']['rows']:
        raise ValueError('selected review did not cover complete actual pool and all15 declared sources')
    if any(io.sha(Path(p)) != digest for p, digest in own_pins.items()):
        raise ValueError('selected review owner/contract/implementation changed')
    result.update(status='ALL_DECLARED_BENCHMARK_SELECTED_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE',
        original_auditor_status='SCIENCE_BENCHMARK_REVIEW_COMPUTED_NOT_TRAINING_RELEASE', memory_admission=admission,
        final_data_release_issued=False,
        admission_requires_zero_review_records=True,
        strict_zero_review_enforced=bool(require_zero),
        scope='Actual full new selected SFT/RL outputs after a fresh independent contract audit. '
            'All original13 plus authorized GPQA/HLE stems/revisions/canaries, every user/assistant/reasoning message. '
            'Any match or unresolved budget blocks admission. Zero review is only the declared text policy, '
            'not semantic/pixel/causal copying completeness, scientific truth, benchmark score or data/pack/GPU release.')
    io.atomic(out/'all_reference_selected_status.json', result)
    if require_zero and result['counts']['review_required'] != 0:
        raise ValueError('selected benchmark review remains unresolved; retain overlay and block admission')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'catalog', 'corpus', 'contract', 'out', 'scratch'):p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--require-zero-review', action='store_true')
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':raise ValueError('selected all15 audit requires CUDA hidden')
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    memory = refs.module('selected_all15_memory', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    admission = memory.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not admission['admitted']:raise RuntimeError('original raw16/effective32GiB guard refused selected all15 audit')
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt('selected all15 SIGTERM')))
    result = review(a.config, a.catalog, a.corpus, a.contract, a.out, a.scratch, admission=admission, require_zero=a.require_zero_review)
    print(json.dumps({'status': result['status'], 'counts': result['counts'], 'reference_counts': result['reference_counts']}), flush=True)

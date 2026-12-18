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


def review(config, catalog, corpus, contract, out, scratch, *, root=ROOT, admission=None, require_zero=False, candidate_lineage_parent=False):
    config, catalog, corpus, contract, out, scratch, root = [Path(p).absolute() for p in
        (config, catalog, corpus, contract, out, scratch, root)]
    if out.exists() or scratch.exists():raise ValueError('new immutable selected benchmark review required')
    refs.disjoint_inputs((out, scratch), (catalog, corpus))
    auditor = refs.module('isolated_selected_all15_auditor', ROOT/'tools/audit_science_benchmark_overlaps.py')
    io = auditor.io;marker = corpus/'curation_status.json'
    state = json.loads(marker.read_text());owner_path = corpus.with_suffix('.controller.json')
    control = json.loads(contract.read_text())
    if candidate_lineage_parent:
        sys.path.insert(0,str(ROOT/'sft/src'))
        from yuformer_sft.source_lineage import validate_embedded
        validate_embedded(ROOT,state,expected_stage='curation')
        validate_embedded(ROOT,control,expected_stage='candidate_audit')
        if control.get('candidate_lineage_stage')!='curation':
            raise ValueError('provisional benchmark parent must use actual curation lineage')
        owner=None
    else:
        owner = json.loads(owner_path.read_text())
    if any(key in value and value[key] is not False for value in (state,control)
           for key in ('final_data_release_issued','semantic_release')):
        raise ValueError('candidate benchmark parents must not claim release')
    if (state['status'] != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'
            or (not candidate_lineage_parent and (owner['status'] != 'PASS_FULL_FAMILY_CURATION_CANDIDATE_NOT_TRAINING_RELEASE'
            or owner['result_sha256'] != io.sha(marker)))
            or control['status'] != 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
            or control['curation_status_sha256'] != io.sha(marker)
            or control['reservation_roster_status_sha256'] != state['reservation_roster_status_sha256']
            or control['tokenizer_sha256'] != state['tokenizer_sha256']):
        raise ValueError('actual complete selected pool and fresh independent contract audit required')
    declared = refs.configure(auditor, root, config)
    refs.disjoint_inputs((out, scratch), [io.safe_file(root, p) for p in declared['benchmark_acquisitions']])
    original = auditor.reference_index
    own_paths=(Path(__file__).resolve(),contract,marker)
    own_paths+=((ROOT/'sft/src/yuformer_sft/source_lineage.py',) if candidate_lineage_parent else (owner_path,))
    own_pins = {str(p): io.sha(p) for p in own_paths}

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
        final_data_release_issued=False,semantic_release=False,
        selected_pool_parent={'schema':'yuformer-selected-benchmark-parent-v1',
            'curation_status_sha256':io.sha(marker),'candidate_audit_sha256':io.sha(contract),
            'tokenizer_sha256':state['tokenizer_sha256'],'rows':control['counts']['rows'],
            'proof_kind':('CURRENT_CURATION_AND_CANDIDATE_AUDIT_LINEAGE' if candidate_lineage_parent else 'EXISTING_FULL_FAMILY_CURATION_CONTROLLER'),
            'curation_lineage_sha256':state.get('lineage',{}).get('binding_sha256'),
            'candidate_audit_lineage_sha256':control.get('lineage',{}).get('binding_sha256')},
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
    p.add_argument('--candidate-lineage-parent',action='store_true')
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':raise ValueError('selected all15 audit requires CUDA hidden')
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    memory = refs.module('selected_all15_memory', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    admission = memory.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not admission['admitted']:raise RuntimeError('original raw16/effective32GiB guard refused selected all15 audit')
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt('selected all15 SIGTERM')))
    result = review(a.config, a.catalog, a.corpus, a.contract, a.out, a.scratch, admission=admission, require_zero=a.require_zero_review,candidate_lineage_parent=a.candidate_lineage_parent)
    print(json.dumps({'status': result['status'], 'counts': result['counts'], 'reference_counts': result['reference_counts']}), flush=True)

#!/usr/bin/env python3
"""Bind complete science and component reviews into a new family hold ledger.

This is an explicit review policy input for future curation, never a selected
dataset or a declaration that the remaining examples are clean.
"""
import argparse
import hashlib
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import signal
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'sft/src'))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


io = module('family_review_ledger_io', ROOT/'tools/review_posttrain_components.py')
paths = module('family_review_ledger_paths', ROOT/'tools/index_science_canonical_references.py')
lineage = module('family_review_ledger_lineage', ROOT/'sft/src/yuformer_sft/source_lineage.py')
overlay = module('family_review_ledger_manual_overlay', ROOT/'tools/manual_family_overlay.py')
BENCHMARK_SOURCES = {'gsm8k_eval', 'math500_eval', 'humaneval_eval', 'ifeval_eval', 'ceval_eval',
    'cmmlu_eval', 'hellaswag_eval', 'arc_eval', 'apps_eval', 'mbpp_eval', 'taco_eval', 'mmlu_eval',
    'mmlu_pro_eval', 'gpqa_eval', 'hle_eval'}
STATUS = 'COMPLETE_FAMILY_REVIEW_LEDGER_NOT_SELECTED_DATA_OR_TRAINING_RELEASE'
REVIEW = 'REVIEW_ONLY_NO_AUTOMATIC_DROP_OR_RELEASE'


def add_hold(db, family, reason):
    db.execute('INSERT OR IGNORE INTO holds VALUES(?,?)', (io.identity(family), reason))


def create_index(scratch):
    db, path = paths.new_index(scratch)
    db.executescript('''DROP TABLE raw;DROP TABLE policy;
        CREATE TABLE holds(family TEXT,reason TEXT,PRIMARY KEY(family,reason));
        CREATE TABLE evidence(sample_id TEXT,kind TEXT,parent_sha TEXT,reference TEXT,
            PRIMARY KEY(sample_id,kind));
        CREATE TABLE components(sample_id TEXT PRIMARY KEY,component_id TEXT,cohort TEXT,found INTEGER);
        CREATE TABLE seen(sample_id TEXT PRIMARY KEY);
        CREATE TABLE policy(key TEXT PRIMARY KEY,value TEXT);''')
    return db, path


def benchmark_holds(db, raw_index, rows, parent_sha):
    counts = Counter(benchmark_overlay_rows=0, benchmark_matched_rows=0, benchmark_budget_rows=0)
    query = 'SELECT family FROM raw WHERE sample_id=?'
    plan = [r[-1] for r in raw_index.execute('EXPLAIN QUERY PLAN '+query, ('0'*64,))]
    if not any('SEARCH' in r for r in plan) or any('SCAN' in r for r in plan):
        raise ValueError('raw sample lookup must use a stable ID index')
    for row in rows:
        identifier = io.identity(row['sample_id']);overlap = row['overlap'];refs = overlap['references']
        if (row['decision'] != REVIEW or row['source_id'] != 'open_science_reasoning_2'
                or row['original_decision'] not in ('candidate', 'review')
                or row['split'] not in ('train', 'validation', 'test')
                or row['file'] != f"sft.{row['split']}.{row['original_decision']}.jsonl"
                or overlap['status'] == 'NO_MATCH_UNDER_DECLARED_POLICY'
                or not overlap['status'].startswith('REVIEW_') or not isinstance(refs, list)
                or len(refs) > 32 or len(set(refs)) != len(refs)):
            raise ValueError('invalid complete benchmark review overlay row')
        for ref in refs:io.identity(ref)
        binding = raw_index.execute(query, (identifier,)).fetchone()
        if binding is None or binding[0] is None:
            raise ValueError('benchmark sample lacks a reservable complete raw canonical identity')
        budget = 'BUDGET' in overlap['status'] or not refs
        reason = 'DECLARED_BENCHMARK_MATCH_BUDGET_FAMILY_REVIEW' if budget else 'DECLARED_ALL15_BENCHMARK_FAMILY_REVIEW'
        add_hold(db, binding[0], reason)
        db.execute('INSERT INTO evidence VALUES(?,?,?,?)',
                   (identifier, 'all15_benchmark', parent_sha, json.dumps(overlap, sort_keys=True)))
        counts['benchmark_overlay_rows'] += 1
        counts['benchmark_matched_rows'] += int(bool(refs));counts['benchmark_budget_rows'] += int(budget)
        if counts['benchmark_overlay_rows'] > 2000000:raise MemoryError('benchmark review row budget exceeded')
        if counts['benchmark_overlay_rows'] % 10000 == 0:db.commit();io.rss_guard()
    db.commit();return dict(counts)


def component_roster(db, rows, parent_sha):
    n = 0
    for row in rows:
        identifier = io.identity(row['sample_id']);component = io.identity(row['component_id'])
        cohort = row['cohort'];parts = cohort.split('/')
        if (row['decision'] != REVIEW or len(parts) != 4 or parts[0] not in ('sft', 'rl')
                or parts[2] not in ('train', 'validation', 'test')
                or parts != [row['branch'], row['stage'], row['split'], row['source']]
                or not isinstance(row['reasons'], list) or not row['reasons']):
            raise ValueError('component roster cohort/review contract differs')
        db.execute('INSERT INTO components VALUES(?,?,?,0)', (identifier, component, cohort))
        db.execute('INSERT INTO evidence VALUES(?,?,?,?)', (identifier, 'component', parent_sha, component))
        n += 1
        if n > 2000000:raise MemoryError('component member budget exceeded')
        if n % 10000 == 0:db.commit();io.rss_guard()
    db.commit();return n


def consume_curated(db, records, cohort):
    n, matched = 0, 0
    branch, stage, split, source = cohort.split('/')
    for record in records:
        identifier = io.identity(record['sample_id']);meta = record['metadata']
        if (record['schema_version'] != 'yuformer-posttrain-v2' or record['split'] != split
                or meta['source_id'] != source or meta['selected_curriculum'] != stage
                or meta['quality']['decision'] != 'candidate'
                or (meta['use'].startswith('rl_')) != (branch == 'rl')):
            raise ValueError('independently audited selected cohort/record identity differs')
        family = io.identity(meta['curation']['canonical_question_sha256'])
        db.execute('INSERT INTO seen VALUES(?)', (identifier,))
        member = db.execute('SELECT component_id,cohort,found FROM components WHERE sample_id=?', (identifier,)).fetchone()
        if member is not None:
            if member[1] != cohort or member[2] != 0:
                raise ValueError('component member is reused or assigned to a different cohort')
            add_hold(db, family, 'V3_COMPONENT_FAMILY_REVIEW')
            db.execute('UPDATE components SET found=1 WHERE sample_id=?', (identifier,));matched += 1
        n += 1
        if n % 10000 == 0:db.commit();io.rss_guard()
    db.commit();return n, matched


def validate_parents(science, canonical, benchmark, curated, audit, components, pins):
    if (science.get('status') != 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE'
            or science.get('phase') != 'complete' or not science['database']['writer_closed']
            or canonical.get('status') != paths.STATUS
            or canonical['counts']['raw_rows'] != science['expected_parquet_rows']
            or canonical['source_database_sha256'] != science['database']['sha256']
            or benchmark.get('status') != 'ALL_DECLARED_BENCHMARK_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE'
            or set(benchmark['reference_counts']) != BENCHMARK_SOURCES
            or any(type(v) is not int or v <= 0 for v in benchmark['reference_counts'].values())
            or benchmark['counts']['records'] != science['full_output_schema_audited_rows']
            or curated.get('status') != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'
            or audit.get('status') != 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
            or audit['curation_status_sha256'] != pins['curated']
            or audit['tokenizer_sha256'] != curated['tokenizer_sha256']
            or science['tokenizer_sha256'] != curated['tokenizer_sha256']
            or components.get('status') != 'COMPONENT_REVIEW_FENCES_COMPUTED_NOT_TRAINING_RELEASE'
            or components['counts']['rows_scanned'] != audit['counts']['rows']):
        raise ValueError('complete identity-bound parent review/audit contracts required')


def validate_selected_benchmark_parent(selected,curated,audit,*,curated_sha,audit_sha):
    if (selected.get('status')!='ALL_DECLARED_BENCHMARK_SELECTED_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE'
            or set(selected.get('reference_counts',{}))!=BENCHMARK_SOURCES
            or any(type(v) is not int or v<=0 for v in selected['reference_counts'].values())
            or selected.get('final_data_release_issued') is not False
            or selected.get('semantic_release') is not False):
        raise ValueError('actual selected-pool all15 review protocol required')
    parent=selected.get('selected_pool_parent',{})
    if (parent.get('schema')!='yuformer-selected-benchmark-parent-v1'
            or parent.get('proof_kind') not in {'CURRENT_CURATION_AND_CANDIDATE_AUDIT_LINEAGE','EXISTING_FULL_FAMILY_CURATION_CONTROLLER'}
            or parent.get('curation_status_sha256')!=curated_sha
            or parent.get('candidate_audit_sha256')!=audit_sha
            or parent.get('tokenizer_sha256')!=curated['tokenizer_sha256']
            or type(parent.get('rows')) is not int or parent['rows']!=audit['counts']['rows']
            or selected.get('counts',{}).get('records')!=parent['rows']
            or parent.get('curation_lineage_sha256')!=curated['lineage']['binding_sha256']
            or parent.get('candidate_audit_lineage_sha256')!=audit['lineage']['binding_sha256']):
        raise ValueError('selected-pool review belongs to another actual curation/audit')
    reviews=selected.get('counts',{}).get('review_required')
    if type(reviews) is not int or reviews!=0:
        raise ValueError('selected benchmark reviews require an explicit family overlay before ledger use')
    return True


def build(science_dir, canonical_dir, benchmark_dir, curated_dir, audit_path, components_dir, out, scratch, admission=None, *, previous_ledger_dir=None, previous_status_sha256=None, previous_controller_sha256=None, manual_overlay_dir=None, manual_profile_path=None, manual_profile_sha256=None, selected_benchmark_dir=None):
    science_dir, canonical_dir, benchmark_dir, curated_dir, audit_path, components_dir, out, scratch = [
        Path(p).absolute() for p in (science_dir, canonical_dir, benchmark_dir, curated_dir, audit_path, components_dir, out, scratch)]
    if any(x is None for x in (previous_ledger_dir, previous_status_sha256, previous_controller_sha256, manual_overlay_dir, manual_profile_path, manual_profile_sha256)):
        raise ValueError('previous validated ledger and externally pinned manual profile/overlay are required')
    previous_ledger_dir, manual_overlay_dir, manual_profile_path = [Path(x).absolute() for x in (previous_ledger_dir, manual_overlay_dir, manual_profile_path)]
    paths.disjoint([science_dir, canonical_dir, benchmark_dir, curated_dir, components_dir, out, scratch,
                    previous_ledger_dir, manual_overlay_dir, manual_profile_path])
    if out.exists() or scratch.exists():raise ValueError('new immutable review ledger attempt required')
    out.mkdir(parents=True);db = raw_index = previous_db = None
    state = {'status': 'BUILDING_FAMILY_REVIEW_LEDGER_NOT_RELEASED', 'started_at': datetime.now(timezone.utc).isoformat(),
             'counts': {}, 'final_data_release_issued': False}

    def publish():
        state['updated_at'] = datetime.now(timezone.utc).isoformat();io.atomic(out/'family_review_status.json', state)

    try:
        state['phase'] = 'verify_complete_parents';publish()
        parent_paths = {'science': science_dir/'preparation_status.json',
            'canonical': canonical_dir/'reference_index_status.json', 'benchmark': benchmark_dir/'all_reference_status.json',
            'curated': curated_dir/'curation_status.json', 'audit': audit_path,
            'components': components_dir/'component_review_status.json'}
        values = {k: json.loads(p.read_text()) for k, p in parent_paths.items()}
        parent_pins = {k: io.sha(p) for k, p in parent_paths.items()}
        validate_parents(**values, pins=parent_pins)
        if selected_benchmark_dir is not None:
            lineage.validate_embedded(ROOT,values['audit'],expected_stage='candidate_audit')
            selected_path=Path(selected_benchmark_dir).absolute()/'all_reference_selected_status.json'
            selected=json.loads(selected_path.read_text())
            validate_selected_benchmark_parent(selected,values['curated'],values['audit'],
                curated_sha=parent_pins['curated'],audit_sha=parent_pins['audit'])
            parent_paths['selected_benchmark']=selected_path
            parent_pins['selected_benchmark']=io.sha(selected_path)
        canonical, benchmark, curated, audit, components = [values[k] for k in ('canonical', 'benchmark', 'curated', 'audit', 'components')]
        lineage.validate_embedded(ROOT, curated, expected_stage='curation')
        global_refs = [r for r in curated['lineage']['upstream_statuses'] if r['stage'] == 'global_merge' and r['artifact_id'] == 'global_pool']
        if len(global_refs) != 1:
            raise ValueError('curation must bind exactly one current global-pool parent')
        current_global_sha = global_refs[0]['status_sha256']
        global_relative = Path(global_refs[0]['path'])
        if global_relative.is_absolute() or '..' in global_relative.parts:
            raise ValueError('global-pool lineage path must stay inside the configured data root')
        data_root = Path(os.environ['YUFORMER_ROOT']).absolute()
        global_status_path = io.safe_file(data_root, str(global_relative))
        if global_status_path.stat().st_size > 1 << 20:
            raise ValueError('global-pool status exceeds the control bound')
        global_status_raw = global_status_path.read_bytes()
        if hashlib.sha256(global_status_raw).hexdigest() != current_global_sha:
            raise ValueError('current global-pool status differs from curation lineage')
        global_status = json.loads(global_status_raw)
        if global_status.get('status') != 'GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE':
            raise ValueError('current global-pool parent is not a structural candidate')
        lineage.validate_embedded(ROOT, global_status, expected_stage='global_merge')
        if global_status['lineage']['binding_sha256'] != global_refs[0]['lineage_sha256']:
            raise ValueError('current global-pool lineage digest differs from curation parent')
        parent_pins['global'] = current_global_sha
        profile, profile_proof = overlay.load_manual_profile(manual_profile_path,
            expected_profile_sha256=manual_profile_sha256, expected_global_sha256=current_global_sha,
            expected_canonical_sha256=parent_pins['canonical'], expected_previous_status_sha256=previous_status_sha256)
        previous_db, previous_proof = overlay.open_previous_ledger(previous_ledger_dir,
            expected_status_sha256=previous_status_sha256, expected_controller_sha256=previous_controller_sha256,
            profile=profile, current_semantic_pins=curated['lineage']['implementation_files'], source_root=ROOT)
        manual_rows, manual_proof = overlay.load_manual_family_overlay(manual_overlay_dir, manual_profile_path,
            expected_profile_sha256=manual_profile_sha256, expected_global_sha256=current_global_sha,
            expected_canonical_sha256=parent_pins['canonical'], expected_previous_status_sha256=previous_status_sha256,
            profile=profile, profile_proof=profile_proof)
        pins = {str(p): parent_pins[k] for k, p in parent_paths.items()}
        pins[str(global_status_path)] = current_global_sha
        previous_status_path = previous_ledger_dir/'family_review_status.json'
        previous_controller_path = previous_ledger_dir.with_suffix('.controller.json')
        pins[str(previous_status_path)] = previous_proof['status_sha256']
        pins[str(previous_controller_path)] = previous_proof['controller_sha256']
        pins[previous_proof['database_path']] = previous_proof['database_sha256']
        pins[str(manual_profile_path)] = profile_proof['profile_sha256']
        pins[str(manual_profile_path.with_suffix('.controller.json'))] = profile_proof['controller_sha256']
        overlay_status_path = manual_overlay_dir/'manual_family_overlay_status.json'
        pins[str(overlay_status_path)] = manual_proof['status_sha256']
        pins[str(manual_overlay_dir.with_suffix('.controller.json'))] = manual_proof['controller_sha256']
        pins[str(manual_overlay_dir/'manual_family_overlay.jsonl')] = manual_proof['data_sha256']
        for value, origin, expected in [
                (canonical, 'science', parent_pins['science']), (benchmark, 'science', parent_pins['science']),
                (components, 'curated', parent_pins['curated']), (components, 'audit', parent_pins['audit'])]:
            if value['source_and_input_pins'].get(str(parent_paths[origin])) != expected:
                raise ValueError('review belongs to another parent source or selected pool')
            for p, digest in value['source_and_input_pins'].items():
                if p in pins and pins[p] != digest:raise ValueError('inconsistent parent source pins')
                pins[p] = digest
        for directory, expected, marker in [
                (canonical_dir, 'PASS_COMPLETE_CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_NOT_TRAINING_RELEASE', 'canonical'),
                (benchmark_dir, 'PASS_ALL15_REFERENCE_SCIENCE_REVIEW_NOT_TRAINING_RELEASE', 'benchmark')]:
            path = directory.with_suffix('.controller.json');controller = json.loads(path.read_text())
            if controller['status'] != expected or controller['result_sha256'] != parent_pins[marker]:
                raise ValueError('actual controller terminal proof differs')
            pins[str(path)] = io.sha(path)
        index = Path(canonical['database']['path'])
        if (not canonical['database']['writer_closed'] or index.stat().st_size != canonical['database']['bytes']
                or any(Path(str(index)+s).exists() for s in ('-wal', '-shm', '-journal'))
                or any(p.is_symlink() for p in (index, *index.parents))):
            raise ValueError('closed canonical reference database required')
        for origin in (out, scratch):
            if index.resolve().is_relative_to(origin.resolve()):raise ValueError('index/output overlap')
        pins[str(index)] = canonical['database']['sha256']
        for p in [Path(__file__).resolve(), ROOT/'tools/index_science_canonical_references.py',
                  ROOT/'tools/review_posttrain_components.py', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py',
                  ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json', ROOT/'tools/manual_family_overlay.py',
                  ROOT/'sft/src/yuformer_sft/source_lineage.py', ROOT/'sft/src/yuformer_sft/curation.py',
                  ROOT/'sft/src/yuformer_sft/decontamination.py', ROOT/'sft/scripts/prepare_posttrain_corpus.py',
                  ROOT/'sft/scripts/prepare_infinity_addon.py', ROOT/'sft/scripts/merge_posttrain_corpus.py']:
            pins[str(p)] = io.sha(p)
        if any(io.sha(Path(p)) != h for p, h in pins.items()):raise ValueError('parent/source pins changed')
        stamps = {p: io.stamp(Path(p)) for p in pins}
        raw_index = sqlite3.connect(index.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
        raw_index.execute('PRAGMA cache_size=-32768');db, path = create_index(scratch)
        for family, reason in raw_index.execute('SELECT family,reason FROM canonical_holds'):
            add_hold(db, family, reason)
        inherited_counts = overlay.inherit_hold_pairs(previous_db, db, add_hold, provenance=previous_proof)
        manual_counts = overlay.add_manual_holds(db, manual_rows, add_hold, proof=manual_proof)
        state.update(inherited_ledger=previous_proof, manual_overlay=manual_proof,
                     counts={**inherited_counts, **manual_counts});publish()
        state['phase'] = 'complete_benchmark_overlay';publish()
        entry = benchmark['output'];benchmark_overlay_path = io.safe_file(benchmark_dir, entry['file'])
        pins[str(benchmark_overlay_path)] = entry['sha256'];stamps[str(benchmark_overlay_path)] = io.stamp(benchmark_overlay_path)
        counts = benchmark_holds(db, raw_index, io.records(benchmark_overlay_path, entry), parent_pins['benchmark'])
        if (counts['benchmark_overlay_rows'] != benchmark['counts']['review_required']
                or counts['benchmark_matched_rows'] != benchmark['counts']['matched_records']
                or counts['benchmark_budget_rows'] != benchmark['counts']['budget_review_records']):
            raise ValueError('complete overlay accounting differs')
        entry = components['outputs']['component_members.review-only.jsonl']
        roster = io.safe_file(components_dir, 'component_members.review-only.jsonl')
        pins[str(roster)] = entry['sha256'];stamps[str(roster)] = io.stamp(roster)
        counts['component_members'] = component_roster(db, io.records(roster, entry), parent_pins['components'])
        if counts['component_members'] != components['counts']['review_member_rows']:
            raise ValueError('complete component roster accounting differs')
        state.update(phase='bind_components_to_actual_curated_families', counts=counts);publish()
        cohort_counts = Counter();last = time.monotonic()
        counts.update(curated_records=0, component_members_bound=0)
        for relative, entry in sorted(curated['outputs'].items()):
            parts = Path(relative).parts
            if len(parts) != 5 or parts[0] not in ('sft', 'rl') or parts[2] not in ('train', 'validation', 'test'):
                raise ValueError('invalid selected cohort path')
            shard = io.safe_file(curated_dir, relative)
            pins[str(shard)] = entry['sha256'];stamps[str(shard)] = io.stamp(shard)
            n, matched = consume_curated(db, io.records(shard, entry), '/'.join(parts[:4]))
            counts['curated_records'] += n;counts['component_members_bound'] += matched
            if counts['curated_records'] > 2000000:raise MemoryError('whole selected pool ledger budget exceeded')
            cohort_counts[f'{parts[0]}.{parts[2]}'] += n
            if any(io.stamp(Path(p)) != stamp for p, stamp in stamps.items()):raise ValueError('parent/source changed')
            if time.monotonic()-last >= 60:publish();last = time.monotonic()
        if (counts['curated_records'] != audit['counts']['rows']
                or counts['component_members_bound'] != counts['component_members']
                or db.execute('SELECT count(*) FROM components WHERE found!=1').fetchone()[0]):
            raise ValueError('complete curated/component binding differs')
        for branch in ('sft', 'rl'):
            for split in ('train', 'validation', 'test'):
                if (cohort_counts[f'{branch}.{split}'] != audit['counts'].get(f'{branch}.{split}', 0)
                        or cohort_counts[f'{branch}.{split}'] != curated['counts'].get(f'selected_{branch}_{split}', 0)):
                    raise ValueError('audited whole-pool branch/split count differs')
        counts['inherited_hold_reason_pairs'] = overlay.verify_previous_hold_pairs(previous_db, db)
        counts['inherited_hold_families'] = previous_proof['family_count']
        counts.update(manual_counts)
        counts['held_families'] = db.execute('SELECT count(DISTINCT family) FROM holds').fetchone()[0]
        counts['hold_reason_rows'] = db.execute('SELECT count(*) FROM holds').fetchone()[0]
        reasons = dict(db.execute('SELECT reason,count(*) FROM holds GROUP BY reason'))
        if any(io.sha(Path(p)) != h for p, h in pins.items()):raise ValueError('final parent/source hash changed')
        db.executemany('INSERT INTO policy VALUES(?,?)', [('status', STATUS), ('parent_pins', json.dumps(parent_pins, sort_keys=True)),
            ('scope', 'All held families require explicit curation review. Ordinary source teacher quality is not propagated. '
             'No unflagged-complement release. Recompute new selected-pool near/benchmark/contract audits.')])
        db.commit();db.close();db = None;io.rss_guard()
        state.update(status=STATUS, phase='complete', counts=counts, hold_reason_families=reasons,
            cohort_rows=dict(cohort_counts), parent_status_pins=parent_pins, source_and_input_pins=pins,
            database={'path': str(path), 'bytes': path.stat().st_size, 'sha256': io.sha(path), 'writer_closed': True},
            memory_admission=admission, inherited_ledger=previous_proof, manual_overlay=manual_proof,
            remaining_gates=['new curation explicitly consumes this whole-family ledger before selection',
                'preserve original full-pool held-out and RL reservation fences, reconcile new source duplicates',
                'independent actual selected-pool all15/contract/near-component and supervision-token audits',
                'frozen target-token mixture, curriculum, reencoding/pack and actual GPU qualification'],
            scope='Complete parent-bound review policy only. All15 retained science matches/budgets, all raw canonical '
                'reference holds and V3 components mapped through actual audited selected records. This does not cover '
                'rejected-teacher benchmark text, semantic/pixel equivalence, new cross-source near relations, scientific '
                'truth or release the unflagged complement. Original source decisions unchanged; no GPU use.')
        publish();return state
    except BaseException as exc:
        state.update(status='FAIL_FAMILY_REVIEW_LEDGER_NO_RELEASE', error_type=type(exc).__name__, error=str(exc));publish();raise
    finally:
        if db is not None:db.close()
        if raw_index is not None:raw_index.close()
        if previous_db is not None:previous_db.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('science', 'canonical', 'benchmark', 'curated', 'audit', 'components', 'out', 'scratch',
                 'previous-ledger-dir', 'manual-overlay-dir', 'manual-profile'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--previous-status-sha256', required=True)
    parser.add_argument('--previous-controller-sha256', required=True)
    parser.add_argument('--manual-profile-sha256', required=True)
    parser.add_argument('--selected-benchmark',type=Path)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':raise ValueError('family ledger requires CUDA hidden')
    os.nice(max(0, 15-os.getpriority(os.PRIO_PROCESS, 0)))
    policy = module('family_review_memory', ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    memory = policy.headroom(json.loads((ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()))
    if not memory['admitted']:raise RuntimeError('original raw16/effective32GiB admission refused family ledger')
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt('ledger SIGTERM')))
    result = build(args.science, args.canonical, args.benchmark, args.curated, args.audit,
                   args.components, args.out, args.scratch, memory,
                   previous_ledger_dir=args.previous_ledger_dir, previous_status_sha256=args.previous_status_sha256,
                   previous_controller_sha256=args.previous_controller_sha256, manual_overlay_dir=args.manual_overlay_dir,
                   manual_profile_path=args.manual_profile, manual_profile_sha256=args.manual_profile_sha256,
                    selected_benchmark_dir=args.selected_benchmark)
    print(json.dumps({'status': result['status'], 'counts': result['counts']}), flush=True)

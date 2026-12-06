#!/usr/bin/env python3
"""Select whole, nonrepeated candidate records under explicit target budgets."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from closed_sqlite_input import connect_closed_database, sha
from plan_supervision_token_budget import fraction, solve

FIELDS = ('sample_id', 'stage', 'source', 'task', 'language', 'reasoning', 'cjk_band',
          'license_cohort', 'assistant_targets', 'serialized_tokens', 'shuffle_key',
          'source_record_sha256', 'pack', 'span_start', 'span_end')
PRIORITY_DOMAIN = 'YUFORMER_WHOLE_RECORD_PILOT_SELECTION_V1'


def validate_spec(spec):
    if type(spec['target_budget']) is not int or spec['target_budget'] <= 0:
        raise ValueError('positive integer candidate budget required')
    if spec['mode'] not in ('natural_bucket_proportions', 'joint_fractional_supply_then_whole_records'):
        raise ValueError('unknown pilot allocation mode')
    for name in ('long_phase_target_fraction', 'long_phase_short_target_fraction',
                 'minimum_budget_fill_fraction', 'phase_target_fraction_tolerance', 'short_target_fraction_tolerance'):
        fraction(spec[name])
    if not 0 < spec['long_phase_target_fraction'] < 1 or spec['minimum_budget_fill_fraction'] == 0:
        raise ValueError('positive phase and budget-fill fractions required')
    if spec['mode'] == 'joint_fractional_supply_then_whole_records':
        fraction(spec['minimum_share_guard_margin'])
        fraction(spec['maximum_share_guard_margin'])
    for rule in spec.get('share_constraints', []):
        if rule.get('field') not in ('metadata_language', 'task', 'source') or rule.get('phase', 'all') not in ('8k', '32k', 'all'):
            raise ValueError('unknown share constraint field/phase')
        if not isinstance(rule.get('value'), str) or not rule['value'] or not ({'min', 'max'} & rule.keys()):
            raise ValueError('explicit share category and bounds required')
        for key in ('min', 'max'):
            if key in rule:
                fraction(rule[key])
        if 'min' in rule and 'max' in rule and rule['min'] > rule['max']:
            raise ValueError('reversed share bounds')


def priority(identity, phase, seed):
    return hashlib.blake2b(f'{PRIORITY_DOMAIN}\0{seed}\0{phase}\0{identity}'.encode(), digest_size=32).hexdigest()


def group_supplies(source):
    rows = source.execute('SELECT stage,source,task,language,sum(assistant_targets),min(assistant_targets) FROM candidates GROUP BY stage,source,task,language ORDER BY stage,source,task,language').fetchall()
    return [{**dict(zip(('stage', 'source', 'task', 'metadata_language'), row[:4])),
             'available_targets': row[4], 'minimum_record_targets': row[5]} for row in rows]


def quotas(groups, spec):
    validate_spec(spec)
    budget = spec['target_budget']
    if type(budget) is not int or budget <= 0:
        raise ValueError('positive integer candidate budget required')
    long = fraction(spec['long_phase_target_fraction'])
    replay = fraction(spec['long_phase_short_target_fraction'])
    if not 0 < long < 1:
        raise ValueError('both phases require positive budgets')
    allocations = []
    if spec['mode'] == 'natural_bucket_proportions':
        totals = {stage: sum(g['available_targets'] for g in groups if g['stage'] == stage) for stage in ('8k', '32k')}
        if min(totals.values()) <= 0:
            raise ValueError('both original buckets required')
        for g in groups:
            if g['stage'] == '8k':
                for phase, amount in [('8k', budget * (1 - long)), ('32k', budget * long * replay)]:
                    allocations.append({**g, 'phase': phase, 'fractional_targets': amount * g['available_targets'] / totals['8k']})
            else:
                allocations.append({**g, 'phase': '32k', 'fractional_targets': budget * long * (1 - replay) * g['available_targets'] / totals['32k']})
    elif spec['mode'] == 'joint_fractional_supply_then_whole_records':
        internal = json.loads(json.dumps(spec))
        internal['share_constraints'] = []
        for rule in spec['share_constraints']:
            tightened = dict(rule)
            if 'min' in rule:
                tightened['min'] = fraction(rule['min']) + spec['minimum_share_guard_margin']
            if 'max' in rule:
                tightened['max'] = fraction(rule['max']) - spec['maximum_share_guard_margin']
            internal['share_constraints'].append(tightened)
        result = solve(groups, internal)
        maximum = result['maximum_total_assistant_targets']
        if maximum < budget:
            raise ValueError('joint continuous supply cannot support declared pilot budget')
        allocations = [{**g, 'fractional_targets': g['fractional_targets'] * budget / maximum} for g in result['allocations']]
    else:
        raise ValueError('unknown pilot allocation mode')
    return [{**g, 'quota_targets': math.floor(g['fractional_targets'])} for g in allocations if g['fractional_targets'] >= 1]


def summarize(db):
    result = {}
    for phase in ('8k', '32k'):
        rows, targets, tokens = db.execute('SELECT count(*),coalesce(sum(assistant_targets),0),coalesce(sum(serialized_tokens),0) FROM selections WHERE phase=?', (phase,)).fetchone()
        item = {'rows': rows, 'assistant_targets': targets, 'serialized_tokens': tokens}
        for field in ('source', 'task', 'language', 'stage', 'cjk_band'):
            item[field + '_targets'] = dict(db.execute(f'SELECT {field},sum(assistant_targets) FROM selections WHERE phase=? GROUP BY {field}', (phase,)))
        result[phase] = item
    return result


def check_constraints(summary, spec):
    validate_spec(spec)
    total = sum(v['assistant_targets'] for v in summary.values())
    if not spec['minimum_budget_fill_fraction'] * spec['target_budget'] <= total <= spec['target_budget']:
        raise ValueError('actual whole-record target budget outside declared bounds')
    long = summary['32k']['assistant_targets']
    if not long or abs(long / total - spec['long_phase_target_fraction']) > spec['phase_target_fraction_tolerance']:
        raise ValueError('actual whole-record length-phase target mix differs')
    short = summary['32k']['stage_targets'].get('8k', 0)
    if abs(short / long - spec['long_phase_short_target_fraction']) > spec['short_target_fraction_tolerance']:
        raise ValueError('actual short-example target fraction differs')
    for rule in spec.get('share_constraints', []):
        phases = ('8k', '32k') if rule.get('phase', 'all') == 'all' else (rule['phase'],)
        if not set(phases) <= {'8k', '32k'}:
            raise ValueError('unknown share constraint phase')
        field = {'metadata_language': 'language', 'task': 'task', 'source': 'source'}[rule['field']]
        numerator = sum(summary[p][field + '_targets'].get(rule['value'], 0) for p in phases)
        denominator = sum(summary[p]['assistant_targets'] for p in phases)
        share = numerator / denominator if denominator else 0
        if ('min' in rule and share < fraction(rule['min'])) or ('max' in rule and share > fraction(rule['max'])):
            raise ValueError('actual whole-record language/task/source target share failed')


def materialize(source, allocations, out, spec, *, seed, enforce_constraints=True, rss_limit=1 << 30):
    validate_spec(spec)
    out = Path(out)
    if out.exists() or type(seed) is not int or not 0 <= seed < 1 << 63:
        raise ValueError('new immutable attempt and explicit integer seed required')
    info = {tuple(g[k] for k in ('stage', 'source', 'task', 'metadata_language')): g for g in group_supplies(source)}
    shared = Counter()
    seen_plans = set()
    for a in allocations:
        key = tuple(a[k] for k in ('stage', 'source', 'task', 'metadata_language'))
        if key not in info or a['phase'] not in ('8k', '32k') or (a['phase'] == '8k' and a['stage'] != '8k'):
            raise ValueError('unknown group or forbidden long record in short phase')
        if type(a['quota_targets']) is not int or a['quota_targets'] < 0 or (a['phase'], key) in seen_plans:
            raise ValueError('invalid or duplicate phase quota')
        seen_plans.add((a['phase'], key))
        shared[key] += a['quota_targets']
        if shared[key] > info[key]['available_targets']:
            raise ValueError('phase quotas reuse more targets than original supply')
    out.mkdir(parents=True)
    database = out / 'selected_records.sqlite'
    db = sqlite3.connect(database)
    db.execute('PRAGMA cache_size=-32768')
    db.execute('PRAGMA temp_store=FILE')
    db.execute('CREATE TABLE selections(phase TEXT, sample_id TEXT PRIMARY KEY, stage TEXT, source TEXT, task TEXT, language TEXT, reasoning INTEGER, cjk_band TEXT, license_cohort TEXT, assistant_targets INTEGER, serialized_tokens INTEGER, shuffle_key TEXT, source_record_sha256 TEXT, pack INTEGER, span_start INTEGER, span_end INTEGER)')
    source.create_function('selection_priority', 2, lambda identity, phase: priority(identity, phase, seed), deterministic=True)
    used = set()
    accounting = []
    try:
        for a in sorted(allocations, key=lambda a: (a['phase'] != '32k', a['stage'], a['source'], a['task'], a['metadata_language'])):
            key = tuple(a[k] for k in ('stage', 'source', 'task', 'metadata_language'))
            quota, amount, count = a['quota_targets'], 0, 0
            cursor = source.execute('SELECT ' + ','.join(FIELDS) + ' FROM candidates WHERE stage=? AND source=? AND task=? AND language=? ORDER BY selection_priority(sample_id,?),sample_id', (*key, a['phase']))
            for row in cursor:
                if quota - amount < info[key]['minimum_record_targets']:
                    break
                if row[0] in used or row[8] > quota - amount:
                    continue
                db.execute('INSERT INTO selections VALUES(' + ','.join('?' for _ in range(16)) + ')', (a['phase'], *row))
                used.add(row[0])
                amount += row[8]
                count += 1
                if len(used) % 1000 == 0:
                    db.commit()
                    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > rss_limit:
                        raise MemoryError('whole-record pilot selection exceeds RSS budget')
            accounting.append({k: v for k, v in {**a, 'actual_targets': amount, 'actual_rows': count}.items() if k != 'fractional_targets'})
        db.execute('CREATE INDEX phase_shuffle ON selections(phase,shuffle_key)')
        db.commit()
        # Independent source projection: selected metadata may never change
        # between original registry and the stage assignment.
        for row in db.execute('SELECT ' + ','.join(FIELDS) + ' FROM selections'):
            original = source.execute('SELECT ' + ','.join(FIELDS) + ' FROM candidates WHERE sample_id=?', (row[0],)).fetchone()
            if original is None or tuple(original) != tuple(row):
                raise ValueError('selected metadata/encoded locator differs from original registry')
        summary = summarize(db)
        if enforce_constraints:
            check_constraints(summary, spec)
    finally:
        db.close()
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > rss_limit:
        raise MemoryError('whole-record selection peak RSS exceeds budget')
    return {'status': 'SELECTED_EXPERIMENTAL_WHOLE_RECORD_PHASES_NOT_RECIPE_OR_RELEASE',
            'checked_at': datetime.now(timezone.utc).isoformat(), 'spec': spec, 'seed': seed,
            'selection_priority_domain': PRIORITY_DOMAIN, 'training_order': 'original independent parent shuffle_key, not selection priority',
            'summary': summary, 'allocation_accounting': accounting, 'cross_phase_duplicate_records': 0,
            'database': {'path': str(database), 'bytes': database.stat().st_size, 'sha256': sha(database)},
            'scope': 'Whole original SFT train records only, no repeats across phases and no metadata/encoded-span mutation. Actual token quotas and language/task/source/length checks; original record labels remain metadata-conditioned proxies, no model quality or frozen production recipe.'}


def main(args):
    os.nice(max(0, 15 - os.getpriority(os.PRIO_PROCESS, 0)))
    if any(os.environ.get(k) != v for k, v in [('CUDA_VISIBLE_DEVICES', ''), ('OMP_NUM_THREADS', '1'), ('OPENBLAS_NUM_THREADS', '1')]):
        raise ValueError('explicit CPU-only single-thread environment required')
    module_spec = importlib.util.spec_from_file_location('pilot_original_guard', ROOT / 'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
    guard = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(guard)
    config = json.loads(args.config.read_text())
    admission = guard.headroom(json.loads((ROOT / config['memory_config']).read_text()))
    if not admission['admitted']:
        raise RuntimeError('original raw16/effective32GiB guard refused pilot selection')
    scratch = Path(os.environ['YUFORMER_POSTTRAIN_SCRATCH']).resolve()
    if not args.out.resolve().is_relative_to(scratch) or args.out.is_symlink():
        raise ValueError('pilot selection requires declared local scratch output')
    import subprocess
    if subprocess.check_output(['stat', '-f', '-c', '%T', str(scratch)], text=True).strip() in ('nfs', 'nfs4', 'cifs', 'smb2'):
        raise ValueError('SQLite pilot output requires local filesystem')
    marker = Path(config['encoding_index_status'])
    index = json.loads(marker.read_text())
    if index['status'] != 'INDEXED_ORIGIN_AUDITED_SFT_TRAIN_RECORDS_NOT_RECIPE_OR_RELEASE':
        raise ValueError('complete origin-bound record index required')
    spec = next(s for s in config['variants'] if s['name'] == args.variant)
    pins = {str(p): sha(p) for p in [Path(__file__), ROOT / 'tools/closed_sqlite_input.py',
        ROOT / 'tools/plan_supervision_token_budget.py', args.config]}
    input_pins = {str(marker): sha(marker)}
    source = connect_closed_database(index['database']['path'], index['database']['sha256'], input_pins)
    try:
        groups = group_supplies(source)
        actual = source.execute('SELECT count(*),sum(assistant_targets) FROM candidates').fetchone()
        if tuple(actual) != (index['counts']['rows'], index['counts']['assistant_targets']):
            raise ValueError('source registry totals changed')
        result = materialize(source, quotas(groups, spec), args.out, spec, seed=config['seed'])
    finally:
        source.close()
    if any(sha(Path(p)) != digest for p, digest in {**pins, **input_pins}.items()):
        raise ValueError('pilot source or implementation changed before terminal marker')
    result.update(source_pins=pins, input_pins=input_pins, memory_admission=admission, final_recipe_frozen=False, final_data_release_issued=False)
    try:
        scipy_version = importlib.metadata.version('scipy')
    except importlib.metadata.PackageNotFoundError:
        scipy_version = None
    result['planner_environment'] = {'python': sys.version.split()[0], 'sqlite': sqlite3.sqlite_version, 'scipy': scipy_version}
    with (args.out / 'selection_status.json').open('x') as handle:
        handle.write(json.dumps(result, sort_keys=True, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'variant': spec['name'], 'summary': result['summary']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--out', required=True, type=Path)
    main(parser.parse_args())

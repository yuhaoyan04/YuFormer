#!/usr/bin/env python3
"""Fractional token-supply bounds, never a whole-record training recipe."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import warnings


SCALE = 1_000_000
KEYS = ('stage', 'source', 'task', 'metadata_language')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fraction(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('fraction must be a finite number in [0,1]')
    return float(value)


def supplies(profile):
    totals = defaultdict(int)
    by_cohort = defaultdict(int)
    for row in profile['groups']:
        if row['branch'] != 'sft' or row['split'] != 'train':
            continue
        if row['stage'] not in ('8k', '32k'):
            raise ValueError('unknown candidate length bucket')
        n = row['assistant_target_tokens']
        if type(n) is not int or n <= 0 or type(row['rows']) is not int or row['rows'] <= 0:
            raise ValueError('invalid candidate supervision supply')
        totals[tuple(row[k] for k in KEYS)] += n
        by_cohort[f"sft/{row['stage']}/train/{row['source']}"] += n
    expected = {k: v for k, v in profile['assistant_targets'].items() if k.startswith('sft/') and '/train/' in k}
    if not totals or dict(by_cohort) != expected:
        raise ValueError('profile groups do not reconcile with original source target totals')
    return [{**dict(zip(KEYS, key)), 'available_targets': n} for key, n in sorted(totals.items())]


def solve(groups, scenario):
    import numpy as np
    import scipy
    from scipy.optimize import OptimizeWarning, linprog
    long_share = fraction(scenario['long_phase_target_fraction'])
    replay = fraction(scenario['long_phase_short_target_fraction'])
    if not 0 < long_share < 1:
        raise ValueError('both phases must have a positive budget')
    for group in groups:
        if group['stage'] not in ('8k', '32k') or type(group['available_targets']) is not int or group['available_targets'] <= 0:
            raise ValueError('invalid supply group')
    if not groups:
        raise ValueError('empty supplies')
    # Short examples may go to either phase. A SINGLE capacity across both
    # allocations forbids counting their targets twice in this relaxation.
    variables = [(i, phase) for i, g in enumerate(groups) for phase in ('8k', '32k')
                 if g['stage'] == '8k' or phase == '32k']
    n = len(variables)
    ones = np.ones(n)
    long = np.array([phase == '32k' for _, phase in variables], dtype=float)
    short_in_long = np.array([phase == '32k' and groups[i]['stage'] == '8k' for i, phase in variables], dtype=float)
    eq = [long - long_share * ones, short_in_long - replay * long]
    ub, rhs, names = [], [], []
    for i, group in enumerate(groups):
        ub.append(np.array([j == i for j, _ in variables], dtype=float))
        rhs.append(group['available_targets'] / SCALE)
        names.append('supply/' + str(i))
    for rule in scenario.get('share_constraints', []):
        field = rule['field']
        if field not in KEYS or field == 'stage':
            raise ValueError('unsupported share field')
        phase = rule.get('phase', 'all')
        if phase not in ('all', '8k', '32k'):
            raise ValueError('unknown constraint phase')
        scope = np.array([phase == 'all' or p == phase for _, p in variables], dtype=float)
        matches = np.array([groups[i][field] == rule['value'] for i, _ in variables], dtype=float) * scope
        if 'min' not in rule and 'max' not in rule:
            raise ValueError('share constraint has no bound')
        if 'min' in rule and 'max' in rule and fraction(rule['min']) > fraction(rule['max']):
            raise ValueError('reversed share bounds')
        if 'min' in rule:
            ub.append(fraction(rule['min']) * scope - matches)
            rhs.append(0.)
            names.append(f'min/{phase}/{field}/{rule["value"]}')
        if 'max' in rule:
            ub.append(matches - fraction(rule['max']) * scope)
            rhs.append(0.)
            names.append(f'max/{phase}/{field}/{rule["value"]}')
    # HiGHS receives threads=1 explicitly; SciPy reports forwarded options as
    # OptimizeWarning. Suppress only that specific acknowledgement.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message="Unrecognized options detected:.*threads.*", category=OptimizeWarning)
        result = linprog(-ones, A_ub=np.array(ub), b_ub=np.array(rhs),
                         A_eq=np.array(eq), b_eq=np.zeros(len(eq)), bounds=(0, None),
                         method='highs-ds', options={'threads': 1, 'time_limit': 30})
    if not result.success:
        raise RuntimeError('fractional solver failed: ' + str(result.status) + ' ' + str(result.message))
    x = result.x
    capacity_error = float(np.max(np.array(ub) @ x - rhs))
    equality_error = float(np.max(np.abs(np.array(eq) @ x)))
    if not np.all(np.isfinite(x)) or float(np.min(x)) < -1e-7 or max(capacity_error, equality_error) > 1e-7:
        raise ValueError('independent constraint residual check failed')
    total = float(sum(x) * SCALE)
    allocations = [{**groups[i], 'phase': phase, 'fractional_targets': float(v * SCALE)}
                   for (i, phase), v in zip(variables, x) if v > 1e-9]
    return {'name': scenario['name'], 'status': 'FRACTIONAL_UPPER_BOUND_NOT_WHOLE_RECORD_FEASIBILITY',
            'maximum_total_assistant_targets': total, 'phase_targets': {
                phase: float(sum(v for (_, p), v in zip(variables, x) if p == phase) * SCALE)
                for phase in ('8k', '32k')},
            'long_phase_short_targets': float(short_in_long @ x * SCALE),
            'maximum_constraint_violation_targets': max(0., capacity_error, equality_error) * SCALE,
            'allocations': allocations, 'scenario': scenario, 'scipy_version': scipy.__version__,
            'solver': 'highs-ds, threads=1, time_limit=30s',
            'scope': 'Continuous allocations within metadata groups; no repeats across phases. Can divide conversations and ignores intra-group quality. Upper bound only, not an executable recipe, exact language/thinking-token fraction or a quality optimum.'}


def main(args):
    os.nice(max(0, 15 - os.getpriority(os.PRIO_PROCESS, 0)))
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('OMP_NUM_THREADS') != '1' or os.environ.get('OPENBLAS_NUM_THREADS') != '1':
        raise ValueError('CPU-only single-thread environment required')
    profile = json.loads(args.profile.read_text())
    checks = json.loads(args.checks.read_text())
    if sha(args.profile) != checks['evidence']['profile']['sha256'] or checks.get('final_data_release_issued') is not False:
        raise ValueError('diagnostic profile/checks binding mismatch')
    config = json.loads(args.config.read_text())
    groups = supplies(profile)
    results = [solve(groups, scenario) for scenario in config['scenarios']]
    value = {'status': 'DIAGNOSTIC_FRACTIONAL_SUPERVISION_SUPPLY_BOUNDS_NOT_RECIPE_OR_RELEASE',
             'checked_at': datetime.now(timezone.utc).isoformat(), 'groups': len(groups),
             'available_assistant_targets': sum(g['available_targets'] for g in groups),
             'source_pins': {str(p): sha(p) for p in [Path(__file__), args.profile, args.checks, args.config]},
             'results': results, 'final_recipe_frozen': False, 'final_data_release_issued': False,
             'algorithm_reference': 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html'}
    with args.out.open('x') as handle:
        handle.write(json.dumps(value, sort_keys=True, indent=2) + '\n')
    print(json.dumps({'status': value['status'], 'bounds': {r['name']: r['maximum_total_assistant_targets'] for r in results}}, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('profile', 'checks', 'config', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    main(parser.parse_args())

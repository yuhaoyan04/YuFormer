import copy
import hashlib
import importlib.util
from pathlib import Path
import sqlite3

import pytest

spec = importlib.util.spec_from_file_location('record_selection', Path(__file__).resolve().parents[1] / 'select_sft_pilot_records.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.fixture
def source():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE candidates(sample_id TEXT PRIMARY KEY, stage TEXT, source TEXT, task TEXT, language TEXT, reasoning INTEGER, cjk_band TEXT, license_cohort TEXT, assistant_targets INTEGER, serialized_tokens INTEGER, shuffle_key TEXT, source_record_sha256 TEXT, pack INTEGER, span_start INTEGER, span_end INTEGER)')
    for stage_index, stage in enumerate(('8k', '32k')):
        for i in range(40):
            n = stage_index * 40 + i
            identity = hashlib.sha256(str(n).encode()).hexdigest()
            db.execute('INSERT INTO candidates VALUES(' + ','.join('?' for _ in range(15)) + ')',
                (identity, stage, 'a' if i % 2 else 'b', 'code' if i % 2 else 'math',
                 'zh' if i % 2 else 'en_or_other', 0, 'fixture_band', 'MIT', 10, 20,
                 f'{79-n:064x}', identity, i, 0, 20))
    db.commit()
    yield db
    db.close()


@pytest.fixture
def policy():
    return dict(name='toy', mode='natural_bucket_proportions', target_budget=400,
        long_phase_target_fraction=.5, long_phase_short_target_fraction=.5,
        minimum_budget_fill_fraction=.99, phase_target_fraction_tolerance=.001,
        short_target_fraction_tolerance=.001)


def selected(path):
    with sqlite3.connect(path / 'selected_records.sqlite') as db:
        return set(db.execute('SELECT phase,sample_id FROM selections'))


def test_whole_records_shared_capacity_and_actual_target_counts(source, policy, tmp_path):
    plan = m.quotas(m.group_supplies(source), policy)
    result = m.materialize(source, plan, tmp_path / 'out', policy, seed=17)
    assert result['summary']['8k']['assistant_targets'] == 200
    assert result['summary']['32k']['assistant_targets'] == 200
    assert result['summary']['32k']['stage_targets']['8k'] == 100
    rows = selected(tmp_path / 'out')
    a = {identity for phase, identity in rows if phase == '8k'}
    b = {identity for phase, identity in rows if phase == '32k'}
    assert not a & b and len(rows) == 40


def test_selection_is_reproducible_and_seed_controls_it(source, policy, tmp_path):
    plan = m.quotas(m.group_supplies(source), policy)
    for name, seed in [('a', 17), ('b', 17), ('c', 29)]:
        m.materialize(source, plan, tmp_path / name, policy, seed=seed)
    assert selected(tmp_path / 'a') == selected(tmp_path / 'b')
    assert selected(tmp_path / 'a') != selected(tmp_path / 'c')


def test_selection_does_not_reuse_training_shuffle_rank(source, policy, tmp_path):
    plan = m.quotas(m.group_supplies(source), policy)
    m.materialize(source, plan, tmp_path / 'a', policy, seed=17)
    for i, (identity,) in enumerate(source.execute('SELECT sample_id FROM candidates ORDER BY sample_id').fetchall()):
        source.execute('UPDATE candidates SET shuffle_key=? WHERE sample_id=?', (f'{i:064x}', identity))
    m.materialize(source, plan, tmp_path / 'b', policy, seed=17)
    assert selected(tmp_path / 'a') == selected(tmp_path / 'b')


def test_actual_language_floor_is_not_waived(source, policy, tmp_path):
    plan = m.quotas(m.group_supplies(source), policy)
    policy['share_constraints'] = [dict(field='metadata_language', value='zh', phase='32k', min=.9)]
    with pytest.raises(ValueError, match='target share failed'):
        m.materialize(source, plan, tmp_path / 'out', policy, seed=17)


def test_long_record_cannot_enter_short_phase(source, policy, tmp_path):
    plan = m.quotas(m.group_supplies(source), policy)
    item = next(p for p in plan if p['stage'] == '32k')
    item['phase'] = '8k'
    with pytest.raises(ValueError, match='forbidden long'):
        m.materialize(source, plan, tmp_path / 'out', policy, seed=17)


def test_shared_group_cannot_be_overallocated_across_phases(source, policy, tmp_path):
    plan = m.quotas(m.group_supplies(source), policy)
    for item in plan:
        if item['stage'] == '8k':
            item['quota_targets'] = item['available_targets']
    with pytest.raises(ValueError, match='reuse more targets'):
        m.materialize(source, plan, tmp_path / 'out', policy, seed=17)


def test_duplicate_phase_quota_refused(source, policy, tmp_path):
    plan = m.quotas(m.group_supplies(source), policy)
    plan.append(dict(plan[0]))
    with pytest.raises(ValueError, match='duplicate phase quota'):
        m.materialize(source, plan, tmp_path / 'out', policy, seed=17)


def test_budget_and_phase_failures_are_not_silently_accepted(source, policy, tmp_path):
    result = m.materialize(source, m.quotas(m.group_supplies(source), policy), tmp_path / 'out', policy, seed=17)
    for key, value in [('target_budget', 1000), ('long_phase_target_fraction', .8), ('long_phase_short_target_fraction', .1)]:
        changed = dict(policy)
        changed[key] = value
        with pytest.raises(ValueError):
            m.check_constraints(result['summary'], changed)


@pytest.mark.parametrize('value', [0, -1, True, 1.5])
def test_bad_target_budgets_refused(source, policy, value):
    policy['target_budget'] = value
    with pytest.raises(ValueError):
        m.quotas(m.group_supplies(source), policy)


def test_rss_and_existing_output_refused(source, policy, tmp_path):
    plan = m.quotas(m.group_supplies(source), policy)
    with pytest.raises(MemoryError):
        m.materialize(source, plan, tmp_path / 'out', policy, seed=17, rss_limit=0)
    with pytest.raises(ValueError, match='immutable'):
        m.materialize(source, plan, tmp_path / 'out', policy, seed=17)


def test_joint_solver_refuses_unavailable_task_floor(source, policy):
    policy.update(mode='joint_fractional_supply_then_whole_records', minimum_share_guard_margin=.005,
                  maximum_share_guard_margin=.01, share_constraints=[dict(field='task', value='absent', min=.1)])
    with pytest.raises(ValueError, match='cannot support'):
        m.quotas(m.group_supplies(source), policy)


@pytest.mark.parametrize('field,value', [('phase_target_fraction_tolerance', float('nan')),
    ('short_target_fraction_tolerance', float('inf')), ('minimum_budget_fill_fraction', True),
    ('phase_target_fraction_tolerance', True)])
def test_invalid_tolerances_cannot_silently_disable_mixture_gate(source, policy, field, value):
    policy[field] = value
    with pytest.raises(ValueError):
        m.quotas(m.group_supplies(source), policy)


def test_unknown_constraint_field_is_refused_before_selection(source, policy):
    policy['share_constraints'] = [dict(field='typo', value='zh', min=.1)]
    with pytest.raises(ValueError, match='field/phase'):
        m.quotas(m.group_supplies(source), policy)

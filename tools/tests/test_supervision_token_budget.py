import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('token_bounds', Path(__file__).resolve().parents[1] / 'plan_supervision_token_budget.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def g(stage, n, lang='en', task='math', source='a'):
    return dict(stage=stage, available_targets=n, metadata_language=lang, task=task, source=source)


def scenario(**overrides):
    return dict(name='toy', long_phase_target_fraction=.5, long_phase_short_target_fraction=.25, **overrides)


def test_shared_capacity_prevents_reusing_short_supply():
    r = m.solve([g('8k', 100), g('32k', 100)], scenario())
    assert r['maximum_total_assistant_targets'] == pytest.approx(160)
    assert r['long_phase_short_targets'] == pytest.approx(20)
    assert sum(a['fractional_targets'] for a in r['allocations'] if a['stage'] == '8k') == pytest.approx(100)


def test_long_records_never_allocated_to_short_phase():
    r = m.solve([g('8k', 100), g('32k', 1000)], scenario())
    assert all(a['phase'] == '32k' for a in r['allocations'] if a['stage'] == '32k')


def test_joint_disjoint_category_floors_can_have_only_zero_budget():
    rules = [dict(field='metadata_language', value='zh', min=.6), dict(field='task', value='code', min=.6)]
    r = m.solve([g('8k', 100, lang='zh'), g('8k', 100, task='code'),
                 g('32k', 100, lang='zh'), g('32k', 100, task='code')], scenario(share_constraints=rules))
    assert r['maximum_total_assistant_targets'] == pytest.approx(0)


def test_each_phase_language_floor_limits_long_stage_independently():
    rules = [dict(phase=p, field='metadata_language', value='zh', min=.1) for p in ('8k', '32k')]
    r = m.solve([g('8k', 100, lang='zh'), g('32k', 1000)], scenario(share_constraints=rules))
    assert r['maximum_total_assistant_targets'] == pytest.approx(160)
    assert r['maximum_constraint_violation_targets'] < .01


@pytest.mark.parametrize('value', [True, float('nan'), float('inf'), -.1, 1.1, '0.5'])
def test_bad_fractions_refused(value):
    with pytest.raises(ValueError):
        m.solve([g('8k', 100)], dict(name='bad', long_phase_target_fraction=value, long_phase_short_target_fraction=.25))


def test_profile_reconciliation_excludes_rl_and_heldout():
    row = dict(branch='sft', split='train', stage='8k', source='a', task='math', metadata_language='zh', rows=1, assistant_target_tokens=3_000_000_000)
    profile = {'groups': [row, {**row, 'branch': 'rl'}, {**row, 'split': 'test'}],
               'assistant_targets': {'sft/8k/train/a': 3_000_000_000, 'rl/initial8k/train/a': 0, 'sft/8k/test/a': 3_000_000_000}}
    assert m.supplies(profile)[0]['available_targets'] == 3_000_000_000
    profile['assistant_targets']['sft/8k/train/a'] -= 1
    with pytest.raises(ValueError, match='reconcile'):
        m.supplies(profile)


@pytest.mark.parametrize('rule', [dict(field='split', value='test', min=.1), dict(field='source', value='a', min=.9, max=.5), dict(field='task', value='math', phase='16k', min=.1)])
def test_invalid_rules_refused(rule):
    with pytest.raises(ValueError):
        m.solve([g('8k', 100)], scenario(share_constraints=[rule]))

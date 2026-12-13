"""NOT RUN: audit/training numerical contract regression cases."""
import math
import torch

from yuformer_rl.diagnostics import audit_rollouts
from yuformer_rl.objectives import grouped_advantages


def rows(values):
    return [{"prompt_id":"p", "rollout_id":f"r{i}", "reward":value,
             "response_tokens":1, "truncated":False}
            for i,value in enumerate(values)]


def test_default_boundary_matches_training_std_epsilon_not_variance_epsilon():
    diagnostics = audit_rollouts(rows([0.0, 1e-7]), expected_group_size=2,
                                 max_response_tokens=4)
    _, training_eligible = grouped_advantages(torch.tensor([0.0, 1e-7]), group_size=2)
    assert training_eligible.tolist() == [True, True]
    assert diagnostics["status"] == "PASS"
    assert diagnostics["eligible_groups"] == 1
    # Backward-compatible field remains a variance-threshold description.
    assert diagnostics["zero_variance_groups"] == 1
    assert diagnostics["variance_diagnostic_groups"] == 1


def test_legacy_variance_epsilon_does_not_change_training_eligibility():
    default = audit_rollouts(rows([0.0, 1e-7]), expected_group_size=2,
                             max_response_tokens=4)
    changed_description = audit_rollouts(rows([0.0, 1e-7]), expected_group_size=2,
                                         max_response_tokens=4, variance_epsilon=0.0)
    assert default["eligible_prompt_ids"] == changed_description["eligible_prompt_ids"] == ["p"]
    assert default["zero_variance_groups"] == 1
    assert changed_description["zero_variance_groups"] == 0


def test_float64_spread_collapsed_by_float32_is_not_training_eligible():
    result = audit_rollouts(rows([1e10, 1e10 + 1.0]), expected_group_size=2,
                            max_response_tokens=4)
    _, eligible = grouped_advantages(torch.tensor([1e10, 1e10 + 1.0]), group_size=2)
    assert eligible.tolist() == [False, False]
    assert result["eligible_groups"] == 0
    assert result["numeric_invalid_groups"] == 0
    assert result["status"] == "FAIL"


def test_float32_overflow_is_structured_fail_before_descriptive_statistics():
    result = audit_rollouts(rows([1e200, -1e200]), expected_group_size=2,
                            max_response_tokens=4)
    assert result["status"] == "FAIL"
    assert result["eligible_groups"] == 0
    assert result["numeric_invalid_groups"] == 1
    group = result["group_diagnostics"][0]
    assert group["objective_status"] == "NUMERIC_INVALID"
    assert group["reward_mean"] is None and group["reward_variance"] is None
    assert result["reward"]["mean"] is None
    assert any("training objective" in e for item in result["errors"] for e in item["errors"])


def test_ordinary_mixed_constant_and_incomplete_groups():
    records = rows([0.0, 1.0]) + [
        {"prompt_id":"constant", "rollout_id":"c0", "reward":0.0,
         "response_tokens":1},
        {"prompt_id":"constant", "rollout_id":"c1", "reward":0.0,
         "response_tokens":1},
        {"prompt_id":"constant-one", "rollout_id":"o0", "reward":1.0,
         "response_tokens":1},
        {"prompt_id":"constant-one", "rollout_id":"o1", "reward":1.0,
         "response_tokens":1},
        {"prompt_id":"incomplete", "rollout_id":"i0", "reward":1.0,
         "response_tokens":1},
    ]
    result = audit_rollouts(records, expected_group_size=2, max_response_tokens=4)
    assert result["eligible_prompt_ids"] == ["p"]
    assert result["all_one_groups"] == 2  # includes the incomplete singleton group
    assert result["status"] == "FAIL"
    assert any(item.get("objective_status") == "INCOMPLETE"
               for item in result["group_diagnostics"])


def test_huge_json_integer_numeric_fields_fail_closed_and_remain_strict_json():
    import json

    huge = 10 ** 1000
    for field in ("reward", "kl", "importance_ratio"):
        records = rows([0.0, 1.0])
        records[0][field] = huge
        parsed = json.loads(json.dumps(records, allow_nan=False))
        result = audit_rollouts(parsed, expected_group_size=2, max_response_tokens=4)
        assert result["status"] == "FAIL"
        assert any(field in error for item in result["errors"] for error in item["errors"])
        json.dumps(result, allow_nan=False)



# Independent root regressions first reproduced against the frozen baseline.
import json
import unittest
import torch
from yuformer_rl.diagnostics import audit_rollouts
from yuformer_rl.objectives import grouped_advantages


def audit(values):
    records = [{'prompt_id': 'synthetic-p', 'rollout_id': f'synthetic-r{i}',
                'reward': value, 'response_tokens': 1, 'truncated': False}
               for i, value in enumerate(values)]
    return audit_rollouts(records, expected_group_size=2, max_response_tokens=4)


class RootEligibilityContract(unittest.TestCase):
    def test_small_but_trainable_spread_is_eligible(self):
        values = [0.0, 1e-7]
        _, mask = grouped_advantages(torch.tensor(values), group_size=2)
        self.assertTrue(bool(mask.all()))
        self.assertEqual(audit(values)['eligible_groups'], 1)

    def test_float32_collapsed_spread_is_ineligible(self):
        values = [1e10, 1e10 + 1]
        _, mask = grouped_advantages(torch.tensor(values), group_size=2)
        self.assertFalse(bool(mask.any()))
        self.assertEqual(audit(values)['eligible_groups'], 0)

    def test_finite_double_beyond_float32_yields_structured_rejection(self):
        report = audit([1e200, -1e200])
        self.assertEqual(report['status'], 'FAIL')
        self.assertEqual(report['eligible_groups'], 0)
        json.dumps(report, allow_nan=False)

    def test_ordinary_binary_positive_is_preserved(self):
        report = audit([0.0, 1.0])
        self.assertEqual(report['status'], 'PASS')
        self.assertEqual(report['eligible_groups'], 1)

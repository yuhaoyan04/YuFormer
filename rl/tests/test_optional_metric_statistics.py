import json
import math
import statistics
import unittest
from yuformer_rl.diagnostics import audit_rollouts


def audited(field, values):
    records = [{'prompt_id': 'known-synthetic-p', 'rollout_id': f'known-synthetic-r{i}',
                'reward': float(i % 2), 'response_tokens': 1, field: value}
               for i, value in enumerate(values)]
    return audit_rollouts(records, expected_group_size=len(values), max_response_tokens=4)


class RootOptionalMetricStats(unittest.TestCase):
    def assert_mean(self, field, values, expected):
        report = audited(field, values)
        self.assertEqual(report['status'], 'PASS')
        self.assertEqual(report['eligible_groups'], 1)
        self.assertEqual(report[field]['mean'], expected)
        json.dumps(report, allow_nan=False)

    def test_large_positive_finite_means_do_not_overflow_intermediate_sum(self):
        for field in ('kl', 'importance_ratio'):
            with self.subTest(field=field):
                self.assert_mean(field, [1e308, 1e308], 1e308)

    def test_large_signed_cancellation_mean_remains_zero(self):
        maximum = float.fromhex('0x1.fffffffffffffp+1023')
        self.assert_mean('kl', [maximum, maximum, -maximum, -maximum], 0.0)

    def test_smallest_subnormal_mean_is_preserved(self):
        tiny = float.fromhex('0x0.0000000000001p-1022')
        self.assertGreater(tiny, 0)
        self.assert_mean('kl', [tiny, tiny], tiny)

    def test_ordinary_metrics_match_existing_fmean(self):
        values = [0.2, 0.3, 0.4, 0.5]
        for field in ('kl', 'importance_ratio'):
            with self.subTest(field=field):
                self.assert_mean(field, values, statistics.fmean(values))

    def test_largest_finite_metric_yields_strict_JSON(self):
        maximum = float.fromhex('0x1.fffffffffffffp+1023')
        for field in ('kl', 'importance_ratio'):
            with self.subTest(field=field):
                self.assert_mean(field, [maximum, maximum], maximum)

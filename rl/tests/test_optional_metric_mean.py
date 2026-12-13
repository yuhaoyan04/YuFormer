"""NOT RUN: focused finite-mean fallback and audit summary cases."""
import math
import statistics

from yuformer_rl.diagnostics import _finite_fmean, audit_rollouts


def test_smallest_subnormal_is_preserved_on_normal_fmean_path():
    tiny = 5e-324
    assert _finite_fmean([tiny, tiny]) == tiny


def test_overflow_fallback_cancels_ordered_large_positive_and_negative_values():
    maximum = 1.7976931348623157e308
    values = [maximum, maximum, -maximum, -maximum]
    assert _finite_fmean(values) == 0.0


def test_ordinary_mean_matches_existing_statistics_fmean():
    values = [0.1, 0.3, 0.9]
    assert _finite_fmean(values) == statistics.fmean(values)
    assert math.isclose(_finite_fmean(values), 0.43333333333333335)


def test_audit_optional_metric_summary_uses_fallback_and_serializes_strictly():
    maximum = 1.7976931348623157e308
    records = [
        {"prompt_id":"p", "rollout_id":"r0", "reward":0.0,
         "response_tokens":1, "kl":maximum},
        {"prompt_id":"p", "rollout_id":"r1", "reward":1.0,
         "response_tokens":1, "kl":maximum},
    ]
    report = audit_rollouts(records, expected_group_size=2, max_response_tokens=4)
    assert report["status"] == "PASS"
    assert report["kl"]["mean"] == maximum
    import json
    json.dumps(report, allow_nan=False)

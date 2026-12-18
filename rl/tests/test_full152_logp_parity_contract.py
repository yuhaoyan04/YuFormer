import math
import pytest

from yuformer_rl_ext.full152_native_callbacks import _behavior_logp_abs_errors


def test_behavior_logp_parity_uses_absolute_error_and_fails_closed_nonfinite():
    errors = _behavior_logp_abs_errors((-10.0, -1.0), (-9.995, -1.01))
    assert errors == pytest.approx((0.005, 0.01))
    assert max(errors) <= 0.05 and sum(errors) / len(errors) <= 0.01
    too_large = _behavior_logp_abs_errors((-10.0,), (-9.949,))
    assert max(too_large) > 0.05
    assert math.isinf(_behavior_logp_abs_errors((float("nan"),), (0.0,))[0])
    assert math.isinf(_behavior_logp_abs_errors((1.0,), ())[0])

"""Synthetic version-binding tests; run only in a separately approved overlay."""

from yuformer_sft.reward_sources import effective_tests_sha256


def test_literal_grader_v1_and_v2_are_distinct_and_old_bundle_does_not_match_v2():
    base = {"assertions": ["assert f(1) == 2"], "setup": ""}
    v1 = {"kind": "isolated_python_literal_calls_v1", **base}
    v2 = {"kind": "isolated_python_literal_calls_v2", **base}
    assert effective_tests_sha256(v1) != effective_tests_sha256(v2)


def test_v2_bundle_identity_changes_with_v2_assertions_and_setup():
    v2 = {"kind": "isolated_python_literal_calls_v2",
          "assertions": ["assert f(1) == 2"], "setup": ""}
    assert effective_tests_sha256(v2) != effective_tests_sha256({
        **v2, "assertions": ["assert f(1) == 3"]})
    assert effective_tests_sha256(v2) != effective_tests_sha256({**v2, "setup": "OFFSET=1"})


def test_historical_literal_passes_are_not_selectable_as_candidate_variants():
    import pytest
    from yuformer_sft.reward_sources import validate_candidate_reward_variants
    for kind in ("isolated_python_literal_calls_v1", "isolated_python_literal_calls_v2"):
        bundle={"kind":kind,"assertions":["assert f(1)==2"],"setup":""}
        with pytest.raises(ValueError,match="literal-call reward is blocked"):
            validate_candidate_reward_variants({"metadata":{"reward_contract":{"grader":kind,"calibration":{"status":"PASS_GOLD_AND_THREE_NEGATIVE_CONTROLS"}}}},bundle)

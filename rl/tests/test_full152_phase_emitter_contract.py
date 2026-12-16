"""Synthetic metadata tests for the same builders and validators used at runtime."""
import hashlib
import json

import pytest

from yuformer_rl_ext import full152_native_phases as phases


def _head(*, epoch, revision, actor_sha):
    from yuformer_rl.durable_rollouts import digest

    value = {
        "run_id": "synthetic-run",
        "trainer_incarnation": "synthetic-trainer",
        "journal_epoch": epoch,
        "policy_revision": revision,
        "actor_weight_sha256": actor_sha,
        "model_config_sha256": "b" * 64,
        "sampler_contract_sha256": "c" * 64,
    }
    value["policy_head_sha256"] = digest(value)
    return value


def _parity(maximum=0.02, mean=0.005):
    return {
        "per_rank_max_abs": [maximum] * 8,
        "per_rank_mean_abs": [mean] * 8,
        "max_abs": maximum,
        "mean_abs": mean,
    }


def _filter_counts():
    return {
        "window_id": "synthetic-window",
        "window_state": "DURABLE_COMMITTED",
        "candidate_groups": 39,
        "accepted_groups": 8,
        "replacement_requests": 31,
        "filtered_low_spread": 31,
        "numeric_invalid": 0,
        "dispositions": {"WINDOW_RESERVED": 8, "FILTERED_LOW_SPREAD": 31},
        "counts_source": "schema4-dispatch_groups-and-window",
    }


def _processes(start):
    return [{"pid": start + i, "start_ticks": 10000 + start + i} for i in range(8)]


def _step1(tmp_path):
    root = tmp_path / "attempt"
    baseline = _head(epoch=4, revision=0, actor_sha="a" * 64)
    policy1 = _head(epoch=4, revision=1, actor_sha="d" * 64)
    recipe = {"weight_decay_by_group": [0.0], "fixture": "metadata-only"}
    recipe_sha = phases._sha(phases._canonical(recipe))
    prefix = phases._make_step1_prefix(
        run_root=str(root), origin_manifest_sha256="e" * 64,
        recipe_identity=recipe, recipe_identity_sha256=recipe_sha,
        baseline_policy_head=baseline, policy_head=policy1,
        step1_manifest_sha256="f" * 64, worker_process_identities=_processes(100),
        trainer_step=1, scheduler_clock=1, action_tokens_seen_global=130,
        actual_model_parameter_count=phases._EXPECTED_FULL_PARAMETERS,
        dispatch_filter_counts=_filter_counts(), behavior_logp_parity=_parity(),
    )
    path = tmp_path / "step1-prefix.json"
    raw = json.dumps(prefix, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    path.write_bytes(raw)
    loaded, prefix_sha = phases.read_step1_prefix(path, run_root=str(root))
    assert loaded == prefix
    assert prefix_sha == hashlib.sha256(raw).hexdigest()
    return root, loaded, prefix_sha, recipe, recipe_sha, policy1


def _step2(tmp_path):
    root, prefix, prefix_sha, recipe, recipe_sha, policy1 = _step1(tmp_path)
    precontinue = _head(epoch=5, revision=1, actor_sha="d" * 64)
    policy2 = _head(epoch=5, revision=2, actor_sha="9" * 64)
    result = phases._make_step2_result(
        prefix=prefix, prefix_sha256=prefix_sha,
        actual_model_parameter_count=phases._EXPECTED_FULL_PARAMETERS,
        step2_checkpoint_manifest_sha256="7" * 64,
        recipe_identity=recipe, recipe_identity_sha256=recipe_sha,
        policy_head=policy2, pre_continue_policy_head=precontinue,
        worker_process_identities=_processes(200),
        dispatch_filter_counts=_filter_counts(), behavior_logp_parity=_parity(),
        weight_decay_by_group=[0.0], scheduler_clock=2,
        action_tokens_seen_global=280,
    )
    path = tmp_path / "step2-result.json"
    path.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    loaded, _ = phases._read_bounded_json(path)
    assert phases.validate_step2_result(prefix, prefix_sha, loaded) == result
    return prefix, prefix_sha, result


def test_actual_step1_builder_serializes_and_roundtrips_through_prefix_validator(tmp_path):
    _step1(tmp_path)


def test_actual_step2_builder_serializes_and_roundtrips_through_step2_validator(tmp_path):
    _, _, result = _step2(tmp_path)
    assert "behavior_logp_parity" in result
    assert result["action_tokens_seen_global"] == 280


def test_step2_exact_schema_rejects_missing_parity_and_unknown_keys(tmp_path):
    prefix, prefix_sha, result = _step2(tmp_path)
    missing = dict(result)
    missing.pop("behavior_logp_parity")
    with pytest.raises(ValueError):
        phases.validate_step2_result(prefix, prefix_sha, missing)
    extra = {**result, "unreviewed": True}
    with pytest.raises(ValueError):
        phases.validate_step2_result(prefix, prefix_sha, extra)


@pytest.mark.parametrize("summary", [
    {"per_rank_max_abs": [0.01] * 7, "per_rank_mean_abs": [0.001] * 8,
     "max_abs": 0.01, "mean_abs": 0.001},
    {"per_rank_max_abs": [0.02] * 8, "per_rank_mean_abs": [0.02] + [0.001] * 7,
     "max_abs": 0.02, "mean_abs": 0.003375},
    {"per_rank_max_abs": [0.02] * 8, "per_rank_mean_abs": [0.001] * 8,
     "max_abs": 0.02, "mean_abs": 0.001, "extra": 1},
    {"per_rank_max_abs": [0.02] * 8, "per_rank_mean_abs": [True] + [0.001] * 7,
     "max_abs": 0.02, "mean_abs": 0.001},
    {"per_rank_max_abs": [0.005] + [0.02] * 7,
     "per_rank_mean_abs": [0.009] + [0.001] * 7,
     "max_abs": 0.02, "mean_abs": 0.002},
    {"per_rank_max_abs": [0.02] * 8, "per_rank_mean_abs": [float("nan")] + [0.001] * 7,
     "max_abs": 0.02, "mean_abs": 0.001},
    {"per_rank_max_abs": [0.06] + [0.02] * 7, "per_rank_mean_abs": [0.001] * 8,
     "max_abs": 0.06, "mean_abs": 0.001},
])
def test_parity_gate_rejects_bad_rank_count_spread_types_and_threshold(summary):
    assert not phases._valid_behavior_logp_parity(summary)


def test_step2_action_counter_must_be_typed_and_advance(tmp_path):
    prefix, prefix_sha, result = _step2(tmp_path)
    for bad in (prefix["action_tokens_seen_global"], True, 0, -1):
        changed = {**result, "action_tokens_seen_global": bad}
        with pytest.raises(ValueError):
            phases.validate_step2_result(prefix, prefix_sha, changed)


def test_step1_validator_rejects_per_rank_parity_outlier(tmp_path):
    root, prefix, _prefix_sha, _recipe, _recipe_sha, _policy1 = _step1(tmp_path)
    changed = dict(prefix)
    changed["behavior_logp_parity"] = _parity()
    changed["behavior_logp_parity"]["per_rank_mean_abs"] = [0.02] + [0.001] * 7
    changed["behavior_logp_parity"]["mean_abs"] = 0.003375
    with pytest.raises(ValueError):
        phases._prefix_document(changed, run_root=str(root))


def test_rank_counter_vector_requires_eight_equal_positive_exact_ints():
    assert phases._validated_action_counter_rows([101] * 8, greater_than=100) == 101
    assert phases._validated_action_counter_rows([101] * 8, equals=101) == 101
    for bad in ([101] * 7, [101] * 7 + [102], [101] * 7 + [True], [0] * 8):
        with pytest.raises(ValueError):
            phases._validated_action_counter_rows(bad)
    with pytest.raises(ValueError):
        phases._validated_action_counter_rows([100] * 8, greater_than=100)
    with pytest.raises(ValueError):
        phases._validated_action_counter_rows([100] * 8, equals=101)

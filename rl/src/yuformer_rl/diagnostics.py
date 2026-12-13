"""Fail-closed diagnostics for grouped RLVR rollouts."""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any, Iterable

from .objectives import classify_reward_group


def _finite_numeric_float(value: Any) -> float | None:
    """Return a finite float for accepted numeric inputs, else None.

    Python JSON integers can be arbitrarily large; float(value) may raise
    OverflowError even though the original integer is a valid JSON number.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def _quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _finite_fmean(values: list[float]) -> float | None:
    """Use the normal fast path, with exact-ratio fallback on sum overflow."""
    if not values:
        return None
    try:
        return statistics.fmean(values)
    except OverflowError:
        # statistics.mean uses exact ratios for floats before converting the
        # final mean, so finite inputs such as [max, max, -max, -max] cancel
        # without overflowing an intermediate floating-point sum.
        return statistics.mean(values)


def _summary(values: list[float]) -> dict[str, float | None]:
    return {
        "min": min(values) if values else None,
        "mean": _finite_fmean(values),
        "p50": _quantile(values, 0.5),
        "p95": _quantile(values, 0.95),
        "max": max(values) if values else None,
    }


def _sampling_group_identity(group: Iterable[Any]) -> tuple[str, ...]:
    if not isinstance(group, (list, tuple)) or not group:
        raise ValueError("sampling metrics require nonempty complete groups")
    ids = [row.rollout_id for row in group]
    prompt_ids = [row.prompt_id for row in group]
    if (any(type(value) is not str or not value for value in ids)
            or any(type(value) is not str or not value for value in prompt_ids)):
        raise ValueError("sampling metric group has invalid prompt or rollout IDs")
    versions = {(row.policy_version, row.weight_sha256) for row in group}
    if len(set(ids)) != len(ids) or len(set(prompt_ids)) != 1 or len(versions) != 1:
        raise ValueError("sampling metric group mixes prompt/policy identity or duplicates rollout IDs")
    return tuple(sorted(ids))


class SamplingDistributionAccumulator:
    """Count complete scored groups, retaining only scalar stats and ID keys.

    Failed or incomplete attempts are outside this summary.
    """

    def __init__(self, *, max_new_tokens: int, eos_token_id: int = 0):
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if type(eos_token_id) is not int or eos_token_id < 0:
            raise ValueError("eos_token_id must be a non-negative integer")
        self.max_new_tokens, self.eos_token_id = max_new_tokens, eos_token_id
        self._stats: dict[str, dict[str, Any]] = {}
        self._seen_group_keys: set[tuple[str, ...]] = set()
        self._accepted_group_keys: set[tuple[str, ...]] = set()
        self._zero_group_keys: set[tuple[str, ...]] = set()
        self._seen_rollout_ids: set[str] = set()
        self._group_size: int | None = None
        self._finalized = False

    @staticmethod
    def _new_prompt_stats() -> dict[str, Any]:
        return {
            "raw_groups": 0, "accepted_groups": 0, "zero_variance_groups": 0,
            "zero_variance_reward_zero_groups": 0, "zero_variance_reward_one_groups": 0,
            "zero_variance_other_constant_groups": 0, "zero_variance_low_variance_groups": 0,
            "raw_rollouts": 0, "accepted_rollouts": 0,
            "eos_terminated_rollouts": 0, "budget_exhausted_rollouts": 0,
            "accepted_eos_terminated_rollouts": 0, "accepted_budget_exhausted_rollouts": 0,
            "raw_response_tokens": 0, "accepted_action_tokens": 0,
            "accepted_action_token_weight": 0.0,
        }

    def observe(self, group: Iterable[Any], *, accepted: bool) -> None:
        """Record one group after the caller's existing eligibility decision."""
        if self._finalized or type(accepted) is not bool:
            raise ValueError("accumulator is finalized or group decision is not bool")
        key = _sampling_group_identity(group)
        if (key in self._seen_group_keys
                or self._group_size is not None and len(group) != self._group_size
                or any(row.rollout_id in self._seen_rollout_ids for row in group)):
            raise ValueError("duplicate rollout or inconsistent sampling group")
        prompt_id = group[0].prompt_id
        rewards: list[float] = []
        eos_count = cap_count = response_tokens = 0
        for row in group:
            if (type(row.reward) not in (int, float) or not math.isfinite(row.reward)
                    or type(row.terminated) is not bool or not row.response_ids
                    or len(row.response_ids) != len(row.behavior_logprobs)
                    or len(row.response_ids) > self.max_new_tokens
                    or any(type(token) is not int or token < 0 for token in row.response_ids)):
                raise ValueError("sampling metric rollout has invalid reward, terminal state, or tokens")
            if row.terminated:
                if (row.response_ids[-1] != self.eos_token_id
                        or self.eos_token_id in row.response_ids[:-1]):
                    raise ValueError("EOS-terminated rollout must end in EOS exactly once")
                eos_count += 1
            else:
                if (len(row.response_ids) != self.max_new_tokens
                        or self.eos_token_id in row.response_ids):
                    raise ValueError("budget-exhausted rollout must consume its cap without EOS")
                cap_count += 1
            rewards.append(float(row.reward))
            response_tokens += len(row.response_ids)

        self._group_size = len(group)
        self._seen_group_keys.add(key)
        self._seen_rollout_ids.update(row.rollout_id for row in group)
        (self._accepted_group_keys if accepted else self._zero_group_keys).add(key)
        row_stats = self._stats.setdefault(prompt_id, self._new_prompt_stats())
        row_stats["raw_groups"] += 1
        row_stats["accepted_groups"] += int(accepted)
        row_stats["zero_variance_groups"] += int(not accepted)
        row_stats["raw_rollouts"] += len(group)
        row_stats["eos_terminated_rollouts"] += eos_count
        row_stats["budget_exhausted_rollouts"] += cap_count
        row_stats["raw_response_tokens"] += response_tokens
        if accepted:
            row_stats["accepted_rollouts"] += len(group)
            row_stats["accepted_eos_terminated_rollouts"] += eos_count
            row_stats["accepted_budget_exhausted_rollouts"] += cap_count
            row_stats["accepted_action_tokens"] += response_tokens
        else:
            if all(reward == 0.0 for reward in rewards):
                bucket = "zero_variance_reward_zero_groups"
            elif all(reward == 1.0 for reward in rewards):
                bucket = "zero_variance_reward_one_groups"
            elif all(reward == rewards[0] for reward in rewards):
                bucket = "zero_variance_other_constant_groups"
            else:
                bucket = "zero_variance_low_variance_groups"
            row_stats[bucket] += 1

    def finalize(self, *, expected_raw_groups: int | None = None,
                 expected_accepted_groups: int | None = None,
                 expected_zero_variance_groups: int | None = None) -> dict[str, Any]:
        """Return a detached JSON-friendly summary and verify count conservation."""
        if self._finalized:
            raise ValueError("sampling accumulator already finalized")
        self._finalized = True
        raw_count = len(self._seen_group_keys)
        accepted_count = len(self._accepted_group_keys)
        zero_count = len(self._zero_group_keys)
        if (self._accepted_group_keys & self._zero_group_keys
                or self._accepted_group_keys | self._zero_group_keys != self._seen_group_keys
                or raw_count != accepted_count + zero_count
                or expected_raw_groups is not None and raw_count != expected_raw_groups
                or expected_accepted_groups is not None and accepted_count != expected_accepted_groups
                or expected_zero_variance_groups is not None and zero_count != expected_zero_variance_groups):
            raise ValueError("sampling metric group partition/count conservation failed")

        stats = {prompt: dict(values) for prompt, values in self._stats.items()}
        accepted_action_tokens = sum(row["accepted_action_tokens"] for row in stats.values())
        for row in stats.values():
            row["accepted_action_token_weight"] = (
                row["accepted_action_tokens"] / accepted_action_tokens if accepted_action_tokens else 0.0)
        bucket_names = ("zero_variance_reward_zero_groups", "zero_variance_reward_one_groups",
                        "zero_variance_other_constant_groups", "zero_variance_low_variance_groups")
        totals = {name: sum(row[name] for row in stats.values()) for name in bucket_names}
        raw_rollouts = sum(row["raw_rollouts"] for row in stats.values())
        accepted_rollouts = sum(row["accepted_rollouts"] for row in stats.values())
        eos_count = sum(row["eos_terminated_rollouts"] for row in stats.values())
        cap_count = sum(row["budget_exhausted_rollouts"] for row in stats.values())
        accepted_eos = sum(row["accepted_eos_terminated_rollouts"] for row in stats.values())
        accepted_cap = sum(row["accepted_budget_exhausted_rollouts"] for row in stats.values())
        raw_tokens = sum(row["raw_response_tokens"] for row in stats.values())
        zero_tokens = sum(row["raw_response_tokens"] - row["accepted_action_tokens"] for row in stats.values())
        weights = {prompt: stats[prompt]["accepted_action_token_weight"] for prompt in sorted(stats)}
        if (sum(totals.values()) != zero_count or raw_rollouts != accepted_rollouts + sum(
                row["raw_rollouts"] - row["accepted_rollouts"] for row in stats.values())
                or eos_count + cap_count != raw_rollouts
                or accepted_eos + accepted_cap != accepted_rollouts
                or raw_tokens != accepted_action_tokens + zero_tokens
                or accepted_action_tokens != sum(row["accepted_action_tokens"] for row in stats.values())
                or (accepted_action_tokens and not math.isclose(sum(weights.values()), 1.0,
                    rel_tol=0.0, abs_tol=1e-12))):
            raise ValueError("sampling metric rollout/token conservation failed")
        return {
            "raw_groups": raw_count, "accepted_groups": accepted_count,
            "zero_variance_groups": zero_count, **totals,
            "raw_rollouts": raw_rollouts, "accepted_rollouts": accepted_rollouts,
            "eos_terminated_rollouts": eos_count, "budget_exhausted_rollouts": cap_count,
            "accepted_eos_terminated_rollouts": accepted_eos,
            "accepted_budget_exhausted_rollouts": accepted_cap,
            "raw_response_tokens": raw_tokens, "accepted_action_tokens": accepted_action_tokens,
            "accepted_action_token_weight_by_prompt": weights,
            "by_prompt": {prompt: stats[prompt] for prompt in sorted(stats)},
            "weighting_contract": "accepted single-response action-token mean; prompt weight is accepted action tokens divided by total accepted action tokens",
            "reward_bucket_contract": "numeric reward values only; zero/one buckets do not assert task correctness",
        }


def summarize_sampled_groups(sampled_groups, accepted_groups, zero_variance_groups, *,
                             max_new_tokens: int, eos_token_id: int = 0) -> dict[str, Any]:
    """List-based convenience wrapper; production uses the streaming accumulator."""
    accepted_identities = [_sampling_group_identity(group) for group in accepted_groups]
    zero_identities = [_sampling_group_identity(group) for group in zero_variance_groups]
    accepted_keys, zero_keys = set(accepted_identities), set(zero_identities)
    if (len(accepted_keys) != len(accepted_identities) or len(zero_keys) != len(zero_identities)):
        raise ValueError("duplicate groups in supplied sampling partition")
    if accepted_keys & zero_keys:
        raise ValueError("accepted and zero-variance groups overlap")
    accumulator = SamplingDistributionAccumulator(max_new_tokens=max_new_tokens, eos_token_id=eos_token_id)
    raw_keys = set()
    for group in sampled_groups:
        key = _sampling_group_identity(group)
        if key in raw_keys or key not in accepted_keys | zero_keys:
            raise ValueError("accepted and zero-variance groups must partition sampled groups")
        raw_keys.add(key)
        accumulator.observe(group, accepted=key in accepted_keys)
    if raw_keys != accepted_keys | zero_keys:
        raise ValueError("accepted and zero-variance groups must partition sampled groups")
    return accumulator.finalize(expected_raw_groups=len(raw_keys),
        expected_accepted_groups=len(accepted_keys), expected_zero_variance_groups=len(zero_keys))


def audit_rollouts(
    records: Iterable[dict[str, Any]],
    *,
    expected_group_size: int,
    max_response_tokens: int,
    variance_epsilon: float = 1e-12,
) -> dict[str, Any]:
    """Validate a rollout batch and identify groups eligible for GRPO updates.

    Training eligibility uses the exact float32/std/epsilon contract from
    ``classify_reward_group``. ``variance_epsilon`` remains a legacy
    population-variance cutoff for descriptive ``zero_variance`` fields only;
    it does not change training eligibility. Numeric-invalid objective groups
    are reported separately and omitted from reward/variance summaries.
    """
    if type(expected_group_size) is not int or expected_group_size < 2:
        raise ValueError("expected_group_size must be at least 2")
    if type(max_response_tokens) is not int or max_response_tokens <= 0:
        raise ValueError("max_response_tokens must be positive")
    if (isinstance(variance_epsilon, bool)
            or not isinstance(variance_epsilon, (int, float))
            or not math.isfinite(variance_epsilon) or variance_epsilon < 0):
        raise ValueError("variance_epsilon must be non-negative")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rollout_ids: set[str] = set()
    errors: list[dict[str, Any]] = []
    optional: dict[str, list[float]] = defaultdict(list)
    lengths: list[float] = []
    rewards: list[float] = []  # float32-objective-valid groups, including incomplete ones
    truncated_count = 0
    rows = 0

    for row_number, record in enumerate(records, start=1):
        rows += 1
        row_errors: list[str] = []
        if not isinstance(record, dict):
            errors.append({"row": row_number, "errors": ["record must be an object"]})
            continue
        prompt_id = record.get("prompt_id")
        rollout_id = record.get("rollout_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            row_errors.append("prompt_id must be a non-empty string")
        if not isinstance(rollout_id, str) or not rollout_id:
            row_errors.append("rollout_id must be a non-empty string")
        elif rollout_id in rollout_ids:
            row_errors.append("rollout_id must be globally unique")
        else:
            rollout_ids.add(rollout_id)

        reward = record.get("reward")
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            row_errors.append("reward must be numeric")
        elif _finite_numeric_float(reward) is None:
            row_errors.append("reward must be finite")
        length = record.get("response_tokens")
        if isinstance(length, bool) or not isinstance(length, int) or length < 1:
            row_errors.append("response_tokens must be a positive integer")
        elif length > max_response_tokens:
            row_errors.append("response_tokens exceeds max_response_tokens")
        truncated = record.get("truncated", False)
        if not isinstance(truncated, bool):
            row_errors.append("truncated must be boolean")

        for name in ("kl", "importance_ratio"):
            value = record.get(name)
            if value is not None and (
                _finite_numeric_float(value) is None
            ):
                row_errors.append(f"{name} must be finite numeric when present")
        for name in ("clip_low", "clip_high"):
            value = record.get(name)
            if value is not None and not isinstance(value, bool):
                row_errors.append(f"{name} must be boolean when present")

        if row_errors:
            errors.append({"row": row_number, "rollout_id": rollout_id, "errors": row_errors})
            continue
        groups[prompt_id].append(record)
        lengths.append(float(length))
        truncated_count += int(truncated)
        for name in ("kl", "importance_ratio"):
            if record.get(name) is not None:
                optional[name].append(float(record[name]))
        for name in ("clip_low", "clip_high"):
            if record.get(name) is not None:
                optional[name].append(float(record[name]))

    group_diagnostics: list[dict[str, Any]] = []
    eligible_prompt_ids: list[str] = []
    zero_variance = 0
    variance_diagnostic_groups = 0
    numeric_invalid_groups = 0
    all_zero = 0
    all_one = 0
    for prompt_id in sorted(groups):
        group = groups[prompt_id]
        group_rewards = [float(record["reward"]) for record in group]
        complete = len(group) == expected_group_size
        if not complete:
            errors.append({"prompt_id": prompt_id,
                "errors": [f"group has {len(group)} rollouts; expected {expected_group_size}"]})
        # The classifier requires at least two rewards. Duplicate a singleton
        # solely for float32 representability validation; it cannot make an
        # incomplete prompt group eligible.
        numeric_probe = group_rewards if len(group_rewards) >= 2 else group_rewards * 2
        objective = classify_reward_group(numeric_probe)
        if objective["status"] == "NUMERIC_INVALID":
            numeric_invalid_groups += 1
            errors.append({"prompt_id": prompt_id,
                "errors": ["reward group invalid for training objective: " + objective["reason"]]})
            group_diagnostics.append({"prompt_id": prompt_id, "rollouts": len(group),
                "reward_mean": None, "reward_variance": None, "zero_variance": None,
                "objective_status": "NUMERIC_INVALID", "numeric_reason": objective["reason"]})
            continue

        # classify_reward_group has already established finite float32 values and
        # finite population scale, so descriptive double-precision stats cannot
        # receive values that overflow the training objective's numeric domain.
        variance = statistics.pvariance(group_rewards)
        is_legacy_low_variance = variance <= variance_epsilon
        variance_diagnostic_groups += 1
        zero_variance += int(is_legacy_low_variance)
        rewards.extend(group_rewards)
        all_zero += int(all(value == 0.0 for value in group_rewards))
        all_one += int(all(value == 1.0 for value in group_rewards))
        if complete and objective["status"] == "ELIGIBLE":
            eligible_prompt_ids.append(prompt_id)
        group_diagnostics.append({"prompt_id": prompt_id, "rollouts": len(group),
            "reward_mean": statistics.fmean(group_rewards), "reward_variance": variance,
            "zero_variance": is_legacy_low_variance,
            "objective_status": objective["status"] if complete else "INCOMPLETE"})

    if rows == 0:
        errors.append({"row": None, "errors": ["rollout batch is empty"]})
    if groups and not eligible_prompt_ids:
        errors.append({"row": None, "errors": ["batch has no training-objective-eligible complete group"]})

    valid_rows = sum(len(group) for group in groups.values())
    group_count = len(groups)
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "PASS" if not errors else "FAIL",
        "rows": rows,
        "valid_rows": valid_rows,
        "groups": group_count,
        "expected_group_size": expected_group_size,
        "eligible_groups": len(eligible_prompt_ids),
        "eligible_prompt_ids": eligible_prompt_ids,
        "zero_variance_groups": zero_variance,
        "zero_variance_fraction": zero_variance / group_count if group_count else None,
        "variance_diagnostic_groups": variance_diagnostic_groups,
        "numeric_invalid_groups": numeric_invalid_groups,
        "all_zero_groups": all_zero,
        "all_one_groups": all_one,
        "reward": _summary(rewards),
        "response_tokens": _summary(lengths),
        "truncate_fraction": truncated_count / valid_rows if valid_rows else None,
        "group_diagnostics": group_diagnostics,
        "errors": errors,
    }
    for name in ("kl", "importance_ratio"):
        result[name] = _summary(optional[name])
        result[f"{name}_coverage"] = len(optional[name]) / valid_rows if valid_rows else None
    for name in ("clip_low", "clip_high"):
        result[f"{name}_fraction"] = (
            statistics.fmean(optional[name]) if optional[name] else None
        )
        result[f"{name}_coverage"] = len(optional[name]) / valid_rows if valid_rows else None
    return result

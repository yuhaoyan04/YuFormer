"""Pure in-memory selector contract; it performs no collection or health checks."""
from math import fsum, isclose, isfinite
import re

POLICY = {
    4096: {"updates": 218453, "samples_per_update": 1024, "val_samples": 64,
           "schedule": "wsd", "warmup": 11921, "decay_steps": 35762,
           "peak_lr": 1.0e-4, "min_lr_ratio": 0.1},
    16384: {"updates": 7152, "samples_per_update": 256, "val_samples": 64,
            "schedule": "cosine", "warmup": 72, "peak_lr": 2.0e-5, "min_lr_ratio": 0.1},
    65536: {"updates": 4768, "samples_per_update": 64, "val_samples": 16,
            "schedule": "cosine", "warmup": 48, "peak_lr": 2.0e-5, "min_lr_ratio": 0.1},
}
TOKENS_PER_UPDATE = 4_194_304
DOMAINS = ("academic", "books", "chinese", "code", "encyclopedia", "math",
           "multilingual", "qa", "web")
AGGREGATE_TAG = "validation_metrics/loss"
METRIC_TAGS = frozenset((AGGREGATE_TAG,) + tuple(
    "validation_metrics/domain/" + domain + "/loss" for domain in DOMAINS))
HEX64 = re.compile(r"[0-9a-fA-F]{64}\Z")
ATTEMPT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _int(value, label, minimum=0):
    _need(type(value) is int and value >= minimum, label + " must be an exact integer >= " + str(minimum))


def _sha(value, label):
    _need(isinstance(value, str) and HEX64.fullmatch(value) is not None, label + " must be SHA256 hex")


def _attempt(value):
    _need(isinstance(value, str) and ATTEMPT.fullmatch(value) is not None, "invalid attempt_id")


def _number(value, label):
    _need(type(value) in (int, float) and isfinite(value), label + " must be finite numeric, not bool")
    return float(value)


def _equal_float(a, b):
    return isfinite(float(a)) and isfinite(float(b)) and abs(float(a)-float(b)) <= max(1e-14, abs(float(b))*1e-12)


def select_review(snapshot):
    """Select an active stage against an externally trusted identity pin.

    Input is a normalized adapter snapshot (README.md). It returns contract
    statuses only; it does not claim GPU health, run operations, or capability.
    Missing startup evidence returns WAITING statuses; contradictory evidence
    raises ValueError for the adapter to report as a collector/contract error.
    """
    _need(isinstance(snapshot, dict), "snapshot must be dict")
    active = snapshot.get("active_stage")
    _int(active, "active_stage", 1)
    _need(active in POLICY, "unsupported active_stage")
    chain = snapshot.get("chain")
    stages = snapshot.get("stages")
    _need(isinstance(chain, dict) and isinstance(stages, dict), "chain and stages required")
    _int(chain.get("active_seq_len"), "chain.active_seq_len", 1)
    _need(chain["active_seq_len"] == active, "chain/stage selector disagreement")
    stage = stages.get(active)
    _need(isinstance(stage, dict), "active stage row missing")
    _int(stage.get("seq_len"), "stage.seq_len", 1)
    _need(stage["seq_len"] == active, "active stage row sequence mismatch")
    phase = stage.get("phase")
    _need(phase in ("not_started", "warmup", "stable", "decay", "completed"), "unknown phase")
    operational_failure = stage.get("operational_failure", False)
    _need(type(operational_failure) is bool, "operational_failure must be exact bool")
    if operational_failure:
        return _result(active, None, "OPERATIONAL_FAILURE_REQUIRES_REVIEW",
                       "VALIDATION_INSUFFICIENT_NEW_STAGE_EVIDENCE", 0,
                       "UNASSESSED_OPERATIONAL_FAILURE", "UNASSESSED_OPERATIONAL_FAILURE")

    # Transition has no runtime identity yet. Never call its planned identity an actual run identity.
    if phase == "not_started":
        _need(stage.get("actual_training_complete") is False,
              "not_started cannot claim actual training completion")
        _need(snapshot.get("trusted_expected_identity_sha256") is None,
              "not_started must not claim a trusted runtime identity")
        _need(chain.get("identity_sha256") is None,
              "not_started chain cannot claim a runtime identity")
        _need(snapshot.get("attempt") is None and stage.get("attempt_id") is None
              and stage.get("identity_sha256") is None
              and stage.get("native_receipts") == [] and stage.get("lr") is None,
              "not_started cannot contain attempt, runtime identity, native or LR evidence")
        _need(stage.get("validation", {}).get("receipts", []) == [],
              "not_started cannot contain stage validation receipts")
        return _result(active, None, "OPERATIONAL_TRANSITION_OR_WARMUP",
                       "VALIDATION_INSUFFICIENT_NEW_STAGE_EVIDENCE", 0,
                       "NOT_STARTED", "NOT_STARTED")

    trusted = snapshot.get("trusted_expected_identity_sha256")
    _sha(trusted, "trusted_expected_identity_sha256")
    _sha(stage.get("identity_sha256"), "stage.identity_sha256")
    _need(stage["identity_sha256"] == trusted, "active runtime identity differs from external trusted pin")
    _sha(chain.get("identity_sha256"), "chain.identity_sha256")
    _need(chain["identity_sha256"] == trusted, "chain identity differs from external trusted pin")
    attempt = snapshot.get("attempt")
    _need(isinstance(attempt, dict), "current attempt required after stage start")
    attempt_id = attempt.get("attempt_id")
    _attempt(attempt_id)
    _need(stage.get("attempt_id") == attempt_id, "active stage attempt mismatch")

    policy = POLICY[active]
    config = stage.get("resolved_config")
    _need(isinstance(config, dict), "active resolved config required")
    for key, expected in (("seq_len", active), ("tokens_per_update", TOKENS_PER_UPDATE),
                          ("samples_per_update", policy["samples_per_update"]),
                          ("expected_updates", policy["updates"]),
                          ("validation_samples_per_domain", policy["val_samples"])):
        _int(config.get(key), "resolved_config." + key, 1)
        _need(config[key] == expected, "frozen config geometry mismatch: " + key)
    _need(config.get("schedule") == policy["schedule"], "frozen schedule mismatch")
    _int(config.get("warmup_steps"), "resolved_config.warmup_steps", 1)
    _need(config["warmup_steps"] == policy["warmup"], "frozen warmup mismatch")
    if active == 4096:
        _int(config.get("decay_steps"), "resolved_config.decay_steps", 1)
        _need(config["decay_steps"] == policy["decay_steps"], "frozen WSD decay mismatch")
    _need(_equal_float(_number(config.get("peak_lr"), "peak_lr"), policy["peak_lr"]),
          "frozen peak LR mismatch")
    _need(_equal_float(_number(config.get("min_lr_ratio"), "min_lr_ratio"), policy["min_lr_ratio"]),
          "frozen minimum LR ratio mismatch")

    progress = stage.get("progress")
    _need(isinstance(progress, dict), "progress required")
    step = progress.get("step")
    _int(step, "progress.step")
    _need(step <= policy["updates"], "progress exceeds frozen stage budget")
    actual_complete = stage.get("actual_training_complete")
    _need(type(actual_complete) is bool, "actual_training_complete must be exact bool")
    if phase == "completed":
        _need(step == policy["updates"], "completed phase requires exact final update")
        _need(actual_complete is True, "completed phase requires actual terminal accounting")
    else:
        _need(actual_complete is False, "noncompleted phase contradicts actual terminal accounting")
        if policy["schedule"] == "wsd":
            expected_phase = ("warmup" if step <= policy["warmup"] else
                              "stable" if step <= policy["updates"] - policy["decay_steps"] else "decay")
        else:
            expected_phase = "warmup" if step <= policy["warmup"] else "decay"
        _need(phase == expected_phase, "phase label contradicts frozen schedule and progress cursor")

    receipts = stage.get("native_receipts")
    _need(isinstance(receipts, list), "native_receipts list required")
    native_steps = set()
    for receipt in receipts:
        _need(isinstance(receipt, dict), "native receipt must be dict")
        rstep = receipt.get("step")
        _int(rstep, "native.step", 1)
        _need(rstep <= step and rstep <= policy["updates"], "native receipt is from future progress")
        _need(rstep not in native_steps, "duplicate native receipt step")
        native_steps.add(rstep)
        _int(receipt.get("seq_len"), "native.seq_len", 1)
        _need(receipt["seq_len"] == active and receipt.get("attempt_id") == attempt_id,
              "native stage/attempt mismatch")
        _sha(receipt.get("identity_sha256"), "native.identity_sha256")
        _need(receipt["identity_sha256"] == trusted, "native identity mismatch")
        _need(receipt.get("status") == "PASS_ACTUAL_NATIVE_CHECKPOINT_STRUCTURAL_AND_FULL_CONTROL_STATE",
              "native admission status missing")
        scalars = receipt.get("actual_scalars")
        _need(isinstance(scalars, dict), "native actual_scalars required")
        required = {"dataloader.consumed_samples", "dataloader.seq_len", "lr_scheduler.last_epoch",
                    "train_state.global_tokens_seen", "train_state.samples_consumed", "train_state.step"}
        _need(set(scalars) == required, "native six-scalar roster mismatch")
        for key, value in scalars.items():
            _int(value, "native scalar " + key)
        expected_samples = rstep * policy["samples_per_update"]
        expected_scalars = {"dataloader.consumed_samples": expected_samples,
            "dataloader.seq_len": active, "lr_scheduler.last_epoch": rstep,
            "train_state.global_tokens_seen": rstep * TOKENS_PER_UPDATE,
            "train_state.samples_consumed": expected_samples, "train_state.step": rstep}
        _need(scalars == expected_scalars, "native six-counter geometry mismatch")
        for key in ("adam_counter_groups", "optimizer_lr_groups", "rng_ranks"):
            _int(receipt.get(key), "native." + key, 1)
        _need(receipt["adam_counter_groups"] == receipt["optimizer_lr_groups"] == 164
              and receipt["rng_ranks"] == 8, "native optimizer/RNG state mismatch")

    lr = stage.get("lr")
    if lr is None:
        lr_status = "WAITING_FOR_FIRST_STAGE_LR_SCALAR"
    else:
        _need(isinstance(lr, dict), "lr must be dict or None")
        _int(lr.get("seq_len"), "lr.seq_len", 1)
        _int(lr.get("observations_checked"), "lr.observations_checked")
        _need(lr.get("seq_len") == active and lr.get("attempt_id") == attempt_id,
              "LR evidence stage/attempt mismatch")
        _sha(lr.get("identity_sha256"), "lr.identity_sha256")
        _need(lr["identity_sha256"] == trusted, "LR identity mismatch")
        lr_keys = ("schedule", "warmup_steps", "peak_lr", "min_lr_ratio")
        if active == 4096:
            lr_keys += ("decay_steps",)
        for key in lr_keys:
            _need(key in config and key in lr and lr[key] is not None, "missing LR config binding: " + key)
            if key in ("peak_lr", "min_lr_ratio"):
                _need(_equal_float(_number(lr[key], "lr." + key), _number(config[key], "config." + key)),
                      "LR config binding mismatch: " + key)
            elif key == "decay_steps":
                _int(config[key], "config.decay_steps", 1)
                _int(lr[key], "lr.decay_steps", 1)
                _need(lr[key] == config[key], "LR config binding mismatch: " + key)
            else:
                _need(type(lr[key]) is type(config[key]) and lr[key] == config[key],
                      "LR config binding mismatch: " + key)
        mismatches = lr.get("mismatches")
        _need(isinstance(mismatches, list) and not mismatches,
              "LR evidence mismatches must be an empty list")
        if lr["observations_checked"] == 0:
            _need(lr.get("status") == "PENDING_FIRST_LR_SCALAR",
                  "zero-observation LR row must explicitly be pending")
            lr_status = "WAITING_FOR_FIRST_STAGE_LR_SCALAR"
        else:
            _need(lr.get("status") == "PASS_ALL_OBSERVED_LEARNING_RATES",
                  "active-stage LR evidence not passing")
            lr_status = "LR_EVIDENCE_PASS"

    validation = stage.get("validation")
    _need(isinstance(validation, dict), "validation required")
    minimum = validation.get("minimum_new_receipts", 3)
    _int(minimum, "minimum_new_receipts", 3)
    rows = validation.get("receipts", [])
    _need(isinstance(rows, list), "validation receipts must be list")
    valid_steps = set()
    for row in rows:
        _need(isinstance(row, dict), "validation receipt must be dict")
        _int(row.get("step"), "validation.step", 1)
        vstep = row["step"]
        _need(vstep <= step, "validation receipt is from future progress")
        _need(vstep not in valid_steps, "duplicate validation step")
        valid_steps.add(vstep)
        _int(row.get("seq_len"), "validation.seq_len", 1)
        _need(row["seq_len"] == active and row.get("attempt_id") == attempt_id,
              "validation stage/attempt mismatch")
        _sha(row.get("identity_sha256"), "validation.identity_sha256")
        _need(row["identity_sha256"] == trusted, "validation identity mismatch")
        _need(row.get("status") == "PASS_ACTUAL_NINE_DOMAIN_VALIDATION_AND_IMMUTABLE_EVENT_PREFIX",
              "validation receipt not admitted")
        for key, expected in (("samples_per_domain", policy["val_samples"]),
                              ("target_tokens_per_domain", active * policy["val_samples"])):
            _int(row.get(key), "validation." + key, 1)
            _need(row[key] == expected, "validation target geometry mismatch: " + key)
        _need(vstep in native_steps, "validation lacks matching current native admission")
        metrics = row.get("metrics")
        _need(isinstance(metrics, dict) and set(metrics) == METRIC_TAGS,
              "validation metric tag roster mismatch")
        vals = {tag: _number(value, "metric " + tag) for tag, value in metrics.items()}
        _need(all(value >= 0 for value in vals.values()), "negative validation metric")
        macro = fsum(vals["validation_metrics/domain/" + domain + "/loss"] for domain in DOMAINS) / len(DOMAINS)
        _need(isclose(vals[AGGREGATE_TAG], macro, rel_tol=1e-6, abs_tol=1e-7),
              "aggregate is not equal-domain macro")

    old = validation.get("legacy_4096_receipts", [])
    _need(isinstance(old, list), "legacy_4096_receipts must be list")
    if active != 4096:
        _need(not old, "legacy 4096 validation is not active-stage evidence")

    if phase == "warmup" or step == 0:
        operational = "OPERATIONAL_TRANSITION_OR_WARMUP"
    else:
        operational = "OPERATIONAL_ACTIVE_STAGE"
    native_status = ("WAITING_FOR_NATIVE_RECEIPT" if not native_steps
                     else "NATIVE_EVIDENCE_PRESENT_CONTRACT_MATCHED_NOT_QUALIFIED")
    if phase == "completed" and policy["updates"] not in native_steps:
        native_status = "WAITING_FOR_TERMINAL_NATIVE_RECEIPT"
        operational = "OPERATIONAL_WAITING_FOR_TERMINAL_NATIVE_RECEIPT"
    elif not native_steps:
        operational = "OPERATIONAL_WAITING_FOR_NATIVE_RECEIPT"
    elif lr_status.startswith("WAITING"):
        operational = "OPERATIONAL_WAITING_FOR_STAGE_LR"
    validation_status = ("VALIDATION_SUFFICIENT_NEW_STAGE_EVIDENCE" if len(valid_steps) >= minimum
                         else "VALIDATION_INSUFFICIENT_NEW_STAGE_EVIDENCE")
    return _result(active, attempt_id, operational, validation_status, len(valid_steps),
                   native_status, lr_status)


def _result(active, attempt_id, operational, validation, count, native_status, lr_status):
    return {"scope": "NORMALIZED_OPERATIONAL_REVIEW_CONTRACT_ONLY",
            "active_stage": active, "attempt_id": attempt_id,
            "operational_status": operational, "validation_status": validation,
            "native_evidence_status": native_status, "lr_evidence_status": lr_status,
            "new_stage_validation_receipts": count,
            "capability_status": "NOT_EVALUATED_FROZEN_FOUR_SUITE_GATE_REQUIRED"}

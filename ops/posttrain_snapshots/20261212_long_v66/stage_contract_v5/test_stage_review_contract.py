"""Declared synthetic tests only; do not run as part of source-only review."""
import copy
import unittest

from stage_review_contract import DOMAINS, select_review

SHA = "a" * 64


def sample(seq=4096, phase=None, validation_count=3, progress_step=None):
    shape = {4096: (1024, 64, 218453, "wsd", 11921, 35762),
             16384: (256, 64, 7152, "cosine", 72, None),
             65536: (64, 16, 4768, "cosine", 48, None)}
    samples, val_samples, updates, schedule, warmup, decay = shape[seq]
    if progress_step is None:
        progress_step = 10 if phase == "warmup" else 11931 if seq == 4096 else 100
    if phase is None:
        if progress_step <= warmup:
            phase = "warmup"
        elif schedule == "wsd" and progress_step <= updates - decay:
            phase = "stable"
        else:
            phase = "decay"
    attempt = "attempt-A"
    identity = SHA
    config = {"seq_len": seq, "tokens_per_update": 4194304,
        "samples_per_update": samples, "expected_updates": updates,
        "validation_samples_per_domain": val_samples, "schedule": schedule,
        "warmup_steps": warmup, "peak_lr": 1.0e-4 if seq == 4096 else 2.0e-5,
        "min_lr_ratio": 0.1}
    if seq == 4096:
        config["decay_steps"] = decay
    natives, vals = [], []
    for step in range(1, validation_count + 1):
        consumed = step * samples
        natives.append({"step": step, "seq_len": seq, "attempt_id": attempt,
            "identity_sha256": identity,
            "status": "PASS_ACTUAL_NATIVE_CHECKPOINT_STRUCTURAL_AND_FULL_CONTROL_STATE",
            "actual_scalars": {"dataloader.consumed_samples": consumed,
                "dataloader.seq_len": seq, "lr_scheduler.last_epoch": step,
                "train_state.global_tokens_seen": step * 4194304,
                "train_state.samples_consumed": consumed, "train_state.step": step},
            "adam_counter_groups": 164, "optimizer_lr_groups": 164, "rng_ranks": 8})
        metric_values = {"validation_metrics/loss": 1.0}
        metric_values.update({"validation_metrics/domain/" + d + "/loss": 1.0 for d in DOMAINS})
        vals.append({"step": step, "seq_len": seq, "attempt_id": attempt,
            "identity_sha256": identity,
            "status": "PASS_ACTUAL_NINE_DOMAIN_VALIDATION_AND_IMMUTABLE_EVENT_PREFIX",
            "samples_per_domain": val_samples,
            "target_tokens_per_domain": seq * val_samples, "metrics": metric_values})
    lr = {"seq_len": seq, "attempt_id": attempt, "identity_sha256": identity,
        "status": "PASS_ALL_OBSERVED_LEARNING_RATES", "observations_checked": 4,
        "mismatches": [], "schedule": schedule, "warmup_steps": warmup,
        "peak_lr": config["peak_lr"], "min_lr_ratio": 0.1}
    if seq == 4096:
        lr["decay_steps"] = decay
    return {"active_stage": seq, "trusted_expected_identity_sha256": identity,
        "chain": {"active_seq_len": seq, "identity_sha256": identity},
        "attempt": {"attempt_id": attempt}, "stages": {seq: {
            "seq_len": seq, "attempt_id": attempt, "identity_sha256": identity,
            "phase": phase, "actual_training_complete": False, "resolved_config": config,
            "progress": {"step": progress_step}, "native_receipts": natives, "lr": lr,
            "validation": {"receipts": vals, "minimum_new_receipts": 3,
                "legacy_4096_receipts": []}}}}


class ContractCases(unittest.TestCase):
    def test_accepts_4k_16k_64k(self):
        for seq in (4096, 16384, 65536):
            with self.subTest(seq=seq):
                self.assertEqual(select_review(sample(seq))["active_stage"], seq)

    def test_transition_warmup_insufficient_validation(self):
        data = sample(16384, phase="warmup", validation_count=1)
        result = select_review(data)
        self.assertEqual(result["operational_status"], "OPERATIONAL_TRANSITION_OR_WARMUP")
        self.assertEqual(result["validation_status"], "VALIDATION_INSUFFICIENT_NEW_STAGE_EVIDENCE")

    def test_not_started_does_not_claim_runtime_identity(self):
        data = sample(65536)
        data["trusted_expected_identity_sha256"] = None
        data["attempt"] = None
        data["chain"]["identity_sha256"] = None
        row = data["stages"][65536]
        row.update(phase="not_started", attempt_id=None, identity_sha256=None,
                   native_receipts=[], lr=None, validation={"receipts": []})
        self.assertEqual(select_review(data)["attempt_id"], None)

    def test_rejects_identity_drift_against_trusted_pin(self):
        data = sample(16384)
        data["stages"][16384]["identity_sha256"] = "b" * 64
        with self.assertRaises(ValueError): select_review(data)

    def test_rejects_boolean_and_float_active_geometry(self):
        for value in (True, 16384.0):
            data = sample(16384)
            data["active_stage"] = value
            with self.assertRaises(ValueError): select_review(data)

    def test_rejects_boolean_and_float_resolved_geometry(self):
        for value in (True, 256.0):
            data = sample(16384)
            data["stages"][16384]["resolved_config"]["samples_per_update"] = value
            with self.assertRaises(ValueError): select_review(data)

    def test_rejects_wrong_64k_global_sample_count(self):
        data = sample(65536)
        data["stages"][65536]["resolved_config"]["samples_per_update"] = 256
        with self.assertRaises(ValueError): select_review(data)

    def test_rejects_boolean_and_float_counter(self):
        for value in (True, 1.0):
            data = sample(16384)
            data["stages"][16384]["native_receipts"][0]["actual_scalars"]["train_state.step"] = value
            with self.assertRaises(ValueError): select_review(data)

    def test_rejects_float_native_step(self):
        data = sample(16384)
        data["stages"][16384]["native_receipts"][0]["step"] = 1.0
        with self.assertRaises(ValueError): select_review(data)

    def test_rejects_boolean_metric(self):
        data = sample(16384)
        data["stages"][16384]["validation"]["receipts"][0]["metrics"]["validation_metrics/loss"] = True
        with self.assertRaises(ValueError): select_review(data)

    def test_rejects_wrong_metric_roster_with_ten_names(self):
        data = sample(16384)
        metrics = data["stages"][16384]["validation"]["receipts"][0]["metrics"]
        metrics["unrelated/aggregate"] = metrics.pop("validation_metrics/loss")
        with self.assertRaises(ValueError): select_review(data)

    def test_duplicate_validation_step_not_counted(self):
        data = sample(16384)
        data["stages"][16384]["validation"]["receipts"][1]["step"] = 1
        with self.assertRaises(ValueError): select_review(data)

    def test_minimum_receipts_cannot_lower_threshold(self):
        data = sample(16384)
        data["stages"][16384]["validation"]["minimum_new_receipts"] = 0
        with self.assertRaises(ValueError): select_review(data)

    def test_missing_lr_config_binding_rejected(self):
        data = sample(16384)
        del data["stages"][16384]["lr"]["peak_lr"]
        with self.assertRaises(ValueError): select_review(data)

    def test_frozen_warmup_rejected(self):
        data = sample(16384)
        data["stages"][16384]["resolved_config"]["warmup_steps"] = 71
        with self.assertRaises(ValueError): select_review(data)

    def test_wrong_validation_target_count_rejected(self):
        data = sample(65536)
        data["stages"][65536]["validation"]["receipts"][0]["target_tokens_per_domain"] = 64 * 4096
        with self.assertRaises(ValueError): select_review(data)

    def test_future_native_receipt_rejected(self):
        data = sample(16384)
        data["stages"][16384]["native_receipts"][0]["step"] = 11
        with self.assertRaises(ValueError): select_review(data)

    def test_stale_attempt_rejected(self):
        data = sample(16384)
        data["stages"][16384]["native_receipts"][0]["attempt_id"] = "old-attempt"
        with self.assertRaises(ValueError): select_review(data)

    def test_missing_native_is_waiting_not_pass(self):
        data = sample(16384)
        data["stages"][16384]["native_receipts"] = []
        data["stages"][16384]["validation"]["receipts"] = []
        result = select_review(data)
        self.assertEqual(result["operational_status"], "OPERATIONAL_WAITING_FOR_NATIVE_RECEIPT")
        self.assertEqual(result["native_evidence_status"], "WAITING_FOR_NATIVE_RECEIPT")
        self.assertEqual(result["validation_status"], "VALIDATION_INSUFFICIENT_NEW_STAGE_EVIDENCE")

    def test_missing_lr_is_waiting(self):
        data = sample(16384)
        data["stages"][16384]["lr"] = None
        result = select_review(data)
        self.assertEqual(result["operational_status"], "OPERATIONAL_WAITING_FOR_STAGE_LR")
        self.assertEqual(result["lr_evidence_status"], "WAITING_FOR_FIRST_STAGE_LR_SCALAR")

    def test_zero_observation_well_bound_lr_is_waiting(self):
        data = sample(16384)
        data["stages"][16384]["lr"].update(observations_checked=0,
            status="PENDING_FIRST_LR_SCALAR", mismatches=[])
        result = select_review(data)
        self.assertEqual(result["lr_evidence_status"], "WAITING_FOR_FIRST_STAGE_LR_SCALAR")

    def test_foreign_zero_observation_lr_rejected(self):
        data = sample(16384)
        data["stages"][16384]["lr"].update(observations_checked=0,
            status="PENDING_FIRST_LR_SCALAR", attempt_id="other-attempt")
        with self.assertRaises(ValueError): select_review(data)

    def test_zero_observation_lr_with_mismatches_rejected(self):
        data = sample(16384)
        data["stages"][16384]["lr"].update(observations_checked=0,
            status="PENDING_FIRST_LR_SCALAR", mismatches=[{"tag": "lr/x"}])
        with self.assertRaises(ValueError): select_review(data)

    def test_operational_failure_wins_over_missing_native(self):
        data = sample(16384)
        row = data["stages"][16384]
        row.update(operational_failure=True, native_receipts=[], lr=None)
        result = select_review(data)
        self.assertEqual(result["operational_status"], "OPERATIONAL_FAILURE_REQUIRES_REVIEW")

    def test_operational_failure_wins_over_missing_lr(self):
        data = sample(16384)
        row = data["stages"][16384]
        row.update(operational_failure=True, lr=None)
        self.assertEqual(select_review(data)["operational_status"], "OPERATIONAL_FAILURE_REQUIRES_REVIEW")

    def test_not_started_operational_failure_wins(self):
        data = sample(16384)
        data["trusted_expected_identity_sha256"] = None
        data["attempt"] = None
        data["chain"]["identity_sha256"] = None
        data["stages"][16384].update(phase="not_started", operational_failure=True,
            attempt_id=None, identity_sha256=None, native_receipts=[], lr=None,
            validation={"receipts": []})
        self.assertEqual(select_review(data)["operational_status"], "OPERATIONAL_FAILURE_REQUIRES_REVIEW")

    def test_operational_failure_must_be_boolean(self):
        data = sample(16384)
        data["stages"][16384]["operational_failure"] = "true"
        with self.assertRaises(ValueError): select_review(data)

    def test_4k_warmup_is_frozen(self):
        data = sample(4096)
        data["stages"][4096]["resolved_config"]["warmup_steps"] = 11920
        with self.assertRaises(ValueError): select_review(data)

    def test_4k_peak_lr_is_frozen(self):
        data = sample(4096)
        data["stages"][4096]["resolved_config"]["peak_lr"] = 1.1e-4
        with self.assertRaises(ValueError): select_review(data)

    def test_completed_without_terminal_native_waits(self):
        data = sample(16384)
        row = data["stages"][16384]
        row["phase"] = "completed"
        row["actual_training_complete"] = True
        row["progress"]["step"] = 7152
        result = select_review(data)
        self.assertEqual(result["native_evidence_status"], "WAITING_FOR_TERMINAL_NATIVE_RECEIPT")
        self.assertEqual(result["operational_status"], "OPERATIONAL_WAITING_FOR_TERMINAL_NATIVE_RECEIPT")

    def test_4k_phase_boundaries(self):
        boundaries = ((11921, "warmup"), (11922, "stable"),
                      (182691, "stable"), (182692, "decay"))
        for step, expected in boundaries:
            with self.subTest(step=step):
                data = sample(4096, progress_step=step)
                self.assertEqual(data["stages"][4096]["phase"], expected)
                status = select_review(data)["operational_status"]
                self.assertEqual(status, "OPERATIONAL_TRANSITION_OR_WARMUP" if expected == "warmup"
                                 else "OPERATIONAL_ACTIVE_STAGE")

    def test_16k_phase_boundary(self):
        for step, phase in ((72, "warmup"), (73, "decay")):
            data = sample(16384, progress_step=step)
            self.assertEqual(data["stages"][16384]["phase"], phase)
            status = select_review(data)["operational_status"]
            self.assertEqual(status, "OPERATIONAL_TRANSITION_OR_WARMUP" if phase == "warmup"
                             else "OPERATIONAL_ACTIVE_STAGE")

    def test_64k_phase_boundary(self):
        for step, phase in ((48, "warmup"), (49, "decay")):
            data = sample(65536, progress_step=step)
            self.assertEqual(data["stages"][65536]["phase"], phase)
            status = select_review(data)["operational_status"]
            self.assertEqual(status, "OPERATIONAL_TRANSITION_OR_WARMUP" if phase == "warmup"
                             else "OPERATIONAL_ACTIVE_STAGE")

    def test_phase_cursor_contradiction_rejected(self):
        for data in (sample(4096, phase="stable", progress_step=10),
                     sample(16384, phase="stable", progress_step=100)):
            with self.assertRaises(ValueError): select_review(data)

    def test_4k_wsd_decay_steps_frozen(self):
        data = sample(4096)
        data["stages"][4096]["resolved_config"]["decay_steps"] = 35761
        with self.assertRaises(ValueError): select_review(data)

    def test_4k_lr_decay_steps_bound_to_config(self):
        data = sample(4096)
        data["stages"][4096]["lr"]["decay_steps"] = 35761
        with self.assertRaises(ValueError): select_review(data)

    def test_legacy_4k_validation_not_used_at_64k(self):
        data = sample(65536)
        row = data["stages"][65536]["validation"]
        row["receipts"] = []
        row["legacy_4096_receipts"] = [{"seq_len": 4096}]
        with self.assertRaises(ValueError): select_review(data)

    def test_capability_never_passes(self):
        self.assertNotIn("PASS", select_review(sample(4096))["capability_status"])


if __name__ == "__main__":
    unittest.main()

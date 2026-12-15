"""Pure phase/head/clock contracts; no model, DCP or GPU execution."""
import copy
import hashlib
import unittest
from types import SimpleNamespace

from yuformer_rl.durable_rollouts import digest
from yuformer_rl_ext.rl_online_gpu_phases import (
    _PREFIX_SCHEMA, _STEP2_SCHEMA, _canonical, _head_epoch_advanced,
    _policy_update_advanced, _prefix_document, _valid_policy_head,
    _validate_training_clock, intent_for_phase, validate_step2_result,
)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _head(*, epoch, revision, actor_sha, run_id="run-1", incarnation="trainer-1"):
    value = {
        "run_id": run_id,
        "trainer_incarnation": incarnation,
        "journal_epoch": epoch,
        "policy_revision": revision,
        "actor_weight_sha256": actor_sha,
        "model_config_sha256": "c" * 64,
        "sampler_contract_sha256": "d" * 64,
    }
    value["policy_head_sha256"] = digest(value)
    return value


def _prefix():
    recipe = {
        "run_origin_identity_sha256": "a" * 64,
        "source_attestation_sha256": "b" * 64,
        "rl_identity": "c" * 64,
        "typed_rl_identity_sha256": "c" * 64,
        "dcp_checkpoint_contract_sha256": "d" * 64,
        "training_steps": 2,
        "typed_training_config": {"steps": 2},
        "typed_optimizer_config": {"name": "AdamW"},
        "typed_lr_scheduler_config": {"total_steps": 2},
        "local_batch_size": 2, "global_batch_size": 16, "seq_len": 3,
        "optimizer_kind": ["AdamW"], "weight_decay_by_group": [0.0],
        "objective": {"clip_low": .2, "clip_high": .28, "kl_beta": 0.0},
        "parallelism": {"replicate": 8, "shard": 1},
    }
    baseline = _head(epoch=4, revision=0, actor_sha="1" * 64)
    updated = _head(epoch=4, revision=1, actor_sha="2" * 64)
    return {
        "schema": _PREFIX_SCHEMA, "phase": "fresh_step1", "step": 1,
        "fixed_horizon": 2, "world_size": 8, "run_root": "/synthetic/run",
        "origin_manifest_sha256": "a" * 64,
        "recipe_identity": recipe, "recipe_identity_sha256": _sha(_canonical(recipe)),
        "baseline_policy_head": baseline,
        "policy_head": updated, "policy_head_sha256": updated["policy_head_sha256"],
        "step1_manifest_sha256": "f" * 64,
        "worker_process_identities": [
            {"pid": i + 10, "start_ticks": i + 100} for i in range(8)],
        "trainer_step": 1, "scheduler_clock": 1,
        "optimizer_clock_validated": True, "action_tokens_seen_global": 32,
        "actual_model_parameter_count": 1263104,
        "data_cursor": {"dispatch_next_update": 1, "version": 1,
                         "dcp_durable_step": 1, "bridge_state": "ACTIVE"},
        "updates_in_phase": 1, "rollout_groups_per_rank": 1,
        "formal_release": False,
    }


def _step2(prefix, prefix_sha):
    old = prefix["policy_head"]
    resumed = _head(epoch=old["journal_epoch"] + 1,
                    revision=old["policy_revision"],
                    actor_sha=old["actor_weight_sha256"])
    updated = _head(epoch=resumed["journal_epoch"],
                    revision=resumed["policy_revision"] + 1,
                    actor_sha="3" * 64)
    return {
        "schema": _STEP2_SCHEMA, "phase": "continue", "step": 2,
        "world_size": 8, "replicate_degree": 8, "shard_degree": 1,
        "actual_model_parameter_count": 1263104,
        "step1_prefix_sha256": prefix_sha,
        "step1_manifest_sha256": prefix["step1_manifest_sha256"],
        "step2_checkpoint_manifest_sha256": "2" * 64,
        "recipe_identity": prefix["recipe_identity"],
        "recipe_identity_sha256": prefix["recipe_identity_sha256"],
        "policy_head": updated, "policy_head_sha256": updated["policy_head_sha256"],
        "pre_continue_policy_head": resumed,
        "worker_process_identities": [
            {"pid": i + 30, "start_ticks": i + 300} for i in range(8)],
        "checked_grpo_groups": 8, "checked_nonzero_advantage_groups": 8,
        "weight_decay_by_group": [0.0], "scheduler_clock": 2,
        "reference_kl_mode": "DISABLED_KL_BETA_ZERO",
        "optimizer_updates_in_phase": 1, "rollout_groups_in_phase": 8,
        "optimizer_scheduler_clock_validated": True,
        "formal_release": False,
    }


class _Scheduler:
    def __init__(self, epoch):
        self.epoch = epoch
    def state_dict(self):
        return {"last_epoch": self.epoch}


class _Optimizers:
    def __init__(self):
        self.checked = []
    def validate_rl_clock(self, epoch):
        self.checked.append(epoch)


class NativeOnlinePositiveResumeContracts(unittest.TestCase):
    def test_phase_to_intent_mapping_is_closed(self):
        self.assertEqual(intent_for_phase("fresh"), "new_run")
        self.assertEqual(intent_for_phase("continue"), "same_run_resume")
        self.assertEqual(intent_for_phase("restore"), "same_run_resume")
        for phase in ("resume", "skip", "release"):
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                intent_for_phase(phase)

    def test_exact_step1_prefix_has_complete_canonical_heads(self):
        value = _prefix()
        self.assertTrue(_valid_policy_head(value["baseline_policy_head"]))
        self.assertTrue(_valid_policy_head(value["policy_head"]))
        self.assertTrue(_policy_update_advanced(value["baseline_policy_head"], value["policy_head"]))
        self.assertEqual(_prefix_document(value, run_root="/synthetic/run")["step"], 1)

    def test_step1_rejects_digest_or_weight_transition_drift(self):
        value = _prefix()
        value["baseline_policy_head"]["policy_head_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "RECIPE_OR_HEAD"):
            _prefix_document(value, run_root="/synthetic/run")
        value = _prefix()
        value["policy_head"] = copy.deepcopy(value["baseline_policy_head"])
        value["policy_head_sha256"] = value["policy_head"]["policy_head_sha256"]
        with self.assertRaisesRegex(ValueError, "RECIPE_OR_HEAD"):
            _prefix_document(value, run_root="/synthetic/run")

    def test_restored_epoch_rotates_hash_but_preserves_policy_identity(self):
        previous = _head(epoch=2, revision=7, actor_sha="4" * 64)
        current = _head(epoch=3, revision=7, actor_sha="4" * 64)
        self.assertNotEqual(previous["policy_head_sha256"], current["policy_head_sha256"])
        self.assertTrue(_head_epoch_advanced(previous, current))
        bad = copy.deepcopy(current); bad["policy_head_sha256"] = "f" * 64
        self.assertFalse(_head_epoch_advanced(previous, bad))
        bad = _head(epoch=3, revision=7, actor_sha="5" * 64)
        self.assertFalse(_head_epoch_advanced(previous, bad))

    def test_update_requires_real_revision_and_actor_digest_change(self):
        before = _head(epoch=3, revision=1, actor_sha="6" * 64)
        after = _head(epoch=3, revision=2, actor_sha="7" * 64)
        self.assertTrue(_policy_update_advanced(before, after))
        self.assertFalse(_policy_update_advanced(before, _head(
            epoch=3, revision=2, actor_sha="6" * 64)))
        self.assertFalse(_policy_update_advanced(before, _head(
            epoch=3, revision=1, actor_sha="7" * 64)))

    def test_continue_result_binds_step1_and_step2_heads(self):
        prefix = _prefix(); prefix_sha = "3" * 64
        result = _step2(prefix, prefix_sha)
        self.assertIs(validate_step2_result(prefix, prefix_sha, result), result)

    def test_continue_result_rejects_unbound_or_fake_head_digest(self):
        prefix = _prefix(); prefix_sha = "3" * 64
        bad = _step2(prefix, prefix_sha)
        bad["policy_head"]["actor_weight_sha256"] = "8" * 64
        with self.assertRaisesRegex(ValueError, "PREFIX_BINDING"):
            validate_step2_result(prefix, prefix_sha, bad)
        bad = _step2(prefix, prefix_sha); bad["step1_prefix_sha256"] = "4" * 64
        with self.assertRaises(ValueError):
            validate_step2_result(prefix, prefix_sha, bad)

    def test_continue_result_rejects_wrong_clock_parameter_count_and_reused_workers(self):
        prefix = _prefix(); prefix_sha = "3" * 64
        for field, value in (("scheduler_clock", 1), ("actual_model_parameter_count", 10750208)):
            bad = _step2(prefix, prefix_sha); bad[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_step2_result(prefix, prefix_sha, bad)
        bad = _step2(prefix, prefix_sha)
        bad["worker_process_identities"][0] = dict(prefix["worker_process_identities"][0])
        with self.assertRaisesRegex(ValueError, "PREFIX_BINDING"):
            validate_step2_result(prefix, prefix_sha, bad)

    def test_continue_result_rejects_unknown_fields(self):
        prefix = _prefix(); prefix_sha = "3" * 64
        bad = _step2(prefix, prefix_sha); bad["unchecked_mode"] = True
        with self.assertRaises(ValueError):
            validate_step2_result(prefix, prefix_sha, bad)

    def test_live_scheduler_clock_calls_rl_optimizer_validator(self):
        optimizers = _Optimizers()
        trainer = SimpleNamespace(lr_schedulers=_Scheduler(1), optimizers=optimizers)
        self.assertEqual(_validate_training_clock(trainer, 1), 1)
        self.assertEqual(optimizers.checked, [1])

    def test_live_scheduler_clock_mismatch_rejects_before_optimizer_claim(self):
        optimizers = _Optimizers()
        trainer = SimpleNamespace(lr_schedulers=_Scheduler(0), optimizers=optimizers)
        with self.assertRaisesRegex(ValueError, "LR_SCHEDULER_CLOCK"):
            _validate_training_clock(trainer, 1)
        self.assertEqual(optimizers.checked, [])

    def test_missing_rl_optimizer_clock_validator_fails_closed(self):
        trainer = SimpleNamespace(lr_schedulers=_Scheduler(1), optimizers=object())
        with self.assertRaisesRegex(ValueError, "OPTIMIZER_CLOCK_VALIDATOR_MISSING"):
            _validate_training_clock(trainer, 1)


def test_live_clock_contract_with_real_torchtitan_scheduler_and_adamw():
    import pytest
    import torch
    from torchtitan.components.optimizer import LRSchedulersContainer
    from test_rl_clocked_optimizer_dcp_method import (
        _optimizer, _take_next_update, _trainer_state_shell,
    )

    torch.manual_seed(1729)
    model = torch.nn.Linear(3, 2)
    optimizers = _optimizer(model)
    schedulers = LRSchedulersContainer.Config(warmup_steps=1).build(
        optimizers=optimizers, training_steps=2)
    trainer = _trainer_state_shell(model, optimizers, schedulers)
    assert _validate_training_clock(trainer, 0) == 0
    _take_next_update(model, optimizers, schedulers, trainer)
    assert trainer.step == schedulers.state_dict()["last_epoch"] == 1
    assert _validate_training_clock(trainer, 1) == 1
    # The scheduler still reports epoch1, so rejection here must come from the
    # actual optimizer's per-parameter clock validation, not a fake seam.
    for inner in optimizers.optimizers:
        for state in inner.state.values():
            state["step"].fill_(0)
    with pytest.raises(ValueError):
        _validate_training_clock(trainer, 1)


if __name__ == "__main__":
    unittest.main()

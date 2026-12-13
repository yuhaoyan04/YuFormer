"""CPU-only Config-construction tests for the real V4 typed factory. NOT RUN."""
from dataclasses import replace
import sys
import tempfile
import unittest
from pathlib import Path

import os

REPO = Path(os.environ.get("YUFORMER_ROOT", Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(REPO / "data/posttrain-backends/torchtitan-v0.3.0-sft-padding-v1"))
for _entry in reversed((
    REPO / "rl/backends/torchtitan",
    REPO / "rl/src",
    REPO / "sft/src",
    REPO / "model/src",
    REPO / "midtrain/src",
    REPO / "pretrain/src",
    REPO / "pretrain/backends/torchtitan",
    REPO / "eval/src",
)):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from yuformer_rl_ext.gpu_qualification_cli import FACTORY, FACTORY_DEPS, make_synthetic_tokenizer
from yuformer_rl_ext.rl_gpu_tiny_config import _require_exact_tiny_model, build_config, source_attestation
from yuformer_rl_ext.rl_gpu_tiny_canary import SyntheticOneStepWindowDataLoader
from yuformer_rl_ext.rl_origin_launcher import (
    OutputReservation,
    _issue,
    bind_origin_to_config_factory,
    make_fresh_origin,
    write_origin_once,
)
from yuformer_rl_ext.rl_production_launcher import _factory_identity
from yuformer_rl_ext.rl_config_seal import verify_builder_entry_seal
from yuformer_rl_ext.trainer import RLActionTrainer
from yuformer_rl_ext.actor import RLTitanActor


MODEL_CONFIG = str(REPO / "model/configs/model_configs.yaml")
HANDOFF_SHA = "c" * 64
SEED = 17


class TinyTypedFactoryCpuTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(prefix="rl-gpu-typed-factory-")
        self.addCleanup(self._temp.cleanup)
        root = Path(self._temp.name)
        self.tokenizer_path = str(make_synthetic_tokenizer(root / "tokenizer"))
        self.factory_identity = _factory_identity(FACTORY, FACTORY_DEPS)

    def _fresh_bound_origin(self):
        attestation = source_attestation(
            tokenizer_path=self.tokenizer_path,
            model_config_path=MODEL_CONFIG,
            context_handoff_sha256=HANDOFF_SHA,
        )
        origin = make_fresh_origin(
            model_config_path=MODEL_CONFIG,
            source_attestation_sha256=attestation.sha256,
            training_seed=SEED,
            initial_load_path=None,
            model_only=False,
            hf_load=False,
        )
        origin = bind_origin_to_config_factory(
            origin, selector=FACTORY, identity_sha256=self.factory_identity,
        )
        return attestation, origin

    def _call_factory(self, *, run_root, origin, attestation, world_size, run_intent="new_run"):
        return build_config(
            run_root=str(run_root), run_intent=run_intent, origin=origin,
            config_factory_selector=FACTORY,
            config_factory_identity_sha256=self.factory_identity,
            model_config_path=MODEL_CONFIG, tokenizer_path=self.tokenizer_path,
            training_seed=SEED, source_attestation_sha256=attestation.sha256,
            world_size=world_size, context_handoff_sha256=HANDOFF_SHA,
            selected_gpu_indices=list(range(world_size)),
        )

    def _fresh_config(self, world_size):
        run_root = Path(self._temp.name) / f"run-{world_size}"
        attestation, origin = self._fresh_bound_origin()
        with OutputReservation(run_root, mode="new_run"):
            self._write_synthetic_reserved_origin(run_root, origin)
            config = self._call_factory(
                run_root=run_root, origin=origin, attestation=attestation,
                world_size=world_size,
            )
        return config, origin, attestation

    @staticmethod
    def _write_synthetic_reserved_origin(run_root, origin):
        write_origin_once(run_root, origin)

    def _assert_config_contract(self, config, origin, attestation, world_size):
        self.assertIs(type(config), RLActionTrainer.Config)
        self.assertTrue(verify_builder_entry_seal(config))
        self.assertIs(getattr(config.dataloader, "_owner", None), SyntheticOneStepWindowDataLoader)
        self.assertIs(getattr(config.model_spec.model, "_owner", None), RLTitanActor)
        self.assertEqual(config.training.steps, 1)
        self.assertEqual(config.training.seq_len, 3)
        self.assertEqual(config.training.local_batch_size, 2)
        self.assertEqual(config.training.global_batch_size, 2 * world_size)
        self.assertEqual(config.training.dtype, "float32")
        self.assertEqual(config.training.mixed_precision_param, "float32")
        self.assertEqual(config.training.mixed_precision_reduce, "float32")
        self.assertEqual(config.parallelism.data_parallel_replicate_degree, world_size)
        self.assertEqual(config.dataloader.world_size, world_size)
        self.assertEqual(config.checkpoint.initial_load_path, None)
        self.assertFalse(config.checkpoint.initial_load_model_only)
        self.assertEqual(config.checkpoint.run_origin_kind, "fresh_initialization")
        self.assertEqual(config.checkpoint.run_origin_manifest_sha256, origin.manifest.sha256)
        self.assertEqual(config.checkpoint.builder_attestation_sha256, attestation.sha256)
        self.assertEqual(config.checkpoint.dcp_checkpoint_contract_sha256,
                         config.dataloader.dcp_checkpoint_contract_sha256)
        self.assertEqual(config.dataloader.window_source_identity, attestation.sha256)
        self.assertEqual(config.window_source_identity, attestation.sha256)
        self.assertEqual(config.run_origin_identity_sha256, origin.attestation().sha256)
        self.assertEqual(origin.manifest.config_factory_selector, FACTORY)
        self.assertEqual(origin.manifest.config_factory_identity_sha256, self.factory_identity)
        self.assertEqual(origin.manifest.model_config_sha256, attestation.model_config_sha256)
        self.assertEqual(origin.manifest.source_attestation_sha256, attestation.sha256)
        _require_exact_tiny_model(MODEL_CONFIG)
        # Deliberately do not call config.build(): this test stops at the sealed
        # typed tree before model allocation or distributed/GPU initialization.

    def test_factory_and_dispatcher_resolve_from_main_package(self):
        import inspect
        from yuformer_rl_ext import rl_production_launcher as actual_launcher
        package = REPO / "rl/backends/torchtitan/yuformer_rl_ext"
        self.assertEqual(Path(inspect.getsourcefile(build_config)).resolve(), (package / "rl_gpu_tiny_config.py").resolve())
        self.assertEqual(Path(actual_launcher.__file__).resolve(), (package / "rl_production_launcher.py").resolve())

    def test_real_fresh_origin_and_typed_configs_for_1_2_8_ranks(self):
        for world_size in (1, 2, 8):
            with self.subTest(world_size=world_size):
                config, origin, attestation = self._fresh_config(world_size)
                self._assert_config_contract(config, origin, attestation, world_size)

    def test_nested_parameter_mutation_invalidates_real_entry_seal(self):
        config, _origin, _attestation = self._fresh_config(1)
        self.assertTrue(verify_builder_entry_seal(config))
        changed_training = replace(config.training, steps=2)
        changed_config = replace(config, training=changed_training)
        self.assertFalse(verify_builder_entry_seal(changed_config))

    def test_same_run_resume_intent_is_refused_by_actual_factory(self):
        attestation, origin = self._fresh_bound_origin()
        run_root = Path(self._temp.name) / "resume-refusal"
        with self.assertRaisesRegex(ValueError, "fresh bounded 1/2/8-rank"):
            self._call_factory(run_root=run_root, origin=origin,
                attestation=attestation, world_size=1, run_intent="same_run_resume")

    def test_synthetic_weight_only_origin_cannot_enter_fresh_recipe(self):
        attestation, fresh = self._fresh_bound_origin()
        weight_record = replace(
            fresh.manifest,
            origin_kind="weight_only_new_run",
            training_seed=None,
            parent_proof={"expected_actor_weight_sha256_by_rank": {"0": "a" * 64}},
            parent_verifier_selector="yuformer_rl_ext.rl_gpu_tiny_config:_verifier",
            parent_verifier_identity_sha256="b" * 64,
            parent_approval_receipt_sha256="d" * 64,
            parent_verifier_dependencies_json="[]",
            config_factory_selector=None,
            config_factory_identity_sha256=None,
        )
        # This is a process-authenticated synthetic adversarial origin record,
        # not evidence that any parent checkpoint exists or has been verified.
        weight_origin = _issue(weight_record)
        weight_origin = bind_origin_to_config_factory(
            weight_origin, selector=FACTORY, identity_sha256=self.factory_identity,
        )
        run_root = Path(self._temp.name) / "weight-only-refusal"
        with OutputReservation(run_root, mode="new_run"):
            self._write_synthetic_reserved_origin(run_root, weight_origin)
            with self.assertRaisesRegex(ValueError, "fresh start requires"):
                self._call_factory(run_root=run_root, origin=weight_origin,
                    attestation=attestation, world_size=1)


if __name__ == "__main__":
    unittest.main()

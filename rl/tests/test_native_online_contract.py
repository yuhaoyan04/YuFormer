"""Contracts for the public eight-rank native online diagnostic."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sys
RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "experiments" / "native_online_diagnostic"))

from online_driver import (FACTORY, FACTORY_DEPS, SYNTHETIC_CONTEXT,
    _create_persistent_fixtures, _fixture_files, _validate_persistent_fixtures)
from yuformer_rl_ext.rl_online_gpu_config import build_config, make_source_attestation
from yuformer_rl_ext.rl_online_gpu_rankzero_callbacks import (
    _pool_config, _score_response, configure_sampler_model, worker_model_factory,
)
from yuformer_rl_ext.rl_online_gpu_worker import _load_previous_fresh_result
from yuformer_rl_ext.rl_dcp_recipe import ModelConfig
from yuformer_rl_ext.actor import RLTitanActor
from yuformer_rl_ext.rl_origin_launcher import (make_fresh_origin,
    bind_origin_to_config_factory, load_same_run_origin, write_origin_once)
from yuformer_rl_ext.rl_production_launcher import LaunchSpec, _factory_identity
from yuformer_rl.tensor_cached_sampler import model_config_sha256
from yuformer_rl.schema4_sampler_pool import (
    Schema4SamplerPoolConfig, build_schema4_sampler_pool,
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


class NativeOnlineContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="rl-online-v6-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tokenizer, self.model_yaml = _fixture_files(self.root)
        self.attestation = make_source_attestation(
            tokenizer_path=str(self.tokenizer), model_config_path=str(self.model_yaml),
            context_handoff_sha256=SYNTHETIC_CONTEXT)
        self.model_config = ModelConfig.from_preset("tiny", self.model_yaml)
        self.semantic_sha = model_config_sha256(SimpleNamespace(config=self.model_config))

    def _typed_config(self):
        origin = make_fresh_origin(model_config_path=str(self.model_yaml),
            source_attestation_sha256=self.attestation.sha256, training_seed=1729,
            initial_load_path=None, model_only=False, hf_load=False)
        identity = _factory_identity(FACTORY, FACTORY_DEPS)
        origin = bind_origin_to_config_factory(origin, selector=FACTORY, identity_sha256=identity)
        return build_config(run_root=str(self.root / "fresh-run"), run_intent="new_run",
            origin=origin, config_factory_selector=FACTORY,
            config_factory_identity_sha256=identity,
            model_config_path=str(self.model_yaml), tokenizer_path=str(self.tokenizer),
            training_seed=1729, source_attestation_sha256=self.attestation.sha256,
            world_size=8, context_handoff_sha256=SYNTHETIC_CONTEXT,
            selected_gpu_indices=list(range(8)))

    def test_real_factory_keeps_yaml_and_semantic_model_identities_distinct(self):
        self.assertEqual(hashlib.sha256(self.model_yaml.read_bytes()).hexdigest(),
                         self.attestation.model_config_sha256)
        self.assertEqual(configure_sampler_model(self.model_config.to_dict(), self.semantic_sha),
                         self.semantic_sha)
        sampler_model = worker_model_factory(self.model_config.to_dict())
        self.assertEqual(model_config_sha256(sampler_model), self.semantic_sha)
        with self.assertRaises(ValueError):
            configure_sampler_model(self.model_config.to_dict(), "0" * 64)
        config = self._typed_config()
        self.assertEqual(config.training.steps, 2)
        self.assertEqual(config.training.global_batch_size, 16)
        self.assertEqual(config.parallelism.data_parallel_replicate_degree, 8)
        self.assertEqual(config.parallelism.data_parallel_shard_degree, 1)
        self.assertEqual(config.action_objective.kl_beta, 0.0)
        self.assertFalse(config.checkpoint.initial_load_model_only)
        self.assertFalse(config.checkpoint.last_save_model_only)
        self.assertEqual(config.checkpoint.async_mode, "disabled")

    def test_real_cpu_actor_returns_masked_logp_used_by_rollout_scorer(self):
        config = self._typed_config()
        actor_config = config.model_spec.model
        self.assertIs(getattr(actor_config, "_owner", None), RLTitanActor)
        actor = RLTitanActor(actor_config).eval()
        import torch
        input_ids = torch.tensor([[1, 2]], dtype=torch.long)
        next_ids = torch.tensor([[2, 7]], dtype=torch.long)
        mask = torch.tensor([[False, True]], dtype=torch.bool)
        attention = torch.ones_like(input_ids, dtype=torch.bool)
        with torch.no_grad():
            native_logp = actor(input_ids, next_token_ids=next_ids,
                response_mask=mask, attention_mask=attention)
        self.assertEqual(tuple(native_logp.shape), (1, 2))
        self.assertEqual(float(native_logp[0, 0]), 0.0)
        self.assertTrue(torch.isfinite(native_logp[0, 1]))
        scored = _score_response(actor, (7,))
        self.assertEqual(len(scored), 1)
        torch.testing.assert_close(torch.tensor(scored), native_logp[mask].float().cpu())

    def test_actual_sampler_config_identity_roundtrip_keeps_replica_topology(self):
        configure_sampler_model(self.model_config.to_dict(), self.semantic_sha)
        run = self.root / "run"
        checkpoint = SimpleNamespace(folder=str(run / "rl-dcp"),
            dcp_checkpoint_contract_sha256="a" * 64,
            expected_parent_weight_sha256_by_rank_json="{}")
        trainer_config = SimpleNamespace(checkpoint=checkpoint, rl_identity="b" * 64,
            run_origin_identity_sha256="c" * 64, window_source_identity="d" * 64)
        trainer = SimpleNamespace(config=trainer_config)
        journal = SimpleNamespace(directory=(run / "online-rollouts").resolve())
        pool_config = _pool_config(trainer, journal)
        identity = pool_config.identity_dict()
        self.assertEqual(identity["schema"], "schema4-sampler-process-pool-replica8-v1")
        self.assertEqual(identity["trainer_topology_variant"], "replica8_shard1_v1")
        # Exercise the real canonical identity parser/typed constructor while
        # preventing only the final process-spawn build operation.
        with patch.object(Schema4SamplerPoolConfig, "build", lambda self: self):
            parsed = build_schema4_sampler_pool(_canonical(identity))
        self.assertEqual(parsed.trainer_dp_world_size, 8)
        self.assertEqual(parsed.trainer_topology_variant, "replica8_shard1_v1")
        self.assertEqual(json.loads(parsed.model_config_json), self.model_config.to_dict())

    def test_actual_window_builder_constructs_all_batch_tensors_on_trainer_device(self):
        import torch
        import yuformer_rl_ext.rl_online_gpu_rankzero_callbacks as cb
        trainer = SimpleNamespace(device=torch.device("cpu:0"), model_parts=[object()],
            config=SimpleNamespace(action_objective=SimpleNamespace(kl_beta=0.0)))
        rows=[SimpleNamespace(response_ids=(4,0), behavior_logprobs=(-0.4,-0.4),reward=0.0),
              SimpleNamespace(response_ids=(5,), behavior_logprobs=(-0.4,),reward=1.0)]
        real_tensor=torch.tensor
        with patch.object(cb,"_LOCAL_TRAINER",trainer), patch.object(cb,"_score_response",lambda actor,ids:tuple(-0.4 for _ in ids)), patch.object(torch,"tensor",wraps=real_tensor) as factory:
            batch,=cb.window_builder(groups=[rows],dp_rank=0,dp_world_size=8,gradient_accumulation_steps=1,local_batch_size=2,seq_len=3)
        calls=[x for x in factory.call_args_list if x.kwargs.get("device")==trainer.device]
        self.assertEqual(len(calls),6)
        self.assertEqual(batch.actor_inputs["response_mask"].tolist(),[[False,True,True],[False,True,False]])
        self.assertEqual(batch.advantages.tolist(),[-1.0,1.0])
        for value in [*batch.actor_inputs.values(),batch.behavior_logp,batch.advantages,batch.reference_logp]:
            self.assertEqual(value.device.type,"cpu")
            self.assertTrue(torch.isfinite(value).all())

    def test_restore_head_uses_actual_journal_digest_and_rotates_only_lease_epoch(self):
        from yuformer_rl.durable_rollouts import RolloutJournal
        from yuformer_rl_ext.rl_online_gpu_worker import _verify_restored_policy_head
        values={"epoch":1,"version":2,"weights":"f"*64}
        fake=SimpleNamespace(schema_version=4,config={"run_sha256":"a"*64,"trainer_incarnation":"b"*64,"model_config_sha256":"c"*64,"sampler_contract_sha256":"d"*64},meta=values.__getitem__)
        previous=RolloutJournal.sampler_policy_head(fake)
        values["epoch"]=2;current=RolloutJournal.sampler_policy_head(fake)
        self.assertNotEqual(previous["policy_head_sha256"],current["policy_head_sha256"])
        self.assertEqual(_verify_restored_policy_head(previous,current),current)
        with self.assertRaisesRegex(ValueError,"EPOCH_NOT_ADVANCED"):_verify_restored_policy_head(previous,previous)
        values["weights"]="e"*64;changed=RolloutJournal.sampler_policy_head(fake)
        with self.assertRaisesRegex(ValueError,"IDENTITY_CHANGED"):_verify_restored_policy_head(previous,changed)
        current["policy_head_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"HEAD_DIGEST"):_verify_restored_policy_head(previous,current)

    def test_actual_driver_restore_result_guard_enforces_structured_weight_identity(self):
        from online_driver import _verify_restore_result_heads
        from yuformer_rl.durable_rollouts import RolloutJournal
        values={"epoch":2,"version":2,"weights":"f"*64}
        fake=SimpleNamespace(schema_version=4,config={"run_sha256":"a"*64,"trainer_incarnation":"b"*64,"model_config_sha256":"c"*64,"sampler_contract_sha256":"d"*64},meta=values.__getitem__)
        previous=RolloutJournal.sampler_policy_head(fake);values["epoch"]=3;current=RolloutJournal.sampler_policy_head(fake)
        wrap=lambda h:{"policy_head":h,"policy_head_sha256":h["policy_head_sha256"]}
        self.assertEqual(_verify_restore_result_heads(wrap(previous),wrap(current)),current)
        wrong=wrap(current);wrong["policy_head_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"STRUCTURED_POLICY_HEAD"):_verify_restore_result_heads(wrap(previous),wrong)
        values["weights"]="e"*64
        with self.assertRaisesRegex(ValueError,"IDENTITY_CHANGED"):_verify_restore_result_heads(wrap(previous),wrap(RolloutJournal.sampler_policy_head(fake)))

    def test_public_driver_main_paths_select_repository_rl_source(self):
        import os
        import sys
        from online_driver import _add_paths
        repo=Path(__file__).resolve().parents[2]
        with patch.object(sys,"path",[]), patch.dict(os.environ,{},clear=False):
            _add_paths(repo,repo/"rl/backends/torchtitan")
            self.assertEqual(sys.path[0],str(repo/"rl/backends/torchtitan"))
            self.assertEqual(sys.path[1],str(repo/"rl/src"))
            self.assertNotIn(str(repo/"rl/backends/src"),sys.path)
            self.assertEqual(os.environ["YUFORMER_ROOT"],str(repo))

    def test_persistent_synthetic_fixtures_survive_phase_boundary(self):
        run_root = self.root / "diagnostic-run"
        tokenizer, model_yaml = _create_persistent_fixtures(run_root)
        paths = (tokenizer / "tokenizer.json", tokenizer / "tokenizer_config.json", model_yaml)
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        again_tokenizer, again_yaml = _validate_persistent_fixtures(
            run_root.parent / ("." + run_root.name + ".rl-online-fixtures"))
        after_paths = (again_tokenizer / "tokenizer.json",
                       again_tokenizer / "tokenizer_config.json", again_yaml)
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in after_paths}
        self.assertEqual(before, after)

    def test_same_run_factory_uses_stored_origin_without_model_only_reload(self):
        run_root = self.root / "persisted-run"
        run_root.mkdir(mode=0o700)
        fresh_origin = make_fresh_origin(model_config_path=str(self.model_yaml),
            source_attestation_sha256=self.attestation.sha256, training_seed=1729,
            initial_load_path=None, model_only=False, hf_load=False)
        factory_id = _factory_identity(FACTORY, FACTORY_DEPS)
        bound = bind_origin_to_config_factory(fresh_origin, selector=FACTORY,
                                              identity_sha256=factory_id)
        write_origin_once(run_root, bound)
        stored = load_same_run_origin(run_root,
            source_attestation_sha256=self.attestation.sha256,
            model_config_path=str(self.model_yaml))
        # Operational typed resume requires its checkpoint directory. This
        # empty synthetic directory is not a tensor-save/restore proof.
        (run_root / "rl-dcp").mkdir()
        config = build_config(run_root=str(run_root), run_intent="same_run_resume",
            origin=stored, config_factory_selector=FACTORY,
            config_factory_identity_sha256=factory_id,
            model_config_path=str(self.model_yaml), tokenizer_path=str(self.tokenizer),
            training_seed=1729, source_attestation_sha256=self.attestation.sha256,
            world_size=8, context_handoff_sha256=SYNTHETIC_CONTEXT,
            selected_gpu_indices=list(range(8)))
        self.assertEqual(config.checkpoint.run_intent, "same_run_resume")
        self.assertIsNone(config.checkpoint.initial_load_path)
        self.assertFalse(config.checkpoint.initial_load_model_only)
        self.assertFalse(config.checkpoint.last_save_model_only)
        self.assertEqual(config.training.steps, 2)

    def test_restore_phase_fails_closed_without_fresh_phase_receipt(self):
        with self.assertRaises(FileNotFoundError):
            _load_previous_fresh_result(self.root / "missing-fresh-result.json")

    def _launch_spec(self, run_intent, *, selector=FACTORY, dependencies=None,
                     diagnostic_phase=None):
        phase_dependencies = (
            "yuformer_rl_ext.rl_online_gpu_phases:run_fresh_step1",
            "yuformer_rl_ext.rl_online_gpu_phases:run_continue_step1_to_step2",
            "yuformer_rl_ext.rl_online_gpu_phases:run_restore_step2",
        )
        if dependencies is None:
            dependencies = tuple(dict.fromkeys(tuple(FACTORY_DEPS) + phase_dependencies))
        if diagnostic_phase is None:
            diagnostic_phase = ("fresh" if run_intent == "new_run" else "restore") if selector == FACTORY else ""
        name = selector.split(":", 1)[0].split(".")[-1]
        run_root = str((self.root / ("spec-" + run_intent + "-" + name)).resolve())
        return LaunchSpec(
            schema="yuformer-rl-launch-spec-v5",
            run_root=run_root,
            run_intent=run_intent,
            origin_manifest_sha256="a" * 64,
            config_factory_selector=selector,
            config_factory_identity_sha256=_factory_identity(selector, dependencies),
            config_factory_dependencies_json=json.dumps(list(dependencies), separators=(",", ":")),
            factory_kwargs_json="{}",
            expected_config_sha256="b" * 64,
            nproc_per_node=8,
            rendezvous_timeout_seconds=60,
            mode="gpu_qualification",
            launch_id=("c" if run_intent == "new_run" else "d") * 32,
            production_approval_sha256="",
            resource_approval_sha256="",
            cpu_runner_selector="",
            cpu_runner_identity_sha256="",
            cpu_runner_dependencies_json="[]",
            cpu_runner_args_json="{}",
            node_control_source_root=str((self.root / "synthetic-node-control-src").resolve()),
            node_control_identity_sha256="8035c416bab7520fb630f954d7ed40e73bf2ccd326ce6368e63f1f10047cb8f5",
            node_output_dir=run_root,
            diagnostic_phase=diagnostic_phase,
        )

    def test_actual_launch_spec_admits_each_phase_with_bound_factory(self):
        for phase, intent in (("fresh", "new_run"),
                              ("continue", "same_run_resume"),
                              ("restore", "same_run_resume")):
            with self.subTest(phase=phase):
                spec = self._launch_spec(intent, diagnostic_phase=phase)
                self.assertEqual(spec.config_factory_selector, FACTORY)
                self.assertEqual(spec.nproc_per_node, 8)
                self.assertEqual(spec.mode, "gpu_qualification")
                self.assertIsNone(spec.validate())

    def test_actual_launch_spec_rejects_phase_intent_mismatch(self):
        spec = self._launch_spec("new_run", diagnostic_phase="continue")
        with self.assertRaisesRegex(ValueError, "phase/intent"):
            spec.validate()

    def test_actual_launch_spec_rejects_missing_phase_worker_dependency(self):
        spec = self._launch_spec("new_run", dependencies=tuple(
            value for value in FACTORY_DEPS
            if not value.startswith("yuformer_rl_ext.rl_online_gpu_phases:")),
                                 diagnostic_phase="fresh")
        with self.assertRaisesRegex(ValueError, "worker functions"):
            spec.validate()

    def test_actual_launch_spec_rejects_legacy_tiny_canary_same_run_resume(self):
        old_tiny = "yuformer_rl_ext.rl_gpu_tiny_config:build_config"
        spec = self._launch_spec("same_run_resume", selector=old_tiny, dependencies=())
        with self.assertRaisesRegex(ValueError, "GPU diagnostic factory/intent is not admitted"):
            spec.validate()


if __name__ == "__main__":
    unittest.main()

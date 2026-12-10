"""Small stdlib-origin and rendezvous fixtures; no model/checkpoint assets."""
from __future__ import annotations

import hashlib
import errno
from dataclasses import replace
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from yuformer_rl_ext.rl_origin_launcher import (
    OriginManifest, OutputReservation, ParentVerifierApproval,
    bind_origin_to_config_factory, make_fresh_origin,
    load_same_run_origin, revalidate_new_run_origin_for_recipe,
    validate_origin_for_recipe, write_origin_once,
)
import yuformer_rl_ext.rl_production_launcher as launcher_module
from yuformer_rl_ext.rl_production_launcher import (
    LaunchSpec, RankAgreement, _factory_identity, _write_active_owner,
    invoke_cpu_method_shell_runner, validate_worker_roster,
)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


class TrustedOriginTests(unittest.TestCase):
    def test_fresh_manifest_round_trip_and_worker_revalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.yaml"
            model.write_text("model: tiny\n", encoding="utf-8")
            issued = make_fresh_origin(model_config_path=model,
                source_attestation_sha256=_sha("source"), training_seed=17,
                initial_load_path=None, model_only=False, hf_load=False)
            issued = bind_origin_to_config_factory(issued,
                selector="example.factory:build", identity_sha256=_sha("factory"))
            restored = OriginManifest.parse(issued.manifest.serialized())
            worker_origin = revalidate_new_run_origin_for_recipe(restored,
                model_config_path=model, source_attestation_sha256=_sha("source"),
                training_seed=17, config_factory_selector="example.factory:build",
                config_factory_identity_sha256=_sha("factory"))
            self.assertEqual(worker_origin.manifest.sha256, issued.manifest.sha256)
            worker_origin.verify()
            with self.assertRaisesRegex(ValueError, "seed config"):
                revalidate_new_run_origin_for_recipe(restored,
                    model_config_path=model, source_attestation_sha256=_sha("source"),
                    training_seed=18, config_factory_selector="example.factory:build",
                    config_factory_identity_sha256=_sha("factory"))

    def test_same_run_weight_origin_does_not_reopen_parent_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.yaml"
            model.write_text("model: tiny\n", encoding="utf-8")
            parent = Path(tmp) / "deleted-parent-generation"
            record = OriginManifest(
                schema="yuformer-rl-origin-manifest-v1",
                origin_kind="weight_only_new_run",
                initial_state_identity_sha256=_sha("parent-initial-state"),
                evidence_manifest_sha256=_sha("parent-evidence"),
                verification_contract_sha256=_sha("parent-verifier-contract"),
                source_attestation_sha256=_sha("source"),
                model_config_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                training_seed=None,
                parent_proof={
                    "checkpoint_path": str(parent),
                    "expected_actor_weight_sha256_by_rank": {"0": _sha("actor")},
                },
                parent_verifier_selector="not_installed.parent_verifier:verify",
                parent_verifier_identity_sha256=_sha("verifier"),
                parent_approval_receipt_sha256=_sha("approval"),
                parent_verifier_dependencies_json="[]",
                config_factory_selector="example.factory:build",
                config_factory_identity_sha256=_sha("factory"),
            )
            saved = OriginManifest.parse(record.serialized())
            parent_origin = validate_origin_for_recipe(saved,
                run_intent="same_run_resume", model_config_path=model,
                source_attestation_sha256=_sha("source"), training_seed=None,
                config_factory_selector="example.factory:build",
                config_factory_identity_sha256=_sha("factory"))
            self.assertFalse(parent.exists())
            self.assertEqual(parent_origin.manifest.sha256, saved.sha256)
            with self.assertRaisesRegex(ValueError, "source attestation"):
                validate_origin_for_recipe(saved,
                    run_intent="same_run_resume", model_config_path=model,
                    source_attestation_sha256=_sha("changed-source"), training_seed=None,
                    config_factory_selector="example.factory:build",
                    config_factory_identity_sha256=_sha("factory"))

    def test_fresh_start_rejects_any_external_load_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.yaml"
            model.write_text("model: tiny\n", encoding="utf-8")
            for kwargs in (
                {"initial_load_path": "/checkpoint", "model_only": True, "hf_load": False},
                {"initial_load_path": None, "model_only": False, "hf_load": True},
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    make_fresh_origin(model_config_path=model,
                        source_attestation_sha256=_sha("source"), training_seed=17,
                        **kwargs)

    def test_origin_bytes_are_canonical_and_write_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            model = Path(tmp) / "model.yaml"
            model.write_text("model: tiny\n", encoding="utf-8")
            origin = make_fresh_origin(model_config_path=model,
                source_attestation_sha256=_sha("source"), training_seed=1,
                initial_load_path=None, model_only=False, hf_load=False)
            origin = bind_origin_to_config_factory(origin,
                selector="example.factory:build", identity_sha256=_sha("factory"))
            self.assertEqual(write_origin_once(root, origin), origin.manifest.sha256)
            saved = (root / "rl-origin-manifest.json").read_bytes()
            self.assertEqual(OriginManifest.parse(saved).sha256, origin.manifest.sha256)
            resumed = load_same_run_origin(root,
                source_attestation_sha256=_sha("source"), model_config_path=model)
            self.assertEqual(resumed.manifest.sha256, origin.manifest.sha256)
            with self.assertRaises(ValueError):
                load_same_run_origin(root,
                    source_attestation_sha256=_sha("other-source"), model_config_path=model)
            with self.assertRaises(FileExistsError):
                write_origin_once(root, origin)
            self.assertEqual((root / "rl-origin-manifest.json").read_bytes(), saved)

    def test_persisted_origin_requires_exact_config_factory_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            model = Path(tmp) / "model.yaml"
            model.write_text("model: tiny\n", encoding="utf-8")
            unbound = make_fresh_origin(model_config_path=model,
                source_attestation_sha256=_sha("source"), training_seed=2,
                initial_load_path=None, model_only=False, hf_load=False)
            with self.assertRaisesRegex(ValueError, "bind the source-pinned config factory"):
                write_origin_once(root, unbound)
            first = bind_origin_to_config_factory(unbound,
                selector="example.factory:build", identity_sha256=_sha("factory-a"))
            second = bind_origin_to_config_factory(unbound,
                selector="example.factory:build", identity_sha256=_sha("factory-b"))
            self.assertNotEqual(first.manifest.sha256, second.manifest.sha256)
            write_origin_once(root, first)

    def test_output_reservation_serializes_new_run_and_requires_resume_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            target = parent / "run"
            with OutputReservation(target, mode="new_run"):
                self.assertTrue(target.is_dir())
                with self.assertRaises(RuntimeError):
                    with OutputReservation(target, mode="same_run_resume"):
                        self.fail("second owner must not acquire the held lock")
            with self.assertRaises(FileExistsError):
                with OutputReservation(target, mode="new_run"):
                    self.fail("new-run must not reuse an existing output")
            with OutputReservation(target, mode="same_run_resume"):
                self.assertTrue(target.is_dir())

    def test_output_reservation_rejects_symlinked_ancestor(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            real_parent = base / "real" / "nested"
            real_parent.mkdir(parents=True)
            alias = base / "alias"
            alias.symlink_to(base / "real", target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink ancestors"):
                with OutputReservation(alias / "nested" / "run", mode="new_run"):
                    self.fail("path aliases must not obtain a different launch lock")

    def test_active_owner_quarantine_blocks_relaunch(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root = parent / "run"
            root.mkdir()
            _write_active_owner(root, launch_id="a" * 32)
            with self.assertRaisesRegex(RuntimeError, "quarantine"):
                with OutputReservation(root, mode="same_run_resume"):
                    self.fail("a parent crash must leave a persistent relaunch fence")

    def test_rank_agreement_accepts_equal_and_rejects_drift(self):
        for values, expected_error in ((["a" * 64, "a" * 64], None),
                                       (["a" * 64, "b" * 64], ValueError)):
            with self.subTest(values=values), tempfile.TemporaryDirectory() as tmp:
                rendezvous = Path(tmp) / "ranks"
                rendezvous.mkdir()
                errors = []

                def worker(rank):
                    try:
                        RankAgreement(rendezvous, world_size=2, rank=rank,
                            timeout_seconds=2).agree(values[rank])
                    except Exception as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=worker, args=(rank,)) for rank in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=3)
                self.assertTrue(all(not thread.is_alive() for thread in threads))
                if expected_error is None:
                    self.assertEqual(errors, [])
                else:
                    self.assertEqual(len(errors), 2)
                    self.assertTrue(all(isinstance(exc, expected_error) for exc in errors))

    def test_rank_agreement_waits_for_atomic_complete_record_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = Path(tmp) / "ranks"
            rendezvous.mkdir()
            rank0_staged = threading.Event()
            allow_rank0_publish = threading.Event()
            rank1_observed_rank0_absent = threading.Event()
            rank_done = [threading.Event(), threading.Event()]
            errors = []
            real_replace = launcher_module.os.replace
            real_present = launcher_module._rank_record_present

            def controlled_replace(source, destination):
                if Path(destination).name == "rank-0.json":
                    rank0_staged.set()  # partial bytes were fully written and fsynced
                    if not allow_rank0_publish.wait(5):
                        raise TimeoutError("fixture did not release rank-zero publication")
                return real_replace(source, destination)

            def observed_present(path):
                present = real_present(path)
                if (Path(path).name == "rank-0.json" and not present
                        and threading.current_thread() is threads[1]):
                    rank1_observed_rank0_absent.set()
                return present

            def worker(rank):
                try:
                    RankAgreement(rendezvous, world_size=2, rank=rank,
                        timeout_seconds=5).agree("a" * 64)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    rank_done[rank].set()

            threads = [threading.Thread(target=worker, args=(rank,)) for rank in range(2)]
            try:
                with patch.object(launcher_module.os, "replace", controlled_replace), \
                        patch.object(launcher_module, "_rank_record_present", observed_present):
                    threads[0].start()
                    self.assertTrue(rank0_staged.wait(5))
                    marker = rendezvous / "rank-0.json"
                    self.assertFalse(marker.exists())
                    with self.assertRaises(BlockingIOError):
                        RankAgreement(rendezvous, world_size=2, rank=0,
                            timeout_seconds=1).agree("b" * 64)
                    self.assertEqual(len(list(rendezvous.glob(".rank-0.json.*.partial"))), 1)
                    threads[1].start()
                    self.assertTrue(rank1_observed_rank0_absent.wait(5))
                    self.assertFalse(rank_done[1].is_set())
                    allow_rank0_publish.set()
                    for thread in threads:
                        thread.join(timeout=6)
                self.assertTrue(all(not thread.is_alive() for thread in threads))
                self.assertEqual(errors, [])
                self.assertTrue(all(event.is_set() for event in rank_done))
                self.assertTrue((rendezvous / "rank-0.json").is_file())
                self.assertTrue((rendezvous / "rank-1.json").is_file())
                self.assertEqual(list(rendezvous.glob(".rank-*.json.*.partial")), [])
            finally:
                allow_rank0_publish.set()
                for thread in threads:
                    if thread.ident is not None:
                        thread.join(timeout=6)

    def test_rank_agreement_duplicate_rank_cannot_overwrite_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = Path(tmp) / "ranks"
            rendezvous.mkdir()
            writer = RankAgreement(rendezvous, world_size=1, rank=0, timeout_seconds=1)
            writer.agree("a" * 64)
            path = rendezvous / "rank-0.json"
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                writer.agree("b" * 64)
            self.assertEqual(path.read_bytes(), before)

    def test_launch_spec_roundtrip_and_bounds(self):
        runner_selector = "yuformer_rl_ext.rl_production_launcher:validate_worker_roster"
        spec = LaunchSpec(schema="yuformer-rl-launch-spec-v3", run_root="/tmp/run",
            run_intent="new_run", origin_manifest_sha256=_sha("origin"),
            config_factory_selector="example.module:build",
            config_factory_identity_sha256=_sha("factory"),
            config_factory_dependencies_json="[]",
            factory_kwargs_json="{}", nproc_per_node=2,
            expected_config_sha256=_sha("config"),
            rendezvous_timeout_seconds=30, mode="cpu_qualification",
            launch_id="0123456789abcdef0123456789abcdef",
            production_approval_sha256="", resource_approval_sha256="",
            cpu_runner_selector=runner_selector,
            cpu_runner_identity_sha256=_factory_identity(runner_selector, ()),
            cpu_runner_dependencies_json="[]", cpu_runner_args_json="{}")
        self.assertEqual(LaunchSpec.parse(spec.serialized()), spec)
        bad = replace(spec, nproc_per_node=0)
        with self.assertRaises(ValueError):
            bad.validate()

    def test_worker_roster_requires_exact_world_size_before_config(self):
        self.assertEqual(validate_worker_roster(
            {"RANK": "1", "WORLD_SIZE": "2", "LOCAL_RANK": "1"},
            expected_world_size=2), (1, 2))
        for environ in (
            {"RANK": "0", "WORLD_SIZE": "1"},
            {"RANK": "2", "WORLD_SIZE": "2"},
            {"RANK": "0", "WORLD_SIZE": "2", "LOCAL_RANK": "2"},
        ):
            with self.subTest(environ=environ), self.assertRaises(ValueError):
                validate_worker_roster(environ, expected_world_size=2)

    def test_cpu_runner_dispatch_does_not_call_accelerator_config_build(self):
        class ConfigShell:
            def build(self):
                raise AssertionError("CPU qualification must not call Config.build")

        config = ConfigShell()
        observed = []

        def runner(**kwargs):
            observed.append(kwargs)
            return "method-shell"

        result = invoke_cpu_method_shell_runner(runner, config=config,
            run_root=Path("/tmp/tiny-run"), rank=1, world_size=2,
            launch_id="c" * 32, runner_args={"updates": 1})
        self.assertEqual(result, "method-shell")
        self.assertEqual(observed, [{"config": config, "run_root": Path("/tmp/tiny-run"),
            "rank": 1, "world_size": 2, "launch_id": "c" * 32,
            "runner_args": {"updates": 1}}])

    def test_origin_publisher_handles_eperm_fallback_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            model = Path(tmp) / "model.yaml"
            model.write_text("model: tiny\n", encoding="utf-8")
            origin = make_fresh_origin(model_config_path=model,
                source_attestation_sha256=_sha("source"), training_seed=3,
                initial_load_path=None, model_only=False, hf_load=False)
            origin = bind_origin_to_config_factory(origin,
                selector="example.factory:build", identity_sha256=_sha("factory"))
            with patch("yuformer_sft.publication.os.link",
                       side_effect=OSError(errno.EPERM, "workspace link denied")):
                write_origin_once(root, origin)
            target = root / "rl-origin-manifest.json"
            before = target.read_bytes()
            self.assertEqual(OriginManifest.parse(before).sha256, origin.manifest.sha256)
            with self.assertRaises(FileExistsError):
                write_origin_once(root, origin)
            self.assertEqual(target.read_bytes(), before)

    def test_parent_verifier_is_closed_until_release_pin_exists(self):
        approval = ParentVerifierApproval(
            schema="yuformer-parent-weight-verifier-approval-v1",
            status="PASS_RL_PARENT_WEIGHT_VERIFIER", selector="example:verify",
            verifier_identity_sha256=_sha("verifier"),
            reader_contract_sha256=_sha("reader"),
            approval_receipt_sha256=_sha("receipt"),
            dependency_selectors_json="[]")
        with self.assertRaisesRegex(ValueError, "not pinned"):
            approval.validate()


if __name__ == "__main__":
    unittest.main()

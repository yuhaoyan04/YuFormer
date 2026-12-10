"""Launcher-owned rank record cleanup; never run a trainer or torchrun here."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import yuformer_rl_ext.rl_production_launcher as launcher


class _FakeChild:
    pid = 987654321

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0


class RankRendezvousCleanupTests(unittest.TestCase):
    def _rank_files(self, directory: Path, count: int = 2) -> None:
        for rank in range(count):
            marker = directory / f"rank-{rank}.json"
            marker.write_text('{"rank":%d}' % rank, encoding="ascii")
            (directory / f".{marker.name}.publication.lock").touch()

    def test_known_records_and_locks_removed_only_after_group_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "ranks"
            directory.mkdir()
            self._rank_files(directory)
            with patch.object(launcher, "_process_group_alive", return_value=False):
                launcher._cleanup_rank_rendezvous(directory, world_size=2, pgid=1234)
            self.assertFalse(directory.exists())

    def test_live_group_or_lock_refuses_without_deleting_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "ranks"
            directory.mkdir()
            self._rank_files(directory, count=1)
            marker = directory / "rank-0.json"
            lock = directory / ".rank-0.json.publication.lock"
            with patch.object(launcher, "_process_group_alive", return_value=True):
                with self.assertRaisesRegex(RuntimeError, "process group is alive"):
                    launcher._cleanup_rank_rendezvous(directory, world_size=1, pgid=1234)
            self.assertTrue(marker.is_file())
            self.assertTrue(lock.is_file())

            import fcntl
            fd = lock.open("r+b")
            try:
                fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(launcher, "_process_group_alive", return_value=False):
                    with self.assertRaisesRegex(RuntimeError, "publication lock is still held"):
                        launcher._cleanup_rank_rendezvous(directory, world_size=1, pgid=1234)
                self.assertTrue(marker.is_file())
                self.assertTrue(lock.is_file())
            finally:
                fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
                fd.close()

    def test_unknown_partial_is_preserved_and_prevents_rmdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "ranks"
            directory.mkdir()
            self._rank_files(directory, count=1)
            partial = directory / ".rank-0.json.123.abc.partial"
            partial.write_bytes(b"unfinished evidence")
            with patch.object(launcher, "_process_group_alive", return_value=False):
                with self.assertRaises(OSError):
                    launcher._cleanup_rank_rendezvous(directory, world_size=1, pgid=1234)
            self.assertTrue(partial.is_file())
            self.assertEqual(list(directory.iterdir()), [partial])

    def test_launch_finally_removes_the_actual_rank_lock_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            manifest = SimpleNamespace(sha256="a" * 64,
                config_factory_selector="fixture:build",
                config_factory_identity_sha256="b" * 64)
            origin = SimpleNamespace(manifest=manifest,
                attestation=lambda: SimpleNamespace(sha256="d" * 64))
            config = SimpleNamespace(window_source_identity="c" * 64,
                debug=SimpleNamespace(seed=913))
            created_rendezvous = []

            def fake_popen(argv, **kwargs):
                spec_path = Path(argv[-1])
                spec = launcher.LaunchSpec.parse(spec_path.read_bytes())
                rendezvous = root.parent / f".{root.name}.rl-launch-ranks-{spec.launch_id}"
                self._rank_files(rendezvous, count=spec.nproc_per_node)
                created_rendezvous.append(rendezvous)
                return _FakeChild()

            with (
                patch.object(launcher, "_factory_identity", return_value="b" * 64),
                patch.object(launcher, "_resolve_factory", return_value=lambda **kwargs: config),
                patch.object(launcher, "_validate_built_config"),
                patch.object(launcher, "validate_origin_for_recipe"),
                patch.object(launcher, "stable_config_sha256", return_value="e" * 64),
                patch.object(launcher, "load_same_run_origin", return_value=origin),
                patch.object(launcher, "_write_active_owner"),
                patch.object(launcher, "_remove_active_owner"),
                patch.object(launcher, "_terminate_process_group"),
                patch.object(launcher, "_process_group_alive", return_value=False),
                patch.object(launcher.subprocess, "Popen", side_effect=fake_popen),
            ):
                result = launcher.launch(run_root=root, run_intent="same_run_resume",
                    origin=None, config_factory_selector="fixture:build",
                    config_factory_dependencies=(),
                    factory_kwargs={"model_config_path": "/unused/model.json",
                        "source_attestation_sha256": "c" * 64},
                    nproc_per_node=2, timeout_seconds=10, mode="cpu_qualification",
                    cpu_runner_selector="fixture:runner")
            self.assertEqual(result, 0)
            self.assertEqual(len(created_rendezvous), 1)
            self.assertFalse(created_rendezvous[0].exists())


if __name__ == "__main__":
    unittest.main()

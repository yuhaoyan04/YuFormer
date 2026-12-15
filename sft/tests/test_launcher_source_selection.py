"""Complete fake-module launcher preflight tests; standard library only; not run here."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace


RUN_LAUNCHER = r'''
import runpy, sys, types
fake_torch = types.ModuleType("torch")
fake_torch.cuda = types.SimpleNamespace(is_initialized=lambda: False)
sys.modules["torch"] = fake_torch
launcher = sys.argv.pop(1)
sys.argv = [launcher] + sys.argv[1:]
runpy.run_path(launcher, run_name="__main__")
'''
FAKE_CONFIG = '''
import os, sys
from pathlib import Path
from types import SimpleNamespace

def build_config(contract):
    expected = Path(os.environ["EXPECTED_VENDOR_ROOT"]).resolve()
    assert Path(sys.path[0]).resolve() == expected, (sys.path[0], expected)
    import torchtitan
    assert Path(torchtitan.__file__).resolve().is_relative_to(expected), torchtitan.__file__
    assert Path(contract["source_roots"][0]).resolve() == expected
    return SimpleNamespace(sft_identity="fake-identity",
        checkpoint=SimpleNamespace(require_initial_model_load=False,
            require_full_state_resume=False, initial_load_path=None,
            initial_load_model_only=False),
        training=SimpleNamespace(steps=2, global_batch_size=4, seq_len=16))
'''


class LauncherSourceSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        repo = os.environ.get("YUFORMER_SFT_REPO_ROOT")
        if repo is None:
            repo = str(Path(__file__).resolve().parents[2])
        self.launcher = Path(repo) / "sft" / "scripts" / "launch_torchtitan_sft.py"
        if not self.launcher.is_file():
            self.fail("set YUFORMER_SFT_REPO_ROOT to the Main checkout containing the launcher")
        self.vendor = self.base / "prepared-vendor"
        self.sft_src = self.base / "sft-src"
        self.model_src = self.base / "model-src"
        self.pretrain_src = self.base / "pretrain-src"
        self.adapter_src = self.base / "sft-adapter-src"
        for root in (self.vendor, self.sft_src, self.model_src, self.pretrain_src, self.adapter_src):
            root.mkdir(parents=True, exist_ok=True)
        self._write_fake_config(self.adapter_src)
        for source in (self.vendor, self.sft_src):
            package = source / "torchtitan"
            package.mkdir()
            (package / "__init__.py").write_text("# synthetic backend candidate or competing source\n")
        self.config = self.base / "contract.json"
        self.config.write_text(json.dumps({
            "source_roots": ["${YUFORMER_POSTTRAIN_TORCHTITAN_ROOT}", "${YUFORMER_SFT_SRC}"],
            "parallel": {"world_size": 1},
            "mode": "qualification",
        }))

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _write_fake_config(root):
        package = root / "yuformer_sft_ext"
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text("\n")
        (package / "config.py").write_text(FAKE_CONFIG)

    def _invoke(self, *, worker, root_override=None, unresolved=False):
        env = dict(os.environ)
        env.update({
            "YUFORMER_SFT_SRC": str(self.sft_src),
            "YUFORMER_MODEL_SRC": str(self.model_src),
            "YUFORMER_PRETRAIN_ADAPTER_ROOT": str(self.pretrain_src),
            "YUFORMER_SFT_ADAPTER_ROOT": str(self.adapter_src),
            "EXPECTED_VENDOR_ROOT": str(root_override or self.vendor),
            "WORLD_SIZE": "1",
        })
        if unresolved:
            env.pop("YUFORMER_POSTTRAIN_TORCHTITAN_ROOT", None)
        else:
            env["YUFORMER_POSTTRAIN_TORCHTITAN_ROOT"] = str(root_override or self.vendor)
        child_code = RUN_LAUNCHER
        child_args = [
            sys.executable, "-c", child_code, str(self.launcher),
            "--config", str(self.config), "--preflight-only",
        ]
        if worker:
            child_args.append("--worker")
        return subprocess.run(child_args, env=env, text=True, capture_output=True, check=False, timeout=15)

    def test_main_preflight_selects_contract_vendor_before_config_import(self):
        result = self._invoke(worker=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS_CONFIG_PREFLIGHT_NOT_GPU_QUALIFICATION", result.stdout)

    def test_fresh_worker_preflight_reselects_same_contract_vendor(self):
        result = self._invoke(worker=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS_CONFIG_PREFLIGHT_NOT_GPU_QUALIFICATION", result.stdout)

    def test_load_policy_hash_changes_for_resume_without_changing_sft_identity(self):
        spec = importlib.util.spec_from_file_location("sft_launcher_policy", self.launcher)
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)

        def fresh_config():
            return SimpleNamespace(sft_identity="fake-identity", checkpoint=SimpleNamespace(
                require_initial_model_load=True, require_full_state_resume=False,
                initial_load_path="/synthetic/parent", initial_load_model_only=True))

        fresh = fresh_config()
        fresh_sha = launcher.checkpoint_load_policy_sha256(fresh)
        resumed = fresh_config()
        launcher._apply_resume_mode(resumed, True)
        resume_sha = launcher.checkpoint_load_policy_sha256(resumed)
        self.assertEqual(fresh.sft_identity, resumed.sft_identity)
        self.assertNotEqual(fresh_sha, resume_sha)
        self.assertIsNone(resumed.checkpoint.initial_load_path)
        self.assertTrue(resumed.checkpoint.require_full_state_resume)
        self.assertFalse(resumed.checkpoint.initial_load_model_only)

    def test_worker_policy_verifier_rejects_missing_and_changed_parent_digest(self):
        spec = importlib.util.spec_from_file_location("sft_launcher_policy", self.launcher)
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        config = SimpleNamespace(sft_identity="fake-identity", checkpoint=SimpleNamespace(
            require_initial_model_load=False, require_full_state_resume=False,
            initial_load_path=None, initial_load_model_only=False))
        with self.assertRaisesRegex(RuntimeError, "missing or malformed"):
            launcher._verify_worker_load_policy(config, {})
        with self.assertRaisesRegex(RuntimeError, "differs from parent"):
            launcher._verify_worker_load_policy(config,
                {"YUFORMER_SFT_LOAD_POLICY_SHA256": "0" * 64})

    def test_missing_vendor_root_fails_before_config_import(self):
        missing = self.base / "not-created"
        result = self._invoke(worker=True, root_override=missing)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("configured SFT TorchTitan source root is missing or invalid", result.stderr)

    def test_unexpanded_vendor_environment_fails_before_config_import(self):
        result = self._invoke(worker=True, unresolved=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unresolved environment paths in SFT contract", result.stderr)


if __name__ == "__main__":
    unittest.main()

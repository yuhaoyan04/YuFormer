"""Synthetic temp-directory test draft for the existing RunLease API. NOT RUN."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

REPO = Path(os.environ.get("YUFORMER_ROOT", Path(__file__).resolve().parents[2])).resolve()
PRETRAIN = REPO / "pretrain/src/yuformer_pretrain"


def load_exact_lease_closure():
    """Load only the two source-pinned modules; avoid package __init__ imports."""
    names = ("yuformer_pretrain", "yuformer_pretrain.config", "yuformer_pretrain.lease", "yaml")
    missing = object()
    previous_modules = {name: sys.modules.get(name, missing) for name in names}
    package = types.ModuleType("yuformer_pretrain")
    package.__path__ = [str(PRETRAIN)]
    sys.modules["yuformer_pretrain"] = package
    sys.modules["yaml"] = types.ModuleType("yaml")
    try:
        for name in ("config", "lease"):
            fullname = f"yuformer_pretrain.{name}"
            spec = importlib.util.spec_from_file_location(fullname, PRETRAIN / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[fullname] = module
            spec.loader.exec_module(module)
        loaded_classes = (sys.modules["yuformer_pretrain.lease"].RunLease,
                          sys.modules["yuformer_pretrain.config"].ConfigError)
    finally:
        for name, previous in previous_modules.items():
            if previous is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return loaded_classes


class ExistingRunLeaseTests(unittest.TestCase):
    def test_real_api_active_refusal_then_normal_release_and_reacquire(self):
        RunLease, ConfigError = load_exact_lease_closure()
        with tempfile.TemporaryDirectory(prefix="synthetic-runlease-") as temp:
            output = Path(temp) / "output"
            owner = RunLease(output, "synthetic-controller",
                heartbeat_seconds=3600.0, stale_seconds=float("inf")).acquire()
            try:
                contender = RunLease(output, "synthetic-gpu-diagnostic",
                    heartbeat_seconds=3600.0, stale_seconds=float("inf"))
                with self.assertRaises(ConfigError):
                    contender.acquire()
                owner.assert_owner()
            finally:
                owner.release()
            successor = RunLease(output, "synthetic-gpu-diagnostic",
                heartbeat_seconds=3600.0, stale_seconds=float("inf")).acquire()
            try:
                successor.assert_owner()
            finally:
                successor.release()


if __name__ == "__main__":
    unittest.main()

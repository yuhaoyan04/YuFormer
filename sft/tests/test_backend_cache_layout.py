"""Source-only verifier layout regressions; intentionally not run here."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends" / "torchtitan"))
from yuformer_sft_ext import backend_contract


class CacheLayoutTests(unittest.TestCase):
    def _minimal_tree(self, root):
        (root / "torchtitan").mkdir(parents=True)
        (root / "torchtitan" / "trainer.py").write_text("# source\n")
        (root / "source.lock.json").write_text("{}\n")
        (root / "source_manifest.json").write_text("{}\n")
        (root / "source_ready.json").write_text("{}\n")
        return {"torchtitan/trainer.py"}

    def test_regular_bytecode_cache_is_ignored_as_non_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = self._minimal_tree(root)
            cache = root / "torchtitan" / "__pycache__"
            cache.mkdir()
            (cache / "trainer.cpython-312.pyc").write_bytes(b"not-read-as-source")
            backend_contract._validate_layout(root, expected)

    def test_unlisted_python_file_remains_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = self._minimal_tree(root)
            (root / "torchtitan" / "unlisted.py").write_text("# extra source\n")
            with self.assertRaises(RuntimeError):
                backend_contract._validate_layout(root, expected)

    def test_symlinked_bytecode_cache_remains_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = self._minimal_tree(root)
            cache = root / "torchtitan" / "__pycache__"
            cache.mkdir()
            target = root.parent / (root.name + ".external-target.pyc")
            (cache / "linked.pyc").symlink_to(target)
            with self.assertRaises(RuntimeError):
                backend_contract._validate_layout(root, expected)


if __name__ == "__main__":
    unittest.main()

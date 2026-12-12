"""Source-only filesystem fallback regression; intentionally not run here."""
import errno
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends" / "torchtitan"))
import prepare_source


class PublishFallbackTests(unittest.TestCase):
    def _stage(self, parent):
        stage = parent / ".stage"
        (stage / "torchtitan").mkdir(parents=True)
        payload = b"# minimal source fixture\n"
        (stage / "torchtitan" / "trainer.py").write_bytes(payload)
        manifest = {
            "schema": "fixture",
            "files": [{
                "path": "torchtitan/trainer.py",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }],
        }
        manifest_raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
        ready_raw = b'{"status":"SOURCE_READY_VERIFIED"}\n'
        lock_raw = b'{"fixture_lock":true}\n'
        (stage / "source.lock.json").write_bytes(lock_raw)
        (stage / "source_manifest.json").write_bytes(manifest_raw)
        (stage / "source_ready.json").write_bytes(ready_raw)
        return stage, manifest_raw, lock_raw, ready_raw

    def test_eperm_rename_uses_exclusive_copy_and_marker_is_last(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            stage, manifest, lock, ready = self._stage(parent)
            output = parent / "prepared"
            with mock.patch.object(prepare_source.os, "rename", side_effect=OSError(errno.EPERM, "shared fs")) as rename:
                mode = prepare_source.publish(
                    stage, output, {"torchtitan/trainer.py"}, lock, manifest, ready
                )
            self.assertEqual(mode, "exclusive_mkdir_verified_copy_fallback")
            rename.assert_called_once()
            self.assertEqual((output / "source_ready.json").read_bytes(), ready)
            self.assertTrue((output / "torchtitan" / "trainer.py").is_file())
            self.assertFalse((output / "prepare_failure.json").exists())

    def test_existing_output_is_never_overwritten_or_modified(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            stage, manifest, lock, ready = self._stage(parent)
            output = parent / "prepared"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("owned elsewhere")
            with self.assertRaises(prepare_source.PrepareError):
                prepare_source.publish(
                    stage, output, {"torchtitan/trainer.py"}, lock, manifest, ready
                )
            self.assertEqual(sentinel.read_text(), "owned elsewhere")
            self.assertFalse((output / "source_ready.json").exists())


if __name__ == "__main__":
    unittest.main()

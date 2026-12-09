import errno
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock


SRC_ROOT = Path(__file__).parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from yuformer_sft.publication import publish_partial_once  # noqa: E402


class PublicationTests(unittest.TestCase):
    def test_hardlink_publication_consumes_partial_and_keeps_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            partial, destination = root / "item.partial", root / "item.json"
            partial.write_bytes(b"complete payload")
            with partial.open("rb") as handle:
                os.fsync(handle.fileno())
            method = publish_partial_once(partial, destination)
            self.assertEqual(method, "hardlink")
            self.assertEqual(destination.read_bytes(), b"complete payload")
            self.assertFalse(partial.exists())
            self.assertTrue((root / ".item.json.publication.lock").is_file())

    def test_eperm_falls_back_under_write_once_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            partial, destination = root / "item.partial", root / "item.json"
            partial.write_bytes(b"fallback payload")
            with partial.open("rb") as handle:
                os.fsync(handle.fileno())
            with mock.patch("yuformer_sft.publication.os.link",
                            side_effect=OSError(errno.EPERM, "hardlinks denied")):
                method = publish_partial_once(partial, destination)
            self.assertEqual(method, "replace_fallback")
            self.assertEqual(destination.read_bytes(), b"fallback payload")
            self.assertFalse(partial.exists())

    def test_existing_destination_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            partial, destination = root / "item.partial", root / "item.json"
            partial.write_bytes(b"new")
            destination.write_bytes(b"old")
            with self.assertRaises(FileExistsError):
                publish_partial_once(partial, destination)
            self.assertEqual(destination.read_bytes(), b"old")
            self.assertEqual(partial.read_bytes(), b"new")

    def test_destination_symlink_is_rejected_and_target_is_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            partial, destination, target = root / "item.partial", root / "item.json", root / "target"
            partial.write_bytes(b"new")
            target.write_bytes(b"old")
            destination.symlink_to(target.name)
            with self.assertRaises(FileExistsError):
                publish_partial_once(partial, destination)
            self.assertTrue(destination.is_symlink())
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(partial.read_bytes(), b"new")

    def test_competing_protocol_writers_publish_exactly_one_value(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            destination = root / "item.json"
            partials = [root / "writer-a.partial", root / "writer-b.partial"]
            for path, content in zip(partials, (b"A", b"B")):
                path.write_bytes(content)
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
            barrier = threading.Barrier(2)

            def publish(path):
                barrier.wait()
                try:
                    return ("ok", publish_partial_once(path, destination))
                except FileExistsError:
                    return ("exists", None)

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(publish, partials))
            self.assertEqual(sum(kind == "ok" for kind, _ in results), 1)
            self.assertEqual(sum(kind == "exists" for kind, _ in results), 1)
            self.assertIn(destination.read_bytes(), (b"A", b"B"))
            self.assertTrue((root / ".item.json.publication.lock").is_file())


if __name__ == "__main__":
    unittest.main()

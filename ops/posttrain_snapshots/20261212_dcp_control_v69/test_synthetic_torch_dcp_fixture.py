"""NOT_RUN: static-format integration against the authorized synthetic CPU DCP fixture."""
import base64
import hashlib
import json
import os
import stat
import unittest
from pathlib import Path

from dcp_metadata_decoder import decode_metadata, rows_for_fqn

FIXTURE = Path(__file__).parent / "fixtures" / "metadata_fixture.json"
FIXTURE_SHA256 = "bb4f150460a4689a3c61db8ba454a58165a31a085f3ef7599a1ee97c817d29e6"

def _read_fixture():
    before = FIXTURE.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode) or before.st_size > 128 * 1024:
        raise AssertionError("fixture type/size rejected")
    fd = os.open(FIXTURE, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino, opened.st_size) != (before.st_dev, before.st_ino, before.st_size):
            raise AssertionError("fixture identity changed")
        chunks, remaining = [], opened.st_size
        while remaining:
            block = os.read(fd, min(remaining, 65536))
            if not block: raise AssertionError("fixture short read")
            chunks.append(block); remaining -= len(block)
        after = os.fstat(fd)
        if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise AssertionError("fixture changed during read")
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    if hashlib.sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise AssertionError("fixture hash mismatch")
    return json.loads(raw)

class SyntheticDcpFormatTests(unittest.TestCase):
    def test_real_writer_metadata_globals_and_normalized_roster(self):
        fixture = _read_fixture()
        self.assertEqual(fixture["schema"], "known-synthetic-dcp-metadata-format-v1")
        self.assertFalse(fixture["actual_checkpoint_read"])
        self.assertFalse(fixture["actual_training_rng_capture"])
        self.assertFalse(fixture["model_constructed"])
        self.assertEqual(fixture["synthetic_dcp_world_size"], 1)
        raw = base64.b64decode(fixture["metadata_pickle_base64"], validate=True)
        self.assertEqual(len(raw), fixture["metadata_pickle_bytes"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), fixture["metadata_pickle_sha256"])
        view = decode_metadata(raw)
        self.assertEqual(len(view.state), 9)
        for entry in fixture["expected_entries"]:
            fqn = entry["fqn"]
            parsed = view.state[fqn]
            normalized_kind = "tensor" if entry["kind"] == "TensorStorageMetadata" else "bytes"
            self.assertEqual(parsed.kind, normalized_kind)
            if entry["kind"] == "TensorStorageMetadata":
                self.assertEqual(parsed.dtype, entry["dtype"].removeprefix("torch."))
                self.assertEqual(parsed.shape, tuple(entry["shape"]))
                self.assertEqual(parsed.layout, entry["properties"]["layout"].removeprefix("torch."))
                expected_chunks = tuple((tuple(c["offsets"]), tuple(c["sizes"])) for c in entry["chunks"])
                actual_chunks = tuple((c.offsets, c.sizes) for c in parsed.chunks)
                self.assertEqual(actual_chunks, expected_chunks)
        self.assertEqual(view.state["optimizers.0.state.p.step"].shape, ())
        self.assertEqual(view.state["rng_state.payload"].dtype, "uint8")
        self.assertEqual(view.state["rng_state.payload"].shape, (55415,))
        self.assertEqual(len(view.storage_rows), len(fixture["expected_storage"]))
        for expected in fixture["expected_storage"]:
            rows = rows_for_fqn(view, expected["fqn"])
            row = next(r for r in rows if r.index_offset == (
                None if expected["tensor_offset"] is None else tuple(expected["tensor_offset"])))
            self.assertEqual((row.relative_path, row.offset, row.length, row.index_hint),
                (expected["relative_path"], expected["offset"], expected["length"], expected["index_hint"]))
        # The file describes a one-rank synthetic DCP checkpoint; it says nothing about live world-size-8 state.
        self.assertEqual(fixture["synthetic_rng_payload_world_size"], 8)

if __name__ == "__main__":
    unittest.main()

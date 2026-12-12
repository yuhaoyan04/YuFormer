"""Positive synthetic-fixture and negative parser tests; intentionally NOT_RUN."""
import base64
import hashlib
import json
import os
import stat
import struct
import unittest
from pathlib import Path

import rng_pickle_decoder as decoder

FIXTURE_PATH = Path(__file__).with_name("fixtures.json")


def _load_fixture_rows():
    before = os.stat(FIXTURE_PATH, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_size > 128 * 1024:
        raise AssertionError("fixture must be regular and within 128 KiB")
    fd = os.open(FIXTURE_PATH, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino, opened.st_size) != (before.st_dev, before.st_ino, before.st_size):
            raise AssertionError("fixture identity changed before open")
        chunks = []
        remaining = opened.st_size
        while remaining:
            part = os.read(fd, min(remaining, 65536))
            if not part:
                raise AssertionError("short fixture read")
            chunks.append(part)
            remaining -= len(part)
        after = os.fstat(fd)
        if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise AssertionError("fixture changed while being read")
        raw = b"".join(chunks)
    finally:
        os.close(fd)
    return json.loads(raw)


def _expected_without_bytes(summary):
    copy = json.loads(json.dumps(summary))
    for state in copy.get("states", []):
        for role in ("torch_cpu", "torch_cuda"):
            entry = state.get(role)
            if entry is not None:
                data = base64.b64decode(entry.pop("raw_bytes_base64"), validate=True)
                entry["raw_bytes_sha256"] = hashlib.sha256(data).hexdigest()
    return copy


class SyntheticWriterFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_doc = _load_fixture_rows()
        assert cls.fixture_doc["runtime_writer_called"] is False
        assert cls.fixture_doc["actual_rng_capture_performed"] is False
        assert cls.fixture_doc["cuda_queried_or_used"] is False
        assert cls.fixture_doc["default_pickle_protocol"] == 4
        assert cls.fixture_doc["python"] == "3.12.16"
        assert cls.fixture_doc["numpy"] == "2.5.4"
        assert cls.fixture_doc["torch"] == "2.14.0+cu126"
        assert all(f["protocol"] == 4 for f in cls.fixture_doc["fixtures"])
        assert {f["name"]: f["pickle_bytes"] for f in cls.fixture_doc["fixtures"]} == {
            "world1_cuda_False_synthetic": 6907,
            "world8_cuda_True_synthetic": 55415,
            "standalone_torch_uint8": 386,
            "standalone_numpy_uint32": 160,
        }

    def _fixture(self, name):
        return next(f for f in self.fixture_doc["fixtures"] if f["name"] == name)

    def _verified_bytes(self, fixture):
        raw = base64.b64decode(fixture["pickle_base64"], validate=True)
        self.assertEqual(len(raw), fixture["pickle_bytes"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), fixture["pickle_sha256"])
        return raw

    def test_world1_cuda_none_full_rng_descriptors(self):
        f = self._fixture("world1_cuda_False_synthetic")
        decoded = decoder.decode_rng_payload(self._verified_bytes(f), expected_world=1)
        self.assertEqual(decoder.summarize_rng_payload(decoded),
                         _expected_without_bytes(f["expected"]))
        self.assertIsNone(decoded["states"][0]["torch_cuda"])

    def test_world8_synthetic_cpu_storage_descriptors(self):
        f = self._fixture("world8_cuda_True_synthetic")
        decoded = decoder.decode_rng_payload(self._verified_bytes(f), expected_world=8)
        self.assertEqual(decoder.summarize_rng_payload(decoded),
                         _expected_without_bytes(f["expected"]))
        self.assertEqual(len(decoded["states"]), 8)
        self.assertTrue(all(s["torch_cuda"] is not None for s in decoded["states"]))

    def test_standalone_torch_descriptor_geometry(self):
        f = self._fixture("standalone_torch_uint8")
        desc = decoder.decode_standalone_descriptor(self._verified_bytes(f))
        self.assertIsInstance(desc, decoder.TensorBytes)
        self.assertEqual(desc.dtype, "uint8")
        self.assertEqual(desc.shape, (3,))
        self.assertEqual(desc.data, bytes((7, 11, 19)))

    def test_standalone_numpy_descriptor_geometry(self):
        f = self._fixture("standalone_numpy_uint32")
        desc = decoder.decode_standalone_descriptor(self._verified_bytes(f))
        self.assertIsInstance(desc, decoder._ArrayProxy)
        self.assertEqual(desc.shape, (3,))
        self.assertEqual(len(desc.data), 12)


class FailClosedMutationTests(unittest.TestCase):
    def test_unknown_global_is_rejected(self):
        import io
        with self.assertRaises(decoder.RngFormatError):
            decoder._SafeUnpickler(io.BytesIO(b"cos\nsystem\n.")).load()

    def test_builtin_constructor_global_is_rejected(self):
        import io
        with self.assertRaises(decoder.RngFormatError):
            decoder._SafeUnpickler(io.BytesIO(b"cbuiltins\nbytes\n.")).load()

    def test_trailing_bytes_and_bad_frame_rejected(self):
        raw = b"\x80\x04N.\x80\x04N."
        self.assertNotEqual(decoder._scan(raw), len(raw))
        with self.assertRaises(decoder.RngFormatError):
            decoder._scan_complete(raw)
        with self.assertRaises(decoder.RngFormatError):
            decoder._scan(b"\x80\x04\x95\xff\xff\xff\xff\xff\xff\xff\xff")
        with self.assertRaisesRegex(decoder.RngFormatError, "protocol"):
            decoder._scan(b"\x80\x05N.")

    def test_legacy_storage_zip_and_truncation_rejected(self):
        budget = decoder._Budget()
        with self.assertRaises(decoder.RngFormatGap):
            decoder._parse_legacy_storage(b"PK\x03\x04" + b"x" * 16, budget)
        with self.assertRaises(decoder.RngFormatError):
            decoder._parse_legacy_storage(b"\x80\x02", decoder._Budget())

    def test_legacy_persistent_id_rejects_wrong_location_and_dtype(self):
        import io
        unpickler = decoder._SafeUnpickler(io.BytesIO(b"."), allow_persistent=True)
        bad_ids = (
            ("storage", decoder._StorageType("ByteStorage"), "k", "cuda", 3, None),
            ("storage", decoder._StorageType("FloatStorage"), "k", "cpu", 3, None),
            ("storage", decoder._StorageType("ByteStorage"), "k", "cpu", 1 << 40, None),
        )
        for pid in bad_ids:
            with self.subTest(pid=pid[3:5]):
                with self.assertRaises(decoder.RngFormatGap):
                    unpickler.persistent_load(pid)

    def test_numpy_array_build_rejects_size_and_dtype_mismatch(self):
        proxy = decoder._ArrayProxy()
        dtype = decoder._DTypeProxy("u4", (3, "<", None, None, None, -1, -1, 0))
        for state in ((1, (1 << 30,), dtype, False, b""),
                      (1, (3,), decoder._DTypeProxy("f8"), False, b"x" * 12),
                      (1, (3,), dtype, True, b"x" * 12)):
            with self.subTest(shape=state[1]):
                with self.assertRaises(decoder.RngFormatGap):
                    proxy.__setstate__(state)

    def test_tensor_rebuild_rejects_geometry_and_boolean_dimension(self):
        storage = decoder.StorageBytes(b"abc")
        for off, shape, stride in ((1, (3,), (1,)), (0, (3,), (2,)),
                                   (0, (True,), (1,)), (0, (3, 1), (1, 1))):
            with self.subTest(offset=off, shape=shape, stride=stride):
                with self.assertRaises(decoder.RngFormatGap):
                    decoder._rebuild_tensor(storage, off, shape, stride, False, {})

    def test_memo_opcode_scanning_and_object_graph_budgets_are_bounded(self):
        raw = b"\x80\x04N\x94."
        self.assertEqual(decoder._scan(raw), len(raw))
        bad_memo = b"\x80\x04j" + struct.pack("<I", decoder.MAX_MEMO) + b"."
        with self.assertRaisesRegex(decoder.RngFormatError, "memo index"):
            decoder._scan(bad_memo)
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(decoder.RngFormatError, "cyclic"):
            decoder._walk(cyclic)
        nested = []
        cursor = nested
        for _ in range(decoder.MAX_DEPTH + 1):
            child = []
            cursor.append(child)
            cursor = child
        with self.assertRaisesRegex(decoder.RngFormatError, "depth"):
            decoder._walk(nested)


if __name__ == "__main__":
    unittest.main()

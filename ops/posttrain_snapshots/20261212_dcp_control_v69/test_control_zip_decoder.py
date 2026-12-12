"""Synthetic NOT_RUN tests for the bounded torch.save control decoder.

Fixtures encode pickle bytes directly; no Torch, NumPy, pickle.loads, or project
module is imported by this test file.
"""
import io
import base64
import hashlib
import json
from pathlib import Path
import struct
import unittest
import zipfile

from control_zip_decoder import DecodeError, TensorDescriptor, decode_torch_save_control


def _u32(value):
    return struct.pack("<I", value)


def _text(value):
    raw = value.encode("utf-8")
    return b"X" + _u32(len(raw)) + raw


def _tensor_pickle(storage_class, storage_key, storage_numel, shape, stride):
    out = bytearray(b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\n(")
    out += b"(" + _text("storage")
    out += f"ctorch\n{storage_class}\n".encode("ascii")
    out += _text(storage_key) + _text("cpu")
    out += b"K" + bytes([storage_numel]) + b"tQ"
    out += b"K\x00"
    if len(shape) == 0:
        out += b")"
    elif len(shape) == 1 and shape[0] < 256:
        out += b"K" + bytes([shape[0]]) + b"\x85"
    else:
        raise ValueError("fixture helper only encodes scalar/1D shapes")
    if len(stride) == 0:
        out += b")"
    elif len(stride) == 1 and stride[0] < 256:
        out += b"K" + bytes([stride[0]]) + b"\x85"
    else:
        raise ValueError("fixture helper only encodes scalar/1D strides")
    out += b"\x89}NtR."
    return bytes(out)


def _plain_mapping_pickle():
    return b"\x80\x02}" + _text("step") + b"K\x07s" + _text("flags") + b"](K\x01K\x00es."


def _archive(data_pickle, storage_entries=(), extra_entries=(), *, compress=zipfile.ZIP_STORED):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compress) as zf:
        zf.writestr("archive/data.pkl", data_pickle)
        zf.writestr("archive/.format_version", b"1")
        zf.writestr("archive/.storage_alignment", b"64")
        zf.writestr("archive/byteorder", b"little")
        zf.writestr("archive/version", b"3\n")
        for key, raw in storage_entries:
            zf.writestr(f"archive/data/{key}", raw)
        for name, raw in extra_entries:
            zf.writestr(f"archive/{name}", raw)
    return buf.getvalue()


class ControlZipDecoderTests(unittest.TestCase):
    def test_scalar_float_descriptor(self):
        blob = _archive(_tensor_pickle("FloatStorage", "0", 1, (), ()), [("0", struct.pack("<f", 1.25))])
        result = decode_torch_save_control(blob)
        self.assertIsInstance(result, TensorDescriptor)
        self.assertEqual((result.dtype, result.shape, result.stride, result.value), ("float32", (), (), 1.25))
        self.assertIsNone(result.payload)
        self.assertEqual(result.storage_key, "0")

    def test_rng_uint8_vector_returns_bounded_raw_bytes(self):
        payload = bytes(range(32))
        blob = _archive(_tensor_pickle("ByteStorage", "0", len(payload), (len(payload),), (1,)), [("0", payload)])
        result = decode_torch_save_control(blob)
        self.assertIsInstance(result, TensorDescriptor)
        self.assertEqual((result.dtype, result.shape, result.payload), ("uint8", (32,), payload))
        self.assertIsNone(result.value)

    def test_plain_metadata_value_without_tensor_storage(self):
        result = decode_torch_save_control(_archive(_plain_mapping_pickle()))
        self.assertEqual(result, {"step": 7, "flags": [1, 0]})

    def test_unapproved_global_reduce_is_never_executed(self):
        malicious = b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R."
        with self.assertRaisesRegex(DecodeError, "unapproved REDUCE"):
            decode_torch_save_control(_archive(malicious))

    def test_storage_byte_length_mismatch(self):
        blob = _archive(_tensor_pickle("LongStorage", "0", 1, (), ()), [("0", b"short")])
        with self.assertRaisesRegex(DecodeError, "storage byte length"):
            decode_torch_save_control(blob)

    def test_noncontiguous_rng_tensor(self):
        blob = _archive(_tensor_pickle("ByteStorage", "0", 4, (2,), (2,)), [("0", b"1234")])
        with self.assertRaisesRegex(DecodeError, "contiguous"):
            decode_torch_save_control(blob)

    def test_unreferenced_storage_and_unexpected_member(self):
        blob = _archive(_plain_mapping_pickle(), [("0", b"orphan")])
        with self.assertRaisesRegex(DecodeError, "unreferenced"):
            decode_torch_save_control(blob)
        blob = _archive(_plain_mapping_pickle(), extra_entries=[("model/weights", b"x")])
        with self.assertRaisesRegex(DecodeError, "unexpected ZIP member"):
            decode_torch_save_control(blob)

    def test_oversized_declared_member_is_rejected_before_decompression(self):
        compressible = b"0" * 1_048_577
        blob = _archive(_plain_mapping_pickle(), [("1", compressible)], compress=zipfile.ZIP_DEFLATED)
        with self.assertRaisesRegex(DecodeError, "entry exceeds byte budget"):
            decode_torch_save_control(blob)

    def test_excessive_archive_record_count(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("archive/data.pkl", _plain_mapping_pickle())
            zf.writestr("archive/.format_version", b"1")
            for i in range(50):
                zf.writestr(f"archive/extra{i}", b"")
        with self.assertRaisesRegex(DecodeError, "entry count"):
            decode_torch_save_control(buf.getvalue())

    def test_nan_scalar_and_trailing_pickle_bytes(self):
        nan_blob = _archive(_tensor_pickle("DoubleStorage", "0", 1, (), ()), [("0", struct.pack("<d", float("nan")))])
        with self.assertRaisesRegex(DecodeError, "non-finite"):
            decode_torch_save_control(nan_blob)
        trailing = _archive(_plain_mapping_pickle() + b"junk")
        with self.assertRaisesRegex(DecodeError, "trailing bytes"):
            decode_torch_save_control(trailing)


if __name__ == "__main__":
    unittest.main()


def _root_fixture_document():
    fixture = Path(__file__).parent / "fixtures" / "control_fixtures.json"
    return json.loads(fixture.read_bytes())

def _root_fixture_records():
    return _root_fixture_document()["records"]


class RootTorchFormatFixtureTests(unittest.TestCase):
    def test_actual_torch_save_records_match_expected_shapes_and_values(self):
        for record in _root_fixture_records():
            with self.subTest(name=record["name"]):
                blob = base64.b64decode(record["torch_save_zip_base64"], validate=True)
                self.assertEqual(len(blob), record["bytes"])
                self.assertEqual(hashlib.sha256(blob).hexdigest(), record["sha256"])
                with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                    observed = [{"name": z.filename, "file_size": z.file_size,
                                 "compress_size": z.compress_size, "compress_type": z.compress_type}
                                for z in archive.infolist()]
                if "zip_members" in record:
                    self.assertEqual(observed, record["zip_members"])
                expected = record["expected"]
                if expected["kind"] == "primitive_tree":
                    self.assertEqual(decode_torch_save_control(blob), expected["value"])
                    continue
                if not expected.get("control_shape_supported", False) or expected.get("finite") is False:
                    with self.assertRaises(DecodeError):
                        decode_torch_save_control(blob)
                    continue
                result = decode_torch_save_control(blob)
                self.assertIsInstance(result, TensorDescriptor)
                self.assertEqual(result.dtype, expected["dtype"].removeprefix("torch."))
                self.assertEqual(result.shape, tuple(expected["shape"]))
                self.assertEqual(result.stride, tuple(expected["stride"]))
                self.assertEqual(result.storage_offset, expected["storage_offset"])
                self.assertEqual(result.numel, expected["numel"])
                if result.dtype == "uint8":
                    self.assertEqual(len(result.payload), expected["raw_data_bytes"])
                    self.assertEqual(hashlib.sha256(result.payload).hexdigest(), expected["raw_data_sha256"])
                else:
                    self.assertEqual(result.value, expected["scalar"])

    def test_known_fixture_metadata_contains_only_small_control_and_model_negative(self):
        records = {r["name"]: r for r in _root_fixture_records()}
        self.assertEqual(records["model.weight"]["expected"]["control_shape_supported"], False)
        self.assertEqual(records["rng_state.payload"]["expected"]["dtype"], "torch.uint8")
        self.assertEqual(_root_fixture_document()["synthetic_dcp_world_size"], 1)
        self.assertEqual(_root_fixture_document()["synthetic_rng_payload_world_size"], 8)
        self.assertFalse(records["model.weight"]["expected"].get("finite") is False)

    def test_control_values_correspond_to_metadata_proxy_rows_without_unpickling_metadata(self):
        path = Path(__file__).parent / "fixtures" / "metadata_fixture.json"
        metadata = json.loads(path.read_bytes())
        raw = base64.b64decode(metadata["metadata_pickle_base64"], validate=True)
        self.assertEqual(len(raw), metadata["metadata_pickle_bytes"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), metadata["metadata_pickle_sha256"])
        rows = {row["fqn"]: row for row in metadata["expected_entries"]}
        for record in _root_fixture_records():
            row = rows.get(record["name"])
            if row is None:
                continue  # standalone probes are not DCP metadata entries
            self.assertEqual(row["kind"], record["storage_kind"])
            expected = record["expected"]
            if row["kind"] == "TensorStorageMetadata":
                self.assertEqual(row["dtype"].removeprefix("torch."), expected["dtype"].removeprefix("torch."))
                self.assertEqual(row["shape"], expected["shape"])
            else:
                self.assertEqual(expected["kind"], "primitive_tree")

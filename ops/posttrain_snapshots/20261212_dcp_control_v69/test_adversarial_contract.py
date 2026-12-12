"""NOT_RUN adversarial boundary tests for frozen torch_control_zip_decoder_v2.

Run only in an isolated test environment with V2 on PYTHONPATH. These tests
construct tiny pickle byte streams directly; they never use pickle.loads,
Torch, NumPy, or project imports.
"""
import io
import struct
import unittest
import zipfile

from control_zip_decoder import DecodeError, TensorDescriptor, decode_torch_save_control


def _binunicode(value):
    raw = value.encode("utf-8")
    return b"X" + struct.pack("<I", len(raw)) + raw


def _int1(value):
    if not 0 <= value <= 255:
        raise ValueError("test helper only encodes small nonnegative ints")
    return b"K" + bytes((value,))


def _tuple_1d(value):
    return _int1(value) + b"\x85"


def _tensor_pickle(*, storage_type="ByteStorage", location="cpu", storage_numel,
                   offset, shape, stride):
    # A small protocol-2 torch._utils._rebuild_tensor_v2 descriptor. GLOBAL
    # opcodes are literal data parsed by the restricted VM, never imported.
    out = bytearray(b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\n(")
    out += b"(" + _binunicode("storage")
    out += b"ctorch\n" + storage_type.encode("ascii") + b"\n"
    out += _binunicode("0") + _binunicode(location) + _int1(storage_numel) + b"tQ"
    out += _int1(offset)
    out += b")" if shape is None else _tuple_1d(shape)
    out += b")" if stride is None else _tuple_1d(stride)
    out += b"\x89}NtR."
    return bytes(out)


def _archive(pickle_bytes, storage=None, *, compression=zipfile.ZIP_STORED):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=compression) as zf:
        zf.writestr("archive/data.pkl", pickle_bytes)
        zf.writestr("archive/.format_version", b"1")
        zf.writestr("archive/.storage_alignment", b"64")
        zf.writestr("archive/byteorder", b"little")
        zf.writestr("archive/version", b"3\n")
        if storage is not None:
            zf.writestr("archive/data/0", storage)
    return stream.getvalue()


def _set_central_declared_size(archive_bytes, member_name, size):
    raw = bytearray(archive_bytes)
    pos = 0
    while True:
        pos = raw.find(b"PK\x01\x02", pos)
        if pos < 0:
            raise AssertionError("central-directory entry missing")
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", raw, pos + 28)
        start = pos + 46
        name = bytes(raw[start:start + name_len]).decode("utf-8")
        if name == member_name:
            struct.pack_into("<I", raw, pos + 24, size)
            return bytes(raw)
        pos = start + name_len + extra_len + comment_len


class FrozenV2AdversarialContractTests(unittest.TestCase):
    def test_uint8_descriptor_preserves_backing_storage_and_view_window(self):
        raw_storage = bytes(range(8))
        pkl = _tensor_pickle(storage_numel=8, offset=2, shape=3, stride=1)
        result = decode_torch_save_control(_archive(pkl, raw_storage))
        self.assertIsInstance(result, TensorDescriptor)
        # V2's `payload` is the entire backing storage, not the logical view.
        self.assertEqual(result.payload, raw_storage)
        self.assertEqual(result.data_nbytes, len(raw_storage))
        self.assertEqual((result.storage_offset, result.numel), (2, 3))
        # A future control consumer must explicitly slice the logical payload.
        logical_payload = result.payload[result.storage_offset:result.storage_offset + result.numel]
        self.assertEqual(logical_payload, bytes((2, 3, 4)))
        self.assertEqual(len(logical_payload), result.numel)

    def test_k8_cuda_location_labels_four_through_seven_are_accepted_as_metadata(self):
        payload = b"R"
        pkl_template = lambda device: _tensor_pickle(
            location=device, storage_numel=1, offset=0, shape=1, stride=1)
        for local_rank in range(4, 8):
            with self.subTest(location=f"cuda:{local_rank}"):
                result = decode_torch_save_control(_archive(pkl_template(f"cuda:{local_rank}"), payload))
                self.assertIsInstance(result, TensorDescriptor)
                self.assertEqual(result.value if result.value is not None else result.payload, payload)

    def test_outside_eight_device_location_labels_fail_closed(self):
        for location in ("cuda:8", "cuda:-1", "cuda:04", "xpu:0", "cuda:7/../0"):
            with self.subTest(location=location), self.assertRaises(DecodeError):
                pkl = _tensor_pickle(location=location, storage_numel=1, offset=0, shape=1, stride=1)
                decode_torch_save_control(_archive(pkl, b"R"))

    def test_pickle_shared_alias_is_reduced_to_plain_value_tree(self):
        # Root list contains the same child list twice by memo reference.
        pkl = b"\x80\x02]q\x00(]q\x01h\x01e."
        result = decode_torch_save_control(_archive(pkl))
        self.assertEqual(result, [[], []])
        # The decoder returns a plain tree and does not preserve Python aliases.
        self.assertIsNot(result[0], result[1])

    def test_pickle_cycle_is_bounded_and_rejected(self):
        # Root list refers to itself through memo slot zero.
        pkl = b"\x80\x02]q\x00h\x00a."
        with self.assertRaises(DecodeError):
            decode_torch_save_control(_archive(pkl))

    def test_zip_expansion_beyond_declared_size_fails_closed(self):
        pkl = b"\x80\x02N."
        valid = _archive(pkl, compression=zipfile.ZIP_DEFLATED)
        underdeclared = _set_central_declared_size(valid, "archive/data.pkl", 1)
        with self.assertRaises(DecodeError):
            decode_torch_save_control(underdeclared)

    def test_zip_declared_size_larger_than_stream_fails_closed(self):
        pkl = b"\x80\x02N."
        valid = _archive(pkl, compression=zipfile.ZIP_DEFLATED)
        overdeclared = _set_central_declared_size(valid, "archive/data.pkl", len(pkl) + 8)
        with self.assertRaises(DecodeError):
            decode_torch_save_control(overdeclared)


if __name__ == "__main__":
    unittest.main()

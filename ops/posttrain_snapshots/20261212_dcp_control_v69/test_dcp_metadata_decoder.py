"""NOT_RUN standard-library synthetic tests for the restricted DCP metadata VM."""
import unittest
from dcp_metadata_decoder import (MetadataDecodeError, _run_vm, _shape,
                                  decode_metadata, rows_for_fqn, to_worker_contract, MAX_DIM)


def _text(s):
    b = s.encode("utf-8")
    if len(b) > 255: raise ValueError("test string too long")
    return b"\x8c" + bytes((len(b),)) + b

def _global(module, name):
    return b"c" + module.encode() + b"\n" + name.encode() + b"\n"

def _newobj(module, name, state):
    return _global(module, name) + b")\x81" + state + b"b"

def _dict(pairs):
    out = bytearray(b"}(")
    for key, value in pairs:
        out.extend(_text(key)); out.extend(value)
    out.extend(b"u")
    return bytes(out)

def _none(): return b"N"
def _int1(value): return b"K" + bytes((value,))
def _int0(): return _int1(0)
def _int1_value(): return _int1(1)

def _minimal_bytes_metadata():
    m = "torch.distributed.checkpoint.metadata"
    fs = "torch.distributed.checkpoint.filesystem"
    byte_obj = _newobj(m, "BytesStorageMetadata", b"}")
    state_map = _dict([("control.value", byte_obj)])
    index = _newobj(m, "MetadataIndex", _dict([
        ("fqn", _text("control.value")), ("offset", _none()), ("index", _none())]))
    info = _newobj(fs, "_StorageInfo", _dict([
        ("relative_path", _text("shard-0.distcp")), ("offset", _int0()),
        ("length", _int1_value())]))
    storage_map = b"}(" + index + info + b"u"
    metadata = _newobj(m, "Metadata", _dict([
        ("state_dict_metadata", state_map), ("planner_data", _none()),
        ("storage_data", storage_map), ("storage_meta", _none()),
        ("version", _text("1.0.0"))]))
    return b"\x80\x04" + metadata + b"."

class MetadataDecoderTests(unittest.TestCase):
    def test_protocol4_dcp_bytes_entry_and_storage_lookup(self):
        view = decode_metadata(_minimal_bytes_metadata())
        self.assertEqual(view.state["control.value"].kind, "bytes")
        rows = rows_for_fqn(view, "control.value")
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0].relative_path, rows[0].offset, rows[0].length),
                         ("shard-0.distcp", 0, 1))
        structures, storage_rows = to_worker_contract(view)
        self.assertEqual(structures["control.value"], ("bytes",))
        self.assertEqual(storage_rows[0]["fqn"], "control.value")

    def test_duplicate_mapping_keys_rejected_before_overwrite(self):
        raw = b"\x80\x04}(" + _text("k") + _int1(1) + _text("k") + _int1(2) + b"u."
        with self.assertRaisesRegex(MetadataDecodeError, "duplicate dictionary key"):
            _run_vm(raw)

    def test_memo_cycle_rejected(self):
        raw = b"\x80\x04]\x94h\x00a."
        with self.assertRaisesRegex(MetadataDecodeError, "cycle"):
            _run_vm(raw)

    def test_unknown_global_and_forbidden_opcode_rejected(self):
        with self.assertRaisesRegex(MetadataDecodeError, "GLOBAL rejected"):
            _run_vm(b"\x80\x04cos\nsystem\n.")
        with self.assertRaises(MetadataDecodeError):
            _run_vm(b"\x80\x04\x8f.")

    def test_integer_shape_validation_does_not_allocate_tensor(self):
        huge_shape = _shape((MAX_DIM, 0, 7))
        self.assertEqual(huge_shape.values, (MAX_DIM, 0, 7))
        with self.assertRaises(MetadataDecodeError):
            _shape((MAX_DIM + 1,))

    def test_protocol_and_trailing_bytes_fail_closed(self):
        with self.assertRaises(MetadataDecodeError):
            _run_vm(b"\x80\x05N.")
        with self.assertRaises(MetadataDecodeError):
            _run_vm(b"\x80\x04N.\x00")

if __name__ == "__main__":
    unittest.main()

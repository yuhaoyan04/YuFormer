"""Synthetic real-writer format cross-join; no actual checkpoint or framework import."""
import base64
import hashlib
import json
from pathlib import Path
import unittest
from dcp_metadata_decoder import decode_metadata, rows_for_fqn
from control_zip_decoder import decode_torch_save_control, TensorDescriptor, DecodeError
from rng_pickle_decoder import decode_rng_payload, summarize_rng_payload

FIXTURES = Path(__file__).parent / "fixtures"

def bind_and_decode(metadata, fqn, record):
    if record["name"] != fqn:
        raise ValueError("record FQN mismatch")
    rows = rows_for_fqn(metadata, fqn)
    if len(rows) != 1:
        raise ValueError("one stored chunk required for this fixture consumer")
    blob = base64.b64decode(record["torch_save_zip_base64"], validate=True)
    if len(blob) != rows[0].length or hashlib.sha256(blob).hexdigest() != record["sha256"]:
        raise ValueError("record extent/digest mismatch")
    spec = metadata.state[fqn]
    if spec.kind == "tensor" and not ((spec.dtype in ("float32", "float64", "int64") and spec.shape in ((), (1,))) or (spec.dtype == "uint8" and len(spec.shape) == 1)):
        raise ValueError("metadata is outside control shape/dtype contract")
    value = decode_torch_save_control(blob)
    if spec.kind == "tensor":
        if not isinstance(value, TensorDescriptor) or value.dtype != spec.dtype or value.shape != spec.shape:
            raise ValueError("tensor descriptor differs from metadata")
    elif isinstance(value, TensorDescriptor):
        raise ValueError("bytes entry unexpectedly holds a tensor")
    return value

class CrossJoinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta_document = json.loads((FIXTURES / "metadata_fixture.json").read_bytes())
        cls.controls = json.loads((FIXTURES / "control_fixtures.json").read_bytes())
        raw = base64.b64decode(cls.meta_document["metadata_pickle_base64"], validate=True)
        assert hashlib.sha256(raw).hexdigest() == cls.meta_document["metadata_pickle_sha256"]
        cls.meta = decode_metadata(raw)
        cls.records = {r["name"]: r for r in cls.controls["records"]}

    def test_eight_control_records_and_full_rng_descriptor_chain(self):
        parsed = {}
        for fqn in self.meta.state:
            if fqn == "model.weight": continue
            parsed[fqn] = bind_and_decode(self.meta, fqn, self.records[fqn])
        self.assertEqual(len(parsed), 8)
        self.assertEqual(parsed["train_state.step"], 9)
        self.assertEqual(parsed["train_state.total_tokens"], 9 * 4194304)
        self.assertEqual(parsed["optimizers.0.state.p.step"].value, 9.0)
        descriptor = parsed["rng_state.payload"]
        self.assertEqual((descriptor.storage_offset, descriptor.numel), (0, 55415))
        self.assertEqual(hashlib.sha256(descriptor.payload).hexdigest(), self.controls["rng_pickle_sha256"])
        payload = decode_rng_payload(descriptor.payload, expected_world=8)
        expected = self.controls["rng_descriptor_expected"]
        # The writer oracle stores known tiny Torch bytes as base64; the pure
        # parser emits hashes. Normalize only that representation difference.
        expected = json.loads(json.dumps(expected))
        for state in expected["states"]:
            for engine in ("torch_cpu", "torch_cuda"):
                if state[engine] is not None:
                    known = base64.b64decode(state[engine].pop("raw_bytes_base64"), validate=True)
                    state[engine]["raw_bytes_sha256"] = hashlib.sha256(known).hexdigest()
        self.assertEqual(summarize_rng_payload(payload), expected)

    def test_model_tensor_rejected_from_control_path_before_zip_decoder(self):
        with self.assertRaisesRegex(ValueError, "outside control"):
            bind_and_decode(self.meta, "model.weight", self.records["model.weight"])

    def test_swapped_or_truncated_control_record_rejected(self):
        with self.assertRaisesRegex(ValueError, "FQN mismatch"):
            bind_and_decode(self.meta, "train_state.step", self.records["rng_state.payload"])
        broken = dict(self.records["rng_state.payload"])
        broken["torch_save_zip_base64"] = base64.b64encode(b"truncated").decode()
        with self.assertRaisesRegex(ValueError, "extent/digest"):
            bind_and_decode(self.meta, "rng_state.payload", broken)

if __name__ == "__main__": unittest.main()

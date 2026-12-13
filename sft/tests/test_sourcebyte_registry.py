"""Synthetic tests for the schema-2 registry candidate. NOT RUN."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "sft" / "src"
MODULE = SOURCE / "yuformer_sft" / "release_gate.py"
sys.path.insert(0, str(SOURCE))
import yuformer_sft.release_gate as gate


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_registry(path, sample_id, messages, *, schema=2, mutate=None):
    legacy = schema == 1
    key = sha(sample_id.encode("utf-8"))
    if legacy:
        entry = {"decision": "review", "positive_supervision": "EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED",
                 "sample_id_sha256": key, "normalized_line_ordinal_1based": 1,
                 "normalized_byte_offset": 0, "normalized_line_bytes": 64,
                 "normalized_line_sha256": "b" * 64}
        value = {"schema_version": 1, "status": gate.REGISTRY_STATUS,
                 "registry_id": "synthetic-v1", "source_output_sha256": "a" * 64,
                 "records": [entry]}
    else:
        entry = {"selector_kind": "source_byte_v1", "sample_id_sha256": key,
                 "decision": "review", "positive_supervision": "EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED",
                 "source_file_sha256": "d" * 64, "source_asset_sha256": "7" * 64,
                 "source_file_bytes": 4096,
                 "source_byte_offset": 100, "source_line_bytes": 256,
                 "source_line_sha256": "e" * 64,
                 "messages_sha256": gate._identity_sha256(messages),
                 "root_review_evidence_sha256": "f" * 64}
        value = {"schema_version": 2, "status": gate.REGISTRY_STATUS,
                 "registry_id": "synthetic-v2", "source_output_sha256": "a" * 64,
                 "selector_kind": "source_byte_v1", "source_recipe_sha256": "1" * 64,
                 "source_implementation_sha256": "2" * 64,
                 "root_review_inventory_sha256": "3" * 64, "records": [entry]}
    if mutate:
        mutate(value, entry)
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(raw)
    return value, sha(raw)


def source_record(sample_id, messages):
    return {"sample_id": sample_id, "messages": messages,
            "metadata": {"source_asset_sha256": "7" * 64}}


class SourceByteRegistryTests(unittest.TestCase):
    def test_registry_module_is_the_isolated_v3_source(self):
        self.assertEqual(Path(gate.__file__).resolve(), MODULE.resolve())
        self.assertEqual(gate.REGISTRY_SCHEMA_SOURCEBYTE, 2)

    def test_schema1_remains_supported_and_uses_sample_id_utf8_double_hash(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "legacy.json"
            _, digest = write_registry(path, "legacy-id", [], schema=1)
            registry = gate.BlockerRegistry.load(path, digest)
            self.assertEqual(registry.schema_version, 1)
            with self.assertRaisesRegex(ValueError, "exact sample is blocked"):
                registry.check_record({"sample_id": "legacy-id"})

    def test_schema2_filters_exact_actual_record_with_double_hash(self):
        sample_id = "ab" * 32  # canonical lineage sample ID, itself 64 hex chars
        selector = sha(sample_id.encode("utf-8"))
        self.assertNotEqual(selector, sample_id)  # prevent confusing the ID with the registry selector
        messages = [{"role": "user", "content": "synthetic prompt"},
                    {"role": "assistant", "content": "synthetic answer"}]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "registry.json"
            _, digest = write_registry(path, sample_id, messages)
            registry = gate.BlockerRegistry.load(path, digest,
                expected_source_output_sha256="a" * 64,
                expected_source_recipe_sha256="1" * 64,
                expected_source_implementation_sha256="2" * 64,
                expected_root_review_inventory_sha256="3" * 64)
            self.assertNotEqual(registry.entries[selector]["source_file_sha256"],
                                registry.entries[selector]["source_asset_sha256"])
            self.assertTrue(registry.matches_source_record(source_record(sample_id, messages)))
            with self.assertRaisesRegex(ValueError, "exact sample is blocked"):
                registry.check_record({"sample_id": sample_id})
            safe = "cd" * 32
            self.assertFalse(registry.matches_source_record(source_record(safe, messages)))
            registry.check_record({"sample_id": safe})
            binding = registry.manifest_binding()
            self.assertEqual(binding["selector_kind"], "source_byte_v1")
            self.assertEqual(binding["source_recipe_sha256"], "1" * 64)

    def test_schema2_rejects_changed_source_asset_or_messages(self):
        sample_id = "ab" * 32
        messages = [{"role": "user", "content": "synthetic"}]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "registry.json"
            _, digest = write_registry(path, sample_id, messages)
            registry = gate.BlockerRegistry.load(path, digest)
            with self.assertRaisesRegex(ValueError, "upstream asset binding"):
                registry.matches_source_record({"sample_id": sample_id, "messages": messages,
                    "metadata": {"source_asset_sha256": "c" * 64}})
            with self.assertRaisesRegex(ValueError, "messages digest"):
                registry.matches_source_record(source_record(sample_id, [{"role": "user", "content": "changed"}]))

    def test_external_recipe_implementation_and_review_pins_are_required_to_match(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "registry.json"
            _, digest = write_registry(path, "ab" * 32, [])
            with self.assertRaisesRegex(ValueError, "external pin mismatch"):
                gate.BlockerRegistry.load(path, digest, expected_source_recipe_sha256="9" * 64)
            with self.assertRaisesRegex(ValueError, "complete set"):
                gate.BlockerRegistry.load(path, digest, expected_source_recipe_sha256="1" * 64)

    def test_schema2_rejects_missing_unknown_and_legacy_locator_fields(self):
        sample_id = "ab" * 32
        messages = []
        mutations = [
            lambda v, e: e.pop("source_byte_offset"),
            lambda v, e: e.pop("source_asset_sha256"),
            lambda v, e: e.update(extra="unknown"),
            lambda v, e: e.update(normalized_line_ordinal_1based=1),
            lambda v, e: e.update(normalized_byte_offset=0),
            lambda v, e: v.update(unexpected_top_level="unknown"),
            lambda v, e: v.pop("source_implementation_sha256"),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                with tempfile.TemporaryDirectory() as td:
                    path = Path(td) / "registry.json"
                    _, digest = write_registry(path, sample_id, messages, mutate=mutate)
                    with self.assertRaises(ValueError):
                        gate.BlockerRegistry.load(path, digest)

    def test_schema2_rejects_boolean_numeric_and_out_of_file_ranges(self):
        mutations = [
            lambda v, e: e.update(source_byte_offset=True),
            lambda v, e: e.update(source_line_bytes=True),
            lambda v, e: e.update(source_file_bytes=True),
            lambda v, e: e.update(source_byte_offset=4000),
            lambda v, e: e.update(source_line_bytes=0),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                with tempfile.TemporaryDirectory() as td:
                    path = Path(td) / "registry.json"
                    _, digest = write_registry(path, "ab" * 32, [], mutate=mutate)
                    with self.assertRaisesRegex(ValueError, "source-byte blocker selector"):
                        gate.BlockerRegistry.load(path, digest)

    def test_schema2_rejects_nonreview_decision_bad_digest_and_boolean_version(self):
        mutations = [
            lambda v, e: e.update(decision="allow"),
            lambda v, e: e.update(messages_sha256="x" * 64),
            lambda v, e: v.update(schema_version=True),
            lambda v, e: v.update(selector_kind="normalized_line_v1"),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                with tempfile.TemporaryDirectory() as td:
                    path = Path(td) / "registry.json"
                    _, digest = write_registry(path, "ab" * 32, [], mutate=mutate)
                    with self.assertRaises(ValueError):
                        gate.BlockerRegistry.load(path, digest)

    def test_schema2_rejects_duplicate_double_hash_selector(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "registry.json"
            _, digest = write_registry(path, "ab" * 32, [],
                mutate=lambda v, e: v["records"].append(dict(e)))
            with self.assertRaisesRegex(ValueError, "invalid or duplicate source-byte"):
                gate.BlockerRegistry.load(path, digest)

    def test_schema1_rejects_mixed_sourcebyte_locator_but_keeps_legacy_shape(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "legacy.json"
            _, digest = write_registry(path, "legacy-id", [], schema=1)
            self.assertEqual(gate.BlockerRegistry.load(path, digest).schema_version, 1)
            _, digest = write_registry(path, "legacy-id", [], schema=1, mutate=lambda v,e:e.update(source_byte_offset=1))
            with self.assertRaises(ValueError):
                gate.BlockerRegistry.load(path, digest)


if __name__ == "__main__":
    unittest.main()

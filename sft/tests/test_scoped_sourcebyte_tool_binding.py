"""Synthetic source-byte, V5 recipe binding, and V5 stability tests. NOT RUN."""
import hashlib
import importlib.util
import json
import os
import stat
import sys
import types
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_scoped_sft_candidate import fixture, row, dump, run, producer

TOOL_CONTEXT = Path(__file__).resolve().parents[2] / "sft/src/yuformer_sft/tool_context.py"
TOOL_SHA = "544a5444d3ad164e99440dd3649b10b97b3a64546eff2ab2ad5b97c99070ee49"

class ToolBindingTests(unittest.TestCase):
    def test_actual_v5_helper_spec_and_implementation_are_separate_pins(self):
        raw = TOOL_CONTEXT.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), TOOL_SHA)
        binding = producer.extract_tool_context_binding(raw)
        self.assertEqual(binding["name"], "yuformer-tool-context-record-to-messages-v5")
        self.assertEqual(binding["hash_kind"], "canonical_recipe_spec_sha256")
        self.assertIn(b"<ToolDefinitionsV4>", raw)
        self.assertIn(b"</ToolDefinitionsV4>", raw)
        self.assertNotEqual(binding["sha256"], TOOL_SHA)
        scope = {"tool_context_binding": binding, "tool_context_source_sha256": TOOL_SHA}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tool_context.py"
            path.write_bytes(raw)
            requests = []
            read = os.read
            def counted(fd, size):
                requests.append(size)
                return read(fd, size)
            with patch.object(producer.os, "read", side_effect=counted):
                self.assertEqual(producer.validate_tool_context_pin(scope, path), (binding, TOOL_SHA))
            self.assertEqual(requests, [len(raw)])  # exact admitted extent; no EOF probe
            bad = dict(scope, tool_context_binding=dict(binding, sha256="9" * 64))
            with self.assertRaisesRegex(ValueError, "recipe binding"):
                producer.validate_tool_context_pin(bad, path)
            bad_source = dict(scope, tool_context_source_sha256="8" * 64)
            with self.assertRaisesRegex(ValueError, "implementation"):
                producer.validate_tool_context_pin(bad_source, path)

    def test_old_v4_binding_and_source_are_rejected_without_downgrade(self):
        raw = TOOL_CONTEXT.read_bytes()
        binding = producer.extract_tool_context_binding(raw)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tool_context.py"
            path.write_bytes(raw)
            legacy = {"name": "yuformer-tool-context-record-to-messages-v4",
                      "hash_kind": "canonical_recipe_spec_sha256", "sha256": "0" * 64}
            scope = {"tool_context_binding": legacy, "tool_context_source_sha256": TOOL_SHA}
            with self.assertRaisesRegex(ValueError, "recipe binding"):
                producer.validate_tool_context_pin(scope, path)
        legacy_source = raw.replace(b"yuformer-tool-context-record-to-messages-v5",
                                    b"yuformer-tool-context-record-to-messages-v4", 1)
        legacy_source = legacy_source.replace(b'"version": 5', b'"version": 4', 1)
        with self.assertRaisesRegex(ValueError, "supported V5 recipe"):
            producer.extract_tool_context_binding(legacy_source)

    def test_lstat_and_open_reject_symlink_swap_with_nofollow(self):
        raw = TOOL_CONTEXT.read_bytes(); binding = producer.extract_tool_context_binding(raw)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tool_context.py"; path.write_bytes(raw)
            replacement = Path(td) / "replacement.py"; replacement.write_bytes(raw)
            scope = {"tool_context_binding": binding, "tool_context_source_sha256": TOOL_SHA}
            real_open = os.open
            def swap_before_open(name, flags, *args):
                path.unlink(); path.symlink_to(replacement)
                return real_open(name, flags, *args)
            with patch.object(producer.os, "open", side_effect=swap_before_open):
                with self.assertRaisesRegex(ValueError, "without following links"):
                    producer.validate_tool_context_pin(scope, path)

    def test_stable_reader_rejects_file_growth_after_admitted_extent(self):
        raw = TOOL_CONTEXT.read_bytes(); binding = producer.extract_tool_context_binding(raw)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tool_context.py"; path.write_bytes(raw)
            scope = {"tool_context_binding": binding, "tool_context_source_sha256": TOOL_SHA}
            read = os.read; calls = []
            def grow_after_read(fd, size):
                calls.append(size); data = read(fd, size)
                with path.open("ab") as handle: handle.write(b"x")
                return data
            with patch.object(producer.os, "read", side_effect=grow_after_read):
                with self.assertRaisesRegex(ValueError, "changed during bounded read"):
                    producer.validate_tool_context_pin(scope, path)
            self.assertEqual(calls, [len(raw)])

    def test_stable_reader_rejects_short_read_without_reading_past_extent(self):
        raw = TOOL_CONTEXT.read_bytes(); binding = producer.extract_tool_context_binding(raw)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tool_context.py"; path.write_bytes(raw)
            scope = {"tool_context_binding": binding, "tool_context_source_sha256": TOOL_SHA}
            read = os.read; calls = []
            def truncate_before_read(fd, size):
                calls.append(size)
                if len(calls) == 1:
                    with path.open("r+b") as writer: writer.truncate(size - 1)
                return read(fd, size)
            with patch.object(producer.os, "read", side_effect=truncate_before_read):
                with self.assertRaisesRegex(ValueError, "short read"):
                    producer.validate_tool_context_pin(scope, path)
            self.assertEqual(calls, [len(raw), 1])

    def test_stable_reader_rejects_replaced_path_and_metadata_change(self):
        raw = TOOL_CONTEXT.read_bytes(); binding = producer.extract_tool_context_binding(raw)
        for change in ("replace", "mode", "nlink"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as td:
                path = Path(td) / "tool_context.py"; path.write_bytes(raw)
                replacement = Path(td) / "replacement.py"; replacement.write_bytes(raw)
                scope = {"tool_context_binding": binding, "tool_context_source_sha256": TOOL_SHA}
                read = os.read; done = [False]
                def mutate_after_read(fd, size):
                    data = read(fd, size)
                    if not done[0]:
                        done[0] = True
                        if change == "replace":
                            path.unlink(); path.symlink_to(replacement)
                        elif change == "mode":
                            current = stat.S_IMODE(path.stat().st_mode)
                            os.chmod(path, 0o600 if current != 0o600 else 0o644)
                        else:
                            os.link(path, Path(td) / "extra-hardlink.py")
                    return data
                with patch.object(producer.os, "read", side_effect=mutate_after_read):
                    with self.assertRaisesRegex(ValueError, "changed during bounded read"):
                        producer.validate_tool_context_pin(scope, path)

    def test_nonliteral_recipe_expression_is_rejected_without_execution(self):
        raw = TOOL_CONTEXT.read_text()
        changed = raw.replace('"name": RECIPE,', '"name": __import__("os").system("touch /tmp/forbidden"),', 1)
        with self.assertRaisesRegex(ValueError, "non-literal|safe form"):
            producer.extract_tool_context_binding(changed.encode())

    def test_schema_row_with_real_binding_preserves_messages_and_defers_recount(self):
        schema = [{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}]
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td, [row(tool_schema=schema)])
            path = Path(td) / "tool_context.py"; path.write_bytes(TOOL_CONTEXT.read_bytes())
            scope = json.loads(args["scope_path"].read_text())
            scope["tool_context_binding"] = producer.extract_tool_context_binding(path.read_bytes())
            scope["tool_context_source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            args["scope_sha256"] = dump(args["scope_path"], scope)
            args["tool_context_source"] = path
            status = run(args)
            selected = json.loads((args["output_dir"] / next(iter(status["outputs"]))).read_text())
            self.assertEqual(selected["messages"], row(tool_schema=schema)["messages"])
            self.assertEqual(selected["metadata"]["token_count"], 17)
            self.assertIn("packer must render V5 tool context", status["scoped_recipe"]["count_semantics"])

class SourceByteFilterTests(unittest.TestCase):
    def test_any_scope_blocker_pin_requires_cli_registry(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td); scope = json.loads(args["scope_path"].read_text())
            scope["release_blocker_registry_sha256"] = "a" * 64
            args["scope_sha256"] = dump(args["scope_path"], scope)
            with self.assertRaisesRegex(ValueError, "CLI omitted the registry"):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_registry_requires_all_four_valid_external_pins_before_load(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td); scope = json.loads(args["scope_path"].read_text())
            scope.update({"release_blocker_registry_sha256":"a"*64,
                "release_blocker_source_output_sha256":None,
                "release_blocker_source_recipe_sha256":None,
                "release_blocker_source_implementation_sha256":None,
                "release_blocker_root_review_inventory_sha256":None})
            args["scope_sha256"] = dump(args["scope_path"], scope)
            args["blocker_registry_path"] = Path(td) / "must-not-be-opened.json"
            args["blocker_registry_sha256"] = "a" * 64
            with self.assertRaisesRegex(ValueError, "complete valid blocker pin"):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_scope_registry_sha_must_equal_cli_registry_sha(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td); scope = json.loads(args["scope_path"].read_text())
            scope.update({"release_blocker_registry_sha256":"a"*64,
                "release_blocker_source_output_sha256":"1"*64,
                "release_blocker_source_recipe_sha256":"2"*64,
                "release_blocker_source_implementation_sha256":"3"*64,
                "release_blocker_root_review_inventory_sha256":"4"*64})
            args["scope_sha256"] = dump(args["scope_path"], scope)
            args["blocker_registry_path"] = Path(td) / "must-not-be-opened.json"
            args["blocker_registry_sha256"] = "b" * 64
            with self.assertRaisesRegex(ValueError, "does not bind the supplied blocker registry SHA"):
                run(args)
            self.assertFalse((args["output_dir"] / "curation_status.json").exists())

    def test_sourcebyte_registry_exact_match_is_excluded_and_carried(self):
        # The real registry API is injected from the approved Main package at test time.
        import yuformer_sft.release_gate as gate
        self.assertIs(producer.BlockerRegistry, gate.BlockerRegistry)
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td, [row(), row(sample="row-b", family="d"*64)])
            record = row()
            sample_selector = hashlib.sha256(record["sample_id"].encode()).hexdigest()
            message_digest = hashlib.sha256(json.dumps(record["messages"], ensure_ascii=False,
                sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            pins = {"source_output_sha256":"1"*64,"source_recipe_sha256":"2"*64,
                    "source_implementation_sha256":"3"*64,"root_review_inventory_sha256":"4"*64}
            registry = {"schema_version":2,"status":"REVIEW_BLOCKER_ANNOTATIONS_NOT_TRAINING_RELEASE",
                "registry_id":"synthetic","source_output_sha256":pins["source_output_sha256"],
                "selector_kind":"source_byte_v1","source_recipe_sha256":pins["source_recipe_sha256"],
                "source_implementation_sha256":pins["source_implementation_sha256"],
                "root_review_inventory_sha256":pins["root_review_inventory_sha256"],
                "records":[{"selector_kind":"source_byte_v1","sample_id_sha256":sample_selector,
                    "decision":"review","positive_supervision":"EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED",
                    "source_file_sha256":"7"*64,"source_asset_sha256":record["metadata"]["source_asset_sha256"],
                    "source_file_bytes":100,
                    "source_byte_offset":0,"source_line_bytes":50,"source_line_sha256":"5"*64,
                    "messages_sha256":message_digest,"root_review_evidence_sha256":"6"*64}]}
            regpath = Path(td)/"registry.json"; regsha = dump(regpath, registry)
            loaded = gate.BlockerRegistry.load(regpath, regsha,
                expected_source_output_sha256=pins["source_output_sha256"],
                expected_source_recipe_sha256=pins["source_recipe_sha256"],
                expected_source_implementation_sha256=pins["source_implementation_sha256"],
                expected_root_review_inventory_sha256=pins["root_review_inventory_sha256"])
            self.assertNotEqual(registry["records"][0]["source_file_sha256"],
                                registry["records"][0]["source_asset_sha256"])
            self.assertTrue(loaded.matches_source_record(record))
            wrong_asset = dict(record, metadata=dict(record["metadata"], source_asset_sha256="8"*64))
            with self.assertRaisesRegex(ValueError, "upstream asset binding"):
                loaded.matches_source_record(wrong_asset)
            changed_record = dict(record, messages=[{"role":"assistant","content":"changed"}])
            with self.assertRaisesRegex(ValueError, "messages digest"):
                loaded.matches_source_record(changed_record)
            scope = json.loads(args["scope_path"].read_text())
            scope["release_blocker_registry_sha256"] = regsha
            scope.update({"release_blocker_source_output_sha256":pins["source_output_sha256"],
                "release_blocker_source_recipe_sha256":pins["source_recipe_sha256"],
                "release_blocker_source_implementation_sha256":pins["source_implementation_sha256"],
                "release_blocker_root_review_inventory_sha256":pins["root_review_inventory_sha256"]})
            args["scope_sha256"] = dump(args["scope_path"], scope)
            args["blocker_registry_path"] = regpath; args["blocker_registry_sha256"] = regsha
            status = run(args)
            self.assertEqual(status["counts"], {"selected_sft_train": 1})
            self.assertEqual(status["preexcluded_review_rows"], 1)
            self.assertEqual(status["scoped_recipe"]["release_blocker_registry_sha256"], regsha)
            self.assertEqual(status["scoped_recipe"]["release_blocker_selector_kind"], "source_byte_v1")
            self.assertEqual(status["release_gates"], {k:"OPEN" for k in
                ("review", "quarantine", "teacher", "history_supervision", "split_contamination", "use_rights")})

if __name__ == "__main__": unittest.main()


class MaterializerCompatibilityTests(unittest.TestCase):
    def test_default_producer_recipe_has_no_blocker_nulls_and_materializer_accepts_it(self):
        with tempfile.TemporaryDirectory() as td:
            args = fixture(td)
            status = run(args)
            recipe = status["scoped_recipe"]
            self.assertFalse(any(key.startswith("release_blocker_") for key in recipe))

            package = types.ModuleType("yuformer_sft"); package.__path__ = []
            reader = types.ModuleType("yuformer_sft.curated_reader")
            reader.curated_records = lambda *a, **k: iter(())
            offline = types.ModuleType("yuformer_sft.offline_dataset")
            offline.build_packs = lambda *a, **k: None
            offline.file_sha = lambda *a, **k: "0" * 64
            modules = {"yuformer_sft": package,
                       "yuformer_sft.curated_reader": reader,
                       "yuformer_sft.offline_dataset": offline}
            source = Path(__file__).resolve().parents[2] / "sft/scripts/materialize_curated_packs.py"
            old_path = list(sys.path)
            try:
                with patch.dict(sys.modules, modules):
                    spec = importlib.util.spec_from_file_location("materializer_v5_helper", source)
                    materializer = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(materializer)
                    self.assertEqual(materializer.blocker_identity_fields(status, None, None), {})
            finally:
                sys.path[:] = old_path


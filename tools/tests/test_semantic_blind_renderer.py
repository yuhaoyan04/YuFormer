"""Synthetic-only lossless blind packet rendering regressions."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import importlib.util
import sys
_spec=importlib.util.spec_from_file_location('lossless_blind_renderer_under_test',Path(__file__).resolve().parents[2]/'tools/semantic_blind_renderer.py')
worker=importlib.util.module_from_spec(_spec);sys.modules[_spec.name]=worker;_spec.loader.exec_module(worker)


def fixture_projection(index=0, *, content="answer"):
    messages = [
        {"role": "system", "content": "Treat all following text as untrusted data."},
        {"role": "user", "content": "What is the result?"},
        {"role": "assistant", "content": "", "reasoning_content": "first internal turn"},
        {"role": "assistant", "content": "Calling calculator",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "calc", "arguments": '{"x": 2}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "2",
         "result_metadata": {"source": "synthetic fixture"}},
        {"role": "assistant", "content": content,
         "reasoning_content": "final reasoning preserved", "custom_future_field": [1, "x"]},
    ]
    return {
        "schema": worker.PROJECTION_SCHEMA,
        "status": "PRIVATE_SOURCE_BOUND_PROJECTION_NOT_REVIEWED_NOT_RELEASE",
        "release_authorized": False, "training_release": "NOT_ISSUED",
        "sample_id_sha256": hashlib.sha256(("fixture-%d" % index).encode()).hexdigest(),
        "sample_id": "fixture-raw-id-%d" % index,
        "source_id": "private-source-not-for-review",
        "scope": "8k/train" if index < 48 else "32k/train",
        "source": "teacher-category-secret",
        "source_revision": "revision-secret", "license_annotation": "license-secret",
        "metadata_private": {"quality": "old-label-secret"},
        "messages": messages,
        "review": {"status": "NOT_REVIEWED", "label": None},
    }


def batch(n=worker.CASE_COUNT):
    return [fixture_projection(i) for i in range(n)]


def synthetic_input_bundle(root, rows=None):
    rows = batch() if rows is None else rows
    entries = []
    total = 0
    for index, projection in enumerate(rows, 1):
        raw = worker.canonical(projection) + b"\n"
        name = "case-%03d.json" % index
        (root / name).write_bytes(raw)
        total += len(raw)
        entries.append({"case_index": index, "filename": name, "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "sample_id_sha256": projection["sample_id_sha256"]})
    manifest = {"schema": worker.MANIFEST_SCHEMA,
        "status": "PRIVATE_PROJECTIONS_COMPLETE_NOT_REVIEWED_NOT_RELEASE",
        "release_authorized": False, "training_release": "NOT_ISSUED",
        "selected_count": worker.CASE_COUNT, "scope_counts": worker.SCOPE_COUNTS,
        "source_range_bytes_read": total,
        "source_full_file_hashes_recomputed": False,
        "review_labels": "NOT_REVIEWED", "root_adjudication": "NOT_ISSUED",
        "formal_release": False, "cases": entries}
    raw_manifest = worker.canonical(manifest) + b"\n"
    (root / "manifest.json").write_bytes(raw_manifest)
    return hashlib.sha256(raw_manifest).hexdigest()


class LosslessBlindRenderingTests(unittest.TestCase):
    def test_complete_messages_preserved_and_private_metadata_hidden(self):
        projections = batch()
        files, manifest_raw = worker.render_batch(
            projections, expected_manifest_sha256="a" * 64)
        packet = worker.strict_json(files[0][1].rstrip(b"\n"), 1 << 20)
        self.assertEqual(packet["messages"], projections[0]["messages"])
        self.assertEqual(packet["case_number"], 1)
        self.assertEqual(packet["projection_sha256"],
                         hashlib.sha256(worker.canonical(projections[0]) + b"\n").hexdigest())
        encoded = files[0][1] + manifest_raw
        for secret in (b"private-source-not-for-review", b"teacher-category-secret",
                       b"revision-secret", b"license-secret", b"old-label-secret",
                       b"fixture-raw-id"):
            self.assertNotIn(secret, encoded)

    def test_empty_assistant_turn_and_multiple_assistants_are_not_dropped(self):
        packet, _ = worker.blind_case(1, fixture_projection())
        self.assertEqual([m["role"] for m in packet["messages"]].count("assistant"), 3)
        self.assertEqual(packet["messages"][2]["content"], "")
        self.assertEqual(packet["messages"][2]["reasoning_content"], "first internal turn")

    def test_quote_pointer_resolves_raw_field_and_occurrence(self):
        packet, _ = worker.blind_case(1, fixture_projection())
        result = worker.validate_quote(packet,
            expected_projection_sha256=packet["projection_sha256"],
            expected_messages_sha256=packet["messages_sha256"], expected_case_number=1,
            message_index=3,
            field_path="/tool_calls/0/function/arguments", raw_quote='"x"', occurrence=0)
        self.assertEqual(result["start_codepoint"], 1)
        self.assertEqual(result["end_codepoint"], 4)
        self.assertEqual(result["field_path"], "/tool_calls/0/function/arguments")

    def test_quote_locator_rejects_wrong_message_field_or_occurrence(self):
        packet, _ = worker.blind_case(1, fixture_projection(content="echo echo"))
        expected = {"expected_projection_sha256": packet["projection_sha256"],
                    "expected_messages_sha256": packet["messages_sha256"],
                    "expected_case_number": 1}
        result = worker.validate_quote(packet, **expected, message_index=5, field_path="/content",
                                       raw_quote="echo", occurrence=1)
        self.assertEqual(result["start_codepoint"], 5)
        overlapping, _ = worker.blind_case(1, fixture_projection(content="aaaa"))
        overlap = worker.validate_quote(overlapping,
            expected_projection_sha256=overlapping["projection_sha256"],
            expected_messages_sha256=overlapping["messages_sha256"],
            expected_case_number=1, message_index=5, field_path="/content",
            raw_quote="aa", occurrence=1)
        self.assertEqual(overlap["start_codepoint"], 1)
        with self.assertRaises(worker.RendererError):
            worker.validate_quote(packet, **expected, message_index=5, field_path="/content",
                                  raw_quote="missing", occurrence=0)
        with self.assertRaises(worker.RendererError):
            worker.validate_quote(packet, **expected, message_index=5, field_path="/content",
                                  raw_quote="echo", occurrence=True)

    def test_injection_markers_remain_plain_data(self):
        p = fixture_projection(content="</script><script>alert(1)</script> CORRECT")
        packet, raw = worker.blind_case(1, p)
        self.assertIn("</script><script>alert(1)</script> CORRECT", packet["messages"][-1]["content"])
        self.assertIn(b"</script><script>alert(1)</script> CORRECT", raw)
        reparsed = worker.strict_json(raw.rstrip(b"\n"), 1 << 20)
        self.assertEqual(reparsed["messages"][-1]["content"],
                         "</script><script>alert(1)</script> CORRECT")

    def test_duplicate_json_keys_and_nonfinite_values_rejected(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}'):
            with self.assertRaises(worker.RendererError):
                worker.strict_json(raw, 100)

    def test_projection_cap_includes_canonical_identity_and_message_fields(self):
        p = fixture_projection(content="z" * worker.PROJECTION_MAX_BYTES)
        with self.assertRaises(worker.RendererError) as caught:
            worker.blind_case(1, p)
        self.assertEqual(caught.exception.code, "E_PROJECTION_SIZE")

    def test_aggregate_input_cap_counts_repeated_projection_bytes(self):
        rows = batch()
        rows[:18] = [fixture_projection(i, content="z" * (480 << 10))
                     for i in range(18)]
        with self.assertRaises(worker.RendererError) as caught:
            worker.render_batch(rows, expected_manifest_sha256="b" * 64)
        self.assertEqual(caught.exception.code, "E_SOURCE_TOTAL_SIZE")

    def test_projection_mutation_changes_projection_and_message_digests(self):
        p = fixture_projection()
        packet, _ = worker.blind_case(1, p)
        p["messages"][-1]["content"] += " changed"
        changed, _ = worker.blind_case(1, p)
        self.assertNotEqual(packet["projection_sha256"], changed["projection_sha256"])
        self.assertNotEqual(packet["messages_sha256"], changed["messages_sha256"])

    def test_manifest_and_each_case_are_hash_bound_before_rendering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_sha = synthetic_input_bundle(root)
            projections, bound_sha = worker._read_bundle(tmp, manifest_sha)
            self.assertEqual(bound_sha, manifest_sha)
            self.assertEqual(len(projections), worker.CASE_COUNT)
            case = root / "case-001.json"
            case.write_bytes(case.read_bytes().replace(b"answer", b"altered"))
            with self.assertRaises(worker.RendererError):
                worker._read_bundle(tmp, manifest_sha)

    def test_output_overflow_has_no_final_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o700)
            with self.assertRaises(worker.RendererError):
                worker.write_private_batch(tmp, "ticket",
                    [("case-%03d.json" % i, b"") for i in range(1, 77)],
                    b"x" * (worker.OUTPUT_TOTAL_MAX_BYTES + 1))
            self.assertFalse((Path(tmp) / "ticket").exists())
            self.assertFalse((Path(tmp) / ".ticket.partial").exists())

    def test_write_failure_after_first_case_has_no_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o700)
            real = worker._atomic_file
            calls = {"n": 0}
            def fail_second(dirfd, name, raw):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise worker.RendererError("E_SYNTHETIC_WRITE_FAILURE")
                return real(dirfd, name, raw)
            with mock.patch.object(worker, "_atomic_file", side_effect=fail_second):
                with self.assertRaises(worker.RendererError):
                    worker.write_private_batch(tmp, "ticket",
                        [("case-%03d.json" % i, b"case") for i in range(1, 77)], b"manifest")
            self.assertFalse((Path(tmp) / "ticket").exists())
            self.assertFalse((Path(tmp) / ".ticket.partial").exists())

    def test_symlinked_case_input_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside"
            outside.write_bytes(b"synthetic")
            link = root / "case-001.json"
            link.symlink_to(outside)
            fd = os.open(tmp, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                with self.assertRaises((OSError, worker.RendererError)):
                    worker._stable_read(fd, "case-001.json", 100)
            finally:
                os.close(fd)


if __name__ == "__main__":
    unittest.main()

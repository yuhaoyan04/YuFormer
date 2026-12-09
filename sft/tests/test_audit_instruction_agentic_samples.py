import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "audit_instruction_agentic_samples.py"
SPEC = importlib.util.spec_from_file_location("audit_instruction_agentic_samples", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SampleAuditTests(unittest.TestCase):
    def test_valid_multistep_trace_and_verifier_metadata(self):
        row = {
            "license": "Apache-2.0",
            "source_revision": "a" * 40,
            "task": "agentic",
            "tests": ["opaque"],
            "messages": [
                {"role": "user", "content": "Return JSON and include keyword alpha."},
                {"role": "assistant", "tool_calls": [
                    {"id": "c1", "function": {"name": "search", "arguments": "{\"q\":\"x\"}"}},
                    {"id": "c2", "function": {"name": "lookup", "arguments": {"id": 1}}},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "opaque result"},
                {"role": "tool", "tool_call_id": "c2", "content": "opaque result"},
                {"role": "assistant", "content": "opaque answer"},
            ],
        }
        result = MODULE.inspect_record(row)
        self.assertTrue(result["complete_tool_cycles"])
        self.assertTrue(result["multi_call_tool_trace"])
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["task_labels"], ["agentic"])
        self.assertEqual(result["instruction_markers"], ["format", "lexical"])
        self.assertTrue(result["has_verifier_evidence_field"])

    def test_unanswered_call_and_bad_arguments_are_review_flags(self):
        row = {"messages": [
            {"role": "user", "content": "Do it"},
            {"role": "assistant", "tool_calls": [
                {"id": "c", "function": {"name": "f", "arguments": "[]"}},
            ]},
        ]}
        result = MODULE.inspect_record(row)
        self.assertFalse(result["complete_tool_cycles"])
        self.assertIn("arguments_not_json_object", result["tool_errors"])
        self.assertIn("unanswered_calls_at_end", result["tool_errors"])

    def test_shape_signal_rejects_empty_unknown_and_non_object_messages(self):
        for messages in ([], [{"role": "other", "content": "x"}], ["not a message"]):
            result = MODULE.inspect_record({"messages": messages})
            self.assertFalse(result["canonical_messages_shape_valid"])
            self.assertTrue(result["message_shape_errors"])

    def test_empty_final_assistant_does_not_complete_tool_trace(self):
        row = {"messages": [
            {"role": "user", "content": "Use a tool"},
            {"role": "assistant", "tool_calls": [
                {"id": "c", "function": {"name": "f", "arguments": {}}},
            ]},
            {"role": "tool", "tool_call_id": "c", "content": "result"},
            {"role": "assistant", "content": ""},
        ]}
        self.assertFalse(MODULE.inspect_record(row)["complete_tool_cycles"])

    def test_malformed_tool_call_fields_do_not_look_canonical(self):
        rows = [
            {"messages": [
                {"role": "user", "content": "Use a tool"},
                {"role": "assistant", "tool_calls": "not-an-array"},
                {"role": "assistant", "content": "answer"},
            ]},
            {"messages": [
                {"role": "user", "content": "Use a tool"},
                {"role": "assistant", "tool_calls": [
                    {"id": "same", "function": {"name": "f", "arguments": {}}},
                ]},
                {"role": "tool", "tool_call_id": "same", "content": "first"},
                {"role": "assistant", "tool_calls": [
                    {"id": "same", "function": {"name": "g", "arguments": {}}},
                ]},
                {"role": "tool", "tool_call_id": "same", "content": "ambiguous"},
                {"role": "assistant", "content": "answer"},
            ]},
        ]
        for row in rows:
            result = MODULE.inspect_record(row)
            self.assertFalse(result["canonical_messages_shape_valid"])
            self.assertFalse(result["complete_tool_cycles"])

    def test_sample_limits_and_report_does_not_emit_content(self):
        rows = [
            {"task": "science", "messages": [{"role": "user", "content": "SECRET PROMPT"}]},
            {"task": "instruction", "messages": [{"role": "user", "content": "Another"}]},
        ]
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "rows.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            report = MODULE.audit_sample(source, max_records=1, max_bytes=2048)
        self.assertEqual(report["sampled_nonblank_records"], 1)
        self.assertTrue(report["record_cap_reached"])
        self.assertEqual(report["task_label_record_counts"], {"science": 1})
        self.assertFalse(report["content_emitted"])
        self.assertFalse(report["sampled_prefix_sha256_is_full_file_sha"])
        self.assertNotIn("SECRET PROMPT", json.dumps(report))

    def test_hard_bounds_reject_wide_scan(self):
        with self.assertRaises(ValueError):
            MODULE.audit_sample(Path("unused"), max_records=1001, max_bytes=1024)
        with self.assertRaises(ValueError):
            MODULE.audit_sample(Path("unused"), max_records=10, max_bytes=10 * 1024 * 1024 + 1)
        with self.assertRaises(ValueError):
            MODULE.audit_sample(Path("unused"), max_records=True, max_bytes=10)
        with self.assertRaises(ValueError):
            MODULE.audit_sample(Path("unused"), max_records=10, max_bytes=True)


if __name__ == "__main__":
    unittest.main()

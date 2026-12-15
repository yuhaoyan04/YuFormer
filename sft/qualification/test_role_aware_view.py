"""Synthetic regressions for explicit roles and complete review views."""
import unittest

from role_aware_view import build_role_aware_view, validate_role_aware_view


class RoleAwareViewDraftTests(unittest.TestCase):
    def test_system_opener_is_not_mistaken_for_assistant_answer(self):
        record = {"messages": [
            {"role": "system", "content": "Answer carefully."},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]}
        view = build_role_aware_view(record)
        self.assertEqual(view["role_counts"], {"assistant": 1, "system": 1, "user": 1})
        answer = [x for x in view["fields"] if x["field"] == "content" and x["role"] == "assistant"]
        self.assertEqual(answer[0]["message_index"], 2)
        self.assertEqual(answer[0]["chunks"][0]["text"], "Answer")
        self.assertEqual(validate_role_aware_view(record, view)["message_count"], 3)

    def test_multiple_assistant_turns_keep_independent_indices(self):
        record = {"messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2", "reasoning_content": "R2"},
        ]}
        view = build_role_aware_view(record)
        assistants = [x for x in view["fields"] if x["role"] == "assistant" and x["field"] == "content"]
        self.assertEqual([x["message_index"] for x in assistants], [1, 3])
        self.assertEqual([x["chunks"][0]["text"] for x in assistants], ["A1", "A2"])
        self.assertEqual(view["role_counts"]["assistant"], 2)

    def test_tool_handoff_preserves_call_id_and_tool_result(self):
        record = {"messages": [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call-1", "content": "found"},
            {"role": "assistant", "content": "Here is the result."},
        ]}
        view = build_role_aware_view(record)
        tool_calls = next(x for x in view["fields"] if x["message_index"] == 0 and x["field"] == "tool_calls")
        tool_id = next(x for x in view["fields"] if x["message_index"] == 1 and x["field"] == "tool_call_id")
        tool_text = next(x for x in view["fields"] if x["message_index"] == 1 and x["field"] == "content")
        self.assertIn('"name":"lookup"', tool_calls["chunks"][0]["text"])
        self.assertEqual(tool_id["chunks"][0]["text"], "call-1")
        self.assertEqual(tool_text["chunks"][0]["text"], "found")
        self.assertTrue(validate_role_aware_view(record, view)["valid"])

    def test_empty_reasoning_and_empty_content_are_present_not_dropped(self):
        record = {"messages": [{"role": "assistant", "content": "", "reasoning_content": "",
                               "tool_calls": [{"id": "x", "function": {"name": "f", "arguments": "{}"}}]}]}
        view = build_role_aware_view(record)
        fields = {x["field"]: x for x in view["fields"]}
        self.assertTrue(fields["content"]["present"])
        self.assertEqual(fields["content"]["value_kind"], "empty_string")
        self.assertTrue(fields["reasoning_content"]["present"])
        self.assertEqual(fields["reasoning_content"]["total_utf8_bytes"], 0)
        self.assertTrue(fields["tool_calls"]["present"])
        self.assertEqual(fields["tool_call_id"]["value_kind"], "missing")

    def test_chinese_chunks_obey_utf8_byte_limit_and_reconstruct_exactly(self):
        text = "中文边界🙂" * 1300
        record = {"messages": [{"role": "assistant", "content": text}]}
        view = build_role_aware_view(record, max_chunk_bytes=4096)
        field = next(x for x in view["fields"] if x["field"] == "content")
        chunks = field["chunks"]
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c["text"].encode("utf-8")) <= 4096 for c in chunks))
        self.assertEqual("".join(c["text"] for c in chunks), text)
        self.assertEqual(chunks[0]["byte_start"], 0)
        self.assertEqual(chunks[-1]["byte_end"], len(text.encode("utf-8")))

    def test_dropped_chunk_is_rejected(self):
        record = {"messages": [{"role": "assistant", "content": "x" * 9000}]}
        view = build_role_aware_view(record)
        content = next(x for x in view["fields"] if x["field"] == "content")
        content["chunks"].pop(0)
        with self.assertRaisesRegex(ValueError, "review_view_missing_duplicate"):
            validate_role_aware_view(record, view)

    def test_duplicate_or_reordered_chunk_is_rejected(self):
        record = {"messages": [{"role": "assistant", "content": "y" * 9000}]}
        view = build_role_aware_view(record)
        content = next(x for x in view["fields"] if x["field"] == "content")
        content["chunks"].append(dict(content["chunks"][0]))
        with self.assertRaisesRegex(ValueError, "review_view_missing_duplicate"):
            validate_role_aware_view(record, view)


if __name__ == "__main__":
    unittest.main()

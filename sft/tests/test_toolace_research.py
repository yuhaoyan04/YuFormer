import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path


SRC_ROOT = Path(__file__).parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from yuformer_sft.toolace_research import (  # noqa: E402
    AssetIntegrityError,
    adapt_row,
    convert_asset,
    iter_json_array,
    parse_call_bundle,
)


class ToolACEResearchTests(unittest.TestCase):
    def test_call_parser_supports_spaces_and_nested_arguments_without_eval(self):
        calls = parse_call_bundle(
            '[Market Trends API(trend_type="MARKET_INDEXES", country="us", '
            'query={"x": [1, 2], "pair": (3, 4), "text": "literal ] [ inside"})]'
        )
        self.assertEqual(calls, [{
            "name": "Market Trends API",
            "arguments": {
                "trend_type": "MARKET_INDEXES",
                "country": "us",
                "query": {"x": [1, 2], "pair": [3, 4], "text": "literal ] [ inside"},
            },
        }])
        pair = parse_call_bundle(
            '[lookup(id=3, filters={"include": ["a,b", "c=d"]})]'
            '[lookup(id=4, values=(5, (6, 7)))]'
        )
        self.assertEqual([call["arguments"]["id"] for call in pair], [3, 4])
        self.assertEqual(pair[0]["arguments"]["filters"], {"include": ["a,b", "c=d"]})
        self.assertEqual(pair[1]["arguments"]["values"], [5, [6, 7]])
        with self.assertRaises(ValueError):
            parse_call_bundle('[lookup(id=__import__("os"))]')
        with self.assertRaises(ValueError):
            parse_call_bundle('[lookup(score=NaN)]')
        with self.assertRaisesRegex(ValueError, "mismatched delimiter"):
            parse_call_bundle('[lookup(id=[1, 2})]')

    def test_parallel_outer_bundle_supports_nested_literals_and_rejects_partial_calls(self):
        parallel = parse_call_bundle(
            '[f(text="comma, equals= bracket ] [", '
            'nested={"items": ["x,y", {"k": "v=]"}]}) , '
            'g(payload={"list": [1, 2], "text": "a,b=c"})]'
        )
        adjacent = parse_call_bundle(
            '[f(text="comma, equals= bracket ] [", '
            'nested={"items": ["x,y", {"k": "v=]"}]})]'
            '[g(payload={"list": [1, 2], "text": "a,b=c"})]'
        )
        self.assertEqual(parallel, adjacent)
        self.assertEqual([call["name"] for call in parallel], ["f", "g"])
        self.assertEqual(parallel[0]["arguments"]["nested"]["items"][1]["k"], "v=]")
        for malformed in (
            '[first(a=1),]',
            '[,second(a=2)]',
            '[first(a=1), second(b=__import__("os"))]',
            '[first(a=1), second(b=2)] trailing',
        ):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                parse_call_bundle(malformed)
        self.assertIsNone(parse_call_bundle('external [first(), second()]'))

    def test_adapter_keeps_same_name_parallel_call_result_pairing_ambiguous(self):
        raw = {
            "system": "tool definitions retained here",
            "conversations": [
                {"from": "user", "value": "look up two records"},
                {"from": "assistant", "value": '[Lookup(id=1), Lookup(id=2)]'},
                {"from": "tool", "value": '[{"name":"Lookup","results":{}}]'},
                {"from": "assistant", "value": "done"},
            ],
        }
        record, reasons = adapt_row(raw, row_index=5, source_row_sha256="e" * 64)
        self.assertIn("tool_result_pairing_missing_or_ambiguous", reasons)
        self.assertIn("unanswered_tool_calls", reasons)
        self.assertEqual(len(record["messages"][2]["tool_calls"]), 2)
        self.assertEqual(record["metadata"]["quality"]["decision"], "review")

    def test_review_receipt_uses_stable_aggregate_codes_but_preserves_row_diagnostics(self):
        raw = {"system": "s", "conversations": [
            {"from": "user", "value": "lookup twice"},
            {"from": "assistant", "value": '[Lookup(id=1), Lookup(id=2)]'},
            {"from": "assistant", "value": "done"},
        ]}
        payload = json.dumps([raw], ensure_ascii=False).encode()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "source.json", root / "review.jsonl"
            source.write_bytes(payload)
            result = convert_asset(source, output, expected_sha256=hashlib.sha256(payload).hexdigest(),
                                   expected_bytes=len(payload), expected_rows=1)
            receipt = json.loads(root.joinpath("review.status.json").read_text(encoding="utf-8"))
            emitted = json.loads(output.read_text(encoding="utf-8"))
            reasons = emitted["metadata"]["quality"]["reasons"]
            counts = result["review_reason_counts"]
            self.assertTrue(any(reason.startswith("unanswered tool calls: [") for reason in reasons))
            self.assertTrue(any(" appears before pending tool calls are answered: [" in reason
                                for reason in reasons))
            self.assertEqual(counts["record_unanswered_tool_calls"], 1)
            self.assertEqual(counts["record_message_before_pending_tool_calls"], 1)
            self.assertEqual(counts["unanswered_tool_calls"], 1)
            self.assertFalse(any("tace_" in key for key in counts))
            self.assertEqual(result["review_reason_counts_schema_version"], 1)
            self.assertEqual(result["review_reason_counts_semantics"],
                             "known_dynamic_validator_patterns_normalized_with_literal_fallback")
            self.assertEqual(receipt["receipt_schema_version"], 2)
            self.assertEqual(receipt["review_reason_counts_schema_version"], 1)
            self.assertEqual(receipt["release_status"], "REVIEW_CANDIDATE_NOT_RELEASED")
            self.assertEqual(emitted["metadata"]["quality"]["decision"], "review")
            self.assertEqual(emitted["metadata"]["toolace_adapter_version"], "toolace-review-adapter-v2")

    def test_adapter_preserves_source_trace_and_marks_derived_ids_review_only(self):
        raw = {
            "system": "Functions: [Get Weather(city: string)]",
            "conversations": [
                {"from": "user", "value": "What is the weather in Paris?"},
                {"from": "assistant", "value": '[Get Weather(city="Paris")]'},
                {"from": "tool", "value": '[{"name":"Get Weather","results":{"temp_c":18}}]'},
                {"from": "assistant", "value": "It is 18 C."},
            ],
        }
        record, reasons = adapt_row(raw, row_index=7, source_row_sha256="b" * 64)
        self.assertEqual([m["role"] for m in record["messages"]], ["system", "user", "assistant", "tool", "assistant"])
        call_id = record["messages"][2]["tool_calls"][0]["id"]
        self.assertEqual(record["messages"][2]["tool_calls"][0]["function"]["arguments"], {"city": "Paris"})
        self.assertEqual(record["messages"][3]["tool_call_id"], call_id)
        self.assertEqual(record["messages"][3]["content"], raw["conversations"][2]["value"])
        self.assertEqual(record["metadata"]["source_turn_map"][1]["source_value_sha256"],
                         hashlib.sha256(raw["conversations"][1]["value"].encode()).hexdigest())
        self.assertTrue(record["metadata"]["tool_call_ids_are_adapter_derived"])
        self.assertEqual(record["metadata"]["quality"]["decision"], "review")
        self.assertIn("synthetic_tool_observations_not_independently_verified", reasons)

    def test_ambiguous_parallel_result_stays_review_with_missing_pair(self):
        raw = {
            "system": "tool definitions retained here",
            "conversations": [
                {"from": "user", "value": "look up two records"},
                {"from": "assistant", "value": '[Lookup(id=1)][Lookup(id=2)]'},
                {"from": "tool", "value": '[{"name":"Other Tool","results":{}}]'},
                {"from": "assistant", "value": "done"},
            ],
        }
        record, reasons = adapt_row(raw, row_index=4, source_row_sha256="c" * 64)
        self.assertIn("tool_result_pairing_missing_or_ambiguous", reasons)
        self.assertIn("unanswered_tool_calls", reasons)
        self.assertEqual(record["metadata"]["quality"]["decision"], "review")

    def test_upstream_ids_are_preserved_when_present(self):
        raw = {"system": "system", "conversations": [
            {"from": "user", "value": "lookup"},
            {"from": "assistant", "id": "upstream-call-7", "value": "[Lookup(id=7)]"},
            {"from": "tool", "tool_call_id": "upstream-call-7", "value": "{}"},
            {"from": "assistant", "value": "done"},
        ]}
        record, _ = adapt_row(raw, row_index=2, source_row_sha256="d" * 64)
        self.assertEqual(record["messages"][2]["tool_calls"][0]["id"], "upstream-call-7")
        self.assertEqual(record["messages"][3]["tool_call_id"], "upstream-call-7")
        self.assertEqual(record["metadata"]["source_turn_map"][1]["call_id_origin"], "upstream")

    def test_json_array_reader_streams_small_chunks_and_fails_closed(self):
        rows = [{"system": "s", "conversations": []}, {"system": "t", "conversations": []}]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            observed = list(iter_json_array(path, chunk_chars=7, max_record_bytes=4096))
            self.assertEqual([item[0] for item in observed], [1, 2])
            self.assertEqual([item[1] for item in observed], rows)
            path.write_text('[{"system":"' + ("x" * 200) + '"}]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "byte cap"):
                list(iter_json_array(path, chunk_chars=13, max_record_bytes=80))
            path.write_text('[{"system":1},]', encoding="utf-8")
            with self.assertRaises(ValueError):
                list(iter_json_array(path, chunk_chars=4, max_record_bytes=4096))

    def test_json_array_reader_rejects_duplicate_keys_and_nonfinite_constants_as_asset_errors(self):
        invalid_payloads = [
            (b'[{"key":1,"key":2}]', "E_JSON_DUPLICATE_OBJECT_KEY"),
            (b'[{"nested":{"key":1,"key":2}}]', "E_JSON_DUPLICATE_OBJECT_KEY"),
            (b'[{"value":NaN}]', "E_JSON_NONFINITE_NUMBER"),
            (b'[{"value":Infinity}]', "E_JSON_NONFINITE_NUMBER"),
            (b'[{"value":-Infinity}]', "E_JSON_NONFINITE_NUMBER"),
            (b'[{"value":1e999}]', "E_JSON_NONFINITE_NUMBER"),
            (b'[{"value":-1e999}]', "E_JSON_NONFINITE_NUMBER"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.json"
            for payload, code in invalid_payloads:
                with self.subTest(code=code, payload=payload):
                    path.write_bytes(payload)
                    with self.assertRaises(AssetIntegrityError) as caught:
                        list(iter_json_array(path, chunk_chars=3, max_record_bytes=4096))
                    self.assertEqual(caught.exception.code, code)
                    self.assertNotIsInstance(caught.exception, ValueError)

            path.write_bytes(b'[{"text":"\xff"}]')
            with self.assertRaises(AssetIntegrityError) as caught:
                list(iter_json_array(path, chunk_chars=2, max_record_bytes=4096))
            self.assertEqual(caught.exception.code, "E_SOURCE_UTF8")
            self.assertNotIsInstance(caught.exception, ValueError)

    def test_json_array_reader_preserves_finite_large_exponent(self):
        payload = b'[{"value":1e30}]'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.json"
            path.write_bytes(payload)
            observed = list(iter_json_array(path, chunk_chars=1, max_record_bytes=4096))
        self.assertEqual(observed[0][0], 1)
        self.assertEqual(observed[0][1], {"value": 1e30})
        self.assertEqual(observed[0][2], hashlib.sha256(b'{"value":1e30}').hexdigest())

    def test_json_array_reader_rejects_outer_trailing_garbage(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.json"
            path.write_bytes(b'[{"ok":true,}]')
            with self.assertRaisesRegex(ValueError, "malformed/truncated"):
                list(iter_json_array(path, chunk_chars=2, max_record_bytes=4096))
            path.write_bytes(b'[{"ok":true}] trailing')
            with self.assertRaisesRegex(ValueError, "extra content"):
                list(iter_json_array(path, chunk_chars=2, max_record_bytes=4096))

    def test_json_array_reader_preserves_valid_nested_rows_and_row_hashes_across_chunks(self):
        first = b'{"nested":{"items":[1,{"quoted":"] , }"}]}}'
        second = b'{"ok":true}'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.json"
            path.write_bytes(b'[  ' + first + b' ,\n ' + second + b' ]')
            observed = list(iter_json_array(path, chunk_chars=3, max_record_bytes=4096))
        self.assertEqual([row[0] for row in observed], [1, 2])
        self.assertEqual(observed[0][1], {"nested": {"items": [1, {"quoted": "] , }"}]}})
        self.assertEqual(observed[1][1], {"ok": True})
        self.assertEqual(observed[0][2], hashlib.sha256(first).hexdigest())
        self.assertEqual(observed[1][2], hashlib.sha256(second).hexdigest())

    def test_json_array_reader_row_hashes_cover_prefix_after_compaction_and_utf8(self):
        first = '{"text":"café","nested":[{"quoted":"[ }, ]"}]}'.encode("utf-8")
        second = b'{"values":[1,2,3],"ok":true}'
        third = b'{"tail":"done"}'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.json"
            path.write_bytes(b'[ \n' + first + b',\n ' + second + b', ' + third + b' ]')
            observed = list(iter_json_array(path, chunk_chars=2, max_record_bytes=4096))
        self.assertEqual([row[0] for row in observed], [1, 2, 3])
        self.assertEqual([row[2] for row in observed], [
            hashlib.sha256(first).hexdigest(),
            hashlib.sha256(second).hexdigest(),
            hashlib.sha256(third).hexdigest(),
        ])
        self.assertEqual(observed[0][1]["text"], "café")
        self.assertEqual(observed[1][1]["values"], [1, 2, 3])
        self.assertEqual(observed[2][1], {"tail": "done"})

    def test_conversion_requires_exact_size_hash_and_complete_count_before_promotion(self):
        raw = {
            "system": "Tools are listed here",
            "conversations": [
                {"from": "user", "value": "say hi"},
                {"from": "assistant", "value": "hello"},
            ],
        }
        payload = json.dumps([raw], ensure_ascii=False).encode()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "source.json", root / "review.jsonl"
            source.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            result = convert_asset(source, output, expected_sha256=digest,
                                   expected_bytes=len(payload), expected_rows=1)
            self.assertTrue(output.exists())
            self.assertEqual(result["rows"], 1)
            emitted = json.loads(output.read_text().splitlines()[0])
            self.assertEqual(emitted["metadata"]["quality"]["decision"], "review")
            self.assertTrue((root / "review.status.json").exists())

            failed_output = root / "failed.jsonl"
            with self.assertRaisesRegex(ValueError, "row count"):
                convert_asset(source, failed_output, expected_sha256=digest,
                              expected_bytes=len(payload), expected_rows=2)
            self.assertFalse(failed_output.exists())
            self.assertTrue(failed_output.with_name("failed.jsonl.partial").exists())

    def test_full_conversion_receipt_round_trips_without_release_claim(self):
        raw = {"system": "s", "conversations": [
            {"from": "user", "value": "find"},
            {"from": "assistant", "value": "[Search(query=\"x\")]"},
            {"from": "tool", "value": "simulated"},
            {"from": "assistant", "value": "answer"},
        ]}
        payload = json.dumps([raw], ensure_ascii=False).encode()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "source.json", root / "toolace.jsonl"
            receipt = root / "toolace-review.status.json"
            source.write_bytes(payload)
            result = convert_asset(source, output, expected_sha256=hashlib.sha256(payload).hexdigest(),
                                   expected_bytes=len(payload), expected_rows=1, receipt_path=receipt)
            stored = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(stored["conversion"], result)
            self.assertEqual(stored["conversion"]["source_sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(stored["receipt_schema_version"], 2)
            self.assertEqual(stored["review_reason_counts_schema_version"], 1)
            self.assertEqual(stored["conversion"]["output_sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
            self.assertEqual(stored["adapter_source_sha256"], result["adapter_source_sha256"])
            self.assertEqual(stored["release_status"], "REVIEW_CANDIDATE_NOT_RELEASED")
            self.assertEqual(stored["status"], "ISOLATED_TOOLACE_REVIEW_CANDIDATE_NOT_TRAINING_RELEASE")
            self.assertEqual(stored["publication_contract"], "yuformer-cooperative-write-once-flock-v1")
            self.assertIn(result["data_publication_method"], {"hardlink", "replace_fallback"})

    def test_existing_receipt_and_output_receipt_alias_fail_before_conversion(self):
        payload = json.dumps([{"system": "s", "conversations": []}]).encode()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "source.json", root / "out.jsonl"
            receipt = root / "out.status.json"
            source.write_bytes(payload)
            receipt.write_text("prior receipt\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                convert_asset(source, output, expected_sha256=hashlib.sha256(payload).hexdigest(),
                              expected_bytes=len(payload), expected_rows=1, receipt_path=receipt)
            self.assertEqual(receipt.read_text(encoding="utf-8"), "prior receipt\n")
            self.assertFalse(output.exists())
            with self.assertRaisesRegex(ValueError, "distinct path"):
                convert_asset(source, output, expected_sha256=hashlib.sha256(payload).hexdigest(),
                              expected_bytes=len(payload), expected_rows=1, receipt_path=output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

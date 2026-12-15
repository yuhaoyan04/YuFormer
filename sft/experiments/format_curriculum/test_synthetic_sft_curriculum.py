"""Source-only tests. Root may execute only under its own synthetic CPU scope."""
import collections
import hashlib
import importlib.util
import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

from generate_synthetic_sft_curriculum import (
    HELDOUT_COUNT,
    LANGUAGES,
    MAX_ROW_BYTES,
    SEED,
    STYLES,
    TRAIN_COUNT,
    _diagnostic_family_hashes,
    algorithm_sha256,
    family_sha256,
    generate_records,
    serialize_record,
)


def _records():
    digest = algorithm_sha256()
    return generate_records(
        source_id="test-procedural-source",
        source_revision=digest,
        license_id="TEST_ONLY_UNVERIFIED_LICENSE_ASSERTION",
        supplied_algorithm_sha256=digest,
        seed=SEED,
        languages=LANGUAGES,
    )


class _TinyTokenizer:
    def __init__(self):
        from yuformer_sft.packing import EOS_TOKEN, REQUIRED_SPECIAL_TOKENS
        self.specials = {token: index + 1 for index, token in enumerate(REQUIRED_SPECIAL_TOKENS)}
        self.specials[EOS_TOKEN] = 0
        self.by_id = {value: key for key, value in self.specials.items()}

    def token_to_id(self, token):
        return self.specials.get(token)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        tokens = sorted(self.specials, key=len, reverse=True)
        ids = []
        offset = 0
        while offset < len(text):
            found = next((token for token in tokens if text.startswith(token, offset)), None)
            if found is None:
                ids.append(1000 + ord(text[offset]))
                offset += 1
            else:
                ids.append(self.specials[found])
                offset += len(found)
        return SimpleNamespace(ids=ids)


class CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.heldout = _records()

    def test_fixed_horizon_and_four_format_language_balance(self):
        self.assertEqual(len(self.train), TRAIN_COUNT)
        self.assertEqual(len(self.heldout), HELDOUT_COUNT)
        for records, expected in ((self.train, TRAIN_COUNT), (self.heldout, HELDOUT_COUNT)):
            formats = collections.Counter(row["metadata"]["response_format"] for row in records)
            languages = collections.Counter(row["metadata"]["language"] for row in records)
            self.assertEqual(set(formats), set(STYLES))
            self.assertTrue(all(value == expected // len(STYLES) for value in formats.values()))
            self.assertEqual(set(languages), set(LANGUAGES))
            self.assertTrue(all(value == expected // len(LANGUAGES) for value in languages.values()))

    def test_fixed_seed_rebuilds_identical_records(self):
        rebuilt_train, rebuilt_heldout = _records()
        for left, right in ((self.train, rebuilt_train), (self.heldout, rebuilt_heldout)):
            digest_left = hashlib.sha256(b"".join(serialize_record(row) for row in left)).hexdigest()
            digest_right = hashlib.sha256(b"".join(serialize_record(row) for row in right)).hexdigest()
            self.assertEqual(digest_left, digest_right)

    def test_split_families_are_disjoint_and_diagnostic_families_never_train(self):
        train_families = {row["metadata"]["question_family_sha256"] for row in self.train}
        heldout_families = {row["metadata"]["question_family_sha256"] for row in self.heldout}
        self.assertFalse(train_families & heldout_families)
        self.assertFalse(train_families & _diagnostic_family_hashes())
        self.assertFalse(heldout_families & _diagnostic_family_hashes())

    def test_family_hash_ignores_format_language_and_commutative_order(self):
        self.assertEqual(family_sha256(3, "+", 8), family_sha256(8, "+", 3))
        self.assertEqual(family_sha256(3, "*", 8), family_sha256(8, "*", 3))
        self.assertNotEqual(family_sha256(3, "-", 8), family_sha256(8, "-", 3))

    def test_all_questions_match_python_integer_answer_oracle(self):
        english = re.compile(r"What is (\d+) ([+*\-]) (\d+)\?")
        chinese = re.compile(r"计算 (\d+) ([+*\-]) (\d+) 的结果是多少？")
        for record in self.train + self.heldout:
            language = record["metadata"]["language"]
            question = record["messages"][1]["content"]
            match = (english if language == "en" else chinese).fullmatch(question)
            self.assertIsNotNone(match)
            a, operator, b = int(match.group(1)), match.group(2), int(match.group(3))
            expected = {"+": a + b, "-": a - b, "*": a * b}[operator]
            style = record["metadata"]["response_format"]
            answer = record["messages"][2]["content"]
            expected_reply = {
                "integer": str(expected),
                "result_line": f"Result: {expected}",
                "json": json.dumps({"answer": expected}, separators=(",", ":")),
                "tagged": f"<answer>{expected}</answer>",
            }[style]
            self.assertEqual(answer, expected_reply)

    def test_original_diagnostic_generator_family_set_is_reproduced(self):
        path = Path(__file__).resolve().parents[1] / "format_generation_diagnostic/run_sft_synthetic_generation_arm.py"
        spec = importlib.util.spec_from_file_location("original_generation_contract", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cases = module.make_cases(0)["cases"]
        pattern = re.compile(r"What is (\d+) ([+*\-]) (\d+)\?")
        derived = set()
        for case in cases:
            match = pattern.fullmatch(case["messages"][-1]["content"])
            self.assertIsNotNone(match)
            derived.add(family_sha256(int(match.group(1)), match.group(2), int(match.group(3))))
        self.assertEqual(derived, _diagnostic_family_hashes())

    def test_real_record_contract_and_full_assistant_target_including_eos(self):
        from yuformer_sft.data_contract import validate_record
        from yuformer_sft.packing import EOS_TOKEN, IM_END, encode_chat, validate_tokenizer_contract

        for candidate in self.train + self.heldout:
            self.assertEqual(validate_record(candidate), [])
        record = self.train[0]
        self.assertEqual(validate_record(record), [])
        self.assertEqual([m["role"] for m in record["messages"]], ["system", "user", "assistant"])
        self.assertNotIn("reasoning_content", record["messages"][-1])
        tokenizer = _TinyTokenizer()
        encoded = encode_chat(record["messages"], tokenizer)
        eos = validate_tokenizer_contract(tokenizer)[EOS_TOKEN]
        assistant = record["messages"][-1]["content"]
        expected = (tokenizer.encode(assistant, add_special_tokens=False).ids
                    + tokenizer.encode(IM_END + "\n", add_special_tokens=False).ids + [eos])
        self.assertEqual([value for value in encoded.labels if value != -100], expected)
        self.assertEqual(encoded.labels[-1], eos)

    def test_bounded_serialization_refuses_overlength_without_truncating(self):
        record = self.train[0]
        raw = serialize_record(record)
        self.assertLessEqual(len(raw), MAX_ROW_BYTES)
        self.assertEqual(json.loads(raw), record)
        oversized = dict(record)
        oversized["messages"] = list(record["messages"])
        oversized["messages"][-1] = {"role": "assistant", "content": "x" * MAX_ROW_BYTES}
        with self.assertRaises(ValueError):
            serialize_record(oversized)

    def test_provenance_is_mandatory_and_source_hash_bound(self):
        with self.assertRaises(TypeError):
            generate_records()
        digest = algorithm_sha256()
        with self.assertRaises(ValueError):
            generate_records(source_id="x", source_revision="0" * 64,
                             license_id="caller", supplied_algorithm_sha256="0" * 64)
        row = self.train[0]
        self.assertEqual(row["source_revision"], digest)
        self.assertEqual(row["metadata"]["algorithm_sha256"], digest)
        self.assertEqual(row["metadata"]["provenance_status"],
                         "CALLER_SOURCE_AND_LICENSE_UNVERIFIED_DIAGNOSTIC_ONLY")


if __name__ == "__main__":
    unittest.main()

"""Unrun synthetic tests for the bounded Main build_packs worker."""
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pack_format_curriculum as worker
from pack_format_curriculum import (
    ALIGNMENT_PACKS,
    DIAGNOSTIC_POLICY,
    FORMAT_ORDER,
    LANGUAGE_ORDER,
    MAX_ROW_BYTES,
    SEQ_LEN,
    STAGE_RECIPE,
    _assert_family_separation,
    _family_sha,
    _pack_and_persist_qa,
    _preflight_encode,
    _publish_directory,
    _read_jsonl_once,
    _read_pinned_bytes,
    _tokenizer_from_controlled_bytes,
    _verify_answer,
    _verify_record,
)


class TinyTokenizer:
    """Small deterministic fixture tokenizer; production consumes Tokenizer.from_str bytes."""
    def __init__(self, charwise=False):
        from yuformer_sft.packing import EOS_TOKEN, REQUIRED_SPECIAL_TOKENS
        self.charwise = charwise
        self.special = {token: index + 1 for index, token in enumerate(REQUIRED_SPECIAL_TOKENS)}
        self.special[EOS_TOKEN] = 0

    def token_to_id(self, token):
        return self.special.get(token)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        pieces = []
        tokens = sorted(self.special, key=len, reverse=True)
        index = 0
        while index < len(text):
            special = next((token for token in tokens if text.startswith(token, index)), None)
            if special is not None:
                pieces.append(self.special[special]); index += len(special); continue
            end = index + 1
            if not self.charwise:
                while end < len(text) and not any(text.startswith(token, end) for token in tokens):
                    end += 1
            pieces.append(1000 + (sum(ord(ch) for ch in text[index:end]) % 100000))
            index = end
        return SimpleNamespace(ids=pieces)


def fixture_plan():
    return {
        "source_id": "fixture-procedural", "source_revision": "a" * 64,
        "license_id": "fixture-unverified", "generator_sha256": "a" * 64,
    }


def fixture_record(index, split, style="integer", language="en"):
    path = Path(__file__).with_name("generate_synthetic_sft_curriculum.py")
    spec = importlib.util.spec_from_file_location("reviewed_synthetic_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    family = module._unique_families(256, module.SEED, module._diagnostic_family_hashes())[index]
    plan = fixture_plan()
    return module.build_record(
        index, split, family, style, language,
        source_id=plan["source_id"], source_revision=plan["source_revision"],
        license_id=plan["license_id"], generator_sha256=plan["generator_sha256"],
    )


class BoundedInputTests(unittest.TestCase):
    def test_regular_input_is_opened_once_and_exact_bytes_hash_identity_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "one.jsonl"
            raw = b'{"sample_id":"x"}\n'
            path.write_bytes(raw)
            st = path.stat()
            descriptor = {"path": str(path), "size_bytes": len(raw),
                          "sha256": hashlib.sha256(raw).hexdigest(),
                          "identity": [st.st_dev, st.st_ino, st.st_size, st.st_mode,
                                       st.st_nlink, st.st_mtime_ns, st.st_ctime_ns]}
            real_open = os.open
            with mock.patch("pack_format_curriculum.os.open", wraps=real_open) as opener:
                got = _read_pinned_bytes(descriptor, cap=1024)
            self.assertEqual(got, raw)
            self.assertEqual(opener.call_count, 1)

    def test_symlink_and_wrong_hash_are_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); target = root / "target"; target.write_bytes(b"abc")
            link = root / "link"; link.symlink_to(target)
            st = target.stat()
            base = {"path": str(link), "size_bytes": 3,
                    "sha256": hashlib.sha256(b"abc").hexdigest(),
                    "identity": [st.st_dev, st.st_ino, st.st_size, st.st_mode,
                                 st.st_nlink, st.st_mtime_ns, st.st_ctime_ns]}
            with self.assertRaises(OSError):
                _read_pinned_bytes(base, cap=1024)
            base["path"] = str(target); base["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                _read_pinned_bytes(base, cap=1024)

    def test_input_byte_cap_is_checked_before_open(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "oversized.jsonl"
            path.write_bytes(b"abc")
            st = path.stat()
            descriptor = {"path": str(path), "size_bytes": 3,
                          "sha256": hashlib.sha256(b"abc").hexdigest(),
                          "identity": [st.st_dev, st.st_ino, st.st_size, st.st_mode,
                                       st.st_nlink, st.st_mtime_ns, st.st_ctime_ns]}
            with mock.patch("pack_format_curriculum.os.open") as opener:
                with self.assertRaises(ValueError):
                    _read_pinned_bytes(descriptor, cap=2)
            opener.assert_not_called()

    def test_jsonl_rejects_duplicate_keys_blank_lines_and_oversized_rows(self):
        with self.assertRaises(ValueError):
            _read_jsonl_once(b'{"x":1,"x":2}\n', {"size_bytes": 14}, expected_count=1)
        with self.assertRaises(ValueError):
            _read_jsonl_once(b"\n", {"size_bytes": 1}, expected_count=1)
        with self.assertRaises(ValueError):
            _read_jsonl_once(b'{"x":"' + b"a" * MAX_ROW_BYTES + b'"}\n',
                             {"size_bytes": MAX_ROW_BYTES + 9}, expected_count=1)

    def test_tokenizer_factory_receives_only_previously_read_controlled_bytes(self):
        captured = []
        result = _tokenizer_from_controlled_bytes(b"synthetic-tokenizer-json", lambda text: captured.append(text) or text)
        self.assertEqual(result, "synthetic-tokenizer-json")
        self.assertEqual(captured, ["synthetic-tokenizer-json"])


class RecordAndPackingTests(unittest.TestCase):
    def test_independent_integer_oracle_family_binding_and_main_schema(self):
        from yuformer_sft.data_contract import validate_record
        row = fixture_record(0, "train", "result_line", "zh")
        self.assertEqual(validate_record(row), [])
        family, language, style = _verify_record(row, "train", fixture_plan(), validate_record)
        self.assertEqual(family, row["metadata"]["question_family_sha256"])
        self.assertEqual((language, style), ("zh", "result_line"))
        bad = json.loads(json.dumps(row, ensure_ascii=False))
        bad["messages"][-1]["content"] = "Result: 999999999"
        with self.assertRaises(ValueError):
            _verify_record(bad, "train", fixture_plan(), validate_record)

    def test_json_answer_oracle_rejects_non_object_and_wrong_value_types(self):
        self.assertFalse(_verify_answer("null", "json", 4))
        self.assertFalse(_verify_answer('[4]', "json", 4))
        self.assertFalse(_verify_answer('{"answer":true}', "json", 1))
        self.assertFalse(_verify_answer('{"answer":4,"extra":0}', "json", 4))
        self.assertTrue(_verify_answer('{"answer":4}', "json", 4))

    def test_train_validation_and_original_diagnostic_families_are_excluded(self):
        with self.assertRaises(ValueError):
            _assert_family_separation({"same"}, {"same"}, set())
        with self.assertRaises(ValueError):
            _assert_family_separation({"train"}, {"heldout"}, {"train"})
        _assert_family_separation({"train"}, {"heldout"}, {"diagnostic"})

    def test_roster_counts_and_exclusion_roster_are_computed(self):
        from yuformer_sft.data_contract import validate_record
        train = [fixture_record(i, "train", FORMAT_ORDER[i % 4], LANGUAGE_ORDER[(i // 4) % 2])
                 for i in range(16)]
        validation = [fixture_record(i + 100, "validation", FORMAT_ORDER[i % 4], LANGUAGE_ORDER[(i // 4) % 2])
                      for i in range(8)]
        with mock.patch.object(worker, "TRAIN_COUNT", 16), mock.patch.object(worker, "VALIDATION_COUNT", 8):
            stats = worker.verify_rosters(train, validation, fixture_plan(), validate_record)
        self.assertEqual(stats["train"]["records"], 16)
        self.assertEqual(stats["validation"]["records"], 8)
        self.assertEqual(stats["diagnostic_family_exclusions"], 63)  # 64 prompts include one repeated commutative family

    def test_full_chat_encoder_assistant_mask_eos_and_512_limit(self):
        from yuformer_sft.packing import encode_chat, validate_tokenizer_contract
        row = fixture_record(0, "train", "integer", "en")
        tokenizer = TinyTokenizer()
        stats = _preflight_encode([row], tokenizer, encode_chat, validate_tokenizer_contract,
                                  {"inputs": {"tokenizer_json": {"sha256": "b" * 64}}})
        self.assertEqual(stats["eos_id"], 0)
        self.assertGreater(stats["assistant_targets"], 0)
        oversized = json.loads(json.dumps(row, ensure_ascii=False))
        oversized["messages"][1]["content"] = "x" * 700
        with self.assertRaises(ValueError):
            _preflight_encode([oversized], TinyTokenizer(charwise=True), encode_chat,
                              validate_tokenizer_contract,
                              {"inputs": {"tokenizer_json": {"sha256": "b" * 64}}})

    def test_actual_main_build_packs_packed_dataset_alignment_counts_and_publish(self):
        from yuformer_sft.packing import encode_chat, validate_tokenizer_contract
        tokenizer = TinyTokenizer()
        train = [fixture_record(i, "train", FORMAT, LANG)
                 for i, (FORMAT, LANG) in enumerate((
                     ("integer", "en"), ("result_line", "zh"), ("json", "en"), ("tagged", "zh"),
                     ("integer", "zh"), ("result_line", "en"), ("json", "zh"), ("tagged", "en"))) ]
        validation = [fixture_record(i + 20, "validation", "integer", "en") for i in range(8)]
        preflight = {}
        for split, rows in (("train", train), ("validation", validation)):
            preflight[split] = {"records": len(rows), "assistant_turns": len(rows),
                                **_preflight_encode(rows, tokenizer, encode_chat,
                                                    validate_tokenizer_contract,
                                                    {"inputs": {"tokenizer_json": {"sha256": "b" * 64}}})}
        identity = {"stage_recipe_id": STAGE_RECIPE,
                    "heldout_policy": DIAGNOSTIC_POLICY,
                    "posttrain_lineage_status": "UNBOUND_SYNTHETIC_CANDIDATE"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); stage = root / "stage"; stage.mkdir()
            manifests, persisted, tree_bytes, read_estimate = _pack_and_persist_qa(
                train, validation, tokenizer, stage, identity, 8, preflight)
            self.assertLess(read_estimate, 256 << 20)
            self.assertEqual(tree_bytes * 4, read_estimate)
            self.assertEqual(manifests["train"]["counts"]["records"], 8)
            self.assertEqual(manifests["validation"]["counts"]["records"], 8)
            self.assertEqual(manifests["train"]["counts"]["padding_packs"] < ALIGNMENT_PACKS, True)
            self.assertEqual(persisted[0]["steps_at_explicit_global_batch"], 1)
            final = root / "published";_publish_directory(stage, final)
            self.assertTrue((final / "train" / "manifest.json").is_file())
            self.assertTrue((final / "validation" / "manifest.json").is_file())
            self.assertFalse(stage.exists())


class RootBoundaryRegressionTests(unittest.TestCase):
    def test_growth_after_open_never_reads_beyond_exact_descriptor_size(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"input.jsonl";p.write_bytes(b"abc");st=p.stat()
            d={"path":str(p),"size_bytes":3,"sha256":hashlib.sha256(b"abc").hexdigest(),"identity":[st.st_dev,st.st_ino,st.st_size,st.st_mode,st.st_nlink,st.st_mtime_ns,st.st_ctime_ns]}
            read=os.read;seen=[]
            def growing(fd,n):
                if not seen:
                    with p.open("ab") as f:f.write(b"UNAUTHORIZED_EXTRA")
                raw=read(fd,n);seen.append(len(raw));return raw
            with mock.patch.object(worker.os,"read",side_effect=growing):
                with self.assertRaises(ValueError):worker._read_pinned_bytes(d,cap=1024)
            self.assertEqual(sum(seen),3)
    def test_real_rust_tokenizer_constructs_only_from_controlled_bytes(self):
        from tokenizers import Tokenizer,models,pre_tokenizers,AddedToken
        from yuformer_sft.packing import REQUIRED_SPECIAL_TOKENS,EOS_TOKEN,encode_chat,validate_tokenizer_contract
        ordered=[EOS_TOKEN]+[x for x in REQUIRED_SPECIAL_TOKENS if x!=EOS_TOKEN]+["[UNK]"]
        tok=Tokenizer(models.WordLevel({x:i for i,x in enumerate(ordered)},unk_token="[UNK]"))
        tok.pre_tokenizer=pre_tokenizers.Whitespace();tok.add_special_tokens([AddedToken(x,special=True) for x in REQUIRED_SPECIAL_TOKENS])
        raw=tok.to_str().encode();loaded=worker._tokenizer_from_controlled_bytes(raw,Tokenizer.from_str)
        self.assertEqual(loaded.token_to_id(EOS_TOKEN),0)
        row=fixture_record(7,"train","json","zh")
        info=worker._preflight_encode([row],loaded,encode_chat,validate_tokenizer_contract,{"inputs":{"tokenizer_json":{"sha256":hashlib.sha256(raw).hexdigest()}}})
        self.assertGreater(info["assistant_targets"],0)
        self.assertEqual(sum(info["assistant_targets_by_format"].values()),info["assistant_targets"])

if __name__ == "__main__":
    unittest.main()

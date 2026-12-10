"""Synthetic-only checks for the V5 full-pack streaming auditor."""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
import errno
import json
import os
from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "audit_packed_arrays_stream.py"
SPEC = importlib.util.spec_from_file_location("v5_stream_pack_audit_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _fixture_pack():
    width = 8193
    tokens = [1, 0] + [0] * (width - 2) + [0] * width
    targets = [-100, 0] + [-100] * (width - 2) + [-100] * width
    boundaries = [0, 2, width, 0, width]
    offsets = [0, 3, 5]
    manifest = {
        "schema_version": "yuformer-sft-packs-v1",
        "status": "PACKED_CANDIDATE_NOT_TRAINING_RELEASE",
        "shift": "reader_once_S_plus_1", "split": "train",
        "seq_len": 8192, "stored_width": width, "num_packs": 2,
        "tokenizer_sha256": "a" * 64, "max_token_id": 1, "padding_id": 0,
        "source_mix_window_assistant_targets": 1, "source_mix_windows": 1,
        "source_serialized_tokens": {"fixture": 2},
        "source_assistant_targets": {"fixture": 1},
        "counts": {"records": 1, "real_packs": 1, "padding_packs": 1,
                   "real_tokens": 2, "assistant_targets": 1, "overlength_records": 0},
        "files": {}, "audit_files": {},
    }
    return width, tokens, targets, boundaries, offsets, manifest


def _entry(name, raw):
    return {"path": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _aux_entry(raw):
    # Real pack manifests identify audit files by map key; only inventory rows
    # carry resolved paths. Keep fixtures on that producer shape.
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


class PackAccountingTests(unittest.TestCase):
    def test_complete_array_stream_sha_and_accounting(self):
        width, tokens, targets, boundaries, offsets, manifest = _fixture_pack()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            token_raw = struct.pack("<" + "I" * len(tokens), *tokens)
            target_raw = struct.pack("<" + "i" * len(targets), *targets)
            boundary_raw = struct.pack("<" + "I" * len(boundaries), *boundaries)
            offset_raw = struct.pack("<" + "Q" * len(offsets), *offsets)
            entries = {}
            for kind, name, raw in (
                ("tokens", "tokens.u32", token_raw), ("targets", "targets.i32", target_raw),
                ("boundaries", "boundaries.u32", boundary_raw), ("offsets", "offsets.u64", offset_raw)):
                (root / name).write_bytes(raw)
                entries[kind] = _entry(name, raw)
            manifest["files"] = entries
            result = AUDIT._audit_arrays("8k/train", root, manifest, AUDIT.ReadBudget(1 << 20))
            self.assertEqual(result["counts"]["records"], 1)
            self.assertEqual(result["counts"]["padding_packs"], 1)
            self.assertEqual(result["per_pack_record_counts"], [1, 0])
            self.assertEqual(set(result["binary_files"]), {"tokens", "targets"})
            self.assertEqual(result["binary_files"]["tokens"]["sha256"], entries["tokens"]["sha256"])

    def test_real_only_array_stream_exports_all_five_counters_including_zero_padding(self):
        width = 8193
        tokens = [1, 0] + [0] * (width - 2)
        targets = [-100, 0] + [-100] * (width - 2)
        boundaries = [0, 2, width]
        offsets = [0, len(boundaries)]
        manifest = {
            "shift": "reader_once_S_plus_1", "stored_width": width, "num_packs": 1,
            "max_token_id": 1, "padding_id": 0,
            "files": {},
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            entries = {}
            for kind, name, raw in (
                ("tokens", "tokens.u32", struct.pack("<" + "I" * width, *tokens)),
                ("targets", "targets.i32", struct.pack("<" + "i" * width, *targets)),
                ("boundaries", "boundaries.u32", struct.pack("<III", *boundaries)),
                ("offsets", "offsets.u64", struct.pack("<QQ", *offsets)),
            ):
                (root / name).write_bytes(raw)
                entries[kind] = _entry(name, raw)
            manifest["files"] = entries
            result = AUDIT._audit_arrays("8k/train", root, manifest, AUDIT.ReadBudget(1 << 20))
        counts = result["counts"]
        self.assertEqual(set(counts), {"assistant_targets", "real_tokens", "real_packs", "padding_packs", "records"})
        self.assertEqual(counts, {"assistant_targets": 1, "real_tokens": 2,
                                  "real_packs": 1, "padding_packs": 0, "records": 1})

    def test_failure_progress_keeps_phase_bytes_and_safe_key_without_exception_text(self):
        budget = AUDIT.ReadBudget(1024)
        budget.add(17)
        budget.files.append({"path": "/fixture/tokens.u32", "bytes": 17, "sha256": "a" * 64})
        exc = KeyError("padding_packs")
        capsule = AUDIT._bounded_failure_progress(
            exc, "packed_arrays", "8k/train", "tokens/targets", budget,
            completed_scope_count=1, completed_scope_records=3,
            current_scope_ordinal=2, current_scope_expected_records=5)
        self.assertEqual(capsule["failure_code"], "E_KEYERROR")
        self.assertEqual(capsule["error_key"], "padding_packs")
        self.assertEqual(capsule["safe_message"], "missing key: padding_packs")
        self.assertEqual(capsule["phase"], "packed_arrays")
        self.assertEqual(capsule["logical_input_bytes_read_at_failure"], 17)
        self.assertEqual(capsule["completed_input_file_receipts"], budget.files)
        self.assertEqual(capsule["scope_ordinal_1based"], 2)
        self.assertEqual(capsule["current_scope_rows_observed"], "UNKNOWN_INTRA_SCOPE")
        self.assertNotIn("secret", json.dumps(capsule))
        os_error = OSError(errno.EIO, "sensitive/path/query-data")
        os_capsule = AUDIT._bounded_failure_progress(os_error, "roster", "8k/train", "pack_records.jsonl", budget)
        encoded = json.dumps(os_capsule)
        self.assertEqual(os_capsule["errno"], errno.EIO)
        self.assertNotIn("sensitive/path/query-data", encoded)
        unicode_key = "用户提示里的敏感文本"
        unicode_capsule = AUDIT._bounded_failure_progress(
            KeyError(unicode_key), "roster", "8k/train", "pack_records.jsonl", budget)
        self.assertIsNone(unicode_capsule["error_key"])
        self.assertEqual(unicode_capsule["safe_message"], "missing key")
        self.assertNotIn(unicode_key, json.dumps(unicode_capsule, ensure_ascii=False))

    def test_failure_progress_writer_publishes_write_once_small_capsule(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payload = AUDIT._bounded_failure_progress(
                AUDIT.AuditFailure("E_FIXTURE"), "packed_arrays", "8k/train", "tokens", AUDIT.ReadBudget(4))
            def replace_publisher(partial, destination):
                os.replace(partial, destination)
                return "fixture-replace"
            result = AUDIT._write_failure_progress_once(root, payload, replace_publisher, 0)
            final = root / "pack_audit_failure_progress.json"
            self.assertEqual(result["path"], str(final))
            self.assertTrue(final.is_file())
            before = final.read_bytes()
            with self.assertRaisesRegex(AUDIT.AuditFailure, "E_FAILURE_PROGRESS_EXISTS"):
                AUDIT._write_failure_progress_once(root, payload, replace_publisher, len(before))
            self.assertEqual(final.read_bytes(), before)

    def test_complete_array_stream_rejects_wrong_binary_sha(self):
        width, tokens, targets, boundaries, offsets, manifest = _fixture_pack()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            token_raw = struct.pack("<" + "I" * len(tokens), *tokens)
            target_raw = struct.pack("<" + "i" * len(targets), *targets)
            boundary_raw = struct.pack("<" + "I" * len(boundaries), *boundaries)
            offset_raw = struct.pack("<" + "Q" * len(offsets), *offsets)
            entries = {}
            for kind, name, raw in (
                ("tokens", "tokens.u32", token_raw), ("targets", "targets.i32", target_raw),
                ("boundaries", "boundaries.u32", boundary_raw), ("offsets", "offsets.u64", offset_raw)):
                (root / name).write_bytes(raw)
                entries[kind] = _entry(name, raw)
            entries["tokens"]["sha256"] = "f" * 64
            manifest["files"] = entries
            with self.assertRaisesRegex(AUDIT.AuditFailure, "E_TOKENS_SHA"):
                AUDIT._audit_arrays("8k/train", root, manifest, AUDIT.ReadBudget(1 << 20))

    def test_real_and_padding_packs_account_in_chunks(self):
        width, tokens, targets, boundaries, offsets, manifest = _fixture_pack()
        counts = Counter()
        result = AUDIT._validate_token_chunk(
            AUDIT.np.asarray(tokens, dtype="<u4").reshape(2, width),
            AUDIT.np.asarray(targets, dtype="<i4").reshape(2, width),
            manifest, AUDIT.np.asarray(boundaries, dtype="<u4"),
            AUDIT.np.asarray(offsets, dtype="<u8"), 0, counts)
        self.assertEqual(result, 1)
        self.assertEqual(counts["records"], 1)
        self.assertEqual(counts["real_packs"], 1)
        self.assertEqual(counts["padding_packs"], 1)
        self.assertEqual(counts["assistant_targets"], 1)

    def _one_pack(self):
        width, tokens, targets, boundaries, offsets, manifest = _fixture_pack()
        return (width, AUDIT.np.asarray(tokens[:width], dtype="<u4").reshape(1, width),
                AUDIT.np.asarray(targets[:width], dtype="<i4").reshape(1, width),
                AUDIT.np.asarray(boundaries[:3], dtype="<u4"),
                AUDIT.np.asarray(offsets[:2], dtype="<u8"), manifest)

    def test_target_mismatch_rejected(self):
        width, tokens, targets, bounds, offsets, manifest = self._one_pack()
        targets[0, 1] = 1
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_TARGET_TOKEN_MISMATCH"):
            AUDIT._validate_token_chunk(tokens, targets, manifest, bounds, offsets, 0, Counter())

    def test_invalid_negative_target_rejected(self):
        width, tokens, targets, bounds, offsets, manifest = self._one_pack()
        targets[0, 1] = -101
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_TARGET_SENTINEL"):
            AUDIT._validate_token_chunk(tokens, targets, manifest, bounds, offsets, 0, Counter())

    def test_token_outside_vocab_rejected(self):
        width, tokens, targets, bounds, offsets, manifest = self._one_pack()
        tokens[0, 0] = 2
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_TOKEN_VOCAB"):
            AUDIT._validate_token_chunk(tokens, targets, manifest, bounds, offsets, 0, Counter())

    def test_terminal_eos_mismatch_rejected(self):
        width, tokens, targets, bounds, offsets, manifest = self._one_pack()
        tokens[0, 1] = 1
        targets[0, 1] = 1
        manifest["max_token_id"] = 1
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_REAL_PACK_TERMINAL_EOS"):
            AUDIT._validate_token_chunk(tokens, targets, manifest, bounds, offsets, 0, Counter())

    def test_non_eos_trailing_padding_rejected(self):
        width, tokens, targets, bounds, offsets, manifest = self._one_pack()
        tokens[0, 4] = 1
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_REAL_PACK_PADDING"):
            AUDIT._validate_token_chunk(tokens, targets, manifest, bounds, offsets, 0, Counter())

    def test_bad_segment_boundary_rejected(self):
        width, tokens, targets, bounds, offsets, manifest = self._one_pack()
        bounds[1] = 1
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_CROSS_SEGMENT_TARGET"):
            AUDIT._validate_token_chunk(tokens, targets, manifest, bounds, offsets, 0, Counter())

    def test_bad_roster_order_and_padding_membership_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pack": 1, "sample_ids": ["a" * 64], "padding_only": False},
                {"pack": 1, "sample_ids": [], "padding_only": True},
            ]
            path = root / "pack_records.jsonl"
            raw = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
            path.write_bytes(raw)
            manifest = {"audit_files": {"pack_records.jsonl": _aux_entry(raw)},
                        "counts": {"real_packs": 1, "records": 1}, "num_packs": 2}
            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE ids(scope INTEGER,id BLOB,PRIMARY KEY(scope,id)) WITHOUT ROWID")
            with self.assertRaisesRegex(AUDIT.AuditFailure, "E_ROSTER_PACK_ORDER"):
                AUDIT._audit_roster(0, "8k/train", root, manifest, AUDIT.ReadBudget(1024), db)
            db.close()

    def test_duplicate_sample_id_within_scope_rejected_without_old_db(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old_db_sentinel = root / "sample_ids.sqlite"
            old_db_sentinel.write_bytes(b"must-not-be-opened-or-mutated")
            old_db_before = old_db_sentinel.read_bytes()
            ident = "b" * 64
            rows = [
                {"pack": 0, "sample_ids": [ident], "padding_only": False},
                {"pack": 1, "sample_ids": [ident], "padding_only": False},
            ]
            raw = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
            (root / "pack_records.jsonl").write_bytes(raw)
            manifest = {"audit_files": {"pack_records.jsonl": _aux_entry(raw)},
                        "counts": {"real_packs": 2, "records": 2}, "num_packs": 2}
            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE ids(scope INTEGER,id BLOB,PRIMARY KEY(scope,id)) WITHOUT ROWID")
            with self.assertRaisesRegex(AUDIT.AuditFailure, "E_DUPLICATE_ID_WITHIN_SCOPE"):
                AUDIT._audit_roster(0, "8k/train", root, manifest, AUDIT.ReadBudget(1024), db)
            db.close()
            self.assertEqual(old_db_sentinel.read_bytes(), old_db_before)

    def test_padding_only_pack_cannot_carry_sample_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pack": 0, "sample_ids": ["c" * 64], "padding_only": False},
                {"pack": 1, "sample_ids": ["d" * 64], "padding_only": True},
            ]
            raw = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
            (root / "pack_records.jsonl").write_bytes(raw)
            manifest = {"audit_files": {"pack_records.jsonl": _aux_entry(raw)},
                        "counts": {"real_packs": 1, "records": 1}, "num_packs": 2}
            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE ids(scope INTEGER,id BLOB,PRIMARY KEY(scope,id)) WITHOUT ROWID")
            with self.assertRaisesRegex(AUDIT.AuditFailure, "E_ROSTER_PADDING_MEMBERSHIP"):
                AUDIT._audit_roster(0, "8k/train", root, manifest, AUDIT.ReadBudget(1024), db)
            db.close()

    def test_rights_inventory_is_counted_by_scope_and_not_issued(self):
        row = {"license_annotation": "recorded", "rows_in_selected_scope": 2,
               "scope": "8k/train", "source": "fixture", "source_asset_sha256": "a" * 64,
               "source_id": "fixture-id", "source_revision": "r1", "training_use": "sft"}
        raw = json.dumps(row).encode() + b"\n"
        result = AUDIT._strict_jsonl_aggregate(raw, 1, {"8k/train": 2})
        self.assertEqual(result["sum_rows"], 2)
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_RIGHTS_SCOPE_TOTALS"):
            AUDIT._strict_jsonl_aggregate(raw, 1, {"8k/train": 1})

    def test_mix_arithmetic_and_final_partial(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"window": 0, "assistant_targets": 4, "source_targets": {"a": 4}, "partial": False},
                {"window": 1, "assistant_targets": 1, "source_targets": {"a": 1}, "partial": True},
            ]
            raw = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
            (root / "assistant_target_mix_windows.jsonl").write_bytes(raw)
            manifest = {"audit_files": {"assistant_target_mix_windows.jsonl":
                            _aux_entry(raw)},
                        "source_mix_window_assistant_targets": 4, "source_mix_windows": 2,
                        "source_assistant_targets": {"a": 5}, "source_serialized_tokens": {"a": 7}}
            result = AUDIT._audit_mixture("8k/train", root, manifest,
                AUDIT.ReadBudget(1024), {"assistant_targets": 5, "real_tokens": 7})
            self.assertEqual(result["window_count"], 2)
            rows[1]["partial"] = False
            bad = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
            (root / "assistant_target_mix_windows.jsonl").write_bytes(bad)
            manifest["audit_files"]["assistant_target_mix_windows.jsonl"] = _entry(
                "assistant_target_mix_windows.jsonl", bad)
            with self.assertRaisesRegex(AUDIT.AuditFailure, "E_MIX_PARTIAL_FLAG"):
                AUDIT._audit_mixture("8k/train", root, manifest,
                    AUDIT.ReadBudget(1024), {"assistant_targets": 5, "real_tokens": 7})

    def test_prior_gate_and_inventory_bindings_are_strict(self):
        manifest = {"files": {k: {"path": k + ".bin", "bytes": 4, "sha256": "a" * 64}
                               for k in ("tokens", "targets", "offsets", "boundaries")},
                    "audit_files": {"pack_records.jsonl": {"path": "pack_records.jsonl", "bytes": 0, "sha256": "b" * 64},
                                    "overlength.jsonl": {"path": "overlength.jsonl", "bytes": 0, "sha256": "c" * 64},
                                    "assistant_target_mix_windows.jsonl": {"path": "assistant_target_mix_windows.jsonl", "bytes": 0, "sha256": "d" * 64},
                                    "sample_ids.sqlite": {"path": "sample_ids.sqlite", "bytes": 12, "sha256": "e" * 64}},
                    "counts": {"records": 0}, "num_packs": 0, "seq_len": 8192,
                    "stored_width": 8193, "max_token_id": 10, "padding_id": 0}
        inv = {"scope": "8k/train", "binary_files": [
                    {"kind": k, "path": "/p/" + k + ".bin", "bytes": 4,
                     "sha256": "a" * 64, "read_passes": 1}
                    for k in ("tokens", "targets", "offsets", "boundaries")],
               "audit_files": [
                    {"kind": "pack_records.jsonl", "path": "/p/pack_records.jsonl", "bytes": 0, "sha256": "b" * 64},
                    {"kind": "overlength.jsonl", "path": "/p/overlength.jsonl", "bytes": 0, "sha256": "c" * 64},
                    {"kind": "assistant_target_mix_windows.jsonl", "path": "/p/assistant_target_mix_windows.jsonl", "bytes": 0, "sha256": "d" * 64}],
               "excluded_existing_sample_ids_sqlite": {"bytes": 12, "sha256": "e" * 64},
               "scope_counts": {"records": 0}, "num_packs": 0, "seq_len": 8192,
               "stored_width": 8193, "max_token_id": 10, "padding_id": 0}
        AUDIT._bind_manifest_inventory(manifest, inv)
        inv["excluded_existing_sample_ids_sqlite"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_OLD_SQLITE_EXCLUSION_BINDING"):
            AUDIT._bind_manifest_inventory(manifest, inv)

    def test_manifest_aux_paths_are_optional_but_must_match_canonical_basename(self):
        manifest = {"audit_files": {
            "pack_records.jsonl": _aux_entry(b""),
            "overlength.jsonl": _aux_entry(b""),
            "assistant_target_mix_windows.jsonl": _aux_entry(b""),
            "sample_ids.sqlite": _aux_entry(b""),
        }}
        normalized = AUDIT._normalize_aux_entries(manifest)
        self.assertEqual(normalized["audit_files"]["pack_records.jsonl"]["path"], "pack_records.jsonl")
        self.assertNotIn("path", manifest["audit_files"]["pack_records.jsonl"])
        wrong = {"audit_files": {key: dict(value) for key, value in manifest["audit_files"].items()}}
        wrong["audit_files"]["pack_records.jsonl"]["path"] = "../pack_records.jsonl"
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_AUDIT_PATH_NOT_CANONICAL"):
            AUDIT._normalize_aux_entries(wrong)

    def test_execute_flag_and_release_false_are_mandatory(self):
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_EXECUTION_NOT_AUTHORIZED"):
            AUDIT.run({"execution_authorized": False}, execute=False)
        with self.assertRaisesRegex(AUDIT.AuditFailure, "E_RELEASE_MUST_REMAIN_CLOSED"):
            AUDIT.run({"execution_authorized": True, "release_authorized": True}, execute=True)

    def test_run_full_six_scope_fixture_publishes_index_and_review_only_receipt(self):
        base = Path(__file__).resolve().parents[1]
        helper = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/sft/src/yuformer_sft/publication.py")
        helper_raw = helper.read_bytes()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "v5-tiny-six-scope"
            root.mkdir()
            scopes = ("8k/train", "8k/validation", "8k/test",
                      "32k/train", "32k/validation", "32k/test")
            inventory_rows = []
            manifests = []
            rights_rows = []
            expected_input_bytes = 0
            empty_sha = hashlib.sha256(b"").hexdigest()
            for scope in scopes:
                stage, split = scope.split("/")
                directory = root / (stage + "_" + split)
                directory.mkdir()
                width = 8193
                tokens = [1, 0, 1, 0] + [0] * (width - 4) + [1, 0] + [0] * (width - 2) + [0] * width
                targets = [-100, 0, -100, 0] + [-100] * (width - 4) + [-100, 0] + [-100] * (width - 2) + [-100] * width
                array_bytes = {
                    "tokens": struct.pack("<" + "I" * len(tokens), *tokens),
                    "targets": struct.pack("<" + "i" * len(targets), *targets),
                    "boundaries": struct.pack("<IIIIIIIII", 0, 2, 4, width, 0, 2, width, 0, width),
                    "offsets": struct.pack("<QQQQ", 0, 4, 7, 9),
                }
                array_names = {"tokens": "tokens.u32", "targets": "targets.i32",
                               "boundaries": "boundaries.u32", "offsets": "offsets.u64"}
                file_entries, inventory_arrays = {}, []
                for kind, raw in array_bytes.items():
                    name = array_names[kind]
                    (directory / name).write_bytes(raw)
                    entry = _entry(name, raw)
                    file_entries[kind] = entry
                    inventory_arrays.append({"kind": kind, "path": str(directory / name),
                        "bytes": len(raw), "sha256": entry["sha256"], "read_passes": 1})
                    expected_input_bytes += len(raw)
                ids = [hashlib.sha256((scope + ":" + str(i)).encode()).hexdigest() for i in range(3)]
                roster_rows = [
                    {"pack": 0, "sample_ids": ids[:2], "padding_only": False},
                    {"pack": 1, "sample_ids": ids[2:], "padding_only": False},
                    {"pack": 2, "sample_ids": [], "padding_only": True},
                ]
                roster_raw = b"".join(json.dumps(row, sort_keys=True).encode() + b"\n" for row in roster_rows)
                mix_rows = [
                    {"window": 0, "assistant_targets": 2, "source_targets": {"fixture": 2}, "partial": False},
                    {"window": 1, "assistant_targets": 1, "source_targets": {"fixture": 1}, "partial": True},
                ]
                mix_raw = b"".join(json.dumps(row, sort_keys=True).encode() + b"\n" for row in mix_rows)
                aux_raw = {"pack_records.jsonl": roster_raw,
                           "overlength.jsonl": b"",
                           "assistant_target_mix_windows.jsonl": mix_raw}
                audit_entries, inventory_aux = {}, []
                for name, raw in aux_raw.items():
                    (directory / name).write_bytes(raw)
                    entry = _entry(name, raw)
                    audit_entries[name] = _aux_entry(raw)
                    inventory_aux.append({"kind": name, "path": str(directory / name),
                        "bytes": len(raw), "sha256": entry["sha256"], "read_passes": 1 if raw else 0})
                    expected_input_bytes += len(raw)
                audit_entries["sample_ids.sqlite"] = {"bytes": 0, "sha256": empty_sha}
                manifest = {"schema_version": "yuformer-sft-packs-v1",
                    "status": "PACKED_CANDIDATE_NOT_TRAINING_RELEASE",
                    "shift": "reader_once_S_plus_1", "split": split,
                    "seq_len": 8192, "stored_width": width, "num_packs": 3,
                    "tokenizer_sha256": "a" * 64, "max_token_id": 1, "padding_id": 0,
                    "source_mix_window_assistant_targets": 2, "source_mix_windows": 2,
                    "source_serialized_tokens": {"fixture": 6},
                    "source_assistant_targets": {"fixture": 3},
                    "counts": {"records": 3, "real_packs": 2, "padding_packs": 1,
                               "real_tokens": 6, "assistant_targets": 3, "overlength_records": 0},
                    "files": file_entries, "audit_files": audit_entries}
                manifest_raw = json.dumps(manifest, sort_keys=True).encode()
                manifest_path = directory / "manifest.json"
                manifest_path.write_bytes(manifest_raw)
                expected_input_bytes += len(manifest_raw)
                manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
                pack_sha = audit_entries["pack_records.jsonl"]["sha256"]
                inventory_rows.append({"scope": scope,
                    "manifest": {"path": str(manifest_path), "bytes": len(manifest_raw),
                                 "sha256": manifest_sha},
                    "binary_files": inventory_arrays, "audit_files": inventory_aux,
                    "excluded_existing_sample_ids_sqlite": {"bytes": 0, "sha256": empty_sha},
                    "scope_counts": manifest["counts"], "num_packs": 3, "seq_len": 8192,
                    "stored_width": width, "max_token_id": 1, "padding_id": 0})
                manifests.append((scope, manifest, manifest_sha, pack_sha, directory, manifest_path))
                rights_rows.append({"license_annotation": "synthetic", "rows_in_selected_scope": 3,
                    "scope": scope, "source": "fixture", "source_asset_sha256": "b" * 64,
                    "source_id": "fixture", "source_revision": "r1", "training_use": "sft"})
            rights_path = root / "source_use_rights_inventory.jsonl"
            rights_raw = b"".join(json.dumps(row, sort_keys=True).encode() + b"\n" for row in rights_rows)
            rights_path.write_bytes(rights_raw)
            expected_input_bytes += len(rights_raw)
            rights_sha = hashlib.sha256(rights_raw).hexdigest()
            prior = {"status": "DRAFT_REVIEW_ONLY_NOT_RELEASE", "release_authorized": False,
                "source_status_sha256": "c" * 64,
                "gates": {k: "OPEN_NOT_ISSUED" for k in (
                    "history_supervision", "quarantine", "review", "split_contamination", "teacher", "use_rights")},
                "private_source_use_rights_inventory": {"sha256": rights_sha},
                "scopes": [{"scope": {"stage": s.split("/")[0], "split": s.split("/")[1]},
                    "actual_manifest_sha256": ms, "expected_manifest_sha256": ms,
                    "pack_records_sha256": ps, "record_count": 3,
                    "assistant_target_tokens_match_manifest": True,
                    "serialized_tokens_match_manifest": True,
                    "manifest_source_asset_binding": False,
                    "manifest_training_use_binding": False}
                    for s, _m, ms, ps, _d, _mp in manifests]}
            prior_path = root / "prior_audit.json"
            prior_raw = json.dumps(prior, sort_keys=True).encode()
            prior_path.write_bytes(prior_raw)
            expected_input_bytes += len(prior_raw)
            inventory_path = root / "pack_input_inventory.json"
            inventory_raw = json.dumps(inventory_rows, sort_keys=True).encode()
            inventory_path.write_bytes(inventory_raw)
            expected_input_bytes += len(inventory_raw)
            worker_raw = base.joinpath("audit_packed_arrays_stream.py").read_bytes()
            test_raw = Path(__file__).read_bytes()
            plan = {"schema_version": 1, "candidate_root": str(root),
                "output_dir": str(root / "actual-a1" / "worker-output"),
                "input_inventory_path": str(inventory_path), "input_inventory_bytes": len(inventory_raw),
                "input_inventory_sha256": hashlib.sha256(inventory_raw).hexdigest(),
                "prior_audit_path": str(prior_path), "prior_audit_bytes": len(prior_raw),
                "prior_audit_sha256": hashlib.sha256(prior_raw).hexdigest(),
                "rights_inventory_path": str(rights_path), "rights_inventory_bytes": len(rights_raw),
                "rights_inventory_sha256": rights_sha, "rights_inventory_rows": 6,
                "curation_status_sha256": "c" * 64,
                "publication_helper_path": str(helper), "publication_helper_bytes": len(helper_raw),
                "publication_helper_sha256": hashlib.sha256(helper_raw).hexdigest(),
                "worker_source_path": str(base / "audit_packed_arrays_stream.py"),
                "worker_source_bytes": len(worker_raw), "worker_source_sha256": hashlib.sha256(worker_raw).hexdigest(),
                "test_source_path": str(Path(__file__)), "test_source_bytes": len(test_raw),
                "test_source_sha256": hashlib.sha256(test_raw).hexdigest(),
                "scopes": [{"scope": scope, "directory": str(directory),
                    "manifest_path": str(manifest_path), "manifest_bytes": len(manifest_path.read_bytes()),
                    "manifest_sha256": manifest_sha, "split": scope.split("/")[1],
                    "tokenizer_sha256": manifest["tokenizer_sha256"], "record_count": 3}
                    for scope, manifest, manifest_sha, _ps, directory, manifest_path in manifests],
                "expected_records": 18, "expected_packs": 18,
                "expected_input_bytes_excluding_old_sqlite": expected_input_bytes,
                "max_total_input_bytes": expected_input_bytes + 1, "max_id_index_bytes": 512 << 20,
                "max_total_output_bytes": 2 << 30, "old_sqlite_content_reads": 0,
                "gpu_allowed": False, "release_authorized": False, "execution_authorized": True}
            plan_path = root / "tiny_plan.json"
            plan_path.write_text(json.dumps(plan, sort_keys=True))
            result = AUDIT.run(AUDIT.load_plan(plan_path), execute=True)
            self.assertEqual(result["status"], "PASS_FULL_PACK_ACCOUNTING_NOT_TRAINING_RELEASE")
            self.assertIs(result["release"], False)
            self.assertEqual(result["scope_count"], 6)
            receipt_path = Path(result["receipt"]["path"])
            receipt = json.loads(receipt_path.read_text())
            self.assertEqual(len(receipt["scopes"]), 6)
            self.assertEqual(receipt["totals"]["records"], 18)
            self.assertEqual(receipt["totals"]["padding_packs"], 6)
            self.assertEqual(receipt["totals"]["real_packs"], 12)
            self.assertEqual(receipt["formal_training_release"], False)
            self.assertTrue((receipt_path.parent / "sample_ids.audit.sqlite").is_file())


if __name__ == "__main__":
    unittest.main()

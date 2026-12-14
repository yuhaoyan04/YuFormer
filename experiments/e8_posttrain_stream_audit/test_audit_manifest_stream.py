"""Synthetic unittest draft; every audit invocation uses the real CLI subprocess."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("audit_manifest_stream.py")
SCHEMA_PATH = "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/sft/schemas/posttrain_curated.schema.json"
SCHEMA_BYTES = 5139
SCHEMA_SHA256 = "eee8125e790d9109587c3f601d8dc2e5a36877aa7ed9af720941f28ca8a84cc2"


def _sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def record(key, split, use, answer="4", prompt="What is 2+2?"):
    sft = use.startswith("sft")
    return {
        "schema_version": "yuformer-posttrain-v2",
        "sample_id": _sha(key), "source": "approved-source",
        "source_revision": "a" * 40, "license": "MIT", "split": split,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer, "reasoning_content": ""},
        ],
        "metadata": {
            "source_id": "src_math" if sft else "src_rl",
            "source_file": "synthetic.jsonl", "source_row": 0,
            "source_asset_sha256": _sha("asset"),
            "upstream_split": "train", "prompt_group_id": _sha("prompt"),
            "task": "math", "language": "en_or_other", "use": use,
            "upstream_metadata": {}, "token_count": 24, "assistant_target_tokens": 2,
            "quality": {"decision": "candidate", "reasons": [],
                        "answer_verification": "FINAL_INTEGER_MATCH_ONLY",
                        "classification": "SOURCE_OR_RULE_NOT_LEARNED_CLASSIFIER"},
            "curation": {"version": "final-candidate-v1",
                          "source_record_sha256": _sha("source-row"),
                          "canonical_question_sha256": _sha("canonical-question"),
                          "reservation": {}, "license_cohort": "synthetic",
                          "selection_priority_kind": "SOURCE_AND_RULE_NOT_LEARNED_JUDGE",
                          "shuffle_key": _sha("shuffle")},
            "reward_contract": {"calibration": {"status": "PASS_GOLD_AND_THREE_NEGATIVE_CONTROLS"}},
        },
    }


class StreamAuditCliDraftTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._counter = 0

    def tearDown(self):
        self.tmp.cleanup()

    def _jsonl(self, rows, *, terminate=True, name="input.jsonl"):
        path = self.root / name
        payload = b"".join(json.dumps(row, separators=(",", ":")).encode() + b"\n" for row in rows)
        if not terminate and payload:
            payload = payload[:-1]
        path.write_bytes(payload)
        return path, payload

    def _manifest(self, path, payload=None, *, max_input=None, max_read=2 << 20,
                  max_rows=None, max_line=8 << 20, max_db=16 << 20,
                  output_path=None, scratch_dir=None, scratch_path=None,
                  schema_path=SCHEMA_PATH, max_sources=128, max_cohorts=512,
                  max_output=512 << 10, grant_sha256=None, grant_bytes=None,
                  grant_rows=None, drop_input_cache=False):
        self._counter += 1
        suffix = str(self._counter)
        if payload is not None:
            extent = len(payload)
            digest = hashlib.sha256(payload).hexdigest()
            row_count = len(payload.splitlines())
        else:
            extent = path.stat().st_size if grant_bytes is None else grant_bytes
            digest = grant_sha256
            row_count = grant_rows
        extent = extent if grant_bytes is None else grant_bytes
        digest = digest if grant_sha256 is None else grant_sha256
        row_count = row_count if grant_rows is None else grant_rows
        if digest is None or row_count is None:
            raise ValueError("large-input grants require exact digest and row count")
        output_path = output_path or str(self.root / ("aggregate-" + suffix + ".json"))
        scratch_dir = scratch_dir or str(self.root / ("scratch-" + suffix))
        scratch_path = scratch_path or str(Path(scratch_dir) / "audit.sqlite")
        raw = {
            "schema_version": "yuformer-stream-audit-manifest-v5",
            "disposable_db_no_resume": True,
            "no_transactions_durability_required": True,
            "schema": {"path": schema_path, "sha256": SCHEMA_SHA256, "bytes": SCHEMA_BYTES},
            "output_path": output_path, "max_output_bytes": max_output,
            "scratch_dir_path": scratch_dir, "scratch_db_path": scratch_path,
            "max_scratch_db_bytes": max_db, "max_sources": max_sources,
            "max_cohorts": max_cohorts,
            "max_input_bytes": extent if max_input is None else max_input,
            "max_total_read_bytes": max_read,
            "max_total_rows": row_count if max_rows is None else max_rows,
            "max_line_bytes": max_line,
            "files": [{"path": str(path), "sha256": digest,
                       "bytes": extent, "rows": row_count}],
        }
        if drop_input_cache:
            raw["drop_input_cache_after_audit"] = True
        manifest_path = self.root / ("manifest-" + suffix + ".json")
        encoded = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        manifest_path.write_bytes(encoded)
        return manifest_path, hashlib.sha256(encoded).hexdigest(), raw

    def _invoke(self, manifest, digest, raw, timeout=60):
        before = _parent_heap_limit()
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--manifest", str(manifest),
             "--manifest-sha256", digest, "--out", raw["output_path"],
             "--scratch", raw["scratch_db_path"]],
            capture_output=True, text=True, timeout=timeout, check=False)
        after = _parent_heap_limit()
        self.assertEqual(before, after, "child CLI must not change the parent's SQLite heap limit")
        return completed

    def test_successful_cli_uses_schema_memory_policy_and_cleans_owned_scratch(self):
        path, payload = self._jsonl([record("a", "train", "sft_math")])
        manifest, digest, raw = self._manifest(path, payload)
        result = self._invoke(manifest, digest, raw)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(Path(raw["output_path"]).read_text())
        self.assertEqual(summary["status"], "COMPLETED_MECHANICAL_AGGREGATE_TEMP_MEMORY_POLICY_VERIFIED_NOT_DATA_RELEASE")
        policy = summary["sqlite_runtime_policy"]
        self.assertEqual(policy["python_version"], "3.10.12")
        self.assertEqual(policy["sqlite_version"], "3.37.2")
        self.assertEqual(policy["sqlite_compile_temp_store"], "TEMP_STORE=1")
        self.assertEqual(policy["temp_store_effective"], 2)
        self.assertEqual(policy["journal_mode"], "off")
        self.assertEqual(policy["threads"], 0)
        self.assertEqual(policy["connection_setlimit_available"], False)
        self.assertEqual(policy["transaction_policy"], "AUTOCOMMIT_DISPOSABLE_SCRATCH_NO_RESUME")
        self.assertGreater(policy["summary_query_plans_checked"], 10)
        self.assertEqual(summary["input_cache_advice"]["requested"], False)
        self.assertEqual(summary["quality_counts"]["curated_schema_invalid"], 0)
        self.assertFalse(Path(raw["scratch_dir_path"]).exists())
        self.assertNotIn("PASS", summary["status"])

    def test_same_and_different_id_content_and_leakage_counts(self):
        same = record("y", "train", "sft_math")
        rows = [same, dict(same), record("x", "train", "sft_math"),
                record("x", "validation", "sft_math", answer="5"),
                record("rl", "train", "rl_math")]
        path, payload = self._jsonl(rows)
        manifest, digest, raw = self._manifest(path, payload)
        result = self._invoke(manifest, digest, raw)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(Path(raw["output_path"]).read_text())
        dup = summary["duplicate_and_isolation_counts"]
        self.assertEqual(dup["repeated_sample_id_groups_same_content"], 1)
        self.assertEqual(dup["repeated_sample_id_groups_different_content"], 1)
        self.assertEqual(dup["sample_id_groups_crossing_splits"], 1)
        self.assertEqual(dup["canonical_prompt_groups_crossing_train_and_heldout"], 1)
        self.assertEqual(dup["canonical_prompt_groups_crossing_sft_and_rl_train"], 1)

    def test_cap_preflight_precedes_data_read_and_no_report_is_written(self):
        path, payload = self._jsonl([record("a", "train", "sft_math")])
        manifest, digest, raw = self._manifest(path, payload, max_input=len(payload) - 1)
        result = self._invoke(manifest, digest, raw)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(Path(raw["output_path"]).exists())
        self.assertFalse(Path(raw["scratch_dir_path"]).exists())
        self.assertNotIn("input.jsonl", result.stderr)

    def test_symlink_input_is_rejected_by_cli(self):
        target, payload = self._jsonl([record("a", "train", "sft_math")])
        link = self.root / "link.jsonl"
        link.symlink_to(target)
        manifest, digest, raw = self._manifest(link, payload)
        result = self._invoke(manifest, digest, raw)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(Path(raw["output_path"]).exists())

    def test_fixed_descriptor_identity_rejects_size_change_and_stat_changes(self):
        target, payload = self._jsonl([record("race", "train", "sft_math")], name="race.jsonl")
        code = r'''import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("audit_identity_child", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
path = sys.argv[2]
fd, parent_fd, name, admitted = module._open_regular(path, 1 << 20)
try:
    before = os.stat(path, follow_symlinks=False)
    with open(path, "ab") as stream:
        stream.write(b"x")
    after = os.stat(path, follow_symlinks=False)
    assert after.st_size == before.st_size + 1
    assert module._identity(after) != module._identity(before)
    try:
        module._stable(fd, parent_fd, name, admitted)
    except module.AuditError:
        print("size-change-stat-change-rejected")
    else:
        raise AssertionError("identity fence accepted size-changing mutation")
finally:
    os.close(fd)
    os.close(parent_fd)
'''
        result = subprocess.run([sys.executable, "-c", code, str(SCRIPT), str(target)],
                                capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "size-change-stat-change-rejected")

    def test_real_cli_second_pass_digest_rejects_same_size_mutation(self):
        target, payload = self._jsonl([record("race-digest", "train", "sft_math")], name="race-digest.jsonl")
        manifest, digest, raw = self._manifest(target, payload)
        code = r'''import importlib.util, sys
spec = importlib.util.spec_from_file_location("audit_race_child", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
input_path = sys.argv[2]
def mutate_real_file_after_first_hash():
    before = __import__("os").stat(input_path).st_size
    with open(input_path, "r+b") as stream:
        data = stream.read()
        changed = data.replace(b'"content":"4"', b'"content":"5"', 1)
        assert changed != data and len(changed) == len(data)
        stream.seek(0)
        stream.write(changed)
        stream.flush()
        stream.truncate()
    assert __import__("os").stat(input_path).st_size == before
module._after_hash = mutate_real_file_after_first_hash
raise SystemExit(module.main(["--manifest", sys.argv[3], "--manifest-sha256", sys.argv[4],
                              "--out", sys.argv[5], "--scratch", sys.argv[6]]))
'''
        before = _parent_heap_limit()
        result = subprocess.run([sys.executable, "-c", code, str(SCRIPT), str(target),
                                 str(manifest), digest, raw["output_path"], raw["scratch_db_path"]],
                                capture_output=True, text=True, timeout=60, check=False)
        after = _parent_heap_limit()
        self.assertEqual(before, after)
        self.assertEqual(result.returncode, 2)
        error = json.loads(result.stderr)
        self.assertEqual(error["error"], "input_second_pass_digest_mismatch")
        self.assertFalse(Path(raw["output_path"]).exists())
        self.assertEqual(target.stat().st_size, len(payload))

    def test_deleted_open_temp_file_hits_child_fsize_midwrite(self):
        code = r'''import os, resource, signal, sys, tempfile
limit = 64
resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
fd, path = tempfile.mkstemp()
os.unlink(path)
try:
    try:
        while True:
            os.write(fd, b"0123456789abcdef")
    except OSError as exc:
        assert exc.errno == __import__("errno").EFBIG
        assert os.fstat(fd).st_size == limit
        print("deleted-open-per-file-fsize-bound")
finally:
    os.close(fd)
'''
        result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                                text=True, timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "deleted-open-per-file-fsize-bound")

    def test_scratch_budget_overflow_fails_without_report_and_cleans_scratch(self):
        path, payload = self._jsonl([record("a", "train", "sft_math")])
        manifest, digest, raw = self._manifest(path, payload, max_db=4096)
        result = self._invoke(manifest, digest, raw)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(Path(raw["output_path"]).exists())
        self.assertFalse(Path(raw["scratch_dir_path"]).exists())

    def test_scratch_directory_must_be_new_and_database_its_child(self):
        path, payload = self._jsonl([record("a", "train", "sft_math")])
        existing = self.root / "already-exists"
        existing.mkdir()
        manifest, digest, raw = self._manifest(path, payload, scratch_dir=str(existing))
        result = self._invoke(manifest, digest, raw)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(Path(raw["output_path"]).exists())
        self.assertTrue(existing.is_dir())

        manifest, digest, raw = self._manifest(path, payload,
                                                scratch_path=str(self.root / "outside.sqlite"))
        result = self._invoke(manifest, digest, raw)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(Path(raw["output_path"]).exists())

    def test_schema_failures_json_errors_and_truncation_have_no_report(self):
        malformed = [
            (b'{"sample_id":"x"}', 1),
            (b'{"sample_id":"x","sample_id":"y"}\n', 1),
            (b'{"sample_id":"x","n":NaN}\n', 1),
        ]
        for idx, (payload, rows) in enumerate(malformed):
            with self.subTest(idx=idx):
                path = self.root / ("invalid-%d.jsonl" % idx)
                path.write_bytes(payload)
                manifest, digest, raw = self._manifest(path, payload, max_rows=rows)
                result = self._invoke(manifest, digest, raw)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(Path(raw["output_path"]).exists())

        bad_schema_row = record("bad-schema", "train", "sft_math")
        bad_schema_row["metadata"]["language"] = "not-an-enum-value"
        path, payload = self._jsonl([bad_schema_row], name="schema-invalid.jsonl")
        manifest, digest, raw = self._manifest(path, payload)
        result = self._invoke(manifest, digest, raw)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(Path(raw["output_path"]).read_text())
        self.assertEqual(summary["quality_counts"]["curated_schema_invalid"], 1)

    def test_report_has_aggregate_only_and_reported_lengths_are_not_retokenized(self):
        path, payload = self._jsonl([record("private-sample-id", "train", "sft_math")])
        manifest, digest, raw = self._manifest(path, payload)
        result = self._invoke(manifest, digest, raw)
        self.assertEqual(result.returncode, 0, result.stderr)
        encoded = Path(raw["output_path"]).read_text()
        self.assertNotIn(_sha("private-sample-id"), encoded)
        self.assertNotIn("What is 2+2?", encoded)
        self.assertNotIn("src_math", encoded)
        self.assertNotIn(str(path), encoded)
        summary = json.loads(encoded)
        self.assertEqual(summary["length_semantics"], "reported_metadata_only_no_retokenization")
        self.assertNotIn("PASS", summary["status"])



    def test_compile_temp_store_zero_unknown_and_effective_file_policy_are_rejected(self):
        code = r'''import importlib.util, sys
spec = importlib.util.spec_from_file_location("audit_policy_child", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
for options, effective in [(["TEMP_STORE=0"], 2), ([], 2), (["TEMP_STORE=x"], 2),
                           (["TEMP_STORE=1"], 1)]:
    try:
        module._temp_store_compile_mode(options, effective)
    except module.AuditError:
        pass
    else:
        raise AssertionError((options, effective))
for mode in (1, 2, 3):
    assert module._temp_store_compile_mode(["TEMP_STORE=" + str(mode)], 2) == mode
print("temp-store-policy-denials-ok")
'''
        result = subprocess.run([sys.executable, "-c", code, str(SCRIPT)], capture_output=True,
                                text=True, timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "temp-store-policy-denials-ok")

    def test_query_plan_guard_rejects_temp_btree_deadend(self):
        code = r'''import importlib.util, sys
spec = importlib.util.spec_from_file_location("audit_plan_child", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
class FakeDb:
    def execute(self, sql, params=()):
        return [(0, 0, 0, "USE TEMP B-TREE FOR GROUP BY")]
try:
    module._validate_summary_query_plans(FakeDb())
except module.AuditError as exc:
    assert str(exc) == "summary_query_requires_temp_sort_or_index"
else:
    raise AssertionError("temp B-tree plan accepted")
print("temp-plan-deadend-ok")
'''
        result = subprocess.run([sys.executable, "-c", code, str(SCRIPT)], capture_output=True,
                                text=True, timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "temp-plan-deadend-ok")

    def test_attach_detach_authorizer_denies_database_expansion(self):
        code = r'''import importlib.util, sqlite3, sys
spec = importlib.util.spec_from_file_location("audit_authorizer_child", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
db = sqlite3.connect(":memory:")
db.enable_load_extension(False)
db.set_authorizer(module._sqlite_authorizer)
try:
    db.execute("ATTACH DATABASE ':memory:' AS x")
except sqlite3.DatabaseError:
    pass
else:
    raise AssertionError("ATTACH accepted")
assert module._sqlite_authorizer(sqlite3.SQLITE_DETACH, "x", None, "main", None) == sqlite3.SQLITE_DENY
try:
    db.execute("SELECT load_extension('x')")
except sqlite3.DatabaseError:
    pass
else:
    raise AssertionError("extension load accepted")
db.close()
print("attach-detach-denied")
'''
        result = subprocess.run([sys.executable, "-c", code, str(SCRIPT)], capture_output=True,
                                text=True, timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "attach-detach-denied")

    def test_inotify_progress_monitor_detects_unlinked_open_temp_name_without_proc(self):
        code = r'''import importlib.util, os, sys, tempfile
spec = importlib.util.spec_from_file_location("audit_inotify_child", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
with tempfile.TemporaryDirectory() as directory:
    monitor_fd, libc, watch = module._create_temp_event_monitor(directory)
    fd, path = tempfile.mkstemp(dir=directory)
    os.unlink(path)
    try:
        assert os.fstat(fd).st_nlink == 0
        try:
            module._drain_temp_event_monitor(monitor_fd)
        except module.AuditError as exc:
            assert str(exc) == "sqlite_scratch_directory_file_event"
            print("unlinked-open-create-delete-event-detected")
        else:
            raise AssertionError("inotify missed create/unlink event")
    finally:
        os.close(fd)
        os.close(monitor_fd)
'''
        result = subprocess.run([sys.executable, "-c", code, str(SCRIPT)], capture_output=True,
                                text=True, timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "unlinked-open-create-delete-event-detected")

    def test_source_and_cohort_caps_fail_without_report(self):
        rows = [record("a", "train", "sft_math"), record("b", "train", "sft_math"),
                record("c", "train", "sft_math")]
        for i, row in enumerate(rows):
            row["source"] = "source-%d" % i
            row["metadata"]["source_id"] = "source-%d" % i
        path, payload = self._jsonl(rows)
        manifest, digest, raw = self._manifest(path, payload, max_sources=2)
        result = self._invoke(manifest, digest, raw)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stderr)["error"], "summary_source_count_cap_exceeded")
        self.assertFalse(Path(raw["output_path"]).exists())
        self.assertFalse(Path(raw["scratch_dir_path"]).exists())

        rows = [record("a", "train", "sft_math"), record("b", "validation", "sft_math")]
        path, payload = self._jsonl(rows, name="cohort-cap.jsonl")
        manifest, digest, raw = self._manifest(path, payload, max_cohorts=1)
        result = self._invoke(manifest, digest, raw)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stderr)["error"], "summary_cohort_count_cap_exceeded")
        self.assertFalse(Path(raw["output_path"]).exists())
        self.assertFalse(Path(raw["scratch_dir_path"]).exists())

    def test_bounded_report_encoder_rejects_output_overflow_without_report(self):
        path, payload = self._jsonl([record("a", "train", "sft_math")])
        manifest, digest, raw = self._manifest(path, payload, max_output=64)
        result = self._invoke(manifest, digest, raw)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stderr)["error"], "aggregate_report_size_budget_exceeded")
        self.assertFalse(Path(raw["output_path"]).exists())
        self.assertFalse(Path(raw["scratch_dir_path"]).exists())

    def test_cache_drop_defaults_off_and_opt_in_only_advises_exact_input_fd(self):
        path, payload = self._jsonl([record("cache-default", "train", "sft_math")])
        manifest, digest, raw = self._manifest(path, payload)
        result = self._invoke(manifest, digest, raw)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(Path(raw["output_path"]).read_text())
        self.assertEqual(summary["input_cache_advice"], {"requested": False, "calls": 0, "bytes_requested": 0, "reclamation_verified": False})

        path, payload = self._jsonl([record("cache-opt-in", "train", "sft_math")], name="cache-opt-in.jsonl")
        manifest, digest, raw = self._manifest(path, payload, drop_input_cache=True)
        code = r'''import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("audit_fadvise_child", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
input_path = sys.argv[2]
expected = os.stat(input_path, follow_symlinks=False)
seen = []
def observe(fd, offset, length, advice):
    actual = os.fstat(fd)
    assert (actual.st_dev, actual.st_ino, actual.st_size) == (expected.st_dev, expected.st_ino, expected.st_size)
    seen.append((offset, length, advice))
    return None
module.os.posix_fadvise = observe
rc = module.main(["--manifest", sys.argv[3], "--manifest-sha256", sys.argv[4],
                  "--out", sys.argv[5], "--scratch", sys.argv[6]])
assert rc == 0
assert seen and sum(row[1] for row in seen) == expected.st_size
assert all(row[0] >= 0 and row[1] > 0 and row[2] == os.POSIX_FADV_DONTNEED for row in seen)
print("mocked-exact-fd-advice-arguments-observed-not-cache-qualified")
'''
        before = _parent_heap_limit()
        result = subprocess.run([sys.executable, "-c", code, str(SCRIPT), str(path), str(manifest),
                                 digest, raw["output_path"], raw["scratch_db_path"]],
                                capture_output=True, text=True, timeout=60, check=False)
        after = _parent_heap_limit()
        self.assertEqual(before, after)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("mocked-exact-fd-advice-arguments-observed-not-cache-qualified", result.stdout)
        summary = json.loads(Path(raw["output_path"]).read_text())
        self.assertTrue(summary["input_cache_advice"]["requested"])
        self.assertFalse(summary["input_cache_advice"]["reclamation_verified"])


    def test_chunked_parse_has_chunk_count_io_and_never_reads_appended_bytes(self):
        import importlib.util
        from unittest import mock
        spec = importlib.util.spec_from_file_location("audit_chunk_reader_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        lines = [(b'{"x":"' + b'a' * 65536 + b'"}\n') for _ in range(3)]
        payload = b''.join(lines)
        target = self.root / 'chunked.jsonl'
        target.write_bytes(payload)
        fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
        with target.open('ab') as writer:
            writer.write(b'NOT_WITHIN_EXTENT\n')
        calls = []
        original = os.read
        def real_read(actual_fd, amount):
            self.assertEqual(actual_fd, fd)
            calls.append(amount)
            return original(actual_fd, amount)
        budget = {'read_bytes': 0}
        digest = hashlib.sha256()
        try:
            with mock.patch.object(module.os, 'read', side_effect=real_read):
                actual = list(module._iter_granted_lines(fd, len(payload), 131072,
                              budget, len(payload), digest))
            self.assertEqual(actual, lines)
            self.assertEqual(len(calls), (len(payload) + module.CHUNK_BYTES - 1) // module.CHUNK_BYTES)
            self.assertEqual(budget['read_bytes'], len(payload))
            self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), len(payload))
            self.assertEqual(digest.hexdigest(), hashlib.sha256(payload).hexdigest())
        finally:
            os.close(fd)

    def test_chunked_parse_rejects_line_cap_and_unterminated_tail(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("audit_chunk_caps_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for payload, cap, error in [(b'x' * 70000 + b'\n', 65536, 'line_byte_budget_exceeded'),
                                     (b'complete\ntruncated', 100, 'truncated_or_unterminated_jsonl_line')]:
            target = self.root / 'bad-chunked.jsonl'
            target.write_bytes(payload)
            fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                budget = {'read_bytes': 0}
                with self.assertRaisesRegex(module.AuditError, error):
                    list(module._iter_granted_lines(fd, len(payload), cap, budget,
                         len(payload), hashlib.sha256()))
                self.assertLessEqual(budget['read_bytes'], len(payload))
            finally:
                os.close(fd)


def _parent_heap_limit():
    connection = sqlite3.connect(":memory:")
    try:
        row = connection.execute("PRAGMA hard_heap_limit").fetchone()
        return row[0] if row else None
    finally:
        connection.close()


if __name__ == "__main__":
    unittest.main()

"""Synthetic-only controls for the staged UltraIF v2 adapter candidate."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

SRC_ROOT = Path(__file__).parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from yuformer_sft import ultraif_research as adapter


def _row(history, *, instruction="Solve", output="Answer", extra=None):
    result = {"instruction": instruction, "output": output, "history": history}
    if extra:
        result.update(extra)
    return result


def _line(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _pin_tiny_source(monkeypatch, rows):
    source_bytes = b"".join(rows)
    monkeypatch.setattr(adapter, "SOURCE_BYTES", len(source_bytes))
    monkeypatch.setattr(adapter, "SOURCE_SHA256", hashlib.sha256(source_bytes).hexdigest())
    return source_bytes


def _convert(tmp_path, monkeypatch, rows, **kwargs):
    source_bytes = _pin_tiny_source(monkeypatch, rows)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "ultraif-v2.status.json"
    result = adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                                   max_record_bytes=4096, max_output_bytes=16384,
                                   max_quarantine_bytes=16384, **kwargs)
    return source, review, quarantine, receipt, result


def _install_fake_hash_io(monkeypatch, path_stat, descriptor_stat, reader_factory, open_fn=None):
    # The adapter normally references the process-wide os/pathlib modules. Give
    # only this module private fakes so pytest capture and pathlib stay intact.
    fake_os = SimpleNamespace(**vars(adapter.os))
    monkeypatch.setattr(adapter, "os", fake_os)

    class FakePath:
        def __init__(self, value):
            self.name = str(value)

        def stat(self):
            return path_stat(self)

    monkeypatch.setattr(adapter, "Path", FakePath)
    fake_os.open = open_fn or (lambda path, flags: 991)
    fake_os.fdopen = lambda fd, mode: reader_factory()
    fake_os.fstat = descriptor_stat


def test_canonical_rows_review_and_noncanonical_rows_quarantine(tmp_path, monkeypatch):
    rows = [
        _line(_row([{"from": "human", "value": "先问。"},
                    {"from": "gpt", "value": "先答。"},
                    {"from": "human", "value": "再问。"},
                    {"from": "gpt", "value": "再答。"}])),
        _line(_row([{"from": "human", "value": "问"},
                    {"from": "human", "value": "连续的人类回合"}])),
        _line(_row([{"from": "gpt", "value": "首回合不是user"}])),
        _line(_row([])),  # Empty history is canonical; instruction/output still form a pair.
        _line(_row([{"from": "critic", "value": "未知角色"}])),
        _line(_row([{"from": ["human"], "value": "角色类型错误"}])),
        _line(_row(["not-an-object"])),
        _line(_row([{"from": "human", "value": "未完成的历史"}])),
    ]
    _, review, quarantine, receipt_path, result = _convert(tmp_path, monkeypatch, rows)

    review_rows = [json.loads(line) for line in review.read_text(encoding="utf-8").splitlines()]
    ledger_rows = [json.loads(line) for line in quarantine.read_text(encoding="utf-8").splitlines()]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert [row["metadata"]["source_row"] for row in review_rows] == [1, 4]
    assert "先问" in review_rows[0]["messages"][0]["content"]
    assert [message["role"] for message in review_rows[0]["messages"]] == [
        "user", "assistant", "user", "assistant", "user", "assistant"]
    assert [message["content"] for message in review_rows[0]["messages"]] == [
        "先问。", "先答。", "再问。", "再答。", "Solve", "Answer"]
    assert [turn["source_role"] for turn in review_rows[0]["metadata"]["source_turn_map"][:4]] == [
        "human", "gpt", "human", "gpt"]
    assert review_rows[0]["metadata"]["source_turn_map"][-1]["source_field"] == "output"
    assert review_rows[0]["metadata"]["source_row_sha256_including_line_terminator"] == hashlib.sha256(rows[0]).hexdigest()
    assert review_rows[0]["metadata"]["quality"]["decision"] == "review"
    assert review_rows[0]["metadata"]["training_release_status"] == "NOT_ISSUED"
    assert review_rows[0]["metadata"]["diagnostic_packing_status"] == "requires_explicit_parent_authorization"
    assert review_rows[0]["metadata"]["history_policy"]["current_packing_supervises_all_assistant_turns"] is True
    assert review_rows[0]["metadata"]["history_policy"]["final_output_only_masking_claimed"] is False
    assert "not pinned" in review_rows[0]["metadata"]["teacher_claim_as_published"]
    assert review_rows[0]["metadata"]["automatic_rl_reward"] == "not_emitted"
    assert review_rows[0]["source"] == "ultraif_sft_175k"
    assert review_rows[0]["license"] == "CC-BY-4.0"
    assert [row["source_row_index_1based"] for row in ledger_rows] == [2, 3, 5, 6, 7, 8]
    raw_offsets = []
    running_offset = 0
    for raw_line in rows:
        raw_offsets.append(running_offset)
        running_offset += len(raw_line)
    for ledger_row, row_index in zip(ledger_rows, [2, 3, 5, 6, 7, 8]):
        original = rows[row_index - 1]
        assert ledger_row["source_row_offset_bytes"] == raw_offsets[row_index - 1]
        assert ledger_row["source_record_bytes"] == len(original)
        assert ledger_row["source_record_sha256_exact_bytes"] == hashlib.sha256(original).hexdigest()
    assert [row["reason_code"] for row in ledger_rows] == [
        "E_HISTORY_ROLE_ORDER", "E_HISTORY_ROLE_ORDER", "E_HISTORY_ROLE",
        "E_HISTORY_ROLE", "E_HISTORY_TURN_OBJECT", "E_HISTORY_TERMINAL_ROLE",
    ]
    assert all("content" not in row and "instruction" not in row and "output" not in row
               for row in ledger_rows)
    counts = receipt["counts"]
    assert counts["source_rows_total"] == 8
    assert counts["review_rows"] == 2
    assert counts["quarantined_rows"] == 6
    assert counts["review_plus_quarantine_equals_source"] is True
    assert counts["quarantine_rows_by_reason"]["E_HISTORY_ROLE_ORDER"] == 2
    assert receipt["source"]["bytes"] == sum(map(len, rows))
    assert receipt["source"]["sha256"] == hashlib.sha256(b"".join(rows)).hexdigest()
    assert receipt["checked_at"]
    assert receipt["source"]["input_read_budget_bytes"] == len(b"".join(rows))
    assert receipt["source"]["input_bytes_read"] == len(b"".join(rows))
    assert receipt["source"]["source_rows_read"] == 8
    assert receipt["resource_bounds"]["review_rows_written"] == 2
    assert receipt["resource_bounds"]["quarantine_rows_written"] == 6
    assert receipt["review_output"]["bytes"] == review.stat().st_size
    assert receipt["review_output"]["sha256"] == hashlib.sha256(review.read_bytes()).hexdigest()
    assert receipt["quarantine_ledger"]["bytes"] == quarantine.stat().st_size
    assert receipt["quarantine_ledger"]["sha256"] == hashlib.sha256(quarantine.read_bytes()).hexdigest()
    assert receipt["release_status"] == "REVIEW_CANDIDATE_NOT_RELEASED"
    assert result["receipt"]["adapter_version"] == adapter.ADAPTER_VERSION


def test_empty_history_and_unicode_content_are_preserved_in_order(tmp_path, monkeypatch):
    rows = [_line(_row([], instruction="你好 🌱", output="答案 ✓"))]
    _, review, _, _, _ = _convert(tmp_path, monkeypatch, rows)
    record = json.loads(review.read_text(encoding="utf-8"))
    assert [message["role"] for message in record["messages"]] == ["user", "assistant"]
    assert [message["content"] for message in record["messages"]] == ["你好 🌱", "答案 ✓"]
    assert record["metadata"]["history_turn_count"] == 0


def test_unknown_fields_keep_names_digest_and_review_reason():
    raw = _row([{"from": "human", "value": "q", "extra_turn": "opaque"},
                {"from": "gpt", "value": "a"}], extra={"checker": {"private": "value"}})
    record = adapter.adapt_row(raw, row_index=4, row_sha256="c" * 64)
    metadata = record["metadata"]
    assert metadata["unknown_source_fields_present"] is True
    assert metadata["unknown_top_level_field_names"] == ["checker"]
    assert metadata["unknown_history_turn_fields"] == [
        {"turn_index_0based": 0, "field_names": ["extra_turn"]}]
    assert len(metadata["unknown_source_fields_sha256"]) == 64
    assert "UNKNOWN_SOURCE_FIELDS_RECORDED" in metadata["quality"]["reasons"]
    assert metadata["source_row_sha256_including_line_terminator"] == "c" * 64
    assert metadata["source_row_sha256_scope"] == "exact_raw_jsonl_line_bytes_including_terminator_when_present"


def test_corrupt_utf8_or_json_fails_fast_without_receipt(tmp_path, monkeypatch):
    valid = _line(_row([])).decode("utf-8")
    cases = [
        (b"{\xff}\n", "E_ROW_UTF8"),
        (b"{not-json}\n", "E_ROW_JSON"),
        (valid.encode("utf-16"), "E_ROW_UTF8"),
        (b'{"instruction":"x","output":NaN,"history":[]}\n', "E_JSON_NONFINITE_NUMBER"),
        (b'{"instruction":"x","output":Infinity,"history":[]}\n', "E_JSON_NONFINITE_NUMBER"),
        (b'{"instruction":"x","instruction":"y","output":"z","history":[]}\n',
         "E_JSON_DUPLICATE_OBJECT_KEY"),
    ]
    for broken, expected_code in cases:
        case = tmp_path / hashlib.sha256(broken).hexdigest()[:8]
        case.mkdir()
        source_bytes = _pin_tiny_source(monkeypatch, [broken])
        source = case / "source.jsonl"
        source.write_bytes(source_bytes)
        review = case / "ultraif-review-v2.jsonl"
        quarantine = case / "ultraif-quarantine-v2.jsonl"
        receipt = case / "status.json"
        with pytest.raises(adapter.AssetIntegrityError, match=expected_code):
            adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                                  max_record_bytes=4096, max_output_bytes=16384,
                                  max_quarantine_bytes=16384)
        assert not receipt.exists()
        assert review.with_name(review.name + ".partial").exists()
        assert quarantine.with_name(quarantine.name + ".partial").exists()


def test_wrong_full_source_hash_never_seals_receipt(tmp_path, monkeypatch):
    rows = [_line(_row([]))]
    source_bytes = b"".join(rows)
    monkeypatch.setattr(adapter, "SOURCE_BYTES", len(source_bytes))
    monkeypatch.setattr(adapter, "SOURCE_SHA256", "0" * 64)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"
    with pytest.raises(adapter.AssetIntegrityError, match="E_SOURCE_SHA256"):
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              expected_sha256="0" * 64, expected_bytes=len(source_bytes),
                              max_record_bytes=4096, max_output_bytes=16384,
                              max_quarantine_bytes=16384)
    assert not receipt.exists() and not review.exists() and not quarantine.exists()
    assert review.with_name(review.name + ".partial").exists()


def test_empty_source_is_not_sealed(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "SOURCE_BYTES", 0)
    monkeypatch.setattr(adapter, "SOURCE_SHA256", hashlib.sha256(b"").hexdigest())
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"")
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"
    with pytest.raises(adapter.AssetIntegrityError, match="E_EMPTY_SOURCE"):
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              expected_sha256=adapter.SOURCE_SHA256, expected_bytes=0,
                              max_record_bytes=4096, max_output_bytes=16384,
                              max_quarantine_bytes=16384)
    assert not receipt.exists()
    assert review.with_name(review.name + ".partial").exists()
    assert quarantine.with_name(quarantine.name + ".partial").exists()


def test_oversize_record_fails_without_receipt(tmp_path, monkeypatch):
    rows = [_line(_row([]))]
    source_bytes = _pin_tiny_source(monkeypatch, rows)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"
    with pytest.raises(adapter.AssetIntegrityError, match="E_RECORD_BYTE_CAP"):
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              expected_sha256=adapter.SOURCE_SHA256, expected_bytes=len(source_bytes),
                              max_record_bytes=16, max_output_bytes=16384,
                              max_quarantine_bytes=16384)
    assert not receipt.exists()
    assert review.with_name(review.name + ".partial").exists()


def test_output_budget_failure_leaves_partials_and_no_sealed_receipt(tmp_path, monkeypatch):
    rows = [_line(_row([], instruction="x" * 100, output="y" * 100))]
    source_bytes = _pin_tiny_source(monkeypatch, rows)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"
    with pytest.raises(adapter.OutputBudgetError, match="E_REVIEW_BYTE_CAP"):
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              max_record_bytes=4096, max_output_bytes=32,
                              max_quarantine_bytes=16384)
    assert not receipt.exists()
    assert review.with_name(review.name + ".partial").exists()
    assert quarantine.with_name(quarantine.name + ".partial").exists()


def test_quarantine_budget_failure_leaves_partials_and_no_sealed_receipt(tmp_path, monkeypatch):
    rows = [_line(_row([{"from": "human", "value": "x"},
                        {"from": "human", "value": "y"}]))]
    source_bytes = _pin_tiny_source(monkeypatch, rows)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"
    with pytest.raises(adapter.OutputBudgetError, match="E_QUARANTINE_BYTE_CAP"):
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              max_record_bytes=4096, max_output_bytes=16384,
                              max_quarantine_bytes=8)
    assert not receipt.exists()
    assert review.with_name(review.name + ".partial").exists()
    assert quarantine.with_name(quarantine.name + ".partial").exists()


def test_existing_partial_is_fingerprinted_and_never_modified(tmp_path, monkeypatch):
    rows = [_line(_row([]))]
    source_bytes = _pin_tiny_source(monkeypatch, rows)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"
    partial = review.with_name(review.name + ".partial")
    original = b"do not resume or truncate\n"
    partial.write_bytes(original)
    with pytest.raises(adapter.ExistingPartialError) as error:
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              max_record_bytes=4096, max_output_bytes=16384,
                              max_quarantine_bytes=16384)
    assert error.value.bytes_count == len(original)
    assert error.value.digest == hashlib.sha256(original).hexdigest()
    assert partial.read_bytes() == original
    assert not review.exists() and not quarantine.exists() and not receipt.exists()


def test_unknown_adapter_exception_is_not_misclassified_as_bad_row(tmp_path, monkeypatch):
    rows = [_line(_row([]))]
    source_bytes = _pin_tiny_source(monkeypatch, rows)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"

    def bug(*args, **kwargs):
        raise ValueError("synthetic programmer defect")

    monkeypatch.setattr(adapter, "adapt_row", bug)
    with pytest.raises(ValueError, match="synthetic programmer defect"):
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              max_record_bytes=4096, max_output_bytes=16384,
                              max_quarantine_bytes=16384)
    assert not receipt.exists()
    assert review.with_name(review.name + ".partial").exists()


def test_source_replacement_during_stream_fails_without_receipt(tmp_path, monkeypatch):
    rows = [_line(_row([]))]
    source_bytes = _pin_tiny_source(monkeypatch, rows)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"
    original_adapt = adapter.adapt_row

    def replace_input_after_row(raw, *, row_index, row_sha256):
        result = original_adapt(raw, row_index=row_index, row_sha256=row_sha256)
        replacement = source.with_suffix(".replacement")
        replacement.write_bytes(source_bytes)
        os.replace(replacement, source)
        return result

    monkeypatch.setattr(adapter, "adapt_row", replace_input_after_row)
    with pytest.raises(adapter.AssetIntegrityError, match="E_SOURCE_CHANGED_DURING_READ"):
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              max_record_bytes=4096, max_output_bytes=16384,
                              max_quarantine_bytes=16384)
    assert not receipt.exists() and not review.exists() and not quarantine.exists()
    assert review.with_name(review.name + ".partial").exists()


def test_existing_large_partial_is_only_stat_fingerprinted(tmp_path, monkeypatch):
    rows = [_line(_row([]))]
    source_bytes = _pin_tiny_source(monkeypatch, rows)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"
    partial = review.with_name(review.name + ".partial")
    partial.write_bytes(b"x" * (adapter.MAX_EXISTING_PARTIAL_FINGERPRINT_BYTES + 1))

    def forbidden_hash(*args, **kwargs):
        raise AssertionError("oversized existing partial must not be read")

    monkeypatch.setattr(adapter, "_sha256_file", forbidden_hash)
    with pytest.raises(adapter.ExistingPartialError) as error:
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              max_record_bytes=4096, max_output_bytes=16384,
                              max_quarantine_bytes=16384)
    assert error.value.too_large is True
    assert error.value.digest is None
    assert error.value.bytes_count == adapter.MAX_EXISTING_PARTIAL_FINGERPRINT_BYTES + 1
    assert partial.stat().st_size == error.value.bytes_count
    assert not review.exists() and not quarantine.exists() and not receipt.exists()


def test_hash_helper_never_reads_past_cap_and_detects_growth(monkeypatch):
    cap = 7
    calls = {"read_bytes": 0, "open": 0}

    class FakeReader:
        def __init__(self, payload):
            self.payload = payload
            self.offset = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def fileno(self):
            return 991

        def read(self, amount):
            piece = self.payload[self.offset:self.offset + amount]
            self.offset += len(piece)
            calls["read_bytes"] += len(piece)
            return piece

    def stat(size, mtime=10):
        return SimpleNamespace(st_dev=1, st_ino=2, st_size=size,
                               st_mtime_ns=mtime, st_ctime_ns=20)

    phases = {"stat": 0, "fstat": 0}

    def path_stat(self):
        assert self.name == "fake-partial"
        phases["stat"] += 1
        return stat(cap if phases["stat"] == 1 else cap + 1,
                    10 if phases["stat"] == 1 else 11)

    def descriptor_stat(fd):
        assert fd == 991
        phases["fstat"] += 1
        return stat(cap if phases["fstat"] == 1 else cap + 1,
                    10 if phases["fstat"] == 1 else 11)

    def fake_open(path, flags):
        calls["open"] += 1
        return 991

    _install_fake_hash_io(monkeypatch, path_stat, descriptor_stat,
                          lambda: FakeReader(b"1234567"), fake_open)
    with pytest.raises(ValueError, match="E_HASH_SOURCE_CHANGED"):
        adapter._sha256_file(Path("fake-partial"), max_bytes=cap)
    assert calls["read_bytes"] == cap
    assert calls["read_bytes"] <= cap


def test_hash_helper_rejects_oversized_file_before_read(monkeypatch):
    calls = {"open": 0}

    def fake_open(*args):
        calls["open"] += 1
        return 991

    _install_fake_hash_io(monkeypatch,
                          lambda self: SimpleNamespace(st_dev=1, st_ino=2, st_size=8,
                                                       st_mtime_ns=10, st_ctime_ns=20),
                          lambda fd: SimpleNamespace(st_dev=1, st_ino=2, st_size=8,
                                                     st_mtime_ns=10, st_ctime_ns=20),
                          lambda: None, fake_open)
    with pytest.raises(ValueError, match="E_HASH_READ_BUDGET"):
        adapter._sha256_file(Path("large-partial"), max_bytes=7)
    assert calls["open"] == 0


def test_hash_helper_hashes_tiny_file_fully(monkeypatch):
    data = b"tiny"
    calls = {"read_bytes": 0}
    fake_stat = SimpleNamespace(st_dev=1, st_ino=2, st_size=len(data),
                                st_mtime_ns=10, st_ctime_ns=20)

    class FakeReader:
        def __init__(self):
            self.offset = 0

        def __enter__(self): return self
        def __exit__(self, *args): return False
        def fileno(self): return 991
        def read(self, amount):
            piece = data[self.offset:self.offset + amount]
            self.offset += len(piece)
            calls["read_bytes"] += len(piece)
            return piece

    _install_fake_hash_io(monkeypatch, lambda self: fake_stat,
                          lambda fd: fake_stat, FakeReader)
    size, digest = adapter._sha256_file(Path("tiny-source"), max_bytes=8)
    assert size == len(data)
    assert calls["read_bytes"] == len(data)
    assert digest == hashlib.sha256(data).hexdigest()


def test_final_destinations_are_write_once(tmp_path, monkeypatch):
    rows = [_line(_row([]))]
    source_bytes = _pin_tiny_source(monkeypatch, rows)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"
    review.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="E_DESTINATION_EXISTS"):
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              max_record_bytes=4096, max_output_bytes=16384,
                              max_quarantine_bytes=16384)
    assert review.read_bytes() == b"existing"
    assert not quarantine.exists() and not receipt.exists()


def test_caps_reject_bool_noninteger_and_values_over_declared_maxima():
    for value in (True, 1.5, 0, adapter.MAX_RECORD_BYTES + 1):
        with pytest.raises(ValueError, match="E_INVALID_CAP:max_record_bytes"):
            adapter._validate_caps(value, 1, 1)
    with pytest.raises(ValueError, match="E_INVALID_CAP:max_output_bytes"):
        adapter._validate_caps(1, adapter.MAX_OUTPUT_BYTES + 1, 1)
    with pytest.raises(ValueError, match="E_INVALID_CAP:max_quarantine_bytes"):
        adapter._validate_caps(1, 1, adapter.MAX_QUARANTINE_BYTES + 1)


def test_cli_path_must_stay_inside_the_isolated_source_and_review_roots(tmp_path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside" / "source.jsonl"
    with pytest.raises(ValueError, match="E_INPUT_OUTSIDE_ISOLATED_ROOT"):
        adapter._isolated_cli_path(outside, allowed, "input")
    with pytest.raises(SystemExit):
        adapter.main(["--input", str(outside), "--output",
                      str(tmp_path / "review" / "ultraif-review-v2.jsonl"),
                      "--quarantine", str(tmp_path / "review" / "ultraif-quarantine-v2.jsonl"),
                      "--receipt", str(tmp_path / "review" / "status.json")])
    assert not (tmp_path / "review").exists()


def test_quarantine_publication_failure_keeps_evidence_without_receipt(tmp_path, monkeypatch):
    rows = [_line(_row([{"from": "human", "value": "x"},
                        {"from": "human", "value": "y"}]))]
    source_bytes = _pin_tiny_source(monkeypatch, rows)
    source = tmp_path / "source.jsonl"
    source.write_bytes(source_bytes)
    review = tmp_path / "ultraif-review-v2.jsonl"
    quarantine = tmp_path / "ultraif-quarantine-v2.jsonl"
    receipt = tmp_path / "status.json"
    original_publish = adapter._publish_partial_once

    def fail_quarantine(partial: Path, destination: Path):
        if destination == quarantine:
            raise OSError("synthetic publication failure")
        return original_publish(partial, destination)

    monkeypatch.setattr(adapter, "_publish_partial_once", fail_quarantine)
    with pytest.raises(OSError, match="synthetic publication failure"):
        adapter.convert_asset(source, review, quarantine, receipt_path=receipt,
                              max_record_bytes=4096, max_output_bytes=16384,
                              max_quarantine_bytes=16384)
    assert review.exists()  # Earlier completed publication remains as evidence.
    assert quarantine.with_name(quarantine.name + ".partial").exists()
    assert not quarantine.exists() and not receipt.exists()

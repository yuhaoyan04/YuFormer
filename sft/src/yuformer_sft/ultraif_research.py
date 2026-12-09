"""UltraIF v2 streaming review/quarantine adapter; never emits training-release data."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yuformer_sft.publication as publication
from yuformer_sft.data_contract import validate_record


ADAPTER_VERSION = "ultraif-review-adapter-v2"
REPO = "kkk-an/UltraIF-sft-175k"
REVISION = "1c14ef537756de2a41ee75a61c34711719f18d74"
FILE_COMMIT = "6ccfdbf1a55585e03573587eba171a439444eab1"
SOURCE_FILE = "UltraIF_llama31_8B_generated_sft_175k.jsonl"
SOURCE_SHA256 = "a79953464e7ccdb8f83ef9b603b87532142f6cbd20c61a4b555c4ce04fe5cc9d"
SOURCE_BYTES = 503664171
LICENSE = "CC-BY-4.0"
LICENSE_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
EXPECTED_RECORDS_CLAIMED_BY_CARD = 181147  # informational only
MAX_RECORD_BYTES = 1 * 1024 * 1024
MAX_OUTPUT_BYTES = 1280 * 1024 * 1024  # Pinned-source dry-run measured 1,083,397,819 bytes.
MAX_QUARANTINE_BYTES = 256 * 1024 * 1024
MAX_EXISTING_PARTIAL_FINGERPRINT_BYTES = 1 * 1024 * 1024
PUBLICATION_CONTRACT = "yuformer-cooperative-write-once-flock-v1"
REVIEW_CODES = [
    "HISTORY_TARGET_MASK_POLICY_UNRESOLVED",
    "TEACHER_CHECKPOINT_NOT_PINNED_PER_ROW",
    "INSTRUCTION_COMPLIANCE_NOT_VERIFIED",
    "ANSWER_TRUTH_NOT_VERIFIED",
    "SOURCE_LICENSE_AND_NOTICE_REVIEW_PENDING",
    "DUPLICATE_AND_HELDOUT_CONTAMINATION_REVIEW_PENDING",
    "TRAINING_RELEASE_NOT_ISSUED",
]
TEACHER_CLAIM = (
    "Upstream README states the output derives from Llama 3.1 8B Instruct; "
    "the exact checkpoint, revision, and per-row teacher identity are not pinned."
)
ROW_SCHEMA_CODES = frozenset({
    "E_ROW_OBJECT", "E_REQUIRED_FIELDS", "E_INSTRUCTION_EMPTY_OR_TYPE",
    "E_OUTPUT_EMPTY_OR_TYPE", "E_HISTORY_TYPE", "E_HISTORY_TURN_OBJECT",
    "E_HISTORY_ROLE", "E_HISTORY_ROLE_ORDER", "E_HISTORY_VALUE_EMPTY_OR_TYPE",
    "E_HISTORY_TERMINAL_ROLE",
})


class RowValidationError(Exception):
    """One explicitly classified source-row schema defect; safe to quarantine."""

    def __init__(self, code: str):
        if code not in ROW_SCHEMA_CODES:
            raise RuntimeError("unregistered row validation code")
        self.code = code
        super().__init__(code)


class AssetIntegrityError(Exception):
    """Fail-fast input/asset corruption, never a row quarantine."""


class AdapterInvariantError(RuntimeError):
    """Fail-fast defect in canonical record construction or contract assumptions."""


class OutputBudgetError(RuntimeError):
    pass


class ExistingPartialError(FileExistsError):
    def __init__(self, path: Path, bytes_count: int, digest: str | None, too_large: bool):
        self.path = str(path)
        self.bytes_count = bytes_count
        self.digest = digest
        self.too_large = too_large
        super().__init__(f"E_EXISTING_PARTIAL:{self.path}:{bytes_count}:{digest or 'not_hashed'}")


def _sha256_file(path: Path, *, max_bytes: int | None = None) -> tuple[int, str]:
    path = Path(path)
    if max_bytes is not None and (
        isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0
    ):
        raise ValueError("E_HASH_READ_BUDGET_INVALID")
    path_before = path.stat()
    target_bytes = path_before.st_size
    if max_bytes is not None and target_bytes > max_bytes:
        raise ValueError("E_HASH_READ_BUDGET")

    digest = hashlib.sha256()
    total = 0
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as handle:
        descriptor_before = os.fstat(handle.fileno())
        identity = lambda info: (info.st_dev, info.st_ino, info.st_size,
                                 info.st_mtime_ns, info.st_ctime_ns)
        if identity(path_before) != identity(descriptor_before):
            raise ValueError("E_HASH_SOURCE_CHANGED")
        while total < target_bytes:
            amount = min(1024 * 1024, target_bytes - total)
            chunk = handle.read(amount)
            if not chunk:
                break
            total += len(chunk)
            digest.update(chunk)
        descriptor_after = os.fstat(handle.fileno())
    path_after = path.stat()
    if (identity(descriptor_before) != identity(descriptor_after)
            or identity(descriptor_after) != identity(path_after)
            or total != target_bytes):
        raise ValueError("E_HASH_SOURCE_CHANGED")
    return total, digest.hexdigest()


def _reject_nonfinite_json(value: str) -> None:
    raise AssetIntegrityError("E_JSON_NONFINITE_NUMBER")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AssetIntegrityError("E_JSON_DUPLICATE_OBJECT_KEY")
        result[key] = value
    return result


def _parse_strict_json_line(raw_line: bytes) -> Any:
    try:
        text = raw_line.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise AssetIntegrityError("E_ROW_UTF8") from None
    try:
        return json.loads(text, parse_constant=_reject_nonfinite_json,
                          object_pairs_hook=_unique_json_object)
    except json.JSONDecodeError:
        raise AssetIntegrityError("E_ROW_JSON") from None


def _source_identity(index: int, row_sha256: str) -> str:
    identity = f"{REPO}@{REVISION}:{SOURCE_FILE}:{index}:{row_sha256}".encode("utf-8")
    return hashlib.sha256(identity).hexdigest()


def _require_nonempty_text(value: Any, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RowValidationError(code)
    return value


def _unknown_fields_digest(raw: dict[str, Any], history_unknown: list[dict[str, Any]],
                           history: list[dict[str, Any]]) -> tuple[list[str], str]:
    unknown_top = sorted(set(raw) - {"instruction", "output", "history"})
    payload = {
        "top_level": {key: raw[key] for key in unknown_top},
        "history_turns": [
            {"turn_index_0based": item["turn_index_0based"],
             "fields": {key: history[item["turn_index_0based"]][key] for key in item["field_names"]}}
            for item in history_unknown
        ],
    }
    digest = hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    return unknown_top, digest


def adapt_row(raw: Any, *, row_index: int, row_sha256: str) -> dict[str, Any]:
    """Return canonical rows only; all declared row defects raise RowValidationError."""
    if not isinstance(raw, dict):
        raise RowValidationError("E_ROW_OBJECT")
    if not {"instruction", "output", "history"}.issubset(raw):
        raise RowValidationError("E_REQUIRED_FIELDS")
    instruction = _require_nonempty_text(raw["instruction"], "E_INSTRUCTION_EMPTY_OR_TYPE")
    output = _require_nonempty_text(raw["output"], "E_OUTPUT_EMPTY_OR_TYPE")
    history = raw["history"]
    if not isinstance(history, list):
        raise RowValidationError("E_HISTORY_TYPE")

    messages: list[dict[str, str]] = []
    turn_map: list[dict[str, Any]] = []
    history_unknown: list[dict[str, Any]] = []
    expected_from = "human"
    for turn_index, turn in enumerate(history):
        if not isinstance(turn, dict):
            raise RowValidationError("E_HISTORY_TURN_OBJECT")
        source_role = turn.get("from")
        content = turn.get("value")
        if not isinstance(source_role, str) or source_role not in {"human", "gpt"}:
            raise RowValidationError("E_HISTORY_ROLE")
        if source_role != expected_from:
            raise RowValidationError("E_HISTORY_ROLE_ORDER")
        if not isinstance(content, str) or not content.strip():
            raise RowValidationError("E_HISTORY_VALUE_EMPTY_OR_TYPE")
        role = "user" if source_role == "human" else "assistant"
        message_index = len(messages)
        messages.append({"role": role, "content": content})
        turn_map.append({
            "source_field": "history", "source_turn_index_0based": turn_index,
            "source_role": source_role, "message_index": message_index, "role": role,
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        })
        extras = sorted(set(turn) - {"from", "value"})
        if extras:
            history_unknown.append({"turn_index_0based": turn_index, "field_names": extras})
        expected_from = "gpt" if expected_from == "human" else "human"
    if history and history[-1].get("from") != "gpt":
        raise RowValidationError("E_HISTORY_TERMINAL_ROLE")

    for source_field, content, role in (("instruction", instruction, "user"), ("output", output, "assistant")):
        message_index = len(messages)
        messages.append({"role": role, "content": content})
        turn_map.append({
            "source_field": source_field, "source_turn_index_0based": None,
            "source_role": "human" if role == "user" else "gpt",
            "message_index": message_index, "role": role,
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        })

    unknown_top, unknown_sha = _unknown_fields_digest(raw, history_unknown, history)
    reasons = list(REVIEW_CODES)
    if unknown_top or history_unknown:
        reasons.append("UNKNOWN_SOURCE_FIELDS_RECORDED")
    record = {
        "sample_id": "ultraif_" + _source_identity(row_index, row_sha256),
        "source": "ultraif_sft_175k", "source_revision": REVISION,
        "license": LICENSE, "split": "train", "messages": messages,
        "metadata": {
            "candidate_status": "isolated_review_candidate_not_released",
            "adapter_version": ADAPTER_VERSION, "source_id": "ultraif_sft_175k",
            "source_row": row_index, "source_record_sha256": row_sha256,
            "source_record_sha256_scope": "raw_jsonl_line_exact_bytes",
            "source_asset_sha256": SOURCE_SHA256, "upstream_split": "not_declared_by_source_row",
            "candidate_split_policy": "placeholder_train_pending_family_heldout_partition",
            "task": "instruction_following", "training_release_status": "NOT_ISSUED",
            "diagnostic_packing_status": "requires_explicit_parent_authorization",
            "source_repo": REPO, "source_revision": REVISION, "source_file_commit": FILE_COMMIT,
            "source_file": SOURCE_FILE, "source_file_sha256": SOURCE_SHA256,
            "source_file_bytes": SOURCE_BYTES, "source_row_index_1based": row_index,
            "source_row_sha256_exact_bytes": row_sha256,
            "source_row_sha256_including_line_terminator": row_sha256,
            "source_row_sha256_scope": "exact_raw_jsonl_line_bytes_including_terminator_when_present",
            "source_license": LICENSE, "source_license_url": LICENSE_URL,
            "teacher_claim_as_published": TEACHER_CLAIM,
            "teacher_exact_checkpoint_or_row_identity": "not_pinned",
            "history_turn_count": len(history), "source_turn_map": turn_map,
            "unknown_source_fields_present": bool(unknown_top or history_unknown),
            "unknown_top_level_field_names": unknown_top,
            "unknown_history_turn_fields": history_unknown,
            "unknown_source_fields_sha256": unknown_sha,
            "quality": {"decision": "review", "reasons": reasons},
            "history_policy": {"status": "unresolved",
                "current_packing_supervises_all_assistant_turns": True,
                "final_output_only_masking_claimed": False},
            "automatic_rl_reward": "not_emitted",
        },
    }
    errors = validate_record(record)
    if errors:
        # Source defects are enumerated above. A canonical-contract failure here is an adapter bug.
        raise AdapterInvariantError("E_CANONICAL_CONTRACT_INVALID:" + ";".join(errors[:4]))
    return record


def _stat_identity(path: Path) -> dict[str, int]:
    info = path.stat()
    return {"device": info.st_dev, "inode": info.st_ino, "size_bytes": info.st_size,
            "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}


def _identity_tuple(value: dict[str, int]) -> tuple[int, ...]:
    return tuple(value[key] for key in ("device", "inode", "size_bytes", "mtime_ns", "ctime_ns"))


def _existing_partial(path: Path, cap: int) -> ExistingPartialError:
    if path.is_symlink() or not path.is_file():
        return ExistingPartialError(path, -1, None, True)
    size = path.stat().st_size
    if size > cap:
        return ExistingPartialError(path, size, None, True)
    actual, digest = _sha256_file(path, max_bytes=cap)
    return ExistingPartialError(path, actual, digest, False)


def _preflight_paths(input_path: Path, output_path: Path, quarantine_path: Path,
                    receipt_path: Path) -> None:
    input_resolved = input_path.resolve(strict=True)
    destinations = (output_path, quarantine_path, receipt_path)
    resolved = [path.resolve(strict=False) for path in destinations]
    if len(set(resolved)) != len(resolved) or input_resolved in set(resolved):
        raise ValueError("E_INPUT_OUTPUT_ALIAS")
    if len({path.parent for path in resolved}) != 1:
        raise ValueError("E_OUTPUT_DIRECTORY_MISMATCH")
    partial_specs = ((output_path.with_name(output_path.name + ".partial"), MAX_EXISTING_PARTIAL_FINGERPRINT_BYTES),
                     (quarantine_path.with_name(quarantine_path.name + ".partial"), MAX_EXISTING_PARTIAL_FINGERPRINT_BYTES),
                     (receipt_path.with_name(receipt_path.name + ".partial"), MAX_EXISTING_PARTIAL_FINGERPRINT_BYTES))
    all_paths = list(destinations) + [item[0] for item in partial_specs]
    resolved_all = [path.resolve(strict=False) for path in all_paths]
    if len(set(resolved_all)) != len(resolved_all) or input_resolved in set(resolved_all):
        raise ValueError("E_PARTIAL_PATH_ALIAS")
    for path in destinations:
        if path.exists() or path.is_symlink():
            raise FileExistsError("E_DESTINATION_EXISTS:" + str(path))
    for partial, cap in partial_specs:
        if partial.exists() or partial.is_symlink():
            # Fingerprint an existing bounded partial read-only; never resume, truncate, or delete it.
            raise _existing_partial(partial, cap)


def _publish_partial_once(partial: Path, destination: Path) -> str:
    return publication.publish_partial_once(partial, destination)


def _write_once_json(path: Path, value: dict[str, Any]) -> str:
    partial = path.with_name(path.name + ".partial")
    if path.exists() or path.is_symlink() or partial.exists() or partial.is_symlink():
        if partial.exists() or partial.is_symlink():
            raise _existing_partial(partial, MAX_EXISTING_PARTIAL_FINGERPRINT_BYTES)
        raise FileExistsError("E_RECEIPT_EXISTS")
    value["checked_at"] = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if len(payload) > 4 * 1024 * 1024:
        raise OutputBudgetError("E_RECEIPT_BYTE_CAP")
    with partial.open("xb") as sink:
        sink.write(payload)
        sink.flush()
        os.fsync(sink.fileno())
    return _publish_partial_once(partial, path)


def _quarantine_entry(row_index: int, row_offset: int, raw_line: bytes,
                      error: RowValidationError) -> dict[str, Any]:
    row_sha = hashlib.sha256(raw_line).hexdigest()
    return {
        "schema_version": 1,
        "status": "QUARANTINED_ROW_NOT_CANONICAL_CANDIDATE",
        "adapter_version": ADAPTER_VERSION,
        "source": "ultraif_sft_175k", "source_revision": REVISION,
        "source_file": SOURCE_FILE, "source_file_sha256": SOURCE_SHA256,
        "source_row_index_1based": row_index,
        "source_row_offset_bytes": row_offset,
        "source_record_bytes": len(raw_line),
        "source_record_sha256_exact_bytes": row_sha,
        "reason_code": error.code,
        "training_release_status": "NOT_ISSUED",
    }


def _validate_caps(max_record_bytes: int, max_output_bytes: int,
                   max_quarantine_bytes: int) -> None:
    for name, value, maximum in (
        ("max_record_bytes", max_record_bytes, MAX_RECORD_BYTES),
        ("max_output_bytes", max_output_bytes, MAX_OUTPUT_BYTES),
        ("max_quarantine_bytes", max_quarantine_bytes, MAX_QUARANTINE_BYTES),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError("E_INVALID_CAP:" + name)


def convert_asset(input_path: Path, output_path: Path, quarantine_path: Path, *,
                  receipt_path: Path | None = None,
                  expected_sha256: str | None = None, expected_bytes: int | None = None,
                  max_record_bytes: int = MAX_RECORD_BYTES,
                  max_output_bytes: int = MAX_OUTPUT_BYTES,
                  max_quarantine_bytes: int = MAX_QUARANTINE_BYTES) -> dict[str, Any]:
    """Stream source rows to canonical review and metadata-only quarantine streams."""
    input_path, output_path, quarantine_path = map(Path, (input_path, output_path, quarantine_path))
    receipt_path = Path(receipt_path) if receipt_path is not None else output_path.with_suffix(".status.json")
    expected_sha256 = SOURCE_SHA256 if expected_sha256 is None else expected_sha256
    expected_bytes = SOURCE_BYTES if expected_bytes is None else expected_bytes
    _validate_caps(max_record_bytes, max_output_bytes, max_quarantine_bytes)
    if expected_sha256 != SOURCE_SHA256 or type(expected_bytes) is not int or expected_bytes != SOURCE_BYTES:
        raise AssetIntegrityError("E_UNPINNED_SOURCE_EXPECTATION")
    if input_path.is_symlink() or not input_path.is_file():
        raise AssetIntegrityError("E_SOURCE_NOT_REGULAR_FILE")
    before = _stat_identity(input_path)
    if before["size_bytes"] != expected_bytes:
        raise AssetIntegrityError("E_SOURCE_SIZE_PIN")
    _preflight_paths(input_path, output_path, quarantine_path, receipt_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    review_partial = output_path.with_name(output_path.name + ".partial")
    quarantine_partial = quarantine_path.with_name(quarantine_path.name + ".partial")
    source_digest = hashlib.sha256()
    review_digest = hashlib.sha256()
    quarantine_digest = hashlib.sha256()
    source_bytes = source_rows = review_rows = quarantine_rows = 0
    review_bytes = quarantine_bytes = 0
    reason_counts: Counter[str] = Counter()
    source_fd = os.open(input_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(source_fd, "rb") as source, review_partial.open("xb") as review_sink, quarantine_partial.open("xb") as quarantine_sink:
        opened = os.fstat(source.fileno())
        opened_identity = {"device": opened.st_dev, "inode": opened.st_ino,
                           "size_bytes": opened.st_size, "mtime_ns": opened.st_mtime_ns,
                           "ctime_ns": opened.st_ctime_ns}
        if _identity_tuple(before) != _identity_tuple(opened_identity):
            raise AssetIntegrityError("E_SOURCE_CHANGED_BEFORE_OPEN")
        while source_bytes < expected_bytes:
            row_offset = source_bytes
            read_limit = min(max_record_bytes + 1, expected_bytes - source_bytes)
            raw_line = source.readline(read_limit)
            if not raw_line:
                break
            if len(raw_line) > max_record_bytes:
                raise AssetIntegrityError("E_RECORD_BYTE_CAP")
            if not raw_line.strip():
                raise AssetIntegrityError("E_BLANK_JSONL_LINE")
            source_digest.update(raw_line)
            source_bytes += len(raw_line)
            source_rows += 1
            raw = _parse_strict_json_line(raw_line)
            row_sha = hashlib.sha256(raw_line).hexdigest()
            try:
                record = adapt_row(raw, row_index=source_rows, row_sha256=row_sha)
            except RowValidationError as error:
                if error.code not in ROW_SCHEMA_CODES:
                    raise RuntimeError("unregistered row schema exception escaped adapter") from error
                entry = _quarantine_entry(source_rows, row_offset, raw_line, error)
                encoded = (json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
                if quarantine_bytes + len(encoded) > max_quarantine_bytes:
                    raise OutputBudgetError("E_QUARANTINE_BYTE_CAP")
                quarantine_sink.write(encoded)
                quarantine_digest.update(encoded)
                quarantine_bytes += len(encoded)
                quarantine_rows += 1
                reason_counts[error.code] += 1
                continue

            encoded = (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            if review_bytes + len(encoded) > max_output_bytes:
                raise OutputBudgetError("E_REVIEW_BYTE_CAP")
            review_sink.write(encoded)
            review_digest.update(encoded)
            review_bytes += len(encoded)
            review_rows += 1
        review_sink.flush()
        os.fsync(review_sink.fileno())
        quarantine_sink.flush()
        os.fsync(quarantine_sink.fileno())

    after = _stat_identity(input_path)
    if _identity_tuple(before) != _identity_tuple(after):
        raise AssetIntegrityError("E_SOURCE_CHANGED_DURING_READ")
    actual_source_sha = source_digest.hexdigest()
    if source_bytes != expected_bytes:
        raise AssetIntegrityError("E_SOURCE_STREAMED_BYTE_COUNT")
    if actual_source_sha != expected_sha256:
        raise AssetIntegrityError("E_SOURCE_SHA256")
    if source_rows == 0:
        raise AssetIntegrityError("E_EMPTY_SOURCE")
    if source_rows != review_rows + quarantine_rows:
        raise AdapterInvariantError("E_ROW_COUNT_INVARIANT")

    review_method = _publish_partial_once(review_partial, output_path)
    quarantine_method = _publish_partial_once(quarantine_partial, quarantine_path)
    adapter_path = Path(__file__).resolve()
    publication_path = Path(publication.__file__).resolve()
    contract_path = Path(validate_record.__code__.co_filename).resolve()
    receipt = {
        "schema_version": 2,
        "status": "ISOLATED_ULTRAIF_V2_REVIEW_CANDIDATE_NOT_TRAINING_RELEASE",
        "release_status": "REVIEW_CANDIDATE_NOT_RELEASED",
        "adapter_version": ADAPTER_VERSION,
        "source": {
            "repo": REPO, "revision": REVISION, "file_commit": FILE_COMMIT,
            "file": SOURCE_FILE, "bytes": source_bytes, "sha256": actual_source_sha,
            "license": LICENSE, "license_url": LICENSE_URL,
            "card_claimed_rows_informational_only": EXPECTED_RECORDS_CLAIMED_BY_CARD,
            "rows_actually_parsed": source_rows,
            "source_rows_read": source_rows,
            "input_read_budget_bytes": expected_bytes,
            "input_bytes_read": source_bytes,
            "full_input_stream_sha256_verified": True,
            "stat_before": before, "stat_after": after,
            "teacher_claim_as_published": TEACHER_CLAIM,
            "exact_teacher_checkpoint_or_row_identity": "not_pinned",
        },
        "counts": {"source_rows_total": source_rows, "review_rows": review_rows,
                   "quarantined_rows": quarantine_rows,
                   "review_plus_quarantine_equals_source": source_rows == review_rows + quarantine_rows,
                   "quarantine_rows_by_reason": dict(sorted(reason_counts.items()))},
        "review_output": {"path": str(output_path), "bytes": review_bytes,
                          "sha256": review_digest.hexdigest(), "publication_method": review_method},
        "quarantine_ledger": {"path": str(quarantine_path), "bytes": quarantine_bytes,
                              "sha256": quarantine_digest.hexdigest(),
                              "publication_method": quarantine_method,
                              "contains_source_content": False},
        "adapter_source": {"path": str(adapter_path), "sha256": _sha256_file(adapter_path)[1],
                           "version": ADAPTER_VERSION},
        "data_contract_source": {"path": str(contract_path), "sha256": _sha256_file(contract_path)[1]},
        "publication_source": {"path": str(publication_path), "sha256": _sha256_file(publication_path)[1],
                               "contract": PUBLICATION_CONTRACT},
        "candidate_policy": {
            "status": "review_only_not_released",
            "diagnostic_packing_status": "requires_explicit_parent_authorization",
            "canonical_alternating_user_first_history_only": True,
            "noncanonical_rows_in_review_output": False,
            "history_target_mask_policy_resolved": False,
            "final_output_only_masking_claimed": False,
            "automatic_rl_reward": "not_emitted",
        },
        "resource_bounds": {
            "max_input_bytes": expected_bytes,
            "max_record_bytes": max_record_bytes, "max_review_output_bytes": max_output_bytes,
            "max_quarantine_bytes": max_quarantine_bytes,
            "source_bytes_read": source_bytes, "source_rows_read": source_rows,
            "review_rows_written": review_rows, "quarantine_rows_written": quarantine_rows,
            "review_output_bytes": review_bytes, "quarantine_ledger_bytes": quarantine_bytes,
        },
    }
    receipt_method = _write_once_json(receipt_path, receipt)
    return {"status": receipt["status"], "receipt": receipt,
            "receipt_path": str(receipt_path), "receipt_publication_method": receipt_method}


def _isolated_cli_path(path: Path, expected_root: Path, label: str) -> Path:
    resolved = path.resolve(strict=False)
    root = expected_root.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ValueError("E_" + label.upper() + "_OUTSIDE_ISOLATED_ROOT")
    return resolved


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quarantine", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    input_root = Path("data/raw/posttrain_research_20261209/raw/ultraif_sft_175k").resolve()
    output_root = Path("data/raw/posttrain_research_20261209/review/ultraif").resolve()
    try:
        source = _isolated_cli_path(args.input, input_root, "input")
        output = _isolated_cli_path(args.output, output_root, "output")
        quarantine = _isolated_cli_path(args.quarantine, output_root, "quarantine")
        receipt = _isolated_cli_path(args.receipt, output_root, "receipt")
    except ValueError as error:
        parser.error(str(error))
    if output.name != "ultraif-review-v2.jsonl" or quarantine.name != "ultraif-quarantine-v2.jsonl":
        parser.error("v2 CLI writes only fresh v2 review and quarantine destinations")
    result = convert_asset(source, output, quarantine, receipt_path=receipt)
    print(json.dumps({"status": result["status"],
        "source_rows_total": result["receipt"]["counts"]["source_rows_total"],
        "review_rows": result["receipt"]["counts"]["review_rows"],
        "quarantined_rows": result["receipt"]["counts"]["quarantined_rows"],
        "receipt_path": result["receipt_path"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

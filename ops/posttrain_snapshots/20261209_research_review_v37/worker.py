"""Read-only, full-stream UltraIF v2 serialized-output budget diagnostic."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any


ROOT = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer")
SOURCE = ROOT / "data/raw/posttrain_research_20261209/raw/ultraif_sft_175k/1c14ef537756de2a41ee75a61c34711719f18d74/UltraIF_llama31_8B_generated_sft_175k.jsonl"
SOURCE_RECEIPT = SOURCE.with_name(SOURCE.name + ".receipt.json")
EXPECTED_SOURCE_BYTES = 503_664_171
EXPECTED_SOURCE_SHA256 = "a79953464e7ccdb8f83ef9b603b87532142f6cbd20c61a4b555c4ce04fe5cc9d"
EXPECTED_SOURCE_RECEIPT_SHA256 = "f24f9940052de3a11d48dac989f335a1668bcae50b8308e874235842fb6e1b0a"
EXPECTED_ADAPTER_SHA256 = "282d701d3f93d5db16e2d8a88428f7df8fd734f7a635867ab3c59dd3a724e501"
EXPECTED_CONTRACT_SHA256 = "ccf17cb82924b1e9114b8305c58b020c3e986d260dbd4778bff91283b7174ca8"
EXPECTED_PUBLISHER_SHA256 = "78fd3417797078b17127b0164bf6f97ec601a2a989b12843831e76ee303c0052"
MAX_INPUT_BYTES = EXPECTED_SOURCE_BYTES
MAX_RECORD_BYTES = 1 << 20
MAX_TOTAL_SERIALIZED_OUTPUT_BYTES = 3 << 30


def file_sha256(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    with Path(path).open("rb") as handle:
        while chunk := handle.read(64 * 1024):
            total += len(chunk)
            digest.update(chunk)
    return total, digest.hexdigest()


def stat_identity(info: os.stat_result) -> dict[str, int]:
    return {"device": info.st_dev, "inode": info.st_ino, "size_bytes": info.st_size,
            "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}


def identity_tuple(info: dict[str, int]) -> tuple[int, ...]:
    return tuple(info[key] for key in ("device", "inode", "size_bytes", "mtime_ns", "ctime_ns"))


def memory_snapshot() -> dict[str, Any]:
    values: dict[str, int] = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                parts = line.split()
                values[parts[0].rstrip(":").lower() + "_bytes"] = int(parts[1]) * 1024
    except OSError:
        values["proc_status_unavailable"] = 1
    usage = resource.getrusage(resource.RUSAGE_SELF)
    values["rusage_maxrss_raw"] = int(usage.ru_maxrss)
    values["rusage_maxrss_unit"] = "KiB on Linux"
    values["rusage_maxrss_bytes"] = int(usage.ru_maxrss * 1024)
    return values


def encoded_line(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def run() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "sft/src"))
    from yuformer_sft import ultraif_research as adapter

    started = time.monotonic()
    memory_before = memory_snapshot()
    worker_bytes, worker_sha = file_sha256(Path(__file__).resolve())
    adapter_path = ROOT / "sft/src/yuformer_sft/ultraif_research.py"
    contract_path = ROOT / "sft/src/yuformer_sft/data_contract.py"
    publisher_path = ROOT / "sft/src/yuformer_sft/publication.py"
    adapter_bytes, adapter_sha = file_sha256(adapter_path)
    contract_bytes, contract_sha = file_sha256(contract_path)
    publisher_bytes, publisher_sha = file_sha256(publisher_path)
    receipt_bytes, receipt_sha = file_sha256(SOURCE_RECEIPT)
    if (adapter_sha != EXPECTED_ADAPTER_SHA256 or contract_sha != EXPECTED_CONTRACT_SHA256
            or publisher_sha != EXPECTED_PUBLISHER_SHA256):
        raise adapter.AssetIntegrityError("E_ADAPTER_SOURCE_PIN")
    if receipt_sha != EXPECTED_SOURCE_RECEIPT_SHA256:
        raise adapter.AssetIntegrityError("E_SOURCE_RECEIPT_PIN")
    asset_receipt = json.loads(SOURCE_RECEIPT.read_text(encoding="utf-8"))
    if (asset_receipt.get("status") != "VERIFIED_DOWNLOAD"
            or asset_receipt.get("bytes") != EXPECTED_SOURCE_BYTES
            or asset_receipt.get("actual_sha256") != EXPECTED_SOURCE_SHA256):
        raise adapter.AssetIntegrityError("E_SOURCE_RECEIPT_CONTENT")
    if adapter.MAX_RECORD_BYTES != MAX_RECORD_BYTES:
        raise adapter.AssetIntegrityError("E_RECORD_LIMIT_PIN")

    if SOURCE.is_symlink() or not SOURCE.is_file():
        raise adapter.AssetIntegrityError("E_SOURCE_NOT_REGULAR_FILE")
    before = stat_identity(SOURCE.stat())
    if before["size_bytes"] != EXPECTED_SOURCE_BYTES:
        raise adapter.AssetIntegrityError("E_SOURCE_SIZE_PIN")

    source_digest = hashlib.sha256()
    review_digest = hashlib.sha256()
    quarantine_digest = hashlib.sha256()
    source_bytes = source_rows = review_rows = quarantine_rows = 0
    review_bytes = quarantine_bytes = 0
    reasons: Counter[str] = Counter()
    descriptor = os.open(SOURCE, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as source:
        opened = stat_identity(os.fstat(source.fileno()))
        if identity_tuple(opened) != identity_tuple(before):
            raise adapter.AssetIntegrityError("E_SOURCE_CHANGED_BEFORE_OPEN")
        while source_bytes < MAX_INPUT_BYTES:
            offset = source_bytes
            raw_line = source.readline(min(MAX_RECORD_BYTES + 1, MAX_INPUT_BYTES - source_bytes))
            if not raw_line:
                break
            if len(raw_line) > MAX_RECORD_BYTES:
                raise adapter.AssetIntegrityError("E_RECORD_BYTE_CAP")
            if not raw_line.strip():
                raise adapter.AssetIntegrityError("E_BLANK_JSONL_LINE")
            source_digest.update(raw_line)
            source_bytes += len(raw_line)
            source_rows += 1
            raw = adapter._parse_strict_json_line(raw_line)
            row_sha = hashlib.sha256(raw_line).hexdigest()
            try:
                record = adapter.adapt_row(raw, row_index=source_rows, row_sha256=row_sha)
            except adapter.RowValidationError as error:
                if error.code not in adapter.ROW_SCHEMA_CODES:
                    raise RuntimeError("E_UNREGISTERED_ROW_VALIDATION_CODE") from error
                encoded = encoded_line(adapter._quarantine_entry(source_rows, offset, raw_line, error))
                quarantine_digest.update(encoded)
                quarantine_bytes += len(encoded)
                quarantine_rows += 1
                reasons[error.code] += 1
            else:
                encoded = encoded_line(record)
                review_digest.update(encoded)
                review_bytes += len(encoded)
                review_rows += 1
            if review_bytes + quarantine_bytes > MAX_TOTAL_SERIALIZED_OUTPUT_BYTES:
                raise adapter.OutputBudgetError("E_DIAGNOSTIC_SERIALIZED_OUTPUT_3GIB_CAP")

        descriptor_after_read = stat_identity(os.fstat(source.fileno()))
    after = stat_identity(SOURCE.stat())
    if identity_tuple(before) != identity_tuple(descriptor_after_read) or identity_tuple(before) != identity_tuple(after):
        raise adapter.AssetIntegrityError("E_SOURCE_CHANGED_DURING_READ")
    source_sha = source_digest.hexdigest()
    if source_bytes != EXPECTED_SOURCE_BYTES:
        raise adapter.AssetIntegrityError("E_SOURCE_STREAMED_BYTE_COUNT")
    if source_sha != EXPECTED_SOURCE_SHA256:
        raise adapter.AssetIntegrityError("E_SOURCE_SHA256")
    if source_rows != review_rows + quarantine_rows:
        raise adapter.AdapterInvariantError("E_SOURCE_REVIEW_QUARANTINE_COUNT")

    return {
        "schema_version": 1,
        "status": "PASS_ULTRAIF_V2_SERIALIZED_OUTPUT_BUDGET_DIAGNOSTIC_ONLY_NOT_WRITTEN",
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "training_release": "NOT_ISSUED",
        "source": {"path": str(SOURCE), "bytes_read": source_bytes, "rows_read": source_rows,
                   "expected_bytes": EXPECTED_SOURCE_BYTES, "sha256": source_sha,
                   "stat_before": before, "stat_after": after,
                   "extra_byte_probe": False},
        "adapter": {"path": str(adapter_path), "sha256": adapter_sha, "bytes": adapter_bytes,
                    "version": adapter.ADAPTER_VERSION,
                    "contract_path": str(contract_path), "contract_sha256": contract_sha,
                    "contract_bytes": contract_bytes,
                    "publisher_path": str(publisher_path), "publisher_sha256": publisher_sha,
                    "publisher_bytes": publisher_bytes,
                    "source_receipt_sha256": receipt_sha, "source_receipt_bytes": receipt_bytes},
        "worker_source": {"path": str(Path(__file__).resolve()), "bytes": worker_bytes,
                          "sha256": worker_sha},
        "counts": {"source_rows_total": source_rows, "review_rows": review_rows,
                   "quarantined_rows": quarantine_rows,
                   "review_plus_quarantine_equals_source": source_rows == review_rows + quarantine_rows,
                   "quarantine_rows_by_reason": dict(sorted(reasons.items()))},
        "serialized_review": {"bytes": review_bytes, "sha256": review_digest.hexdigest()},
        "serialized_quarantine_ledger": {"bytes": quarantine_bytes,
                                         "sha256": quarantine_digest.hexdigest(),
                                         "contains_source_content": False},
        "serialized_total_bytes": review_bytes + quarantine_bytes,
        "max_total_serialized_output_bytes": MAX_TOTAL_SERIALIZED_OUTPUT_BYTES,
        "margin_to_3gib_bytes": MAX_TOTAL_SERIALIZED_OUTPUT_BYTES - review_bytes - quarantine_bytes,
        "serialization_contract": "production json.dumps ensure_ascii=False sort_keys=True separators=(',', ':') plus LF",
        "outputs_written": False,
        "duration_seconds": time.monotonic() - started,
        "worker_memory_before": memory_before,
        "worker_memory_after": memory_snapshot(),
    }


def main() -> int:
    try:
        result = run()
    except BaseException as error:
        if error.__class__.__name__ == "AssetIntegrityError":
            code = str(error)
        elif error.__class__.__name__ == "OutputBudgetError":
            code = str(error)
        else:
            code = "E_UNEXPECTED_" + type(error).__name__
        print(json.dumps({"status": "FAIL_DIAGNOSTIC_NO_OUTPUT_RECEIPT", "error_code": code}, sort_keys=True))
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

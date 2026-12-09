#!/usr/bin/env python3
"""One-pass CSV-only worker consuming a prior code-only AST preflight receipt."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

from profile import (CSV_BYTES, CSV_PATH, CSV_SHA, OUT_PATH, ProfileIntegrityError,
                     build_result_from_preflight, publish_result)


STAGE = Path("/opt/yuformer-build/multi_if_grader_static_profile_v3")
PREFLIGHT_PATH = STAGE / "code_preflight.json"
PREFLIGHT_STATUS_PATH = STAGE / "code_preflight_status.json"
EXPECTED_PREFLIGHT_FILE_SHA = "311efdc2c6812c596d4a64fa47c97da39bfad98e2a16bb78c58b4f584d9a005d"
EXPECTED_PREFLIGHT_STATUS_SHA = "596ccd96520eefe19a8685c545f9aaa01fab9d586db2463684fe5da9d4c97fb5"
EXPECTED_CODE_SOURCE_SHA = "61a56d4510a0b8cbacc511d50d4707d20ff72e521d02e29a2898dec69a5507b2"
MAX_CSV_FIELD_CHARS = 1 << 20
MAX_CSV_ROW_BYTES = 2 << 20


def stat_identity(path: Path) -> dict[str, int]:
    value = path.stat()
    return {key: int(getattr(value, key)) for key in
            ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}


def load_preflight() -> dict:
    raw = PREFLIGHT_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_PREFLIGHT_FILE_SHA:
        raise ProfileIntegrityError("E_PREFLIGHT_FILE_SHA")
    status_raw = PREFLIGHT_STATUS_PATH.read_bytes()
    if hashlib.sha256(status_raw).hexdigest() != EXPECTED_PREFLIGHT_STATUS_SHA:
        raise ProfileIntegrityError("E_PREFLIGHT_STATUS_SHA")
    receipt = json.loads(raw)
    status = json.loads(status_raw)
    claimed = receipt.get("preflight_sha256")
    unsigned = dict(receipt)
    unsigned.pop("preflight_sha256", None)
    canonical = hashlib.sha256(json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                                          separators=(",", ":")).encode("utf-8")).hexdigest()
    if claimed != canonical or status.get("status") != "PASS_STATIC_AST_PREFLIGHT_ONLY_NO_CSV_READ":
        raise ProfileIntegrityError("E_PREFLIGHT_CANONICAL_STATUS")
    if status.get("code_source_sha256") != EXPECTED_CODE_SOURCE_SHA:
        raise ProfileIntegrityError("E_PREFLIGHT_SOURCE_PIN")
    if status.get("preflight_checks", {}).get("csv_opened_or_read") is not False:
        raise ProfileIntegrityError("E_PREFLIGHT_CSV_SCOPE")
    if receipt.get("source", {}).get("sha256") != EXPECTED_CODE_SOURCE_SHA:
        raise ProfileIntegrityError("E_PREFLIGHT_CODE_SHA")
    if receipt.get("static_profile", {}).get("registry") is None:
        raise ProfileIntegrityError("E_PREFLIGHT_PROFILE_MISSING")
    return receipt


def read_csv_once() -> tuple[bytes, str, dict, dict, int]:
    before = stat_identity(CSV_PATH)
    if before["st_size"] != CSV_BYTES:
        raise ProfileIntegrityError("E_CSV_SIZE_PIN")
    digest = hashlib.sha256()
    chunks = []
    total = 0
    with CSV_PATH.open("rb") as source:
        while total < CSV_BYTES:
            block = source.read(min(1 << 20, CSV_BYTES - total))
            if not block:
                break
            total += len(block)
            digest.update(block)
            chunks.append(block)
        descriptor_after = stat_identity(Path(f"/proc/self/fd/{source.fileno()}"))
    after = stat_identity(CSV_PATH)
    actual_sha = digest.hexdigest()
    if total != CSV_BYTES or actual_sha != CSV_SHA:
        raise ProfileIntegrityError("E_CSV_BYTES_OR_SHA")
    if before != after or before != descriptor_after:
        raise ProfileIntegrityError("E_CSV_CHANGED_DURING_READ")
    return b"".join(chunks), actual_sha, before, after, total


def main() -> int:
    try:
        if OUT_PATH.exists():
            raise ProfileIntegrityError("E_OUTPUT_EXISTS_NO_RETRY")
        # Fail on preflight identity/shape before opening the CSV source.
        preflight = load_preflight()
        csv_bytes, csv_sha, before, after, read_bytes = read_csv_once()
        result = build_result_from_preflight(csv_bytes, preflight, csv_sha256=csv_sha)
        result["source_stats"] = {
            "csv": {"path": str(CSV_PATH), "bytes_read": read_bytes, "sha256": csv_sha,
                    "stat_before": before, "stat_after": after},
            "grader_source": preflight["source"],
            "code_preflight": {"path": str(PREFLIGHT_PATH), "sha256": EXPECTED_PREFLIGHT_FILE_SHA,
                               "canonical_sha256": preflight["preflight_sha256"],
                               "status_path": str(PREFLIGHT_STATUS_PATH),
                               "status_sha256": EXPECTED_PREFLIGHT_STATUS_SHA},
        }
        output_bytes, output_sha = publish_result(OUT_PATH, result)
    except ProfileIntegrityError as exc:
        print(json.dumps({"status": "FAIL_INPUT_OR_PROFILE", "reason": str(exc),
                          "csv_opened_or_read": "read_bytes" in locals()}, sort_keys=True), flush=True)
        return 1
    except Exception as exc:
        print(json.dumps({"status": "FAIL_UNEXPECTED", "exception_type": type(exc).__name__,
                          "csv_opened_or_read": "read_bytes" in locals()}, sort_keys=True), flush=True)
        return 2
    print(json.dumps({"status": result["status"], "rows": result["input_profile"]["rows"],
                      "constraints_total": result["input_profile"]["constraints_total"],
                      "csv_bytes_read": read_bytes, "csv_sha256": csv_sha,
                      "output_bytes": output_bytes, "output_sha256": output_sha,
                      "csv_opened_or_read": True}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

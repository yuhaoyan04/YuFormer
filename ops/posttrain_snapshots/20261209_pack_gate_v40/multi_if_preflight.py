#!/usr/bin/env python3
"""Read only the pinned grader source and write a static AST preflight receipt."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

from profile import CODE_BYTES, CODE_PATH, CODE_SHA, ProfileIntegrityError, static_code_profile


STAGE = Path("/opt/yuformer-build/multi_if_grader_static_profile_v3")
PROFILE_PATH = STAGE / "code_preflight.json"
STATUS_PATH = STAGE / "code_preflight_status.json"
MAX_CODE_BYTES = 256 << 10
MAX_PREFLIGHT_BYTES = 1 << 20


def stat_identity(path: Path) -> dict[str, int]:
    value = path.stat()
    return {key: int(getattr(value, key)) for key in
            ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}


def _write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _canonical_sha(value: dict) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def main() -> int:
    if PROFILE_PATH.exists() or STATUS_PATH.exists():
        print(json.dumps({"status": "FAIL_OUTPUT_EXISTS_NO_RETRY"}, sort_keys=True), flush=True)
        return 3
    if CODE_BYTES > MAX_CODE_BYTES:
        print(json.dumps({"status": "FAIL_CODE_READ_CAP"}, sort_keys=True), flush=True)
        return 1
    try:
        before = stat_identity(CODE_PATH)
        if before["st_size"] != CODE_BYTES:
            raise ProfileIntegrityError("E_CODE_SIZE_PIN")
        digest = hashlib.sha256()
        chunks = []
        total = 0
        with CODE_PATH.open("rb") as source:
            while total < CODE_BYTES:
                block = source.read(min(1 << 16, CODE_BYTES - total))
                if not block:
                    break
                total += len(block)
                digest.update(block)
                chunks.append(block)
            descriptor_after = stat_identity(Path(f"/proc/self/fd/{source.fileno()}"))
        after = stat_identity(CODE_PATH)
        code_sha = digest.hexdigest()
        if total != CODE_BYTES or code_sha != CODE_SHA:
            raise ProfileIntegrityError("E_CODE_BYTES_OR_SHA")
        if before != after or before != descriptor_after:
            raise ProfileIntegrityError("E_CODE_CHANGED_DURING_PREFLIGHT")
        code = b"".join(chunks)
        static = static_code_profile(code, source_sha256=code_sha)
        unresolved = sorted(name for name, signature in static["checker_methods"].items() if signature is None)
        if unresolved:
            raise ProfileIntegrityError("E_UNRESOLVED_CHECKER_BUILD_DESCRIPTION")
        if not static["registry"] or not static["language_code_keys"]:
            raise ProfileIntegrityError("E_EMPTY_REGISTRY_OR_LANGUAGE_CODES")
        language_checker = static["response_language_checker"]
        language_sig = static["response_language_build_description_signature"]
        if not language_checker or not language_sig:
            raise ProfileIntegrityError("E_RESPONSE_LANGUAGE_SIGNATURE")
        if ("language" not in language_sig["accepted_keyword_names"]
                and not language_sig["has_var_keyword"]):
            raise ProfileIntegrityError("E_RESPONSE_LANGUAGE_KWARG_NOT_ACCEPTED")
        code_profile = {
            "status": "PASS_STATIC_AST_PREFLIGHT_ONLY_NO_CSV_READ",
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            "source": {"path": str(CODE_PATH), "bytes": total, "sha256": code_sha,
                       "stat_before": before, "stat_after": after,
                       "revision": "1cdb53ed18499ad729e0766e5d3099dd5344406f"},
            "static_profile": static,
            "preflight_checks": {
                "registry_entries": len(static["registry"]),
                "checker_classes": len(static["checker_methods"]),
                "checker_signatures_all_resolved": True,
                "language_codes_container": static["language_code_container"],
                "response_language_checker": language_checker,
                "response_language_signature": language_sig,
                "zh_in_language_codes": "zh" in static["language_code_keys"],
                "zh_cn_in_language_codes": "zh-cn" in static["language_code_keys"],
                "upstream_code_imported_or_executed": False,
                "csv_opened_or_read": False,
                "grader_calls": 0,
                "dependencies_installed": False,
            },
        }
        code_profile["preflight_sha256"] = _canonical_sha(code_profile)
        payload = (json.dumps(code_profile, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        if len(payload) > MAX_PREFLIGHT_BYTES:
            raise ProfileIntegrityError("E_PREFLIGHT_OUTPUT_CAP")
        _write_once(PROFILE_PATH, payload)
        status = {
            "status": code_profile["status"], "checked_at": code_profile["checked_at"],
            "code_source_bytes_read": total, "code_source_sha256": code_sha,
            "code_preflight_path": str(PROFILE_PATH), "code_preflight_bytes": len(payload),
            "code_preflight_file_sha256": hashlib.sha256(payload).hexdigest(),
            "code_preflight_canonical_sha256": code_profile["preflight_sha256"],
            "preflight_checks": code_profile["preflight_checks"],
        }
        _write_once(STATUS_PATH, (json.dumps(status, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    except ProfileIntegrityError as exc:
        failure = {"status": "FAIL_STATIC_AST_PREFLIGHT", "reason": str(exc),
                   "csv_opened_or_read": False, "code_bytes_read": locals().get("total", 0)}
        print(json.dumps(failure, sort_keys=True), flush=True)
        return 1
    except Exception as exc:
        failure = {"status": "FAIL_STATIC_AST_PREFLIGHT_UNEXPECTED", "exception_type": type(exc).__name__,
                   "csv_opened_or_read": False, "code_bytes_read": locals().get("total", 0)}
        print(json.dumps(failure, sort_keys=True), flush=True)
        return 2
    print(json.dumps({"status": status["status"], "code_bytes_read": total,
                      "code_sha256": code_sha, "code_preflight_bytes": len(payload),
                      "code_preflight_sha256": status["code_preflight_file_sha256"],
                      "csv_opened_or_read": False, "registry_entries": len(static["registry"]),
                      "checker_classes": len(static["checker_methods"])}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

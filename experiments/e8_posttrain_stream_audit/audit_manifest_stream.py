#!/usr/bin/env python3
"""Bounded stdlib aggregate audit of explicitly granted JSONL files.

This is a root-local candidate audit, not a release issuer. It reads only files
enumerated in the pinned manifest. Each input is opened once without following symlinks, hashed, rewound on that
same descriptor, parsed once while hashing the second-pass raw bytes, and checked
against the granted digest before the row stream is accepted. SQLite is an autocommit, disposable scratch store. No row text, sample ID,
manifest locator, or input digest is written to the aggregate report.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
from pathlib import PurePosixPath
import re
import resource
import sqlite3
import stat
import struct
import sys
import unicodedata

MAX_MANIFEST_BYTES = 512 << 10
MAX_REPORT_BYTES = 512 << 10
MAX_INPUT_SPAN_BYTES = 32 << 30
MAX_HASH_PLUS_PARSE_BYTES = (64 << 30) + (1 << 20)
MAX_LINE_BYTES = 8 << 20
MAX_FILES = 4096
MAX_ROWS = 2_000_000
MAX_JSON_NODES = 100_000
MAX_JSON_DEPTH = 64
SQLITE_HEAP_LIMIT_BYTES = 8 << 20
SQLITE_CACHE_KIB = 512
MAX_SCRATCH_DB_BYTES = 2 << 30
MAX_SOURCES = 256
MAX_COHORTS = 2048
SQLITE_PROGRESS_OPCODES = 100_000
IN_CREATE = 0x00000100
IN_DELETE = 0x00000200
IN_MOVED_FROM = 0x00000040
IN_MOVED_TO = 0x00000080
IN_Q_OVERFLOW = 0x00004000
INOTIFY_NAME_EVENT_MASK = IN_CREATE | IN_DELETE | IN_MOVED_FROM | IN_MOVED_TO
EXPECTED_PYTHON_VERSION = "3.10.12"
EXPECTED_SQLITE_VERSION = "3.37.2"
CURATED_SCHEMA_PATH = "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/sft/schemas/posttrain_curated.schema.json"
CURATED_SCHEMA_BYTES = 5139
CURATED_SCHEMA_SHA256 = "eee8125e790d9109587c3f601d8dc2e5a36877aa7ed9af720941f28ca8a84cc2"
CHUNK_BYTES = 64 << 10
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REVISION = re.compile(r"^[0-9a-fA-F]{40,64}$")
STATUS_LABELS = {
    "NOT_LOCALLY_VERIFIED", "FINAL_INTEGER_MATCH_ONLY", "GRADER_BLOCKED",
    "BUDGET_EXHAUSTED", "CORRECT", "INCORRECT_OR_FORMAT",
    "ALL_DECLARED_TESTS_PASS", "INFRA_BUDGET_EXHAUSTED", "INFRA_ERROR",
    "INCORRECT_OUTPUT", "PASS_GOLD_AND_THREE_NEGATIVE_CONTROLS",
}
TASK_LABELS = {"instruction", "reasoning", "math", "code", "science"}
LANGUAGE_LABELS = {"zh", "en_or_other"}
SPLIT_LABELS = {"train", "validation", "test"}
USE_LABELS = {"sft", "sft_math", "sft_code", "sft_bilingual", "rl_math", "rl_code", "review_only"}
DECISION_LABELS = {"candidate", "review", "drop"}

TOKEN_BINS = (
    (0, 0, "0"), (1, 128, "1-128"), (129, 256, "129-256"),
    (257, 512, "257-512"), (513, 1024, "513-1024"),
    (1025, 2048, "1025-2048"), (2049, 4096, "2049-4096"),
    (4097, 8192, "4097-8192"), (8193, 16384, "8193-16384"),
    (16385, 32768, "16385-32768"), (32769, None, "32769+"),
)
QUANTILES = (("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99))
STATUS_FIELDS = (
    ("answer_verification", ("quality", "answer_verification")),
    ("verifier_status", ("verifier", "status")),
    ("calibration_status", ("reward_contract", "calibration", "status")),
    ("reward_status", ("reward_status",)),
    ("grader_status", ("grader_status",)),
)


class AuditError(ValueError):
    """Fail-closed audit error. Messages intentionally omit input locators/data."""


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AuditError("duplicate_json_key")
        result[key] = value
    return result


def _constant(_value):
    raise AuditError("nonfinite_json_constant")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise AuditError("nonfinite_json_number")
    return number


def _loads(raw):
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                           parse_constant=_constant, parse_float=_finite_float)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise AuditError("invalid_or_overdeep_json") from exc
    stack = [(value, 1)]
    nodes = 0
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if nodes > MAX_JSON_NODES or depth > MAX_JSON_DEPTH:
            raise AuditError("json_shape_budget_exceeded")
        if isinstance(item, dict):
            stack.extend((x, depth + 1) for pair in item.items() for x in pair)
        elif isinstance(item, list):
            stack.extend((x, depth + 1) for x in item)
    return value


def _identity(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_nlink, st.st_size,
            st.st_mtime_ns, st.st_ctime_ns)


def _parts(path_text):
    if not isinstance(path_text, str) or not path_text.startswith("/"):
        raise AuditError("path_must_be_absolute")
    path = PurePosixPath(path_text)
    if str(path) != path_text or any(part in ("", ".", "..") for part in path.parts[1:]):
        raise AuditError("path_must_be_normalized")
    parts = path.parts[1:]
    if not parts:
        raise AuditError("path_must_name_file")
    return parts


def _open_parent(path_text):
    parts = _parts(path_text)
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise AuditError("platform_no_nofollow_directory_support")
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd, parts[-1]
    except BaseException:
        os.close(fd)
        raise


def _open_regular(path_text, max_bytes):
    parent_fd, name = _open_parent(path_text)
    fd = None
    try:
        before_path = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISREG(before_path.st_mode) or before_path.st_nlink != 1:
            raise AuditError("input_not_single_link_regular_file")
        if before_path.st_size < 0 or before_path.st_size > max_bytes:
            raise AuditError("input_extent_exceeds_grant")
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
                     dir_fd=parent_fd)
        before_fd = os.fstat(fd)
        if not stat.S_ISREG(before_fd.st_mode) or _identity(before_fd) != _identity(before_path):
            raise AuditError("input_changed_during_open")
        return fd, parent_fd, name, _identity(before_fd)
    except BaseException:
        if fd is not None:
            os.close(fd)
        os.close(parent_fd)
        raise


def _stable(fd, parent_fd, name, admitted):
    try:
        current_fd = os.fstat(fd)
        current_path = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise AuditError("input_path_changed") from exc
    if (_identity(current_fd) != admitted or _identity(current_path) != admitted
            or not stat.S_ISREG(current_fd.st_mode) or current_fd.st_nlink != 1):
        raise AuditError("input_identity_changed_during_read")


def _read_manifest(path, expected_sha256):
    if not isinstance(expected_sha256, str) or not HEX64.fullmatch(expected_sha256):
        raise AuditError("manifest_sha256_required")
    fd, parent_fd, name, admitted = _open_regular(path, MAX_MANIFEST_BYTES)
    try:
        digest = hashlib.sha256()
        chunks = []
        total = 0
        while total < admitted[4]:
            block = os.read(fd, min(CHUNK_BYTES, admitted[4] - total))
            if not block:
                raise AuditError("short_manifest_read")
            chunks.append(block)
            digest.update(block)
            total += len(block)
        if total != admitted[4] or digest.hexdigest() != expected_sha256:
            raise AuditError("manifest_digest_or_size_mismatch")
        _stable(fd, parent_fd, name, admitted)
        value = _loads(b"".join(chunks))
        _stable(fd, parent_fd, name, admitted)
        return value, total
    finally:
        os.close(fd)
        os.close(parent_fd)


def _read_pinned_schema(grant):
    fd, parent_fd, name, admitted = _open_regular(grant["path"], MAX_MANIFEST_BYTES)
    try:
        if admitted[4] != grant["bytes"]:
            raise AuditError("curated_schema_size_mismatch")
        digest = hashlib.sha256()
        chunks = []
        total = 0
        while total < grant["bytes"]:
            block = os.read(fd, min(CHUNK_BYTES, grant["bytes"] - total))
            if not block:
                raise AuditError("short_curated_schema_read")
            digest.update(block)
            chunks.append(block)
            total += len(block)
        if digest.hexdigest() != grant["sha256"]:
            raise AuditError("curated_schema_digest_mismatch")
        _stable(fd, parent_fd, name, admitted)
        schema = _loads(b"".join(chunks))
        _validate_schema_definition(schema)
        _stable(fd, parent_fd, name, admitted)
        return schema
    finally:
        os.close(fd)
        os.close(parent_fd)


SCHEMA_KEYWORDS = {"$id", "$schema", "title", "type", "properties", "required", "items",
                   "minItems", "enum", "const", "pattern", "minimum", "minLength"}


def _validate_schema_definition(node):
    if type(node) is not dict or set(node) - SCHEMA_KEYWORDS:
        raise AuditError("curated_schema_uses_unsupported_keyword")
    if node.get("$schema") not in (None, "https://json-schema.org/draft/2020-12/schema"):
        raise AuditError("curated_schema_draft_unsupported")
    kind = node.get("type")
    if kind is not None and kind not in {"object", "array", "string", "integer", "number", "boolean"}:
        raise AuditError("curated_schema_type_unsupported")
    props = node.get("properties", {})
    if type(props) is not dict:
        raise AuditError("curated_schema_properties_invalid")
    for child in props.values():
        _validate_schema_definition(child)
    if "items" in node:
        _validate_schema_definition(node["items"])
    if "required" in node and (type(node["required"]) is not list
                               or any(type(item) is not str for item in node["required"])):
        raise AuditError("curated_schema_required_invalid")
    if "enum" in node and type(node["enum"]) is not list:
        raise AuditError("curated_schema_enum_invalid")
    if "pattern" in node:
        if type(node["pattern"]) is not str:
            raise AuditError("curated_schema_pattern_invalid")
        try:
            re.compile(node["pattern"])
        except re.error as exc:
            raise AuditError("curated_schema_pattern_invalid") from exc
    for key in ("minimum", "minLength", "minItems"):
        if key in node and (type(node[key]) not in (int, float) or not math.isfinite(node[key])):
            raise AuditError("curated_schema_bound_invalid")


def _schema_valid(instance, schema):
    kind = schema.get("type")
    if kind == "object" and type(instance) is not dict:
        return False
    if kind == "array" and type(instance) is not list:
        return False
    if kind == "string" and type(instance) is not str:
        return False
    if kind == "integer":
        if type(instance) is int:
            pass
        elif type(instance) is float and math.isfinite(instance) and instance.is_integer():
            pass
        else:
            return False
    if kind == "number" and (type(instance) not in (int, float) or not math.isfinite(instance)):
        return False
    if kind == "boolean" and type(instance) is not bool:
        return False
    if "const" in schema and instance != schema["const"]:
        return False
    if "enum" in schema and instance not in schema["enum"]:
        return False
    if "minimum" in schema and (type(instance) not in (int, float) or isinstance(instance, bool)
                                 or instance < schema["minimum"]):
        return False
    if "minLength" in schema and (not isinstance(instance, str) or len(instance) < schema["minLength"]):
        return False
    if "pattern" in schema and (not isinstance(instance, str)
                                or re.search(schema["pattern"], instance) is None):
        return False
    if "minItems" in schema and (not isinstance(instance, list) or len(instance) < schema["minItems"]):
        return False
    if isinstance(instance, dict):
        if any(name not in instance for name in schema.get("required", [])):
            return False
        for name, child_schema in schema.get("properties", {}).items():
            if name in instance and not _schema_valid(instance[name], child_schema):
                return False
    if isinstance(instance, list) and "items" in schema:
        if any(not _schema_valid(item, schema["items"]) for item in instance):
            return False
    return True


def _int(value, name, minimum=1, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise AuditError("invalid_manifest_" + name)
    return value


def _validate_manifest(value, manifest_bytes):
    optional = {"drop_input_cache_after_audit"}
    required = {"schema_version", "disposable_db_no_resume", "no_transactions_durability_required",
                "schema", "output_path", "max_output_bytes", "scratch_dir_path", "scratch_db_path",
                "max_scratch_db_bytes", "max_sources", "max_cohorts", "max_input_bytes",
                "max_total_read_bytes", "max_total_rows", "max_line_bytes", "files"}
    if (type(value) is not dict or not required.issubset(value)
            or set(value) - required - optional):
        raise AuditError("manifest_fields_mismatch")
    drop_input_cache = value.get("drop_input_cache_after_audit", False)
    if type(drop_input_cache) is not bool:
        raise AuditError("invalid_manifest_drop_input_cache_after_audit")
    if value["schema_version"] != "yuformer-stream-audit-manifest-v5":
        raise AuditError("manifest_schema_unsupported")
    if value["disposable_db_no_resume"] is not True or value["no_transactions_durability_required"] is not True:
        raise AuditError("manifest_disposable_sqlite_contract_required")
    schema = value["schema"]
    if type(schema) is not dict or set(schema) != {"path", "sha256", "bytes"}:
        raise AuditError("schema_grant_fields_mismatch")
    if schema["path"] != CURATED_SCHEMA_PATH:
        raise AuditError("curated_schema_path_mismatch")
    if type(schema["sha256"]) is not str or not HEX64.fullmatch(schema["sha256"]):
        raise AuditError("curated_schema_sha256_invalid")
    schema_bytes = _int(schema["bytes"], "schema_bytes", maximum=MAX_MANIFEST_BYTES)
    if schema_bytes != CURATED_SCHEMA_BYTES or schema["sha256"] != CURATED_SCHEMA_SHA256:
        raise AuditError("curated_schema_source_pin_mismatch")
    for name in ("output_path", "scratch_dir_path", "scratch_db_path"):
        _parts(value[name])
    output_path = value["output_path"]
    scratch_dir = value["scratch_dir_path"]
    scratch_path = value["scratch_db_path"]
    if output_path == scratch_path or output_path == scratch_dir or scratch_path == scratch_dir:
        raise AuditError("manifest_output_paths_must_differ")
    if PurePosixPath(scratch_path).parent != PurePosixPath(scratch_dir):
        raise AuditError("scratch_db_must_be_direct_child_of_granted_scratch_directory")
    if output_path.startswith(scratch_dir.rstrip("/") + "/"):
        raise AuditError("aggregate_output_cannot_be_inside_scratch_directory")
    max_output = _int(value["max_output_bytes"], "max_output_bytes", maximum=MAX_REPORT_BYTES)
    max_scratch = _int(value["max_scratch_db_bytes"], "max_scratch_db_bytes",
                       minimum=4096, maximum=MAX_SCRATCH_DB_BYTES)
    max_sources = _int(value["max_sources"], "max_sources", maximum=MAX_SOURCES)
    max_cohorts = _int(value["max_cohorts"], "max_cohorts", maximum=MAX_COHORTS)
    max_input = _int(value["max_input_bytes"], "max_input_bytes", maximum=MAX_INPUT_SPAN_BYTES)
    max_read = _int(value["max_total_read_bytes"], "max_total_read_bytes",
                    maximum=MAX_HASH_PLUS_PARSE_BYTES)
    max_rows = _int(value["max_total_rows"], "max_total_rows", maximum=MAX_ROWS)
    line_cap = _int(value["max_line_bytes"], "max_line_bytes", maximum=MAX_LINE_BYTES)
    files = value["files"]
    if type(files) is not list or not files or len(files) > MAX_FILES:
        raise AuditError("manifest_file_roster_invalid")
    paths = {schema["path"]}
    extents = 0
    rows = 0
    normalized = []
    for grant in files:
        if type(grant) is not dict or set(grant) != {"path", "sha256", "bytes", "rows"}:
            raise AuditError("file_grant_fields_mismatch")
        _parts(grant["path"])
        if grant["path"] in paths:
            raise AuditError("duplicate_file_path")
        if (grant["path"] in {output_path, scratch_path, scratch_dir}
                or grant["path"].startswith(scratch_dir.rstrip("/") + "/")):
            raise AuditError("input_path_overlaps_output_or_scratch")
        paths.add(grant["path"])
        if type(grant["sha256"]) is not str or not HEX64.fullmatch(grant["sha256"]):
            raise AuditError("file_sha256_invalid")
        size = _int(grant["bytes"], "file_bytes", maximum=max_input)
        row_count = _int(grant["rows"], "file_rows", maximum=max_rows)
        extents += size
        rows += row_count
        if extents > max_input or rows > max_rows:
            raise AuditError("manifest_aggregate_grant_exceeded")
        normalized.append(grant)
    required_read = 2 * extents + manifest_bytes + schema_bytes
    if required_read > max_read:
        raise AuditError("manifest_hash_plus_parse_grant_too_small")
    return {"schema": schema, "schema_bytes": schema_bytes,
            "output_path": output_path, "max_output_bytes": max_output,
            "scratch_dir_path": scratch_dir, "scratch_db_path": scratch_path,
            "max_scratch_db_bytes": max_scratch, "max_sources": max_sources,
            "max_cohorts": max_cohorts, "drop_input_cache_after_audit": drop_input_cache,
            "max_input_bytes": max_input,
            "max_total_read_bytes": max_read, "max_total_rows": max_rows,
            "max_line_bytes": line_cap, "files": normalized,
            "expected_input_bytes": extents, "expected_rows": rows,
            "required_read_bytes": required_read, "manifest_bytes": manifest_bytes}


def _enum_category(value, allowed, missing="__MISSING__"):
    if not isinstance(value, str) or not value:
        return missing
    return value if value in allowed else "__OTHER__"


def _status_category(value):
    if not isinstance(value, str) or not value:
        return "__MISSING__"
    return value if value in STATUS_LABELS else "__OTHER_STATUS__"


def _nonempty_utf8(value):
    if not isinstance(value, str) or not value:
        return False
    try:
        value.encode("utf-8")
        return True
    except UnicodeError:
        return False


def _path_value(obj, path):
    for key in path:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def _nonnegative_reported(value):
    if type(value) is int and value >= 0:
        return value
    if type(value) is float and math.isfinite(value) and value.is_integer() and value >= 0:
        return int(value)
    return None


def _canonical_prompt(messages):
    if not isinstance(messages, list):
        return None
    parts = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user"):
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append([message["role"], " ".join(unicodedata.normalize("NFKC", content).split())])
    if not any(part[1] for part in parts):
        return None
    raw = json.dumps(parts, ensure_ascii=True, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _minimal_tool_contract(messages):
    """Minimal status only; deliberately not the complete data_contract contract."""
    if not isinstance(messages, list):
        return False, 0, 0
    pending = set()
    seen = set()
    calls_seen = responses = 0
    try:
        for message in messages:
            if not isinstance(message, dict):
                return False, calls_seen, responses
            role = message.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                return False, calls_seen, responses
            calls = message.get("tool_calls", [])
            if "tool_calls" in message and not isinstance(calls, list):
                return False, calls_seen, responses
            if role != "assistant" and calls:
                return False, calls_seen, responses
            if calls:
                if not isinstance(calls, list):
                    return False, calls_seen, responses
                for call in calls:
                    calls_seen += 1
                    if not isinstance(call, dict):
                        return False, calls_seen, responses
                    call_id = call.get("id")
                    fn = call.get("function")
                    if (not isinstance(call_id, str) or not call_id or call_id in seen
                            or not isinstance(fn, dict) or not isinstance(fn.get("name"), str)
                            or not fn["name"]):
                        return False, calls_seen, responses
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = _loads(args.encode("utf-8"))
                        except (AuditError, UnicodeEncodeError):
                            return False, calls_seen, responses
                    if not isinstance(args, dict):
                        return False, calls_seen, responses
                    seen.add(call_id)
                    pending.add(call_id)
            if role == "tool":
                call_id = message.get("tool_call_id")
                if not isinstance(call_id, str) or call_id not in pending:
                    return False, calls_seen, responses
                pending.remove(call_id)
                responses += 1
        return not pending, calls_seen, responses
    except (TypeError, ValueError):
        return False, calls_seen, responses


def _record_projection(record, schema):
    valid = isinstance(record, dict)
    if not valid:
        record = {}
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    quality = metadata.get("quality") if isinstance(metadata.get("quality"), dict) else {}
    use = _enum_category(metadata.get("use"), USE_LABELS)
    branch = "rl" if use.startswith("rl_") else ("sft" if use.startswith("sft") else "other")
    messages = record.get("messages")
    assistant_turns = empty_content = empty_reasoning = empty_untrained_assistant = 0
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            assistant_turns += 1
            content = message.get("content")
            reasoning = message.get("reasoning_content")
            content_empty = not isinstance(content, str) or not content.strip()
            reasoning_empty = not isinstance(reasoning, str) or not reasoning.strip()
            empty_content += int(content_empty)
            empty_reasoning += int(reasoning_empty)
            empty_untrained_assistant += int(content_empty and reasoning_empty and not message.get("tool_calls"))
    tool_ok, tool_calls, tool_responses = _minimal_tool_contract(messages)
    sid = record.get("sample_id")
    sid_key = hashlib.sha256(sid.encode("utf-8")).hexdigest() if _nonempty_utf8(sid) else None
    content_raw = json.dumps(record, ensure_ascii=True, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
    content_key = hashlib.sha256(content_raw).hexdigest()
    revision = record.get("source_revision")
    license_text = record.get("license")
    license_unknown = (not isinstance(license_text, str) or not license_text.strip()
                       or license_text.upper().startswith("UNKNOWN"))
    fields = {
        "source": (hashlib.sha256(metadata.get("source_id", record.get("source")).encode("utf-8")).hexdigest()
                   if _nonempty_utf8(metadata.get("source_id", record.get("source"))) else "__MISSING_SOURCE__"),
        "task": _enum_category(metadata.get("task"), TASK_LABELS),
        "language": _enum_category(metadata.get("language"), LANGUAGE_LABELS),
        "split": _enum_category(record.get("split"), SPLIT_LABELS),
        "use": use,
        "branch": branch,
        "decision": _enum_category(quality.get("decision"), DECISION_LABELS),
    }
    statuses = [_status_category(_path_value(metadata, path)) for _name, path in STATUS_FIELDS]
    return {
        "record": record, "valid_object": valid, "sid_key": sid_key,
        "content_key": content_key, "prompt_key": _canonical_prompt(messages),
        "fields": fields, "token_count": _nonnegative_reported(metadata.get("token_count")),
        "targets": _nonnegative_reported(metadata.get("assistant_target_tokens")),
        "assistant_turns": assistant_turns, "empty_content": empty_content,
        "empty_reasoning": empty_reasoning, "empty_untrained": empty_untrained_assistant,
        "tool_ok": tool_ok, "tool_calls": tool_calls, "tool_responses": tool_responses,
        "unknown_license": int(license_unknown),
        "revision_shape_40_64_hex": int(isinstance(revision, str) and bool(REVISION.fullmatch(revision))),
        "statuses": statuses, "schema_invalid": int(not _schema_valid(record, schema)),
    }


def _schema_minimal_invalid(record):
    """Supplementary field/role check; not the full message-state contract."""
    if not isinstance(record, dict):
        return True
    if any(not _nonempty_utf8(record.get(key))
           for key in ("sample_id", "source", "source_revision", "license")):
        return True
    if record.get("split") not in {"train", "validation", "test"}:
        return True
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        return True
    if not isinstance(record.get("messages"), list) or not record["messages"]:
        return True
    allowed_roles = {"system", "user", "assistant", "tool"}
    for message in record["messages"]:
        if (not isinstance(message, dict) or message.get("role") not in allowed_roles
                or not isinstance(message.get("content"), str)):
            return True
    return False


def _temp_store_compile_mode(compile_options, effective_temp_store):
    matches = [item for item in compile_options if isinstance(item, str) and item.startswith("TEMP_STORE=")]
    if len(matches) != 1 or not re.fullmatch(r"TEMP_STORE=[0-3]", matches[0]):
        raise AuditError("sqlite_temp_store_compile_mode_unknown")
    mode = int(matches[0].split("=", 1)[1])
    if mode == 0 or type(effective_temp_store) is not int or effective_temp_store != 2:
        raise AuditError("sqlite_memory_temp_store_policy_unavailable")
    return mode


def _sqlite_authorizer(action, arg1, arg2, database, trigger):
    if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _summary_plan_sql():
    statements = [
        "SELECT DISTINCT source FROM records ORDER BY source",
        "SELECT source,task,language,split,use_name,count(*) FROM records GROUP BY source,task,language,split,use_name ORDER BY 1,2,3,4,5",
        "SELECT DISTINCT source,task,language,split,use_name FROM records ORDER BY 1,2,3,4,5",
        "SELECT source FROM records GROUP BY source ORDER BY source",
        "SELECT source,task,language,split,use_name FROM records GROUP BY source,task,language,split,use_name ORDER BY 1,2,3,4,5",
        "SELECT token_count FROM records WHERE source=? AND task=? AND language=? AND split=? AND use_name=? AND token_count IS NOT NULL ORDER BY token_count",
        "SELECT targets FROM records WHERE source=? AND task=? AND language=? AND split=? AND use_name=? AND targets IS NOT NULL ORDER BY targets",
        "SELECT count(*) FROM (SELECT sid FROM records WHERE sid IS NOT NULL GROUP BY sid HAVING count(*)>1 AND min(content)=max(content))",
        "SELECT count(*) FROM (SELECT sid FROM records WHERE sid IS NOT NULL GROUP BY sid HAVING min(content)<>max(content))",
        "SELECT count(*) FROM (SELECT sid FROM records WHERE sid IS NOT NULL GROUP BY sid HAVING min(split)<>max(split))",
        "SELECT count(*) FROM (SELECT prompt FROM records WHERE prompt IS NOT NULL GROUP BY prompt HAVING count(*)>1)",
        "SELECT count(*) FROM (SELECT prompt FROM records WHERE prompt IS NOT NULL GROUP BY prompt HAVING sum(split='train')>0 AND sum(split IN ('validation','test'))>0)",
        "SELECT count(*) FROM (SELECT prompt FROM records WHERE prompt IS NOT NULL AND split='train' GROUP BY prompt HAVING sum(branch='sft')>0 AND sum(branch='rl')>0)",
    ]
    for column in ("decision", "answer_verification", "verifier_status", "calibration_status", "reward_status", "grader_status"):
        statements.append("SELECT " + column + ",count(*) FROM records GROUP BY " + column + " ORDER BY 1")
    return statements


def _validate_summary_query_plans(db):
    checked = 0
    for sql in _summary_plan_sql():
        params = ("", "", "", "", "") if "?" in sql else ()
        for row in db.execute("EXPLAIN QUERY PLAN " + sql, params):
            detail = str(row[3]).upper()
            if "USE TEMP B-TREE" in detail or "USE TEMP INDEX" in detail:
                raise AuditError("summary_query_requires_temp_sort_or_index")
        checked += 1
    return checked


def _create_db(path, limits, progress_callback=None):
    if platform.python_version() != EXPECTED_PYTHON_VERSION:
        raise AuditError("python_runtime_version_mismatch")
    if sqlite3.sqlite_version != EXPECTED_SQLITE_VERSION:
        raise AuditError("sqlite_runtime_version_mismatch")
    db = sqlite3.connect(path, isolation_level=None)
    try:
        if progress_callback is not None:
            db.set_progress_handler(progress_callback, SQLITE_PROGRESS_OPCODES)
        if not hasattr(db, "enable_load_extension"):
            raise AuditError("sqlite_extension_disable_unavailable")
        db.enable_load_extension(False)
        db.set_authorizer(_sqlite_authorizer)
        db.execute("PRAGMA page_size=4096")
        mode = db.execute("PRAGMA journal_mode=OFF").fetchone()
        if not mode or str(mode[0]).lower() != "off":
            raise AuditError("sqlite_off_journal_mode_unavailable")
        db.execute("PRAGMA synchronous=OFF")
        synchronous = db.execute("PRAGMA synchronous").fetchone()
        if not synchronous or synchronous[0] != 0:
            raise AuditError("sqlite_synchronous_off_unavailable")
        db.execute("PRAGMA cache_size=-" + str(SQLITE_CACHE_KIB))
        cache_size = db.execute("PRAGMA cache_size").fetchone()
        if not cache_size or cache_size[0] != -SQLITE_CACHE_KIB:
            raise AuditError("sqlite_cache_size_unavailable")
        db.execute("PRAGMA threads=0")
        threads = db.execute("PRAGMA threads").fetchone()
        if not threads or threads[0] != 0:
            raise AuditError("sqlite_worker_threads_unavailable")
        db.execute("PRAGMA temp_store=MEMORY")
        temp_store = db.execute("PRAGMA temp_store").fetchone()
        compile_options = [row[0] for row in db.execute("PRAGMA compile_options")]
        temp_mode = _temp_store_compile_mode(compile_options, temp_store[0] if temp_store else None)
        db.execute("PRAGMA automatic_index=OFF")
        autoindex = db.execute("PRAGMA automatic_index").fetchone()
        if not autoindex or autoindex[0] != 0:
            raise AuditError("sqlite_automatic_index_not_disabled")
        db.execute("PRAGMA trusted_schema=OFF")
        trusted_schema = db.execute("PRAGMA trusted_schema").fetchone()
        if not trusted_schema or trusted_schema[0] != 0:
            raise AuditError("sqlite_trusted_schema_off_unavailable")
        page_size = db.execute("PRAGMA page_size").fetchone()
        if not page_size or page_size[0] != 4096:
            raise AuditError("sqlite_page_size_unavailable")
        page_limit = limits["max_scratch_db_bytes"] // 4096
        db.execute("PRAGMA max_page_count=" + str(page_limit))
        actual_page_limit = db.execute("PRAGMA max_page_count").fetchone()
        if not actual_page_limit or actual_page_limit[0] > page_limit:
            raise AuditError("sqlite_max_page_count_unavailable")
        db.executescript("""
        CREATE TABLE records (
          sid TEXT, content TEXT NOT NULL, prompt TEXT,
          source TEXT NOT NULL, task TEXT NOT NULL, language TEXT NOT NULL,
          split TEXT NOT NULL, use_name TEXT NOT NULL, branch TEXT NOT NULL,
          decision TEXT NOT NULL, token_count INTEGER, targets INTEGER,
          assistant_turns INTEGER NOT NULL, empty_content INTEGER NOT NULL,
          empty_reasoning INTEGER NOT NULL, empty_untrained INTEGER NOT NULL,
          tool_ok INTEGER NOT NULL, tool_calls INTEGER NOT NULL,
          tool_responses INTEGER NOT NULL, unknown_license INTEGER NOT NULL,
          revision_shape_40_64_hex INTEGER NOT NULL, schema_minimal_invalid INTEGER NOT NULL,
          curated_schema_invalid INTEGER NOT NULL,
          answer_verification TEXT NOT NULL, verifier_status TEXT NOT NULL,
          calibration_status TEXT NOT NULL, reward_status TEXT NOT NULL,
          grader_status TEXT NOT NULL
        );
        CREATE INDEX id_index ON records(sid, content);
        CREATE INDEX prompt_index ON records(prompt, split, branch);
        CREATE INDEX cohort_index ON records(source, task, language, split, use_name);
        CREATE INDEX cohort_token_index ON records(source, task, language, split, use_name, token_count);
        CREATE INDEX cohort_target_index ON records(source, task, language, split, use_name, targets);
        CREATE INDEX decision_index ON records(decision);
        CREATE INDEX answer_verification_index ON records(answer_verification);
        CREATE INDEX verifier_status_index ON records(verifier_status);
        CREATE INDEX calibration_status_index ON records(calibration_status);
        CREATE INDEX reward_status_index ON records(reward_status);
        CREATE INDEX grader_status_index ON records(grader_status);
        """)
        _check_db_size(path, limits["max_scratch_db_bytes"])
        compile_temp = [x for x in compile_options if x.startswith("TEMP_STORE=")][0]
        heap_limit = db.execute("PRAGMA hard_heap_limit").fetchone()
        if not heap_limit or type(heap_limit[0]) is not int or heap_limit[0] <= 0:
            raise AuditError("sqlite_hard_heap_limit_unavailable")
        runtime_policy = {
            "python_version": platform.python_version(),
            "sqlite_version": sqlite3.sqlite_version,
            "sqlite_source_id": db.execute("SELECT sqlite_source_id()").fetchone()[0],
            "sqlite_compile_temp_store": compile_temp,
            "temp_store_effective": temp_store[0],
            "journal_mode": str(mode[0]).lower(),
            "synchronous": synchronous[0], "threads": threads[0],
            "automatic_index": autoindex[0], "trusted_schema": trusted_schema[0],
            "cache_size_kib": SQLITE_CACHE_KIB,
            "page_size": page_size[0], "max_page_count": actual_page_limit[0],
            "sqlite_hard_heap_limit_bytes": heap_limit[0],
            "effective_file_size_limit_bytes": limits.get("effective_file_size_limit_bytes"),
            "sqlite_temp_storage_policy": "MEMORY_MODE_VERIFIED_RUNTIME_NOT_RELEASE_CERTIFICATION",
            "sqlite_temp_file_event_monitor": "OWN_SCRATCH_DIRECTORY_INOTIFY_NO_NAME_EVENTS",
            "sqlite_temp_directory_policy": "SQLITE_TMPDIR_OWN_SCRATCH_DIRECTORY",
            "connection_setlimit_available": hasattr(db, "setlimit"),
            "query_plan_guard": "NO_TEMP_BTREE_PLANS_REQUIRED",
            "transaction_policy": "AUTOCOMMIT_DISPOSABLE_SCRATCH_NO_RESUME",
            "attach_detach_denied": True, "extensions_disabled": True,
        }
        return db, runtime_policy
    except BaseException:
        db.close()
        raise


def _check_db_size(path, max_bytes):
    st = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > max_bytes:
        raise AuditError("sqlite_scratch_budget_exceeded")


def _create_temp_directory(path):
    parent_fd, name = _open_parent(path)
    created = False
    try:
        os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        created = True
        dir_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        st = os.fstat(dir_fd)
        path_st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != (path_st.st_dev, path_st.st_ino):
            os.close(dir_fd)
            raise AuditError("owned_temp_directory_open_mismatch")
        return parent_fd, name, dir_fd, (st.st_dev, st.st_ino)
    except BaseException:
        if created:
            try:
                os.rmdir(name, dir_fd=parent_fd)
            except OSError:
                pass
        os.close(parent_fd)
        raise


def _remove_owned_scratch_directory(parent_fd, name, dir_fd, admitted_dir_inode,
                                    scratch_name, admitted_db_identity):
    try:
        st = os.fstat(dir_fd)
        path_st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (not stat.S_ISDIR(st.st_mode) or not stat.S_ISDIR(path_st.st_mode)
                or (st.st_dev, st.st_ino) != admitted_dir_inode
                or (path_st.st_dev, path_st.st_ino) != admitted_dir_inode):
            raise AuditError("owned_scratch_directory_changed_before_cleanup")
        children = os.listdir(dir_fd)
        if children:
            if children != [scratch_name]:
                raise AuditError("unexpected_entry_in_owned_scratch_directory")
            child_st = os.stat(scratch_name, dir_fd=dir_fd, follow_symlinks=False)
            if (not stat.S_ISREG(child_st.st_mode) or child_st.st_nlink != 1
                    or (child_st.st_dev, child_st.st_ino) != admitted_db_identity):
                raise AuditError("owned_scratch_database_identity_changed")
            os.unlink(scratch_name, dir_fd=dir_fd)
        os.close(dir_fd)
        os.rmdir(name, dir_fd=parent_fd)
        os.close(parent_fd)
    except BaseException:
        try:
            os.close(dir_fd)
        except OSError:
            pass
        try:
            os.close(parent_fd)
        except OSError:
            pass
        raise


def _create_scratch_at(dir_fd, name):
    if "/" in name or name in ("", ".", ".."):
        raise AuditError("scratch_basename_invalid")
    fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW |
                 getattr(os, "O_CLOEXEC", 0), 0o600, dir_fd=dir_fd)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        os.close(fd)
        os.unlink(name, dir_fd=dir_fd)
        raise AuditError("scratch_not_regular")
    return fd


def _iter_granted_lines(fd, extent, line_cap, budget, read_cap, digest):
    """Read exact granted bytes in bounded chunks; no raw FileIO.readline loop."""
    remaining = extent
    pending = bytearray()
    while remaining:
        block = os.read(fd, min(CHUNK_BYTES, remaining))
        if not block:
            raise AuditError("short_input_parse_read")
        remaining -= len(block)
        budget["read_bytes"] += len(block)
        if budget["read_bytes"] > read_cap:
            raise AuditError("aggregate_read_budget_exceeded")
        digest.update(block)
        offset = 0
        while offset < len(block):
            newline = block.find(b"\n", offset)
            stop = len(block) if newline < 0 else newline + 1
            if len(pending) + stop - offset > line_cap:
                raise AuditError("line_byte_budget_exceeded")
            pending.extend(block[offset:stop])
            if newline >= 0:
                yield bytes(pending)
                pending.clear()
            offset = stop
    if pending:
        raise AuditError("truncated_or_unterminated_jsonl_line")


def _scan_file(grant, limits, db, budget, schema):
    fd, parent_fd, name, admitted = _open_regular(grant["path"], grant["bytes"])
    try:
        if admitted[4] != grant["bytes"]:
            raise AuditError("input_size_differs_from_grant")
        digest = hashlib.sha256()
        hashed = 0
        while hashed < grant["bytes"]:
            block = os.read(fd, min(CHUNK_BYTES, grant["bytes"] - hashed))
            if not block:
                raise AuditError("short_input_hash_read")
            hashed += len(block)
            budget["read_bytes"] += len(block)
            if budget["read_bytes"] > limits["max_total_read_bytes"]:
                raise AuditError("aggregate_read_budget_exceeded")
            digest.update(block)
        if digest.hexdigest() != grant["sha256"]:
            raise AuditError("input_digest_mismatch")
        _stable(fd, parent_fd, name, admitted)
        _after_hash()
        os.lseek(fd, 0, os.SEEK_SET)
        parsed = parsed_bytes = 0
        second_digest = hashlib.sha256()
        for raw in _iter_granted_lines(fd, grant["bytes"], limits["max_line_bytes"],
                                       budget, limits["max_total_read_bytes"], second_digest):
            parsed_bytes += len(raw)
            line = raw[:-1]
            if not line:
                raise AuditError("blank_jsonl_line")
            record = _loads(line)
            projected = _record_projection(record, schema)
            fields = projected["fields"]
            statuses = projected["statuses"]
            db.execute("INSERT INTO records VALUES(" + ",".join("?" for _ in range(28)) + ")", (
                projected["sid_key"], projected["content_key"], projected["prompt_key"],
                fields["source"], fields["task"], fields["language"], fields["split"],
                fields["use"], fields["branch"], fields["decision"],
                projected["token_count"], projected["targets"], projected["assistant_turns"],
                projected["empty_content"], projected["empty_reasoning"], projected["empty_untrained"],
                int(projected["tool_ok"]), projected["tool_calls"], projected["tool_responses"],
                projected["unknown_license"], projected["revision_shape_40_64_hex"],
                int(_schema_minimal_invalid(record)), projected["schema_invalid"], *statuses,
            ))
            parsed += 1
            budget["rows"] += 1
            if parsed > grant["rows"] or budget["rows"] > limits["max_total_rows"]:
                raise AuditError("row_budget_exceeded")
        if parsed != grant["rows"]:
            raise AuditError("row_count_differs_from_grant")
        if parsed_bytes != grant["bytes"]:
            raise AuditError("parse_byte_count_differs_from_grant")
        if second_digest.hexdigest() != grant["sha256"]:
            raise AuditError("input_second_pass_digest_mismatch")
        _stable(fd, parent_fd, name, admitted)
        advice = budget.setdefault("input_cache_advice", {
            "requested": limits["drop_input_cache_after_audit"], "calls": 0,
            "bytes_requested": 0, "reclamation_verified": False})
        if limits["drop_input_cache_after_audit"]:
            if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
                raise AuditError("posix_fadvise_dontneed_unavailable")
            offset = 0
            block_bytes = 1 << 20
            while offset < grant["bytes"]:
                length = min(block_bytes, grant["bytes"] - offset)
                result = os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
                if result not in (None, 0):
                    raise AuditError("posix_fadvise_dontneed_failed")
                advice["calls"] += 1
                advice["bytes_requested"] += length
                offset += length
            _stable(fd, parent_fd, name, admitted)
        return parsed, hashed
    finally:
        os.close(fd)
        os.close(parent_fd)


def _after_hash():
    """Race-test seam; no-op in production."""


def _table_counts(db, sql, params=()):
    return [list(row) for row in db.execute(sql, params)]


def _quantiles(db, group, column):
    where = "source=? AND task=? AND language=? AND split=? AND use_name=? AND " + column + " IS NOT NULL"
    n = db.execute("SELECT count(*) FROM records WHERE " + where, group).fetchone()[0]
    if not n:
        return {"count": 0, "quantiles": {}, "max": None}
    ranks = {name: max(0, math.ceil(n * q) - 1) for name, q in QUANTILES}
    wanted = set(ranks.values()) | {n - 1}
    found = {}
    for i, row in enumerate(db.execute(
            "SELECT " + column + " FROM records WHERE " + where + " ORDER BY " + column, group)):
        if i in wanted:
            for name, rank in ranks.items():
                if i == rank:
                    found[name] = row[0]
            if i == n - 1:
                maximum = row[0]
    return {"count": n, "quantiles": found, "max": maximum}


def _length_summary(db, column, source_aliases):
    groups = db.execute("SELECT DISTINCT source,task,language,split,use_name FROM records ORDER BY 1,2,3,4,5")
    output = []
    for group in groups:
        group = tuple(group)
        counts = [0] * len(TOKEN_BINS)
        where = "source=? AND task=? AND language=? AND split=? AND use_name=? AND " + column + " IS NOT NULL"
        for (value,) in db.execute("SELECT " + column + " FROM records WHERE " + where, group):
            for i, (low, high, _label) in enumerate(TOKEN_BINS):
                if value >= low and (high is None or value <= high):
                    counts[i] += 1
                    break
        quantile = _quantiles(db, group, column)
        output.append({"source": source_aliases[group[0]], "task": group[1], "language": group[2],
                       "split": group[3], "use": group[4], "count": quantile["count"],
                       "bins": {TOKEN_BINS[i][2]: counts[i] for i in range(len(counts))},
                       "quantile_kind": "exact_nearest_rank_of_reported_metadata_not_retokenized",
                       "quantiles": quantile["quantiles"], "max": quantile["max"]})
    return output


def _count_rows_up_to(db, sql, cap, error_code):
    count = 0
    for _row in db.execute(sql):
        count += 1
        if count > cap:
            raise AuditError(error_code)
    return count


def _summary(db, limits, budget, files_scanned, runtime_policy):
    source_count = _count_rows_up_to(db, "SELECT source FROM records GROUP BY source ORDER BY source",
                                     limits["max_sources"], "summary_source_count_cap_exceeded")
    cohort_count = _count_rows_up_to(db,
        "SELECT source,task,language,split,use_name FROM records GROUP BY source,task,language,split,use_name ORDER BY 1,2,3,4,5",
        limits["max_cohorts"], "summary_cohort_count_cap_exceeded")
    source_aliases = {row[0]: "source_%08d" % (index + 1)
                      for index, row in enumerate(db.execute("SELECT DISTINCT source FROM records ORDER BY source"))}
    count_groups = _table_counts(db, """
        SELECT source,task,language,split,use_name,count(*) FROM records
        GROUP BY source,task,language,split,use_name ORDER BY 1,2,3,4,5
    """)
    grouped = [{"source": source_aliases[x[0]], "task": x[1], "language": x[2], "split": x[3],
                "use": x[4], "count": x[5]} for x in count_groups]
    distribution = {}
    for column, label in (("decision", "review_drop_decision"), ("answer_verification", "answer_verification"),
                          ("verifier_status", "verifier_status"), ("calibration_status", "calibration_status"),
                          ("reward_status", "reward_status"), ("grader_status", "grader_status")):
        distribution[label] = [{"value": row[0], "count": row[1]} for row in db.execute(
            "SELECT " + column + ",count(*) FROM records GROUP BY " + column + " ORDER BY 1")]
    scalars = {}
    for name, expr in (
        ("records", "count(*)"), ("minimal_contract_invalid", "sum(schema_minimal_invalid)"),
        ("curated_schema_invalid", "sum(curated_schema_invalid)"),
        ("unknown_or_empty_license", "sum(unknown_license)"),
        ("revision_shape_40_64_hex", "sum(revision_shape_40_64_hex)"),
        ("assistant_turns", "sum(assistant_turns)"), ("empty_assistant_content_turns", "sum(empty_content)"),
        ("records_without_assistant_turns", "sum(case when assistant_turns=0 then 1 else 0 end)"),
        ("empty_assistant_reasoning_turns", "sum(empty_reasoning)"),
        ("assistant_turns_empty_content_and_reasoning_without_tool_calls", "sum(empty_untrained)"),
        ("tool_contract_minimal_valid_records", "sum(tool_ok)"),
        ("tool_contract_minimal_invalid_records", "sum(1-tool_ok)"),
        ("tool_calls", "sum(tool_calls)"), ("tool_responses", "sum(tool_responses)"),
        ("reported_token_count_valid_integer", "sum(token_count is not null)"),
        ("reported_token_count_missing_or_invalid", "sum(token_count is null)"),
        ("reported_assistant_target_tokens_valid_integer", "sum(targets is not null)"),
        ("reported_assistant_target_tokens_missing_or_invalid", "sum(targets is null)"),
    ):
        scalars[name] = db.execute("SELECT " + expr + " FROM records").fetchone()[0] or 0
    duplicate_metrics = {
        "repeated_sample_id_groups_same_content": db.execute("SELECT count(*) FROM (SELECT sid FROM records WHERE sid IS NOT NULL GROUP BY sid HAVING count(*)>1 AND min(content)=max(content))").fetchone()[0],
        "repeated_sample_id_groups_different_content": db.execute("SELECT count(*) FROM (SELECT sid FROM records WHERE sid IS NOT NULL GROUP BY sid HAVING min(content)<>max(content))").fetchone()[0],
        "sample_id_groups_crossing_splits": db.execute("SELECT count(*) FROM (SELECT sid FROM records WHERE sid IS NOT NULL GROUP BY sid HAVING min(split)<>max(split))").fetchone()[0],
        "canonical_prompt_groups_repeated": db.execute("SELECT count(*) FROM (SELECT prompt FROM records WHERE prompt IS NOT NULL GROUP BY prompt HAVING count(*)>1)").fetchone()[0],
        "canonical_prompt_groups_crossing_train_and_heldout": db.execute("SELECT count(*) FROM (SELECT prompt FROM records WHERE prompt IS NOT NULL GROUP BY prompt HAVING sum(split='train')>0 AND sum(split IN ('validation','test'))>0)").fetchone()[0],
        "canonical_prompt_groups_crossing_sft_and_rl_train": db.execute("SELECT count(*) FROM (SELECT prompt FROM records WHERE prompt IS NOT NULL AND split='train' GROUP BY prompt HAVING sum(branch='sft')>0 AND sum(branch='rl')>0)").fetchone()[0],
    }
    status_coverage = {}
    total = scalars["records"]
    for name, column in (("answer_verification", "answer_verification"), ("verifier_status", "verifier_status"),
                         ("calibration_status", "calibration_status"), ("reward_status", "reward_status"),
                         ("grader_status", "grader_status")):
        missing = db.execute("SELECT count(*) FROM records WHERE " + column + "='__MISSING__'").fetchone()[0]
        status_coverage[name] = {"records_with_status": total - missing, "records_missing_status": missing,
                                 "values": distribution[name]}
    return {
        "schema_version": "yuformer-stream-quality-aggregate-v3",
        "status": "COMPLETED_MECHANICAL_AGGREGATE_TEMP_MEMORY_POLICY_VERIFIED_NOT_DATA_RELEASE",
        "input_authority": "root_local_manifest_only_not_production_issuer",
        "record_contract_scope": "minimal_roles_and_tool_state_checks_plus_pinned_curated_json_schema",
        "curated_schema_scope": "posttrain_curated_schema_supported_keyword_interpreter_fails_closed_on_unsupported_keyword",
        "length_semantics": "reported_metadata_only_no_retokenization",
        "quantile_definition": "exact_nearest_rank_over_present_reported_integer_values",
        "counts": {"input_files": files_scanned, "input_rows": budget["rows"],
                   "input_bytes": budget["input_bytes"], "bytes_read_hash_plus_parse": budget["read_bytes"]},
        "grant_ceilings": {"max_input_bytes": limits["max_input_bytes"],
                           "max_total_read_bytes": limits["max_total_read_bytes"],
                           "max_total_rows": limits["max_total_rows"],
                           "max_line_bytes": limits["max_line_bytes"],
                           "max_output_bytes": limits["max_output_bytes"],
                           "max_scratch_db_bytes": limits["max_scratch_db_bytes"],
                           "max_sources": limits["max_sources"], "max_cohorts": limits["max_cohorts"],
                           "sqlite_cache_bytes": SQLITE_CACHE_KIB * 1024,
                           "sqlite_process_heap_limit_bytes": SQLITE_HEAP_LIMIT_BYTES},
        "cohort_counts": grouped,
        "reported_token_count_lengths": _length_summary(db, "token_count", source_aliases),
        "reported_assistant_target_token_lengths": _length_summary(db, "targets", source_aliases),
        "quality_counts": scalars,
        "duplicate_and_isolation_counts": duplicate_metrics,
        "review_drop_distribution": distribution["review_drop_decision"],
        "verifier_reward_status_coverage": status_coverage,
        "sqlite_runtime_policy": runtime_policy,
        "input_cache_advice": budget.get("input_cache_advice", {
            "requested": limits["drop_input_cache_after_audit"], "calls": 0,
            "bytes_requested": 0, "reclamation_verified": False}),
        "status_distributions": distribution,
        "limitations": [
            "Aggregate counters are mechanical and do not certify semantic quality, source rights, or release.",
            "Canonical prompt grouping is NFKC plus whitespace normalization over system/user messages; paraphrases are not detected.",
            "Reported token counts are not recomputed with a tokenizer; assistant-only mask correctness is not verified.",
            "Revision shape is checked, not that a revision resolves to immutable upstream bytes.",
            "The pinned curated schema is checked, but the auxiliary tool-state check is not the full yuformer_sft.data_contract.",
            "Verifier status presence is not verifier correctness or STEM coverage adequacy.",
            "SQLite temp memory policy was checked against this pinned runtime; this report is mechanical-only and is not a release certification.",
        ],
    }


def _validate_new_destination(path):
    parent_fd, name = _open_parent(path)
    try:
        try:
            os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return parent_fd, name
        raise AuditError("output_or_scratch_must_be_new")
    except BaseException:
        os.close(parent_fd)
        raise


def _write_new(path, payload):
    parent_fd, name = _validate_new_destination(path)
    fd = None
    created = False
    try:
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW |
                     getattr(os, "O_CLOEXEC", 0), 0o600, dir_fd=parent_fd)
        created = True
        view = memoryview(payload)
        written = 0
        while written < len(view):
            amount = os.write(fd, view[written:])
            if amount <= 0:
                raise AuditError("short_output_write")
            written += amount
        os.fsync(fd)
    except BaseException:
        if created:
            try:
                os.unlink(name, dir_fd=parent_fd)
            except OSError:
                pass
        raise
    finally:
        if fd is not None:
            os.close(fd)
        os.close(parent_fd)


def _create_temp_event_monitor(directory_path):
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        init = libc.inotify_init1
        init.argtypes = [ctypes.c_int]
        init.restype = ctypes.c_int
        add_watch = libc.inotify_add_watch
        add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        add_watch.restype = ctypes.c_int
    except (AttributeError, OSError) as exc:
        raise AuditError("scratch_directory_inotify_unavailable") from exc
    fd = init(os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    if fd < 0:
        raise AuditError("scratch_directory_inotify_unavailable")
    watch = add_watch(fd, os.fsencode(directory_path), INOTIFY_NAME_EVENT_MASK)
    if watch < 0:
        os.close(fd)
        raise AuditError("scratch_directory_inotify_watch_unavailable")
    return fd, libc, watch


def _drain_temp_event_monitor(fd):
    seen = 0
    while True:
        try:
            block = os.read(fd, 65536)
        except BlockingIOError:
            break
        if not block:
            break
        offset = 0
        while offset < len(block):
            if len(block) - offset < 16:
                raise AuditError("scratch_directory_inotify_event_truncated")
            _watch, mask, _cookie, name_bytes = struct.unpack_from("=iIII", block, offset)
            offset += 16
            if name_bytes > len(block) - offset:
                raise AuditError("scratch_directory_inotify_event_truncated")
            offset += name_bytes
            seen += 1
            if mask & IN_Q_OVERFLOW:
                raise AuditError("scratch_directory_inotify_queue_overflow")
            if mask & INOTIFY_NAME_EVENT_MASK:
                raise AuditError("sqlite_scratch_directory_file_event")
    return seen


def _scratch_directory_progress_guard(dir_fd, scratch_name, event_fd):
    try:
        if os.listdir(dir_fd) != [scratch_name]:
            return 1
        _drain_temp_event_monitor(event_fd)
        return 0
    except (OSError, AuditError):
        return 1


def _encode_bounded(result, max_bytes):
    encoder = json.JSONEncoder(ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload = bytearray()
    for piece in encoder.iterencode(result):
        encoded = piece.encode("ascii")
        if len(payload) + len(encoded) + 1 > max_bytes:
            raise AuditError("aggregate_report_size_budget_exceeded")
        payload.extend(encoded)
    payload.extend(b"\n")
    return bytes(payload)


def run(manifest_path, manifest_sha256, output_path, scratch_path, *, standalone_cli=False):
    """Standalone worker; unsafe scratch writes are disposable and never resumed."""
    manifest, manifest_bytes = _read_manifest(manifest_path, manifest_sha256)
    limits = _validate_manifest(manifest, manifest_bytes)
    if not standalone_cli:
        raise AuditError("standalone_cli_required_for_process_sqlite_policy")
    limits["effective_file_size_limit_bytes"] = _set_file_size_limit(
        max(limits["max_scratch_db_bytes"], limits["max_output_bytes"]))
    if output_path != limits["output_path"] or scratch_path != limits["scratch_db_path"]:
        raise AuditError("cli_paths_differ_from_manifest_grants")
    for grant in limits["files"]:
        parent_fd, name = _open_parent(grant["path"])
        try:
            st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size != grant["bytes"]:
                raise AuditError("input_preflight_failed")
        finally:
            os.close(parent_fd)
    output_parent, _output_name = _validate_new_destination(output_path)
    os.close(output_parent)
    scratch_parent, scratch_dir_name = _validate_new_destination(limits["scratch_dir_path"])
    os.close(scratch_parent)
    scratch_name = PurePosixPath(scratch_path).name
    schema = _read_pinned_schema(limits["schema"])
    db = None
    scratch_created = False
    scratch_parent_fd = scratch_dir_fd = None
    scratch_dir_inode = None
    scratch_db_identity = None
    event_monitor_fd = None
    event_monitor_libc = None
    event_monitor_watch = None
    try:
        scratch_parent_fd, scratch_dir_name, scratch_dir_fd, scratch_dir_inode = _create_temp_directory(limits["scratch_dir_path"])
        scratch_created = True
        scratch_fd = _create_scratch_at(scratch_dir_fd, scratch_name)
        scratch_st = os.fstat(scratch_fd)
        scratch_db_identity = (scratch_st.st_dev, scratch_st.st_ino)
        os.close(scratch_fd)
        os.environ["SQLITE_TMPDIR"] = limits["scratch_dir_path"]
        event_monitor_fd, event_monitor_libc, event_monitor_watch = _create_temp_event_monitor(limits["scratch_dir_path"])
        _drain_temp_event_monitor(event_monitor_fd)
        progress_guard = lambda: _scratch_directory_progress_guard(scratch_dir_fd, scratch_name, event_monitor_fd)
        db, runtime_policy = _create_db(scratch_path, limits, progress_callback=progress_guard)
        current_scratch = os.stat(scratch_path, follow_symlinks=False)
        if (current_scratch.st_dev, current_scratch.st_ino) != scratch_db_identity:
            raise AuditError("scratch_database_path_identity_changed")
        _drain_temp_event_monitor(event_monitor_fd)
        budget = {"read_bytes": limits["manifest_bytes"] + limits["schema_bytes"],
                  "input_bytes": 0, "rows": 0}
        for grant in limits["files"]:
            _parsed, hashed = _scan_file(grant, limits, db, budget, schema)
            budget["input_bytes"] += hashed
            if budget["input_bytes"] > limits["max_input_bytes"]:
                raise AuditError("input_span_budget_exceeded")
            _check_db_size(scratch_path, limits["max_scratch_db_bytes"])
            _drain_temp_event_monitor(event_monitor_fd)
        if budget["rows"] != limits["expected_rows"] or budget["input_bytes"] != limits["expected_input_bytes"]:
            raise AuditError("manifest_aggregate_count_mismatch")
        runtime_policy["summary_query_plans_checked"] = _validate_summary_query_plans(db)
        result = _summary(db, limits, budget, len(limits["files"]), runtime_policy)
        payload = _encode_bounded(result, limits["max_output_bytes"])
        _drain_temp_event_monitor(event_monitor_fd)
        db.set_progress_handler(None, 0)
        db.close()
        db = None
        _drain_temp_event_monitor(event_monitor_fd)
        _check_db_size(scratch_path, limits["max_scratch_db_bytes"])
        _remove_owned_scratch_directory(scratch_parent_fd, scratch_dir_name, scratch_dir_fd,
                                        scratch_dir_inode, scratch_name, scratch_db_identity)
        scratch_created = False
        scratch_parent_fd = scratch_dir_fd = None
        _write_new(output_path, payload)
        return result
    finally:
        if db is not None:
            db.close()
        if event_monitor_fd is not None:
            try:
                _drain_temp_event_monitor(event_monitor_fd)
            except BaseException:
                pass
            os.close(event_monitor_fd)
        if scratch_created:
            try:
                _remove_owned_scratch_directory(scratch_parent_fd, scratch_dir_name, scratch_dir_fd,
                                                scratch_dir_inode, scratch_name, scratch_db_identity)
            except BaseException:
                pass


def _set_file_size_limit(max_file_bytes):
    """Apply a per-file fence in the standalone child; this is not aggregate quota."""
    current_soft, current_hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    ceilings = [max_file_bytes]
    if current_soft != resource.RLIM_INFINITY:
        ceilings.append(current_soft)
    if current_hard != resource.RLIM_INFINITY:
        ceilings.append(current_hard)
    target = min(ceilings)
    resource.setrlimit(resource.RLIMIT_FSIZE, (target, current_hard))
    return target


def _set_cli_sqlite_heap_limit():
    """Limit SQLite only in the standalone CLI process; never on module import."""
    db = sqlite3.connect(":memory:")
    try:
        current = db.execute("PRAGMA hard_heap_limit").fetchone()
        if not current or type(current[0]) is not int or current[0] < 0:
            raise AuditError("sqlite_hard_heap_limit_unavailable")
        target = min(current[0], SQLITE_HEAP_LIMIT_BYTES) if current[0] else SQLITE_HEAP_LIMIT_BYTES
        limited = db.execute("PRAGMA hard_heap_limit=" + str(target)).fetchone()
        if not limited or limited[0] != target:
            raise AuditError("sqlite_hard_heap_limit_unavailable")
    finally:
        db.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scratch", required=True)
    args = parser.parse_args(argv)
    try:
        _set_cli_sqlite_heap_limit()
        result = run(args.manifest, args.manifest_sha256, args.out, args.scratch, standalone_cli=True)
    except (AuditError, OSError, sqlite3.Error, UnicodeError, OverflowError, RecursionError) as exc:
        # No file path or row content is sent to stdout/stderr.
        code = str(exc) if isinstance(exc, AuditError) else "io_or_sqlite_error"
        print(json.dumps({"status": "INCOMPLETE_NO_REPORT", "error": code}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps({"status": result["status"], "rows": result["counts"]["input_rows"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

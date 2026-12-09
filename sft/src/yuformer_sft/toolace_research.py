"""Isolated ToolACE source adapter; every emitted row remains review-only.

This module never executes a tool or claims that simulated observations are true.
Source call IDs are absent in the upstream ``from/value`` examples; any IDs added
here are deterministic adapter IDs, explicitly recorded as derived provenance.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterator

from yuformer_sft.data_contract import validate_record
from yuformer_sft.publication import publish_partial_once


REPO = "Team-ACE/ToolACE"
REVISION = "6bda777c88d21e5a204703c1ee45597a8fa4f734"
SOURCE_FILE = "data.json"
SOURCE_SHA256 = "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e"
SOURCE_BYTES = 37154735
LICENSE = "Apache-2.0"
LICENSE_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
MAX_RECORD_BYTES = 2 * 1024 * 1024
MAX_OUTPUT_BYTES = 2 * SOURCE_BYTES + 1024 * 1024
PUBLICATION_CONTRACT = "yuformer-cooperative-write-once-flock-v1"
ROLE_MAP = {"user": "user", "assistant": "assistant", "tool": "tool"}
SAFE_PARAM = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class AssetIntegrityError(Exception):
    """Fail-fast source JSON corruption; never classify it as row review."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _reject_json_constant(_token: str) -> None:
    raise AssetIntegrityError("E_JSON_NONFINITE_NUMBER")


def _finite_json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise AssetIntegrityError("E_JSON_NONFINITE_NUMBER")
    return value


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AssetIntegrityError("E_JSON_DUPLICATE_OBJECT_KEY")
        result[key] = value
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _review_receipt_path(output_path: Path, receipt_path: Path | None) -> Path:
    if receipt_path is None:
        receipt_path = output_path.with_name(output_path.stem + ".status.json")
    output_resolved = output_path.resolve(strict=False)
    receipt_resolved = receipt_path.resolve(strict=False)
    if output_resolved == receipt_resolved or output_resolved.parent != receipt_resolved.parent:
        raise ValueError("receipt must be a distinct path in the output's isolated review directory")
    for path in (output_path, receipt_path,
                 output_path.with_name(output_path.name + ".partial"),
                 receipt_path.with_name(receipt_path.name + ".partial")):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"refusing existing output/receipt path or alias: {path}")
    return receipt_path


def write_receipt_once(path: Path, receipt: dict[str, Any]) -> str:
    """Publish one fsynced JSON receipt atomically without replacing prior evidence."""
    partial = path.with_name(path.name + ".partial")
    if path.exists() or path.is_symlink() or partial.exists() or partial.is_symlink():
        raise FileExistsError("refusing to overwrite an existing receipt or partial receipt")
    payload = (json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    # A same-directory hard link publishes atomically and fails if another
    # writer created the destination after the preflight check.
    with partial.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return publish_partial_once(partial, path)


def iter_json_array(path: Path, *, chunk_chars: int = 65536,
                    max_record_bytes: int = MAX_RECORD_BYTES) -> Iterator[tuple[int, dict[str, Any], str]]:
    """Yield objects from one top-level JSON array with bounded row buffering."""
    if chunk_chars < 1 or max_record_bytes < 1:
        raise ValueError("positive JSON streaming limits required")
    # Strict UTF-8 text decoding is retained. JSONDecoder's hooks make duplicate
    # keys at any nesting level and nonstandard NaN/Infinity constants fail as
    # asset-integrity errors instead of silently normalizing ambiguous input.
    decoder = json.JSONDecoder(object_pairs_hook=_unique_json_object,
                               parse_constant=_reject_json_constant,
                               parse_float=_finite_json_float)
    with path.open("r", encoding="utf-8", newline="") as handle:
        buffer = ""
        pos = 0
        eof = False

        def fill() -> bool:
            nonlocal buffer, pos, eof
            if eof:
                return False
            if pos:
                buffer = buffer[pos:]
                pos = 0
            try:
                chunk = handle.read(chunk_chars)
            except UnicodeDecodeError:
                raise AssetIntegrityError("E_SOURCE_UTF8") from None
            if not chunk:
                eof = True
                return False
            buffer += chunk
            return True

        def whitespace() -> None:
            nonlocal pos
            while True:
                while pos < len(buffer) and buffer[pos] in " \t\r\n":
                    pos += 1
                if pos < len(buffer) or eof or not fill():
                    return

        def require_char(expected: str) -> None:
            nonlocal pos
            while True:
                whitespace()
                if pos < len(buffer):
                    if buffer[pos] != expected:
                        raise ValueError(f"expected {expected!r} in upstream JSON array")
                    pos += 1
                    return
                raise ValueError("truncated upstream JSON array")

        require_char("[")
        index = 0
        need_value = True
        allow_end = True
        while True:
            whitespace()
            if pos >= len(buffer):
                raise ValueError("truncated upstream JSON array")
            if need_value:
                if buffer[pos] == "]":
                    if not allow_end:
                        raise ValueError("trailing comma in upstream JSON array")
                    pos += 1
                    whitespace()
                    if pos < len(buffer) or fill():
                        whitespace()
                        if pos < len(buffer):
                            raise ValueError("extra content after upstream JSON array")
                    return
                start = pos
                while True:
                    try:
                        value, end = decoder.raw_decode(buffer, pos)
                    except json.JSONDecodeError:
                        row_bytes = len(buffer[start:].encode("utf-8"))
                        if row_bytes > max_record_bytes:
                            raise ValueError("ToolACE JSON row exceeds configured byte cap") from None
                        if eof or not fill():
                            raise ValueError("malformed/truncated ToolACE JSON row") from None
                        # fill() may discard the consumed buffer prefix and
                        # reset pos to zero. Keep start in the same coordinate
                        # system so the row digest includes the full source row.
                        start = pos
                        continue
                    raw_record = buffer[start:end].encode("utf-8")
                    if len(raw_record) > max_record_bytes:
                        raise ValueError("ToolACE JSON row exceeds configured byte cap")
                    if not isinstance(value, dict):
                        raise ValueError("ToolACE array member must be an object")
                    row_digest = hashlib.sha256(raw_record).hexdigest()
                    index += 1
                    pos = end
                    yield index, value, row_digest
                    need_value = False
                    allow_end = True
                    break
            else:
                if buffer[pos] == ",":
                    pos += 1
                    need_value = True
                    allow_end = False
                elif buffer[pos] == "]":
                    pos += 1
                    whitespace()
                    if pos < len(buffer) or fill():
                        whitespace()
                        if pos < len(buffer):
                            raise ValueError("extra content after upstream JSON array")
                    return
                else:
                    raise ValueError("expected comma or closing array bracket")


def _split_top_level(text: str, separator: str = ",") -> list[str]:
    pieces: list[str] = []
    start = 0
    stack: list[str] = []
    quote: str | None = None
    escaped = False
    pairs = {")": "(", "]": "[", "}": "{"}
    for index, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
        elif char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or stack.pop() != pairs[char]:
                raise ValueError("unbalanced brackets in function-call text")
        elif char == separator and not stack:
            pieces.append(text[start:index].strip())
            start = index + 1
    if quote or stack:
        raise ValueError("unterminated quote or bracket in function-call text")
    tail = text[start:].strip()
    if tail or pieces:
        pieces.append(tail)
    return pieces


def _literal(raw: str) -> Any:
    def reject_constant(token: str) -> None:
        raise ValueError(f"nonstandard JSON numeric constant {token}")

    try:
        value = json.loads(raw, parse_constant=reject_constant)
    except json.JSONDecodeError:
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            raise ValueError("argument value is not a safe JSON/Python literal") from None
    def normalize(item: Any) -> Any:
        if item is None or isinstance(item, (str, bool, int)):
            return item
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("argument literal is not a finite JSON-compatible value")
            return item
        if isinstance(item, (list, tuple)):
            return [normalize(child) for child in item]
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise ValueError("argument literal dictionary keys must be strings")
            return {key: normalize(child) for key, child in item.items()}
        raise ValueError("argument literal is not JSON-compatible")

    return normalize(value)


def parse_call_expression(expression: str) -> dict[str, Any]:
    """Parse one ``Function Name(key=value)`` expression without eval/exec."""
    open_paren = expression.find("(")
    if open_paren <= 0 or not expression.endswith(")"):
        raise ValueError("unsupported function-call expression shape")
    name = expression[:open_paren].strip()
    if not name or any(ord(char) < 32 for char in name):
        raise ValueError("invalid function name")
    args_text = expression[open_paren + 1:-1].strip()
    args: dict[str, Any] = {}
    if args_text:
        for pair in _split_top_level(args_text):
            equals = _split_top_level(pair, "=")
            if len(equals) != 2:
                raise ValueError("arguments must use key=value pairs")
            key, raw_value = equals
            if not SAFE_PARAM.fullmatch(key) or key in args:
                raise ValueError("invalid or duplicate function argument name")
            args[key] = _literal(raw_value)
    return {"name": name, "arguments": args}


def parse_call_bundle(content: str) -> list[dict[str, Any]] | None:
    """Parse a complete sequence of bracketed calls; return None for plain text."""
    text = content.strip()
    if not text.startswith("["):
        return None
    calls: list[dict[str, Any]] = []
    cursor = 0
    while cursor < len(text):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor == len(text):
            break
        if text[cursor] != "[":
            raise ValueError("text outside bracketed function call")
        start = cursor + 1
        cursor += 1
        quote: str | None = None
        escaped = False
        delimiters: list[str] = []
        pairs = {")": "(", "]": "[", "}": "{"}
        while cursor < len(text):
            char = text[cursor]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif char in "\"'":
                quote = char
            elif char in "([{":
                delimiters.append(char)
            elif char in ")}":
                if not delimiters or delimiters.pop() != pairs[char]:
                    raise ValueError("mismatched delimiter in function-call text")
            elif char == "]":
                if delimiters:
                    if delimiters.pop() != "[":
                        raise ValueError("mismatched delimiter in function-call text")
                    cursor += 1
                    continue
                expression = text[start:cursor].strip()
                parts = _split_top_level(expression)
                if not parts or any(not part.strip() for part in parts):
                    raise ValueError("empty function call in bracketed bundle")
                calls.extend(parse_call_expression(part) for part in parts)
                cursor += 1
                break
            cursor += 1
        else:
            raise ValueError("unterminated bracketed function call")
    return calls or None


def _tool_result_names(content: str) -> list[str]:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return []
    values = payload if isinstance(payload, list) else [payload]
    names = [item.get("name") for item in values if isinstance(item, dict) and isinstance(item.get("name"), str)]
    return names if len(names) == len(values) else []


def _aggregate_review_reason_code(reason: str) -> str:
    """Normalize known dynamic validator details for aggregate counts only."""
    if reason.startswith("unanswered tool calls: "):
        return "record_unanswered_tool_calls"
    if reason.startswith("duplicate tool call id: "):
        return "record_duplicate_tool_call_id"
    if " appears before pending tool calls are answered: " in reason:
        return "record_message_before_pending_tool_calls"
    if re.fullmatch(r"messages\[\d+\]\.tool_call_id is required", reason):
        return "record_tool_call_id_required"
    if re.fullmatch(r"messages\[\d+\] references unknown/consumed tool_call_id", reason):
        return "record_unknown_or_consumed_tool_call_id"
    if re.match(r"messages\[\d+\]\.role is invalid:", reason):
        return "record_invalid_message_role"
    return reason


def adapt_row(raw: Any, *, row_index: int, source_row_sha256: str,
              source_sha256: str = SOURCE_SHA256) -> tuple[dict[str, Any], list[str]]:
    """Convert one source row; preserve ambiguity as a review reason, never drop it."""
    if not isinstance(raw, dict):
        raise ValueError("ToolACE row must be an object")
    system = raw.get("system")
    conversations = raw.get("conversations")
    if not isinstance(system, str) or not isinstance(conversations, list):
        raise ValueError("ToolACE row requires system text and conversations array")
    messages: list[dict[str, Any]] = [{"role": "system", "content": system.replace("\r\n", "\n")}]
    issues = ["synthetic_tool_observations_not_independently_verified"]
    pending: dict[str, str] = {}
    call_count = 0
    source_call_ids_present = False
    derived_call_ids = 0
    turn_map: list[dict[str, Any]] = []
    for turn_index, turn in enumerate(conversations):
        if not isinstance(turn, dict):
            issues.append("conversation_turn_not_object")
            continue
        source_role = turn.get("from")
        content = turn.get("value")
        if source_role not in ROLE_MAP or not isinstance(content, str):
            issues.append("unsupported_source_turn_shape")
            continue
        role = ROLE_MAP[source_role]
        raw_call_reference = turn.get("tool_call_id", turn.get("call_id"))
        source_turn_digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        mapping: dict[str, Any] = {
            "source_turn_index": turn_index,
            "source_role": source_role,
            "source_value_sha256": source_turn_digest,
        }
        for source_id_key in ("id", "tool_call_id", "call_id"):
            if source_id_key in turn:
                mapping[f"source_{source_id_key}"] = turn[source_id_key]
        if role == "assistant":
            try:
                calls = parse_call_bundle(content)
            except ValueError:
                calls = None
                issues.append("assistant_call_encoding_unparsed")
            if calls:
                tool_calls = []
                generated_ids = []
                turn_uses_upstream_id = False
                for call_index, call in enumerate(calls):
                    call_count += 1
                    identity = [REPO, REVISION, SOURCE_FILE, row_index, turn_index, call_index]
                    upstream_id = turn.get("id", turn.get("call_id")) if len(calls) == 1 else None
                    call_id = upstream_id if isinstance(upstream_id, str) and upstream_id else (
                        "tace_" + hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:24]
                    )
                    turn_uses_upstream_id = turn_uses_upstream_id or call_id == upstream_id
                    source_call_ids_present = source_call_ids_present or turn_uses_upstream_id
                    derived_call_ids += int(call_id != upstream_id)
                    tool_calls.append({"id": call_id, "type": "function", "function": {
                        "name": call["name"], "arguments": call["arguments"]
                    }})
                    pending[call_id] = call["name"]
                    generated_ids.append(call_id)
                messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
                mapping.update({"normalized_tool_call_ids": generated_ids,
                                "call_id_origin": "upstream" if turn_uses_upstream_id else "adapter_derived_no_upstream_id",
                                "parsed_call_count": len(calls)})
            else:
                messages.append({"role": role, "content": content.replace("\r\n", "\n")})
        elif role == "tool":
            names = _tool_result_names(content)
            explicit_id = raw_call_reference if isinstance(raw_call_reference, str) else None
            if explicit_id and explicit_id in pending:
                messages.append({"role": "tool", "content": content.replace("\r\n", "\n"), "tool_call_id": explicit_id})
                pending.pop(explicit_id)
                mapping.update({"normalized_tool_call_id": explicit_id, "pairing_basis": "upstream_call_id"})
                turn_map.append(mapping)
                continue
            matches = [call_id for call_id, name in pending.items() if names and name in names]
            if len(matches) == 1:
                call_id = matches[0]
                pending.pop(call_id)
                messages.append({"role": "tool", "content": content.replace("\r\n", "\n"), "tool_call_id": call_id})
                mapping.update({"normalized_tool_call_id": call_id, "pairing_basis": "unique_tool_name_in_simulated_result"})
            elif len(pending) == 1:
                call_id = next(iter(pending))
                pending.pop(call_id)
                messages.append({"role": "tool", "content": content.replace("\r\n", "\n"), "tool_call_id": call_id})
                mapping.update({"normalized_tool_call_id": call_id, "pairing_basis": "sole_pending_call_order_only_review"})
                issues.append("tool_result_paired_by_order_only")
            else:
                messages.append({"role": "tool", "content": content.replace("\r\n", "\n")})
                issues.append("tool_result_pairing_missing_or_ambiguous")
        else:
            messages.append({"role": role, "content": content.replace("\r\n", "\n")})
        turn_map.append(mapping)
    if pending:
        issues.append("unanswered_tool_calls")
    if not source_call_ids_present and call_count:
        issues.append("upstream_call_ids_absent_adapter_ids_derived")
    source_identity = [REPO, REVISION, SOURCE_FILE, row_index, source_row_sha256]
    record = {
        "schema_version": "yuformer-posttrain-v1",
        "sample_id": hashlib.sha256(json.dumps(source_identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        "source": REPO,
        "source_revision": REVISION,
        "license": LICENSE,
        "split": "train",
        "messages": messages,
        "metadata": {
            "source_id": "team_ace_toolace",
            "source_file": SOURCE_FILE,
            "source_row": row_index,
            "source_record_sha256": source_row_sha256,
            "source_asset_sha256": source_sha256,
            "source_license_url": LICENSE_URL,
            "upstream_split": "not_declared_by_downloaded_row",
            "task": "agentic",
            "toolace_adapter_version": "toolace-review-adapter-v2",
            "source_turn_map": turn_map,
            "source_tool_schemas": raw.get("tools", raw.get("functions")),
            "upstream_tool_call_ids_present": source_call_ids_present,
            "tool_call_ids_are_adapter_derived": derived_call_ids > 0,
            "adapter_derived_tool_call_id_count": derived_call_ids,
            "quality": {
                "decision": "review",
                "reasons": sorted(set(issues)),
                "answer_verification": "NOT_LOCALLY_VERIFIED",
                "simulated_tool_observations": True,
                "tool_execution": "NOT_EXECUTED",
                "benchmark_contamination": "NOT_CHECKED",
                "license_applicability": "NOT_INDEPENDENTLY_REVIEWED",
            },
        },
    }
    issues.extend(validate_record(record))
    record["metadata"]["quality"]["reasons"] = sorted(set(issues))
    return record, sorted(set(issues))


def convert_asset(input_path: Path, output_path: Path, *, expected_sha256: str = SOURCE_SHA256,
                  expected_bytes: int = SOURCE_BYTES, expected_rows: int = 11300,
                  max_record_bytes: int = MAX_RECORD_BYTES,
                  max_output_bytes: int = MAX_OUTPUT_BYTES,
                  receipt_path: Path | None = None) -> dict[str, Any]:
    """Write an isolated JSONL review candidate; failures keep only a .partial file."""
    if max_record_bytes < 1 or max_record_bytes > 8 * 1024 * 1024:
        raise ValueError("max_record_bytes must be in [1, 8 MiB]")
    if max_output_bytes < 1 or max_output_bytes > 2 * SOURCE_BYTES + 1024 * 1024:
        raise ValueError("max_output_bytes exceeds the fixed adapter output ceiling")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = _review_receipt_path(output_path, receipt_path)
    before = input_path.stat()
    if before.st_size != expected_bytes:
        raise ValueError("raw source byte size differs from pinned ToolACE data.json")
    actual_sha = sha256_file(input_path)
    if actual_sha != expected_sha256:
        raise ValueError("raw source SHA256 differs from pinned ToolACE data.json")
    partial = output_path.with_name(output_path.name + ".partial")
    adapter_source_sha256 = sha256_file(Path(__file__).resolve())
    rows = review_rows = issue_rows = output_bytes = 0
    issues_count: dict[str, int] = {}
    try:
        with partial.open("xb") as out:
            for index, raw, raw_sha in iter_json_array(input_path, max_record_bytes=max_record_bytes):
                record, reasons = adapt_row(raw, row_index=index, source_row_sha256=raw_sha, source_sha256=actual_sha)
                encoded = (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
                if len(encoded) > 2 * 1024 * 1024 or output_bytes + len(encoded) > max_output_bytes:
                    raise ValueError("normalized review output exceeded byte budget")
                out.write(encoded)
                output_bytes += len(encoded)
                rows += 1
                review_rows += int(bool(reasons))
                issue_rows += len(reasons)
                for reason in reasons:
                    code = _aggregate_review_reason_code(reason)
                    issues_count[code] = issues_count.get(code, 0) + 1
            if rows != expected_rows:
                raise ValueError("complete upstream row count differs from pinned ToolACE source")
            out.flush()
            os.fsync(out.fileno())
        after = input_path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError("raw source changed during conversion")
        if sha256_file(input_path) != actual_sha:
            raise ValueError("raw source SHA changed during conversion")
        if output_bytes != partial.stat().st_size:
            raise ValueError("partial output byte count changed")
        data_publication_method = publish_partial_once(partial, output_path)
        result = {
            "status": "ISOLATED_TOOLACE_REVIEW_CANDIDATE_NOT_TRAINING_RELEASE",
            "release_status": "REVIEW_CANDIDATE_NOT_RELEASED",
            "rows": rows,
            "rows_with_review_reasons": review_rows,
            "review_reason_occurrences": issue_rows,
            "review_reason_counts_schema_version": 1,
            "review_reason_counts_semantics": "known_dynamic_validator_patterns_normalized_with_literal_fallback",
            "review_reason_counts": dict(sorted(issues_count.items())),
            "source_sha256": actual_sha,
            "source_bytes": after.st_size,
            "output_path": str(output_path),
            "output_sha256": sha256_file(output_path),
            "output_bytes": output_bytes,
            "adapter_source_sha256": adapter_source_sha256,
            "receipt_path": str(receipt_path),
            "publication_contract": PUBLICATION_CONTRACT,
            "data_publication_method": data_publication_method,
            "not_established": ["tool_execution_correctness", "simulated_result_truth", "final_answer_correctness", "noncontamination", "license_applicability", "training_release"],
        }
        write_receipt_once(receipt_path, {
            "receipt_schema_version": 2,
            "review_reason_counts_schema_version": 1,
            "status": "ISOLATED_TOOLACE_REVIEW_CANDIDATE_NOT_TRAINING_RELEASE",
            "release_status": "REVIEW_CANDIDATE_NOT_RELEASED",
            "publication_contract": PUBLICATION_CONTRACT,
            "adapter_source_sha256": adapter_source_sha256,
            "conversion": result,
        })
        return result
    except Exception:
        # Conversion failures retain the output partial. A receipt failure after
        # output publication retains that JSONL and any receipt partial; neither
        # path returns a completed result without a committed receipt.
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--expected-sha256", default=SOURCE_SHA256)
    parser.add_argument("--expected-bytes", type=int, default=SOURCE_BYTES)
    parser.add_argument("--expected-rows", type=int, default=11300)
    parser.add_argument("--max-record-bytes", type=int, default=MAX_RECORD_BYTES)
    parser.add_argument("--max-output-bytes", type=int, default=MAX_OUTPUT_BYTES)
    args = parser.parse_args(argv)
    required_input_root = Path("data/raw/posttrain_research_20261209/raw/team_ace_toolace").resolve()
    required_output_root = Path("data/raw/posttrain_research_20261209/review/toolace").resolve()
    receipt_path = args.receipt or args.output.with_name(args.output.stem + ".status.json")
    if not args.input.resolve().is_relative_to(required_input_root):
        parser.error("input must be under the isolated ToolACE raw candidate root")
    if not args.output.resolve().is_relative_to(required_output_root):
        parser.error("output must be under the isolated ToolACE review root")
    if not receipt_path.resolve().is_relative_to(required_output_root):
        parser.error("receipt must be under the isolated ToolACE review root")
    result = convert_asset(args.input, args.output, expected_sha256=args.expected_sha256,
                           expected_bytes=args.expected_bytes, expected_rows=args.expected_rows,
                           max_record_bytes=args.max_record_bytes, max_output_bytes=args.max_output_bytes,
                           receipt_path=receipt_path)
    print(json.dumps({"status": result["status"], "rows": result["rows"],
                      "output_bytes": result["output_bytes"],
                      "data_publication_method": result["data_publication_method"],
                      "receipt_path": result["receipt_path"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

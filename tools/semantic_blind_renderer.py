#!/usr/bin/env python3
"""Blind, lossless renderer for a root-pinned 76-case private projection bundle.

NOT_RUN. Pure stdlib. Input text is untrusted data and is never executed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys

CASE_COUNT = 76
SCOPE_COUNTS = {"8k/train": 48, "32k/train": 28}
PROJECTION_MAX_BYTES = 512 << 10
PROJECTION_TOTAL_MAX_BYTES = 8 << 20
INPUT_MANIFEST_MAX_BYTES = 2 << 20
OUTPUT_TOTAL_MAX_BYTES = 16 << 20
SHA_RE = re.compile(r"[0-9a-f]{64}\Z")
MANIFEST_SCHEMA = "semantic76_private_projection_manifest_v2"
PROJECTION_SCHEMA = "semantic76_private_projection_case_v2"
BLIND_CASE_SCHEMA = "semantic76_blind_review_case_v1"
BLIND_MANIFEST_SCHEMA = "semantic76_blind_review_manifest_v1"


class RendererError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def need(ok: bool, code: str) -> None:
    if not ok:
        raise RendererError(code)


def exact_int(value, minimum=0):
    return type(value) is int and value >= minimum


def is_sha(value):
    return type(value) is str and SHA_RE.fullmatch(value) is not None


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8", "strict")
    except (TypeError, ValueError, UnicodeError):
        raise RendererError("E_CANONICAL_JSON") from None


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise RendererError("E_JSON_DUPLICATE_KEY")
        out[key] = value
    return out


def _bad_constant(_token):
    raise RendererError("E_JSON_NONFINITE")


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise RendererError("E_JSON_NONFINITE")
    return value


def strict_json(raw: bytes, cap: int):
    need(type(raw) is bytes and len(raw) <= cap, "E_JSON_SIZE")
    try:
        value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_pairs,
                           parse_constant=_bad_constant, parse_float=_finite_float)
    except RendererError:
        raise
    except (UnicodeError, ValueError, RecursionError):
        raise RendererError("E_JSON_INVALID") from None
    stack = [(value, 1)]
    nodes = 0
    while stack:
        node, depth = stack.pop()
        nodes += 1
        need(depth <= 64 and nodes <= 100000, "E_JSON_TREE_LIMIT")
        if type(node) is dict:
            stack.extend((item, depth + 1) for item in node.values())
        elif type(node) is list:
            stack.extend((item, depth + 1) for item in node)
    return value


def _stat_record(st):
    return {"dev": st.st_dev, "ino": st.st_ino, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns,
            "mode": stat.S_IMODE(st.st_mode), "nlink": st.st_nlink}


def _parts(path):
    need(type(path) is str and path.startswith("/") and "\x00" not in path,
         "E_ABSOLUTE_PATH_REQUIRED")
    parts = path.split("/")[1:]
    need(parts and all(part not in ("", ".", "..") for part in parts), "E_UNSAFE_PATH")
    return parts


def _open_dir(path):
    parts = _parts(path)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open("/", flags)
    try:
        for part in parts:
            newfd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = newfd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_file_at(dirfd, name):
    need(type(name) is str and name not in ("", ".", "..") and "/" not in name
         and "\\" not in name and "\x00" not in name, "E_FILENAME")
    fd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_CLOEXEC", 0), dir_fd=dirfd)
    try:
        need(stat.S_ISREG(os.fstat(fd).st_mode), "E_NOT_REGULAR")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _stable_read(dirfd, name, cap, expected_bytes=None, expected_sha=None):
    fd = _open_file_at(dirfd, name)
    try:
        before = _stat_record(os.fstat(fd))
        need(before["nlink"] == 1 and before["size"] <= cap, "E_INPUT_SIZE_OR_LINK")
        if expected_bytes is not None:
            need(before["size"] == expected_bytes, "E_INPUT_BYTES_MISMATCH")
        data = bytearray()
        while len(data) < before["size"]:
            chunk = os.read(fd, min(1 << 16, before["size"] - len(data)))
            need(chunk, "E_INPUT_SHORT_READ")
            data.extend(chunk)
        after = _stat_record(os.fstat(fd))
        path_stat = _stat_record(os.stat(name, dir_fd=dirfd, follow_symlinks=False))
        need(before == after == path_stat, "E_INPUT_CHANGED")
    finally:
        os.close(fd)
    raw = bytes(data)
    if expected_sha is not None:
        need(is_sha(expected_sha) and sha256(raw) == expected_sha, "E_INPUT_SHA_MISMATCH")
    return raw


def _validate_batch_manifest(manifest):
    need(type(manifest) is dict and manifest.get("schema") == MANIFEST_SCHEMA
         and manifest.get("status") == "PRIVATE_PROJECTIONS_COMPLETE_NOT_REVIEWED_NOT_RELEASE"
         and manifest.get("release_authorized") is False
         and manifest.get("training_release") == "NOT_ISSUED"
         and manifest.get("selected_count") == CASE_COUNT
         and manifest.get("scope_counts") == SCOPE_COUNTS
         and exact_int(manifest.get("source_range_bytes_read"), 1)
         and manifest["source_range_bytes_read"] <= PROJECTION_TOTAL_MAX_BYTES
         and manifest.get("source_full_file_hashes_recomputed") is False
         and manifest.get("review_labels") == "NOT_REVIEWED"
         and manifest.get("root_adjudication") == "NOT_ISSUED"
         and manifest.get("formal_release") is False, "E_INPUT_MANIFEST_STATUS")
    cases = manifest.get("cases")
    need(type(cases) is list and len(cases) == CASE_COUNT, "E_INPUT_CASES")
    seen_names = set()
    seen_ids = set()
    for index, case in enumerate(cases, 1):
        need(type(case) is dict and set(case) == {
            "case_index", "filename", "bytes", "sha256", "sample_id_sha256"},
            "E_INPUT_CASE_ROW")
        name = "case-%03d.json" % index
        need(case["case_index"] == index and case["filename"] == name
             and name not in seen_names and exact_int(case["bytes"], 1)
             and case["bytes"] <= PROJECTION_MAX_BYTES and is_sha(case["sha256"])
             and is_sha(case["sample_id_sha256"])
             and case["sample_id_sha256"] not in seen_ids, "E_INPUT_CASE_BINDING")
        seen_names.add(name)
        seen_ids.add(case["sample_id_sha256"])
    return cases


def _validate_projection(projection, expected_sample_sha):
    need(type(projection) is dict and projection.get("schema") == PROJECTION_SCHEMA
         and projection.get("status") == "PRIVATE_SOURCE_BOUND_PROJECTION_NOT_REVIEWED_NOT_RELEASE"
         and projection.get("release_authorized") is False
         and projection.get("training_release") == "NOT_ISSUED"
         and projection.get("sample_id_sha256") == expected_sample_sha
         and is_sha(expected_sample_sha), "E_PROJECTION_PROVENANCE")
    messages = projection.get("messages")
    need(projection.get("scope") in SCOPE_COUNTS, "E_PROJECTION_SCOPE")
    need(type(messages) is list and messages, "E_MESSAGES")
    for message in messages:
        need(type(message) is dict and type(message.get("role")) is str
             and bool(message["role"]), "E_MESSAGE_SHAPE")
        # Preserve every key/value, including reasoning, tool calls, tool response IDs,
        # empty assistant turns, and unknown future fields. Canonical JSON below rejects
        # non-JSON objects and nonfinite values; no message text is interpreted.
    return messages


def blind_case(case_number: int, projection: dict):
    need(exact_int(case_number, 1) and case_number <= CASE_COUNT, "E_CASE_NUMBER")
    encoded_projection = canonical(projection) + b"\n"
    need(len(encoded_projection) <= PROJECTION_MAX_BYTES, "E_PROJECTION_SIZE")
    messages = _validate_projection(projection, projection.get("sample_id_sha256"))
    messages_raw = canonical(messages)
    out = {
        "schema": BLIND_CASE_SCHEMA,
        "status": "BLIND_PRIVATE_REVIEW_PACKET_NOT_ADJUDICATED",
        "case_number": case_number,
        "projection_sha256": sha256(encoded_projection),
        "messages_sha256": sha256(messages_raw),
        "messages": messages,
        "review": {"status": "NOT_REVIEWED", "label": None,
                   "root_adjudication": "NOT_ISSUED", "formal_release": False},
    }
    return out, canonical(out) + b"\n"


def _pointer_value(root, pointer):
    need(type(pointer) is str and pointer.startswith("/") and len(pointer) > 1,
         "E_QUOTE_PATH")
    value = root
    for token in pointer[1:].split("/"):
        need(re.search(r"~(?![01])", token) is None, "E_QUOTE_PATH_ESCAPE")
        token = token.replace("~1", "/").replace("~0", "~")
        if type(value) is dict:
            need(token in value, "E_QUOTE_PATH_MISSING")
            value = value[token]
        elif type(value) is list:
            need(re.fullmatch(r"0|[1-9][0-9]*", token) is not None,
                 "E_QUOTE_PATH_INDEX")
            index = int(token)
            need(index < len(value), "E_QUOTE_PATH_INDEX")
            value = value[index]
        else:
            raise RendererError("E_QUOTE_PATH_TYPE")
    need(type(value) is str, "E_QUOTE_VALUE_NOT_TEXT")
    return value


def validate_quote(case_packet, *, expected_projection_sha256,
                   expected_messages_sha256, expected_case_number,
                   message_index, field_path,
                   raw_quote, occurrence):
    """Resolve a blind-review quote to its exact original message field.

    field_path is a JSON Pointer relative to the indexed message. occurrence is
    zero-based among possibly overlapping exact occurrences in that string.
    """
    need(type(case_packet) is dict and case_packet.get("schema") == BLIND_CASE_SCHEMA
         and case_packet.get("status") == "BLIND_PRIVATE_REVIEW_PACKET_NOT_ADJUDICATED"
         and exact_int(expected_case_number, 1)
         and case_packet.get("case_number") == expected_case_number,
         "E_PACKET_SCHEMA")
    messages = case_packet.get("messages")
    need(is_sha(expected_projection_sha256) and is_sha(expected_messages_sha256)
         and case_packet.get("projection_sha256") == expected_projection_sha256
         and case_packet.get("messages_sha256") == expected_messages_sha256
         and sha256(canonical(messages)) == expected_messages_sha256,
         "E_PACKET_EXTERNAL_BINDING")
    need(type(messages) is list and exact_int(message_index)
         and message_index < len(messages), "E_QUOTE_MESSAGE_INDEX")
    need(type(raw_quote) is str and raw_quote != "" and exact_int(occurrence),
         "E_QUOTE_ARGUMENTS")
    value = _pointer_value(messages[message_index], field_path)
    try:
        raw_quote.encode("utf-8", "strict")
    except UnicodeError:
        raise RendererError("E_QUOTE_UNICODE") from None
    positions = []
    at = 0
    while True:
        at = value.find(raw_quote, at)
        if at < 0:
            break
        positions.append(at)
        at += 1
    need(occurrence < len(positions), "E_QUOTE_NOT_FOUND")
    start = positions[occurrence]
    return {"message_index": message_index, "role": messages[message_index]["role"],
            "field_path": field_path,
            "start_codepoint": start, "end_codepoint": start + len(raw_quote),
            "occurrence": occurrence,
            "substring_sha256": sha256(raw_quote.encode("utf-8", "strict"))}


def render_batch(projections, *, expected_manifest_sha256):
    """Render in-memory parsed fixtures; filesystem CLI uses the same validators."""
    need(is_sha(expected_manifest_sha256), "E_EXPECTED_MANIFEST_SHA")
    need(type(projections) is list and len(projections) == CASE_COUNT, "E_BATCH_COUNT")
    source_total = 0
    output_files = []
    entries = []
    seen_samples = set()
    scope_counts = {scope: 0 for scope in SCOPE_COUNTS}
    for case_number, projection in enumerate(projections, 1):
        need(type(projection) is dict, "E_PROJECTION_OBJECT")
        raw_projection = canonical(projection) + b"\n"
        need(len(raw_projection) <= PROJECTION_MAX_BYTES, "E_PROJECTION_SIZE")
        source_total += len(raw_projection)
        need(source_total <= PROJECTION_TOTAL_MAX_BYTES, "E_SOURCE_TOTAL_SIZE")
        sample_sha = projection.get("sample_id_sha256") if type(projection) is dict else None
        need(is_sha(sample_sha) and sample_sha not in seen_samples, "E_SAMPLE_DUPLICATE_OR_SHAPE")
        seen_samples.add(sample_sha)
        scope_counts[projection["scope"]] += 1
        packet, encoded = blind_case(case_number, projection)
        output_files.append(("case-%03d.json" % case_number, encoded))
        entries.append({"case_number": case_number,
                        "projection_sha256": packet["projection_sha256"],
                        "messages_sha256": packet["messages_sha256"],
                        "filename": "case-%03d.json" % case_number,
                        "bytes": len(encoded), "sha256": sha256(encoded)})
    need(scope_counts == SCOPE_COUNTS, "E_SCOPE_COUNTS")
    manifest = {"schema": BLIND_MANIFEST_SCHEMA,
        "status": "BLIND_PRIVATE_REVIEW_SET_COMPLETE_NOT_ADJUDICATED",
        "input_manifest_sha256": expected_manifest_sha256,
        "case_count": CASE_COUNT, "source_projection_bytes": source_total,
        "cases": entries, "review_labels": "NOT_REVIEWED",
        "root_adjudication": "NOT_ISSUED", "formal_release": False}
    manifest_raw = canonical(manifest) + b"\n"
    output_total = sum(len(data) for _name, data in output_files) + len(manifest_raw)
    need(output_total <= OUTPUT_TOTAL_MAX_BYTES, "E_OUTPUT_TOTAL_SIZE")
    return output_files, manifest_raw


def _write_all(fd, raw):
    view = memoryview(raw)
    while view:
        n = os.write(fd, view)
        need(n > 0, "E_OUTPUT_SHORT_WRITE")
        view = view[n:]


def _atomic_file(dirfd, name, raw):
    temp = "." + name + ".partial"
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_NOFOLLOW", 0), 0o600, dir_fd=dirfd)
    try:
        _write_all(fd, raw)
        os.fsync(fd)
        st = os.fstat(fd)
        need(stat.S_IMODE(st.st_mode) == 0o600 and st.st_nlink == 1,
             "E_OUTPUT_MODE_OR_LINK")
    finally:
        os.close(fd)
    os.link(temp, name, src_dir_fd=dirfd, dst_dir_fd=dirfd, follow_symlinks=False)
    os.unlink(temp, dir_fd=dirfd)
    os.fsync(dirfd)


def _cleanup_stage(rootfd, stage_name, stagefd, created):
    if stagefd >= 0:
        for name in reversed(created):
            try:
                os.unlink(name, dir_fd=stagefd)
            except OSError:
                pass
            try:
                os.unlink("." + name + ".partial", dir_fd=stagefd)
            except OSError:
                pass
        try:
            os.fsync(stagefd)
        except OSError:
            pass
        os.close(stagefd)
    try:
        os.rmdir(stage_name, dir_fd=rootfd)
        os.fsync(rootfd)
    except OSError:
        pass


def _cleanup_published(rootfd, final_name, created):
    try:
        stagefd = os.open(final_name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                          | getattr(os, "O_NOFOLLOW", 0), dir_fd=rootfd)
    except OSError:
        return
    try:
        for name in reversed(created):
            for candidate in (name, "." + name + ".partial"):
                try:
                    os.unlink(candidate, dir_fd=stagefd)
                except OSError:
                    pass
        os.fsync(stagefd)
    finally:
        os.close(stagefd)
    try:
        os.rmdir(final_name, dir_fd=rootfd)
        os.fsync(rootfd)
    except OSError:
        pass


def _read_bundle(bundle_path, expected_manifest_sha):
    rootfd = _open_dir(bundle_path)
    try:
        raw_manifest = _stable_read(rootfd, "manifest.json", INPUT_MANIFEST_MAX_BYTES)
        need(sha256(raw_manifest) == expected_manifest_sha, "E_EXTERNAL_INPUT_MANIFEST_SHA")
        need(raw_manifest.endswith(b"\n") and raw_manifest.count(b"\n") == 1,
             "E_INPUT_MANIFEST_BOUNDARY")
        manifest = strict_json(raw_manifest[:-1], INPUT_MANIFEST_MAX_BYTES)
        need(canonical(manifest) + b"\n" == raw_manifest, "E_INPUT_MANIFEST_CANONICAL")
        cases = _validate_batch_manifest(manifest)
        projections = []
        total = 0
        for entry in cases:
            raw = _stable_read(rootfd, entry["filename"], PROJECTION_MAX_BYTES,
                               entry["bytes"], entry["sha256"])
            total += len(raw)
            need(total <= PROJECTION_TOTAL_MAX_BYTES, "E_INPUT_TOTAL_SIZE")
            need(raw.endswith(b"\n") and raw.count(b"\n") == 1,
                 "E_PROJECTION_BOUNDARY")
            projection = strict_json(raw[:-1], PROJECTION_MAX_BYTES)
            need(canonical(projection) + b"\n" == raw, "E_PROJECTION_CANONICAL")
            messages = _validate_projection(projection, entry["sample_id_sha256"])
            need(type(messages) is list, "E_MESSAGES")
            projections.append(projection)
        return projections, expected_manifest_sha
    finally:
        os.close(rootfd)


def write_private_batch(output_parent, ticket, output_files, manifest_raw):
    need(type(ticket) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", ticket),
         "E_TICKET")
    need(type(output_files) is list and len(output_files) == CASE_COUNT
         and type(manifest_raw) is bytes, "E_OUTPUT_SHAPE")
    for index, item in enumerate(output_files, 1):
        need(type(item) is tuple and len(item) == 2
             and item[0] == "case-%03d.json" % index and type(item[1]) is bytes,
             "E_OUTPUT_CASE_SHAPE")
    rootfd = _open_dir(output_parent)
    stage_name = "." + ticket + ".partial"
    final_name = ticket
    stagefd = -1
    created = []
    published = False
    stage_created = False
    try:
        st = os.fstat(rootfd)
        need(stat.S_IMODE(st.st_mode) == 0o700, "E_OUTPUT_PARENT_MODE")
        try:
            os.stat(final_name, dir_fd=rootfd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise RendererError("E_OUTPUT_EXISTS")
        os.mkdir(stage_name, 0o700, dir_fd=rootfd)
        stage_created = True
        stagefd = os.open(stage_name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                          | getattr(os, "O_NOFOLLOW", 0), dir_fd=rootfd)
        need(stat.S_IMODE(os.fstat(stagefd).st_mode) == 0o700,
             "E_OUTPUT_STAGE_MODE")
        total = len(manifest_raw)
        for name, raw in output_files:
            total += len(raw)
            need(total <= OUTPUT_TOTAL_MAX_BYTES, "E_OUTPUT_TOTAL_SIZE")
            created.append(name)
            _atomic_file(stagefd, name, raw)
        need(total <= OUTPUT_TOTAL_MAX_BYTES, "E_OUTPUT_TOTAL_SIZE")
        created.append("manifest.json")
        _atomic_file(stagefd, "manifest.json", manifest_raw)
        os.fsync(stagefd)
        os.close(stagefd)
        stagefd = -1
        os.rename(stage_name, final_name, src_dir_fd=rootfd, dst_dir_fd=rootfd)
        published = True
        os.fsync(rootfd)
        return total
    except BaseException:
        if published:
            _cleanup_published(rootfd, final_name, created)
        elif stage_created:
            _cleanup_stage(rootfd, stage_name, stagefd, created)
        raise
    finally:
        os.close(rootfd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--input-manifest-sha256", required=True)
    parser.add_argument("--output-parent", required=True)
    parser.add_argument("--ticket", required=True)
    args = parser.parse_args(argv)
    try:
        need(is_sha(args.input_manifest_sha256), "E_EXPECTED_INPUT_MANIFEST_SHA")
        projections, manifest_sha = _read_bundle(args.bundle, args.input_manifest_sha256)
        output_files, manifest_raw = render_batch(
            projections, expected_manifest_sha256=manifest_sha)
        total = write_private_batch(args.output_parent, args.ticket,
                                    output_files, manifest_raw)
        sys.stdout.write(json.dumps({"status": "BLIND_PRIVATE_RENDER_COMPLETE_NOT_ADJUDICATED",
            "case_count": CASE_COUNT, "output_bytes": total,
            "manifest_sha256": sha256(manifest_raw), "formal_release": False},
            sort_keys=True, allow_nan=False) + "\n")
        return 0
    except BaseException as exc:
        code = exc.code if isinstance(exc, RendererError) else "E_UNEXPECTED"
        sys.stdout.write(json.dumps({"status": "FAILED_CLOSED_NO_COMMIT",
            "failure_code": code, "formal_release": False}, sort_keys=True) + "\n")
        if isinstance(exc, KeyboardInterrupt):
            raise
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Stream an explicitly scoped SFT subset into a candidate-only corpus.

Uses the approved release_gate BlockerRegistry adapter; does not issue release
evidence. Tool-context binding is extracted from pinned source without import.
Completion status is written last; failures cannot qualify as completed output.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, OrderedDict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import sys
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "sft/src"))

from yuformer_sft.release_gate import BlockerRegistry
from yuformer_sft.source_lineage import implementation_closure, add_lineage, validate_embedded, status_upstream_digest, validate_candidate_audit

HEX64 = re.compile(r"^[0-9a-f]{64}$")
REVISION = re.compile(r"^[0-9a-fA-F]{40,64}$")
SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
SFT_USES = {"sft", "sft_math", "sft_code", "sft_bilingual"}
MAX_JSON_BYTES = 16 << 20
MAX_LINE_BYTES = 8 << 20
MAX_SCOPE_ROWS = 100_000
MAX_SCOPE_SOURCES = 128
MAX_INPUT_SHARDS = 100_000
MAX_SCAN_ROWS = 2_000_000
MAX_SCAN_BYTES = 32 << 30
PRODUCER_SCHEMA = "yuformer-sft-scoped-candidate-producer-v2"
FAMILY_SCHEMA = "yuformer-sft-global-family-split-evidence-v1"


def _ast_value(node, names):
    """Evaluate only literal containers and explicitly pinned constant names."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, int, float, bool, type(None))):
            return node.value
        raise ValueError("unsupported tool recipe constant")
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.List):
        return [_ast_value(x, names) for x in node.elts]
    if isinstance(node, ast.Tuple):
        return [_ast_value(x, names) for x in node.elts]
    if isinstance(node, ast.Dict):
        result = {}
        for key, value in zip(node.keys, node.values):
            if key is None:
                raise ValueError("tool recipe dictionary unpack is unsupported")
            k = _ast_value(key, names)
            if not isinstance(k, str) or k in result:
                raise ValueError("tool recipe dictionary keys must be unique strings")
            result[k] = _ast_value(value, names)
        return result
    raise ValueError("tool recipe contains a non-literal expression")


def extract_tool_context_binding(source_bytes):
    """Derive the public V5 recipe pin without importing/executing its source."""
    try:
        tree = ast.parse(source_bytes.decode("utf-8"))
    except (UnicodeDecodeError, SyntaxError) as exc:
        raise ValueError("tool-context source is not parseable UTF-8 Python") from exc
    assignments = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in {"RECIPE", "MARKER", "END_MARKER", "RECIPE_SPEC", "RECIPE_BINDING"}:
                    if target.id in assignments:
                        raise ValueError("duplicate tool-context recipe declaration")
                    assignments[target.id] = value
    names = {}
    for key in ("RECIPE", "MARKER", "END_MARKER"):
        if key not in assignments:
            raise ValueError("tool-context recipe constant is missing")
        names[key] = _ast_value(assignments[key], {})
        if not isinstance(names[key], str):
            raise ValueError("tool-context recipe constants must be strings")
    if "RECIPE_SPEC" not in assignments or "RECIPE_BINDING" not in assignments:
        raise ValueError("tool-context recipe specification/binding is missing")
    spec = _ast_value(assignments["RECIPE_SPEC"], names)
    if (not isinstance(spec, dict) or spec.get("schema") != "yuformer_tool_context_recipe_spec_v1"
            or spec.get("name") != "yuformer-tool-context-record-to-messages-v5"
            or type(spec.get("version")) is not int or spec["version"] != 5):
        raise ValueError("tool-context source does not declare the supported V5 recipe")
    canonical = json.dumps(spec, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode("utf-8")
    actual = {"name": spec["name"], "hash_kind": "canonical_recipe_spec_sha256",
              "sha256": hashlib.sha256(canonical).hexdigest()}
    # Bind the source's published declaration shape without evaluating any call.
    expected_binding_ast = ast.parse(
        '{"name": RECIPE, "hash_kind": "canonical_recipe_spec_sha256", '
        '"sha256": hashlib.sha256(RECIPE_SPEC_BYTES).hexdigest()}').body[0].value
    if ast.dump(assignments["RECIPE_BINDING"], include_attributes=False) != ast.dump(expected_binding_ast, include_attributes=False):
        raise ValueError("tool-context RECIPE_BINDING declaration is outside the pinned safe form")
    bytes_node = None
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == "RECIPE_SPEC_BYTES" for target in targets):
                bytes_node = node.value
    expected_bytes_ast = ast.parse('_canonical(RECIPE_SPEC).encode("utf-8")').body[0].value
    if bytes_node is None or ast.dump(bytes_node, include_attributes=False) != ast.dump(expected_bytes_ast, include_attributes=False):
        raise ValueError("tool-context RECIPE_SPEC_BYTES declaration is outside the pinned safe form")
    canonical_function = next((node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_canonical"), None)
    expected_canonical = ast.parse('return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)').body[0]
    if canonical_function is None or len(canonical_function.body) != 1 or ast.dump(canonical_function.body[0], include_attributes=False) != ast.dump(expected_canonical, include_attributes=False):
        raise ValueError("tool-context canonicalizer differs from the pinned JSON contract")
    return actual


def _source_snapshot(st):
    return tuple(getattr(st, name) for name in (
        "st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns"))


def _stable_tool_source_bytes(path, *, max_bytes=128 << 10):
    """Read exactly the lstat-admitted extent and verify descriptor/path stability."""
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("tool-context source requires O_NOFOLLOW support")
    try:
        path_before = os.lstat(path)
    except OSError as exc:
        raise ValueError("tool-context source path cannot be stat'ed") from exc
    if not stat.S_ISREG(path_before.st_mode) or path_before.st_size > max_bytes:
        raise ValueError("tool-context source must be a bounded regular non-symlink file")
    admitted_size = path_before.st_size
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError("tool-context source could not be opened without following links") from exc
    try:
        fd_before = os.fstat(fd)
        if (not stat.S_ISREG(fd_before.st_mode)
                or _source_snapshot(fd_before) != _source_snapshot(path_before)):
            raise ValueError("tool-context source changed between lstat and open")
        chunks = []
        total = 0
        while total < admitted_size:
            request = min(65536, admitted_size - total)
            part = os.read(fd, request)
            if not part:
                raise ValueError("short read of admitted tool-context source extent")
            if len(part) > request:
                raise ValueError("tool-context source read exceeded admitted extent")
            chunks.append(part)
            total += len(part)
        if total != admitted_size:
            raise ValueError("tool-context source byte extent differs from lstat")
        fd_after = os.fstat(fd)
        try:
            path_after = os.lstat(path)
        except OSError as exc:
            raise ValueError("tool-context source path changed during read") from exc
        if (_source_snapshot(fd_before) != _source_snapshot(fd_after)
                or _source_snapshot(fd_before) != _source_snapshot(path_after)):
            raise ValueError("tool-context source changed during bounded read")
        return b"".join(chunks)
    finally:
        os.close(fd)


def validate_tool_context_pin(scope, tool_context_source):
    """Return separate recipe and implementation pins from a stable bounded read."""
    if not tool_context_source:
        raise ValueError("tool-context source path is required for a recipe binding")
    raw = _stable_tool_source_bytes(Path(tool_context_source))
    implementation_sha = hashlib.sha256(raw).hexdigest()
    if scope.get("tool_context_source_sha256") != implementation_sha:
        raise ValueError("tool-context implementation differs from requested source pin")
    recipe_binding = extract_tool_context_binding(raw)
    if scope.get("tool_context_binding") != recipe_binding:
        raise ValueError("tool-context recipe binding differs from externally pinned source")
    return recipe_binding, implementation_sha


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def _constant(value):
    raise ValueError("non-finite JSON value: " + value)


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _json(raw: bytes):
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=_finite_float)


def _file_identity(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns,
            st.st_ctime_ns, st.st_mode, st.st_nlink)


@contextmanager
def stable_open(path: Path, *, max_bytes: int):
    path = Path(path)
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("no-follow open is unavailable")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW)
    f = os.fdopen(fd, "rb")
    try:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size < 0 or before.st_size > max_bytes:
            raise ValueError("input is not a bounded regular file")
        path_before = path.stat(follow_symlinks=False)
        if _file_identity(before) != _file_identity(path_before):
            raise ValueError("input path changed during open")
        yield f, before
    finally:
        try:
            after = os.fstat(f.fileno())
            path_after = path.stat(follow_symlinks=False)
            if _file_identity(after) != _file_identity(before) or _file_identity(path_after) != _file_identity(before):
                raise ValueError("input changed while reading")
        finally:
            f.close()


def read_pinned_json(path, expected_sha256, *, max_bytes=MAX_JSON_BYTES):
    if not isinstance(expected_sha256, str) or not HEX64.fullmatch(expected_sha256):
        raise ValueError("an external SHA-256 pin is required")
    with stable_open(Path(path), max_bytes=max_bytes) as (f, before):
        raw = bytearray()
        while True:
            block = f.read(min(1 << 20, max_bytes + 1 - len(raw)))
            if not block:
                break
            raw.extend(block)
            if len(raw) > max_bytes:
                raise ValueError("bounded JSON input grew beyond limit")
        if len(raw) != before.st_size:
            raise ValueError("JSON input byte count changed")
    digest = sha256_bytes(raw)
    if digest != expected_sha256:
        raise ValueError("JSON input SHA-256 differs from external pin")
    return _json(bytes(raw)), digest


def _safe_relative(text):
    if not isinstance(text, str) or not text or "\\" in text or "\x00" in text:
        raise ValueError("invalid relative artifact path")
    if any(part in ("", ".", "..") for part in text.split("/")):
        raise ValueError("unsafe relative artifact path")
    p = PurePosixPath(text)
    if p.is_absolute() or any(part in ("", ".", "..") for part in p.parts):
        raise ValueError("unsafe relative artifact path")
    return p


def _source_scope(scope):
    if not isinstance(scope, dict) or scope.get("schema_version") != "yuformer-sft-scope-request-v1":
        raise ValueError("unsupported scope request")
    if not isinstance(scope.get("scope_id"), str) or not SAFE_ID.fullmatch(scope["scope_id"]):
        raise ValueError("scope_id must be a short stable identifier")
    if scope.get("branch") != "sft" or scope.get("stage") not in ("8k", "32k"):
        raise ValueError("scope must select SFT and one supported stage")
    splits = scope.get("splits")
    if (not isinstance(splits, list) or "train" not in splits or len(set(splits)) != len(splits)
            or set(splits) - {"train", "validation", "test"}):
        raise ValueError("scope requires train and distinct known split names")
    sources = scope.get("sources")
    if not isinstance(sources, list) or not sources or len(sources) > MAX_SCOPE_SOURCES:
        raise ValueError("scope requires 1..128 explicit sources")
    selected = {}
    for item in sources:
        if not isinstance(item, dict):
            raise ValueError("invalid source pin entry")
        sid, repo, revision, use = (item.get("source_id"), item.get("source"),
                                    item.get("source_revision"), item.get("use"))
        if not isinstance(sid, str) or sid in {".", ".."} or not SAFE_ID.fullmatch(sid):
            raise ValueError("unsafe or missing source_id")
        if (not isinstance(repo, str) or not repo.strip()
                or not isinstance(use, str) or use not in SFT_USES):
            raise ValueError("source/repo/use pin is invalid")
        if not isinstance(revision, str) or not REVISION.fullmatch(revision):
            raise ValueError("source_revision must be an immutable hex pin")
        assets = item.get("source_asset_sha256s", [])
        if (not isinstance(assets, list) or not assets
                or any(not isinstance(x, str) or not HEX64.fullmatch(x) for x in assets)):
            raise ValueError("a non-empty exact source asset SHA list is required")
        key = (sid, repo, revision, use)
        if key in selected:
            raise ValueError("duplicate source/revision/use selector")
        selected[key] = {**item, "source_asset_sha256s": sorted(set(assets))}
    max_rows = scope.get("max_selected_rows")
    if type(max_rows) is not int or not 1 <= max_rows <= MAX_SCOPE_ROWS:
        raise ValueError("scope max_selected_rows must be 1..100000")
    max_scan_rows = scope.get("max_input_rows")
    max_scan_bytes = scope.get("max_input_bytes")
    if type(max_scan_rows) is not int or not 1 <= max_scan_rows <= MAX_SCAN_ROWS:
        raise ValueError("scope max_input_rows must be 1..2000000")
    if type(max_scan_bytes) is not int or not 1 <= max_scan_bytes <= MAX_SCAN_BYTES:
        raise ValueError("scope max_input_bytes must be 1..32GiB")
    return selected, sorted(set(splits)), max_rows, max_scan_rows, max_scan_bytes


def _verify_evidence(scope, parent_status_sha, audit, audit_sha, reservation,
                     reservation_sha, family, family_sha):
    if audit.get("status") != "PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE":
        raise ValueError("parent candidate audit is absent or not PASS")
    if audit.get("curation_status_sha256") != parent_status_sha:
        raise ValueError("parent audit is not bound to the supplied parent status")
    if reservation.get("status") != "PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE":
        raise ValueError("global reservation status is not qualified")
    output = reservation.get("output")
    if not isinstance(output, dict) or not isinstance(output.get("sha256"), str) or not HEX64.fullmatch(output["sha256"]):
        raise ValueError("global reservation status lacks an output digest")
    if (family.get("schema_version") != FAMILY_SCHEMA
            or family.get("status") != "PASS_GLOBAL_FAMILY_SPLIT_NOT_TRAINING_RELEASE"
            or family.get("parent_curation_status_sha256") != parent_status_sha
            or family.get("parent_audit_sha256") != audit_sha
            or family.get("reservation_status_sha256") != reservation_sha
            or family.get("reservation_roster_sha256") != output["sha256"]
            or type(family.get("cross_split_families")) is not int
            or family["cross_split_families"] != 0
            or type(family.get("train_cross_branch_families")) is not int
            or family["train_cross_branch_families"] != 0):
        raise ValueError("global family evidence is not bound/clean under the required contract")
    if family.get("coverage") != "FULL_PARENT_SELECTED_POOL":
        raise ValueError("family evidence does not cover the full parent pool")
    return {"parent_status_sha256": parent_status_sha,
            "parent_audit_sha256": audit_sha,
            "reservation_status_sha256": reservation_sha,
            "reservation_roster_sha256": output["sha256"],
            "family_evidence_sha256": family_sha,
            "family_evidence_schema": FAMILY_SCHEMA}


def _validate_record(record, split, stage):
    if not isinstance(record, dict) or not isinstance(record.get("metadata"), dict):
        raise ValueError("candidate row lacks record/metadata objects")
    meta = record["metadata"]
    sid = meta.get("source_id")
    if not isinstance(sid, str) or not sid:
        raise ValueError("row has unknown source lineage")
    if record.get("split") != split:
        raise ValueError("row split differs from parent shard cohort")
    if meta.get("selected_curriculum") != stage:
        raise ValueError("row curriculum differs from parent shard cohort")
    use = meta.get("use")
    if not isinstance(use, str) or not use.startswith("sft"):
        raise ValueError("SFT candidate shard contains non-SFT use")
    quality = meta.get("quality")
    if not isinstance(quality, dict):
        raise ValueError("row lacks quality decision")
    lineage = (record.get("source"), record.get("source_revision"), record.get("license"),
               meta.get("source_file"), meta.get("source_row"), meta.get("source_asset_sha256"))
    if (not all(isinstance(v, str) and v for v in lineage[:4])
            or type(lineage[4]) is not int or lineage[4] < 0
            or not isinstance(lineage[5], str) or not HEX64.fullmatch(lineage[5])):
        raise ValueError("row has incomplete source file/row/asset lineage")
    curation = meta.get("curation")
    if not isinstance(curation, dict) or not isinstance(curation.get("shuffle_key"), str) or not HEX64.fullmatch(curation["shuffle_key"]):
        raise ValueError("row lacks the parent independent shuffle key")
    family = curation.get("canonical_question_sha256")
    if not isinstance(family, str) or not HEX64.fullmatch(family):
        raise ValueError("row lacks a canonical family key")
    return meta, family


class ShardWriter:
    def __init__(self, output, rows_per_shard=5000):
        self.output = output
        self.rows_per_shard = rows_per_shard
        self.handles = OrderedDict()
        self.created = set()
        self.counts = Counter()
        self.bytes = Counter()
        self.digests = {}

    def write(self, split, source_id, record):
        cohort = (split, source_id)
        index = self.counts[cohort] // self.rows_per_shard
        relative = f"sft/{self.stage}/{split}/{source_id}/part-{index:05d}.jsonl"
        if relative not in self.handles:
            path = self.output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if len(self.handles) >= 16:
                _, old = self.handles.popitem(last=False)
                old.flush(); os.fsync(old.fileno()); old.close()
            flags = os.O_WRONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
            if relative in self.created:
                flags |= os.O_APPEND
            else:
                flags |= os.O_CREAT | os.O_EXCL
            fd = os.open(path, flags, 0o600)
            self.handles[relative] = os.fdopen(fd, "wb")
            self.handles.move_to_end(relative)
            if relative not in self.created:
                self.created.add(relative)
                self.digests[relative] = hashlib.sha256()
        else:
            self.handles.move_to_end(relative)
        raw = canonical_bytes(record) + b"\n"
        self.handles[relative].write(raw)
        self.digests[relative].update(raw)
        self.bytes[relative] += len(raw)
        self.counts[cohort] += 1

    def close(self):
        for handle in self.handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        self.handles.clear()
        outputs = {}
        for relative, digest in sorted(self.digests.items()):
            path = self.output / relative
            nbytes = path.stat(follow_symlinks=False).st_size
            if nbytes != self.bytes[relative] or sha256_file(path) != digest.hexdigest():
                raise ValueError("new shard failed read-back hash/byte verification")
            outputs[relative] = {"file": relative, "rows": sum(1 for _ in _iter_bounded_lines(path)),
                                "bytes": nbytes, "sha256": digest.hexdigest()}
        return outputs

    def abort(self):
        for handle in self.handles.values():
            try:
                handle.close()
            except OSError:
                pass
        self.handles.clear()


def _iter_bounded_lines(path):
    with stable_open(path, max_bytes=1 << 40) as (f, _):
        while True:
            line = f.readline(MAX_LINE_BYTES + 1)
            if not line:
                break
            if len(line) > MAX_LINE_BYTES or not line.endswith(b"\n"):
                raise ValueError("output shard has an oversized/unterminated line")
            yield line


def sha256_file(path, *, max_bytes=MAX_SCAN_BYTES):
    h = hashlib.sha256()
    with stable_open(Path(path), max_bytes=max_bytes) as (f, _):
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _iter_parent_shard(parent_dir, relative, entry, *, scan_bytes_left, scan_rows_left):
    if not isinstance(entry, dict) or type(entry.get("rows")) is not int or entry["rows"] < 0:
        raise ValueError("invalid parent shard row metadata")
    if type(entry.get("bytes")) is not int or entry["bytes"] < 0 or not isinstance(entry.get("sha256"), str) or not HEX64.fullmatch(entry["sha256"]):
        raise ValueError("invalid parent shard byte/hash metadata")
    rel = _safe_relative(entry.get("file", relative))
    path = parent_dir.joinpath(*rel.parts)
    cursor = parent_dir
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError("parent shard path contains a symlink")
    if not path.resolve().is_relative_to(parent_dir.resolve()) or path.is_symlink():
        raise ValueError("parent shard path escapes or is a symlink")
    h = hashlib.sha256()
    rows = total = 0
    with stable_open(path, max_bytes=max(entry["bytes"], 1)) as (f, before):
        while True:
            remaining = scan_bytes_left - total
            if rows >= scan_rows_left:
                if f.read(1):
                    raise ValueError("selected-source input scan exceeds explicit row cap")
                break
            raw = f.readline(min(MAX_LINE_BYTES + 1, remaining + 1))
            if not raw:
                break
            if len(raw) > MAX_LINE_BYTES or len(raw) > remaining or not raw.endswith(b"\n"):
                raise ValueError("parent shard row is oversized/unterminated or scan byte cap exceeded")
            h.update(raw); total += len(raw); rows += 1
            if total > entry["bytes"] or rows > entry["rows"]:
                raise ValueError("parent shard exceeds pinned byte/row count")
            yield _json(raw), raw
        if _file_identity(before) != _file_identity(os.fstat(f.fileno())):
            raise ValueError("parent shard changed during scan")
    if rows != entry["rows"] or total != entry["bytes"] or h.hexdigest() != entry["sha256"]:
        raise ValueError("parent shard rows/bytes/hash differ from curation status")


BLOCKER_SCOPE_HASH_FIELDS = {
    "release_blocker_registry_sha256",
    "release_blocker_source_output_sha256",
    "release_blocker_source_recipe_sha256",
    "release_blocker_source_implementation_sha256",
    "release_blocker_root_review_inventory_sha256",
}
BLOCKER_SCOPE_FIELD_MAP = {
    "release_blocker_source_output_sha256": "expected_source_output_sha256",
    "release_blocker_source_recipe_sha256": "expected_source_recipe_sha256",
    "release_blocker_source_implementation_sha256": "expected_source_implementation_sha256",
    "release_blocker_root_review_inventory_sha256": "expected_root_review_inventory_sha256",
}


def _validate_blocker_scope(scope, registry_path, registry_sha256):
    declared = {key for key in scope if isinstance(key, str) and key.startswith("release_blocker_")}
    allowed = BLOCKER_SCOPE_HASH_FIELDS | {"release_blocker_selector_kind"}
    unknown = declared - allowed
    if unknown:
        raise ValueError("scope contains unsupported release_blocker_* pin: " + sorted(unknown)[0])
    if registry_path is None:
        if declared:
            raise ValueError("scope declares release_blocker_* pins but CLI omitted the registry")
        return None
    if scope.get("release_blocker_registry_sha256") != registry_sha256:
        raise ValueError("scope does not bind the supplied blocker registry SHA")
    if not isinstance(registry_sha256, str) or not HEX64.fullmatch(registry_sha256):
        raise ValueError("blocker registry SHA-256 must be a lowercase 64-hex pin")
    if "release_blocker_selector_kind" in scope and scope["release_blocker_selector_kind"] != "source_byte_v1":
        raise ValueError("scope blocker selector kind is incompatible")
    expected = {}
    for field, argument in BLOCKER_SCOPE_FIELD_MAP.items():
        value = scope.get(field)
        if not isinstance(value, str) or not HEX64.fullmatch(value):
            raise ValueError("scope requires complete valid blocker pin: " + field)
        expected[argument] = value
    return expected


def produce(*, scope_path, scope_sha256, parent_status_path, parent_status_sha256,
            parent_audit_path, parent_audit_sha256, reservation_status_path,
            reservation_status_sha256, family_evidence_path, family_evidence_sha256,
            output_dir, tool_context_source=None, blocker_registry_path=None,
            blocker_registry_sha256=None):
    lineage_start = implementation_closure(PROJECT_ROOT, "scoped_candidate")
    output_dir = Path(output_dir)
    # Exclusive directory creation: never overwrite or clean an unknown attempt.
    output_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    writer = None
    db = None
    db_path = None
    status_owned_identity = None
    status_published = False
    try:
        scope, scope_sha = read_pinned_json(scope_path, scope_sha256)
        selected, splits, max_rows, max_scan_rows, max_scan_bytes = _source_scope(scope)
        if (blocker_registry_path is None) != (blocker_registry_sha256 is None):
            raise ValueError("blocker registry path and SHA must be supplied together")
        expected_blocker_pins = _validate_blocker_scope(
            scope, blocker_registry_path, blocker_registry_sha256)
        blockers = None
        if blocker_registry_path is not None:
            blockers = BlockerRegistry.load(
                blocker_registry_path, blocker_registry_sha256, **expected_blocker_pins)
            if blockers.selector_kind != "source_byte_v1":
                raise ValueError("scoped producer requires source-byte review selector")
        parent_path = Path(parent_status_path)
        parent, parent_sha = read_pinned_json(parent_path, parent_status_sha256)
        if parent.get("status") != "CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE":
            raise ValueError("parent is not a completed candidate pool")
        audit, audit_sha = read_pinned_json(parent_audit_path, parent_audit_sha256)
        reservation, reservation_sha = read_pinned_json(reservation_status_path, reservation_status_sha256)
        family, family_sha = read_pinned_json(family_evidence_path, family_evidence_sha256)
        validate_embedded(PROJECT_ROOT,parent,expected_stage='curation')
        validate_embedded(PROJECT_ROOT,audit,expected_stage='candidate_audit')
        validate_embedded(PROJECT_ROOT,reservation,expected_stage='question_reservation')
        validate_candidate_audit(
            PROJECT_ROOT,audit,candidate=parent,candidate_status_sha256=parent_sha,
            candidate_stage="curation",tokenizer_sha256=parent.get("tokenizer_sha256"),
            reservation=reservation,reservation_status_sha256=reservation_sha)
        constraints = _verify_evidence(scope, parent_sha, audit, audit_sha,
                                       reservation, reservation_sha, family, family_sha)
        parent_dir = parent_path.parent.resolve()
        outputs_map = parent.get("outputs")
        if not isinstance(outputs_map, dict) or not outputs_map:
            raise ValueError("parent curation status has no outputs")
        writer = ShardWriter(output_dir)
        writer.stage = scope["stage"]
        db_path = output_dir / ".scope-check.sqlite"
        db = sqlite3.connect(db_path)
        db.execute("CREATE TABLE ids(id TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE families(key TEXT PRIMARY KEY, split TEXT NOT NULL)")
        family_hash = hashlib.sha256()
        selected_counts = Counter(); cohorts = Counter(); source_counts = Counter()
        source_tokens = Counter(); source_targets = Counter()
        source_assets = set(); selected_records = 0; saw_tool_schema = False
        preexcluded_review_rows = 0
        examined = []
        last_source_keys = {}
        input_rows = input_bytes = 0
        selected_source_ids = {key[0] for key in selected}
        for relative, entry in sorted(outputs_map.items()):
            rel = _safe_relative(relative)
            if len(rel.parts) != 5:
                continue
            # The parent curator writes homogeneous sft/stage/split/source/part shards.
            # Use that status path metadata to avoid opening unrelated sources.
            if (rel.parts[0] != "sft" or rel.parts[1] != scope["stage"]
                    or rel.parts[2] not in splits or rel.parts[3] not in selected_source_ids
                    or not rel.parts[4].startswith("part-") or not rel.parts[4].endswith(".jsonl")):
                continue
            if len(examined) >= MAX_INPUT_SHARDS:
                raise ValueError("input shard count exceeds bound")
            if entry.get("file", relative) != relative:
                raise ValueError("parent shard file path differs from its status key")
            examined.append({"path": str(rel), "sha256": entry.get("sha256"), "bytes": entry.get("bytes"), "rows": entry.get("rows")})
            last_key = None
            for record, raw in _iter_parent_shard(parent_dir, str(rel), entry,
                    scan_bytes_left=max_scan_bytes-input_bytes,
                    scan_rows_left=max_scan_rows-input_rows):
                input_rows += 1; input_bytes += len(raw)
                if input_rows > max_scan_rows or input_bytes > max_scan_bytes:
                    raise ValueError("selected-source input scan exceeds explicit row/byte caps")
                meta, family_key = _validate_record(record, rel.parts[2], scope["stage"])
                sid = meta["source_id"]
                if sid != rel.parts[3]:
                    raise ValueError("row source_id differs from its parent cohort path")
                source_order_key = (rel.parts[2], sid)
                shuffle_key = meta["curation"]["shuffle_key"]
                previous_key = last_source_keys.get(source_order_key)
                if previous_key is not None and shuffle_key <= previous_key:
                    raise ValueError("parent source cohort is not globally sorted across shards")
                last_source_keys[source_order_key] = shuffle_key
                if meta["use"].startswith("rl_"):
                    raise ValueError("SFT cohort contains RL use")
                # The requested exact source/repo/revision/use tuple is the only selector.
                source_specs = [item for key, item in selected.items() if key[0] == sid]
                if not source_specs:
                    raise ValueError("selected source cohort contains an unrequested source ID")
                if any(item["source"] != record.get("source") for item in source_specs):
                    raise ValueError("selected source has mismatched repository lineage")
                possible = [item for item in source_specs if item["source_revision"] == record.get("source_revision")]
                if not possible:
                    raise ValueError("selected source has an unpinned revision")
                matching = [item for item in possible if item["use"] == meta["use"]]
                if not matching:
                    continue
                if len(matching) != 1:
                    raise ValueError("ambiguous source selector")
                spec = matching[0]
                if spec["source_asset_sha256s"] and meta["source_asset_sha256"] not in spec["source_asset_sha256s"]:
                    raise ValueError("selected source asset SHA is not in the frozen source pin")
                # Registry annotations only exclude exact, source/message-bound review rows.
                if blockers is not None and blockers.matches_source_record(record):
                    preexcluded_review_rows += 1
                    continue
                quality = meta["quality"]
                if quality.get("decision") != "candidate":
                    raise ValueError("selected scope contains a review/drop row")
                if record["license"].startswith("UNKNOWN"):
                    raise ValueError("selected scope contains an unresolved license marker")
                if last_key is not None and shuffle_key <= last_key:
                    raise ValueError("parent cohort shard is not sorted by independent shuffle key")
                last_key = shuffle_key
                sample_id = record.get("sample_id")
                if not isinstance(sample_id, str) or not HEX64.fullmatch(sample_id):
                    raise ValueError("selected row lacks canonical sample_id hash")
                try:
                    db.execute("INSERT INTO ids VALUES(?)", (sample_id,))
                except sqlite3.IntegrityError:
                    raise ValueError("duplicate selected sample_id") from None
                split = record["split"]
                previous = db.execute("SELECT split FROM families WHERE key=?", (family_key,)).fetchone()
                if previous is not None and previous[0] != split:
                    raise ValueError("selected canonical family crosses train/held-out splits")
                db.execute("INSERT OR IGNORE INTO families VALUES(?,?)", (family_key, split))
                family_hash.update(canonical_bytes([family_key, split]) + b"\n")
                # Message field values are preserved; tool-context transformation/recount remains the packer's job.
                definitions = meta.get("source_tool_schemas")
                if definitions not in (None, []):
                    saw_tool_schema = True
                writer.write(split, sid, record)
                selected_counts[f"selected_sft_{split}"] += 1
                source_counts[f"{sid}/{record['source_revision']}/{meta['use']}/{split}"] += 1
                cohorts[f"sft/{sid}/{meta['task']}/{meta['language']}/{split}"] += 1
                source_tokens[f"sft/{sid}/{split}"] += int(meta.get("token_count", 0))
                source_targets[f"sft/{sid}/{split}"] += int(meta.get("assistant_target_tokens", 0))
                source_assets.add(meta["source_asset_sha256"])
                selected_records += 1
                if selected_records > max_rows:
                    raise ValueError("selected rows exceed explicit scope maximum")
                if selected_records % 10000 == 0:
                    db.commit()
        db.commit()
        if not selected_records or not selected_counts.get("selected_sft_train"):
            raise ValueError("scope selected no training records")
        for spec in selected.values():
            key = f"{spec['source_id']}/{spec['source_revision']}/{spec['use']}/"
            if not any(name.startswith(key) and count for name, count in source_counts.items()):
                raise ValueError("an explicitly selected source/use pin has no matching rows")
        if any(selected_counts.get(f"selected_sft_{split}", 0) == 0 for split in splits):
            raise ValueError("an explicitly requested split has no selected records")
        if any(entry.get("sha256") is None for entry in examined):
            raise ValueError("input shard pin is incomplete")
        outputs = writer.close()
        writer = None
        db.close()
        db = None
        db_path.unlink()
        db_path = None
        tool_binding = scope.get("tool_context_binding")
        if saw_tool_schema and tool_binding is None:
            raise ValueError("tool-schema rows need a V5 recipe and implementation binding")
        if tool_binding is not None:
            tool_binding, tool_sha = validate_tool_context_pin(scope, tool_context_source)
        else:
            tool_sha = None
        code_sha = sha256_file(Path(__file__).resolve(), max_bytes=128 << 10)
        recipe = {
            "schema_version": PRODUCER_SCHEMA,
            "scope_request_sha256": scope_sha,
            "parent_status_sha256": parent_sha,
            "parent_audit_sha256": audit_sha,
            "global_constraints": constraints,
            "selector": {"branch": "sft", "stage": scope["stage"], "splits": splits,
                         "sources": sorted(selected.values(), key=lambda x:(x["source_id"],x["source_revision"],x["use"]))},
            "selector_code_sha256": code_sha,
            "parent_shards_examined": examined,
            "input_rows_scanned": input_rows, "input_bytes_scanned": input_bytes,
            "output_shards": outputs,
            "selected_counts": dict(selected_counts),
            "source_scope_counts": dict(source_counts),
            "selected_source_asset_sha256s": sorted(source_assets),
            "cohorts": dict(cohorts),
            "family_partition_digest_sha256": family_hash.hexdigest(),
            "tokenizer_sha256": parent.get("tokenizer_sha256"),
            "tool_context_binding": tool_binding,
            "tool_context_source_sha256": tool_sha,
            "preexcluded_review_rows": preexcluded_review_rows,
            "count_semantics": "source token/target counts are inherited pre-pack hints; offline packer must render V5 tool context, invalidate affected hints, and recompute exact encoded tokens/assistant targets",
            "release_status": "CANDIDATE_ONLY_ALL_SIX_RELEASE_GATES_OPEN",
        }
        if blockers is not None:
            recipe.update({
                "release_blocker_registry_sha256": blockers.sha256,
                "release_blocker_selector_kind": blockers.selector_kind,
                "release_blocker_source_output_sha256": blockers.source_output_sha256,
                "release_blocker_source_recipe_sha256": blockers.source_recipe_sha256,
                "release_blocker_source_implementation_sha256": blockers.source_implementation_sha256,
                "release_blocker_root_review_inventory_sha256": blockers.root_review_inventory_sha256,
            })
        recipe_sha = sha256_bytes(canonical_bytes(recipe))
        # Completion metadata is written before curation_status; consumers require that status and therefore cannot accept a partial attempt.
        completion = {"schema_version": "yuformer-sft-scoped-candidate-completion-v1",
                      "status": "COMPLETE_CANDIDATE_ONLY_NOT_TRAINING_RELEASE",
                      "recipe_sha256": recipe_sha, "output_shards_sha256": sha256_bytes(canonical_bytes(outputs)),
                      "selected_records": selected_records,
                      "preexcluded_review_rows": preexcluded_review_rows}
        if blockers is not None:
            completion["release_blocker_registry_sha256"] = blockers.sha256
        completion_path = output_dir / "scope_completion.json"
        with completion_path.open("xb") as f:
            payload = canonical_bytes(completion) + b"\n"; f.write(payload); f.flush(); os.fsync(f.fileno())
        completion_sha = sha256_bytes(payload)
        # Do not pass code reward source rows into the scoped SFT candidate auditor;
        # the global reservation proof remains separately bound above.
        parent_inputs = [x for x in parent.get("inputs", []) if isinstance(x, dict) and "source" not in x]
        status = {
            "status": "CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "counts": dict(selected_counts), "cohorts": dict(cohorts),
            "source_scope_counts": dict(source_counts),
            "serialized_tokens": dict(source_tokens), "assistant_targets": dict(source_targets),
            "tokenizer_sha256": parent.get("tokenizer_sha256"),
            "source_pins": {"scoped_producer.py": code_sha, "parent_source_pins": parent.get("source_pins", {})},
            "inputs": parent_inputs,
            "outputs": outputs,
            "scope": {"scope_id": scope.get("scope_id"), "branch": "sft", "stage": scope["stage"],
                      "splits": splits, "sources": recipe["selector"]["sources"]},
            "scoped_recipe": recipe, "scoped_recipe_sha256": recipe_sha,
            "scope_completion_sha256": completion_sha,
            "preexcluded_review_rows": preexcluded_review_rows,
            "remaining_gates": ["review", "quarantine", "teacher", "history_supervision", "split_contamination", "use_rights", "qualified packed release and training"],
            "release_gates": {name: "OPEN" for name in ("review","quarantine","teacher","history_supervision","split_contamination","use_rights")},
            "scope_warning": "Parent split labels are preserved. This status does not issue semantic/use receipts and does not clear excluded parent records.",
        }
        # Logical parent labels are bound by exact parsed-byte digests; artifact
        # storage is independent of the implementation checkout root.
        add_lineage(PROJECT_ROOT, "scoped_candidate", status, lineage_start,
                    input_bindings=[{"name":"scope","sha256":scope_sha256},{"name":"family_evidence","sha256":family_sha},*([{"name":"blocker_registry","sha256":blockers.sha256}] if blockers is not None else [])],
                    upstream_statuses=[
                        status_upstream_digest("curation","parent",str(Path(parent_path.parent.name)/parent_path.name),parent_sha,parent),
                        status_upstream_digest("candidate_audit","audit",str(Path(Path(parent_audit_path).parent.name)/Path(parent_audit_path).name),audit_sha,audit),
                        status_upstream_digest("question_reservation","reservation",str(Path(Path(reservation_status_path).parent.name)/Path(reservation_status_path).name),reservation_sha,reservation)])
        status_path = output_dir / "curation_status.json"
        payload = json.dumps(status, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
        fd = os.open(status_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0), 0o600)
        try:
            owned = os.fstat(fd)
            status_owned_identity = (owned.st_dev, owned.st_ino)
            with os.fdopen(fd, "wb") as f:
                view = memoryview(payload)
                while view:
                    written = f.write(view)
                    if written is None or written <= 0:
                        raise OSError("short final status write")
                    view = view[written:]
                f.flush(); os.fsync(f.fileno())
            status_published = True
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        return status
    except BaseException as exc:
        if writer is not None:
            writer.abort()
        if db is not None:
            try:
                db.close()
            except Exception:
                pass
        if db_path is not None:
            try:
                if db_path.is_file() and not db_path.is_symlink():
                    db_path.unlink()
            except OSError:
                pass
        if not status_published and status_owned_identity is not None:
            try:
                current = (output_dir / "curation_status.json").stat(follow_symlinks=False)
                if (current.st_dev, current.st_ino) == status_owned_identity:
                    (output_dir / "curation_status.json").unlink()
            except OSError:
                pass
        failure = {"status": "INCOMPLETE_NO_CURATION_STATUS", "error_type": type(exc).__name__}
        try:
            failure_path = output_dir / "failure.json"
            with failure_path.open("xb") as f:
                raw = canonical_bytes(failure) + b"\n"; f.write(raw); f.flush(); os.fsync(f.fileno())
        except OSError:
            pass
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scope", "parent-status", "parent-audit", "reservation-status", "family-evidence"):
        parser.add_argument("--" + name, required=True, type=Path)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tool-context-source", type=Path)
    parser.add_argument("--blocker-registry", type=Path)
    parser.add_argument("--blocker-registry-sha256")
    args = parser.parse_args(argv)
    produce(scope_path=args.scope, scope_sha256=args.scope_sha256,
            parent_status_path=args.parent_status, parent_status_sha256=args.parent_status_sha256,
            parent_audit_path=args.parent_audit, parent_audit_sha256=args.parent_audit_sha256,
            reservation_status_path=args.reservation_status, reservation_status_sha256=args.reservation_status_sha256,
            family_evidence_path=args.family_evidence, family_evidence_sha256=args.family_evidence_sha256,
            output_dir=args.output, tool_context_source=args.tool_context_source,
            blocker_registry_path=args.blocker_registry,
            blocker_registry_sha256=args.blocker_registry_sha256)


if __name__ == "__main__":
    main()

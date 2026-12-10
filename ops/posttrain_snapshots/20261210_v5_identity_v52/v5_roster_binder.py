#!/usr/bin/env python3
"""One-pass identity/roster binder for the V5 candidate corpus.

This writes candidate identity evidence only. It does not pack, open SQLite,
hash packed token arrays, create release-gate receipts, or authorize training.
The live V5 source/roster paths are supplied by a reviewed, SHA-pinned plan.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import heapq
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any, Iterator

HEX64 = re.compile(r"^[0-9a-f]{64}$")
MAX_SOURCE_BYTES = 15_000_000_000
MAX_PACK_ROSTER_BYTES = 128 << 20
MAX_OUTPUT_BYTES = 2 << 30
MAX_LINE_BYTES = 8 << 20
CHUNK_BYTES = 1 << 20
MAX_PLAN_BYTES = 8 << 20
MAX_MANIFEST_BYTES = 64 << 10
MAX_STATUS_BYTES = 512 << 10
MAX_METADATA_OUTPUT_BYTES = 8 << 20
FAILURE_OUTPUT_RESERVE_BYTES = MAX_METADATA_OUTPUT_BYTES
MAX_PROGRESS_BYTES = 1 << 20
PROGRESS_CHECKPOINT_BYTES = 256 << 20
MAX_SOURCE_ASSETS_PER_SCOPE = 4096
MAX_USES_PER_SCOPE = 8
MAX_SOURCE_ID_BYTES = 128
SFT_TRAINING_USES = frozenset({"sft", "sft_math", "sft_code", "sft_bilingual"})
RL_TRAINING_USES = frozenset({"rl_math", "rl_code"})


class BinderError(RuntimeError):
    """Stable fail-closed error that does not include any sample content."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class OutputBudget:
    """Count bytes actually written; reserve bounded room for failure evidence."""

    def __init__(self):
        self.bytes_written = 0

    def ensure(self, amount: int, *, failure_artifact: bool = False) -> None:
        ceiling = MAX_OUTPUT_BYTES if failure_artifact else MAX_OUTPUT_BYTES - FAILURE_OUTPUT_RESERVE_BYTES
        if type(amount) is not int or amount < 0 or self.bytes_written + amount > ceiling:
            raise BinderError("E_TOTAL_OUTPUT_BYTE_CAP")

    def record(self, amount: int) -> None:
        if type(amount) is not int or amount < 0 or self.bytes_written + amount > MAX_OUTPUT_BYTES:
            raise BinderError("E_TOTAL_OUTPUT_BYTE_CAP")
        self.bytes_written += amount


class ProgressJournal:
    """Append-only, fsynced progress without sample or prompt content."""

    def __init__(self, path: Path, *, counters: dict[str, int], output_budget: OutputBudget):
        self.path = path
        if not hasattr(os, "O_NOFOLLOW"):
            raise BinderError("E_PROGRESS_NOFOLLOW_UNAVAILABLE")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
        try:
            fd = os.open(path, flags, 0o600)
        except OSError as exc:
            raise BinderError("E_PROGRESS_CREATE") from exc
        self.handle = os.fdopen(fd, "wb", buffering=0)
        self.digest = hashlib.sha256()
        self.bytes_written = 0
        self.next_checkpoint = PROGRESS_CHECKPOINT_BYTES
        self.closed = False
        self.published = False
        self.destination: Path | None = None
        self.publication_result: dict[str, Any] | None = None
        self.phase = "PROGRESS_INITIALIZED"
        self.current = {"kind": None, "ordinal": 0, "bytes": 0,
                        "rows": 0, "expected_bytes": 0}
        self.counters = counters
        self.output_budget = output_budget
        self.scope_receipts: list[dict[str, Any]] = []
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError as exc:
            try:
                self.close_partial()
            except BaseException as close_exc:
                try:
                    exc.add_note("progress cleanup failed: " + type(close_exc).__name__)
                except AttributeError:
                    pass
            raise BinderError("E_PROGRESS_DIRECTORY_FSYNC") from exc
        try:
            self.event(self.phase)
        except BaseException as primary:
            try:
                self.close_partial()
            except BaseException as close_exc:
                try:
                    primary.add_note("progress cleanup failed: " + type(close_exc).__name__)
                except AttributeError:
                    pass
            raise

    def _write_event(self, event: dict[str, Any]) -> None:
        if self.closed:
            raise BinderError("E_PROGRESS_CLOSED")
        raw = _canonical_json_bytes(event) + b"\n"
        if self.bytes_written + len(raw) > MAX_PROGRESS_BYTES:
            raise BinderError("E_PROGRESS_BYTE_CAP")
        self.output_budget.ensure(len(raw))
        view = memoryview(raw)
        offset = 0
        while offset < len(view):
            written = self.handle.write(view[offset:])
            if not written:
                raise BinderError("E_PROGRESS_SHORT_WRITE")
            self.digest.update(view[offset:offset + written])
            self.bytes_written += written
            self.output_budget.record(written)
            offset += written
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def event(self, phase: str, *, scope_ordinal: int = 0,
              artifact_kind: str | None = None, artifact_ordinal: int = 0,
              artifact_bytes: int = 0, artifact_rows: int = 0,
              artifact_expected_bytes: int = 0) -> None:
        self.phase = phase
        self.current = {"kind": artifact_kind, "ordinal": artifact_ordinal,
                        "bytes": artifact_bytes, "rows": artifact_rows,
                        "expected_bytes": artifact_expected_bytes}
        self._write_event({
            "phase": phase,
            "scope_ordinal": scope_ordinal,
            "artifact_kind": artifact_kind,
            "artifact_ordinal": artifact_ordinal,
            "artifact_bytes": artifact_bytes,
            "artifact_rows": artifact_rows,
            "artifact_expected_bytes": artifact_expected_bytes,
            "source_bytes_read": self.counters["source_bytes_read"],
            "pack_roster_bytes_read": self.counters["pack_roster_bytes_read"],
            "source_rows_read": self.counters["records_read"],
            "pack_roster_lines_read": self.counters["pack_roster_lines"],
            "output_bytes_written_before_event": self.output_budget.bytes_written,
            "scope_receipts_published": len(self.scope_receipts),
        })

    def artifact_started(self, kind: str, ordinal: int, expected_bytes: int) -> None:
        self.event(f"{kind}_STARTED", artifact_kind=kind,
                   artifact_ordinal=ordinal, artifact_bytes=0,
                   artifact_rows=0, artifact_expected_bytes=expected_bytes)

    def note_artifact(self, kind: str, ordinal: int, artifact_bytes: int,
                      artifact_rows: int, expected_bytes: int) -> None:
        self.current = {"kind": kind, "ordinal": ordinal,
                        "bytes": artifact_bytes, "rows": artifact_rows,
                        "expected_bytes": expected_bytes}

    def artifact_progress(self, kind: str, ordinal: int, amount: int,
                          artifact_bytes: int, artifact_rows: int) -> None:
        if self.counters["source_bytes_read"] + self.counters["pack_roster_bytes_read"] >= self.next_checkpoint:
            self.event(f"{kind}_READ_PROGRESS", artifact_kind=kind,
                       artifact_ordinal=ordinal, artifact_bytes=artifact_bytes,
                       artifact_rows=artifact_rows,
                       artifact_expected_bytes=self.current["expected_bytes"])
            self.next_checkpoint = ((self.counters["source_bytes_read"] +
                                     self.counters["pack_roster_bytes_read"])
                                    // PROGRESS_CHECKPOINT_BYTES + 1) * PROGRESS_CHECKPOINT_BYTES

    def artifact_completed(self, kind: str, ordinal: int, artifact_bytes: int,
                           artifact_rows: int) -> None:
        self.event(f"{kind}_COMPLETE", artifact_kind=kind,
                   artifact_ordinal=ordinal, artifact_bytes=artifact_bytes,
                   artifact_rows=artifact_rows,
                   artifact_expected_bytes=artifact_bytes)

    def publish(self, destination: Path, *, publisher) -> dict[str, Any]:
        self.event("PROGRESS_STREAM_CLOSED")
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()
        self.closed = True
        self.destination = destination
        method = publisher(self.path, destination)
        self.published = True
        self.publication_result = {"path": str(destination), "bytes": self.bytes_written,
                                   "sha256": self.digest.hexdigest(),
                                   "publication_method": method, "write_once": True}
        return self.publication_result

    def close_partial(self) -> None:
        if not self.closed:
            try:
                self.handle.flush()
                os.fsync(self.handle.fileno())
            finally:
                self.handle.close()
                self.closed = True


def _positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _nonnegative_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON object key")
        out[key] = value
    return out


def _reject_constant(_value):
    raise ValueError("non-finite JSON constant")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _strict_json(raw: bytes, *, cap: int) -> Any:
    if not isinstance(raw, bytes) or len(raw) > cap:
        raise BinderError("E_JSON_BYTE_CAP")
    try:
        text = raw.decode("utf-8", errors="strict")
        value = json.loads(text, object_pairs_hook=_unique_pairs,
                           parse_constant=_reject_constant,
                           parse_float=_finite_float)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise BinderError("E_JSON_INVALID") from exc
    return value


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise BinderError("E_JSON_SERIALIZATION") from exc


def scope_identity_sha256(identity: dict[str, Any], api=None) -> str:
    """Call the pinned release_gate identity API when supplied."""
    if not isinstance(identity, dict):
        raise BinderError("E_SCOPE_IDENTITY_SHAPE")
    if api is not None:
        try:
            result = api(identity)
        except Exception as exc:
            raise BinderError("E_SCOPE_IDENTITY_API") from exc
        if not _valid_sha(result):
            raise BinderError("E_SCOPE_IDENTITY_API")
        return result
    return hashlib.sha256(_canonical_json_bytes(identity)).hexdigest()


def _stat_identity(info: os.stat_result) -> dict[str, int | bool]:
    return {
        "device": info.st_dev,
        "inode": info.st_ino,
        "size_bytes": info.st_size,
        "mode": stat.S_IMODE(info.st_mode),
        "nlink": info.st_nlink,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
        "regular": stat.S_ISREG(info.st_mode),
        "symlink": stat.S_ISLNK(info.st_mode),
    }


def _same_stat(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino, left.st_size, left.st_mode, left.st_nlink,
            left.st_mtime_ns, left.st_ctime_ns) == (
            right.st_dev, right.st_ino, right.st_size, right.st_mode, right.st_nlink,
            right.st_mtime_ns, right.st_ctime_ns)


def _checked_path(path: Path, root: Path) -> Path:
    path = Path(path)
    root = Path(root).resolve(strict=True)
    try:
        resolved = path.resolve(strict=True)
        relative = resolved.relative_to(root)
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise BinderError("E_PATH_OUTSIDE_ROOT_OR_MISSING") from exc
    if path.is_symlink():
        raise BinderError("E_PATH_SYMLINK")
    current = root
    for component in relative.parts[:-1]:
        current = current / component
        try:
            info = current.lstat()
        except OSError as exc:
            raise BinderError("E_PATH_PARENT_STAT") from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise BinderError("E_PATH_PARENT_TYPE")
    return resolved


@contextmanager
def _stable_binary(path: Path, *, expected_bytes: int, root: Path,
                   byte_cap: int) -> Iterator[tuple[Any, os.stat_result]]:
    if type(expected_bytes) is not int or expected_bytes < 0 or expected_bytes > byte_cap:
        raise BinderError("E_INPUT_BYTE_CAP")
    checked = _checked_path(path, root)
    try:
        before_path = checked.lstat()
    except OSError as exc:
        raise BinderError("E_INPUT_STAT") from exc
    if (not stat.S_ISREG(before_path.st_mode) or before_path.st_nlink != 1
            or before_path.st_size != expected_bytes):
        raise BinderError("E_INPUT_IDENTITY_PRE")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if not hasattr(os, "O_NOFOLLOW"):
        raise BinderError("E_O_NOFOLLOW_UNAVAILABLE")
    flags |= os.O_NOFOLLOW
    try:
        fd = os.open(checked, flags)
    except OSError as exc:
        raise BinderError("E_INPUT_OPEN") from exc
    stream = None
    primary = None
    try:
        opened = os.fstat(fd)
        if not _same_stat(before_path, opened):
            raise BinderError("E_INPUT_IDENTITY_OPEN")
        stream = os.fdopen(fd, "rb", buffering=0)
        fd = -1
        yield stream, opened
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            if stream is not None:
                after_fd = os.fstat(stream.fileno())
                after_path = checked.lstat()
                if not _same_stat(after_fd, before_path) or not _same_stat(after_path, before_path):
                    if primary is None:
                        raise BinderError("E_INPUT_IDENTITY_POST")
                    try:
                        primary.add_note("input stat changed after primary failure")
                    except AttributeError:
                        pass
                stream.close()
            elif fd >= 0:
                os.close(fd)
        except BaseException as cleanup_exc:
            if primary is None:
                raise cleanup_exc
            try:
                primary.add_note("input close/stat verification also failed: " + type(cleanup_exc).__name__)
            except AttributeError:
                pass


def _read_exact_lines(stream, *, expected_bytes: int, line_cap: int,
                      byte_counter: list[int], on_read=None) -> Iterator[bytes]:
    """Read exactly expected_bytes in fixed chunks; never probe one byte past it."""
    remaining = expected_bytes
    carry = bytearray()
    while remaining:
        block = stream.read(min(CHUNK_BYTES, remaining))
        if not block:
            raise BinderError("E_INPUT_TRUNCATED")
        remaining -= len(block)
        byte_counter[0] += len(block)
        if on_read is not None:
            on_read(len(block))
        carry.extend(block)
        start = 0
        while True:
            end = carry.find(b"\n", start)
            if end < 0:
                if len(carry) - start > line_cap:
                    raise BinderError("E_LINE_BYTE_CAP")
                if start:
                    del carry[:start]
                break
            if end + 1 - start > line_cap:
                raise BinderError("E_LINE_BYTE_CAP")
            yield bytes(carry[start:end + 1])
            start = end + 1
    if carry:
        if len(carry) > line_cap:
            raise BinderError("E_LINE_BYTE_CAP")
        yield bytes(carry)


def _read_small(path: Path, *, root: Path, cap: int) -> tuple[bytes, str, dict, dict]:
    try:
        before = path.lstat()
    except OSError as exc:
        raise BinderError("E_METADATA_STAT") from exc
    if (not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode)
            or before.st_nlink != 1 or before.st_size > cap):
        raise BinderError("E_METADATA_CAP_OR_TYPE")
    chunks = []
    total = 0
    with _stable_binary(path, expected_bytes=before.st_size, root=root,
                        byte_cap=cap) as (stream, _opened):
        remaining = before.st_size
        while remaining:
            block = stream.read(min(CHUNK_BYTES, remaining))
            if not block:
                raise BinderError("E_METADATA_TRUNCATED")
            chunks.append(block)
            total += len(block)
            remaining -= len(block)
    raw = b"".join(chunks)
    if len(raw) != before.st_size:
        raise BinderError("E_METADATA_BYTE_COUNT")
    after = path.lstat()
    if not _same_stat(before, after):
        raise BinderError("E_METADATA_STAT_CHANGED")
    return (raw, hashlib.sha256(raw).hexdigest(), _stat_identity(before),
            _stat_identity(after))


def _load_publication_helper(repo_root: Path, expected_sha256: str):
    helper_path = repo_root / "sft/src/yuformer_sft/publication.py"
    raw, digest, _, _ = _read_small(helper_path, root=repo_root, cap=128 << 10)
    if digest != expected_sha256:
        raise BinderError("E_PUBLICATION_HELPER_PIN")
    module_name = "v5_binder_pinned_publication"
    spec = importlib.util.spec_from_file_location(module_name, helper_path)
    if spec is None or spec.loader is None:
        raise BinderError("E_PUBLICATION_HELPER_IMPORT")
    module = importlib.util.module_from_spec(spec)
    try:
        exec(compile(raw, str(helper_path), "exec"), module.__dict__)
    except Exception as exc:
        raise BinderError("E_PUBLICATION_HELPER_IMPORT") from exc
    if not callable(getattr(module, "publish_partial_once", None)):
        raise BinderError("E_PUBLICATION_HELPER_API")
    return module.publish_partial_once, digest


def _load_scope_identity_api(repo_root: Path, expected_sha256: str):
    source_path = repo_root / "sft/src/yuformer_sft/release_gate.py"
    raw, digest, _, _ = _read_small(source_path, root=repo_root, cap=512 << 10)
    if digest != expected_sha256:
        raise BinderError("E_RELEASE_GATE_SOURCE_PIN")
    spec = importlib.util.spec_from_file_location("v5_binder_pinned_release_gate", source_path)
    if spec is None or spec.loader is None:
        raise BinderError("E_RELEASE_GATE_IMPORT")
    module = importlib.util.module_from_spec(spec)
    try:
        exec(compile(raw, str(source_path), "exec"), module.__dict__)
    except Exception as exc:
        raise BinderError("E_RELEASE_GATE_IMPORT") from exc
    api = getattr(module, "_identity_sha256", None)
    if not callable(api):
        raise BinderError("E_RELEASE_GATE_SCOPE_API")
    return api, digest


def _write_once_bytes(destination: Path, content: bytes, *, publisher,
                      output_budget: int, total_budget: OutputBudget,
                      failure_artifact: bool = False) -> dict[str, Any]:
    if not isinstance(content, bytes) or len(content) > output_budget:
        raise BinderError("E_OUTPUT_BYTE_CAP")
    total_budget.ensure(len(content), failure_artifact=failure_artifact)
    if destination.exists() or destination.is_symlink():
        raise BinderError("E_OUTPUT_EXISTS")
    parent = destination.parent
    if not parent.is_dir() or parent.is_symlink():
        raise BinderError("E_OUTPUT_PARENT")
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists() or partial.is_symlink():
        raise BinderError("E_OUTPUT_PARTIAL_EXISTS")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    if not hasattr(os, "O_NOFOLLOW"):
        raise BinderError("E_O_NOFOLLOW_UNAVAILABLE")
    flags |= os.O_NOFOLLOW
    try:
        fd = os.open(partial, flags, 0o600)
    except OSError as exc:
        raise BinderError("E_OUTPUT_PARTIAL_CREATE") from exc
    digest = hashlib.sha256()
    written = 0
    try:
        with os.fdopen(fd, "wb", buffering=0) as handle:
            view = memoryview(content)
            while written < len(content):
                chunk = view[written:written + CHUNK_BYTES]
                count = handle.write(chunk)
                if not count:
                    raise BinderError("E_OUTPUT_SHORT_WRITE")
                written += count
                digest.update(chunk[:count])
                total_budget.record(count)
            handle.flush()
            os.fsync(handle.fileno())
        method = publisher(partial, destination)
    except BaseException:
        # Partial or already-published evidence is deliberately retained.
        raise
    return {"path": str(destination), "bytes": written,
            "sha256": digest.hexdigest(), "publication_method": method,
            "write_once": True}


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and HEX64.fullmatch(value) is not None


def _parse_record(raw_line: bytes, *, expected_split: str, expected_branch: str,
                  expected_source_id: str) -> dict[str, Any]:
    raw_json = raw_line[:-1] if raw_line.endswith(b"\n") else raw_line
    record = _strict_json(raw_json, cap=MAX_LINE_BYTES)
    if not isinstance(record, dict):
        raise BinderError("E_RECORD_SHAPE")
    sample_id = record.get("sample_id")
    split = record.get("split")
    metadata = record.get("metadata")
    if not isinstance(sample_id, str) or HEX64.fullmatch(sample_id) is None:
        raise BinderError("E_SAMPLE_ID_SHAPE")
    if split != expected_split or not isinstance(metadata, dict):
        raise BinderError("E_RECORD_SPLIT_OR_METADATA")
    source_id = metadata.get("source_id")
    if (not isinstance(source_id, str) or not source_id
            or source_id != expected_source_id
            or len(source_id) > MAX_SOURCE_ID_BYTES):
        raise BinderError("E_SOURCE_ID_COHORT_MISMATCH")
    quality = metadata.get("quality")
    curation = metadata.get("curation")
    use = metadata.get("use")
    source_asset_sha256 = metadata.get("source_asset_sha256")
    if not isinstance(quality, dict) or quality.get("decision") != "candidate":
        raise BinderError("E_RECORD_NOT_CANDIDATE")
    if not isinstance(curation, dict):
        raise BinderError("E_RECORD_SHUFFLE_METADATA")
    shuffle_key = curation.get("shuffle_key")
    if not _valid_sha(shuffle_key):
        raise BinderError("E_SHUFFLE_KEY")
    if not isinstance(use, str) or not use or len(use) > 64:
        raise BinderError("E_TRAINING_USE")
    if expected_branch == "sft" and use not in SFT_TRAINING_USES:
        raise BinderError("E_SFT_TRAINING_USE")
    if expected_branch == "rl" and use not in RL_TRAINING_USES:
        raise BinderError("E_RL_TRAINING_USE")
    if source_asset_sha256 is not None and not _valid_sha(source_asset_sha256):
        raise BinderError("E_SOURCE_ASSET_SHA_SHAPE")
    # Return only identity-bearing fields. Prompt/answer/messages are discarded.
    return {"sample_id": sample_id, "shuffle_key": shuffle_key,
            "use": use,
            "source_asset_sha256": source_asset_sha256}


def _shard_records(entry: dict[str, Any], *, root: Path, branch: str,
                   stage: str, split: str, source_observations: list,
                   counters: dict[str, int], progress: ProgressJournal) -> Iterator[tuple[str, dict[str, Any]]]:
    path = Path(entry["path"])
    expected_bytes = entry["bytes"]
    ordinal = entry["artifact_ordinal"]
    expected_source_id = entry["cohort"].split("/")[3]
    digest = hashlib.sha256()
    rows = 0
    byte_counter = [0]
    previous_key = None
    progress.artifact_started("SOURCE", ordinal, expected_bytes)
    try:
        def counted_read(amount: int) -> None:
            counters["source_bytes_read"] += amount
            if counters["source_bytes_read"] > MAX_SOURCE_BYTES:
                raise BinderError("E_SOURCE_TOTAL_BYTE_CAP")
            progress.note_artifact("SOURCE", ordinal, byte_counter[0], rows, expected_bytes)
            progress.artifact_progress("SOURCE", ordinal, amount, byte_counter[0], rows)
        with _stable_binary(path, expected_bytes=expected_bytes, root=root,
                            byte_cap=MAX_SOURCE_BYTES) as (stream, before):
            for raw_line in _read_exact_lines(stream, expected_bytes=expected_bytes,
                                              line_cap=MAX_LINE_BYTES,
                                              byte_counter=byte_counter,
                                              on_read=counted_read):
                digest.update(raw_line)
                rows += 1
                progress.note_artifact("SOURCE", ordinal, byte_counter[0], rows, expected_bytes)
                record = _parse_record(raw_line, expected_split=split,
                                       expected_branch=branch,
                                       expected_source_id=expected_source_id)
                key = record["shuffle_key"]
                if previous_key is not None and key <= previous_key:
                    raise BinderError("E_SOURCE_SHUFFLE_ORDER")
                previous_key = key
                counters["records_read"] += 1
                yield key, record
                del record
        if rows != entry["rows"]:
            raise BinderError("E_SOURCE_ROW_COUNT")
        observed_sha = digest.hexdigest()
        if observed_sha != entry["expected_sha256"]:
            raise BinderError("E_SOURCE_SHA_MISMATCH")
        after = path.lstat()
        if not _same_stat(before, after):
            raise BinderError("E_SOURCE_STAT_CHANGED")
        source_observations.append({
            "branch": branch, "stage": stage, "split": split,
            "path": str(path), "rows": rows, "bytes": byte_counter[0],
            "expected_sha256": entry["expected_sha256"], "observed_sha256": observed_sha,
            "stat_before": _stat_identity(before), "stat_after": _stat_identity(after),
            "stat_after_matches_before": True,
            "content_sha_verified": True,
        })
        progress.artifact_completed("SOURCE", ordinal, byte_counter[0], rows)
    except Exception:
        # Interleaved generators can otherwise leave another artifact current.
        progress.note_artifact("SOURCE", ordinal, byte_counter[0], rows, expected_bytes)
        progress.phase = "SOURCE_FAILED"
        raise


def _source_stream(entries: list[dict[str, Any]], *, root: Path, branch: str,
                   stage: str, split: str, source_observations: list,
                   counters: dict[str, int], progress: ProgressJournal) -> Iterator[dict[str, Any]]:
    cohorts: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        cohort = entry["cohort"]
        cohorts.setdefault(cohort, []).append(entry)
    streams = []
    for cohort in sorted(cohorts):
        files = sorted(cohorts[cohort], key=lambda x: x["relative_path"])
        def stream_cohort(files=files):
            previous = None
            for item in files:
                for key, record in _shard_records(item, root=root, branch=branch,
                                                  stage=stage, split=split,
                                                  source_observations=source_observations,
                                                  counters=counters, progress=progress):
                    if previous is not None and key <= previous:
                        raise BinderError("E_COHORT_SHUFFLE_ORDER")
                    previous = key
                    yield key, record
        streams.append(iter(stream_cohort()))
    heap = []
    try:
        for index, stream in enumerate(streams):
            try:
                key, record = next(stream)
            except StopIteration:
                continue
            heapq.heappush(heap, (key, index, record))
        previous_global = None
        while heap:
            key, index, record = heapq.heappop(heap)
            if previous_global is not None and key <= previous_global:
                raise BinderError("E_GLOBAL_SHUFFLE_ORDER")
            previous_global = key
            yield record
            try:
                next_key, next_record = next(streams[index])
            except StopIteration:
                continue
            heapq.heappush(heap, (next_key, index, next_record))
    finally:
        for stream in streams:
            close = getattr(stream, "close", None)
            if callable(close):
                close()


def _pack_roster_ids(pack: dict[str, Any], *, root: Path,
                     counters: dict[str, int], progress: ProgressJournal,
                     artifact_ordinal: int) -> Iterator[str]:
    path = Path(pack["pack_records_path"])
    expected_bytes = pack["pack_records_bytes"]
    expected_sha = pack["pack_records_sha256"]
    digest = hashlib.sha256()
    line_count = 0
    byte_counter = [0]
    progress.artifact_started("PACK_ROSTER", artifact_ordinal, expected_bytes)
    try:
        def counted_read(amount: int) -> None:
            counters["pack_roster_bytes_read"] += amount
            if counters["pack_roster_bytes_read"] > MAX_PACK_ROSTER_BYTES:
                raise BinderError("E_PACK_ROSTER_TOTAL_CAP")
            progress.note_artifact("PACK_ROSTER", artifact_ordinal, byte_counter[0],
                                   line_count, expected_bytes)
            progress.artifact_progress("PACK_ROSTER", artifact_ordinal, amount,
                                       byte_counter[0], line_count)
        with _stable_binary(path, expected_bytes=expected_bytes, root=root,
                            byte_cap=MAX_PACK_ROSTER_BYTES) as (stream, before):
            for raw_line in _read_exact_lines(stream, expected_bytes=expected_bytes,
                                              line_cap=MAX_LINE_BYTES,
                                              byte_counter=byte_counter,
                                              on_read=counted_read):
                progress.note_artifact("PACK_ROSTER", artifact_ordinal,
                                       byte_counter[0], line_count + 1, expected_bytes)
                digest.update(raw_line)
                raw_json = raw_line[:-1] if raw_line.endswith(b"\n") else raw_line
                row = _strict_json(raw_json, cap=MAX_LINE_BYTES)
                if not isinstance(row, dict) or type(row.get("pack")) is not int \
                        or row.get("pack") != line_count \
                        or type(row.get("padding_only")) is not bool \
                        or not isinstance(row.get("sample_ids"), list):
                    raise BinderError("E_PACK_ROSTER_SHAPE")
                expected_padding = line_count >= pack["real_packs"]
                if (row["padding_only"] is not expected_padding
                        or row["padding_only"] != (not row["sample_ids"])):
                    raise BinderError("E_PACK_ROSTER_PADDING_SHAPE")
                line_count += 1
                for sample_id in row["sample_ids"]:
                    if not isinstance(sample_id, str) or HEX64.fullmatch(sample_id) is None:
                        raise BinderError("E_PACK_ROSTER_ID_SHAPE")
                    yield sample_id
        if digest.hexdigest() != expected_sha or byte_counter[0] != expected_bytes:
            raise BinderError("E_PACK_ROSTER_SHA_MISMATCH")
        if line_count != pack["num_packs"]:
            raise BinderError("E_PACK_ROSTER_PACK_COUNT")
        counters["pack_roster_lines"] += line_count
        pack["observed_pack_roster_sha256"] = digest.hexdigest()
        pack["observed_pack_roster_bytes"] = byte_counter[0]
        pack["pack_roster_stat_before"] = _stat_identity(before)
        after = path.lstat()
        if not _same_stat(before, after):
            raise BinderError("E_PACK_ROSTER_STAT_CHANGED")
        pack["pack_roster_stat_after"] = _stat_identity(after)
        pack["pack_roster_stat_after_matches_before"] = True
        progress.artifact_completed("PACK_ROSTER", artifact_ordinal,
                                    byte_counter[0], line_count)
    except Exception:
        # Interleaved generators can otherwise leave another artifact current.
        progress.note_artifact("PACK_ROSTER", artifact_ordinal, byte_counter[0], line_count, expected_bytes)
        progress.phase = "PACK_ROSTER_FAILED"
        raise


def _verify_pack_manifest(pack: dict[str, Any], *, pack_root: Path,
                          curation_sha256: str, identity_api) -> dict[str, Any]:
    manifest_path = Path(pack["manifest_path"])
    raw, observed_sha, manifest_stat_before, manifest_stat_after = _read_small(
        manifest_path, root=pack_root, cap=MAX_MANIFEST_BYTES)
    if observed_sha != pack["manifest_sha256"]:
        raise BinderError("E_PACK_MANIFEST_SHA_MISMATCH")
    manifest = _strict_json(raw, cap=MAX_MANIFEST_BYTES)
    if not isinstance(manifest, dict) or manifest.get("status") != "PACKED_CANDIDATE_NOT_TRAINING_RELEASE":
        raise BinderError("E_PACK_MANIFEST_STATUS")
    identity = manifest.get("input_identity")
    counts = manifest.get("counts")
    audit = manifest.get("audit_files")
    file_entries = manifest.get("files")
    expected_seq_len = 8192 if pack["stage"] == "8k" else 32768
    if (not isinstance(identity, dict) or identity.get("curation_status_sha256") != curation_sha256
            or identity.get("stage") != pack["stage"] or identity.get("split") != pack["split"]
            or not isinstance(counts, dict) or type(counts.get("records")) is not int
            or counts["records"] != pack["record_count"]
            or manifest.get("seq_len") != expected_seq_len
            or manifest.get("stored_width") != expected_seq_len + 1
            or type(manifest.get("num_packs")) is not int or manifest["num_packs"] < 1
            or type(counts.get("real_packs")) is not int
            or type(counts.get("padding_packs")) is not int
            or counts["real_packs"] < 1 or counts["padding_packs"] < 0
            or counts["real_packs"] + counts["padding_packs"] != manifest["num_packs"]
            or not isinstance(file_entries, dict)
            or set(file_entries) != {"tokens", "targets", "boundaries", "offsets"}
            or not isinstance(audit, dict) or not isinstance(audit.get("pack_records.jsonl"), dict)):
        raise BinderError("E_PACK_MANIFEST_SCOPE")
    record_entry = audit["pack_records.jsonl"]
    roster_path = manifest_path.parent / record_entry.get("path", "pack_records.jsonl")
    roster_bytes = record_entry.get("bytes")
    roster_sha = record_entry.get("sha256")
    if (type(roster_bytes) is not int or not 0 <= roster_bytes <= MAX_PACK_ROSTER_BYTES
            or not _valid_sha(roster_sha)
            or roster_bytes != pack["pack_records_bytes"]
            or roster_sha != pack["pack_records_sha256"]):
        raise BinderError("E_PACK_ROSTER_MANIFEST_SCOPE")
    # The packed arrays are stat-only here. Their contents are not hashed/read.
    checked_outputs = []
    for name, entry in sorted(file_entries.items()):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise BinderError("E_PACK_FILE_ENTRY")
        output_path = manifest_path.parent / entry["path"]
        st = _checked_path(output_path, manifest_path.parent)
        info = st.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or type(entry.get("bytes")) is not int or info.st_size != entry["bytes"]
                or not _valid_sha(entry.get("sha256"))):
            raise BinderError("E_PACK_FILE_STAT")
        checked_outputs.append({"name": name, "path": str(st),
                                "declared_sha256": entry["sha256"],
                                "declared_bytes": entry["bytes"],
                                "stat": _stat_identity(info),
                                "content_sha_verified": False})
    return {"manifest": manifest, "manifest_sha256": observed_sha,
            "manifest_stat_before": manifest_stat_before,
            "manifest_stat_after": manifest_stat_after,
            "pack_records_path": str(roster_path),
            "pack_records_bytes": roster_bytes, "pack_records_sha256": roster_sha,
            "input_identity_sha256": scope_identity_sha256(identity, identity_api),
            "record_count": counts["records"], "num_packs": manifest["num_packs"],
            "real_packs": counts["real_packs"], "padding_packs": counts["padding_packs"],
            "stat_only_pack_files": checked_outputs}


def _validate_plan(plan: dict[str, Any]) -> None:
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise BinderError("E_PLAN_SCHEMA")
    mode = plan.get("mode")
    if mode not in ("production", "synthetic"):
        raise BinderError("E_PLAN_MODE")
    if mode == "production" and plan.get("execution_authorized") is not True:
        raise BinderError("E_PLAN_NOT_AUTHORIZED")
    if mode == "synthetic" and plan.get("execution_authorized") is not False:
        raise BinderError("E_SYNTHETIC_PLAN_AUTH_FLAG")
    if plan.get("release_authorized") is not False:
        raise BinderError("E_PLAN_RELEASE_FLAG")
    for key in ("source_root", "repo_root", "pack_root", "candidate_root",
                "curation_status_path", "output_dir",
                "expected_curation_status_sha256", "publication_helper_sha256",
                "release_gate_source_sha256"):
        if not isinstance(plan.get(key), str) or not plan[key]:
            raise BinderError("E_PLAN_FIELD")
    if (not _valid_sha(plan["expected_curation_status_sha256"])
            or not _valid_sha(plan["publication_helper_sha256"])
            or not _valid_sha(plan["release_gate_source_sha256"])):
        raise BinderError("E_PLAN_SHA")
    limits = plan.get("limits")
    expected_limits = {"max_source_bytes": MAX_SOURCE_BYTES,
                       "max_pack_roster_bytes": MAX_PACK_ROSTER_BYTES,
                       "max_output_bytes": MAX_OUTPUT_BYTES,
                       "failure_output_reserve_bytes": FAILURE_OUTPUT_RESERVE_BYTES,
                       "max_line_bytes": MAX_LINE_BYTES,
                       "max_progress_bytes": MAX_PROGRESS_BYTES,
                       "progress_checkpoint_bytes": PROGRESS_CHECKPOINT_BYTES,
                       "max_source_assets_per_scope": MAX_SOURCE_ASSETS_PER_SCOPE,
                       "max_uses_per_scope": MAX_USES_PER_SCOPE,
                       "max_source_id_chars": MAX_SOURCE_ID_BYTES,
                       "address_space_bytes": 512 << 20,
                       "tree_rss_bytes": 512 << 20,
                       "raw_headroom_min_bytes": 17 << 30,
                       "effective_headroom_min_bytes": 32 << 30,
                       "heavy_slots": 1,
                       "nice": 15,
                       "omp_threads": 1}
    if (not isinstance(limits, dict)
            or any(type(limits.get(key)) is not int or limits.get(key) != value
                   for key, value in expected_limits.items())
            or limits.get("cuda_hidden") is not True):
        raise BinderError("E_PLAN_LIMITS")
    entries = plan.get("source_entries")
    packs = plan.get("candidate_packs")
    expected_pack_count = 6 if mode == "production" else 1
    if not isinstance(entries, list) or not entries or not isinstance(packs, list) or len(packs) != expected_pack_count:
        raise BinderError("E_PLAN_SOURCE_OR_PACK_LIST")
    for entry in entries:
        if (not isinstance(entry, dict) or not isinstance(entry.get("relative_path"), str)
                or not _positive_int(entry.get("rows")) or not _positive_int(entry.get("bytes"))
                or not _valid_sha(entry.get("expected_sha256"))
                or entry.get("branch") not in ("sft", "rl")
                or entry.get("split") not in ("train", "validation", "test")
                or not isinstance(entry.get("stage"), str)
                or not isinstance(entry.get("cohort"), str)):
            raise BinderError("E_PLAN_SOURCE_ENTRY")
    seen = set()
    for pack in packs:
        if (not isinstance(pack, dict) or pack.get("stage") not in ("8k", "32k")
                or pack.get("split") not in ("train", "validation", "test")
                or not isinstance(pack.get("manifest_path"), str)
                or not _valid_sha(pack.get("manifest_sha256"))
                or not _positive_int(pack.get("record_count"))
                or not _valid_sha(pack.get("pack_records_sha256"))
                or not _positive_int(pack.get("pack_records_bytes"))):
            raise BinderError("E_PLAN_PACK_ENTRY")
        key = (pack["stage"], pack["split"])
        if key in seen:
            raise BinderError("E_PLAN_DUPLICATE_PACK")
        seen.add(key)
    if mode == "production":
        if (len(entries) != 90
                or sum(x["bytes"] for x in entries if x["branch"] == "sft") != 14_472_409_475
                or sum(x["bytes"] for x in entries if x["branch"] == "rl") != 68_026_988
                or sum(x["rows"] for x in entries if x["branch"] == "sft") != 1_608_542
                or sum(x["rows"] for x in entries if x["branch"] == "rl") != 17_911
                or sum(x["bytes"] for x in entries) > MAX_SOURCE_BYTES
                or sum(p["pack_records_bytes"] for p in packs) > MAX_PACK_ROSTER_BYTES):
            raise BinderError("E_PLAN_CANDIDATE_COUNTS")
    else:
        if (sum(x["bytes"] for x in entries) > 1 << 20
                or sum(x["rows"] for x in entries) > 100
                or any(x["branch"] != "sft" for x in entries)):
            raise BinderError("E_SYNTHETIC_SCOPE_CAP")


def _validate_execution_request(plan: dict[str, Any], execute: bool) -> None:
    if plan["mode"] == "production" and execute is not True:
        raise BinderError("E_EXECUTE_FLAG_REQUIRED")
    if plan["mode"] == "synthetic" and execute is not False:
        raise BinderError("E_SYNTHETIC_EXECUTE_FORBIDDEN")


def _load_plan(path: Path, candidate_root: Path) -> tuple[dict[str, Any], str]:
    raw, digest, _, _ = _read_small(path, root=candidate_root, cap=MAX_PLAN_BYTES)
    plan = _strict_json(raw, cap=MAX_PLAN_BYTES)
    _validate_plan(plan)
    if Path(plan.get("candidate_root", "")).resolve(strict=True) != candidate_root.resolve(strict=True):
        raise BinderError("E_PLAN_CANDIDATE_ROOT")
    return plan, digest


def _source_entries_from_status(plan: dict[str, Any], status: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(status, dict) or status.get("status") != "CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE":
        raise BinderError("E_CURATION_STATUS")
    outputs = status.get("outputs")
    if not isinstance(outputs, dict) or len(outputs) != len(plan["source_entries"]):
        raise BinderError("E_CURATION_OUTPUTS")
    expected = {}
    for item in plan["source_entries"]:
        rel = item["relative_path"]
        if rel in expected:
            raise BinderError("E_PLAN_DUPLICATE_SOURCE")
        expected[rel] = item
    if set(expected) != set(outputs):
        raise BinderError("E_CURATION_PLAN_PATH_SET")
    root = Path(plan["source_root"]).resolve(strict=True)
    result = []
    for rel, expected_item in sorted(expected.items()):
        parts = Path(rel).parts
        if (len(parts) < 5 or parts[0] != expected_item["branch"]
                or parts[1] != expected_item["stage"]
                or parts[2] != expected_item["split"]
                or "/".join(parts[:4]) != expected_item["cohort"]):
            raise BinderError("E_PLAN_SOURCE_PATH_SCOPE")
        observed = outputs[rel]
        if (not isinstance(observed, dict) or observed.get("rows") != expected_item["rows"]
                or observed.get("bytes") != expected_item["bytes"]
                or observed.get("sha256") != expected_item["expected_sha256"]):
            raise BinderError("E_CURATION_PLAN_INPUT_MISMATCH")
        path = _checked_path(root / rel, root)
        result.append({**expected_item, "path": str(path)})
    return result


def _build_scope_record(scope: dict[str, str], entries: list[dict[str, Any]],
                        pack_cfg: dict[str, Any] | None, *, plan: dict[str, Any],
                        publisher, source_observations: list,
                        counters: dict[str, int], progress: ProgressJournal,
                        scope_ordinal: int) -> dict[str, Any]:
    stream = _source_stream(entries, root=Path(plan["source_root"]),
                            branch=scope["branch"], stage=scope["stage"],
                            split=scope["split"], source_observations=source_observations,
                            counters=counters, progress=progress)
    roster_digest = hashlib.sha256()
    count = 0
    source_assets = set()
    uses = set()
    missing_asset_sha_rows = 0
    source_cohorts = {entry["cohort"] for entry in entries}
    if pack_cfg is not None:
        pack = _verify_pack_manifest(pack_cfg, pack_root=Path(plan["pack_root"]),
                                     curation_sha256=plan["expected_curation_status_sha256"],
                                     identity_api=plan["_identity_api"])
        progress.event("PACK_MANIFEST_VERIFIED", scope_ordinal=scope_ordinal)
        roster = _pack_roster_ids(pack, root=Path(plan["pack_root"]),
                                  counters=counters, progress=progress,
                                  artifact_ordinal=scope_ordinal)
    else:
        pack = None
        roster = None
    try:
        for record in stream:
            sample_id = record["sample_id"]
            roster_digest.update(sample_id.encode("utf-8") + b"\n")
            if roster is not None:
                try:
                    packed_id = next(roster)
                except StopIteration:
                    raise BinderError("E_PACK_ROSTER_SHORT") from None
                if packed_id != sample_id:
                    raise BinderError("E_PACK_ROSTER_ORDER_OR_ID_MISMATCH")
            count += 1
            uses.add(record["use"])
            if len(uses) > MAX_USES_PER_SCOPE:
                raise BinderError("E_TRAINING_USE_CARDINALITY")
            asset_sha = record["source_asset_sha256"]
            if asset_sha is None:
                missing_asset_sha_rows += 1
            else:
                source_assets.add(asset_sha)
                if len(source_assets) > MAX_SOURCE_ASSETS_PER_SCOPE:
                    raise BinderError("E_SOURCE_ASSET_CARDINALITY")
        if roster is not None:
            try:
                next(roster)
            except StopIteration:
                pass
            else:
                raise BinderError("E_PACK_ROSTER_EXTRA_ID")
    finally:
        for iterator in (stream, roster):
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
    expected_count = pack_cfg["record_count"] if pack_cfg is not None else sum(x["rows"] for x in entries)
    if count != expected_count:
        raise BinderError("E_SCOPE_RECORD_COUNT")
    asset_complete = missing_asset_sha_rows == 0 and bool(source_assets)
    identity = None if pack is None else pack["input_identity_sha256"]
    record = {
        "scope": scope,
        "status": "BOUND_CANDIDATE_SOURCE_ROSTER_NOT_RELEASE",
        "record_count": count,
        "source_order_roster_sha256": roster_digest.hexdigest(),
        "source_cohort_count": len(source_cohorts),
        "source_asset_sha256s": sorted(source_assets),
        "source_asset_sha256s_complete": asset_complete,
        "missing_source_asset_sha256_rows": missing_asset_sha_rows,
        "training_uses": sorted(uses),
        "candidate_pack_manifest_path": None if pack_cfg is None else pack_cfg["manifest_path"],
        "candidate_pack_manifest_sha256": None if pack is None else pack["manifest_sha256"],
        "candidate_pack_manifest_stat_before": None if pack is None else pack["manifest_stat_before"],
        "candidate_pack_manifest_stat_after": None if pack is None else pack["manifest_stat_after"],
        "candidate_pack_input_identity_sha256": identity,
        "packed_record_roster_path": None if pack is None else pack["pack_records_path"],
        "packed_record_roster_bytes": None if pack is None else pack["observed_pack_roster_bytes"],
        "packed_record_roster_sha256": None if pack is None else pack["observed_pack_roster_sha256"],
        "packed_record_roster_stat_before": None if pack is None else pack["pack_roster_stat_before"],
        "packed_record_roster_stat_after": None if pack is None else pack["pack_roster_stat_after"],
        "packed_record_roster_matches_source_order": None if pack is None else True,
        "packed_binary_files": [] if pack is None else pack["stat_only_pack_files"],
        "packed_binary_contents_hashed": False,
        "sqlite_index_opened": False,
        "release_gates": "NOT_EVALUATED",
        "release_authorized": False,
    }
    return record


def _safe_exception_chain(exc: BaseException) -> list[dict[str, Any]]:
    chain = []
    current = exc
    seen = set()
    while current is not None and id(current) not in seen and len(chain) < 8:
        seen.add(id(current))
        item = {"type": type(current).__name__}
        if isinstance(current, BinderError):
            item["code"] = current.code
        error_number = getattr(current, "errno", None)
        if type(error_number) is int:
            item["errno"] = error_number
        chain.append(item)
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return chain


def _write_failure_diagnostic(output_dir: Path, *, plan_sha256: str,
                              worker_sha256: str, progress: ProgressJournal,
                              publisher, counters: dict[str, int],
                              output_budget: OutputBudget,
                              exc: BaseException) -> None:
    failed_phase = progress.phase
    current = dict(progress.current)
    try:
        progress.event("FAILED", scope_ordinal=0,
                       artifact_kind=current.get("kind"),
                       artifact_ordinal=current.get("ordinal", 0),
                       artifact_bytes=current.get("bytes", 0),
                       artifact_rows=current.get("rows", 0),
                       artifact_expected_bytes=current.get("expected_bytes", 0))
    except BaseException as progress_exc:
        try:
            exc.add_note("progress failure event could not be persisted: " +
                         type(progress_exc).__name__)
        except AttributeError:
            pass
    try:
        progress.close_partial()
    except BaseException as close_exc:
        try:
            exc.add_note("progress close failed: " + type(close_exc).__name__)
        except AttributeError:
            pass
    diagnostic = {
        "schema_version": 1,
        "status": "FAILED_CANDIDATE_BINDER_DIAGNOSTIC_NOT_RELEASE",
        "plan_sha256": plan_sha256,
        "worker_sha256": worker_sha256,
        "phase": failed_phase,
        "error_chain": _safe_exception_chain(exc),
        "current_artifact": current,
        "counters": dict(counters),
        "output_bytes_written": progress.output_budget.bytes_written,
        "scope_receipts_published": list(progress.scope_receipts),
        "progress_artifact": (progress.publication_result if progress.published else {
            "partial_path": str(progress.path), "bytes": progress.bytes_written,
            "sha256": progress.digest.hexdigest(), "write_once": True}),
        "release_gates": "NOT_EVALUATED",
        "formal_training_release": False,
        "quality_or_rights_gate_pass": False,
    }
    content = _canonical_json_bytes(diagnostic) + b"\n"
    if len(content) > MAX_METADATA_OUTPUT_BYTES:
        raise BinderError("E_FAILURE_DIAGNOSTIC_BYTE_CAP")
    _write_once_bytes(output_dir / "binder_failure_receipt.json", content,
                      publisher=publisher, output_budget=MAX_METADATA_OUTPUT_BYTES,
                      total_budget=output_budget, failure_artifact=True)


def run_binder(plan: dict[str, Any], *, plan_sha256: str,
               output_dir: Path | None = None,
               execute: bool = False) -> dict[str, Any]:
    """Run the candidate binder once. Every source/roster file is streamed once."""
    _validate_plan(plan)
    _validate_execution_request(plan, execute)
    if not _valid_sha(plan_sha256):
        raise BinderError("E_PLAN_SHA")
    repo_root = Path(plan["repo_root"]).resolve(strict=True)
    source_root = Path(plan["source_root"]).resolve(strict=True)
    candidate_root = Path(plan["candidate_root"]).resolve(strict=True)
    output_dir = Path(output_dir or plan["output_dir"])
    if output_dir.exists() or output_dir.is_symlink():
        raise BinderError("E_OUTPUT_DIR_EXISTS")
    if not output_dir.parent.is_dir() or output_dir.parent.is_symlink():
        raise BinderError("E_OUTPUT_PARENT")
    try:
        output_dir.parent.resolve(strict=True).relative_to(candidate_root)
    except (OSError, ValueError) as exc:
        raise BinderError("E_OUTPUT_OUTSIDE_CANDIDATE_ROOT") from exc
    # The code and helper pins are checked before any source/roster is opened.
    expected_worker_sha = plan.get("worker_sha256")
    if not _valid_sha(expected_worker_sha):
        raise BinderError("E_WORKER_PIN_MISSING")
    worker_path = Path(plan.get("worker_path", ""))
    worker_raw, worker_sha, _, _ = _read_small(worker_path, root=candidate_root, cap=1 << 20)
    if worker_sha != expected_worker_sha:
        raise BinderError("E_WORKER_PIN")
    expected_test_sha = plan.get("fixture_sha256")
    if not _valid_sha(expected_test_sha):
        raise BinderError("E_FIXTURE_PIN_MISSING")
    fixture_path = Path(plan.get("fixture_path", ""))
    _, fixture_sha, _, _ = _read_small(fixture_path, root=candidate_root, cap=1 << 20)
    if fixture_sha != expected_test_sha:
        raise BinderError("E_FIXTURE_PIN")
    publisher, publisher_sha = _load_publication_helper(repo_root,
                                                        plan["publication_helper_sha256"])
    identity_api, release_gate_sha = _load_scope_identity_api(
        repo_root, plan["release_gate_source_sha256"])
    plan["_identity_api"] = identity_api
    status_raw, status_sha, status_stat_before, status_stat_after = _read_small(
        Path(plan["curation_status_path"]), root=source_root, cap=MAX_STATUS_BYTES)
    if status_sha != plan["expected_curation_status_sha256"]:
        raise BinderError("E_CURATION_SHA_MISMATCH")
    status = _strict_json(status_raw, cap=MAX_STATUS_BYTES)
    source_entries = _source_entries_from_status(plan, status)
    for ordinal, entry in enumerate(sorted(source_entries, key=lambda item: item["relative_path"]), 1):
        entry["artifact_ordinal"] = ordinal
    # Confirm the configured scope inventory is exact before opening large data.
    sft_groups = {}
    rl_groups = {}
    for entry in source_entries:
        key = (entry["branch"], entry["stage"], entry["split"])
        target = sft_groups if entry["branch"] == "sft" else rl_groups
        target.setdefault(key, []).append(entry)
    pack_by_key = {(p["stage"], p["split"]): p for p in plan["candidate_packs"]}
    if plan["mode"] == "production":
        expected_sft = {("sft", stage, split) for stage in ("8k", "32k")
                        for split in ("train", "validation", "test")}
        expected_rl = {("rl", "initial8k", split) for split in ("train", "validation", "test")}
        if set(sft_groups) != expected_sft or set(rl_groups) != expected_rl:
            raise BinderError("E_SCOPE_INVENTORY")
    elif len(sft_groups) != 1 or rl_groups:
        raise BinderError("E_SYNTHETIC_SCOPE_SHAPE")
    counters = {"source_bytes_read": 0, "pack_roster_bytes_read": 0,
                "records_read": 0, "pack_roster_lines": 0}
    observations = []
    scope_results = []
    output_dir.mkdir(mode=0o700)
    progress_path = output_dir / "binder_progress.jsonl.partial"
    output_budget = OutputBudget()
    progress = ProgressJournal(progress_path, counters=counters,
                               output_budget=output_budget)
    scope_dir = output_dir / "scope_receipts"
    try:
        scope_dir.mkdir(mode=0o700)
        progress.event("PREFLIGHT_COMPLETE")
        progress.event("SCAN_STARTED")
        scope_keys = sorted([*sft_groups, *rl_groups])
        for scope_ordinal, key in enumerate(scope_keys, 1):
            branch, stage, split = key
            progress.event("SCOPE_STARTED", scope_ordinal=scope_ordinal)
            if branch == "sft":
                pack_cfg = pack_by_key.get((stage, split))
                if pack_cfg is None:
                    raise BinderError("E_PACK_SCOPE_MISSING")
                entries = sft_groups[key]
            else:
                pack_cfg = None
                entries = rl_groups[key]
            if pack_cfg is not None:
                progress.event("PACK_MANIFEST_READING", scope_ordinal=scope_ordinal)
            result = _build_scope_record({"branch": branch, "stage": stage, "split": split},
                                         entries, pack_cfg, plan=plan,
                                         publisher=publisher, source_observations=observations,
                                         counters=counters, progress=progress,
                                         scope_ordinal=scope_ordinal)
            scope_results.append(result)
            scope_bytes = _canonical_json_bytes({
                "schema_version": 1,
                "status": "BOUND_CANDIDATE_SCOPE_NOT_RELEASE",
                "plan_sha256": plan_sha256,
                "scope": result,
                "release_gates": "NOT_EVALUATED",
                "release_authorized": False,
                "formal_training_release": False,
            }) + b"\n"
            scope_name = f"{branch}_{stage}_{split}.json"
            scope_art = _write_once_bytes(scope_dir / scope_name, scope_bytes,
                                          publisher=publisher,
                                          output_budget=MAX_METADATA_OUTPUT_BYTES,
                                          total_budget=output_budget)
            progress.scope_receipts.append({"scope": {"branch": branch,
                                                        "stage": stage,
                                                        "split": split},
                                            **scope_art})
            progress.event("SCOPE_RECEIPT_PUBLISHED", scope_ordinal=scope_ordinal)

        expected_source_bytes = sum(entry["bytes"] for entry in source_entries)
        if counters["source_bytes_read"] != expected_source_bytes:
            raise BinderError("E_SOURCE_TOTAL_BYTES")
        if (counters["source_bytes_read"] > MAX_SOURCE_BYTES
                or counters["pack_roster_bytes_read"] > MAX_PACK_ROSTER_BYTES):
            raise BinderError("E_TOTAL_READ_CAP")
        progress.event("SCAN_COMPLETED")
        # Output artifacts contain hashes, paths, counts, and stat identities only.
        source_ledger = b"".join(_canonical_json_bytes(row) + b"\n" for row in observations)
        scope_ledger = b"".join(_canonical_json_bytes(row) + b"\n" for row in scope_results)
        source_dest = output_dir / "source_artifact_identities.jsonl"
        scope_dest = output_dir / "scope_roster_bindings.jsonl"
        progress.event("SOURCE_LEDGER_PUBLISHING")
        source_art = _write_once_bytes(source_dest, source_ledger, publisher=publisher,
                                       output_budget=MAX_OUTPUT_BYTES,
                                       total_budget=output_budget)
        progress.event("SOURCE_LEDGER_PUBLISHED")
        scope_art = _write_once_bytes(scope_dest, scope_ledger, publisher=publisher,
                                      output_budget=MAX_OUTPUT_BYTES,
                                      total_budget=output_budget)
        progress.event("SCOPE_LEDGER_PUBLISHED")
        progress.event("FINAL_RECEIPT_PUBLISH_PENDING")
        progress_art = progress.publish(output_dir / "binder_progress.jsonl",
                                        publisher=publisher)
        progress.phase = "FINAL_RECEIPT_PUBLISH_PENDING"
        receipt = {
        "schema_version": 1,
        "status": "BOUND_CANDIDATE_SOURCE_ROSTER_NOT_RELEASE",
        "plan_sha256": plan_sha256,
        "worker_sha256": worker_sha,
        "fixture_sha256": fixture_sha,
        "publication_helper_sha256": publisher_sha,
        "release_gate_source_sha256": release_gate_sha,
        "curation_status": {"path": str(plan["curation_status_path"]),
                             "sha256": status_sha, "bytes": len(status_raw),
                             "stat_before": status_stat_before,
                             "stat_after": status_stat_after},
        "source_artifact_identities": source_art,
        "scope_roster_bindings": scope_art,
        "scope_receipts": list(progress.scope_receipts),
        "progress": progress_art,
        "scopes": [{"branch": x["scope"]["branch"], "stage": x["scope"]["stage"],
                    "split": x["scope"]["split"], "record_count": x["record_count"],
                    "source_order_roster_sha256": x["source_order_roster_sha256"],
                    "candidate_pack_manifest_sha256": x["candidate_pack_manifest_sha256"],
                    "candidate_pack_input_identity_sha256": x["candidate_pack_input_identity_sha256"],
                    "packed_record_roster_sha256": x["packed_record_roster_sha256"],
                    "packed_record_roster_matches_source_order": x["packed_record_roster_matches_source_order"],
                    "source_asset_sha256s_complete": x["source_asset_sha256s_complete"],
                    "missing_source_asset_sha256_rows": x["missing_source_asset_sha256_rows"],
                    "training_uses": x["training_uses"],
                    "release_gates": "NOT_EVALUATED", "release_authorized": False}
                   for x in scope_results],
        "io": {"source_bytes_read": counters["source_bytes_read"],
               "pack_roster_bytes_read": counters["pack_roster_bytes_read"],
               "pack_roster_lines_read": counters["pack_roster_lines"],
               "record_rows_read": counters["records_read"],
               "source_passes": 1, "pack_roster_passes": 1,
               "packed_array_bytes_read": 0, "sqlite_bytes_read": 0,
               "payload_fields_emitted": False},
        "limits": plan["limits"],
        "limitations": [
            "This is a source/roster identity binder only, not a semantic or training release.",
            "Existing candidate pack arrays are stat-checked but their bytes are not hashed here.",
            "The old sample_ids.sqlite index is not opened or read.",
            "No full source-ID uniqueness index is built; uniqueness remains a pinned producer/pack-audit obligation.",
            "The full six typed SFT gates and an independent RL release remain unissued.",
            "No automatic resume: partial files remain diagnostic and require a new unique attempt.",
        ],
        "formal_training_release": False,
        "quality_or_rights_gate_pass": False,
        }
        receipt_bytes = _canonical_json_bytes(receipt) + b"\n"
        scope_art_bytes = sum(x["bytes"] for x in progress.scope_receipts)
        if len(receipt_bytes) > MAX_METADATA_OUTPUT_BYTES:
            raise BinderError("E_RECEIPT_BYTE_CAP")
        if (len(source_ledger) + len(scope_ledger) + scope_art_bytes
                + progress_art["bytes"] + len(receipt_bytes) > MAX_OUTPUT_BYTES):
            raise BinderError("E_TOTAL_OUTPUT_BYTE_CAP")
        receipt_art = _write_once_bytes(output_dir / "binder_receipt.json", receipt_bytes,
                                        publisher=publisher,
                                        output_budget=MAX_METADATA_OUTPUT_BYTES,
                                        total_budget=output_budget)
        return {"status": receipt["status"], "receipt_path": receipt_art["path"],
                "receipt_sha256": receipt_art["sha256"], "receipt_bytes": receipt_art["bytes"],
                "output_dir": str(output_dir), "source_bytes_read": counters["source_bytes_read"],
                "pack_roster_bytes_read": counters["pack_roster_bytes_read"],
                "packed_arrays_read": False, "sqlite_read": False,
                "training_release": False}
    except BaseException as exc:
        try:
            _write_failure_diagnostic(output_dir, plan_sha256=plan_sha256,
                                      worker_sha256=worker_sha,
                                      progress=progress, publisher=publisher,
                                      counters=counters, output_budget=output_budget,
                                      exc=exc)
        except BaseException as diagnostic_exc:
            try:
                exc.add_note("failure receipt could not be published: " +
                             type(diagnostic_exc).__name__)
            except AttributeError:
                pass
        raise
    finally:
        try:
            progress.close_partial()
        except BaseException:
            # The primary run/failure diagnostic is more useful than a later close error.
            pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--execute", action="store_true",
                        help="required together with an explicitly authorized production plan")
    args = parser.parse_args(argv)
    # The plan itself is small and must be directly under its candidate root.
    try:
        candidate_root = args.plan.parent.resolve(strict=True)
        plan, plan_sha = _load_plan(args.plan, candidate_root)
        _validate_execution_request(plan, args.execute)
        result = run_binder(plan, plan_sha256=plan_sha, execute=args.execute)
    except BinderError as exc:
        # Emit only stable error codes; never include a row or source string.
        print(json.dumps({"status": "FAIL", "error_code": exc.code}, sort_keys=True), file=sys.stderr)
        return 1
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error_type": type(exc).__name__}, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

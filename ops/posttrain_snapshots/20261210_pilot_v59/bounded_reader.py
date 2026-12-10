"""Typed, bounded JSON and JSONL readers. Path authorization belongs to callers."""
from __future__ import annotations

import hashlib
import io
import json
import os
import stat
from dataclasses import dataclass
from typing import Iterator, Optional

METADATA_CAP = 1024 * 1024
JSONL_BUFFER_SIZE = 64 * 1024
MAX_LINE_BYTES = 1024 * 1024


class BoundedReadError(Exception):
    """Stable error code only; never includes source bytes or parser text."""
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _nonnegative_int(value) -> bool:
    return type(value) is int and value >= 0


def _validate_sha(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise BoundedReadError("INVALID_SHA256")


@dataclass
class ReadBudget:
    max_bytes: int
    consumed: int = 0

    def __post_init__(self):
        if not _nonnegative_int(self.max_bytes):
            raise BoundedReadError("INVALID_BUDGET")
        if not _nonnegative_int(self.consumed) or self.consumed > self.max_bytes:
            raise BoundedReadError("INVALID_BUDGET")

    def reserve(self, amount: int) -> int:
        allowed = min(amount, self.max_bytes - self.consumed)
        self.consumed += allowed
        return allowed

    def refund(self, amount: int) -> None:
        self.consumed -= amount


@dataclass(frozen=True)
class ExpectedFile:
    size: int
    sha256: str

    def __post_init__(self):
        if not _nonnegative_int(self.size):
            raise BoundedReadError("INVALID_SIZE")
        _validate_sha(self.sha256)


@dataclass(frozen=True)
class ArtifactSpec:
    path: os.PathLike | str
    expected_bytes: int
    expected_sha256: str
    role: str
    cap_bytes: int

    def __post_init__(self):
        if not isinstance(self.path, (str, os.PathLike)):
            raise BoundedReadError("INVALID_PATH")
        try:
            path = os.fspath(self.path)
        except (TypeError, ValueError):
            raise BoundedReadError("INVALID_PATH") from None
        if not isinstance(path, str) or not path:
            raise BoundedReadError("INVALID_PATH")
        if not _nonnegative_int(self.expected_bytes):
            raise BoundedReadError("INVALID_SIZE")
        _validate_sha(self.expected_sha256)
        if self.role not in ("metadata", "jsonl"):
            raise BoundedReadError("UNKNOWN_ROLE")
        if not _nonnegative_int(self.cap_bytes):
            raise BoundedReadError("INVALID_CAP")
        suffix = path.lower()
        if self.role == "metadata" and suffix.endswith((".jsonl", ".ndjson")):
            raise BoundedReadError("ROLE_MISMATCH")
        if self.role == "jsonl" and not suffix.endswith((".jsonl", ".ndjson")):
            raise BoundedReadError("ROLE_MISMATCH")
        if self.role == "metadata" and self.cap_bytes > METADATA_CAP:
            raise BoundedReadError("INVALID_CAP")

    @property
    def expected(self):
        return ExpectedFile(self.expected_bytes, self.expected_sha256)


@dataclass(frozen=True)
class Evidence:
    path: str
    role: str
    bytes_read: int
    sha256: str
    complete: bool
    identity_before: tuple
    identity_after: Optional[tuple]


def _identity(st: os.stat_result) -> tuple:
    return (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_nlink)


def _stat_identity(fd: int, path: str) -> tuple:
    try:
        return _identity(os.fstat(fd)), _identity(os.lstat(path))
    except OSError:
        raise BoundedReadError("IDENTITY_FAILED") from None


def _open_checked(spec: ArtifactSpec):
    try:
        before = os.lstat(spec.path)
    except OSError:
        raise BoundedReadError("OPEN_FAILED") from None
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise BoundedReadError("FILE_TYPE")
    if before.st_nlink != 1:
        raise BoundedReadError("LINK_COUNT")
    if before.st_size > spec.cap_bytes:
        raise BoundedReadError("FILE_CAP")
    if before.st_size != spec.expected_bytes:
        raise BoundedReadError("SIZE_MISMATCH")
    try:
        fd = os.open(spec.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        raise BoundedReadError("OPEN_FAILED") from None
    try:
        opened = os.fstat(fd)
        if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                or _identity(opened) != _identity(before)):
            raise BoundedReadError("IDENTITY_CHANGED")
    except BaseException as exc:
        try:
            os.close(fd)
        except OSError:
            pass
        if isinstance(exc, OSError):
            raise BoundedReadError("IDENTITY_FAILED") from None
        raise
    return fd, (_identity(before), _identity(opened))


def _verify_eof(fd: int, spec: ArtifactSpec, before: tuple, count: int, digest: str):
    after_fd, after_path = _stat_identity(fd, os.fspath(spec.path))
    after = (after_path, after_fd)
    if after != before:
        raise BoundedReadError("IDENTITY_CHANGED")
    if count != spec.expected_bytes:
        raise BoundedReadError("SIZE_MISMATCH")
    if digest != spec.expected_sha256:
        raise BoundedReadError("SHA256_MISMATCH")
    return after


def _no_duplicate_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BoundedReadError("JSON_DUPLICATE_KEY")
        result[key] = value
    return result


def _reject_constant(_value):
    raise BoundedReadError("JSON_NONFINITE")


def _parse_object(raw: bytes):
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_pairs,
                         parse_constant=_reject_constant)
    except BoundedReadError:
        raise
    except (UnicodeError, ValueError, RecursionError):
        raise BoundedReadError("JSON_INVALID") from None
    if not isinstance(obj, dict):
        raise BoundedReadError("JSON_NOT_OBJECT")
    return obj


def _read(fd: int, amount: int, budget: ReadBudget) -> bytes:
    reserved = budget.reserve(amount)
    if reserved == 0:
        raise BoundedReadError("BYTE_BUDGET")
    try:
        chunk = os.read(fd, reserved)
    except OSError:
        budget.refund(reserved)
        raise BoundedReadError("READ_FAILED") from None
    if len(chunk) < reserved:
        budget.refund(reserved - len(chunk))
    return chunk


def read_json_object(spec: ArtifactSpec, budget: ReadBudget):
    if not isinstance(spec, ArtifactSpec) or spec.role != "metadata":
        raise BoundedReadError("ROLE_MISMATCH")
    if not isinstance(budget, ReadBudget):
        raise BoundedReadError("INVALID_BUDGET")
    if spec.cap_bytes > METADATA_CAP:
        raise BoundedReadError("INVALID_CAP")
    if spec.expected_bytes > spec.cap_bytes:
        raise BoundedReadError("FILE_CAP")
    fd, before = _open_checked(spec)
    try:
        chunks = []
        count = 0
        digest = hashlib.sha256()
        while count < spec.expected_bytes:
            chunk = _read(fd, min(64 * 1024, spec.expected_bytes - count), budget)
            if not chunk:
                raise BoundedReadError("SHORT_READ")
            count += len(chunk)
            digest.update(chunk)
            chunks.append(chunk)
        after = _verify_eof(fd, spec, before, count, digest.hexdigest())
        obj = _parse_object(b"".join(chunks))
        return obj, Evidence(os.fspath(spec.path), spec.role, count, digest.hexdigest(), True, before, after)
    except BoundedReadError:
        raise
    except OSError:
        raise BoundedReadError("READ_FAILED") from None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


class _BudgetRaw(io.RawIOBase):
    def __init__(self, fd: int, spec: ArtifactSpec, budget: ReadBudget, digest):
        self.fd, self.spec, self.budget, self.digest = fd, spec, budget, digest
        self.remaining = spec.expected_bytes
        self.count = 0

    def readable(self):
        return True

    def readinto(self, target):
        if self.remaining == 0:
            return 0
        amount = min(len(target), self.remaining)
        chunk = _read(self.fd, amount, self.budget)
        if not chunk:
            raise BoundedReadError("SHORT_READ")
        target[:len(chunk)] = chunk
        self.digest.update(chunk)
        self.count += len(chunk)
        self.remaining -= len(chunk)
        return len(chunk)


class _JsonlIterator(Iterator):
    def __init__(self, fd: int, spec: ArtifactSpec, before: tuple, budget: ReadBudget, max_line_bytes: int):
        self.fd, self.spec, self.before = fd, spec, before
        self.digest = hashlib.sha256()
        self.raw = _BudgetRaw(fd, spec, budget, self.digest)
        self.buffer = io.BufferedReader(self.raw, buffer_size=JSONL_BUFFER_SIZE)
        self.max_line_bytes = max_line_bytes
        self.done = False
        self.offset = 0
        self.evidence: Optional[Evidence] = None

    def __iter__(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def __next__(self):
        if self.done:
            raise StopIteration
        try:
            line = self.buffer.readline(self.max_line_bytes + 2)
            if not line:
                after = _verify_eof(self.fd, self.spec, self.before,
                                    self.raw.count, self.digest.hexdigest())
                self.evidence = Evidence(os.fspath(self.spec.path), self.spec.role, self.raw.count,
                                         self.digest.hexdigest(), True, self.before, after)
                self.close()
                raise StopIteration
            if len(line) > self.max_line_bytes + 2:
                raise BoundedReadError("LINE_TOO_LONG")
            raw_line = line
            if line.endswith(b"\n"):
                line = line[:-1]
                if line.endswith(b"\r"):
                    line = line[:-1]
            elif self.raw.remaining:
                raise BoundedReadError("LINE_TOO_LONG")
            if len(line) > self.max_line_bytes:
                raise BoundedReadError("LINE_TOO_LONG")
            if not line:
                raise BoundedReadError("JSONL_EMPTY_LINE")
            item = _parse_object(line)
            start = self.offset
            self.offset += len(raw_line)
            return start, raw_line, item
        except StopIteration:
            raise
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.done:
            return
        self.done = True
        try:
            after_fd, after_path = _stat_identity(self.fd, os.fspath(self.spec.path))
            after = (after_path, after_fd)
        except BoundedReadError:
            after = None
        if self.evidence is None:
            self.evidence = Evidence(os.fspath(self.spec.path), self.spec.role, self.raw.count,
                                     self.digest.hexdigest(), False, self.before, after)
        try:
            self.buffer.close()
        except OSError:
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def open_jsonl(spec: ArtifactSpec, budget: ReadBudget, max_line_bytes: int = MAX_LINE_BYTES):
    if not isinstance(spec, ArtifactSpec) or spec.role != "jsonl":
        raise BoundedReadError("ROLE_MISMATCH")
    if not isinstance(budget, ReadBudget):
        raise BoundedReadError("INVALID_BUDGET")
    if type(max_line_bytes) is not int or not 0 < max_line_bytes <= MAX_LINE_BYTES:
        raise BoundedReadError("INVALID_LINE_CAP")
    if spec.expected_bytes > spec.cap_bytes:
        raise BoundedReadError("FILE_CAP")
    fd, before = _open_checked(spec)
    try:
        return _JsonlIterator(fd, spec, before, budget, max_line_bytes)
    except BaseException as exc:
        try:
            os.close(fd)
        except OSError:
            pass
        if isinstance(exc, OSError):
            raise BoundedReadError("READ_FAILED") from None
        raise

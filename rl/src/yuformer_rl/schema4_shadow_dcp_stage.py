"""Bounded file-backed staging primitive for a future schema-v4 DCP transport.

This is not wired into PipeDCPInstallCoordinator or Schema4SamplerPool. It
accepts only the existing immutable DCP manifest and completion marker, stages
regular files in order with one bounded chunk in memory, and publishes a local
generation directory only after every file and marker is verified.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import shutil
import stat
import ctypes
import errno
from typing import Any, Iterator, Mapping


MAX_FILES = 4096
MAX_CUDA_FILES = 8192
MAX_CHUNK_BYTES = 8 << 20
MAX_GENERATION_BYTES = 64 << 30
MAX_MANIFEST_BYTES = 8 << 20
MAX_MARKER_BYTES = 4096
MAX_RELATIVE_PATH_BYTES = 1024
SHA_CHARS = frozenset("0123456789abcdef")
MARKER_NAME = "rl-dcp-complete.json"


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False).encode("utf-8")


def _sha(value: Any, label: str) -> str:
    if type(value) is not str or len(value) != 64 or any(c not in SHA_CHARS for c in value):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return value


def _manifest_rows(manifest: Mapping[str, Any], *, max_total_bytes: int,
        max_files: int = MAX_FILES) -> tuple[list[dict], int]:
    required = {"schema", "generation_id", "trainer_step", "files", "manifest_sha256"}
    if not isinstance(manifest, Mapping) or set(manifest) != required:
        raise ValueError("DCP manifest fields differ from the native manifest schema")
    if manifest["schema"] != "rl-native-dcp-manifest-v1":
        raise ValueError("unsupported DCP manifest schema")
    generation_id = _sha(manifest["generation_id"], "DCP generation ID")
    if type(manifest["trainer_step"]) is not int or manifest["trainer_step"] < 0:
        raise ValueError("DCP trainer step is invalid")
    if type(max_files) is not int or max_files not in {MAX_FILES, MAX_CUDA_FILES}:
        raise ValueError("DCP file cap must select a fixed CPU or CUDA profile")
    files = manifest["files"]
    if type(files) is not list or not 1 <= len(files) <= max_files:
        raise ValueError("DCP manifest file count is outside the bounded range")
    rows, total, names = [], 0, set()
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "size_bytes", "sha256"}:
            raise ValueError("DCP manifest file entry is malformed")
        name = item["path"]
        path = PurePosixPath(name) if type(name) is str else None
        if (path is None or not name or len(name.encode()) > MAX_RELATIVE_PATH_BYTES
                or path.is_absolute() or any(part in ("", ".", "..") for part in path.parts)
                or path.as_posix() != name or "\\" in name
                or name == MARKER_NAME or name in names):
            raise ValueError("DCP manifest contains an unsafe or duplicate relative path")
        size = item["size_bytes"]
        if type(size) is not int or size < 1:
            raise ValueError("DCP manifest file size must be a positive integer")
        _sha(item["sha256"], "DCP file digest")
        total += size
        if total > max_total_bytes:
            raise ValueError("DCP generation exceeds the explicit total-byte budget")
        names.add(name)
        rows.append({"path": name, "size_bytes": size, "sha256": item["sha256"]})
    if rows != sorted(rows, key=lambda row: row["path"]):
        raise ValueError("DCP manifest entries must be sorted by path")
    if ".metadata" not in names:
        raise ValueError("DCP manifest has no required .metadata entry")
    # All variable-size fields have per-field bounds above and the row count is
    # capped by the selected CPU/CUDA profile, so canonicalization remains bounded.
    if len(_canonical(dict(manifest))) > MAX_MANIFEST_BYTES:
        raise ValueError("DCP manifest exceeds its fixed 8 MiB memory bound")
    body = {key: manifest[key] for key in ("schema", "generation_id", "trainer_step", "files")}
    if hashlib.sha256(_canonical(body)).hexdigest() != manifest["manifest_sha256"]:
        raise ValueError("DCP manifest digest does not match its canonical body")
    return rows, total


def _read_file(path: Path, *, expected_size: int, chunk_bytes: int) -> Iterator[bytes]:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size != expected_size:
            raise ValueError("source generation file is not the manifest-pinned regular file")
        remaining = expected_size
        while remaining:
            block = os.read(fd, min(chunk_bytes, remaining))
            if not block:
                raise ValueError("source generation file was truncated while sending")
            remaining -= len(block)
            yield block
        if os.read(fd, 1):
            raise ValueError("source generation file grew while sending")
        after = os.fstat(fd)
        before_sig = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        after_sig = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        if before_sig != after_sig:
            raise ValueError("source generation file changed while sending")
    finally:
        os.close(fd)


def _rename_directory_noreplace(root: Path, stage_name: str, final_name: str) -> None:
    """Atomic directory publication that cannot replace any existing target."""
    library = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(library, "renameat2", None)
    if renameat2 is None:
        raise OSError(errno.ENOTSUP, "renameat2(RENAME_NOREPLACE) is unavailable")
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    root_fd = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0))
    try:
        # Linux RENAME_NOREPLACE: fail closed on unsupported filesystems.
        result = renameat2(root_fd, os.fsencode(stage_name), root_fd,
            os.fsencode(final_name), 1)
        if result != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), final_name)
    finally:
        os.close(root_fd)


class DCPGenerationStage:
    """Single-owner staging session; no live sampler/model object is mutated."""

    def __init__(self, *, staging_root: str | Path, transaction_id: str,
            generation_id: str, manifest: Mapping[str, Any], marker_bytes: bytes,
            marker_sha256: str, worker_id: str, worker_incarnation: str,
            sync_epoch: int, policy_head_sha256: str, chunk_bytes: int,
            max_total_bytes: int, max_files: int = MAX_FILES):
        if (type(max_total_bytes) is not int
                or not 1 <= max_total_bytes <= MAX_GENERATION_BYTES):
            raise ValueError("total generation bytes require an explicit 1..64 GiB cap")
        self.root = Path(staging_root)
        self.transaction_id = _sha(transaction_id, "transaction ID")
        self.generation_id = _sha(generation_id, "generation ID")
        self.manifest = dict(manifest)
        if type(max_files) is not int or max_files not in {MAX_FILES, MAX_CUDA_FILES}:
            raise ValueError("stage file cap must select a fixed CPU or CUDA profile")
        self.max_files = max_files
        self.rows, self.total_bytes = _manifest_rows(self.manifest,
            max_total_bytes=max_total_bytes, max_files=max_files)
        if self.manifest["generation_id"] != self.generation_id:
            raise ValueError("manifest generation differs from the transaction")
        if (type(worker_id) is not str or not worker_id or len(worker_id.encode()) > 128
                or type(worker_incarnation) is not str or not worker_incarnation
                or len(worker_incarnation.encode()) > 256
                or type(sync_epoch) is not int or sync_epoch < 1):
            raise ValueError("worker binding identity is malformed")
        self.worker_id, self.worker_incarnation, self.sync_epoch = worker_id, worker_incarnation, sync_epoch
        self.policy_head_sha256 = _sha(policy_head_sha256, "policy head")
        self.manifest_sha256 = _sha(self.manifest["manifest_sha256"], "manifest")
        self.marker_sha256 = _sha(marker_sha256, "marker")
        if type(marker_bytes) is not bytes or not 0 < len(marker_bytes) <= MAX_MARKER_BYTES:
            raise ValueError("completion marker exceeds its bound")
        self.marker_bytes = marker_bytes
        if hashlib.sha256(marker_bytes).hexdigest() != self.marker_sha256:
            raise ValueError("completion marker bytes differ from the journal-pinned SHA")
        marker = json.loads(marker_bytes)
        expected_marker = {"schema": "rl-native-dcp-complete-v1",
            "generation_id": self.generation_id,
            "trainer_step": self.manifest["trainer_step"],
            "manifest_sha256": self.manifest_sha256}
        if not isinstance(marker, dict) or marker != expected_marker or _canonical(marker) != marker_bytes:
            raise ValueError("completion marker does not bind the exact DCP manifest/head")
        if type(chunk_bytes) is not int or not 1 <= chunk_bytes <= MAX_CHUNK_BYTES:
            raise ValueError("chunk size must be in the reviewed 1..8 MiB range")
        self.chunk_bytes = chunk_bytes
        self.max_total_bytes = max_total_bytes
        self._nonce = secrets.token_hex(12)
        self._stage = self.root / f".stage-{self.generation_id}-{self.worker_id}-{self._nonce}"
        self._final = self.root / f"generation-{self.generation_id}"
        self._rows_index = 0
        self._offset = 0
        self._fd: int | None = None
        self._file_hash = hashlib.sha256()
        self._file_written = 0
        self._chunk_count = 0
        self._published = False
        # One persistent lock per incarnation root: per-generation persistent
        # locks would accumulate and make every later install fail inventory.
        # The worker serializes its installs, so one lock covers the root.
        self._lock_path = self.root / ".transport.lock"
        root_info = self.root.lstat()
        if (not self.root.is_absolute() or os.path.normpath(str(self.root)) != str(self.root)
                or not stat.S_ISDIR(root_info.st_mode) or self.root.is_symlink()
                or self.root.resolve(strict=True) != self.root
                or root_info.st_uid != os.geteuid()
                or stat.S_IMODE(root_info.st_mode) != 0o700):
            raise ValueError("staging root must be a pre-existing private 0700 directory owned by this user")
        if shutil.disk_usage(self.root).free < self.total_bytes + MAX_MARKER_BYTES:
            raise OSError("staging filesystem lacks the required free-byte reserve")
        self._lock_fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT
            | getattr(os, "O_NOFOLLOW", 0), 0o600)
        lock_info = os.fstat(self._lock_fd)
        path_info = self._lock_path.lstat()
        if (not stat.S_ISREG(lock_info.st_mode) or (lock_info.st_dev, lock_info.st_ino)
                != (path_info.st_dev, path_info.st_ino) or lock_info.st_uid != os.geteuid()
                or stat.S_IMODE(lock_info.st_mode) != 0o600):
            os.close(self._lock_fd)
            raise ValueError("generation transfer lock path changed")
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(self._lock_fd)
            self._lock_fd = None
            raise
        if self._final.exists() or self._final.is_symlink():
            self.close()
            raise FileExistsError("DCP generation destination already exists")
        try:
            self._stage.mkdir(mode=0o700, exist_ok=False)
        except BaseException:
            self.close()
            raise

    def write_chunk(self, *, transaction_id: str, generation_id: str,
            manifest_sha256: str, worker_id: str, worker_incarnation: str,
            sync_epoch: int, policy_head_sha256: str, file_index: int,
            offset: int, data: bytes) -> None:
        if self._published or self._rows_index >= len(self.rows):
            raise RuntimeError("DCP generation stage is already complete")
        identity = (transaction_id, generation_id, manifest_sha256, worker_id,
            worker_incarnation, sync_epoch, policy_head_sha256)
        expected_identity = (self.transaction_id, self.generation_id, self.manifest_sha256,
            self.worker_id, self.worker_incarnation, self.sync_epoch, self.policy_head_sha256)
        if (any(type(value) is not str for value in identity[:5] + identity[6:])
                or type(sync_epoch) is not int or identity != expected_identity):
            raise ValueError("chunk frame is stale or bound to another head/worker/transaction")
        if (type(data) is not bytes or not 0 < len(data) <= self.chunk_bytes
                or type(file_index) is not int or file_index != self._rows_index
                or type(offset) is not int or offset != self._offset):
            raise ValueError("chunk is empty, oversized, reordered, or noncontiguous")
        row = self.rows[self._rows_index]
        if self._fd is None:
            dest = self._safe_dest(row["path"])
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0), 0o600)
        if self._file_written + len(data) > row["size_bytes"]:
            raise ValueError("chunk would exceed the manifest-pinned file length")
        view = memoryview(data)
        written = 0
        while written < len(view):
            count = os.write(self._fd, view[written:])
            if count <= 0:
                raise OSError("short write while staging DCP chunk")
            written += count
        self._file_hash.update(data)
        self._file_written += len(data)
        self._offset += len(data)
        self._chunk_count += 1
        if self._chunk_count > (self.max_total_bytes + self.chunk_bytes - 1) // self.chunk_bytes + len(self.rows):
            raise ValueError("chunk count exceeds the total-byte-derived bound")
        if self._file_written == row["size_bytes"]:
            self._finish_file(row)

    def _safe_dest(self, relative: str) -> Path:
        candidate = self._stage.joinpath(*PurePosixPath(relative).parts)
        if candidate.parent.resolve(strict=False).is_relative_to(self._stage.resolve(strict=True)) is False:
            raise ValueError("staging file path escaped its private generation directory")
        return candidate

    def _finish_file(self, row: Mapping[str, Any]) -> None:
        if self._fd is None or self._file_written != row["size_bytes"]:
            raise ValueError("DCP file ended at the wrong byte offset")
        if self._file_hash.hexdigest() != row["sha256"]:
            raise ValueError("DCP file bytes differ from the source manifest")
        os.fsync(self._fd)
        os.close(self._fd)
        self._fd = None
        self._rows_index += 1
        self._offset = self._file_written = 0
        self._file_hash = hashlib.sha256()

    def finish(self) -> Path:
        if self._published or self._rows_index != len(self.rows) or self._fd is not None:
            raise ValueError("DCP generation transfer is incomplete")
        marker_path = self._stage / MARKER_NAME
        fd = os.open(marker_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            view = memoryview(self.marker_bytes)
            offset = 0
            while offset < len(view):
                count = os.write(fd, view[offset:])
                if count <= 0:
                    raise OSError("short write while publishing completion marker")
                offset += count
            os.fsync(fd)
        finally:
            os.close(fd)
        # Persist nested file names before the directory rename. The number of
        # directories is bounded by the already validated <=4096 manifest rows.
        directories = sorted((path for path in self._stage.rglob("*") if path.is_dir()),
            key=lambda path: len(path.parts), reverse=True)
        directories.append(self._stage)
        for directory in directories:
            directory_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        # Cooperating writers serialize on the persistent lock; no existing
        # immutable generation is ever replaced. The staging root must be
        # private to this service; the lock does not fence hostile writers that
        # bypass it.
        if self._final.exists() or self._final.is_symlink():
            raise FileExistsError("immutable DCP generation appeared before publish")
        _rename_directory_noreplace(self.root, self._stage.name, self._final.name)
        root_fd = os.open(self.root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0))
        try:
            os.fsync(root_fd)
        finally:
            os.close(root_fd)
        self._published = True
        self.close()
        return self._final

    def abort(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if self._published or not self._stage.exists():
            return
        # Only remove files named in the immutable manifest plus the marker.
        # Unknown entries are retained as evidence instead of recursively erased.
        known = {row["path"] for row in self.rows} | {MARKER_NAME}
        for relative in sorted(known, key=lambda value: (value.count("/"), value), reverse=True):
            path = self._stage.joinpath(*PurePosixPath(relative).parts)
            if path.is_symlink():
                raise RuntimeError("staging cleanup found an unexpected symlink")
            if path.is_file():
                path.unlink()
            parent = path.parent
            while parent != self._stage:
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
        try:
            self._stage.rmdir()
        except OSError:
            pass

    def close(self) -> None:
        if getattr(self, "_lock_fd", None) is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(self._lock_fd)
                self._lock_fd = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        cleanup_error = None
        if not self._published:
            try:
                self.abort()
            except BaseException as caught:
                cleanup_error = caught
        self.close()
        if cleanup_error is not None:
            if exc is not None and hasattr(exc, "add_note"):
                exc.add_note(f"DCP stage cleanup also failed: {type(cleanup_error).__name__}")
            elif exc is None:
                raise cleanup_error


def stage_generation_from_local_source(*, source_generation: str | Path,
        stage: DCPGenerationStage) -> Path:
    """Read every manifest file once and feed bounded chunks into a stage."""
    source = Path(source_generation)
    if (not source.is_absolute() or source.is_symlink()
            or source.name != f"generation-{stage.generation_id}"):
        raise ValueError("source generation path does not match the immutable manifest ID")
    source = source.resolve(strict=True)
    if source.name != f"generation-{stage.generation_id}":
        raise ValueError("source generation path must be normalized")
    try:
        for file_index, row in enumerate(stage.rows):
            source_file = source.joinpath(*PurePosixPath(row["path"]).parts)
            if source_file.resolve(strict=True) != source_file:
                raise ValueError("source DCP manifest path traverses a symlink alias")
            digest = hashlib.sha256()
            offset = 0
            for chunk in _read_file(source_file, expected_size=row["size_bytes"],
                                    chunk_bytes=stage.chunk_bytes):
                digest.update(chunk)
                stage.write_chunk(transaction_id=stage.transaction_id,
                    generation_id=stage.generation_id, manifest_sha256=stage.manifest_sha256,
                    worker_id=stage.worker_id, worker_incarnation=stage.worker_incarnation,
                    sync_epoch=stage.sync_epoch, policy_head_sha256=stage.policy_head_sha256,
                    file_index=file_index, offset=offset, data=chunk)
                offset += len(chunk)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError("source file changed or differs from its pinned DCP manifest")
        marker = source / MARKER_NAME
        fd = os.open(marker, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_MARKER_BYTES:
                raise ValueError("source completion marker is not a bounded regular file")
            marker_bytes = bytearray()
            while len(marker_bytes) <= MAX_MARKER_BYTES:
                block = os.read(fd, min(1024, MAX_MARKER_BYTES + 1 - len(marker_bytes)))
                if not block:
                    break
                marker_bytes.extend(block)
            after = os.fstat(fd)
            identity_before = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
            if (len(marker_bytes) != info.st_size or identity_before != identity_after
                    or hashlib.sha256(marker_bytes).hexdigest() != stage.marker_sha256):
                raise ValueError("source completion marker differs from its journal pin")
        finally:
            os.close(fd)
        if bytes(marker_bytes) != stage.marker_bytes:
            raise ValueError("transport marker differs from the verified source marker bytes")
        return stage.finish()
    except BaseException as original:
        if not stage._published:
            try:
                stage.abort()
            except BaseException as cleanup_error:
                if hasattr(original, "add_note"):
                    original.add_note(f"DCP stage cleanup also failed: {type(cleanup_error).__name__}")
                else:
                    raise
        stage.close()
        raise


def cleanup_empty_incarnation_stage_root(path: str | Path) -> None:
    """Remove a known-empty per-incarnation stage root after its child exited.

    The caller must have joined the exact child process and verified it is
    dead. This helper additionally refuses unknown files/stages and takes the
    persistent lock nonblocking before unlinking it. It never recursively
    removes an orphan left by a hard process death.
    """
    root = Path(path)
    if not root.exists() and not root.is_symlink():
        return
    if (not root.is_absolute() or os.path.normpath(str(root)) != str(root)
            or root.is_symlink() or root.resolve(strict=True) != root):
        raise ValueError("incarnation stage root is not a normalized real directory")
    info = root.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError("incarnation stage root is not owner-only 0700")
    entries = list(root.iterdir())
    if not entries:
        root.rmdir()
        parent_fd = os.open(root.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0))
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
        return
    if len(entries) != 1 or entries[0].name != ".transport.lock":
        raise RuntimeError("incarnation stage root contains an orphan or unknown entry")
    lock_path = entries[0]
    fd = os.open(lock_path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(fd)
        current = lock_path.lstat()
        if (not stat.S_ISREG(opened.st_mode) or opened.st_uid != os.geteuid()
                or stat.S_IMODE(opened.st_mode) != 0o600 or opened.st_nlink != 1
                or opened.st_size != 0
                or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
            raise RuntimeError("incarnation transport lock identity is unexpected")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if [item.name for item in root.iterdir()] != [".transport.lock"]:
            raise RuntimeError("incarnation stage root changed during cleanup")
        lock_path.unlink()
        root.rmdir()
        parent_fd = os.open(root.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0))
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    finally:
        os.close(fd)

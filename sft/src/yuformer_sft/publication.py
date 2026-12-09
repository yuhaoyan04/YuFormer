"""Cooperative write-once publication for fully written same-directory files.

All YuFormer producers publishing the same destination must use this helper.
The persistent per-destination flock serializes those cooperating writers. It
does not protect against a writer that bypasses this protocol.
"""
from __future__ import annotations

import errno
import fcntl
import os
from pathlib import Path
import stat


_LINK_UNSUPPORTED = {
    errno.EPERM,
    errno.EOPNOTSUPP,
    errno.ENOSYS,
    errno.EXDEV,
}
if hasattr(errno, "ENOTSUP"):
    _LINK_UNSUPPORTED.add(errno.ENOTSUP)


def _entry_stat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _require_regular_private_partial(path: Path) -> os.stat_result:
    info = _entry_stat(path)
    if info is None:
        raise FileNotFoundError(f"publication partial does not exist: {path}")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("publication partial must be a private regular file, not a symlink/alias")
    return info


def _check_destination_absent(path: Path) -> None:
    info = _entry_stat(path)
    if info is not None:
        if stat.S_ISLNK(info.st_mode):
            raise FileExistsError(f"refusing to replace destination symlink: {path}")
        raise FileExistsError(f"refusing to replace existing destination: {path}")


def _open_destination_lock(path: Path) -> int:
    lock_path = path.with_name(f".{path.name}.publication.lock")
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise OSError(errno.ENOTSUP, "O_NOFOLLOW is required for publication lock", str(lock_path))
    flags = os.O_CREAT | os.O_RDWR | nofollow | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(lock_path, flags, 0o600)
    try:
        opened = os.fstat(fd)
        named = lock_path.lstat()
        if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)):
            raise OSError(errno.EPERM, "publication lock path/inode validation failed", str(lock_path))
        return fd
    except BaseException:
        os.close(fd)
        raise


def _verify_lock_identity(fd: int, lock_path: Path) -> None:
    opened = os.fstat(fd)
    named = lock_path.lstat()
    if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
            or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)):
        raise OSError(errno.EPERM, "publication lock inode changed while acquiring lock", str(lock_path))


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_partial_once(partial_path: Path, destination_path: Path) -> str:
    """Publish a flushed/fsynced private partial once; return the method used.

    Both paths must be in the same resolved directory. The caller is
    responsible for flushing and fsyncing the partial's contents first. This
    helper keeps the persistent lock file to avoid split-lock races.

    Returns ``"hardlink"`` when no-clobber link publication works, or
    ``"replace_fallback"`` when the filesystem explicitly rejects hardlinks.
    Any failure raises and never reports completion. The partial remains on
    failures before publication; if a later unlink/directory-fsync fails, the
    already published destination and remaining evidence are retained.
    """
    partial = Path(partial_path)
    destination = Path(destination_path)
    partial_info = _require_regular_private_partial(partial)
    partial_parent = partial.parent.resolve(strict=True)
    destination_parent = destination.parent.resolve(strict=True)
    if partial_parent != destination_parent:
        raise ValueError("publication partial and destination must share one resolved directory")
    partial = partial_parent / partial.name
    destination = destination_parent / destination.name
    if partial == destination:
        raise ValueError("publication partial and destination must be distinct paths")
    _check_destination_absent(destination)

    lock_path = destination.with_name(f".{destination.name}.publication.lock")
    lock_fd = _open_destination_lock(destination)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        _verify_lock_identity(lock_fd, lock_path)
        _check_destination_absent(destination)
        current_partial = _require_regular_private_partial(partial)
        if (partial_info.st_dev, partial_info.st_ino, partial_info.st_size, partial_info.st_mtime_ns) != (
            current_partial.st_dev, current_partial.st_ino, current_partial.st_size, current_partial.st_mtime_ns
        ):
            raise OSError(errno.ESTALE, "publication partial changed after preflight", str(partial))

        try:
            os.link(partial, destination, follow_symlinks=False)
        except OSError as exc:
            if exc.errno not in _LINK_UNSUPPORTED:
                raise
            # Only cooperative writers are serialized by this persistent lock;
            # recheck immediately before replace and never overwrite a visible
            # destination observed under the protocol.
            _verify_lock_identity(lock_fd, lock_path)
            _check_destination_absent(destination)
            fallback_partial = _require_regular_private_partial(partial)
            if (partial_info.st_dev, partial_info.st_ino, partial_info.st_size, partial_info.st_mtime_ns) != (
                fallback_partial.st_dev, fallback_partial.st_ino,
                fallback_partial.st_size, fallback_partial.st_mtime_ns
            ):
                raise OSError(errno.ESTALE, "publication partial changed before fallback", str(partial))
            os.replace(partial, destination)
            method = "replace_fallback"
        else:
            partial.unlink()
            method = "hardlink"
        _fsync_directory(destination.parent)
        return method
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)

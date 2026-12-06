#!/usr/bin/env python3
"""Admit immutable, SHA-bound SQLite input with a closed, empty WAL only.

Never checkpoints, removes sidecars, or opens the source writable. Consumers
must close explicitly before publishing PASS and retain their final SHA check.
"""
import hashlib
import os
from pathlib import Path
import sqlite3
import stat


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(1 << 20):h.update(block)
    return h.hexdigest()


def layout(path):
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('SQLite source path or ancestor is a symlink')
    result = {}
    for suffix in ('', '-wal', '-shm', '-journal'):
        p = Path(str(path)+suffix)
        try:s = p.lstat()
        except FileNotFoundError:
            if not suffix:raise ValueError('SQLite source is missing')
            result[suffix] = None;continue
        if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
            raise ValueError('SQLite source or sidecar is not a unique regular file')
        if suffix == '-journal' or (suffix == '-wal' and s.st_size != 0):
            raise ValueError('SQLite source has journal or nonempty WAL')
        result[suffix] = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    return result


def no_live_users(binding):
    identities = {(s[0], s[1]) for s in binding.values() if s is not None}
    mapped = {(os.major(dev), os.minor(dev), inode) for dev, inode in identities}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            for fd in (proc/'fd').iterdir():
                try:s = fd.stat()
                except FileNotFoundError:continue
                if (s.st_dev, s.st_ino) in identities:
                    raise ValueError('SQLite source or sidecar has a live FD')
            with (proc/'maps').open() as f:
                for line in f:
                    fields = line.split(maxsplit=5)
                    if len(fields) < 5:continue
                    major, minor = (int(x, 16) for x in fields[3].split(':'))
                    if (major, minor, int(fields[4])) in mapped:
                        raise ValueError('SQLite source or sidecar has a live mapping')
        except (FileNotFoundError, ProcessLookupError):continue
        except PermissionError as error:
            raise ValueError('Cannot establish closed SQLite input across processes') from error


class BoundReadonlyConnection(sqlite3.Connection):
    def close(self):
        if getattr(self, '_binding_closed', False):return
        super().close()
        self._binding_closed = True
        if not hasattr(self, '_binding'):return
        if layout(self._source_path) != self._binding:
            raise ValueError('SQLite source or sidecar stat changed during immutable read')
        no_live_users(self._binding)


def connect_closed_database(path, expected_sha, pins):
    path = Path(path).absolute()
    if (not isinstance(expected_sha, str) or len(expected_sha) != 64
            or any(c not in '0123456789abcdef' for c in expected_sha)):
        raise ValueError('SQLite input SHA must be explicit')
    before = layout(path);no_live_users(before)
    if sha(path) != expected_sha or layout(path) != before:
        raise ValueError('SQLite source SHA/stat binding failed')
    no_live_users(before)
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True, factory=BoundReadonlyConnection)
    db._source_path, db._binding = path, before
    try:
        db.execute('PRAGMA cache_size=-32768')
        pins[str(path)] = expected_sha
        return db
    except BaseException:
        db.close();raise

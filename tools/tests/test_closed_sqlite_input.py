import importlib.util
import ctypes
from pathlib import Path
import shutil
import sqlite3

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('closed_sqlite_input_tests', ROOT/'tools/closed_sqlite_input.py')
m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def database(tmp_path):
    p = tmp_path/'source.sqlite'
    db = sqlite3.connect(p);db.execute('CREATE TABLE records(x TEXT)');db.execute("INSERT INTO records VALUES('original')");db.commit();db.close()
    return p


@pytest.mark.parametrize('wal', [False, True])
def test_actual_readonly_read_preserves_main_and_closed_empty_sidecars(tmp_path, wal):
    p = database(tmp_path)
    if wal:
        Path(str(p)+'-wal').write_bytes(b'');Path(str(p)+'-shm').write_bytes(b'X'*32768)
    before = m.layout(p);digest = m.sha(p);pins = {};db = m.connect_closed_database(p, digest, pins)
    assert db.execute('SELECT x FROM records').fetchall() == [('original',)]
    with pytest.raises(sqlite3.OperationalError):db.execute("INSERT INTO records VALUES('forbidden')")
    db.close();db.close()
    assert m.layout(p) == before and m.sha(p) == digest and pins == {str(p): digest}


@pytest.mark.parametrize('suffix,data', [('-wal', b'uncheckpointed'), ('-journal', b'')])
def test_nonempty_wal_or_any_journal_is_refused(tmp_path, suffix, data):
    p = database(tmp_path);Path(str(p)+suffix).write_bytes(data)
    with pytest.raises(ValueError, match='journal or nonempty WAL'):m.connect_closed_database(p, m.sha(p), {})


@pytest.mark.parametrize('suffix', ['', '-wal', '-shm'])
def test_even_empty_wal_or_shm_with_any_live_fd_is_refused(tmp_path, suffix):
    p = database(tmp_path);target = Path(str(p)+suffix)
    if suffix:target.write_bytes(b'')
    with target.open('rb'):
        with pytest.raises(ValueError, match='live FD'):m.connect_closed_database(p, m.sha(p), {})


def test_mapping_detected_after_original_handle_closed(tmp_path):
    p = database(tmp_path)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    length = p.stat().st_size
    with p.open('rb') as f:view = libc.mmap(None, length, 1, 1, f.fileno(), 0)
    assert view != ctypes.c_void_p(-1).value
    try:
        with pytest.raises(ValueError, match='live mapping'):m.connect_closed_database(p, m.sha(p), {})
    finally:assert libc.munmap(view, length) == 0


@pytest.mark.parametrize('kind', ['main_symlink', 'sidecar_symlink', 'main_hardlink', 'sidecar_hardlink', 'ancestor_symlink', 'sidecar_directory'])
def test_aliases_cannot_be_interpreted_as_closed_empty_wal(tmp_path, kind):
    p = database(tmp_path)
    if kind == 'main_symlink':
        other = tmp_path/'link.sqlite';other.symlink_to(p);p = other
    elif kind == 'sidecar_symlink':Path(str(p)+'-wal').symlink_to(p)
    elif kind == 'main_hardlink':(tmp_path/'other.sqlite').hardlink_to(p)
    elif kind == 'sidecar_hardlink':
        sidecar = Path(str(p)+'-wal');sidecar.write_bytes(b'');(tmp_path/'other-wal').hardlink_to(sidecar)
    elif kind == 'ancestor_symlink':
        alias = tmp_path/'alias';alias.symlink_to(tmp_path, target_is_directory=True);p = alias/p.name
    else:Path(str(p)+'-wal').mkdir()
    with pytest.raises(ValueError):m.connect_closed_database(p, m.sha(p), {})


@pytest.mark.parametrize('damage', ['main', 'sidecar'])
def test_changes_during_sha_are_refused_before_connection(tmp_path, monkeypatch, damage):
    p = database(tmp_path);original = m.sha
    def change(path):
        digest = original(path)
        if damage == 'main':path.touch()
        else:Path(str(path)+'-wal').write_bytes(b'')
        return digest
    monkeypatch.setattr(m, 'sha', change)
    with pytest.raises(ValueError, match='SHA/stat'):m.connect_closed_database(p, original(p), {})


@pytest.mark.parametrize('damage', ['main', 'wal', 'shm'])
def test_source_or_sidecar_mutation_during_read_fails_explicit_close(tmp_path, damage):
    p = database(tmp_path);db = m.connect_closed_database(p, m.sha(p), {})
    assert db.execute('SELECT count(*) FROM records').fetchone() == (1,)
    if damage == 'main':p.touch()
    else:Path(str(p)+'-'+damage).write_bytes(b'')
    with pytest.raises(ValueError, match='stat changed'):db.close()


def test_wrong_sha_refused(tmp_path):
    p = database(tmp_path)
    with pytest.raises(ValueError, match='SHA/stat'):m.connect_closed_database(p, '0'*64, {})


def checkpointed_writer(tmp_path):
    p = tmp_path/'writer.sqlite';db = sqlite3.connect(p)
    assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
    db.execute('CREATE TABLE records(x TEXT)');db.execute("INSERT INTO records VALUES('checkpointed')");db.commit()
    assert db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0] == 0
    assert Path(str(p)+'-wal').stat().st_size == 0
    return p, db


def test_actual_checkpointed_wal_mode_copy_with_retained_empty_sidecars(tmp_path):
    source, writer = checkpointed_writer(tmp_path);target = tmp_path/'closed.sqlite'
    for suffix in ['', '-wal', '-shm']:shutil.copy2(Path(str(source)+suffix), Path(str(target)+suffix))
    writer.close();before = m.layout(target);db = m.connect_closed_database(target, m.sha(target), {})
    assert db.execute('SELECT x FROM records').fetchall() == [('checkpointed',)]
    db.close();assert m.layout(target) == before


def test_checkpointed_empty_wal_does_not_admit_live_sqlite_writer(tmp_path):
    p, writer = checkpointed_writer(tmp_path)
    try:
        with pytest.raises(ValueError, match='live FD'):m.connect_closed_database(p, m.sha(p), {})
    finally:writer.close()

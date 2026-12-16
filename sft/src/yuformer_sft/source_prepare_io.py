"""Caller-bound source/JSON-tokenizer I/O adapter.

All paths, immutable file identities and budgets are provided explicitly by the
caller. Use SourcePrepareIO as a non-nested process-wide context around the real
producer main; do not use it concurrently with unrelated file-reading threads.

Original governance, packing, dedup, row ordering and output logic stay in the
actual producer. Imports, caches, unrelated controls, SQLite and outputs require
separate caller-enforced limits. This adapter is not a native I/O sandbox.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import locale
import os
import re
import sqlite3
from urllib.parse import quote
from pathlib import Path
import stat
import threading


class SourceIODenied(RuntimeError):
    pass


def need(value, code):
    if not value:
        raise SourceIODenied(code)


def integer(value, minimum=0):
    need(type(value) is int and value >= minimum, 'E_SOURCE_IO_INTEGER')
    return value


def canonical(path):
    need(type(path) is str and os.path.isabs(path) and os.path.normpath(path) == path,
         'E_SOURCE_IO_CANONICAL_PATH')
    return path


def utf8_control_encoding(value):
    if value in (None,'utf-8','utf8'):
        return True
    if value == 'locale':
        # pathlib.read_text() in supported CPython versions can pass this
        # sentinel instead of None. Accept it only for a real UTF8 locale.
        encoding = locale.getencoding() if hasattr(locale,'getencoding') else locale.getpreferredencoding(False)
        return encoding.lower().replace('-','').replace('_','') == 'utf8'
    return False


def identity(info):
    # Explicit dev/ino/mode/size/mtime/ctime/nlink order.
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)


@dataclass(frozen=True)
class FileSpec:
    path: str
    before: tuple[int, ...]
    role: str
    read_cap: int
    open_cap: int
    max_request_bytes: int
    footer_rows: int | None = None

    def __post_init__(self):
        canonical(self.path)
        need(type(self.before) is tuple and len(self.before) == 7
             and all(type(x) is int for x in self.before) and stat.S_ISREG(self.before[2])
             and self.before[3] >= 0 and self.before[6] == 1, 'E_SOURCE_IO_FILE_IDENTITY')
        need(self.role in ('parquet','tokenizer_json','control_json'), 'E_SOURCE_IO_ROLE')
        integer(self.read_cap); integer(self.open_cap); integer(self.max_request_bytes,1)
        if self.role == 'parquet': integer(self.footer_rows,1)
        else: need(self.footer_rows is None,'E_SOURCE_IO_JSON_NO_FOOTER')


class ReadBudget:
    def __init__(self, *, specs, total_read_cap):
        self.total_cap = integer(total_read_cap)
        self.specs = {}
        for spec in specs:
            need(type(spec) is FileSpec and spec.path not in self.specs, 'E_SOURCE_IO_SPEC_ROSTER')
            self.specs[spec.path] = spec
        need(bool(self.specs), 'E_SOURCE_IO_EMPTY_ROSTER')
        self.lock = threading.RLock()
        self.requested = self.returned = self.read_calls = 0
        self.opens = self.fds_created = 0
        self.poisoned = False
        self.readers = []
        self.by_file = {path:dict(requested=0,returned=0,read_calls=0,opens=0,fds_created=0)
                        for path in self.specs}

    def reserve_open(self, spec, reader):
        with self.lock:
            need(not self.poisoned and self.specs.get(spec.path) is spec, 'E_SOURCE_IO_UNBOUND_OPEN')
            row = self.by_file[spec.path]
            if row['opens'] + 1 > spec.open_cap:
                self.poisoned = True
                raise SourceIODenied('E_SOURCE_IO_OPEN_CAP_BEFORE_ACCESS')
            self.opens += 1; row['opens'] += 1
            self.readers.append(reader)

    def created_fd(self, spec):
        with self.lock:
            self.fds_created += 1; self.by_file[spec.path]['fds_created'] += 1

    def reserve_read(self, spec, count):
        integer(count)
        with self.lock:
            row = self.by_file[spec.path]
            if (self.poisoned or count > spec.max_request_bytes
                    or self.requested + count > self.total_cap
                    or row['requested'] + count > spec.read_cap):
                self.poisoned = True
                raise SourceIODenied('E_SOURCE_IO_READ_CAP_BEFORE_ACCESS')
            self.requested += count; row['requested'] += count
            self.read_calls += 1; row['read_calls'] += 1

    def observe(self, spec, count):
        with self.lock:
            integer(count)
            self.returned += count; self.by_file[spec.path]['returned'] += count
            need(self.returned <= self.requested
                 and self.by_file[spec.path]['returned'] <= self.by_file[spec.path]['requested'],
                 'E_SOURCE_IO_OBSERVED_WITHOUT_REQUEST')

    def open_reader(self, path):
        need(path in self.specs, 'E_SOURCE_IO_UNKNOWN_PATH')
        return BoundedSeekableReader(self, self.specs[path])

    def close(self):
        with self.lock:
            readers = list(self.readers)
        errors = []
        for reader in reversed(readers):
            try: reader.close()
            except BaseException as error: errors.append(error)
        if errors:
            self.poisoned = True
            primary = errors[0]
            for error in errors[1:]: primary.add_note('source close also failed: '+type(error).__name__)
            raise primary

    def snapshot(self):
        with self.lock:
            return dict(requested_application_bytes=self.requested,
                returned_application_bytes=self.returned,read_calls=self.read_calls,
                opens_reserved=self.opens,fds_created=self.fds_created,
                owned_fds_close_confirmed=all(r.fd_close_confirmed for r in self.readers),
                by_file={path:dict(row) for path,row in self.by_file.items()},
                by_role={role:{key:sum(self.by_file[path][key] for path,spec in self.specs.items() if spec.role == role)
                         for key in ('requested','returned','read_calls','opens','fds_created')}
                         for role in ('parquet','tokenizer_json','control_json')},
                poisoned=self.poisoned,physical_disk_or_pagefault_measurement=False,
                native_import_cache_control_output_observed_bytes=None)


class BoundedSeekableReader(io.RawIOBase):
    """Genuine unbuffered seekable FD; no descriptor escapes to native code.

    read(n)/readinto reserve the full nonnegative request before os.read/readv,
    including requests beyond EOF. read(-1) reserves exact remaining bytes.
    Failures/short reads never refund the shared per-member/global allowance.
    """
    def __init__(self, budget, spec):
        super().__init__()
        self.budget, self.spec = budget, spec
        self.lock = threading.RLock()
        self._fd = None
        self.fd_close_confirmed = True
        self.mode = 'rb'
        budget.reserve_open(spec,self)
        try:
            self._check_path()
            self._fd = os.open(spec.path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
            self.fd_close_confirmed = False
            budget.created_fd(spec)
            self._check()
        except BaseException as primary:
            try: self.close()
            except BaseException as cleanup: primary.add_note('source construction close failed: '+type(cleanup).__name__)
            raise

    def _check_path(self):
        current = Path(self.spec.path)
        for member in (current,*current.parents):
            need(not stat.S_ISLNK(os.lstat(member).st_mode),'E_SOURCE_IO_PARENT_SYMLINK')
        need(identity(os.lstat(current)) == self.spec.before,'E_SOURCE_IO_NAMED_IDENTITY_CHANGED')

    def _check(self):
        try:
            need(not self.closed and self._fd is not None,'E_SOURCE_IO_READER_CLOSED')
            self._check_path()
            need(identity(os.fstat(self._fd)) == self.spec.before,'E_SOURCE_IO_FD_IDENTITY_CHANGED')
        except BaseException:
            self.budget.poisoned = True
            raise

    def readable(self): return not self.closed
    def seekable(self): return not self.closed
    def writable(self): return False

    def fileno(self):
        raise io.UnsupportedOperation('bounded source descriptor is private')

    @property
    def name(self): return '<bounded-source>'

    def tell(self):
        with self.lock:
            self._check()
            return os.lseek(self._fd,0,os.SEEK_CUR)

    def seek(self, offset, whence=os.SEEK_SET):
        need(type(offset) is int and type(whence) is int
             and whence in (os.SEEK_SET,os.SEEK_CUR,os.SEEK_END),'E_SOURCE_IO_SEEK_ARGUMENT')
        with self.lock:
            self._check()
            base = 0 if whence == os.SEEK_SET else self.spec.before[3] if whence == os.SEEK_END else os.lseek(self._fd,0,os.SEEK_CUR)
            target = base + offset
            need(0 <= target <= self.spec.before[3],'E_SOURCE_IO_SEEK_RANGE')
            result = os.lseek(self._fd,target,os.SEEK_SET)
            self._check()
            return result

    def _request(self, size):
        need(type(size) is int and size >= -1,'E_SOURCE_IO_READ_ARGUMENT')
        self._check()
        position = os.lseek(self._fd,0,os.SEEK_CUR)
        need(0 <= position <= self.spec.before[3],'E_SOURCE_IO_CURSOR')
        count = self.spec.before[3]-position if size == -1 else size
        self.budget.reserve_read(self.spec,count)
        return count

    def read(self, size=-1):
        with self.lock:
            count = self._request(size)
            try:
                raw = os.read(self._fd,count)
                self.budget.observe(self.spec,len(raw))
                self._check()
                return raw
            except BaseException:
                self.budget.poisoned = True
                raise

    def readall(self):
        # TextIOWrapper.read() uses this genuine remaining-file request, without
        # unaccounted BufferedReader prefetch or inherited8192-byte read loops.
        return self.read(-1)

    def readinto(self, buffer):
        view = memoryview(buffer)
        need(not view.readonly and view.c_contiguous,'E_SOURCE_IO_WRITABLE_CONTIGUOUS_BUFFER')
        view = view.cast('B')
        with self.lock:
            count = self._request(len(view))
            try:
                result = os.readv(self._fd,[view[:count]])
                self.budget.observe(self.spec,result)
                self._check()
                return result
            except BaseException:
                self.budget.poisoned = True
                raise

    def close(self):
        with self.lock:
            if self.closed:
                need(self.fd_close_confirmed,'E_SOURCE_IO_CLOSE_STATE_UNKNOWN')
                return
            primary = None
            if self._fd is not None:
                # Never refuse to close a replaced/changed source. Integrity
                # failures still surface after the owned descriptor is closed.
                try: self._check()
                except BaseException as error: primary = error
                fd,self._fd = self._fd,None
                try:
                    os.close(fd)
                    self.fd_close_confirmed = True
                except BaseException as error:
                    if primary is None: primary = error
                    else: primary.add_note('FD close failed: '+type(error).__name__)
            try: super().close()
            except BaseException as error:
                if primary is None: primary = error
                else: primary.add_note('RawIO close failed: '+type(error).__name__)
            if primary is not None:
                self.budget.poisoned = True
                raise primary


class _ControlTextReader(io.TextIOWrapper):
    def __init__(self, raw, budget):
        self._source_budget = budget
        super().__init__(raw,encoding='utf-8',errors='strict',newline=None)

    def _failure(self,error):
        self._source_budget.poisoned = True
        if isinstance(error,SourceIODenied): raise error
        raise SourceIODenied('E_SOURCE_IO_CONTROL_READ_OR_UTF8') from error

    def read(self,size=-1):
        try: return super().read(size)
        except BaseException as error: return self._failure(error)

    def readline(self,size=-1):
        try: return super().readline(size)
        except BaseException as error: return self._failure(error)


class _ParquetLease:
    def __init__(self):
        self.raw = self.arrow = self.parquet = None
        self.close_returned = False
        self.member = None
        self.rows_yielded = 0
        self.exhausted = False

    def close(self):
        if self.close_returned: return
        errors = []
        for handle in (self.parquet,self.arrow,self.raw):
            if handle is not None:
                try:
                    if handle is self.parquet:
                        # ParquetFile given an external PythonFile may otherwise
                        # treat close(force=False) as a no-op. This lease owns it.
                        handle.close(force=True)
                    else:
                        handle.close()
                except BaseException as error: errors.append(error)
        if errors:
            first = errors[0]
            for error in errors[1:]: first.add_note('Arrow/source close failed: '+type(error).__name__)
            raise first
        self.close_returned = True

    def snapshot(self):
        # Some Arrow releases expose ParquetFile.closed, some only close().
        return dict(member=self.member,rows_yielded=self.rows_yielded,exhausted=self.exhausted,
            close_returned=self.close_returned,
            parquet_closed=None if self.parquet is None else getattr(self.parquet,'closed',None),
            python_file_closed=None if self.arrow is None else self.arrow.closed,
            raw_fd_close_confirmed=None if self.raw is None else self.raw.fd_close_confirmed)


_ACTIVE = None


class SourcePrepareIO:
    def __init__(self, *, producer_module, pyarrow_module, parquet_module,
                 tokenizers_module, budget, protected_raw_root, tokenizer_path,
                 candidate_db_path, max_database_bytes, metadata_field_cap, expected_total_rows, source_id):
        need(type(budget) is ReadBudget,'E_SOURCE_IO_SHARED_BUDGET_REQUIRED')
        self.producer,self.pa,self.pq,self.tokenizers = producer_module,pyarrow_module,parquet_module,tokenizers_module
        self.budget = budget
        self.raw_root,self.tokenizer_path = canonical(protected_raw_root),canonical(tokenizer_path)
        need(type(source_id) is str and re.fullmatch('[a-z][a-z0-9_]*',source_id),'E_SOURCE_IO_SOURCE_ID')
        self.source_id=source_id
        sources = [s for s in budget.specs.values() if s.role == 'parquet']
        tokens = [s for s in budget.specs.values() if s.role == 'tokenizer_json']
        controls = {s.path for s in budget.specs.values() if s.role == 'control_json'}
        expected_controls = {s.path+'.receipt.json' for s in sources} | {
            str(Path(self.raw_root).parent/'source_assets.lock.json'),
            str(Path(self.raw_root).parent/'download_status.json')}
        need(0 < len(sources) <= 128 and len(tokens) == 1 and len(controls) == len(sources)+2
             and controls == expected_controls and len(budget.specs) == 2*len(sources)+3
             and tokens[0].path == tokenizer_path
             and all(s.path.startswith(self.raw_root+'/'+self.source_id+'/') and s.path.endswith('.parquet') for s in sources),
             'E_SOURCE_IO_EXACT_WHOLE_ASSET_ROSTER')
        self.database_path = canonical(candidate_db_path)
        self.database_cap = integer(max_database_bytes,1)  # Explicit caller limit; no output limit is raised here.
        self.field_cap = integer(metadata_field_cap,64)
        need(self.field_cap <= 65536,'E_SOURCE_IO_METADATA_FIELD_CAP')
        self.expected_total = integer(expected_total_rows,1)
        need(sum(spec.footer_rows for spec in sources) == self.expected_total,
             'E_SOURCE_IO_BOUND_FOOTER_TOTAL')
        self.source_specs = {spec.path:spec for spec in sources}
        self.whole_sha = {}
        self.completed_assets = None
        self.completion_verified = False
        self.execution_requested = False
        self.args = None
        self.rust_class = tokenizers_module.Tokenizer
        self.saved = []
        self.parquets = []
        self.footers = []
        self.from_str_calls = 0
        self.active = self.closed = self.used = False
        self.owner = threading.get_ident()

    def _active(self):
        need(self.active and not self.closed and _ACTIVE is self,'E_SOURCE_IO_SCOPE_INACTIVE')

    def _patch(self, owner, name, value):
        original = getattr(owner,name)
        setattr(owner,name,value)
        self.saved.append((owner,name,original,value))

    def _restore(self):
        errors=[]
        for owner,name,original,replacement in reversed(self.saved):
            try:
                need(getattr(owner,name) is replacement,'E_SOURCE_IO_PATCH_CHANGED')
            except BaseException as error: errors.append(error)
            try: setattr(owner,name,original)
            except BaseException as error: errors.append(error)
        self.saved.clear()
        return errors

    def _select(self,path):
        value = os.fspath(path)
        need(type(value) is str,'E_SOURCE_IO_PATH_TYPE')
        if value in self.budget.specs: return value
        # Deny canonical/lexical aliases and unbound raw members; other control,
        # source-code and output paths remain under independent caller scope.
        if os.path.isabs(value):
            normalized = os.path.normpath(value)
            if (normalized in self.budget.specs or value.startswith(self.raw_root+'/')
                    or normalized.startswith(self.raw_root+'/')):
                self.budget.poisoned = True
                raise SourceIODenied('E_SOURCE_IO_UNBOUND_OR_NONCANONICAL_RAW_PATH')
        return None

    def source_rows(self,path):
        self._active()
        member = canonical(os.fspath(path))
        need(member in self.budget.specs and self.budget.specs[member].role == 'parquet',
             'E_SOURCE_IO_UNKNOWN_PARQUET_PATH')
        self.pa.set_cpu_count(2); self.pa.set_io_thread_count(2)
        lease = _ParquetLease(); lease.member = member; self.parquets.append(lease)
        primary = None
        try:
            lease.raw = self.budget.open_reader(member)
            lease.arrow = self.pa.PythonFile(lease.raw,mode='r')
            lease.parquet = self.pq.ParquetFile(lease.arrow)
            need(lease.parquet.metadata.num_rows == self.source_specs[member].footer_rows,
                 'E_SOURCE_IO_REAL_FOOTER_ROW_COUNT')
            offset = 0
            # Keep the original row iteration, batch size, threading and offsets.
            for batch in lease.parquet.iter_batches(batch_size=16,use_threads=False):
                for row in batch.to_pylist():
                    self._active()
                    lease.rows_yielded += 1
                    yield offset,row
                    offset += 1
            lease.exhausted = True
            need(offset == self.source_specs[member].footer_rows,'E_SOURCE_IO_EXHAUSTED_ROW_COUNT')
        except BaseException as error:
            primary = error
            self.budget.poisoned = True
            raise
        finally:
            try: lease.close()
            except BaseException as cleanup:
                if primary is None: raise
                primary.add_note('Parquet lease close failed: '+type(cleanup).__name__)

    def parquet_footer_rows(self,path):
        self._active()
        member=canonical(os.fspath(path))
        need(member in self.source_specs,'E_SOURCE_IO_UNKNOWN_FOOTER_PATH')
        lease=_ParquetLease();lease.member=member;self.footers.append(lease)
        primary=None
        try:
            lease.raw=self.budget.open_reader(member)
            lease.arrow=self.pa.PythonFile(lease.raw,mode='r')
            lease.parquet=self.pq.ParquetFile(lease.arrow)
            rows=lease.parquet.metadata.num_rows
            need(rows==self.source_specs[member].footer_rows,'E_SOURCE_IO_REAL_FOOTER_ROW_COUNT')
            return rows
        except BaseException as error:
            self.budget.poisoned=True;primary=error;raise
        finally:
            try:lease.close()
            except BaseException as cleanup:
                if primary is None:raise
                primary.add_note('footer lease close failed: '+type(cleanup).__name__)

    def _tokenizer_from_file(self,path):
        self._active()
        need(type(path) is str and path == self.tokenizer_path,'E_SOURCE_IO_TOKENIZER_JSON_PATH')
        try:
            with self.budget.open_reader(path) as reader:
                raw = reader.read()
            result = self.rust_class.from_str(raw.decode('utf-8'))
            need(type(result) is self.rust_class,'E_SOURCE_IO_GENUINE_RUST_TOKENIZER')
            self.from_str_calls += 1
            return result
        except BaseException as error:
            self.budget.poisoned = True
            if isinstance(error,SourceIODenied): raise
            raise SourceIODenied('E_SOURCE_IO_TOKENIZER_JSON_READ_OR_PARSE') from error

    def _completed_sqlite(self,*,immutable=False):
        path = Path(self.database_path)
        for member in (path,*path.parents):
            need(not stat.S_ISLNK(os.lstat(member).st_mode),'E_SOURCE_IO_OUTPUT_DB_SYMLINK')
        before = identity(os.lstat(path))
        need(stat.S_ISREG(before[2]) and before[6] == 1 and 0 < before[3] <= self.database_cap,
             'E_SOURCE_IO_OUTPUT_DB_GEOMETRY')
        connection = sqlite3.connect('file:'+quote(self.database_path,safe='/')+'?mode=ro'+('&immutable=1' if immutable else ''),
                                     uri=True,timeout=0.0)
        try:
            # Only the original producer-owned completed_assets table; <=bound N+1 rows.
            rows = connection.execute('SELECT path,sha,rows FROM completed_assets ORDER BY path LIMIT ?',(len(self.source_specs)+1,)).fetchall()
        finally:
            connection.close()
        need(identity(os.lstat(path)) == before,'E_SOURCE_IO_OUTPUT_DB_CHANGED')
        need(len(rows) == len(self.source_specs),'E_SOURCE_IO_COMPLETED_ASSETS_COUNT')
        actual = {}
        for row in rows:
            need(type(row) is tuple and len(row) == 3,'E_SOURCE_IO_COMPLETED_ROW_SHAPE')
            member,sha,count = row
            need(type(member) is str and len(member.encode('utf-8')) <= self.field_cap
                 and member in self.source_specs and member not in actual
                 and type(sha) is str and re.fullmatch('[a-f0-9]{64}',sha)
                 and type(count) is int and count == self.source_specs[member].footer_rows,
                 'E_SOURCE_IO_COMPLETED_ROW_BINDING')
            need(self.whole_sha.get(member) == sha,'E_SOURCE_IO_COMPLETED_ACTUAL_WHOLE_SHA')
            actual[member] = dict(sha256=sha,rows=count)
        need(set(actual) == set(self.source_specs),'E_SOURCE_IO_COMPLETED_ROSTER')
        return actual

    def _complete_gate(self,path,status):
        try:
            need(self.execution_requested and self.args is not None
                 and canonical(os.fspath(path)) == str(self.args.out/'preparation_status.json'),
                 'E_SOURCE_IO_COMPLETION_OUTPUT')
            need(not self.budget.poisoned and self.from_str_calls == 1,'E_SOURCE_IO_POISON_OR_TOKENIZER_CALLS')
            counts = status.get('counts',{})
            source_rows = counts.get('source_rows')
            need(type(source_rows) is int and source_rows == self.expected_total
                 and status.get('sources') == {self.source_id:self.expected_total}
                 and status.get('source_selection') == self.source_id,'E_SOURCE_IO_COMPLETE_STATUS_COUNTS')
            need(len(self.parquets) == len(self.source_specs) and {lease.member for lease in self.parquets} == set(self.source_specs)
                 and all(lease.exhausted and lease.close_returned
                         and lease.rows_yielded == self.source_specs[lease.member].footer_rows
                         for lease in self.parquets),'E_SOURCE_IO_ALL_BOUND_STREAMS_EXHAUSTED')
            need(all(reader.closed and reader.fd_close_confirmed for reader in self.budget.readers),
                 'E_SOURCE_IO_OPEN_FD_BEFORE_PUBLICATION')
            self.completed_assets = self._completed_sqlite(immutable=status.get('status')=='STRUCTURAL_ASSET_SHARD_PREPARED_NOT_FULL_SOURCE_NOT_TRAINING_RELEASE')
        except BaseException as error:
            self.budget.poisoned = True
            if isinstance(error,SourceIODenied): raise
            raise SourceIODenied('E_SOURCE_IO_COMPLETION_CHECK_FAILED') from error

    def __enter__(self):
        global _ACTIVE
        need(not self.used and _ACTIVE is None and threading.get_ident() == self.owner,
             'E_SOURCE_IO_SCOPE_REENTRY_OR_OWNER')
        self.used = self.active = True
        _ACTIVE = self
        original_open = Path.open
        original_sha = self.producer.sha
        original_atomic = self.producer.atomic
        adapter = self
        def targeted_open(path,mode='r',buffering=-1,encoding=None,errors=None,newline=None):
            member = adapter._select(path)
            if member is None:
                return original_open(path,mode,buffering,encoding,errors,newline)
            reader = None
            try:
                adapter._active()
                if mode == 'rb':
                    need(buffering in (-1,0) and encoding is None and errors is None                         and newline is None,'E_SOURCE_IO_READONLY_BINARY_MODE')
                    return adapter.budget.open_reader(member)
                need(adapter.budget.specs[member].role == 'control_json'
                     and mode in ('r','rt') and buffering == -1
                     and utf8_control_encoding(encoding) and errors in (None,'strict')
                     and newline is None,'E_SOURCE_IO_EXACT_UTF8_CONTROL_MODE')
                reader = adapter.budget.open_reader(member)
                return _ControlTextReader(reader,adapter.budget)
            except BaseException as error:
                adapter.budget.poisoned = True
                if reader is not None:
                    try: reader.close()
                    except BaseException as cleanup: error.add_note('control wrapper close failed: '+type(cleanup).__name__)
                if isinstance(error,SourceIODenied): raise
                raise SourceIODenied('E_SOURCE_IO_EXACT_INPUT_OPEN_FAILED') from error
        def actual_sha(path):
            value = original_sha(path)
            member = adapter._select(path)
            if member is not None:
                need(type(value) is str and re.fullmatch('[a-f0-9]{64}',value),'E_SOURCE_IO_ACTUAL_SHA_RETURN')
                previous = adapter.whole_sha.get(member)
                need(previous is None or previous == value,'E_SOURCE_IO_WHOLE_SHA_CHANGED')
                adapter.whole_sha[member] = value
            return value
        def actual_atomic(path,value):
            complete = type(value) is dict and value.get('status') in ('STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE','STRUCTURAL_ASSET_SHARD_PREPARED_NOT_FULL_SOURCE_NOT_TRAINING_RELEASE')
            if complete: adapter._complete_gate(path,value)
            result = original_atomic(path,value)
            if complete: adapter.completion_verified = True
            return result
        class CountedTokenizer:
            @staticmethod
            def from_file(path): return adapter._tokenizer_from_file(path)
        try:
            self._patch(Path,'open',targeted_open)
            self._patch(self.producer,'source_rows',self.source_rows)
            if hasattr(self.producer,'parquet_footer_rows'):
                self._patch(self.producer,'parquet_footer_rows',self.parquet_footer_rows)
            self._patch(self.producer,'sha',actual_sha)
            self._patch(self.producer,'atomic',actual_atomic)
            self._patch(self.tokenizers,'Tokenizer',CountedTokenizer)
        except BaseException as error:
            self.__exit__(type(error),error,error.__traceback__)
            raise
        return self

    def run_prepare(self,args):
        self._active()
        need(getattr(args,'source_id',None) == self.source_id
             and canonical(os.fspath(args.acquisition))+'/raw' == self.raw_root
             and canonical(os.fspath(args.tokenizer)) == self.tokenizer_path,
             'E_SOURCE_IO_ORIGINAL_SINGLE_SOURCE_ARGUMENTS')
        need(not self.execution_requested and canonical(os.fspath(args.out))+'/candidate_index.sqlite'
             == self.database_path,'E_SOURCE_IO_EXACT_ORIGINAL_DB_OUTPUT')
        self.args = args
        self.execution_requested = True
        # Actual producer: all receipt/whole-SHA/adapt/quality/packing/dedup,
        # insertion/output/lineage/status behavior stays in the original main.
        result = self.producer.main(args)
        need(self.completion_verified and not self.budget.poisoned,'E_SOURCE_IO_INCOMPLETE_PRODUCER_RETURN')
        return result

    def __exit__(self,exc_type,primary,traceback):
        global _ACTIVE
        self.active = False
        if primary is not None: self.budget.poisoned = True
        errors = self._restore()
        for lease in reversed(self.parquets+self.footers):
            try: lease.close()
            except BaseException as error: errors.append(error)
        try: self.budget.close()
        except BaseException as error: errors.append(error)
        if self.budget.poisoned or (self.execution_requested and not self.completion_verified):
            errors.append(SourceIODenied('E_SOURCE_IO_POISONED_OR_INCOMPLETE_AT_FINISH'))
        self.closed = not errors and all(r.fd_close_confirmed for r in self.budget.readers)
        _ACTIVE = None
        if errors:
            self.budget.poisoned = True
            if primary is None: raise errors[0]
            for error in errors: primary.add_note('source IO scope cleanup failed: '+type(error).__name__)
        return False

    def snapshot(self):
        return dict(scope='ONLY_BOUND_WHOLE_ASSET_PARQUET_TOKENIZER_CONTROL_INPUTS_NOT_QUALIFICATION',
            budget=self.budget.snapshot(),from_str_calls=self.from_str_calls,
            arrow=[lease.snapshot() for lease in self.parquets],footer_reads=[lease.snapshot() for lease in self.footers],closed=self.closed,
            structural_completion_verified=self.completion_verified,completed_assets=self.completed_assets,
            expected_total_rows=self.expected_total,sqlite_completed_assets_native_read_bytes=None,
            original_governance_and_dedup_unchanged=True,
            imports_native_cache_controls_sqlite_outputs_observed_bytes=None)

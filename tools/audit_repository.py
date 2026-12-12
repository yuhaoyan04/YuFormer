#!/usr/bin/env python3
"""Inspect staged Git blobs and maintained document links before publication."""
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SECRET_PATTERNS = [rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
    rb'gh[pousr]_[A-Za-z0-9]{36,}', rb'github_pat_[A-Za-z0-9_]{70,}',
    rb'AKIA[A-Z0-9]{16}', rb'hf_[A-Za-z0-9]{30,}', rb'sk-proj-[A-Za-z0-9_-]{40,}']
COMPILED_SECRET_PATTERNS = [re.compile(pattern) for pattern in SECRET_PATTERNS]
READ_CHUNK_BYTES = 64 * 1024
SECRET_CARRY_BYTES = 256
MAX_BLOB_BYTES = 20 * 1024**2
MAX_HEADER_BYTES = 4096


def read_exact(stream, count):
    """Read exactly count bytes using bounded requests; fail on early EOF."""
    result = bytearray()
    while len(result) < count:
        piece = stream.read(min(READ_CHUNK_BYTES, count - len(result)))
        if not piece:
            raise ValueError('truncated git cat-file batch response')
        result.extend(piece)
    return bytes(result)


def parse_batch_header(header, requested_oid):
    if not header or len(header) > MAX_HEADER_BYTES or not header.endswith(b'\n'):
        raise ValueError('invalid git cat-file batch header')
    fields = header[:-1].split(b' ')
    if len(fields) != 3 or any(not field for field in fields):
        raise ValueError('invalid git cat-file batch header')
    actual_oid, kind, size_text = fields
    if actual_oid.decode('ascii', 'strict') != requested_oid:
        raise ValueError('git cat-file batch object ID mismatch')
    if kind != b'blob':
        raise ValueError('git cat-file batch object is not a blob')
    if (not size_text.isdigit() or len(size_text) > 20
            or (len(size_text) > 1 and size_text.startswith(b'0'))):
        raise ValueError('invalid git cat-file batch object size')
    return int(size_text)


def scan_batch_stream(entries, stdin, stdout, failures):
    """Request and scan Git batch objects without retaining a full blob."""
    total = 0
    largest = []
    for path, oid, mode in entries:
        stdin.write(oid.encode('ascii') + b'\n')
        stdin.flush()
        size = parse_batch_header(stdout.readline(MAX_HEADER_BYTES + 1), oid)
        total += size
        largest.append((size, path))
        if size > MAX_BLOB_BYTES:
            failures.append((path, 'blob exceeds20MiB'))

        matched = [False] * len(COMPILED_SECRET_PATTERNS)
        carry = b''
        remaining = size
        while remaining:
            chunk = read_exact(stdout, min(READ_CHUNK_BYTES, remaining))
            remaining -= len(chunk)
            window = carry + chunk
            for index, pattern in enumerate(COMPILED_SECRET_PATTERNS):
                if not matched[index] and pattern.search(window):
                    failures.append((path, 'credential-shaped content; inspect locally'))
                    matched[index] = True
            carry = window[-SECRET_CARRY_BYTES:]

        # Git --batch frames each exact-size body with one protocol LF byte.
        # This is distinct from the blob's own final byte; binary blobs may
        # legitimately have no content newline.
        if read_exact(stdout, 1) != b'\n':
            raise ValueError('invalid git cat-file batch body terminator')

        parts = Path(path).parts
        if (path.startswith(('data/', 'report/history/', '.venv')) or path.endswith('.distcp')
                or '.ipynb_checkpoints' in parts or '__pycache__' in parts):
            failures.append((path, 'runtime or cache artifact'))
        if mode == '120000':
            failures.append((path, 'symlink needs explicit review'))
    return total, largest


def finish_batch_child(process, command):
    process.stdin.close()
    if process.stdout.read(1):
        raise ValueError('unexpected trailing git cat-file batch output')
    returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def stop_batch_child(process):
    """Clean up only the child process created for cat-file."""
    try:
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            process.wait()
    finally:
        for stream in (process.stdin, process.stdout):
            try:
                stream.close()
            except OSError:
                pass


def parse_index(raw):
    entries = []
    for row in raw.split(b'\0'):
        if row:
            metadata, path = row.split(b'\t', 1)
            mode, oid, stage = metadata.split()
            if stage != b'0':
                raise ValueError('unmerged index')
            entries.append((path.decode(), oid.decode(), mode.decode()))
    return entries


def main():
    raw = subprocess.check_output(['git', 'ls-files', '-s', '-z'], cwd=ROOT)
    entries = parse_index(raw)
    command = ['git', 'cat-file', '--batch']
    process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=READ_CHUNK_BYTES)
    failures = []
    try:
        total, largest = scan_batch_stream(entries, process.stdin, process.stdout, failures)
        finish_batch_child(process, command)
    except BaseException:
        stop_batch_child(process)
        raise
    else:
        # Pipes are closed after the child has exited successfully.
        stop_batch_child(process)

    maintained = ['README.md', 'report/TECHNICAL_REPORT.md', 'report/metrics/README.md',
        'docs/engineering/PLAYBOOK.md', 'docs/engineering/INCIDENTS.md',
        'docs/engineering/REPOSITORY_MAINTENANCE.md']
    for name in maintained:
        path = ROOT/name
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text()):
            if target.startswith(('https:', 'http:', '#', 'mailto:')):
                continue
            value = target.split('#', 1)[0]
            if not (path.parent/value).exists():
                failures.append((name, 'broken link: '+target))
    whitespace = subprocess.run(['git', 'diff', '--cached', '--check'], cwd=ROOT,
                                capture_output=True, text=True)
    if whitespace.returncode:
        # Never print full added lines, which could contain sensitive content.
        notices = [line for line in whitespace.stdout.splitlines()
                   if re.match(r'^.+:[0-9]+: .+\.$', line)]
        failures.extend((notice, 'whitespace check') for notice in notices[:20])
        if not notices:
            failures.append(('git', 'diff --check failed'))
    result = {'status': 'FAIL' if failures else 'PASS_STAGED_SIZE_SECRET_BOUNDARY_AND_CURRENT_LINK_CHECKS',
        'files': len(entries), 'total_bytes': total,
        'largest': sorted(largest, reverse=True)[:5], 'failures': failures,
        'scope': 'Pattern-based secret check is not a complete security audit; core training code qualifications are bound separately.'}
    print(json.dumps(result, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

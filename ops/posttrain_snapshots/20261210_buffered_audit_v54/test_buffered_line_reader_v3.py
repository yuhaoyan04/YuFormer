"""Synthetic syscall-budget fixtures for the buffered JSONL reader."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

import v5_selected_scope_audit as audit


class CountingRaw(io.RawIOBase):
    def __init__(self, raw):
        super().__init__()
        self.raw = raw
        self.readinto_calls = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        self.readinto_calls += 1
        block = self.raw.read(len(buffer))
        buffer[:len(block)] = block
        return len(block)

    def fileno(self):
        return self.raw.fileno()

    def close(self):
        if not self.closed:
            try:
                self.raw.close()
            finally:
                super().close()


class BufferedLineReaderTests(unittest.TestCase):
    def test_four_mib_jsonl_uses_bounded_bulk_reads_and_preserves_offsets(self):
        row_count = 4096
        raw_line = (b'{"payload":"' + b'x' * 1024 + b'"}\n')
        raw_data = raw_line * row_count
        self.assertGreaterEqual(len(raw_data), 4 << 20)
        with tempfile.TemporaryDirectory(dir="/opt/yuformer-build") as td:
            path = Path(td) / "synthetic.jsonl"
            path.write_bytes(raw_data)
            original_open = audit._open_stable
            counted = []

            def counted_open(candidate):
                raw, before = original_open(candidate)
                wrapper = CountingRaw(raw)
                counted.append(wrapper)
                return wrapper, before

            entry = {"bytes": len(raw_data), "rows": row_count,
                     "sha256": hashlib.sha256(raw_data).hexdigest()}
            counters = {"source_bytes": 0, "source_rows": 0}
            rows = 0
            last_offset = -1
            last_length = 0
            with mock.patch.object(audit, "_open_stable", side_effect=counted_open):
                for offset, raw, row in audit._iter_file(
                        path, entry, counters=counters, artifact_kind="source"):
                    rows += 1
                    last_offset, last_length = offset, len(raw)
                    self.assertEqual(len(row["payload"]), 1024)
            self.assertEqual(rows, row_count)
            self.assertEqual(counters["source_bytes"], len(raw_data))
            self.assertEqual(counters["source_rows"], row_count)
            self.assertEqual(last_offset + last_length, len(raw_data))
            self.assertEqual(len(counted), 1)
            self.assertLess(counted[0].readinto_calls, 256)
            self.assertTrue(counted[0].closed)

    def test_buffer_wrapper_failure_closes_the_unbuffered_fd(self):
        with tempfile.TemporaryDirectory(dir="/opt/yuformer-build") as td:
            path = Path(td) / "synthetic.jsonl"
            raw_data = b'{"payload":"fixture"}\n'
            path.write_bytes(raw_data)
            original_open = audit._open_stable
            opened = []

            def counted_open(candidate):
                raw, before = original_open(candidate)
                wrapper = CountingRaw(raw)
                opened.append(wrapper)
                return wrapper, before

            def fail_wrapper(*_args, **_kwargs):
                raise OSError(5, "NO_PATH_OR_CONTENT")

            counters = {"source_bytes": 0, "source_rows": 0}
            entry = {"bytes": len(raw_data), "rows": 1,
                     "sha256": hashlib.sha256(raw_data).hexdigest()}
            fake_io = SimpleNamespace(BufferedReader=fail_wrapper)
            with mock.patch.object(audit, "_open_stable", side_effect=counted_open), \
                 mock.patch.object(audit, "io", fake_io):
                with self.assertRaises(OSError):
                    list(audit._iter_file(path, entry, counters=counters,
                                          artifact_kind="source"))
            self.assertEqual(len(opened), 1)
            self.assertTrue(opened[0].closed)


if __name__ == "__main__":
    unittest.main()

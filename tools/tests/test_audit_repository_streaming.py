"""Synthetic cat-file protocol tests; standard library only; not run here."""
import subprocess
import unittest

import audit_repository as audit


class FakeStdin:
    def __init__(self):
        self.writes = []
        self.flushes = 0
        self.closed = False

    def write(self, value):
        self.writes.append(value)
        return len(value)

    def flush(self):
        self.flushes += 1

    def close(self):
        self.closed = True


class FakeStdout:
    """Generate virtual bodies on demand, so oversized tests allocate no blob."""
    def __init__(self, frames=(), trailing=b""):
        self.frames = list(frames)
        self.trailing = trailing
        self.index = 0
        self.header_read = False
        self.body_read = 0
        self.extra_body_read = 0
        self.separator_read = False
        self.max_read_request = 0

    def readline(self, limit=-1):
        if self.index >= len(self.frames):
            return b""
        if self.header_read:
            return b""
        self.header_read = True
        header = self.frames[self.index]["header"]
        return header if limit < 0 else header[:limit]

    def read(self, count=-1):
        self.max_read_request = max(self.max_read_request, count)
        if self.index >= len(self.frames):
            if self.trailing:
                value, self.trailing = self.trailing[:count], self.trailing[count:]
                return value
            return b""
        frame = self.frames[self.index]
        if not self.header_read:
            raise AssertionError("body read before header")
        remaining = frame["declared_size"] - self.body_read
        if remaining:
            payload = frame.get("payload")
            if payload is None:
                take = min(count, remaining)
                value = b"x" * take
            else:
                available = len(payload) - self.body_read
                take = min(count, remaining, max(0, available))
                if not take:
                    return b""
                value = payload[self.body_read:self.body_read + take]
            self.body_read += len(value)
            return value
        if not self.separator_read:
            payload = frame.get("payload")
            if payload is not None and len(payload) > frame["declared_size"] + self.extra_body_read:
                start = frame["declared_size"] + self.extra_body_read
                value = payload[start:start + count]
                self.extra_body_read += len(value)
                return value
            self.separator_read = True
            value = frame.get("separator", b"\n")
            self.index += 1
            self.header_read = False
            self.body_read = 0
            self.extra_body_read = 0
            self.separator_read = False
            return value
        return b""


class FakeProcess:
    def __init__(self, returncode):
        self.stdin = FakeStdin()
        self.stdout = FakeStdout()
        self.returncode = returncode
        self.killed = False

    def wait(self):
        return self.returncode

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True


def frame(oid, payload=b"", *, declared_size=None, header=None, separator=b"\n"):
    size = len(payload) if declared_size is None else declared_size
    return {
        "header": header if header is not None else f"{oid} blob {size}\n".encode(),
        "declared_size": size,
        "payload": payload,
        "separator": separator,
    }


class StreamingAuditTests(unittest.TestCase):
    def test_multiple_objects_and_secret_across_chunk_boundary(self):
        oid1, oid2 = "1" * 40, "2" * 40
        secret = b"ghp_" + b"a" * 36
        second = b"x" * (audit.READ_CHUNK_BYTES - 6) + secret + b"tail"
        stdout = FakeStdout([frame(oid1, b"plain\n"), frame(oid2, second)])
        stdin = FakeStdin()
        failures = []

        total, largest = audit.scan_batch_stream(
            [("a.txt", oid1, "100644"), ("b.txt", oid2, "100644")],
            stdin, stdout, failures,
        )

        self.assertEqual(total, len(b"plain\n") + len(second))
        self.assertEqual(sorted(largest, reverse=True)[0], (len(second), "b.txt"))
        self.assertEqual(stdin.writes, [oid1.encode() + b"\n", oid2.encode() + b"\n"])
        self.assertEqual(stdin.flushes, 2)
        self.assertEqual(failures, [("b.txt", "credential-shaped content; inspect locally")])
        self.assertLessEqual(stdout.max_read_request, audit.READ_CHUNK_BYTES)

    def test_over_20_mib_is_rejected_while_draining_bounded_chunks(self):
        oid = "3" * 40
        size = audit.MAX_BLOB_BYTES + 1
        stdout = FakeStdout([frame(oid, payload=None, declared_size=size)])
        failures = []

        total, _ = audit.scan_batch_stream([("large.bin", oid, "100644")], FakeStdin(), stdout, failures)

        self.assertEqual(total, size)
        self.assertEqual(failures, [("large.bin", "blob exceeds20MiB")])
        self.assertLessEqual(stdout.max_read_request, audit.READ_CHUNK_BYTES)

    def test_truncated_header_is_rejected(self):
        oid = "4" * 40
        stdout = FakeStdout([frame(oid, header=f"{oid} blob 2".encode())])
        with self.assertRaisesRegex(ValueError, "batch header"):
            audit.scan_batch_stream([("a", oid, "100644")], FakeStdin(), stdout, [])

    def test_noncanonical_or_invalid_size_header_is_rejected(self):
        oid = "a" * 40
        for size_text in (b"-1", b"01", b"1x"):
            with self.subTest(size_text=size_text):
                stdout = FakeStdout([frame(oid, header=oid.encode() + b" blob " + size_text + b"\n")])
                with self.assertRaisesRegex(ValueError, "object size"):
                    audit.scan_batch_stream([("a", oid, "100644")], FakeStdin(), stdout, [])

    def test_truncated_body_is_rejected(self):
        oid = "5" * 40
        stdout = FakeStdout([frame(oid, b"ab", declared_size=4)])
        with self.assertRaisesRegex(ValueError, "truncated"):
            audit.scan_batch_stream([("a", oid, "100644")], FakeStdin(), stdout, [])

    def test_body_longer_than_declared_size_is_rejected_by_terminator(self):
        oid = "b" * 40
        stdout = FakeStdout([frame(oid, b"extra", declared_size=2)])
        with self.assertRaisesRegex(ValueError, "body terminator"):
            audit.scan_batch_stream([("a", oid, "100644")], FakeStdin(), stdout, [])

    def test_wrong_body_protocol_newline_is_rejected(self):
        oid = "6" * 40
        stdout = FakeStdout([frame(oid, b"x", separator=b"!")])
        with self.assertRaisesRegex(ValueError, "body terminator"):
            audit.scan_batch_stream([("a", oid, "100644")], FakeStdin(), stdout, [])

    def test_non_blob_response_is_rejected(self):
        oid = "7" * 40
        stdout = FakeStdout([frame(oid, header=f"{oid} tree 0\n".encode())])
        with self.assertRaisesRegex(ValueError, "not a blob"):
            audit.scan_batch_stream([("a", oid, "100644")], FakeStdin(), stdout, [])

    def test_wrong_object_id_is_rejected(self):
        oid = "8" * 40
        stdout = FakeStdout([frame("9" * 40, header=f"{'9' * 40} blob 0\n".encode())])
        with self.assertRaisesRegex(ValueError, "object ID mismatch"):
            audit.scan_batch_stream([("a", oid, "100644")], FakeStdin(), stdout, [])

    def test_nonzero_child_returncode_remains_failure(self):
        process = FakeProcess(returncode=7)
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            audit.finish_batch_child(process, ["git", "cat-file", "--batch"])
        self.assertEqual(caught.exception.returncode, 7)


if __name__ == "__main__":
    unittest.main()

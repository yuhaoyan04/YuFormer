"""Unrun bounded IPC regression: a non-reading child cannot stall a sender."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time

import pytest

ROOT = Path(os.environ.get("YUFORMER_REPO_ROOT",
    Path(__file__).resolve().parents[2])).resolve()
sys.path[:0] = [str(ROOT / "rl/src"), str(ROOT / "model/src")]

from yuformer_rl.schema4_sampler_pool import (
    PipeEndpointStateError, PipeShadowDCPInstallCoordinator, Schema4SamplerPool,
    Schema4SamplerPoolConfig,
    _recv_pipe_bytes_until, _send_pipe_bytes_until,
)
import yuformer_rl.schema4_sampler_pool as pipe_transport


def _delayed_reader(connection, ready, release):
    ready.set()
    if not release.wait(30):
        raise TimeoutError("test supervisor did not release the delayed reader")
    try:
        connection.recv_bytes(4 << 20)
    except (EOFError, OSError):
        return
    raise AssertionError("sender unexpectedly completed while the reader was held")


def _bounded_sender(connection, result_connection, sender_ready):
    sender_ready.set()
    before = sorted((thread.ident, thread.name) for thread in threading.enumerate())
    started = time.monotonic()
    try:
        _send_pipe_bytes_until(connection, b"x" * (4 << 20),
            deadline=started + 0.15)
    except TimeoutError:
        status = "deadline_refused"
    else:
        status = "unexpected_send_success"
    after = sorted((thread.ident, thread.name) for thread in threading.enumerate())
    result_connection.send_bytes(json.dumps({
        "status": status,
        "elapsed_seconds": time.monotonic() - started,
        "sender_threads_before": before,
        "sender_threads_after": after,
        "connection_closed": connection.closed,
    }, sort_keys=True, separators=(",", ":")).encode())
    result_connection.close()


def _write_exact(fd, data):
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        offset += os.write(fd, view[offset:])


def _partial_frame_writer(connection, mode, ready, release, result_connection):
    payload = b"bounded framed payload"
    pieces = [struct.pack("!i", len(payload))]
    if mode == "partial_payload":
        pieces.append(payload[:3])
    for piece in pieces:
        _write_exact(connection.fileno(), piece)
    ready.set()
    if not release.wait(30):
        raise TimeoutError("test supervisor did not release partial-frame writer")
    try:
        _write_exact(connection.fileno(), payload[3:] if mode == "partial_payload" else payload)
    except (BrokenPipeError, ConnectionResetError, OSError):
        outcome = "peer_closed_partial_frame"
    else:
        outcome = "writer_completed_after_receiver_deadline"
    result_connection.send_bytes(outcome.encode())
    result_connection.close()
    connection.close()


def _bounded_receiver(connection, result_connection, deadline_seconds, ready):
    fd_count_before = len(os.listdir("/proc/self/fd"))
    threads_before = sorted((thread.ident, thread.name) for thread in threading.enumerate())
    blocking_before = os.get_blocking(connection.fileno())
    ready.set()
    started = time.monotonic()
    try:
        _recv_pipe_bytes_until(connection, max_bytes=1024,
            deadline=started + deadline_seconds)
    except BaseException as exc:
        status = type(exc).__name__
    else:
        status = "unexpected_frame_success"
    elapsed = time.monotonic() - started
    fd_count_after = len(os.listdir("/proc/self/fd"))
    threads_after = sorted((thread.ident, thread.name) for thread in threading.enumerate())
    result_connection.send_bytes(json.dumps({
        "status": status, "elapsed_seconds": elapsed,
        "connection_closed": connection.closed,
        "fd_count_before": fd_count_before, "fd_count_after": fd_count_after,
        "threads_before": threads_before, "threads_after": threads_after,
        "blocking_before": blocking_before,
    }, sort_keys=True, separators=(",", ":")).encode())
    result_connection.close()


@pytest.mark.parametrize("mode", ["header_only", "partial_payload"])
def test_spawned_partial_frame_receive_is_deadline_bounded_and_terminal(mode):
    context = mp.get_context("spawn")
    receiver, writer = context.Pipe(duplex=True)
    result_reader, receiver_result = context.Pipe(duplex=False)
    writer_result_reader, writer_result = context.Pipe(duplex=False)
    ready, release = context.Event(), context.Event()
    receiver_ready = context.Event()
    writer_process = context.Process(target=_partial_frame_writer,
        args=(writer, mode, ready, release, writer_result), name=f"partial-frame-{mode}")
    receiver_process = None
    try:
        writer_process.start()
        writer.close()
        writer_result.close()
        assert ready.wait(15)
        receiver_process = context.Process(target=_bounded_receiver,
            args=(receiver, receiver_result, 0.2, receiver_ready), name=f"bounded-receiver-{mode}")
        receiver_process.start()
        receiver.close()
        receiver_result.close()
        assert receiver_ready.wait(15)
        receiver_process.join(3)
        if receiver_process.is_alive():
            receiver_process.terminate()
            receiver_process.join(2)
            raise AssertionError("partial-frame receive exceeded its wall deadline")
        assert receiver_process.exitcode == 0
        assert result_reader.poll(1)
        result = json.loads(result_reader.recv_bytes(4096))
        assert result["status"] == "TimeoutError"
        assert result["elapsed_seconds"] < 1.0
        assert result["connection_closed"] is True
        assert result["fd_count_after"] == result["fd_count_before"] - 1
        assert result["threads_after"] == result["threads_before"]

        release.set()
        writer_process.join(2)
        if writer_process.is_alive():
            writer_process.terminate()
            writer_process.join(2)
            raise AssertionError("partial-frame peer remained after receiver closed the endpoint")
        assert writer_process.exitcode == 0
        assert writer_result_reader.poll(1)
        assert writer_result_reader.recv_bytes(128) == b"peer_closed_partial_frame"
    finally:
        release.set()
        for connection in (receiver, writer, result_reader, receiver_result,
                           writer_result_reader, writer_result):
            try:
                connection.close()
            except OSError:
                pass
        for process in (receiver_process, writer_process):
            if process is not None and process.is_alive():
                process.terminate()
                process.join(2)


def _two_frame_writer(connection, ready):
    connection.send_bytes(b"first bounded frame")
    connection.send_bytes(b"second bounded frame")
    ready.set()
    connection.close()


def test_receive_complete_multiple_frames_preserves_blocking_mode_and_descriptors():
    context = mp.get_context("spawn")
    receiver, writer = context.Pipe(duplex=True)
    ready = context.Event()
    process = context.Process(target=_two_frame_writer, args=(writer, ready),
        name="complete-two-frame-writer")
    try:
        process.start()
        writer.close()
        assert ready.wait(15)
        blocking_before = os.get_blocking(receiver.fileno())
        fd_count_before = len(os.listdir("/proc/self/fd"))
        deadline = time.monotonic() + 0.25
        assert _recv_pipe_bytes_until(receiver, max_bytes=1024, deadline=deadline) == b"first bounded frame"
        assert os.get_blocking(receiver.fileno()) is blocking_before
        assert _recv_pipe_bytes_until(receiver, max_bytes=1024, deadline=deadline) == b"second bounded frame"
        assert os.get_blocking(receiver.fileno()) is blocking_before
        assert len(os.listdir("/proc/self/fd")) == fd_count_before
        process.join(2)
        assert not process.is_alive() and process.exitcode == 0
    finally:
        receiver.close()
        writer.close()
        if process.is_alive():
            process.terminate()
            process.join(2)


def test_send_and_receive_restore_original_nonblocking_flags():
    sender, receiver = mp.Pipe(duplex=True)
    try:
        os.set_blocking(sender.fileno(), False)
        os.set_blocking(receiver.fileno(), False)
        send_mode = os.get_blocking(sender.fileno())
        receive_mode = os.get_blocking(receiver.fileno())
        deadline = time.monotonic() + 1.0
        _send_pipe_bytes_until(sender, b"small nonblocking-origin frame", deadline=deadline)
        assert os.get_blocking(sender.fileno()) is send_mode
        assert _recv_pipe_bytes_until(receiver, max_bytes=1024, deadline=deadline) == b"small nonblocking-origin frame"
        assert os.get_blocking(receiver.fileno()) is receive_mode
    finally:
        sender.close()
        receiver.close()


class _AliveProcess:
    def is_alive(self):
        return True


class _BindingJournal:
    def worker_binding(self, worker_id):
        assert worker_id == "worker-0"
        return {"incarnation": "a" * 64}


def _delayed_status_peer(connection, ready, release, result_connection):
    ready.set()  # process imports completed; request is sent only after readiness
    connection.recv_bytes(4096)  # consume the complete request frame
    if not release.wait(4):
        raise TimeoutError("test supervisor did not release delayed STATUS peer")
    try:
        connection.send_bytes(b"late status ACK")
    except (BrokenPipeError, ConnectionResetError, OSError):
        result = "owner_closed_timed_out_endpoint"
    else:
        result = "late_frame_written"
    result_connection.send_bytes(result.encode())
    result_connection.close()
    connection.close()


def test_status_timeout_terminalizes_pool_before_late_frame_can_be_reused(tmp_path):
    context = mp.get_context("spawn")
    owner_connection, child_connection = context.Pipe(duplex=True)
    result_reader, child_result = context.Pipe(duplex=False)
    ready, release = context.Event(), context.Event()
    child = context.Process(target=_delayed_status_peer,
        args=(child_connection, ready, release, child_result), name="delayed-shadow-status-peer")
    config = Schema4SamplerPoolConfig.__new__(Schema4SamplerPoolConfig)
    # This focused test needs only the immutable profile discriminator and a
    # concrete worker roster; full config validation is covered elsewhere.
    object.__setattr__(config, "install_mode", "shadow_cpu_v2")
    object.__setattr__(config, "worker_ids", ("worker-0",))
    pool = Schema4SamplerPool.__new__(Schema4SamplerPool)
    pool.config = config
    pool._terminal = False
    pool._processes = {"worker-0": _AliveProcess()}
    coordinator = PipeShadowDCPInstallCoordinator.__new__(PipeShadowDCPInstallCoordinator)
    coordinator.journal = _BindingJournal()
    coordinator.worker_connections = {"worker-0": owner_connection}
    coordinator.config = config
    coordinator.timeout_seconds = 0.2
    coordinator._io_lock = threading.Lock()
    pool._coordinator = coordinator
    child.start()
    child_connection.close()
    child_result.close()
    try:
        assert ready.wait(15)
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            pool.worker_status("worker-0")
        assert time.monotonic() - started < 1.0
        assert owner_connection.closed
        assert pool._terminal is True
        with pytest.raises(RuntimeError, match="live shadow-v2 pool"):
            pool.worker_status("worker-0")
        with pytest.raises(RuntimeError, match="not started or is terminal"):
            pool.install_checkpoint(transaction_id="1" * 64,
                generation_path=str(tmp_path / "generation"), manifest={"generation_id": "2" * 64},
                checkpoint_manifest_sha256="3" * 64)

        release.set()
        child.join(2)
        if child.is_alive():
            child.terminate()
            child.join(2)
            raise AssertionError("delayed STATUS peer remained after endpoint closure")
        assert child.exitcode == 0
        assert result_reader.poll(1)
        assert result_reader.recv_bytes(128) == b"owner_closed_timed_out_endpoint"
    finally:
        release.set()
        for connection in (owner_connection, child_connection, result_reader, child_result):
            try:
                connection.close()
            except OSError:
                pass
        if child.is_alive():
            child.terminate()
            child.join(2)


@pytest.mark.parametrize("direction", ["send", "recv"])
def test_successful_frame_restore_failure_closes_endpoint_and_raises_typed_error(
        direction, monkeypatch):
    sender, receiver = mp.Pipe(duplex=True)

    def fail_restore(sock, was_blocking):
        raise OSError("internal socket mode detail")

    monkeypatch.setattr(pipe_transport, "_restore_pipe_blocking", fail_restore)
    if direction == "send":
        endpoint, peer = sender, receiver
        operation = lambda: _send_pipe_bytes_until(endpoint, b"frame sent before cleanup",
            deadline=time.monotonic() + 1.0)
    else:
        sender.send_bytes(b"frame received before cleanup")
        endpoint, peer = receiver, sender
        operation = lambda: _recv_pipe_bytes_until(endpoint, max_bytes=1024,
            deadline=time.monotonic() + 1.0)
    fd_count_before = len(os.listdir("/proc/self/fd"))
    try:
        with pytest.raises(PipeEndpointStateError) as caught:
            operation()
        assert str(caught.value) == (
            "Pipe endpoint cleanup failed during restore_blocking; endpoint was closed")
        assert isinstance(caught.value.__cause__, OSError)
        assert "internal socket mode detail" not in str(caught.value)
        assert endpoint.closed
        assert len(os.listdir("/proc/self/fd")) == fd_count_before - 1
        if direction == "send":
            assert peer.recv_bytes(1024) == b"frame sent before cleanup"
    finally:
        sender.close()
        receiver.close()


def test_restore_failure_does_not_mask_partial_receive_timeout(monkeypatch):
    receiver, writer = mp.Pipe(duplex=True)

    def fail_restore(sock, was_blocking):
        raise OSError("private cleanup detail")

    monkeypatch.setattr(pipe_transport, "_restore_pipe_blocking", fail_restore)
    fd_count_before = len(os.listdir("/proc/self/fd"))
    try:
        with pytest.raises(TimeoutError) as caught:
            _recv_pipe_bytes_until(receiver, max_bytes=1024,
                deadline=time.monotonic() + 0.05)
        assert receiver.closed
        assert isinstance(caught.value.__cause__, TimeoutError)
        assert any("restore_blocking (OSError)" in note
            for note in getattr(caught.value, "__notes__", ()))
        assert "private cleanup detail" not in str(caught.value)
        assert len(os.listdir("/proc/self/fd")) == fd_count_before - 1
    finally:
        receiver.close()
        writer.close()


def test_spawned_nonreading_peer_hits_deadline_without_sender_thread():
    context = mp.get_context("spawn")
    sender, reader = context.Pipe(duplex=True)
    result_reader, result_writer = context.Pipe(duplex=False)
    ready, release = context.Event(), context.Event()
    reader_process = context.Process(target=_delayed_reader,
        args=(reader, ready, release), name="delayed-shadow-pipe-reader")
    sender_process = None
    try:
        reader_process.start()
        reader.close()
        assert ready.wait(30)
        probe = socket.socket(fileno=os.dup(sender.fileno()))
        try:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        finally:
            probe.close()
        sender_ready = context.Event()
        sender_process = context.Process(target=_bounded_sender,
            args=(sender, result_writer, sender_ready), name="bounded-shadow-pipe-sender")
        sender_process.start()
        sender.close()
        result_writer.close()
        assert sender_ready.wait(30)
        sender_process.join(3)
        if sender_process.is_alive():
            sender_process.terminate()
            sender_process.join(2)
            raise AssertionError("bounded sender did not return by its wall deadline")
        assert sender_process.exitcode == 0
        assert result_reader.poll(1)
        result = json.loads(result_reader.recv_bytes(4096))
        assert result["status"] == "deadline_refused"
        assert result["elapsed_seconds"] < 1.0
        assert result["connection_closed"] is True
        assert result["sender_threads_before"] == result["sender_threads_after"]
        release.set()
        reader_process.join(2)
        assert not reader_process.is_alive()
        assert reader_process.exitcode == 0
    finally:
        release.set()
        for connection in (sender, reader, result_reader, result_writer):
            try:
                connection.close()
            except OSError:
                pass
        if sender_process is not None and sender_process.is_alive():
            sender_process.terminate()
            sender_process.join(2)
        reader_process.join(2)
        if reader_process.is_alive():
            reader_process.terminate()
            reader_process.join(2)

"""Real tiny schema-v4 spawned-pool shutdown and owner recovery regressions.

Run this file by explicit path after copying it and
schema4_shutdown_test_factories.py into the isolated `rl/tests` overlay. It
imports the existing fixture module rather than inheriting its test class or
re-collecting its tests. No production worker/journal/model is replaced.
"""

from __future__ import annotations

import hashlib
import os
import select
import tempfile
from pathlib import Path
import sys
import threading
import time

import pytest
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(ROOT / "rl/tests"),
    str(ROOT / "rl/src"),
    str(ROOT / "model/src"),
    str(ROOT / "rl/backends/torchtitan"),
    str(ROOT / "pretrain/backends/torchtitan"),
    str(ROOT / "sft/src"),
]

import schema4_shutdown_test_factories as shutdown_factories
import test_schema4_cached_sampler_grpo_dcp as base


def _bind_barrier_reward(monkeypatch):
    """Route the existing typed fixture through the new source-pinned callback."""
    real_pin = base.WorkerFactoryPin
    helper_sha = hashlib.sha256(Path(shutdown_factories.__file__).read_bytes()).hexdigest()

    def pin_factory(**kwargs):
        if kwargs.get("selector") == "schema4_sampler_test_factories:reward_function":
            kwargs = dict(kwargs)
            kwargs["selector"] = (
                "schema4_shutdown_test_factories:barrier_reward_function"
            )
            kwargs["module_file_sha256"] = helper_sha
        return real_pin(**kwargs)

    monkeypatch.setattr(base, "WorkerFactoryPin", pin_factory)
    monkeypatch.setattr(
        base.sampler_factories, "reward_function",
        shutdown_factories.barrier_reward_function,
    )


def _make_fifos(tmp_path, name):
    short_root = Path(tempfile.mkdtemp(prefix="s4-", dir=tmp_path.parent))
    stem = short_root / name
    entered = Path(str(stem) + ".entered")
    release = Path(str(stem) + ".release")
    os.mkfifo(entered, 0o600)
    os.mkfifo(release, 0o600)
    prompt_id = f"tiny-prompt-shutdown|{stem}"
    assert len(prompt_id.encode("utf-8")) <= 256
    return entered, release, prompt_id


def _wait_entered_fifo(path):
    # A local dummy writer suppresses EOF until the actual reward writes E.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    keepalive = os.open(path, os.O_WRONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        ready, _, _ = select.select([fd], [], [], 20.0)
        assert ready, "real reward did not reach ENTERED before deadline"
        assert os.read(fd, 1) == b"E"
    finally:
        os.close(keepalive)
        os.close(fd)


def _release_fifo(path):
    # Retry the actual endpoint condition, bounded independently of worker health.
    deadline = time.monotonic() + 10.0
    while True:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            break
        except OSError as exc:
            import errno
            if exc.errno != errno.ENXIO or time.monotonic() >= deadline:
                raise
            threading.Event().wait(min(0.005, max(0.0, deadline - time.monotonic())))
    try:
        assert os.write(fd, b"R") == 1
    finally:
        os.close(fd)


def _release_fifo_if_reader_exists(path):
    if path is None:
        return
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return
    try:
        os.write(fd, b"R")
    except OSError:
        pass
    finally:
        os.close(fd)


def _proc_start_ticks(pid):
    """Read identity for this test's captured child PID only (Linux fixture)."""
    raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
    fields_after_comm = raw[raw.rfind(")") + 1:].split()
    # /proc stat field 22 (starttime), with field 3 at index 0 in this tail.
    return int(fields_after_comm[19])


def _assert_owned_pid_exited(pid, start_ticks):
    try:
        current = _proc_start_ticks(pid)
    except FileNotFoundError:
        return
    assert current != start_ticks, "the captured child PID still names the same process"


def _queue_task(journal, *, update_index, prompt_id, replacement=False):
    candidate = base._candidate_provider(
        window_id=f"shutdown-window-{update_index}",
        update_index=update_index,
        journal_epoch=journal.meta("epoch"),
        policy_head_sha256=journal.meta("policy_head_sha256"),
        replacement_ordinal=0,
        accepted_groups=0,
        remaining_groups=1,
        remaining_seconds=60.0,
        replacement_required=replacement,
    )
    task_id = base.digest({"candidate": candidate["task_id"],
        "journal_epoch": journal.meta("epoch"),
        "policy_head": journal.meta("policy_head_sha256")})
    assert journal.enqueue(
        task_id,
        prompt_id=prompt_id,
        prompt_token_sha256=candidate["prompt_token_sha256"],
        seed=candidate["seed"],
        max_new_tokens=candidate["max_new_tokens"],
        group_size=candidate["group_size"],
        source_cursor_sha256=candidate["source_cursor_sha256"],
    )
    return task_id


def _task_row(journal, task_id):
    row = journal.db.execute(
        "SELECT state,attempts,payload,payload_sha,completion_attempt,"
        "completion_incarnation,reason FROM tasks WHERE id=?", (task_id,)
    ).fetchone()
    assert row is not None
    return row


def _start_gloo(tmp_path):
    assert not torch.cuda.is_available(), "this fixture is CPU-only"
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(
        backend="gloo", init_method=f"file://{init_file}", rank=0, world_size=1
    )


def _close_on_thread(pool):
    outcome = []

    def close():
        try:
            pool.close()
            outcome.append(None)
        except BaseException as exc:
            outcome.append(exc)

    thread = threading.Thread(target=close, name="owned-schema4-pool-close")
    thread.start()
    return thread, outcome


def _finish(base, manager, loader, active):
    base._finish(manager, loader, active)


def _cleanup_shutdown_fixture(active, *, release, close_thread,
                              release_if_reader, preexisting_process_group):
    """Release owned resources before destroying this test's real Gloo group."""
    primary = sys.exc_info()[1]
    errors = []
    if release_if_reader:
        try:
            _release_fifo_if_reader_exists(release)
        except BaseException as error:
            errors.append(error)
    if close_thread is not None:
        try:
            close_thread.join(20.0)
        except BaseException as error:
            errors.append(error)
    try:
        base._cleanup_active_contexts_preserving_primary(active)
    except BaseException as error:
        errors.append(error)
    # Even failed initialization may have created a default process group.
    # Never destroy a process group inherited from an unrelated test.
    if not preexisting_process_group and dist.is_initialized():
        try:
            dist.destroy_process_group()
        except BaseException as error:
            errors.append(error)
    if primary is not None:
        for error in errors:
            if error is not primary:
                primary.add_note("shutdown fixture cleanup: " + type(error).__name__)
    elif errors:
        first = errors[0]
        for error in errors[1:]:
            first.add_note("additional shutdown fixture cleanup: " + type(error).__name__)
        raise first


def test_stop_during_reward_drains_one_real_group_and_claims_no_next_task(tmp_path, monkeypatch):
    active = []
    release = None
    close_thread = None
    preexisting_process_group = dist.is_initialized()
    try:
        _bind_barrier_reward(monkeypatch)
        _start_gloo(tmp_path)
        entered, release, prompt_id = _make_fifos(tmp_path, "graceful")
        run_root = tmp_path / "graceful-run"
        run_root.mkdir()
        trainer, actor, _optim, _sched, loader, manager = base._make_context(
            run_root, run_intent="new_run"
        )
        active.append((manager, loader))
        pool = loader.sampler_pool
        assert pool is not None and not pool._processes
        assert manager.load() is True  # actual DCP install and worker ACK
        worker_id = base.WORKER
        process = pool._processes[worker_id]
        owned_pid = process.pid
        owned_start = _proc_start_ticks(owned_pid)

        first = _queue_task(loader.journal, update_index=0, prompt_id=prompt_id)
        second = _queue_task(loader.journal, update_index=1, prompt_id=prompt_id)
        _wait_entered_fifo(entered)  # real sampler has reached the first reward
        row = _task_row(loader.journal, first)
        assert row[0] == "LEASED" and row[2] is None and row[3] is None

        stop_event = pool._events[worker_id]
        close_thread, outcome = _close_on_thread(pool)
        assert stop_event.wait(5.0), "pool.close did not set the worker stop event"
        _release_fifo(release)
        close_thread.join(20.0)
        assert not close_thread.is_alive(), "graceful close exceeded the test deadline"
        assert outcome == [None]
        assert pool.failed_exitcodes == {}
        assert pool._processes == {} and pool._connections == {} and pool._events == {}
        _assert_owned_pid_exited(owned_pid, owned_start)

        completed = _task_row(loader.journal, first)
        untouched = _task_row(loader.journal, second)
        assert completed[0] == "READY" and completed[3]
        assert completed[4] == 1
        assert untouched[0] == "QUEUED" and untouched[1] == 0
        assert untouched[2] is None and untouched[3] is None
    finally:
        _cleanup_shutdown_fixture(active, release=release, close_thread=close_thread,
            release_if_reader=True, preexisting_process_group=preexisting_process_group)


def test_deadline_kill_fences_old_epoch_and_same_run_recomputes_safely(
        tmp_path, monkeypatch):
    active = []
    release = None
    close_thread = None
    resumed_entered = False
    preexisting_process_group = dist.is_initialized()
    try:
        _bind_barrier_reward(monkeypatch)
        _start_gloo(tmp_path)
        entered, release, prompt_id = _make_fifos(tmp_path, "forced")
        run_root = tmp_path / "forced-run"
        run_root.mkdir()
        trainer, actor, _optim, _sched, loader, manager = base._make_context(
            run_root, run_intent="new_run"
        )
        active.append((manager, loader))
        pool = loader.sampler_pool
        assert pool is not None and not pool._processes
        assert manager.load() is True  # actual DCP install and worker ACK
        worker_id = base.WORKER
        process = pool._processes[worker_id]
        owned_pid = process.pid
        owned_start = _proc_start_ticks(owned_pid)
        old_binding = loader.journal.worker_binding(worker_id)
        old_epoch = loader.journal.meta("epoch")

        task_id = _queue_task(loader.journal, update_index=0, prompt_id=prompt_id)
        _wait_entered_fifo(entered)
        first_lease = _task_row(loader.journal, task_id)
        assert first_lease[0] == "LEASED" and first_lease[1] == 1
        assert first_lease[2] is None and first_lease[3] is None

        stop_event = pool._events[worker_id]
        close_thread, outcome = _close_on_thread(pool)
        assert stop_event.wait(5.0), "pool.close did not signal its worker"
        # Deliberately withhold the FIFO release. The existing pool deadline,
        # terminate, and kill stages must run unchanged.
        close_thread.join(20.0)
        assert not close_thread.is_alive(), "bounded forced close exceeded its deadline"
        assert len(outcome) == 1 and isinstance(outcome[0], RuntimeError)
        from yuformer_rl.schema4_sampler_pool import SamplerPoolCleanupError
        assert isinstance(outcome[0], SamplerPoolCleanupError)
        assert outcome[0].cleanup_diagnostic['reason_codes'] == ['child_exit_failed']
        assert outcome[0].cleanup_diagnostic['failed_exit_codes'] == sorted(pool.failed_exitcodes.values())
        assert worker_id in pool.failed_exitcodes and pool.failed_exitcodes[worker_id] != 0
        assert pool._processes == {} and pool._connections == {} and pool._events == {}
        _assert_owned_pid_exited(owned_pid, owned_start)

        killed_row = _task_row(loader.journal, task_id)
        assert killed_row[0] == "LEASED" and killed_row[1] == 1
        assert killed_row[2] is None and killed_row[3] is None

        # Retiring the failed context must retain its original strict failure.
        # All handles/journal still close before an independent higher-epoch recovery.
        with pytest.raises(SamplerPoolCleanupError) as retired:
            _finish(base, manager, loader, active)
        assert retired.value is outcome[0]
        assert not any(item[0] is manager and item[1] is loader for item in active)
        assert loader.journal is None and loader._resume_journal is None
        trainer, actor, _optim, _sched, loader, manager = base._make_context(
            run_root, run_intent="same_run_resume"
        )
        active.append((manager, loader))
        pool = loader.sampler_pool
        assert pool is not None and not pool._processes
        assert manager.load() is True
        new_binding = loader.journal.worker_binding(worker_id)
        assert new_binding["incarnation"] != old_binding["incarnation"]
        assert new_binding["sync_epoch"] > old_binding["sync_epoch"]
        assert new_binding["acknowledged_epoch"] == loader.journal.meta("epoch")

        # Coordinator recovery changes journal epoch and fences speculative old
        # tasks. Worker-only replacement and full owner restart are distinct.
        assert loader.journal.meta("epoch") > old_epoch
        fenced = _task_row(loader.journal, task_id)
        assert fenced[0] == "DISCARDED" and fenced[1] == 1
        assert fenced[2] is None and fenced[3] is None
        assert fenced[4] is None and fenced[5] is None
        assert fenced[6] == "JOURNAL_EPOCH_RECOVERY"
        # Old source draw identities remain fenced run-wide across epochs.
        with pytest.raises(ValueError, match="new run-wide seed and source cursor"):
            _queue_task(loader.journal, update_index=0, prompt_id=prompt_id)
        fresh_task = _queue_task(loader.journal, update_index=0, prompt_id=prompt_id,
                                 replacement=True)
        assert fresh_task != task_id
        _wait_entered_fifo(entered)
        retry_lease = _task_row(loader.journal, fresh_task)
        assert retry_lease[0] == "LEASED" and retry_lease[1] == 1
        assert retry_lease[2] is None and retry_lease[3] is None
        _release_fifo(release)
        resumed_entered = True

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            row = _task_row(loader.journal, fresh_task)
            if row[0] in ("READY", "FAILED"):
                break
            threading.Event().wait(min(0.02, max(0.0, deadline - time.monotonic())))
        assert row[0] == "READY" and row[3]
        assert row[1] == 1 and row[4] == 1
        assert row[5] == new_binding["incarnation"]
        old_row = _task_row(loader.journal, task_id)
        assert old_row[0] == "DISCARDED" and old_row[3] is None and old_row[4] is None
    finally:
        _cleanup_shutdown_fixture(active, release=release, close_thread=close_thread,
            release_if_reader=not resumed_entered,
            preexisting_process_group=preexisting_process_group)


def test_long_base_single_stem_matches_real_reward_fifo_paths(tmp_path):
    # Reproduce the real ~100-byte parent case without shortening basetemp.
    extra = max(1, 105 - len(str(tmp_path).encode("utf-8")) - 1)
    long_parent = tmp_path / ("b" * extra)
    long_parent.mkdir()
    case = long_parent / "case"
    case.mkdir()
    entered, release, prompt_id = _make_fifos(case, "barrier")
    assert len(str(long_parent).encode("utf-8")) >= 100
    assert len(prompt_id.encode("utf-8")) <= 256
    prefix, stem = prompt_id.split("|", 1)
    assert prefix == "tiny-prompt-shutdown" and "|" not in stem
    assert entered == Path(stem + ".entered")
    assert release == Path(stem + ".release")
    # Real FIFOs and real callback. RDWR anchors avoid a background thread or
    # blocking writer handshake. P also makes accidentally swapped FIFO reads
    # fail promptly rather than hang waiting for an empty pipe.
    entered_fd = release_fd = None
    try:
        entered_fd = os.open(entered, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)
        release_fd = os.open(release, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)
        assert os.write(entered_fd, b"P") == 1
        assert os.write(release_fd, b"R") == 1
        result = shutdown_factories.barrier_reward_function(
            {"task_id": "long-base-path-check", "prompt_id": prompt_id}, (1,), False)
        assert result == 1.0
        assert os.read(entered_fd, 2) == b"PE"
        with pytest.raises(BlockingIOError):
            os.read(release_fd, 1)
    finally:
        if release_fd is not None:
            os.close(release_fd)
        if entered_fd is not None:
            os.close(entered_fd)


@pytest.mark.parametrize("shutdown_case", [
    test_stop_during_reward_drains_one_real_group_and_claims_no_next_task,
    test_deadline_kill_fences_old_epoch_and_same_run_recomputes_safely,
], ids=["graceful-init-failure", "forced-init-failure"])
def test_fifo_failure_after_real_gloo_is_destroyed_and_can_reinitialize(
        tmp_path, monkeypatch, shutdown_case):
    assert not dist.is_initialized()
    expected = RuntimeError("injected FIFO initialization failure")
    reached = []

    def fail_make_fifos(*_args, **_kwargs):
        # The genuine E2E initialized real Gloo; no fake backend or early
        # pre-initialization failure can satisfy this proof.
        assert dist.is_initialized()
        reached.append(True)
        raise expected

    monkeypatch.setattr(sys.modules[__name__], "_make_fifos", fail_make_fifos)
    with pytest.raises(RuntimeError) as caught:
        shutdown_case(tmp_path, monkeypatch)
    assert caught.value is expected
    assert reached == [True]
    assert not dist.is_initialized()
    fresh = tmp_path / "independent-real-gloo-reinit"
    fresh.mkdir()
    try:
        _start_gloo(fresh)
        assert dist.is_initialized()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit("Run with pytest using this file's explicit path")

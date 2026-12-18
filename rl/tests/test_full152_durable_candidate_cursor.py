"""Actual SQLite journal candidate-identity restart regression; source-only draft."""
from __future__ import annotations

import importlib
import multiprocessing
from dataclasses import replace
from unittest.mock import patch
import test_zero_variance_dispatch as fixture_module
from types import SimpleNamespace

import pytest

from test_zero_variance_dispatch import _complete_task, _journal as _small_journal, digest


def _journal(path, **kwargs):
    # Exercise the full callback's actual 8-token requests. A synthetic 39-input
    # identity test needs room for queued requests across both process epochs.
    limits = replace(fixture_module.SMALL_LIMITS, max_response_tokens=8,
        vocab_size=65536, max_live_groups=64, max_live_tokens=1024,
        max_live_payload_bytes=8 << 20, max_total_tasks=128)
    with patch.object(fixture_module, "SMALL_LIMITS", limits):
        return _small_journal(path, **kwargs)


@pytest.fixture(autouse=True)
def preserve_callback_module_state():
    import yuformer_rl_ext.full152_native_callbacks as callbacks
    previous = dict(callbacks.__dict__)
    traces = {name: list(previous[name]) for name in
              ("_INSTALL_EVENTS", "_CANDIDATE_EVENTS", "_GRPO_EVENTS")}
    yield
    callbacks.__dict__.clear()
    callbacks.__dict__.update(previous)
    for name, rows in traces.items():
        previous[name][:] = rows


def _enqueue(store, row):
    return store.enqueue(row["task_id"], prompt_id=row["prompt_id"],
        prompt_token_sha256=row["prompt_token_sha256"], seed=row["seed"],
        max_new_tokens=row["max_new_tokens"], group_size=row["group_size"],
        source_cursor_sha256=row["source_cursor_sha256"])


def _bind(callbacks, journal):
    callbacks._LOCAL_TRAINER = SimpleNamespace(
        dataloader=SimpleNamespace(journal=journal))
    callbacks._RUN_SHA = journal.config["run_sha256"]


def _candidate(callbacks, *, update, window, replacement=False, ordinal=1, epoch=1):
    return callbacks.candidate_provider(
        window_id=window, update_index=update, journal_epoch=epoch,
        policy_head_sha256="a" * 64,
        replacement_required=replacement, replacement_ordinal=ordinal,
        accepted_groups=0, remaining_groups=8, remaining_seconds=10.0)


def _fresh_process_candidate_batch(path, phase, child_pipe):
    """Spawn target: open the same SQLite journal and call the production provider."""
    # The initializer already registered epoch 1; each fresh worker fences it.
    store = _journal(path, worker_sync_epoch=phase + 2)
    try:
        import yuformer_rl_ext.full152_native_callbacks as callbacks
        _bind(callbacks, store)
        window = digest({"synthetic_update": phase})
        epoch = store.meta("epoch")
        rows = []
        if phase == 0:
            rows.extend(_candidate(callbacks, update=0, window=window, epoch=epoch)
                        for _ in range(32))
            rows.append(_candidate(callbacks, update=0, window=window,
                                   replacement=True, ordinal=25, epoch=epoch))
        else:
            rows.extend(_candidate(callbacks, update=1, window=window, epoch=epoch)
                        for _ in range(4))
            retried = _candidate(callbacks, update=1, window=window,
                                 replacement=False, ordinal=1, epoch=epoch)
            rows.append(retried)
            rows.append(_candidate(callbacks, update=1, window=window,
                                   replacement=False, ordinal=1, epoch=epoch))
        # Every reserved identity reaches the real enqueue UNIQUE indexes.
        for row in rows:
            assert _enqueue(store, row)
        child_pipe.send([(row["seed"], row["source_cursor_sha256"], row["task_id"])
                         for row in rows])
    finally:
        store.close()
        child_pipe.close()


def test_seed_and_cursor_reservations_survive_restart_and_retry(tmp_path):
    path = tmp_path / "run"
    store = _journal(path)
    try:
        _complete_task(store, 700, (0.0, 1.0))
        largest_existing = store.db.execute(
            "SELECT max(sampling_seed) FROM dispatch_task_inputs").fetchone()[0]
        import yuformer_rl_ext.full152_native_callbacks as callbacks
        _bind(callbacks, store)
        window0 = digest({"synthetic_update": 0})

        first_phase = [_candidate(callbacks, update=0, window=window0)
                       for _ in range(32)]
        # This is the first colliding case reported for the old arithmetic
        # scheme: update 0, local sequence 32, replacement ordinal 25.
        old_collision_a = 41000 + 500 + 25 + 32 * 17
        target0 = _candidate(callbacks, update=0, window=window0,
                             replacement=True, ordinal=25)
        assert old_collision_a == 42069
        assert target0["seed"] == largest_existing + 33

        for row in first_phase + [target0]:
            assert _enqueue(store, row)
        store.close()

        # Reopen the same SQLite journal as a fresh owner and reload the module,
        # which resets any module globals. The allocator must resume from SQLite.
        store = _journal(path, worker_sync_epoch=2)
        callbacks = importlib.reload(callbacks)
        _bind(callbacks, store)
        window1 = digest({"synthetic_update": 1})
        second_phase = [_candidate(callbacks, update=1, window=window1)
                        for _ in range(4)]
        target1 = _candidate(callbacks, update=1, window=window1,
                             replacement=False, ordinal=1)
        # Old process-local arithmetic collided here with target0.
        old_collision_b = 41000 + 1000 + 1 + 4 * 17
        assert old_collision_b == old_collision_a

        # Same update/request after another abrupt boundary reserves a fresh
        # sequence; unused pre-crash reservations are gaps, never recycled.
        retry = _candidate(callbacks, update=1, window=window1,
                           replacement=False, ordinal=1)
        for row in second_phase + [target1, retry]:
            assert _enqueue(store, row)
        candidates = first_phase + [target0] + second_phase + [target1, retry]
        assert len(candidates) == 39
        assert len({item["seed"] for item in candidates}) == 39
        assert len({item["source_cursor_sha256"] for item in candidates}) == 39
        assert len({item["task_id"] for item in candidates}) == 39
        assert target1["seed"] != target0["seed"]
        assert retry["seed"] != target1["seed"]
        persisted = store.db.execute(
            "SELECT sampling_seed,source_cursor_sha FROM dispatch_task_inputs "
            "WHERE task_id=?", (target0["task_id"],)).fetchone()
        assert tuple(persisted) == (target0["seed"], target0["source_cursor_sha256"])
    finally:
        store.close()


def test_existing_input_seeds_seed_the_durable_cursor_and_regression_fails(tmp_path):
    store = _journal(tmp_path / "legacy-inputs")
    try:
        _complete_task(store, 701, (0.0, 1.0))
        largest = store.db.execute(
            "SELECT max(sampling_seed) FROM dispatch_task_inputs").fetchone()[0]
        assert store.allocate_dispatch_candidate_seed() == largest + 1
        store.setmeta("dispatch_candidate_next_seed", largest)
        with pytest.raises(ValueError, match="cursor regressed"):
            store.allocate_dispatch_candidate_seed()
    finally:
        store.close()


def test_spawned_processes_keep_39_candidate_identities_run_unique(tmp_path):
    """Fresh interpreters exercise allocator persistence, not just module reset."""
    path = tmp_path / "spawned-run"
    initial = _journal(path)
    initial.close()
    context = multiprocessing.get_context("spawn")
    all_rows = []
    for phase in (0, 1):
        parent_pipe, child_pipe = context.Pipe(duplex=False)
        process = context.Process(target=_fresh_process_candidate_batch,
                                  args=(str(path), phase, child_pipe))
        process.start()
        child_pipe.close()
        try:
            assert parent_pipe.poll(60), "candidate child returned no bounded result"
            all_rows.extend(parent_pipe.recv())
        finally:
            parent_pipe.close()
            process.join(timeout=60)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        assert process.exitcode == 0
    assert len(all_rows) == 39
    assert len({row[0] for row in all_rows}) == 39
    assert len({row[1] for row in all_rows}) == 39
    assert len({row[2] for row in all_rows}) == 39
    assert 41000 + 500 + 25 + 32 * 17 == 41000 + 1000 + 1 + 4 * 17 == 42069


def test_allocator_exhaustion_does_not_reuse_any_seed(tmp_path):
    store = _journal(tmp_path / "exhaustion")
    try:
        store.setmeta("dispatch_candidate_next_seed", 2**63 - 1)
        assert store.allocate_dispatch_candidate_seed() == 2**63 - 1
        with pytest.raises(ValueError, match="space exhausted"):
            store.allocate_dispatch_candidate_seed()
        assert store.meta("dispatch_candidate_next_seed") == 2**63
    finally:
        store.close()


def test_allocator_transaction_rolls_back_after_failed_cursor_publication(tmp_path, monkeypatch):
    store = _journal(tmp_path / "rollback")
    try:
        original = store.setmeta
        def fail_after_write(key, value):
            original(key, value)
            raise RuntimeError("synthetic publication failure")
        monkeypatch.setattr(store, "setmeta", fail_after_write)
        with pytest.raises(RuntimeError, match="synthetic publication failure"):
            store.allocate_dispatch_candidate_seed()
        assert store.db.execute("SELECT value FROM meta WHERE key='dispatch_candidate_next_seed'").fetchone() is None
        monkeypatch.setattr(store, "setmeta", original)
        assert store.allocate_dispatch_candidate_seed() == 0
    finally:
        store.close()

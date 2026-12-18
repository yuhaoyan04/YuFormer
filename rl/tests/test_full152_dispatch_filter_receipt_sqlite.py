"""SQLite-backed receipt tests for the production callback/phase validator. NOT_RUN."""
import json
import sqlite3
from types import SimpleNamespace

import pytest

from yuformer_rl_ext import full152_native_callbacks as callbacks
from yuformer_rl_ext.full152_native_phases import _valid_dispatch_filter_counts

WINDOW = "synthetic-window"
GROUPS = 8


def _journal(tmp_path, *, numeric_invalid=0, state="DURABLE_COMMITTED",
             scored_groups=39, replacements=31, accepted_override=None,
             reserved_swap=None, extra_group=False):
    db_path = tmp_path / "dispatch.sqlite"
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    # Production schema-4 dispatch table column layout, with only this receipt's
    # non-null fields populated. These are real SQLite tables and SQL queries;
    # the summary function itself is the candidate's production function.
    db.executescript("""
        CREATE TABLE dispatch_windows(
            window_id TEXT PRIMARY KEY, update_index INTEGER NOT NULL,
            journal_epoch INTEGER NOT NULL, policy_head_sha TEXT NOT NULL,
            filter_contract_sha TEXT NOT NULL, state TEXT NOT NULL,
            required_groups INTEGER NOT NULL, accepted_tasks TEXT NOT NULL,
            scored_groups INTEGER NOT NULL, replacements INTEGER NOT NULL,
            action_tokens INTEGER NOT NULL, event_tickets INTEGER NOT NULL,
            needs_replacement INTEGER NOT NULL, manifest_sha TEXT, reason TEXT);
        CREATE TABLE dispatch_groups(
            task_id TEXT PRIMARY KEY, window_id TEXT NOT NULL,
            disposition TEXT NOT NULL, payload_sha TEXT NOT NULL,
            spread REAL, exact_constant INTEGER, reward_bucket TEXT NOT NULL,
            action_tokens INTEGER NOT NULL, numeric_reason TEXT,
            FOREIGN KEY(window_id) REFERENCES dispatch_windows(window_id));
    """)
    task_ids = [f"task-{i:02d}" for i in range(39)]
    accepted = task_ids[:GROUPS] if accepted_override is None else accepted_override
    db.execute("INSERT INTO dispatch_windows VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (WINDOW, 0, 1, "a" * 64, "b" * 64, state, GROUPS,
         json.dumps(accepted), scored_groups, replacements, 128, 0, 1, "c" * 64, None))
    low_count = 31 - numeric_invalid
    reserved = set(task_ids[:GROUPS])
    if reserved_swap is not None:
        reserved.remove(reserved_swap[0])
        reserved.add(reserved_swap[1])
    low_used = invalid_used = 0
    for i, task_id in enumerate(task_ids):
        if task_id in reserved:
            disposition, bucket, reason = "WINDOW_RESERVED", "eligible", None
        elif invalid_used < numeric_invalid:
            disposition, bucket, reason = "NUMERIC_INVALID", "numeric_invalid", "nonfinite_reward"
            invalid_used += 1
        else:
            disposition, bucket, reason = "FILTERED_LOW_SPREAD", "low_spread", "low_spread"
            low_used += 1
        db.execute("INSERT INTO dispatch_groups VALUES(?,?,?,?,?,?,?,?,?)",
            (task_id, WINDOW, disposition, (f"{i:064x}")[-64:], 0.0,
             1 if disposition != "WINDOW_RESERVED" else 0, bucket, 16, reason))
    if extra_group:
        db.execute("INSERT INTO dispatch_groups VALUES(?,?,?,?,?,?,?,?,?)",
            ("task-extra", WINDOW, "FILTERED_LOW_SPREAD", "e" * 64,
             0.0, 0, "low_spread", 16, "low_spread"))
    db.commit()
    journal = SimpleNamespace(owner=True, db=db)
    old = callbacks._LOCAL_TRAINER
    callbacks._LOCAL_TRAINER = SimpleNamespace(
        dataloader=SimpleNamespace(journal=journal))
    events = [
        {"window_id": WINDOW, "task_id": task_id,
         "phase": "initial" if i < GROUPS else "replacement"}
        for i, task_id in enumerate(task_ids)
    ]
    return db, old, events, task_ids


def _summary(tmp_path, **kwargs):
    db, old, events, task_ids = _journal(tmp_path, **kwargs)
    try:
        return callbacks.dispatch_filter_summary(events), events, task_ids
    finally:
        callbacks._LOCAL_TRAINER = old
        db.close()


def test_real_sqlite_receipt_accepts_31_filtered_plus_8_exact_reserved(tmp_path):
    summary, _events, _task_ids = _summary(tmp_path)
    assert summary["window_state"] == "DURABLE_COMMITTED"
    assert summary["candidate_groups"] == 39
    assert summary["accepted_groups"] == 8
    assert summary["replacement_requests"] == 31
    assert summary["dispositions"] == {
        "WINDOW_RESERVED": 8, "FILTERED_LOW_SPREAD": 31}
    assert "ELIGIBLE" not in summary["dispositions"]
    assert _valid_dispatch_filter_counts(summary)


def test_real_sqlite_numeric_invalid_is_a_counted_replacement(tmp_path):
    summary, _events, _task_ids = _summary(tmp_path, numeric_invalid=1)
    assert summary["dispositions"] == {
        "WINDOW_RESERVED": 8, "FILTERED_LOW_SPREAD": 30,
        "NUMERIC_INVALID": 1}
    assert summary["filtered_low_spread"] == 30
    assert summary["numeric_invalid"] == 1
    assert _valid_dispatch_filter_counts(summary)


@pytest.mark.parametrize("kwargs", [
    {"state": "READY_WINDOW"},
    {"scored_groups": 38},
    {"replacements": 30},
    {"accepted_override": [f"task-{i:02d}" for i in range(7)] + ["not-a-reserved-task"]},
    {"reserved_swap": ("task-00", "task-08")},
    {"extra_group": True},
])
def test_real_sqlite_rejects_non_durable_or_misaligned_counters_and_acceptance(tmp_path, kwargs):
    db, old, events, _task_ids = _journal(tmp_path, **kwargs)
    try:
        with pytest.raises(ValueError):
            callbacks.dispatch_filter_summary(events)
    finally:
        callbacks._LOCAL_TRAINER = old
        db.close()


def test_real_sqlite_rejects_missing_and_duplicate_candidate_ids(tmp_path):
    db, old, events, _task_ids = _journal(tmp_path)
    try:
        with pytest.raises(ValueError):
            callbacks.dispatch_filter_summary(events[:-1])
        duplicate = [*events, dict(events[0])]
        with pytest.raises(ValueError):
            callbacks.dispatch_filter_summary(duplicate)
    finally:
        callbacks._LOCAL_TRAINER = old
        db.close()


def test_phase_validator_rejects_eligibility_label_wrong_state_and_unknown_counts():
    good = {
        "window_id": WINDOW, "window_state": "DURABLE_COMMITTED",
        "candidate_groups": 39, "accepted_groups": 8,
        "replacement_requests": 31, "filtered_low_spread": 31,
        "numeric_invalid": 0,
        "dispositions": {"WINDOW_RESERVED": 8, "FILTERED_LOW_SPREAD": 31},
        "counts_source": "schema4-dispatch_groups-and-window",
    }
    assert _valid_dispatch_filter_counts(good)
    assert not _valid_dispatch_filter_counts({**good, "window_state": "READY_WINDOW"})
    assert not _valid_dispatch_filter_counts({**good, "dispositions": {"ELIGIBLE": 8,
        "FILTERED_LOW_SPREAD": 31}})
    assert not _valid_dispatch_filter_counts({**good, "dispositions": {
        "WINDOW_RESERVED": 8, "FILTERED_LOW_SPREAD": 30, "OTHER": 1}})

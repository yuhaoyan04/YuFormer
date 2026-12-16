"""Synthetic tests for preserving primary phase errors during teardown; not run here."""
import sys
import types

import pytest

from yuformer_rl_ext import full152_native_phases as phases


class _Journal:
    def __init__(self, events, *, error=None):
        self.events = events
        self.error = error

    def close(self):
        self.events.append("journal")
        if self.error is not None:
            raise self.error


class _Trainer:
    def __init__(self, events, *, error=None, journal=None):
        self.events = events
        self.close_error = error
        self.dataloader = types.SimpleNamespace(journal=journal)

    def close(self):
        self.events.append("trainer")
        if self.close_error is not None:
            raise self.close_error


def _fake_callback(monkeypatch, events, *, error=None):
    module = types.ModuleType("yuformer_rl_ext.full152_native_callbacks")

    def close_rankzero_pool(*, trainer, journal):
        events.append("pool_callback")
        if error is not None:
            raise error

    module.close_rankzero_pool = close_rankzero_pool
    monkeypatch.setitem(sys.modules, module.__name__, module)


def test_primary_training_or_native_restore_error_survives_both_cleanup_failures(monkeypatch):
    events = []
    _fake_callback(monkeypatch, events, error=OSError("private pool path"))
    trainer = _Trainer(events, error=LookupError("private trainer detail"))
    primary = RuntimeError("primary optimizer or native-load failure")

    with pytest.raises(RuntimeError) as caught:
        try:
            raise primary
        finally:
            phases._close(trainer, _Journal(events), primary_exception=primary)

    assert caught.value is primary
    assert events == ["pool_callback", "trainer"]
    notes = getattr(primary, "__notes__", [])
    assert notes == ["phase cleanup raised OSError", "phase cleanup raised LookupError"]
    assert all("private" not in note for note in notes)


def test_successful_phase_still_fails_if_cleanup_fails_without_exposing_messages(monkeypatch):
    events = []
    _fake_callback(monkeypatch, events, error=PermissionError("private checkpoint path"))
    trainer = _Trainer(events)

    with pytest.raises(RuntimeError) as caught:
        phases._close(trainer, _Journal(events))

    assert events == ["pool_callback", "trainer"]
    assert str(caught.value) == "phase cleanup failed: PermissionError"
    assert "private" not in str(caught.value)
    assert caught.value.__suppress_context__ is True


def test_actual_pool_cleanup_keeps_collective_order_then_attempts_trainer_close(monkeypatch):
    import torch.distributed as dist
    from yuformer_rl_ext import full152_native_callbacks as callbacks

    events = []

    class _Pool:
        def close(self):
            events.append("pool")
            raise LookupError("private pool error")

    monkeypatch.setattr(callbacks, "_POOL", _Pool())
    monkeypatch.setattr(callbacks, "_runtime_rank", lambda trainer: 0)
    monkeypatch.setattr(dist, "broadcast_object_list",
                        lambda packet, src: events.append(("broadcast", packet[0], src)))
    monkeypatch.setattr(dist, "barrier", lambda: events.append("barrier"))
    journal = _Journal(events)
    trainer = _Trainer(events)

    with pytest.raises(RuntimeError) as caught:
        phases._close(trainer, journal)

    assert events[0] == "pool"
    assert events[1][0] == "broadcast" and events[1][2] == 0
    assert events[1][1]["reason_codes"] == ["pool_close_unclassified"]
    assert events[1][1]["error_types"] == ["LookupError"]
    assert events[2:] == ["barrier", "journal", "trainer"]
    assert str(caught.value).startswith("phase cleanup failed: RuntimeError<-LookupError|cleanup=")
    assert "private" not in str(caught.value)


def test_trainer_cleanup_is_attempted_when_journal_pool_callback_raises(monkeypatch):
    events = []
    _fake_callback(monkeypatch, events, error=OSError("hidden path"))
    trainer = _Trainer(events, error=ValueError("hidden trainer detail"))
    primary = ValueError("primary step failure")

    with pytest.raises(ValueError) as caught:
        try:
            raise primary
        finally:
            phases._close(trainer, _Journal(events), primary_exception=primary)

    assert caught.value is primary
    assert events == ["pool_callback", "trainer"]
    assert getattr(primary, "__notes__", []) == [
        "phase cleanup raised OSError", "phase cleanup raised ValueError"]


def test_no_error_cleanup_returns_normally(monkeypatch):
    events = []
    _fake_callback(monkeypatch, events)
    trainer = _Trainer(events)

    assert phases._close(trainer, _Journal(events)) is None
    assert events == ["pool_callback", "trainer"]



def _prepare_restore_worker(monkeypatch, *, group_ready, events, primary, pool_error, trainer_error):
    import torch.distributed as dist
    from yuformer_rl_ext import full152_native_callbacks as callbacks
    from yuformer_rl_ext import full152_native_worker as worker
    import yuformer_rl_ext.rl_config_seal as seal

    class Pool:
        def close(self):
            events.append("pool")
            if pool_error is not None:
                raise pool_error

    journal = _Journal(events)

    class RestoreTrainer:
        dataloader = types.SimpleNamespace(journal=journal)
        device = __import__("torch").device("cpu")

        def train(self):
            events.append("train")
            if primary is not None:
                raise primary

        def close(self):
            events.append("trainer")
            if trainer_error is not None:
                raise trainer_error

    trainer = RestoreTrainer()
    prior = {
        "worker_process_identities": [{"pid": 100 + i, "start_ticks": 200 + i} for i in range(8)],
        "actual_model_parameter_count": 42,
        "action_tokens_seen_global": 8,
        "policy_head": {"policy_head_sha256": "a" * 64},
    }
    monkeypatch.setattr(worker, "_load_previous_fresh_result", lambda path: prior)
    monkeypatch.setattr(worker, "_check_full152_dcp_model", lambda *a, **k: 42)
    monkeypatch.setattr(seal, "verify_builder_entry_seal", lambda config: True)
    monkeypatch.setattr(callbacks, "_POOL", Pool())
    monkeypatch.setattr(callbacks, "_runtime_rank", lambda trainer: 0)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: group_ready)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "all_reduce", lambda value, op: None)
    monkeypatch.setattr(dist, "broadcast_object_list",
                        lambda packet, src: events.append(("broadcast", packet[0], src)))
    monkeypatch.setattr(dist, "barrier", lambda: events.append("barrier"))
    return worker, trainer


def test_restore_only_preserves_native_train_failure_and_collective_cleanup_order(monkeypatch):
    events = []
    primary = OSError("primary native restore failure")
    worker, trainer = _prepare_restore_worker(
        monkeypatch, group_ready=True, events=events, primary=primary,
        pool_error=LookupError("private pool path"), trainer_error=ValueError("private trainer detail"))

    with pytest.raises(OSError) as caught:
        worker.run_restore_only(
            build_config=lambda **kwargs: object(), build_origin=lambda **kwargs: object(),
            make_trainer=lambda config: trainer,
            origin_kwargs={}, config_kwargs={}, model_config_path="unused",
            result_path="unused", prior_result_path="unused")

    assert caught.value is primary
    diagnostic = {"schema":"yuformer-sampler-pool-cleanup-diagnostic-v1",
        "reason_codes":["pool_close_unclassified"], "error_types":["LookupError"],
        "failed_exit_codes":[], "surviving_children":0, "stage_cleanup_error_count":0}
    assert events == ["train", "pool", ("broadcast", diagnostic, 0),
                      "barrier", "journal", "trainer"]
    import json
    assert getattr(primary, "__notes__", []) == [
        "phase cleanup raised RuntimeError<-LookupError|cleanup=" +
            json.dumps(diagnostic, sort_keys=True, separators=(',', ':')),
        "phase cleanup raised ValueError"]
    assert all("private" not in note for note in primary.__notes__)


def test_restore_preflight_after_trainer_creation_closes_without_pool_collective(monkeypatch):
    events = []
    worker, trainer = _prepare_restore_worker(
        monkeypatch, group_ready=False, events=events, primary=None,
        pool_error=None, trainer_error=None)

    with pytest.raises(RuntimeError, match="actual eight-rank process group"):
        worker.run_restore_only(
            build_config=lambda **kwargs: object(), build_origin=lambda **kwargs: object(),
            make_trainer=lambda config: trainer,
            origin_kwargs={}, config_kwargs={}, model_config_path="unused",
            result_path="unused", prior_result_path="unused")

    assert events == ["journal", "trainer"]



def test_no_collective_fallback_closes_local_journal_then_trainer_and_preserves_primary(monkeypatch):
    events = []
    primary = OSError("primary restore failure")
    journal = _Journal(events, error=PermissionError("private sqlite path"))
    trainer = _Trainer(events, error=LookupError("private trainer payload"), journal=journal)

    with pytest.raises(OSError) as caught:
        try:
            raise primary
        finally:
            phases._close(trainer, None, primary_exception=primary, close_pool=False)

    assert caught.value is primary
    assert events == ["journal", "trainer"]
    assert getattr(primary, "__notes__", []) == [
        "phase cleanup raised PermissionError", "phase cleanup raised LookupError"]
    assert all("private" not in note for note in primary.__notes__)


def test_setup_after_trainer_creation_votes_and_closes_before_reraising_model_failure(monkeypatch):
    import torch.distributed as dist
    import yuformer_rl_ext.rl_config_seal as seal
    import yuformer_rl_ext.full152_native_profile as profile

    events = []
    primary = LookupError("private model validation detail")
    _fake_callback(monkeypatch, events, error=OSError("private pool path"))
    trainer = _Trainer(events, error=ValueError("private trainer path"), journal=_Journal(events))
    config = types.SimpleNamespace(training=types.SimpleNamespace(steps=2))
    origin = types.SimpleNamespace()
    monkeypatch.setattr(seal, "verify_builder_entry_seal", lambda cfg: True)
    monkeypatch.setattr(profile, "check_full152_live_model", lambda *a, **k: (_ for _ in ()).throw(primary))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)

    def collective_vote(trainer_arg, local_ok, code):
        events.append(("vote", local_ok, code))
        if not local_ok:
            raise RuntimeError(code)

    monkeypatch.setattr(phases, "_collective_check", collective_vote)
    with pytest.raises(LookupError) as caught:
        phases._setup(
            build_config=lambda **kwargs: config,
            build_origin=lambda **kwargs: origin,
            make_trainer=lambda cfg: trainer,
            origin_kwargs={}, config_kwargs={"expected_effective_model_config_sha256": "a" * 64},
            model_config_path="unused", run_intent="new_run")

    assert caught.value is primary
    assert events == [
        ("vote", False, "E_SETUP_FULL152_MODEL"), "pool_callback", "trainer"]
    assert getattr(primary, "__notes__", []) == [
        "phase cleanup raised OSError", "phase cleanup raised ValueError"]
    assert all("private" not in note for note in primary.__notes__)



def test_restore_model_preflight_votes_before_collective_cleanup(monkeypatch):
    from yuformer_rl_ext import full152_native_phases as phases

    events = []
    primary = LookupError("private model preflight detail")
    worker, trainer = _prepare_restore_worker(
        monkeypatch, group_ready=True, events=events, primary=None,
        pool_error=None, trainer_error=None)
    monkeypatch.setattr(worker, "_check_full152_dcp_model",
                        lambda *a, **k: (_ for _ in ()).throw(primary))

    def collective_vote(trainer_arg, local_ok, code):
        events.append(("vote", local_ok, code))
        if not local_ok:
            raise RuntimeError(code)

    monkeypatch.setattr(phases, "_collective_check", collective_vote)
    with pytest.raises(LookupError) as caught:
        worker.run_restore_only(
            build_config=lambda **kwargs: object(), build_origin=lambda **kwargs: object(),
            make_trainer=lambda config: trainer,
            origin_kwargs={}, config_kwargs={}, model_config_path="unused",
            result_path="unused", prior_result_path="unused")

    assert caught.value is primary
    assert events == [("vote", False, "E_RESTORE_MODEL_SHAPE"), "pool",
                      ("broadcast", None, 0), "barrier", "journal", "trainer"]

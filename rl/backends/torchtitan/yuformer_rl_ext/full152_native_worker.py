"""Run the full sealed two-update online trainer, then same-run DCP restore."""
from __future__ import annotations


def _rankzero_trace(getter, start_index):
    """Collect process-local callback traces and return the coordinator trace.

    Installation callbacks are deliberately rank-zero-only. Checking the
    module-global trace independently on every rank falsely reports missing
    installs on the seven non-owner ranks.
    """
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size() != 8:
        raise RuntimeError("trace collection requires the initialized DP8 group")
    local = getter()[start_index:]
    gathered = [None] * 8
    dist.all_gather_object(gathered, local)
    if any(gathered[rank] for rank in range(1, 8)):
        raise RuntimeError("rank-zero-only callback trace appeared on a non-owner rank")
    return gathered[0]


def _allrank_trace(getter, start_index):
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size() != 8:
        raise RuntimeError("trace collection requires the initialized DP8 group")
    gathered = [None] * 8
    dist.all_gather_object(gathered, getter()[start_index:])
    return gathered


def _allrank_value(value):
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size() != 8:
        raise RuntimeError("identity collection requires the initialized DP8 group")
    gathered = [None] * 8
    dist.all_gather_object(gathered, value)
    return gathered


def _process_identity():
    """Return PID plus Linux start ticks so separate torchrun phases are distinct."""
    import os
    from pathlib import Path
    raw = Path("/proc/self/stat").read_text(encoding="ascii")
    close = raw.rfind(")")
    fields = raw[close + 1:].split() if close >= 0 else []
    if len(fields) <= 19 or not fields[19].isdigit():
        raise RuntimeError("E_PROCESS_START_TICKS_UNAVAILABLE")
    return {"pid": os.getpid(), "start_ticks": int(fields[19])}


def _verify_restored_policy_head(previous, current):
    """Recovery rotates the lease epoch; model/run/policy identities must persist."""
    from yuformer_rl.durable_rollouts import digest
    fields={"run_id","trainer_incarnation","journal_epoch","policy_revision",
            "actor_weight_sha256","model_config_sha256","sampler_contract_sha256"}
    for head in (previous,current):
        if type(head) is not dict or set(head)!=fields|{"policy_head_sha256"}:
            raise ValueError("E_RESTORE_STRUCTURED_HEAD")
        if type(head["journal_epoch"]) is not int or type(head["policy_revision"]) is not int:
            raise ValueError("E_RESTORE_HEAD_CLOCK")
        if digest({k:head[k] for k in fields})!=head["policy_head_sha256"]:
            raise ValueError("E_RESTORE_HEAD_DIGEST")
    if any(previous[k]!=current[k] for k in fields-{"journal_epoch"}):
        raise ValueError("E_RESTORE_POLICY_IDENTITY_CHANGED")
    if current["journal_epoch"]<=previous["journal_epoch"]:
        raise ValueError("E_RESTORE_LEASE_EPOCH_NOT_ADVANCED")
    return dict(current)


def _load_previous_fresh_result(path):
    import json
    import os
    import stat
    from pathlib import Path
    target = Path(path)
    fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > 65536:
            raise ValueError("E_PRIOR_FRESH_RESULT_FILE")
        raw = bytearray()
        while len(raw) <= 65536:
            chunk = os.read(fd, min(4096, 65537 - len(raw)))
            if not chunk:
                break
            raw.extend(chunk)
        after = os.fstat(fd)
        if (len(raw) != before.st_size or len(raw) > 65536
                or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError("E_PRIOR_FRESH_RESULT_CHANGED")
    finally:
        os.close(fd)
    result = json.loads(raw)
    from yuformer_rl_ext.full152_native_phases import (
        _valid_behavior_logp_parity, _valid_dispatch_filter_counts,
    )
    if (type(result) is not dict
            or result.get("schema") != "rl-full152-online-diagnostic-v2"
            or result.get("step") != 2 or result.get("world_size") != 8
            or result.get("formal_release") is not False
            or type(result.get("policy_head_sha256")) is not str
            or len(result["policy_head_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in result["policy_head_sha256"])
            or type(result.get("step2_checkpoint_manifest_sha256")) is not str
            or len(result["step2_checkpoint_manifest_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in result["step2_checkpoint_manifest_sha256"])
            or type(result.get("action_tokens_seen_global")) is not int
            or result["action_tokens_seen_global"] <= 0
            or not _valid_behavior_logp_parity(result.get("behavior_logp_parity"))
            or type(result.get("worker_process_identities")) is not list
            or len(result["worker_process_identities"]) != 8
            or not _valid_dispatch_filter_counts(result.get("dispatch_filter_counts"))):
        raise ValueError("E_PRIOR_FRESH_RESULT_CONTRACT")
    head=result.get("policy_head")
    if type(head) is not dict or head.get("policy_head_sha256")!=result["policy_head_sha256"]:
        raise ValueError("E_PRIOR_STRUCTURED_POLICY_HEAD")
    identities = result["worker_process_identities"]
    if (any(type(item) is not dict or set(item) != {"pid", "start_ticks"}
            or type(item["pid"]) is not int or item["pid"] < 1
            or type(item["start_ticks"]) is not int or item["start_ticks"] < 0
            for item in identities)
            or len({(item["pid"], item["start_ticks"]) for item in identities}) != 8):
        raise ValueError("E_PRIOR_WORKER_PROCESS_IDENTITIES")
    return result


def _check_full152_dcp_model(trainer, model_config_path, config_kwargs):
    from yuformer_rl_ext.full152_native_profile import check_full152_live_model
    return check_full152_live_model(trainer, model_config_path,
        expected_effective_model_config_sha256=config_kwargs[
            "expected_effective_model_config_sha256"])


def run_restore_only(*, build_config, build_origin, make_trainer,
        origin_kwargs, config_kwargs, model_config_path, result_path,
        prior_result_path):
    """Fresh torchrun: load same-run step-2 DCP and reinstall the journal head.

    This phase performs no optimizer update or rollout. The launcher must call
    it from a separate new torchrun invocation with run_intent=same_run_resume.
    """
    import json
    import os
    from pathlib import Path
    import torch.distributed as dist
    from yuformer_rl_ext.rl_config_seal import verify_builder_entry_seal
    from yuformer_rl_ext.full152_native_callbacks import candidate_events, install_events
    from yuformer_rl_ext.full152_native_phases import _close
    prior = _load_previous_fresh_result(prior_result_path)
    prior_processes = {(item["pid"], item["start_ticks"])
                       for item in prior["worker_process_identities"]}
    origin = build_origin(run_intent="same_run_resume", **origin_kwargs)
    config = build_config(origin=origin, run_intent="same_run_resume", **config_kwargs)
    if not verify_builder_entry_seal(config):
        raise ValueError("same-run restore config lost its builder seal")
    trainer = make_trainer(config)
    journal = None
    primary_exception = None
    collective_cleanup_ready = False
    try:
        if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() != 8:
            raise RuntimeError("restore-only worker requires the actual eight-rank process group")
        collective_cleanup_ready = True
        model_error = None
        parameter_count = None
        try:
            parameter_count = _check_full152_dcp_model(trainer, model_config_path, config_kwargs)
            if parameter_count != prior.get("actual_model_parameter_count"):
                raise RuntimeError("restore model shape differs from the prior fresh run")
        except BaseException as exc:
            model_error = exc
        try:
            from yuformer_rl_ext.full152_native_phases import _collective_check
            _collective_check(trainer, model_error is None, "E_RESTORE_MODEL_SHAPE")
        except BaseException as vote_error:
            primary = model_error or vote_error
            raise primary
        event_start = len(install_events())
        candidate_start = len(candidate_events())
        restored_head = None
        # The normal native Trainer.train() entry performs the DCP load. Step 2
        # is the sealed horizon, so this fresh process must do zero updates.
        trainer.train()
        if trainer.step != 2:
            raise RuntimeError("fresh-process native load did not restore completed step 2")
        restored_values = _allrank_value(getattr(trainer, "_rl_action_tokens_seen_global", None))
        from yuformer_rl_ext.full152_native_phases import (
            _collective_check, _validated_action_counter_rows,
        )
        action_valid = True
        try:
            restored_action_tokens = _validated_action_counter_rows(
                restored_values, equals=prior["action_tokens_seen_global"])
        except Exception:
            action_valid = False
            restored_action_tokens = 0
        _collective_check(trainer, action_valid, "E_RESTORE_ACTION_TOKEN_COUNTER_MISMATCH")
        journal = getattr(trainer.dataloader, "journal", None)
        if journal is None:
            bind = getattr(trainer.dataloader, "bind_after_restore", None)
            if not callable(bind):
                raise RuntimeError("native horizon exit left no journal and has no restore bind hook")
            bind(trainer)
            journal = getattr(trainer.dataloader, "journal", None)
        if (journal is None
                or journal.meta("dispatch_next_update") != 2
                or journal.meta("version") != 2
                or journal.meta("dcp_durable_step") != 2
                or journal.meta("dcp_bridge_state") != "ACTIVE"):
            raise RuntimeError("fresh-process journal restore differs from the step-2 source")
        restored_structured_head = _verify_restored_policy_head(prior["policy_head"],journal.sampler_policy_head())
        restored_head = restored_structured_head["policy_head_sha256"]
    except BaseException as exc:
        primary_exception = exc
        raise
    finally:
        _close(trainer, journal, primary_exception=primary_exception,
               close_pool=collective_cleanup_ready)
    installs = _rankzero_trace(install_events, event_start)
    if (len(installs) != 1 or installs[0].get("step") != 2
            or installs[0].get("acknowledged_workers") != ["rl-online-diagnostic-worker"]
            or installs[0].get("manifest_sha256") != prior["step2_checkpoint_manifest_sha256"]):
        raise RuntimeError("fresh-process restore did not reinstall/ACK the exact step-2 checkpoint")
    candidates = _rankzero_trace(candidate_events, candidate_start)
    if candidates:
        raise RuntimeError("restore-only phase unexpectedly requested a new rollout")
    processes = _allrank_value(_process_identity())
    current = {(item.get("pid"), item.get("start_ticks")) for item in processes}
    if (len(current) != 8 or current & prior_processes
            or any(type(item.get("start_ticks")) is not int for item in processes)):
        raise RuntimeError("restore phase did not run in eight distinct worker processes")
    result = {"schema": "rl-full152-fresh-process-restore-v1", "phase": "restore_only",
        "step": 2, "world_size": 8, "actual_model_parameter_count": parameter_count,
        "policy_head_sha256": restored_head, "policy_head":restored_structured_head,
        "step2_checkpoint_manifest_sha256": installs[0]["manifest_sha256"],
        "action_tokens_seen_global": restored_action_tokens,
        "worker_process_identities": processes, "optimizer_updates": 0,
        "rollout_requests": 0, "fresh_process_restore": True, "formal_release": False}
    if dist.get_rank() == 0:
        target = Path(result_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
            getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    dist.barrier()
    return result


def require_stale_lease_not_published(journal, *, old_lease, completed_group,
                                     sampler_state):
    """Negative assertion for a valid v0 lease retained across the v1 ACK."""
    from yuformer_rl.online_training import StaleLease
    before = journal.db.execute("SELECT state,payload,payload_sha FROM tasks WHERE id=?",
                                (old_lease["task_id"],)).fetchone()
    if before is None:
        raise AssertionError("stale-lease test task disappeared")
    try:
        journal.complete(old_lease, completed_group, sampler_state=sampler_state)
    except StaleLease:
        pass
    else:
        raise AssertionError("v0 lease completion was accepted after the v1 policy ACK")
    after = journal.db.execute("SELECT state,payload,payload_sha FROM tasks WHERE id=?",
                               (old_lease["task_id"],)).fetchone()
    if after is None or after["payload"] is not None or after["payload_sha"] is not None:
        raise AssertionError("stale completion published rollout payload")
    return True


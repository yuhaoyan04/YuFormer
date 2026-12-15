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
    if (type(result) is not dict
            or result.get("schema") != "rl-online-native-diagnostic-v3"
            or result.get("step") != 2 or result.get("world_size") != 8
            or result.get("formal_release") is not False
            or type(result.get("policy_head_sha256")) is not str
            or len(result["policy_head_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in result["policy_head_sha256"])
            or type(result.get("step2_checkpoint_manifest_sha256")) is not str
            or len(result["step2_checkpoint_manifest_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in result["step2_checkpoint_manifest_sha256"])
            or type(result.get("worker_process_identities")) is not list
            or len(result["worker_process_identities"]) != 8):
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


def _check_tiny_dcp_model(trainer, model_config_path):
    """Check the actual replicated Trainer model before any checkpoint write."""
    from yuformer_rl_ext.rl_dcp_recipe import ModelConfig
    model_config = ModelConfig.from_preset("tiny", model_config_path)
    expected = {
        "vocab_size": 64, "hidden_size": 256, "intermediate_size": 512,
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
        "max_seq_len": 16, "rope_percent": 0.334, "qk_norm": True,
        "attention_output_gate": True, "tie_word_embeddings": True,
        "eos_token_id": 0, "pad_token_id": 0,
    }
    if any(getattr(model_config, name, None) != value for name, value in expected.items()):
        raise RuntimeError("actual Trainer model config differs from the sealed tiny DCP profile")
    if model_config.head_dim != 64 or model_config.rotary_dim != 20:
        raise RuntimeError("actual source model config does not resolve to head64/RoPE20")
    count = sum(parameter.numel()
                for part in trainer.model_parts
                for parameter in part.parameters())
    if type(count) is not int or not 0 < count <= 2_000_000:
        raise RuntimeError("actual DP8 model is outside the bounded tiny DCP profile")
    if any(parameter.dtype not in (__import__('torch').float32, __import__('torch').bfloat16)
           for part in trainer.model_parts for parameter in part.parameters()):
        raise RuntimeError("actual tiny DCP profile has an unbounded parameter dtype")
    return count


def run_fresh_then_resume(*, build_config, build_origin, make_trainer,
        origin_kwargs, config_kwargs, model_config_path, result_path):
    """Execute with an existing origin/config provider; never fake that provider.

    ``build_origin`` must be the existing origin producer/validator, called once
    for ``new_run`` and once for ``same_run_resume``. ``build_config`` is
    `online_config.build_config`; no hidden test fixture or fake origin is
    supplied here. This adapter runs the real Trainer outer loop.
    """
    import torch.distributed as dist
    from yuformer_rl_ext.rl_config_seal import verify_builder_entry_seal
    from yuformer_rl_ext.rl_online_gpu_rankzero_callbacks import (
        candidate_events, close_rankzero_pool, grouped_advantage_events,
        install_events,
    )


    first_origin = build_origin(run_intent="new_run", **origin_kwargs)
    first_config = build_config(origin=first_origin, run_intent="new_run", **config_kwargs)
    if not verify_builder_entry_seal(first_config):
        raise ValueError("fresh run config lost its builder seal")
    first = make_trainer(first_config)
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() != 8:
        raise RuntimeError("diagnostic worker requires the actual eight-rank process group")
    parameter_count = _check_tiny_dcp_model(first, model_config_path)
    first_journal = None
    initial_event_count = len(install_events())
    initial_candidate_count = len(candidate_events())
    initial_grpo_count = len(grouped_advantage_events())
    try:
        first.train()
        if first.step != 2:
            raise RuntimeError("actual TorchTitan outer loop did not complete two updates")
        first_journal = first.dataloader.journal
        if (first_journal is None
                or first_journal.meta("dispatch_next_update") != 2
                or first_journal.meta("version") != 2
                or first_journal.meta("dcp_durable_step") != 2
                or first_journal.meta("dcp_bridge_state") != "ACTIVE"):
            raise RuntimeError("two real online updates did not commit/install/ACK both DCP heads")
        head_after_two = first_journal.meta("policy_head_sha256")
        structured_head_after_two = first_journal.sampler_policy_head()
    finally:
        first_journal = (first_journal or getattr(first.dataloader, "journal", None)
                         or getattr(first.dataloader, "_resume_journal", None))
        if first_journal is not None:
            close_rankzero_pool(trainer=first, journal=first_journal)
        close = getattr(first, "close", None)
        if callable(close):
            close()
    first_events = _rankzero_trace(install_events, initial_event_count)
    if ([event["step"] for event in first_events] != [0, 1, 2]
            or any(event["acknowledged_workers"] != ["rl-online-diagnostic-worker"]
                   for event in first_events)):
        raise RuntimeError("baseline and both update generations lack ordered worker ACKs")
    first_candidates = _rankzero_trace(candidate_events, initial_candidate_count)
    candidate_heads = {
        step: {item["policy_head_sha256"] for item in first_candidates
               if item["update_index"] == step}
        for step in (0, 1)
    }
    if (not candidate_heads[0] or not candidate_heads[1]
            or len(candidate_heads[0]) != 1 or len(candidate_heads[1]) != 1
            or candidate_heads[0] == candidate_heads[1]):
        raise RuntimeError("the second online generation did not use the newly ACKed policy head")
    grpo_by_rank = _allrank_trace(grouped_advantage_events, initial_grpo_count)
    if any(len(rows) != 2 for rows in grpo_by_rank):
        raise RuntimeError("each Trainer rank must report two real grouped-reward updates")
    for rank, rows in enumerate(grpo_by_rank):
        for row in rows:
            if (row.get("dp_rank") != rank
                    or len(set(row.get("rewards", ()))) < 2
                    or row.get("reward_variance", 0.0) <= 0.0
                    or row.get("nonzero_advantage_count") != 2
                    or len(row.get("advantages", ())) != 2
                    or not all(value != 0.0 for value in row["advantages"])):
                raise RuntimeError("a DP8 rank lacked nonzero synthetic reward variance/GRPO advantages")

    resume_origin = build_origin(run_intent="same_run_resume", **origin_kwargs)
    resume_config = build_config(origin=resume_origin,
        run_intent="same_run_resume", **config_kwargs)
    if not verify_builder_entry_seal(resume_config):
        raise ValueError("same-run resume config lost its builder seal")
    resumed = make_trainer(resume_config)
    if _check_tiny_dcp_model(resumed, model_config_path) != parameter_count:
        raise RuntimeError("same-run restore constructed a different model shape")
    resumed_journal = None
    resume_event_count = len(install_events())
    try:
    # The real RLActionTrainer binds a restored journal at the start of its
    # next positive update. At the completed horizon (`step == steps`) the
    # native outer loop correctly exits before `should_continue_training`
    # binds anything. This diagnostic explicitly exercises the same native
    # post-restore binding hook so that a zero-work fresh restore still checks
    # DCP selection and rank-zero policy install/ACK without inventing a third
    # update or changing the sealed two-update recipe.
        # Trainer.train performs the native checkpoint load before entering
        # its positive-step loop. At a completed two-step horizon it performs
        # no optimizer update, then returns with the restored full state.
        resumed.train()
        if resumed.step != 2:
            raise RuntimeError("same-run native full-state load did not restore step 2")
        if getattr(resumed.dataloader, "journal", None) is None:
            bind_after_restore = getattr(resumed.dataloader, "bind_after_restore", None)
            if not callable(bind_after_restore):
                raise RuntimeError("restored action loader has no native bind_after_restore hook")
            bind_after_restore(resumed)
        resumed_journal = getattr(resumed.dataloader, "journal", None)
        if resumed_journal is None:
            raise RuntimeError("same-run restored action journal was not bound")
        if (resumed_journal.meta("dispatch_next_update") != 2
                or resumed_journal.meta("version") != 2
                or resumed_journal.meta("dcp_durable_step") != 2
                or resumed_journal.meta("dcp_bridge_state") != "ACTIVE"):
            raise RuntimeError("restored journal does not match the committed step-2 policy head")
        restored_structured_head = _verify_restored_policy_head(structured_head_after_two,resumed_journal.sampler_policy_head())
        resumed_journal = resumed.dataloader.journal
        if (resumed.step != 2 or resumed_journal is None
                or resumed_journal.meta("dispatch_next_update") != 2
                or resumed_journal.meta("version") != 2
                or resumed_journal.meta("dcp_durable_step") != 2
                or resumed_journal.meta("dcp_bridge_state") != "ACTIVE"):
            raise RuntimeError("same-run Trainer/DCP/journal restore diverged from step-2 head")
    finally:
        resumed_journal = (resumed_journal or getattr(resumed.dataloader, "journal", None)
                           or getattr(resumed.dataloader, "_resume_journal", None))
        if resumed_journal is not None:
            close_rankzero_pool(trainer=resumed, journal=resumed_journal)
        close = getattr(resumed, "close", None)
        if callable(close):
            close()
    restored_events = _rankzero_trace(install_events, resume_event_count)
    if not restored_events or restored_events[-1]["step"] != 2:
        raise RuntimeError("same-run restore did not reinstall the committed step-2 head")
    worker_processes = _allrank_value(_process_identity())
    if (len({item.get("pid") for item in worker_processes}) != 8
            or any(type(item.get("start_ticks")) is not int for item in worker_processes)):
        raise RuntimeError("DP8 worker process identities are not unique and complete")
    result = {"schema": "rl-online-native-diagnostic-v3", "step": 2,
            "world_size": 8, "replicate_degree": 8, "shard_degree": 1,
            "actual_model_parameter_count": parameter_count,
            "checked_grpo_groups": 16, "checked_nonzero_advantage_groups": 16,
            "weight_decay": 0.0,
            "reference_kl_mode": "DISABLED_KL_BETA_ZERO",
            "step2_checkpoint_manifest_sha256": first_events[-1]["manifest_sha256"],
            "worker_process_identities": worker_processes,
            "policy_head_sha256": restored_structured_head["policy_head_sha256"],
            "policy_head": restored_structured_head, "pre_restore_policy_head":structured_head_after_two, "formal_release": False,
            "rollout_scalability": "OPEN_TINY_CPU_WORKER_ONLY"}
    if type(result_path) is not str or not result_path:
        raise ValueError("private diagnostic result path is required")
    if dist.get_rank() == 0:
        import json
        from pathlib import Path
        target = Path(result_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
        fd = __import__("os").open(target, __import__("os").O_WRONLY |
            __import__("os").O_CREAT | __import__("os").O_EXCL, 0o600)
        with __import__("os").fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            __import__("os").fsync(stream.fileno())
    dist.barrier()
    return result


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
    from yuformer_rl_ext.rl_online_gpu_rankzero_callbacks import (
        candidate_events, close_rankzero_pool, install_events,
    )
    prior = _load_previous_fresh_result(prior_result_path)
    prior_processes = {(item["pid"], item["start_ticks"])
                       for item in prior["worker_process_identities"]}
    origin = build_origin(run_intent="same_run_resume", **origin_kwargs)
    config = build_config(origin=origin, run_intent="same_run_resume", **config_kwargs)
    if not verify_builder_entry_seal(config):
        raise ValueError("same-run restore config lost its builder seal")
    trainer = make_trainer(config)
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() != 8:
        raise RuntimeError("restore-only worker requires the actual eight-rank process group")
    parameter_count = _check_tiny_dcp_model(trainer, model_config_path)
    if parameter_count != prior.get("actual_model_parameter_count"):
        raise RuntimeError("restore model shape differs from the prior fresh run")
    event_start = len(install_events())
    candidate_start = len(candidate_events())
    journal = None
    restored_head = None
    try:
        # The normal native Trainer.train() entry performs the DCP load. Step 2
        # is the sealed horizon, so this fresh process must do zero updates.
        trainer.train()
        if trainer.step != 2:
            raise RuntimeError("fresh-process native load did not restore completed step 2")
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
    finally:
        journal = (journal or getattr(trainer.dataloader, "journal", None)
                   or getattr(trainer.dataloader, "_resume_journal", None))
        if journal is not None:
            close_rankzero_pool(trainer=trainer, journal=journal)
        close = getattr(trainer, "close", None)
        if callable(close):
            close()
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
    result = {"schema": "rl-online-fresh-process-restore-v1", "phase": "restore_only",
        "step": 2, "world_size": 8, "actual_model_parameter_count": parameter_count,
        "policy_head_sha256": restored_head, "policy_head":restored_structured_head,
        "step2_checkpoint_manifest_sha256": installs[0]["manifest_sha256"],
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


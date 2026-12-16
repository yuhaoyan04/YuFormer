"""Full-size native three-phase HSDP 2x4 online diagnostic candidate.

The sealed recipe remains exactly two updates: fresh performs update 1 and
writes a durable prefix; continue restores its full state and performs update
2; restore loads the step-2 state in a third fresh torchrun without rollout or
update. The wrapper changes only the local outer-loop predicate in fresh; it
does not mutate the sealed Trainer config or its horizon. No production claim.
"""
from __future__ import annotations

import math

import hashlib
import json
import os
from pathlib import Path
import stat

_PREFIX_SCHEMA = "rl-full152-online-prefix-step1-v2"
_STEP2_SCHEMA = "rl-full152-online-diagnostic-v2"
_WORLD = 8
_HORIZON = 2
_EXPECTED_FULL_PARAMETERS = 1_516_600_064


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def intent_for_phase(phase: str) -> str:
    intents = {"fresh": "new_run", "continue": "same_run_resume",
               "restore": "same_run_resume"}
    if phase not in intents:
        raise ValueError("E_ONLINE_DIAGNOSTIC_PHASE")
    return intents[phase]


def _read_bounded_json(path: str | Path, limit=65536):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError("E_PHASE_RECEIPT_FILE")
        raw = bytearray()
        while len(raw) <= limit:
            block = os.read(fd, min(4096, limit + 1 - len(raw)))
            if not block:
                break
            raw.extend(block)
        after = os.fstat(fd)
        ident = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns, x.st_ctime_ns)
        if len(raw) != before.st_size or ident(before) != ident(after):
            raise ValueError("E_PHASE_RECEIPT_CHANGED")
    finally:
        os.close(fd)
    value = json.loads(raw)
    if type(value) is not dict or _canonical(value) + b"\n" != bytes(raw):
        raise ValueError("E_PHASE_RECEIPT_NONCANONICAL")
    return value, bytes(raw)


def _write_once(path: str | Path, value: dict) -> str:
    path = Path(path)
    raw = _canonical(value) + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(fd)
    parent_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                        | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)
    return _sha(raw)


def _phase_receipt_digest(path: str | Path) -> str:
    _, raw = _read_bounded_json(path)
    return _sha(raw)


def _valid_dispatch_filter_counts(value):
    keys = {"window_id", "window_state", "candidate_groups", "accepted_groups",
        "replacement_requests", "filtered_low_spread", "numeric_invalid",
        "dispositions", "counts_source"}
    if type(value) is not dict or set(value) != keys:
        return False
    counts = value["dispositions"]
    allowed = {"WINDOW_RESERVED", "FILTERED_LOW_SPREAD", "NUMERIC_INVALID"}
    if (type(counts) is not dict or not counts or set(counts) - allowed
            or any(type(name) is not str or type(n) is not int or n < 0
                   for name, n in counts.items())):
        return False
    accepted = value["accepted_groups"]
    replacements = value["replacement_requests"]
    candidates = value["candidate_groups"]
    if (type(value["window_id"]) is not str or not value["window_id"]
            or value["window_state"] != "DURABLE_COMMITTED"
            or any(type(n) is not int for n in (accepted, replacements, candidates,
                value["filtered_low_spread"], value["numeric_invalid"]))
            or accepted != _WORLD or replacements < 0 or candidates != accepted + replacements
            or value["filtered_low_spread"] != counts.get("FILTERED_LOW_SPREAD", 0)
            or value["numeric_invalid"] != counts.get("NUMERIC_INVALID", 0)
            or counts.get("WINDOW_RESERVED", 0) != _WORLD
            or sum(counts.values()) != candidates
            or sum(n for name, n in counts.items() if name != "WINDOW_RESERVED") != replacements
            or value["counts_source"] != "schema4-dispatch_groups-and-window"):
        return False
    return True


def _recipe_binding(config, trainer):
    from yuformer_rl_ext.rl_dcp_recipe import _typed_config_identity
    if config.training.steps != _HORIZON:
        raise ValueError("E_SEALED_TRAINING_HORIZON")
    inner_optimizers = getattr(getattr(trainer, "optimizers", None), "optimizers", None)
    if type(inner_optimizers) is not list or not inner_optimizers:
        raise ValueError("E_LIVE_OPTIMIZER_CONTAINER")
    optimizer_kinds = {type(optimizer).__name__ for optimizer in inner_optimizers}
    if optimizer_kinds != {"AdamW"}:
        raise ValueError("E_LIVE_OPTIMIZER_KIND")
    weight_decays = []
    for optimizer in inner_optimizers:
        groups = getattr(optimizer, "param_groups", None)
        if type(groups) is not list or not groups:
            raise ValueError("E_LIVE_OPTIMIZER_GROUPS")
        for group in groups:
            value = group.get("weight_decay") if type(group) is dict else None
            if (type(value) not in (int, float) or value != 0.0):
                raise ValueError("E_LIVE_WEIGHT_DECAY")
            weight_decays.append(float(value))
    identity = {
        "run_origin_identity_sha256": config.run_origin_identity_sha256,
        "source_attestation_sha256": config.window_source_identity,
        "rl_identity": config.rl_identity,
        "dcp_checkpoint_contract_sha256": config.checkpoint.dcp_checkpoint_contract_sha256,
        "training_steps": config.training.steps,
        "typed_training_config": _typed_config_identity(config.training),
        "typed_optimizer_config": _typed_config_identity(config.optimizer),
        "typed_lr_scheduler_config": _typed_config_identity(config.lr_scheduler),
        "local_batch_size": config.training.local_batch_size,
        "global_batch_size": config.training.global_batch_size,
        "seq_len": config.training.seq_len,
        "optimizer_kind": sorted(optimizer_kinds),
        "weight_decay_by_group": weight_decays,
        "typed_rl_identity_sha256": config.rl_identity,
        "objective": {"clip_low": config.action_objective.clip_low,
                      "clip_high": config.action_objective.clip_high,
                      "kl_beta": config.action_objective.kl_beta},
        "parallelism": {"replicate": config.parallelism.data_parallel_replicate_degree,
                        "shard": config.parallelism.data_parallel_shard_degree},
    }
    if (identity["training_steps"] != 2
            or identity["parallelism"] != {"replicate": 2, "shard": 4}
            or identity["objective"]["kl_beta"] != 0.0
            or not identity["weight_decay_by_group"]
            or any(value != 0.0 for value in identity["weight_decay_by_group"])
            or any(type(identity[k]) is not str or not identity[k] for k in
                   ("run_origin_identity_sha256", "source_attestation_sha256",
                    "rl_identity", "dcp_checkpoint_contract_sha256"))):
        raise ValueError("E_RECIPE_IDENTITY_OR_TOPOLOGY")
    return identity, _sha(_canonical(identity))


def _valid_behavior_logp_parity(value):
    keys = {"per_rank_max_abs", "per_rank_mean_abs", "max_abs", "mean_abs"}
    if type(value) is not dict or set(value) != keys:
        return False
    maxima, means = value["per_rank_max_abs"], value["per_rank_mean_abs"]
    if type(maxima) is not list or type(means) is not list or len(maxima) != _WORLD or len(means) != _WORLD:
        return False
    numbers = maxima + means + [value["max_abs"], value["mean_abs"]]
    if any(type(item) not in (int, float) or not math.isfinite(float(item)) or item < 0
           for item in numbers):
        return False
    expected_max, expected_mean = max(maxima), sum(means) / _WORLD
    return (expected_max <= 0.05
            and all(mean <= 0.01 and mean <= maximum for mean, maximum in zip(means, maxima))
            and expected_mean <= 0.01
            and math.isclose(value["max_abs"], expected_max, rel_tol=0.0, abs_tol=1e-12)
            and math.isclose(value["mean_abs"], expected_mean, rel_tol=0.0, abs_tol=1e-12))


def _validated_action_counter_rows(values, *, greater_than=None, equals=None):
    if (type(values) is not list or len(values) != _WORLD
            or any(type(value) is not int or value <= 0 for value in values)
            or len(set(values)) != 1):
        raise ValueError("E_ACTION_COUNTER_ROWS")
    value = values[0]
    if greater_than is not None and (type(greater_than) is not int or value <= greater_than):
        raise ValueError("E_ACTION_COUNTER_NOT_ADVANCED")
    if equals is not None and (type(equals) is not int or value != equals):
        raise ValueError("E_ACTION_COUNTER_NOT_RESTORED")
    return value


def _prefix_document(value, *, run_root):
    keys = {
        "schema", "phase", "step", "fixed_horizon", "world_size", "run_root",
        "origin_manifest_sha256", "recipe_identity", "recipe_identity_sha256",
        "baseline_policy_head", "policy_head", "policy_head_sha256", "step1_manifest_sha256",
        "worker_process_identities", "trainer_step", "scheduler_clock",
        "optimizer_clock_validated", "action_tokens_seen_global",
        "actual_model_parameter_count", "data_cursor",
        "updates_in_phase", "rollout_groups_per_rank", "dispatch_filter_counts",
        "behavior_logp_parity", "formal_release",
    }
    if type(value) is not dict or set(value) != keys:
        raise ValueError("E_STEP1_PREFIX_KEYS")
    if (value["schema"] != _PREFIX_SCHEMA or value["phase"] != "fresh_step1"
            or type(value["step"]) is not int
            or value["step"] != 1 or value["fixed_horizon"] != 2 or value["world_size"] != 8
            or type(value["fixed_horizon"]) is not int or type(value["world_size"]) is not int
            or value["run_root"] != str(Path(run_root))
            or type(value["trainer_step"]) is not int or type(value["scheduler_clock"]) is not int
            or value["trainer_step"] != 1 or value["scheduler_clock"] != 1
            or value["optimizer_clock_validated"] is not True
            or type(value["action_tokens_seen_global"]) is not int
            or value["action_tokens_seen_global"] <= 0
            or type(value["actual_model_parameter_count"]) is not int
            or value["actual_model_parameter_count"] != _EXPECTED_FULL_PARAMETERS
            or value["data_cursor"] != {"dispatch_next_update": 1, "version": 1,
                                        "dcp_durable_step": 1, "bridge_state": "ACTIVE"}
            or type(value["updates_in_phase"]) is not int or value["updates_in_phase"] != 1
            or type(value["rollout_groups_per_rank"]) is not int
            or value["rollout_groups_per_rank"] != 1
            or not _valid_dispatch_filter_counts(value["dispatch_filter_counts"])
            or not _valid_behavior_logp_parity(value["behavior_logp_parity"])
            or value["formal_release"] is not False):
        raise ValueError("E_STEP1_PREFIX_CLOCK_OR_STATUS")
    for name in ("origin_manifest_sha256", "recipe_identity_sha256",
                 "policy_head_sha256", "step1_manifest_sha256"):
        item = value[name]
        if type(item) is not str or len(item) != 64 or any(ch not in "0123456789abcdef" for ch in item):
            raise ValueError("E_STEP1_PREFIX_IDENTITY")
    if (type(value["recipe_identity"]) is not dict
            or _sha(_canonical(value["recipe_identity"])) != value["recipe_identity_sha256"]
            or not _policy_update_advanced(value["baseline_policy_head"], value["policy_head"])
            or value["baseline_policy_head"].get("policy_revision") != 0
            or value["policy_head"].get("policy_revision") != 1
            or value["policy_head"].get("policy_head_sha256") != value["policy_head_sha256"]):
        raise ValueError("E_STEP1_PREFIX_RECIPE_OR_HEAD")
    processes = value["worker_process_identities"]
    if (type(processes) is not list or len(processes) != _WORLD
            or any(type(x) is not dict or set(x) != {"pid", "start_ticks"}
                   or type(x["pid"]) is not int or x["pid"] <= 0
                   or type(x["start_ticks"]) is not int or x["start_ticks"] < 0 for x in processes)
            or len({(x["pid"], x["start_ticks"]) for x in processes}) != _WORLD):
        raise ValueError("E_STEP1_PREFIX_PROCESS_ROSTER")
    return value


def _make_step1_prefix(*, run_root, origin_manifest_sha256, recipe_identity,
        recipe_identity_sha256, baseline_policy_head, policy_head, step1_manifest_sha256,
        worker_process_identities, trainer_step, scheduler_clock, action_tokens_seen_global,
        actual_model_parameter_count, dispatch_filter_counts, behavior_logp_parity):
    value = {
        "schema": _PREFIX_SCHEMA, "phase": "fresh_step1", "step": 1,
        "fixed_horizon": 2, "world_size": _WORLD, "run_root": str(Path(run_root)),
        "origin_manifest_sha256": origin_manifest_sha256,
        "recipe_identity": recipe_identity, "recipe_identity_sha256": recipe_identity_sha256,
        "baseline_policy_head": baseline_policy_head, "policy_head": policy_head,
        "policy_head_sha256": policy_head["policy_head_sha256"],
        "step1_manifest_sha256": step1_manifest_sha256,
        "worker_process_identities": worker_process_identities,
        "trainer_step": trainer_step, "scheduler_clock": scheduler_clock,
        "optimizer_clock_validated": True,
        "action_tokens_seen_global": action_tokens_seen_global,
        "actual_model_parameter_count": actual_model_parameter_count,
        "data_cursor": {"dispatch_next_update": 1, "version": 1,
                        "dcp_durable_step": 1, "bridge_state": "ACTIVE"},
        "updates_in_phase": 1, "rollout_groups_per_rank": 1,
        "dispatch_filter_counts": dispatch_filter_counts,
        "behavior_logp_parity": behavior_logp_parity, "formal_release": False,
    }
    return _prefix_document(value, run_root=run_root)


def read_step1_prefix(path: str | Path, *, run_root: str):
    prefix, raw = _read_bounded_json(path)
    _prefix_document(prefix, run_root=run_root)
    return prefix, _sha(raw)


def validate_step2_result(prefix, prefix_sha, step2):
    required = {
        "schema", "phase", "step", "world_size", "replicate_degree", "shard_degree",
        "actual_model_parameter_count", "step1_prefix_sha256", "step1_manifest_sha256",
        "step2_checkpoint_manifest_sha256", "recipe_identity", "recipe_identity_sha256",
        "policy_head", "policy_head_sha256", "pre_continue_policy_head",
        "worker_process_identities", "checked_grpo_groups", "checked_nonzero_advantage_groups",
        "dispatch_filter_counts", "weight_decay_by_group", "scheduler_clock",
        "behavior_logp_parity", "action_tokens_seen_global",
        "reference_kl_mode", "optimizer_updates_in_phase",
        "rollout_groups_in_phase", "optimizer_scheduler_clock_validated", "formal_release",
    }
    workers = step2.get("worker_process_identities") if type(step2) is dict else None
    worker_ids = ([(x.get("pid"), x.get("start_ticks")) for x in workers]
                  if type(workers) is list and all(type(x) is dict for x in workers) else [])
    if (type(step2) is not dict or set(step2) != required
            or step2.get("schema") != _STEP2_SCHEMA
            or step2.get("phase") != "continue"
            or type(step2.get("step")) is not int or step2.get("step") != 2
            or type(step2.get("world_size")) is not int
            or step2.get("world_size") != 8 or step2.get("formal_release") is not False
            or step2.get("step1_prefix_sha256") != prefix_sha
            or step2.get("step1_manifest_sha256") != prefix["step1_manifest_sha256"]
            or step2.get("recipe_identity_sha256") != prefix["recipe_identity_sha256"]
            or step2.get("recipe_identity") != prefix["recipe_identity"]
            or not _head_epoch_advanced(prefix["policy_head"], step2.get("pre_continue_policy_head"))
            or not _policy_update_advanced(step2.get("pre_continue_policy_head"),
                                          step2.get("policy_head"))
            or step2.get("pre_continue_policy_head", {}).get("policy_revision") != 1
            or step2.get("policy_head", {}).get("policy_revision") != 2
            or type(step2.get("actual_model_parameter_count")) is not int
            or step2.get("actual_model_parameter_count") != prefix["actual_model_parameter_count"]
            or type(step2.get("replicate_degree")) is not int or step2.get("replicate_degree") != 2
            or type(step2.get("shard_degree")) is not int or step2.get("shard_degree") != 4
            or type(step2.get("checked_grpo_groups")) is not int or step2.get("checked_grpo_groups") != 8
            or type(step2.get("checked_nonzero_advantage_groups")) is not int
            or step2.get("checked_nonzero_advantage_groups") != 8
            or not _valid_dispatch_filter_counts(step2.get("dispatch_filter_counts"))
            or type(step2.get("rollout_groups_in_phase")) is not int
            or step2.get("rollout_groups_in_phase") != 8
            or step2.get("weight_decay_by_group") != prefix["recipe_identity"].get("weight_decay_by_group")
            or type(step2.get("scheduler_clock")) is not int or step2.get("scheduler_clock") != 2
            or not _valid_behavior_logp_parity(step2.get("behavior_logp_parity"))
            or type(step2.get("action_tokens_seen_global")) is not int
            or step2["action_tokens_seen_global"] <= prefix["action_tokens_seen_global"]
            or step2.get("reference_kl_mode") != "DISABLED_KL_BETA_ZERO"
            or step2.get("optimizer_scheduler_clock_validated") is not True
            or type(step2.get("step2_checkpoint_manifest_sha256")) is not str
            or len(step2["step2_checkpoint_manifest_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in step2["step2_checkpoint_manifest_sha256"])
            or type(step2.get("policy_head")) is not dict
            or step2.get("policy_head_sha256") != step2["policy_head"].get("policy_head_sha256")
            or type(step2.get("optimizer_updates_in_phase")) is not int
            or step2.get("optimizer_updates_in_phase") != 1
            or type(workers) is not list or len(workers) != 8
            or any(type(pid) is not int or pid <= 0 or type(tick) is not int or tick < 0
                   for pid, tick in worker_ids)
            or len(set(worker_ids)) != 8
            or set(worker_ids).intersection(
                (x["pid"], x["start_ticks"]) for x in prefix["worker_process_identities"])):
        raise ValueError("E_STEP2_RESULT_PREFIX_BINDING")
    return step2


_HEAD_FIELDS = frozenset({"run_id", "trainer_incarnation", "journal_epoch",
    "policy_revision", "actor_weight_sha256", "model_config_sha256",
    "sampler_contract_sha256", "policy_head_sha256"})


def _make_step2_result(*, prefix, prefix_sha256, actual_model_parameter_count,
        step2_checkpoint_manifest_sha256, recipe_identity, recipe_identity_sha256,
        policy_head, pre_continue_policy_head, worker_process_identities,
        dispatch_filter_counts, behavior_logp_parity, weight_decay_by_group,
        scheduler_clock, action_tokens_seen_global):
    value = {
        "schema": _STEP2_SCHEMA, "phase": "continue", "step": 2,
        "world_size": _WORLD, "replicate_degree": 2, "shard_degree": 4,
        "actual_model_parameter_count": actual_model_parameter_count,
        "step1_prefix_sha256": prefix_sha256,
        "step1_manifest_sha256": prefix["step1_manifest_sha256"],
        "step2_checkpoint_manifest_sha256": step2_checkpoint_manifest_sha256,
        "recipe_identity": recipe_identity, "recipe_identity_sha256": recipe_identity_sha256,
        "policy_head": policy_head, "policy_head_sha256": policy_head["policy_head_sha256"],
        "pre_continue_policy_head": pre_continue_policy_head,
        "worker_process_identities": worker_process_identities,
        "checked_grpo_groups": _WORLD, "checked_nonzero_advantage_groups": _WORLD,
        "dispatch_filter_counts": dispatch_filter_counts,
        "behavior_logp_parity": behavior_logp_parity,
        "weight_decay_by_group": weight_decay_by_group,
        "scheduler_clock": scheduler_clock,
        "action_tokens_seen_global": action_tokens_seen_global,
        "reference_kl_mode": "DISABLED_KL_BETA_ZERO",
        "optimizer_updates_in_phase": 1, "rollout_groups_in_phase": _WORLD,
        "optimizer_scheduler_clock_validated": True, "formal_release": False,
    }
    return validate_step2_result(prefix, prefix_sha256, value)


def _valid_policy_head(head):
    from yuformer_rl.durable_rollouts import digest
    if type(head) is not dict or set(head) != _HEAD_FIELDS:
        return False
    if (any(type(head.get(name)) is not str or not head[name] for name in
            ("run_id", "trainer_incarnation"))
            or type(head.get("journal_epoch")) is not int or head["journal_epoch"] < 0
            or type(head.get("policy_revision")) is not int or head["policy_revision"] < 0):
        return False
    for name in ("actor_weight_sha256", "model_config_sha256", "sampler_contract_sha256",
                 "policy_head_sha256"):
        value = head.get(name)
        if (type(value) is not str or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)):
            return False
    return digest({key: head[key] for key in _HEAD_FIELDS - {"policy_head_sha256"}}) == head["policy_head_sha256"]


def _head_epoch_advanced(previous, current):
    try:
        _same_head(previous, current)
        return True
    except Exception:
        return False


def _policy_update_advanced(previous, current):
    if not _valid_policy_head(previous) or not _valid_policy_head(current):
        return False
    stable = ("run_id", "trainer_incarnation", "journal_epoch",
              "model_config_sha256", "sampler_contract_sha256")
    return (all(previous[name] == current[name] for name in stable)
            and current["policy_revision"] == previous["policy_revision"] + 1
            and current["actor_weight_sha256"] != previous["actor_weight_sha256"])


def _validate_training_clock(trainer, expected_step):
    schedulers = getattr(trainer, "lr_schedulers", None)
    if schedulers is None:
        raise ValueError("E_LR_SCHEDULER_MISSING")
    state = schedulers.state_dict()
    epoch = state.get("last_epoch") if type(state) is dict else None
    if type(epoch) is not int or epoch != expected_step:
        raise ValueError("E_LR_SCHEDULER_CLOCK")
    optimizers = getattr(trainer, "optimizers", None)
    validate = getattr(optimizers, "validate_rl_clock", None)
    if not callable(validate):
        raise ValueError("E_RL_OPTIMIZER_CLOCK_VALIDATOR_MISSING")
    validate(epoch)
    return epoch


def _restored_journal(trainer):
    dataloader = trainer.dataloader
    return (getattr(dataloader, "journal", None)
            or getattr(dataloader, "_resume_journal", None))


def _same_head(previous, current):
    from yuformer_rl_ext.rl_online_gpu_worker import _verify_restored_policy_head
    return _verify_restored_policy_head(previous, current)


def _collective_check(trainer, local_ok, code):
    import torch
    import torch.distributed as dist
    vote = torch.tensor([int(bool(local_ok))], dtype=torch.int32, device=trainer.device)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN)
    if int(vote.item()) != 1:
        trainer._rl_terminal = True
        raise RuntimeError(code)


def _process_roster():
    from yuformer_rl_ext.rl_online_gpu_worker import _allrank_value, _process_identity
    return _allrank_value(_process_identity())


def _roster_ok(current, previous=()):
    values = {(x.get("pid"), x.get("start_ticks")) for x in current}
    old = {(x.get("pid"), x.get("start_ticks")) for x in previous}
    return (len(current) == _WORLD and len(values) == _WORLD and not values.intersection(old)
            and all(type(pid) is int and pid > 0 and type(tick) is int and tick >= 0
                    for pid, tick in values))


def _setup(*, build_config, build_origin, make_trainer, origin_kwargs,
           config_kwargs, model_config_path, run_intent):
    import torch.distributed as dist
    from yuformer_rl_ext.rl_config_seal import verify_builder_entry_seal
    from yuformer_rl_ext.full152_native_profile import check_full152_live_model
    origin = build_origin(run_intent=run_intent, **origin_kwargs)
    config = build_config(origin=origin, run_intent=run_intent, **config_kwargs)
    if not verify_builder_entry_seal(config) or config.training.steps != 2:
        raise ValueError("E_BUILDER_SEAL_OR_HORIZON")
    trainer = make_trainer(config)
    try:
        group_ready = dist.is_initialized() and dist.get_world_size() == _WORLD
    except BaseException as exc:
        _close(trainer, None, primary_exception=exc, close_pool=False)
        raise
    if not group_ready:
        error = RuntimeError("E_ACTUAL_DP8_REQUIRED")
        _close(trainer, None, primary_exception=error, close_pool=False)
        raise error
    model_error = None
    params = None
    try:
        params = check_full152_live_model(
            trainer, model_config_path,
            expected_effective_model_config_sha256=config_kwargs["expected_effective_model_config_sha256"],
        )
        if params != _EXPECTED_FULL_PARAMETERS:
            raise ValueError("E_EXPECTED_FULL152_MODEL_PARAMETER_COUNT")
    except BaseException as exc:
        model_error = exc
    try:
        _collective_check(trainer, model_error is None, "E_SETUP_FULL152_MODEL")
    except BaseException as vote_error:
        primary = model_error or vote_error
        _close(trainer, None, primary_exception=primary)
        raise primary
    recipe_error = None
    recipe = recipe_sha = None
    try:
        recipe, recipe_sha = _recipe_binding(config, trainer)
    except BaseException as exc:
        recipe_error = exc
    try:
        _collective_check(trainer, recipe_error is None, "E_SETUP_RECIPE_BINDING")
    except BaseException as vote_error:
        primary = recipe_error or vote_error
        _close(trainer, None, primary_exception=primary)
        raise primary
    return origin, config, trainer, params, recipe, recipe_sha


def _phase_observations(trainer, phase, expected_step, install_start,
                        candidate_start, grpo_start, expected_before_head=None):
    import torch.distributed as dist
    from yuformer_rl_ext.rl_online_gpu_worker import _allrank_trace, _allrank_value, _rankzero_trace
    from yuformer_rl_ext.full152_native_callbacks import (
        candidate_events, dispatch_filter_summary, grouped_advantage_events, install_events)
    journal = getattr(trainer.dataloader, "journal", None)
    ok = trainer.step == expected_step and journal is not None
    try:
        scheduler_clock = _validate_training_clock(trainer, expected_step)
    except Exception:
        scheduler_clock = None
        ok = False
    head = None
    try:
        if journal is not None:
            ok = ok and (journal.meta("dispatch_next_update") == expected_step
                         and journal.meta("version") == expected_step
                         and journal.meta("dcp_durable_step") == expected_step
                         and journal.meta("dcp_bridge_state") == "ACTIVE")
            if ok:
                head = journal.sampler_policy_head()
                if expected_before_head is not None and not _policy_update_advanced(expected_before_head, head):
                    ok = False
    except Exception:
        ok = False
    rank_heads = _allrank_value(head)
    ok = (ok and type(rank_heads) is list and len(rank_heads) == _WORLD
          and all(value == head for value in rank_heads))
    installs = _rankzero_trace(install_events, install_start)
    wanted = [0, 1] if phase == "fresh" else [1, 2]
    if dist.get_rank() == 0:
        ok = ok and [item.get("step") for item in installs] == wanted
        ok = ok and all(item.get("acknowledged_workers") == ["rl-online-diagnostic-worker"]
                        for item in installs)
    candidates = _rankzero_trace(candidate_events, candidate_start)
    packet = [None]
    if dist.get_rank() == 0:
        try:
            packet[0] = {"summary": dispatch_filter_summary(candidates), "error": None}
        except BaseException as exc:
            packet[0] = {"summary": None, "error": type(exc).__name__}
    dist.broadcast_object_list(packet, src=0)
    filter_payload = packet[0]
    filter_summary = (filter_payload.get("summary") if type(filter_payload) is dict else None)
    filter_ok = (type(filter_payload) is dict and filter_payload.get("error") is None
        and _valid_dispatch_filter_counts(filter_summary))
    _collective_check(trainer, filter_ok, "E_FULL152_FILTER_RECEIPT")
    grouped = _allrank_trace(grouped_advantage_events, grpo_start)
    expected_index = 0 if phase == "fresh" else 1
    if dist.get_rank() == 0:
        ok = ok and bool(candidates) and all(x.get("update_index") == expected_index for x in candidates)
        ok = ok and type(filter_summary) is dict and filter_summary.get("accepted_groups") == _WORLD
    parity_rows = [rows[0] for rows in grouped if len(rows) == 1]
    per_rank_max, per_rank_mean = [], []
    for row in parity_rows:
        maximum = row.get("behavior_logp_max_abs_error")
        mean = row.get("behavior_logp_mean_abs_error")
        good = (type(maximum) in (int, float) and math.isfinite(maximum)
                and type(mean) in (int, float) and math.isfinite(mean))
        per_rank_max.append(float(maximum) if good else float("inf"))
        per_rank_mean.append(float(mean) if good else float("inf"))
    parity_summary = {
        "per_rank_max_abs": per_rank_max,
        "per_rank_mean_abs": per_rank_mean,
        "max_abs": max(per_rank_max, default=float("inf")),
        "mean_abs": (sum(per_rank_mean) / len(per_rank_mean)
                     if len(per_rank_mean) == _WORLD else float("inf")),
    }
    parity_ok = (len(parity_rows) == _WORLD
        and all(value <= 0.05 for value in per_rank_max)
        and all(value <= 0.01 for value in per_rank_mean)
        and parity_summary["max_abs"] <= 0.05 and parity_summary["mean_abs"] <= 0.01)
    ok = ok and parity_ok and len(grouped) == _WORLD and all(
        len(rows) == 1 and len(set(rows[0].get("rewards", ()))) == 2
        and rows[0].get("reward_variance", 0.0) > 0.0
        and rows[0].get("nonzero_advantage_count") == 2
        and len(rows[0].get("advantages", ())) == 2
        and all(type(v) in (int, float) and v != 0.0 for v in rows[0]["advantages"])
        for rows in grouped)
    _collective_check(trainer, ok, f"E_{phase.upper()}_UPDATE_CONTRACT")
    return journal, installs, head, scheduler_clock, filter_summary, parity_summary


def _cleanup_exception_type_chain(error):
    """Return exception class names only; cleanup messages may contain private paths."""
    names = []
    diagnostic = None
    seen = set()
    current = error
    for _ in range(4):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        name = type(current).__name__
        if (not name.isascii() or not name.replace("_", "").isalnum()
                or len(name) > 64):
            name = "UnknownError"
        names.append(name)
        if diagnostic is None and getattr(current, 'cleanup_diagnostic', None) is not None:
            from yuformer_rl.schema4_sampler_pool import validate_pool_cleanup_diagnostic
            try:
                diagnostic = validate_pool_cleanup_diagnostic(current.cleanup_diagnostic)
            except (TypeError, ValueError):
                diagnostic = {'schema': 'invalid-cleanup-diagnostic-redacted'}
        # Implicit context often points back to the phase failure being
        # preserved. Only an explicit cause belongs to the cleanup failure.
        current = getattr(current, "__cause__", None)
    detail = "<-".join(names) or "UnknownError"
    if diagnostic is not None:
        import json
        detail += "|cleanup=" + json.dumps(diagnostic, sort_keys=True, separators=(',', ':'))
    return detail


def _close(trainer, journal, *, primary_exception=None, close_pool=True):
    """Close pool/journal and trainer, preserving a prior phase failure."""
    errors = []
    if journal is None:
        try:
            dataloader = getattr(trainer, "dataloader", None)
            journal = (getattr(dataloader, "journal", None)
                       or getattr(dataloader, "_resume_journal", None))
        except BaseException as exc:
            errors.append(exc)
    if journal is not None:
        try:
            if close_pool:
                from yuformer_rl_ext.full152_native_callbacks import close_rankzero_pool
                close_rankzero_pool(trainer=trainer, journal=journal)
            else:
                journal.close()
        except BaseException as exc:
            errors.append(exc)
    try:
        close = getattr(trainer, "close", None)
        if callable(close):
            close()
    except BaseException as exc:
        errors.append(exc)
    if not errors:
        return
    details = [_cleanup_exception_type_chain(error) for error in errors]
    if primary_exception is not None:
        add_note = getattr(primary_exception, "add_note", None)
        if callable(add_note):
            for detail in details:
                try:
                    add_note("phase cleanup raised " + detail)
                except BaseException:
                    pass
        return
    failure = RuntimeError("phase cleanup failed: " + ";".join(details))
    from yuformer_rl.schema4_sampler_pool import validate_pool_cleanup_diagnostic
    diagnostics = []
    for error in errors:
        if getattr(error, 'cleanup_diagnostic', None) is not None:
            try:
                diagnostics.append(validate_pool_cleanup_diagnostic(error.cleanup_diagnostic))
            except (TypeError, ValueError):
                pass
    failure.cleanup_diagnostics = tuple(diagnostics)
    raise failure from None


def run_fresh_step1(*, build_config, build_origin, make_trainer, origin_kwargs,
        config_kwargs, model_config_path, run_root, prefix_path):
    import torch.distributed as dist
    from yuformer_rl_ext.rl_online_gpu_worker import _allrank_value, _allrank_trace, _rankzero_trace
    from yuformer_rl_ext.full152_native_callbacks import (
        candidate_events, grouped_advantage_events, install_events)
    origin, config, trainer, params, recipe, recipe_sha = _setup(
        build_config=build_config, build_origin=build_origin, make_trainer=make_trainer,
        origin_kwargs=origin_kwargs, config_kwargs=config_kwargs,
        model_config_path=model_config_path, run_intent="new_run")
    try:
        _collective_check(trainer, config.checkpoint.run_intent == "new_run", "E_FRESH_RUN_INTENT")
        i0, c0, g0 = len(install_events()), len(candidate_events()), len(grouped_advantage_events())
        native = trainer.should_continue_training
        baseline_head = {"value": None}
        def stop_after_first_durable_update():
            # The config and sealed scheduler remain horizon 2; stop in the normal
            # native loop only once completed step 1 has returned to the condition.
            from yuformer_rl_ext.rl_online_gpu_worker import _allrank_value
            steps = _allrank_value(trainer.step)
            _collective_check(trainer, type(steps) is list and len(steps) == _WORLD
                              and all(type(step) is int and step == trainer.step for step in steps),
                              "E_FRESH_TRAINER_STEP_DIVERGED")
            if trainer.step >= 1:
                return False
            ready = native()
            _collective_check(trainer, ready is True, "E_FRESH_FIRST_WINDOW_NOT_READY")
            if ready is True:
                head = None
                try:
                    journal_before_update = _restored_journal(trainer)
                    head = None if journal_before_update is None else journal_before_update.sampler_policy_head()
                except Exception:
                    pass
                heads = _allrank_value(head)
                ok = (type(heads) is list and len(heads) == _WORLD
                      and all(value == head for value in heads) and _valid_policy_head(head))
                _collective_check(trainer, ok, "E_STEP0_POLICY_HEAD_INVALID")
                baseline_head["value"] = head
            return ready
        trainer.should_continue_training = stop_after_first_durable_update
    except BaseException as exc:
        _close(trainer, None, primary_exception=exc)
        raise
    journal = None
    primary_exception = None
    try:
        trainer.train()
        journal, installs, head, scheduler_clock, filter_counts, logp_parity = _phase_observations(
            trainer, "fresh", 1, i0, c0, g0,
            expected_before_head=baseline_head["value"])
        action_values = _allrank_value(getattr(trainer, "_rl_action_tokens_seen_global", None))
        action_valid = True
        try:
            action_tokens_seen = _validated_action_counter_rows(action_values)
        except Exception:
            action_valid = False
            action_tokens_seen = 0
        _collective_check(trainer, action_valid, "E_STEP1_ACTION_COUNTER_DIVERGED")
        if not head or installs[-1].get("step") != 1:
            raise RuntimeError("E_STEP1_NOT_DURABLY_INSTALLED")
        processes = _process_roster()
        _collective_check(trainer, _roster_ok(processes), "E_FRESH_PROCESS_ROSTER")
        prefix = _make_step1_prefix(
            run_root=run_root, origin_manifest_sha256=origin.manifest.sha256,
            recipe_identity=recipe, recipe_identity_sha256=recipe_sha,
            baseline_policy_head=baseline_head["value"], policy_head=head,
            step1_manifest_sha256=installs[-1]["manifest_sha256"],
            worker_process_identities=processes, trainer_step=trainer.step,
            scheduler_clock=scheduler_clock, action_tokens_seen_global=action_tokens_seen,
            actual_model_parameter_count=params, dispatch_filter_counts=filter_counts,
            behavior_logp_parity=logp_parity,
        )
        _write_once(prefix_path, prefix) if dist.get_rank() == 0 else None
        dist.barrier()
        return prefix
    except BaseException as exc:
        primary_exception = exc
        raise
    finally:
        _close(trainer, journal, primary_exception=primary_exception)


def run_continue_step1_to_step2(*, build_config, build_origin, make_trainer,
        origin_kwargs, config_kwargs, model_config_path, run_root, prefix_path,
        result_path):
    import torch.distributed as dist
    from yuformer_rl_ext.rl_online_gpu_worker import _allrank_value, _allrank_trace, _rankzero_trace
    from yuformer_rl_ext.full152_native_callbacks import (
        candidate_events, grouped_advantage_events, install_events)
    prefix, prefix_sha = read_step1_prefix(prefix_path, run_root=run_root)
    origin, config, trainer, params, recipe, recipe_sha = _setup(
        build_config=build_config, build_origin=build_origin, make_trainer=make_trainer,
        origin_kwargs=origin_kwargs, config_kwargs=config_kwargs,
        model_config_path=model_config_path, run_intent="same_run_resume")
    try:
        _collective_check(trainer,
            config.checkpoint.run_intent == "same_run_resume"
            and origin.manifest.sha256 == prefix["origin_manifest_sha256"]
            and recipe_sha == prefix["recipe_identity_sha256"]
            and recipe == prefix["recipe_identity"]
            and params == prefix["actual_model_parameter_count"],
            "E_RESUME_RECIPE_OR_ORIGIN_BINDING")
        prior_processes = prefix["worker_process_identities"]
        processes = _process_roster()
        _collective_check(trainer, _roster_ok(processes, prior_processes), "E_CONTINUE_PROCESS_NOT_FRESH")
        i0, c0, g0 = len(install_events()), len(candidate_events()), len(grouped_advantage_events())
        native = trainer.should_continue_training
        load_state = {"calls": 0, "checked": False, "scheduler_clock": None}
        resumed_head = {"value": None}
        checkpointer = getattr(trainer, "checkpointer", None)
        native_load = getattr(checkpointer, "load", None)
        _collective_check(trainer, callable(native_load), "E_NATIVE_CHECKPOINTER_LOAD_MISSING")
        def load_then_verify_step1(*args, **kwargs):
            loaded = native_load(*args, **kwargs)
            load_state["calls"] += 1
            local_ok = loaded is True and load_state["calls"] == 1
            journal = _restored_journal(trainer)
            head = None
            try:
                if (trainer.step != 1 or journal is None
                        or journal.meta("dispatch_next_update") != 1
                        or journal.meta("version") != 1
                        or journal.meta("dcp_durable_step") != 1
                        or journal.meta("dcp_bridge_state") != "ACTIVE"
                        or trainer._rl_action_tokens_seen_global != prefix["action_tokens_seen_global"]):
                    local_ok = False
                clock = _validate_training_clock(trainer, 1)
                head = None if journal is None else journal.sampler_policy_head()
                resumed_head["value"] = _same_head(prefix["policy_head"], head)
                load_state["scheduler_clock"] = clock
            except Exception:
                local_ok = False
            from yuformer_rl_ext.rl_online_gpu_worker import _allrank_value
            heads = _allrank_value(head)
            if type(heads) is not list or len(heads) != _WORLD or any(item != head for item in heads):
                local_ok = False
            _collective_check(trainer, local_ok, "E_STEP1_STATE_CLOCK_CURSOR_OR_POLICY_MISMATCH")
            load_state["checked"] = True
            return loaded
        checkpointer.load = load_then_verify_step1
        def require_verified_load_then_continue():
            _collective_check(trainer, load_state["checked"], "E_NATIVE_LOAD_NOT_VERIFIED_BEFORE_LOOP")
            return native()
        trainer.should_continue_training = require_verified_load_then_continue
    except BaseException as exc:
        _close(trainer, None, primary_exception=exc)
        raise
    journal = None
    primary_exception = None
    try:
        trainer.train()
        if not load_state["checked"] or load_state["calls"] != 1:
            raise RuntimeError("E_CONTINUE_DID_NOT_VERIFY_ONE_NATIVE_LOAD")
        journal, installs, head, scheduler_clock, filter_counts, logp_parity = _phase_observations(
            trainer, "continue", 2, i0, c0, g0,
            expected_before_head=resumed_head["value"])
        if not head or installs[-1].get("step") != 2:
            raise RuntimeError("E_STEP2_CHECKPOINT_INSTALL_ACK")
        _collective_check(trainer, _roster_ok(processes, prior_processes), "E_CONTINUE_PROCESS_ROSTER")
        action_values = _allrank_value(getattr(trainer, "_rl_action_tokens_seen_global", None))
        action_valid = True
        try:
            action_tokens_seen = _validated_action_counter_rows(
                action_values, greater_than=prefix["action_tokens_seen_global"])
        except Exception:
            action_valid = False
            action_tokens_seen = 0
        _collective_check(trainer, action_valid, "E_STEP2_ACTION_COUNTER_DIVERGED_OR_NOT_ADVANCED")
        result = _make_step2_result(
            prefix=prefix, prefix_sha256=prefix_sha,
            actual_model_parameter_count=params,
            step2_checkpoint_manifest_sha256=installs[-1]["manifest_sha256"],
            recipe_identity=recipe, recipe_identity_sha256=recipe_sha,
            policy_head=head, pre_continue_policy_head=resumed_head["value"],
            worker_process_identities=processes,
            dispatch_filter_counts=filter_counts, behavior_logp_parity=logp_parity,
            weight_decay_by_group=recipe["weight_decay_by_group"],
            scheduler_clock=scheduler_clock, action_tokens_seen_global=action_tokens_seen,
        )
        if dist.get_rank() == 0:
            _write_once(result_path, result)
        dist.barrier()
        return result
    except BaseException as exc:
        primary_exception = exc
        raise
    finally:
        _close(trainer, journal, primary_exception=primary_exception)


def run_restore_step2(*, build_config, build_origin, make_trainer, origin_kwargs,
        config_kwargs, model_config_path, run_root, prefix_path, step2_result_path,
        restore_result_path):
    prefix, prefix_sha = read_step1_prefix(prefix_path, run_root=run_root)
    step2, _ = _read_bounded_json(step2_result_path)
    validate_step2_result(prefix, prefix_sha, step2)
    from yuformer_rl_ext.full152_native_worker import run_restore_only
    if (type(step2.get("worker_process_identities")) is not list
            or len(step2["worker_process_identities"]) != 8
            or type(step2.get("policy_head")) is not dict):
        raise ValueError("E_STEP2_RESULT_IDENTITY")
    result = run_restore_only(
        build_config=build_config, build_origin=build_origin, make_trainer=make_trainer,
        origin_kwargs=origin_kwargs, config_kwargs=config_kwargs,
        model_config_path=model_config_path, result_path=restore_result_path,
        prior_result_path=step2_result_path)
    prefix_ids = {(x["pid"], x["start_ticks"])
                  for x in prefix["worker_process_identities"]}
    step2_ids = {(x["pid"], x["start_ticks"])
                 for x in step2["worker_process_identities"]}
    restore_ids = {(x["pid"], x["start_ticks"])
                   for x in result["worker_process_identities"]}
    if prefix_ids.intersection(restore_ids) or step2_ids.intersection(restore_ids):
        raise ValueError("E_RESTORE_REUSED_PRIOR_PROCESS")
    return result

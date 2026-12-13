#!/usr/bin/env python3
"""Bounded, read-only JSON metadata collector. NOT_RUN in this source review."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import re
import stat
import sys
import time


PLAN_MAX_BYTES = 1 << 20
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
FORMAL_WAIT = "WAITING_FOR_ACTUAL_4K_COMPLETION"
STOPPED = "STOPPED_REQUIRES_DIAGNOSIS_NO_STAGE_GATE_BYPASS"
TERMINAL = "PASS_COMPLETE_4K_WSD_16K_64K_TRAINING_AND_ACTUAL_CAPABILITY_GATES"
STAGES = (16384, 65536)
SUITES = frozenset(("long_bpb", "short_core", "ruler", "long_qa_code"))
DOMAINS = ("academic", "books", "chinese", "code", "encyclopedia", "math",
           "multilingual", "qa", "web")
AGGREGATE_TAG = "validation_metrics/loss"
METRIC_TAGS = frozenset((AGGREGATE_TAG,) + tuple(
    "validation_metrics/domain/" + domain + "/loss" for domain in DOMAINS))
TOP_KEYS = frozenset(("schema_version", "collector_status", "captured_at_utc",
    "chain", "controller_binding", "identity_binding", "attempt", "stage",
    "observer_summaries", "native_evidence", "validation", "capability_record",
    "gaps", "read_accounting", "source_pins"))


class CollectorError(ValueError):
    """The exact plan or bounded evidence is missing or inconsistent."""


def need(condition, message):
    if not condition:
        raise CollectorError(message)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CollectorError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(value):
    raise CollectorError("non-finite JSON constant: " + value)


def _finite_float(value):
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise CollectorError("non-finite JSON number")
    return number


def _assert_output_safe(value):
    forbidden = {"owner", "lease", "lease_token", "control", "control_token"}
    if isinstance(value, dict):
        for key, child in value.items():
            need(isinstance(key, str) and key.lower() not in forbidden,
                 "output key outside public allowlist")
            _assert_output_safe(child)
    elif isinstance(value, list):
        for child in value:
            _assert_output_safe(child)


def parse_json(raw, *, max_depth, max_nodes):
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                           parse_constant=_reject_constant, parse_float=_finite_float)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise CollectorError("bounded JSON parse failed") from exc
    stack = [(value, 1)]
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        need(depth <= max_depth and count <= max_nodes, "JSON structural limit exceeded")
        if isinstance(node, dict):
            stack.extend((child, depth + 1) for child in node.values())
        elif isinstance(node, list):
            stack.extend((child, depth + 1) for child in node)
    return value


def _components(absolute_path):
    need(isinstance(absolute_path, str) and absolute_path.startswith("/"),
         "filesystem path must be absolute")
    parts = absolute_path.split("/")[1:]
    need(parts and all(part not in ("", ".", "..") for part in parts),
         "empty, dot, or parent path component rejected")
    return parts


def _open_parent(absolute_path):
    parts = _components(absolute_path)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open("/", flags)
    try:
        for component in parts[:-1]:
            child = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd, parts[-1]
    except BaseException:
        os.close(fd)
        raise


def _stat_signature(value):
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def stat_nofollow(absolute_path):
    parent_fd, name = _open_parent(absolute_path)
    fd = None
    try:
        fd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
        before = os.fstat(fd)
        value = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        after = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and _stat_signature(before) ==
             _stat_signature(after) == _stat_signature(value),
             "stat-only target changed or is not a regular file")
        return before
    finally:
        if fd is not None:
            os.close(fd)
        os.close(parent_fd)


class BoundedReader:
    def __init__(self, root, total_cap, *, plan_bytes=0):
        self.root = root.rstrip("/") or "/"
        self.total_cap = total_cap
        self.used = plan_bytes
        self.rows = []
        self.stat_by_id = {}
        need(plan_bytes <= total_cap, "plan already exceeds total read budget")

    def path_for(self, relative):
        need(isinstance(relative, str) and relative, "allowlist path required")
        parts = relative.split("/")
        need(not relative.startswith("/") and "\0" not in relative
             and all(part not in ("", ".", "..") for part in parts),
             "allowlist paths must stay beneath authorized_root")
        absolute = (self.root.rstrip("/") + "/" + relative) if self.root != "/" else "/" + relative
        _components(absolute)
        return absolute

    def read(self, entry, *, parse=False, max_depth=32, max_nodes=100000):
        path = self.path_for(entry["path"])
        cap = entry["max_bytes"]
        need(type(cap) is int and 0 <= cap, "per-file cap must be exact nonnegative int")
        parent_fd = None
        fd = None
        try:
            parent_fd, name = _open_parent(path)
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
            fd = os.open(name, flags, dir_fd=parent_fd)
            before = os.fstat(fd)
            need(stat.S_ISREG(before.st_mode), "allowlist target is not a regular file")
            if before.st_size > cap:
                raise CollectorError("allowlisted file exceeds per-file cap: " + entry["id"])
            if self.used + before.st_size > self.total_cap:
                raise CollectorError("total read budget would be exceeded")
            chunks = []
            total = 0
            # Read only the exact FD extent admitted by the preflight fstat.
            # Postflight identity/size checks reject growth without reading it.
            left = before.st_size
            while left:
                chunk = os.read(fd, min(left, 1 << 16))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                left -= len(chunk)
            raw = b"".join(chunks)
            after = os.fstat(fd)
            path_after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            need(_stat_signature(before) == _stat_signature(after) == _stat_signature(path_after),
                 "file changed or path was replaced during read")
            need(len(raw) == before.st_size, "short or changing file read")
            need(self.used + len(raw) <= self.total_cap,
                 "total read budget exceeded during read")
            self.used += len(raw)
            digest = sha_bytes(raw)
            expected = entry.get("expected_sha256")
            if expected is not None:
                need(isinstance(expected, str) and SHA256.fullmatch(expected) is not None,
                     "invalid expected SHA-256 in plan")
                need(digest == expected, "allowlisted SHA-256 mismatch: " + entry["id"])
            result = parse_json(raw, max_depth=max_depth, max_nodes=max_nodes) if parse else raw
            self.rows.append({"id": entry["id"], "bytes": len(raw), "sha256": digest})
            self.stat_by_id[entry["id"]] = _stat_signature(before)
            return result
        except FileNotFoundError:
            if entry.get("optional") is True:
                self.rows.append({"id": entry["id"], "missing": True})
                return None
            raise CollectorError("required allowlisted file is missing: " + entry["id"])
        finally:
            if fd is not None:
                os.close(fd)
            if parent_fd is not None:
                os.close(parent_fd)

    def stat(self, entry):
        try:
            path = self.path_for(entry["path"])
            value = stat_nofollow(path)
            self.stat_by_id[entry["id"]] = _stat_signature(value)
            row = {"id": entry["id"], "stat_only": True,
                   "stat": {"device": value.st_dev, "inode": value.st_ino,
                            "bytes": value.st_size, "mtime_ns": value.st_mtime_ns,
                            "ctime_ns": value.st_ctime_ns}}
            self.rows.append(row)
            return row["stat"]
        except FileNotFoundError:
            if entry.get("optional") is True:
                self.rows.append({"id": entry["id"], "stat_only": True, "missing": True})
                return None
            raise CollectorError("required stat-only file is missing: " + entry["id"])


def _read_entry(reader, entry, plan):
    if entry["kind"] == "stat_only":
        return reader.stat(entry)
    return reader.read(entry, parse=entry["kind"] == "json",
        max_depth=plan["max_json_depth"], max_nodes=plan["max_json_nodes"])


def _read_plan(path, expected_sha):
    need(isinstance(expected_sha, str) and SHA256.fullmatch(expected_sha) is not None,
         "--plan-sha256 is required")
    parent_fd, name = _open_parent(path)
    fd = None
    try:
        fd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_size <= PLAN_MAX_BYTES,
             "plan must be a bounded regular file")
        pieces = []
        # The plan is bounded before reading; consume only its admitted extent.
        remaining = before.st_size
        while remaining:
            piece = os.read(fd, min(remaining, 1 << 16))
            if not piece:
                break
            pieces.append(piece)
            remaining -= len(piece)
        raw = b"".join(pieces)
        after = os.fstat(fd)
        path_after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        need(_stat_signature(before) == _stat_signature(after) == _stat_signature(path_after),
             "plan changed while read")
        need(len(raw) == before.st_size and sha_bytes(raw) == expected_sha,
             "plan bytes or externally supplied plan pin mismatch")
        return parse_json(raw, max_depth=48, max_nodes=200000), len(raw)
    finally:
        if fd is not None:
            os.close(fd)
        os.close(parent_fd)


def _validate_plan(plan):
    need(isinstance(plan, dict) and plan.get("schema") == "bounded-stage-collector-plan-v1",
         "unsupported collector plan schema")
    need(isinstance(plan.get("authorized_root"), str)
         and plan["authorized_root"].startswith("/"), "absolute authorized_root required")
    _components(plan["authorized_root"])
    for name in ("max_total_read_bytes", "freshness_seconds", "observer_freshness_seconds",
                 "max_json_depth", "max_json_nodes"):
        need(type(plan.get(name)) is int and plan[name] > 0, "invalid plan limit: " + name)
    entries = plan.get("allowlist")
    need(isinstance(entries, list) and entries and len(entries) <= 512,
         "explicit bounded allowlist required (maximum 512 files)")
    by_id = {}
    paths = set()
    for entry in entries:
        need(isinstance(entry, dict), "allowlist row must be object")
        identifier, relative = entry.get("id"), entry.get("path")
        need(isinstance(identifier, str) and identifier and identifier not in by_id,
             "allowlist ids must be unique strings")
        need(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", identifier) is not None
             and not any(word in identifier.lower() for word in ("owner", "lease", "control", "token")),
             "allowlist id cannot become a sensitive output field")
        need(isinstance(relative, str) and relative not in paths,
             "allowlist paths must be unique")
        need(entry.get("kind") in ("json", "opaque_sha256_only", "stat_only"), "unsupported allowlist kind")
        need(type(entry.get("max_bytes")) is int and entry["max_bytes"] >= 0,
             "allowlist max_bytes must be exact nonnegative int")
        if entry.get("expected_sha256") is not None:
            need(isinstance(entry["expected_sha256"], str)
                 and SHA256.fullmatch(entry["expected_sha256"]) is not None,
                 "allowlist expected_sha256 malformed")
        by_id[identifier] = entry
        paths.add(relative)
    controller = plan.get("controller")
    need(isinstance(controller, dict), "controller binding required")
    for key in ("health_id", "config_id", "entry_source_id", "pipeline_source_id", "collector_source_id"):
        need(controller.get(key) in by_id, "controller file id missing from allowlist: " + key)
    need(by_id[controller["health_id"]].get("role") == "chain_health"
         and by_id[controller["config_id"]].get("role") == "opaque_config"
         and by_id[controller["entry_source_id"]].get("role") == "source_bytes"
         and by_id[controller["pipeline_source_id"]].get("role") == "source_bytes"
         and by_id[controller["collector_source_id"]].get("role") == "source_bytes",
         "controller plan file roles mismatch")
    need(isinstance(controller.get("entry_script_path"), str)
         and isinstance(controller.get("config_path"), str), "controller argv bindings required")
    need(type(controller.get("pid")) is int and controller["pid"] > 0
         and type(controller.get("start_ticks")) is int and controller["start_ticks"] > 0,
         "controller PID/start_ticks pin required")
    need(isinstance(controller.get("cmdline_sha256"), str)
         and SHA256.fullmatch(controller["cmdline_sha256"]) is not None,
         "controller cmdline SHA-256 required")
    expected_cfg = controller.get("config_sha256")
    need(isinstance(expected_cfg, str) and SHA256.fullmatch(expected_cfg) is not None,
         "externally pinned controller config SHA-256 required")
    need(controller["entry_script_path"] == os.path.join(plan["authorized_root"],
         by_id[controller["entry_source_id"]]["path"]),
         "entry argv path differs from its explicit allowlist row")
    need(controller["config_path"] == os.path.join(plan["authorized_root"],
         by_id[controller["config_id"]]["path"]),
         "config argv path differs from its explicit allowlist row")
    need(os.path.abspath(__file__) == os.path.join(plan["authorized_root"],
         by_id[controller["collector_source_id"]]["path"]),
         "collector source path differs from its exact allowlist row")
    need(by_id[controller["config_id"]].get("kind") == "opaque_sha256_only"
         and by_id[controller["config_id"]].get("expected_sha256") == expected_cfg,
         "controller config must be externally hash-pinned opaque bytes")
    sets = plan.get("read_sets")
    need(isinstance(sets, dict), "explicit conditional read_sets required")
    required_sets = {"always", "initializing", "formal_wait", "stage_16384",
                     "stage_65536", "stopped", "terminal"}
    need(required_sets <= set(sets), "plan lacks one or more exact lifecycle read_sets")
    for key, values in sets.items():
        need(isinstance(key, str) and isinstance(values, list)
             and len(values) == len(set(values)) and all(value in by_id for value in values),
             "read_set contains duplicate or unknown allowlist id")
    need("always" in sets and controller["health_id"] in sets["always"],
         "always read_set must include chain health")
    legal_roles = {"chain_health", "source_bytes", "opaque_config", "preparation", "run_identity",
        "attempt", "completion", "result", "accounting", "handoff", "audit", "long_observer_live",
        "validation_live", "native_4k_live", "native_admission_4k", "validation_receipt",
        "capability_admission", "checkpoint_artifact_stat"}
    need(all(entry.get("role") in legal_roles for entry in entries),
         "allowlist contains unsupported output role")
    opaque_roles = {"source_bytes", "opaque_config"}
    need(all(entry.get("kind") == ("opaque_sha256_only" if entry.get("role") in opaque_roles
             else "stat_only" if entry.get("role") == "checkpoint_artifact_stat" else "json")
             for entry in entries), "allowlist role/kind mismatch")
    need(all(entry["max_bytes"] == 0 and entry.get("expected_sha256") is None
             for entry in entries if entry.get("kind") == "stat_only"),
         "stat-only allowlist entries cannot read or hash file contents")
    def has_role(identifier, role):
        return identifier in by_id and by_id[identifier].get("role") == role
    stage_maps = plan.get("stage_bindings", {})
    need(isinstance(stage_maps, dict), "stage_bindings must be a mapping")
    for seq, binding in stage_maps.items():
        need(seq in ("16384", "65536") and isinstance(binding, dict),
             "unsupported stage binding row")
        output_dir = binding.get("authorized_output_dir")
        need(isinstance(output_dir, str) and output_dir.startswith("/"),
             "stage authorized_output_dir must be absolute")
        _components(output_dir)
        need(type(binding.get("seq_len")) is int and binding["seq_len"] == int(seq),
             "stage binding sequence mismatch")
        expected_run = plan.get("expected_stage_runs", {}).get(seq)
        need(expected_run == os.path.join(output_dir, "training-" + seq),
             "expected stage run path differs from frozen output directory")
        root_prefix = plan["authorized_root"].rstrip("/") + "/"
        need((output_dir + "/").startswith(root_prefix),
             "stage output directory escapes authorized_root")
        roles = (("preparation_id", "preparation"), ("resolved_config_id", "opaque_config"),
                 ("env_id", "opaque_config"), ("identity_id", "run_identity"),
                 ("attempt_id", "attempt"), ("completion_id", "completion"),
                 ("result_id", "result"), ("accounting_id", "accounting"),
                 ("handoff_id", "handoff"), ("audit_id", "audit"),
                 ("capability_admission_id", "capability_admission"),
                 ("parent_handoff_id", "handoff"), ("parent_identity_id", "run_identity"),
                 ("parent_audit_id", "audit"), ("long_observer_live_id", "long_observer_live"),
                 ("validation_live_id", "validation_live"))
        for key, role in roles:
            need(has_role(binding.get(key), role), "stage binding file role mismatch: " + key)
        need(isinstance(binding.get("validation_receipt_ids"), list)
             and all(has_role(identifier, "validation_receipt")
                     for identifier in binding["validation_receipt_ids"]),
             "validation receipt allowlist role mismatch")
        need(type(binding.get("minimum_validation_receipts", 3)) is int
             and binding.get("minimum_validation_receipts", 3) >= 3,
             "minimum validation receipt count cannot be lowered")
        need(type(binding.get("validation_samples_per_domain")) is int
             and binding["validation_samples_per_domain"] > 0,
             "frozen validation samples/domain required")
        for key in ("handoff_artifact_stat_ids", "parent_artifact_stat_ids"):
            identifiers = binding.get(key)
            need(isinstance(identifiers, list) and all(has_role(identifier, "checkpoint_artifact_stat")
                                                       for identifier in identifiers),
                 "checkpoint artifact stat allowlist role mismatch: " + key)
            for identifier in identifiers:
                need(identifier in sets.get("stage_" + seq, []),
                     "checkpoint stat row missing from exact stage read_set")
        referenced = [value for key, value in binding.items() if key.endswith("_id") and value is not None]
        for value in binding.get("validation_receipt_ids", []):
            referenced.append(value)
        for key in ("handoff_artifact_stat_ids", "parent_artifact_stat_ids"):
            referenced.extend(binding.get(key, []))
        need(all(value in by_id for value in referenced),
             "stage binding references non-allowlisted file id")
        for value in referenced:
            need(value in sets.get("stage_" + seq, []),
                 "stage-specific read_set omits a referenced file")
        for pin in binding.get("trusted_source_inputs", {}).values():
            if isinstance(pin, dict):
                need(pin.get("file_id") in by_id and pin["file_id"] in sets.get("stage_" + seq, []),
                     "dynamic source input pin file missing from stage read_set")
    formal = plan.get("formal_4k_bindings", {})
    need(isinstance(formal, dict), "formal_4k_bindings must be a mapping")
    if formal:
        formal_roles = {"identity_id": "run_identity", "attempt_id": "attempt",
            "completion_id": "completion", "result_id": "result", "accounting_id": "accounting",
            "handoff_id": "handoff", "audit_id": "audit", "native_live_id": "native_4k_live",
            "native_admission_id": "native_admission_4k"}
        for key, role in formal_roles.items():
            need(has_role(formal.get(key), role), "formal 4K plan lacks/mislabels " + key)
        need(isinstance(formal.get("checkpoint_artifact_stat_ids"), list)
             and all(has_role(identifier, "checkpoint_artifact_stat")
                     for identifier in formal["checkpoint_artifact_stat_ids"]),
             "formal checkpoint artifact stat roster required")
        need(all(identifier in sets.get("formal_wait", [])
                 for identifier in formal["checkpoint_artifact_stat_ids"]),
             "formal read_set omits checkpoint stat roster")
        need(type(formal.get("expected_updates")) is int and formal["expected_updates"] > 0
             and type(formal.get("expected_tokens")) is int and formal["expected_tokens"] > 0,
             "formal 4K frozen completion geometry required")
        need(formal.get("samples_per_update", 1024) == 1024,
             "formal 4K samples/update differs from frozen geometry")
        need(isinstance(formal.get("expected_resolved_config_sha256"), str)
             and SHA256.fullmatch(formal["expected_resolved_config_sha256"]) is not None,
             "formal 4K resolved-config SHA must be externally pinned")
    formal_ids = [value for key, value in formal.items() if key.endswith("_id") and value is not None]
    need(all(value in by_id for value in formal_ids), "formal 4K binding references non-allowlisted id")
    if formal_ids:
        need(all(value in sets.get("formal_wait", []) for value in formal_ids),
             "formal wait read_set omits required parent artifacts")
    producer_pins = plan.get("producer_input_pins")
    need(isinstance(producer_pins, dict), "externally frozen observer source-input pins required")
    need(set(producer_pins) == {"long_observer_live", "validation_live", "native_4k_live"},
         "plan must bind all three pinned observer source closures")
    for role, path_pins in producer_pins.items():
        need(role in ("long_observer_live", "validation_live", "native_4k_live")
             and isinstance(path_pins, dict) and path_pins,
             "invalid observer source-input pin group")
        for path, pin in path_pins.items():
            need(isinstance(path, str) and path.startswith("/") and isinstance(pin, dict)
                 and isinstance(pin.get("sha256"), str) and SHA256.fullmatch(pin["sha256"]) is not None,
                 "observer source-input pin malformed")
            if pin.get("file_id") is not None:
                identifier = pin["file_id"]
                need(identifier in by_id and identifier in sets["always"]
                     and by_id[identifier].get("expected_sha256") == pin["sha256"],
                     "observer pinned source bytes must be allowlisted and read")
            elif path.endswith(".py"):
                raise CollectorError("producer Python source closure entries require exact file reads")
    return by_id


def _proc_sample(controller):
    pid = controller["pid"]
    base = "/proc/" + str(pid)
    try:
        dirfd = os.open(base, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) |
                        getattr(os, "O_NOFOLLOW", 0))
        try:
            stat_fd = os.open("stat", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dirfd)
            cmd_fd = os.open("cmdline", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dirfd)
            try:
                proc_stat = os.read(stat_fd, 1 << 16)
                cmdline = os.read(cmd_fd, 1 << 16)
                os.lseek(stat_fd, 0, os.SEEK_SET)
                proc_stat_after = os.read(stat_fd, 1 << 16)
            finally:
                os.close(stat_fd)
                os.close(cmd_fd)
        finally:
            os.close(dirfd)
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    close = proc_stat.rfind(b")")
    need(close >= 0, "malformed proc stat")
    fields = proc_stat[close + 2:].split()
    need(len(fields) > 19, "short proc stat")
    start_ticks = int(fields[19])
    close_after = proc_stat_after.rfind(b")")
    need(close_after >= 0 and len(proc_stat_after[close_after + 2:].split()) > 19,
         "malformed second proc stat")
    start_after = int(proc_stat_after[close_after + 2:].split()[19])
    digest = sha_bytes(cmdline)
    try:
        argv = [part.decode("utf-8", "strict") for part in cmdline.rstrip(b"\0").split(b"\0")]
    except UnicodeDecodeError:
        argv = []
    return {"pid": pid, "start_ticks": start_ticks, "start_ticks_after": start_after,
            "cmdline_sha256": digest, "argv": argv}


def _assert_live_process(sample, controller):
    need(sample is not None, "active chain controller process is absent")
    need(sample["start_ticks"] == sample["start_ticks_after"] == controller["start_ticks"],
         "controller PID start_ticks changed")
    need(sample["cmdline_sha256"] == controller["cmdline_sha256"],
         "controller command line pin changed")
    argv = sample["argv"]
    need(controller["entry_script_path"] in argv, "controller argv lacks pinned entry script")
    try:
        config_index = argv.index("--config")
    except ValueError as exc:
        raise CollectorError("controller argv lacks --config") from exc
    need(config_index + 1 < len(argv) and argv[config_index + 1] == controller["config_path"],
         "controller argv config path differs from plan")


def _utc_age(value):
    need(isinstance(value, str), "health updated_at timestamp required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CollectorError("invalid health updated_at") from exc
    need(parsed.tzinfo is not None, "health timestamp must include timezone")
    return (datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).total_seconds()


def _chain_selection(health, plan):
    status = health.get("status")
    if status == STOPPED:
        return "stopped", None, "stopped"
    if status == TERMINAL:
        return "terminal", None, "terminal"
    if status == "INITIALIZING_FROZEN_CONTEXT_CHAIN":
        need(health.get("stage_seq_len") is None, "initializing status contains stage_seq_len")
        return "initializing", None, "transition"
    if status == FORMAL_WAIT:
        need(health.get("stage_seq_len") is None, "formal 4K wait contains long stage sequence")
        return "formal_wait", None, "transition"
    prefixes = (("PREPARING_PRODUCTION_", "preparing"),
                ("TRAINING_PRODUCTION_", "training"),
                ("MEASURING_BASELINE_", "measuring_baseline"),
                ("MEASURING_CANDIDATE_", "measuring_candidate"))
    for prefix, phase in prefixes:
        if isinstance(status, str) and status.startswith(prefix):
            suffix = status[len(prefix):]
            need(suffix in tuple(str(x) for x in STAGES), "unsupported chain stage status")
            seq = int(suffix)
            need(type(health.get("stage_seq_len")) is int and health["stage_seq_len"] == seq,
                 "chain status and stage_seq_len disagree")
            expected_run = plan.get("expected_stage_runs", {}).get(str(seq))
            if phase == "training":
                need(isinstance(health.get("stage_run"), str)
                     and health["stage_run"] == expected_run,
                     "training stage_run differs from frozen path")
            suite = health.get("active_evaluation_suite") if phase.startswith("measuring") else None
            need(suite is None or suite in SUITES, "unrecognized active suite")
            return "stage_" + str(seq), seq, phase
    raise CollectorError("unknown authoritative ContextPipeline status")


def _summary(role, row):
    if not isinstance(row, dict):
        return None
    if role == "chain_health":
        return {key: row[key] for key in ("status", "scope", "config_sha256", "stage_seq_len",
                "active_evaluation_suite", "updated_at") if key in row}
    if role in ("run_identity",):
        return {key: row[key] for key in ("run_name", "identity_sha256", "resolved_config_sha256",
                "tokenizer_sha256", "model_configs_sha256") if key in row}
    if role == "attempt":
        return {key: row[key] for key in ("status", "attempt_id", "identity_sha256", "parent_attempt_id",
                "resumed_from_step", "started_at") if key in row}
    if role in ("completion", "accounting"):
        keys = ("status", "returncode", "identity_sha256", "attempt_id", "step",
                "global_tokens_seen", "consumed_samples")
        return {key: row[key] for key in keys if key in row}
    if role == "result":
        return {key: row[key] for key in ("status", "identity_sha256", "attempt_id",
                "expected_steps", "final_train_step", "trained_steps", "trained_tokens") if key in row} | {
                "issues_count": len(row.get("issues", [])) if isinstance(row.get("issues", []), list) else None}
    if role == "preparation":
        return {key: row[key] for key in ("status", "seq_len", "target_labels", "config_sha256",
                "env_sha256") if key in row}
    if role == "handoff":
        return {key: row[key] for key in ("status", "schema_version", "checkpoint", "run_identity_sha256",
                "metadata_sha256", "producer_sha256") if key in row}
    if role == "audit":
        return {key: row[key] for key in ("status", "seq_len", "step", "tokens", "samples",
                "checkpoint_handoff_sha256", "run_identity_sha256", "internal_run_identity_sha256",
                "tokenizer_sha256", "producer_sha256") if key in row}
    if role == "validation_live":
        stages = row.get("stages", {})
        safe_stages = {}
        if isinstance(stages, dict):
            for seq, stage in stages.items():
                if isinstance(stage, dict):
                    safe_stages[seq] = {key: stage[key] for key in
                        ("status", "attempt_id", "completed_validation_steps", "pending_metric_flush_steps")
                        if key in stage}
        return {"status": row.get("status"), "stages": safe_stages,
                "alerts_count": len(row.get("alerts", [])) if isinstance(row.get("alerts", []), list) else None}
    if role == "long_observer_live":
        stages = row.get("stages", {})
        safe_stages = {}
        if isinstance(stages, dict):
            for seq, stage in stages.items():
                if not isinstance(stage, dict):
                    continue
                item = {key: stage[key] for key in ("status", "step", "last_metric_age_seconds") if key in stage}
                checks = stage.get("actual_lr_checks", [])
                item["lr_checks"] = [{key: check[key] for key in
                    ("status", "observations_checked", "mismatches") if key in check}
                    for check in checks if isinstance(check, dict)] if isinstance(checks, list) else []
                native = stage.get("latest_native_control_check")
                if isinstance(native, dict):
                    item["native_counter_summary"] = {key: native[key] for key in
                        ("status", "step", "adam_groups", "saved_next_update_lr", "scope") if key in native}
                safe_stages[seq] = item
        return {"status": row.get("status"), "stages": safe_stages,
                "alerts_count": len(row.get("alerts", [])) if isinstance(row.get("alerts", []), list) else None}
    if role == "native_4k_live":
        return {key: row[key] for key in ("status", "scope", "latest_complete_step") if key in row}
    if role == "native_admission_4k":
        return {key: row[key] for key in ("status", "step", "metadata_sha256", "run_identity_sha256",
                "actual_scalars", "optimizer_lr_groups", "adam_counter_groups", "rng_ranks") if key in row}
    if role == "validation_receipt":
        return {key: row[key] for key in ("status", "scope", "seq_len", "step", "observed_during_attempt_id",
                "attempt_scope", "run_identity_sha256", "validation_samples_per_domain",
                "validation_target_tokens_per_domain", "metrics", "aggregate", "equal_domain_macro") if key in row}
    if role == "capability_admission":
        suites = row.get("suites", {})
        return {"producer_status": row.get("status"), "seq_len": row.get("seq_len"),
                "step": row.get("step"), "suite_statuses": {name: suite.get("status")
                for name, suite in suites.items() if name in SUITES and isinstance(suite, dict)}}
    return None


def _identity_seal(identity):
    need(isinstance(identity, dict), "run_identity JSON object required")
    value = identity.get("identity_sha256")
    need(isinstance(value, str) and SHA256.fullmatch(value) is not None, "runtime identity seal missing")
    unsigned = {key: item for key, item in identity.items() if key != "identity_sha256"}
    raw = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                     allow_nan=False).encode("ascii")
    need(sha_bytes(raw) == value, "runtime identity canonical seal mismatch")
    return value


def _verify_checkpoint_artifact_stats(handoff, stat_ids, by_id, values, authorized_root):
    rows = handoff.get("artifacts")
    need(isinstance(rows, list) and rows, "checkpoint handoff artifact roster is empty")
    ids_by_name = {}
    for identifier in stat_ids:
        entry = by_id[identifier]
        name = entry.get("basename")
        need(isinstance(name, str) and name not in ("", ".", "..")
             and "/" not in name and "\\" not in name and name not in ids_by_name,
             "checkpoint stat basename malformed or duplicated")
        ids_by_name[name] = identifier
    need({row.get("file") for row in rows if isinstance(row, dict)} == set(ids_by_name)
         and len(rows) == len(ids_by_name),
         "checkpoint handoff artifact roster differs from exact stat allowlist")
    checkpoint = handoff.get("checkpoint")
    need(isinstance(checkpoint, str) and checkpoint.startswith("/"),
         "checkpoint path must be absolute")
    _components(checkpoint)
    root_prefix = authorized_root.rstrip("/") + "/"
    need((checkpoint + "/").startswith(root_prefix), "checkpoint path escapes authorized root")
    for row in rows:
        name = row["file"]
        identifier = ids_by_name[name]
        entry = by_id[identifier]
        expected_path = os.path.join(checkpoint, name)
        actual_path = os.path.join(authorized_root, entry["path"])
        need(actual_path == expected_path, "checkpoint stat path differs from handoff path")
        expected = row.get("stat")
        actual = values.get(identifier)
        need(isinstance(expected, dict) and isinstance(actual, dict),
             "checkpoint handoff or current stat metadata malformed")
        for key in ("device", "inode", "bytes", "mtime_ns"):
            need(type(expected.get(key)) is int and expected[key] == actual.get(key),
                 "checkpoint artifact stat differs from immutable handoff")
        need(isinstance(row.get("sha256"), str) and SHA256.fullmatch(row["sha256"]) is not None,
             "handoff artifact source digest malformed")
    return len(rows)


def _check_stage(stage, entries, values, read_rows, authorized_root):
    gaps = []
    seq = stage["seq_len"]
    by_id = {entry["id"]: entry for entry in entries}
    def obj(identifier):
        return values.get(identifier) if identifier else None
    prep_id = stage.get("preparation_id")
    cfg_id, env_id = stage.get("resolved_config_id"), stage.get("env_id")
    prep, cfg_raw, env_raw = obj(prep_id), obj(cfg_id), obj(env_id)
    identity = obj(stage.get("identity_id"))
    attempt = obj(stage.get("attempt_id"))
    complete, result, accounting = (obj(stage.get("completion_id")), obj(stage.get("result_id")),
                                   obj(stage.get("accounting_id")))
    handoff, audit = obj(stage.get("handoff_id")), obj(stage.get("audit_id"))
    capability = obj(stage.get("capability_admission_id"))
    parent_handoff = obj(stage.get("parent_handoff_id"))
    parent_identity = obj(stage.get("parent_identity_id"))
    parent_audit = obj(stage.get("parent_audit_id"))
    validation_live = obj(stage.get("validation_live_id"))
    long_live = obj(stage.get("long_observer_live_id"))

    binding_status = "UNVERIFIED"
    actual_identity = None
    artifact_stat_count = 0
    parent_artifact_stat_count = 0
    if prep is None or cfg_raw is None or env_raw is None or identity is None:
        gaps.append("STAGE_PREPARATION_CONFIG_ENV_OR_IDENTITY_MISSING")
    else:
        need(prep.get("status") == "PASS_PREPARED_PRODUCTION_CONTEXT_STAGE"
             and prep.get("seq_len") == seq, "stage preparation receipt does not bind selected stage")
        need(prep.get("config") == os.path.join(stage["authorized_output_dir"],
             "pretrain-final-context-" + str(seq) + ".yaml"), "prepared config path mismatch")
        need(prep.get("env") == os.path.join(stage["authorized_output_dir"],
             "pretrain-final-context-" + str(seq) + ".env"), "prepared env path mismatch")
        need(prep.get("config_sha256") == sha_bytes(cfg_raw)
             and prep.get("env_sha256") == sha_bytes(env_raw), "prepared config/env hash mismatch")
        need(prep.get("target_labels") == stage.get("target_labels"),
             "prepared target labels differ from frozen stage plan")
        actual_identity = _identity_seal(identity)
        need(identity.get("resolved_config_sha256") == sha_bytes(cfg_raw),
             "runtime identity does not bind the prepared config")
        if stage.get("expected_run_name") is not None:
            need(identity.get("run_name") == stage["expected_run_name"],
                 "runtime identity run name differs from frozen stage binding")
        _verify_preparation_source_inputs(prep, stage, read_rows)
        binding_status = "CANONICAL_IDENTITY_AND_FROZEN_PREPARATION_INPUTS_MATCHED"

    if parent_handoff is not None and parent_identity is not None and parent_audit is not None:
        parent_identity_sha = _identity_seal(parent_identity)
        handoff_id = stage["parent_handoff_id"]
        handoff_entry = by_id[handoff_id]
        parent_handoff_sha = read_rows[handoff_id]["sha256"]
        need(parent_handoff.get("status") == "PASS_COMPLETE_CHECKPOINT_BYTE_SNAPSHOT",
             "parent checkpoint handoff is not a complete byte snapshot")
        need(parent_handoff.get("run_identity_sha256") == parent_identity_sha,
             "parent handoff belongs to another identity")
        need(parent_handoff.get("checkpoint") == stage.get("expected_parent_checkpoint"),
             "parent handoff checkpoint path differs from frozen binding")
        parent_artifact_stat_count = _verify_checkpoint_artifact_stats(parent_handoff,
            stage["parent_artifact_stat_ids"], by_id, values, authorized_root)
        need(parent_audit.get("checkpoint_handoff_sha256") == parent_handoff_sha,
             "parent terminal audit does not bind parent handoff")
        need(parent_audit.get("status") ==
             "PASS_ACTUAL_COMPLETE_PRODUCTION_CHECKPOINT_FINAL_VALIDATION_AND_NATIVE_COUNTERS",
             "parent terminal audit status mismatch")
        need(parent_audit.get("run_identity_sha256") == parent_identity_sha,
             "parent terminal audit identity mismatch")
        need(parent_audit.get("seq_len") == stage.get("parent_seq_len")
             and parent_audit.get("step") == stage.get("parent_step"),
             "parent terminal audit stage/step differs from frozen binding")
        need(parent_audit.get("checkpoint_artifacts") == parent_handoff.get("artifacts"),
             "parent terminal audit artifacts differ from complete handoff")
        if prep is not None:
            handoff_path = os.path.join(authorized_root, handoff_entry["path"])
            parent_identity_entry = by_id[stage["parent_identity_id"]]
            identity_path = os.path.join(authorized_root, parent_identity_entry["path"])
            source_inputs = prep.get("source_inputs", {})
            need(source_inputs.get(handoff_path) == parent_handoff_sha
                 and source_inputs.get(identity_path) == read_rows[stage["parent_identity_id"]]["sha256"],
                 "prepared stage does not bind its parent handoff and identity bytes")

    attempt_id = None
    if attempt is not None and actual_identity is not None:
        attempt_id = attempt.get("attempt_id")
        need(attempt.get("identity_sha256") == actual_identity,
             "current attempt belongs to another runtime identity")
        need(isinstance(attempt_id, str) and 1 <= len(attempt_id) <= 128,
             "current attempt id malformed")
        if attempt.get("status") != "RUNNING" and complete is None:
            gaps.append("TERMINAL_ATTEMPT_WITHOUT_COMPLETION_RECORD")

    if complete is not None:
        if complete.get("status") != "PASS" or complete.get("returncode") != 0:
            gaps.append("TRAINING_COMPLETION_FAILED_OR_NONZERO")
        if actual_identity and complete.get("identity_sha256") != actual_identity:
            raise CollectorError("completion identity mismatch")
        if attempt_id and complete.get("attempt_id") != attempt_id:
            raise CollectorError("completion attempt mismatch")
    if result is not None:
        if result.get("status") != "PASS":
            gaps.append("FINAL_RESULT_NOT_PASS")
        if actual_identity and result.get("identity_sha256") != actual_identity:
            raise CollectorError("result identity mismatch")
        if attempt_id and result.get("attempt_id") != attempt_id:
            raise CollectorError("result attempt mismatch")
    if accounting is not None and attempt_id:
        if accounting.get("attempt_id") != attempt_id:
            raise CollectorError("accounting attempt mismatch")

    handoff_path = None
    if handoff is not None:
        handoff_entry = by_id[stage["handoff_id"]]
        handoff_path = os.path.join(authorized_root, handoff_entry["path"])
        need(handoff.get("status") == "PASS_COMPLETE_CHECKPOINT_BYTE_SNAPSHOT",
             "handoff has no complete byte snapshot status")
        if stage.get("expected_handoff_producer_sha256") is not None:
            need(handoff.get("producer_sha256") == stage["expected_handoff_producer_sha256"],
                 "handoff producer pin mismatch")
        artifact_stat_count = _verify_checkpoint_artifact_stats(handoff,
            stage["handoff_artifact_stat_ids"], by_id, values, authorized_root)
    if audit is not None and handoff is not None:
        need(audit.get("checkpoint_handoff_sha256") == read_rows[stage["handoff_id"]]["sha256"],
             "terminal audit does not bind allowed handoff bytes")
        need(audit.get("checkpoint_handoff_file") == handoff_path,
             "terminal audit handoff path mismatch")
        if actual_identity:
            need(audit.get("run_identity_sha256") == actual_identity,
                 "terminal audit runtime identity mismatch")
        need(audit.get("seq_len") == seq, "terminal audit stage mismatch")
        need(audit.get("checkpoint_artifacts") == handoff.get("artifacts"),
             "terminal audit artifact roster differs from handoff")
        if stage.get("expected_audit_producer_sha256") is not None:
            need(audit.get("producer_sha256") == stage["expected_audit_producer_sha256"],
                 "terminal audit producer pin mismatch")
        binding_status += ";TERMINAL_AUDIT_BOUND"
    elif complete is not None and complete.get("status") == "PASS":
        gaps.append("TERMINAL_HANDOFF_OR_AUDIT_MISSING")
    elif handoff is not None or audit is not None:
        gaps.append("HANDOFF_OR_AUDIT_PAIR_INCOMPLETE")

    if seq in STAGES:
        gaps.append("FULL_NATIVE_RECEIPT_UNAVAILABLE_WORKER_CANDIDATE_NOT_RUN_RNG_SCHEMA_UNVERIFIED")
    if capability is None:
        gaps.append("FOUR_SUITE_CAPABILITY_ADMISSION_MISSING")
    else:
        need(capability.get("seq_len") == seq, "capability report belongs to another stage")
        if capability.get("status") != "PASS_STAGE_LONG_AND_SHORT_EVALUATION":
            gaps.append("FOUR_SUITE_CAPABILITY_REPORT_NOT_PASS")

    expected_updates = stage.get("expected_updates")
    expected_tokens = stage.get("target_labels")
    for label, value in (("expected_updates", expected_updates), ("target_labels", expected_tokens)):
        need(type(value) is int and value > 0, "externally frozen stage " + label + " required")
    if complete is not None and complete.get("status") == "PASS":
        need(complete.get("attempt_id") == attempt_id and complete.get("identity_sha256") == actual_identity,
             "successful completion does not match validated runtime identity/attempt")
    if result is not None:
        need(result.get("expected_steps") == expected_updates
             and result.get("final_train_step") == expected_updates,
             "result final step differs from frozen stage budget")
    if accounting is not None:
        need(accounting.get("step") == expected_updates,
             "training accounting step differs from frozen stage budget")
    if audit is not None:
        need(audit.get("step") == expected_updates and audit.get("tokens") == expected_tokens,
             "terminal audit geometry differs from frozen stage budget")
        need(audit.get("status") ==
             "PASS_ACTUAL_COMPLETE_PRODUCTION_CHECKPOINT_FINAL_VALIDATION_AND_NATIVE_COUNTERS",
             "terminal checkpoint audit status is not the source contract")

    if capability is not None:
        if actual_identity is None:
            gaps.append("CAPABILITY_REPORT_NOT_JOINED_WITH_RUNTIME_IDENTITY")
        else:
            need(capability.get("run_identity_sha256") == actual_identity
                 and capability.get("step") == expected_updates
                 and capability.get("baseline_checkpoint_bound") is True,
                 "capability report does not bind the selected candidate and baseline")
        suite_rows = capability.get("suites")
        need(isinstance(suite_rows, dict) and set(suite_rows) == SUITES,
             "capability report does not contain the exact four-suite roster")
        if any(not isinstance(suite_rows[name], dict)
               or suite_rows[name].get("status") != "PASS" for name in SUITES):
            gaps.append("ONE_OR_MORE_FOUR_SUITE_ROWS_NOT_PASS")

    if validation_live is not None:
        stage_row = validation_live.get("stages", {}).get(str(seq))
        if not isinstance(stage_row, dict):
            gaps.append("VALIDATION_LIVE_STAGE_ROW_MISSING")
        else:
            if attempt_id and stage_row.get("attempt_id") != attempt_id:
                raise CollectorError("validation live attempt differs from current attempt")
            latest = stage_row.get("latest")
            if isinstance(latest, dict):
                latest_path = latest.get("receipt")
                matches = [identifier for identifier in stage.get("validation_receipt_ids", [])
                           if os.path.join(authorized_root, by_id[identifier]["path"]) == latest_path]
                if len(matches) != 1:
                    gaps.append("LATEST_VALIDATION_RECEIPT_NOT_IN_EXACT_ALLOWLIST")
                else:
                    latest_row = read_rows.get(matches[0])
                    if latest_row is None or latest_row.get("sha256") != latest.get("receipt_sha256"):
                        raise CollectorError("latest validation receipt SHA mismatch")
            elif stage_row.get("status") == "PASS_ALL_OBSERVED_NINE_DOMAIN_VALIDATIONS":
                gaps.append("VALIDATION_LIVE_PASS_WITHOUT_LATEST_RECEIPT")
    else:
        gaps.append("VALIDATION_LIVE_OBSERVER_UNAVAILABLE")
    if long_live is None:
        gaps.append("LONG_LR_COUNTER_OBSERVER_UNAVAILABLE")
    else:
        long_row = long_live.get("stages", {}).get(str(seq))
        if not isinstance(long_row, dict) or long_row.get("status") == "NOT_STARTED":
            gaps.append("LONG_LR_COUNTER_STAGE_ROW_UNAVAILABLE")
        else:
            gaps.append("LONG_LR_COUNTER_ROW_NOT_ATTEMPT_OR_IDENTITY_BOUND")

    receipt_rows = []
    for identifier in stage.get("validation_receipt_ids", []):
        receipt = obj(identifier)
        if receipt is None:
            continue
        need(receipt.get("status") == "PASS_ACTUAL_NINE_DOMAIN_VALIDATION_AND_IMMUTABLE_EVENT_PREFIX",
             "validation receipt status mismatch")
        need(receipt.get("seq_len") == seq, "validation receipt belongs to another stage")
        if attempt_id:
            need(receipt.get("observed_during_attempt_id") == attempt_id,
                 "validation receipt attempt mismatch")
        if actual_identity:
            need(receipt.get("run_identity_sha256") == actual_identity,
                 "validation receipt identity mismatch")
        need(receipt.get("validation_samples_per_domain") == stage.get("validation_samples_per_domain")
             and receipt.get("validation_target_tokens_per_domain") ==
             seq * stage.get("validation_samples_per_domain"),
             "validation target geometry differs from frozen stage plan")
        metrics = receipt.get("metrics")
        need(isinstance(metrics, dict) and len(metrics) == 10,
             "validation receipt metric roster must contain exactly ten tags")
        values_by_tag = {}
        for tag, metric in metrics.items():
            need(isinstance(tag, str) and tag.startswith("validation_metrics/")
                 and isinstance(metric, dict) and type(metric.get("value")) in (int, float),
                 "malformed validation metric row")
            metric_value = float(metric["value"])
            need(metric_value >= 0 and math.isfinite(metric_value),
                 "nonfinite or negative validation metric")
            values_by_tag[tag] = metric_value
        need(set(values_by_tag) == METRIC_TAGS, "validation tags differ from frozen nine-domain roster")
        domain_tags = ["validation_metrics/domain/" + domain + "/loss" for domain in DOMAINS]
        macro = math.fsum(values_by_tag[tag] for tag in domain_tags) / len(DOMAINS)
        aggregate = values_by_tag[AGGREGATE_TAG]
        need(math.isclose(macro, aggregate, rel_tol=1e-6, abs_tol=1e-7),
             "validation aggregate differs from equal-domain macro")
        step = receipt.get("step")
        need(type(step) is int and step > 0, "validation step must be exact positive int")
        need(step not in {row["step"] for row in receipt_rows},
             "duplicate validation receipt step")
        prefixes = receipt.get("immutable_event_prefixes")
        need(isinstance(prefixes, list) and prefixes,
             "validation receipt lacks immutable event prefix metadata")
        for prefix in prefixes:
            need(isinstance(prefix, dict) and isinstance(prefix.get("sha256"), str)
                 and SHA256.fullmatch(prefix["sha256"]) is not None,
                 "invalid immutable event prefix digest")
        need(type(receipt.get("aggregate")) in (int, float)
             and math.isclose(float(receipt["aggregate"]), aggregate, rel_tol=1e-12, abs_tol=1e-12),
             "receipt aggregate field differs from tag aggregate")
        source_inputs = receipt.get("source_inputs")
        need(isinstance(source_inputs, dict), "validation receipt source_inputs required")
        for path, expected_sha in stage.get("validation_source_input_pins", {}).items():
            need(source_inputs.get(path) == expected_sha,
                 "validation receipt source pin differs from external observer closure")
        need(receipt.get("attempt_scope") ==
             "RECEIPT_OBSERVED_DURING_CURRENT_ATTEMPT_EVENT_HISTORY_MAY_INCLUDE_PRIOR_SAME_RUN_ATTEMPTS",
             "validation receipt attempt-scope caveat is absent or changed")
        receipt_rows.append({"step": receipt.get("step"), "status": receipt.get("status"),
                             "attempt_scope": receipt.get("attempt_scope"), "id": identifier})
    if len(receipt_rows) < stage.get("minimum_validation_receipts", 3):
        gaps.append("INSUFFICIENT_DISTINCT_NEW_STAGE_VALIDATION_RECEIPTS")

    return {"identity_binding": {"status": binding_status,
            "runtime_identity_sha256": actual_identity},
            "attempt": {"attempt_id": attempt_id,
            "status": attempt.get("status") if isinstance(attempt, dict) else None},
            "validation_receipts": receipt_rows,
            "native_evidence_status": "GAP_FULL_NATIVE_RECEIPT_UNAVAILABLE",
            "capability_source_status": capability.get("status") if isinstance(capability, dict) else None,
            "capability_suite_statuses": {name: row.get("status") for name, row
                in capability.get("suites", {}).items() if name in SUITES and isinstance(row, dict)}
                if isinstance(capability, dict) and isinstance(capability.get("suites"), dict) else {},
            "checkpoint_artifact_stat_count": artifact_stat_count + parent_artifact_stat_count,
            "gaps": gaps}


def _verify_preparation_source_inputs(preparation, stage, read_rows):
    actual = preparation.get("source_inputs")
    expected = stage.get("trusted_source_inputs")
    need(isinstance(actual, dict) and isinstance(expected, dict),
         "preparation source input bindings or external pins absent")
    need(set(actual) == set(expected),
         "preparation source_inputs differs from exact externally trusted source closure")
    for path, pin in expected.items():
        if isinstance(pin, str):
            digest = pin
        else:
            need(isinstance(pin, dict) and pin.get("file_id") in read_rows,
                 "dynamic preparation source input pin lacks an allowlisted file id")
            digest = read_rows[pin["file_id"]]["sha256"]
        need(actual.get(path) == digest,
             "preparation source input differs from frozen or parent handoff pin")


def _check_formal_4k(formal, values, read_rows, allowlist, authorized_root):
    by_id = {entry["id"]: entry for entry in allowlist}
    def obj(key):
        identifier = formal.get(key)
        return values.get(identifier) if identifier else None
    identity, attempt = obj("identity_id"), obj("attempt_id")
    complete, result, accounting = obj("completion_id"), obj("result_id"), obj("accounting_id")
    handoff, audit, native = obj("handoff_id"), obj("audit_id"), obj("native_admission_id")
    native_live = obj("native_live_id")
    gaps = []
    if not isinstance(attempt, dict):
        return {"state": "FORMAL_ATTEMPT_MISSING_OR_UNREADABLE",
                "gaps": ["FORMAL_4K_CURRENT_ATTEMPT_UNAVAILABLE"]}
    identity_sha = _identity_seal(identity) if isinstance(identity, dict) else None
    attempt_id = attempt.get("attempt_id")
    if identity_sha is not None:
        need(attempt.get("identity_sha256") == identity_sha,
             "formal 4K attempt identity mismatch")
        need(isinstance(attempt_id, str) and 1 <= len(attempt_id) <= 128,
             "formal 4K attempt id malformed")
    if attempt.get("status") == "RUNNING":
        if identity_sha is None:
            return {"state": "WAITING_FOR_ACTUAL_4K_COMPLETION", "attempt_status": "RUNNING",
                    "gaps": ["FORMAL_4K_RUN_IDENTITY_UNAVAILABLE"]}
        if formal.get("expected_resolved_config_sha256"):
            need(identity.get("resolved_config_sha256") == formal["expected_resolved_config_sha256"],
                 "formal identity resolved-config hash differs from external pin")
        return {"state": "WAITING_FOR_ACTUAL_4K_COMPLETION", "attempt_status": "RUNNING",
                "attempt_id": attempt_id, "identity_sha256": identity_sha, "gaps": []}
    if not isinstance(identity, dict):
        return {"state": "FORMAL_IDENTITY_UNAVAILABLE",
                "gaps": ["FORMAL_4K_RUN_IDENTITY_UNAVAILABLE"]}
    if formal.get("expected_resolved_config_sha256"):
        need(identity.get("resolved_config_sha256") == formal["expected_resolved_config_sha256"],
             "formal identity resolved-config hash differs from external pin")
    if attempt.get("status") != "PASS" or not isinstance(complete, dict):
        return {"state": "FORMAL_ATTEMPT_TERMINAL_WITHOUT_SUCCESSFUL_COMPLETION",
                "attempt_status": attempt.get("status"),
                "gaps": ["FORMAL_4K_TERMINAL_COMPLETION_FAILED_OR_MISSING"]}
    need(complete.get("status") == "PASS" and complete.get("returncode") == 0
         and complete.get("attempt_id") == attempt_id
         and complete.get("identity_sha256") == identity_sha,
         "formal 4K completion status/attempt/identity mismatch")
    if not isinstance(result, dict):
        gaps.append("FORMAL_4K_RESULT_NOT_YET_PUBLISHED")
    elif result.get("status") != "PASS":
        gaps.append("FORMAL_4K_RESULT_NOT_PASS")
    elif result.get("identity_sha256") != identity_sha or result.get("attempt_id") != attempt_id:
        raise CollectorError("formal 4K result identity or attempt mismatch")
    elif result.get("expected_steps") != formal.get("expected_updates") or result.get("final_train_step") != formal.get("expected_updates"):
        raise CollectorError("formal 4K result final step differs from frozen budget")
    if not isinstance(accounting, dict):
        gaps.append("FORMAL_4K_ACCOUNTING_NOT_YET_PUBLISHED")
    elif accounting.get("status") != "PASS":
        gaps.append("FORMAL_4K_ACCOUNTING_NOT_PASS")
    elif accounting.get("attempt_id") != attempt_id:
        raise CollectorError("formal 4K accounting attempt mismatch")
    elif accounting.get("step") != formal.get("expected_updates"):
        raise CollectorError("formal 4K accounting step differs from frozen budget")
    if not isinstance(handoff, dict) or not isinstance(audit, dict):
        gaps.append("FORMAL_4K_HANDOFF_OR_NATIVE_AUDIT_NOT_YET_PUBLISHED")
    else:
        handoff_id = formal["handoff_id"]
        handoff_path = os.path.join(authorized_root, by_id[handoff_id]["path"])
        need(handoff.get("status") == "PASS_COMPLETE_CHECKPOINT_BYTE_SNAPSHOT",
             "formal 4K handoff status mismatch")
        need(handoff.get("run_identity_sha256") == identity_sha,
             "formal 4K handoff identity mismatch")
        if formal.get("expected_handoff_producer_sha256"):
            need(handoff.get("producer_sha256") == formal["expected_handoff_producer_sha256"],
                 "formal 4K handoff producer pin mismatch")
        need(audit.get("status") ==
             "PASS_ACTUAL_COMPLETE_PRODUCTION_CHECKPOINT_FINAL_VALIDATION_AND_NATIVE_COUNTERS",
             "formal 4K audit status mismatch")
        need(audit.get("checkpoint_handoff_file") == handoff_path
             and audit.get("checkpoint_handoff_sha256") == read_rows[handoff_id]["sha256"],
             "formal 4K audit does not bind its handoff")
        need(audit.get("checkpoint") == handoff.get("checkpoint"),
             "formal 4K audit checkpoint differs from handoff")
        _verify_checkpoint_artifact_stats(handoff,
            formal["checkpoint_artifact_stat_ids"], by_id, values, authorized_root)
        need(audit.get("checkpoint_artifacts") == handoff.get("artifacts"),
             "formal 4K audit artifact roster differs from handoff")
        need(audit.get("run_identity_sha256") == identity_sha
             and audit.get("seq_len") == 4096,
             "formal 4K audit identity/sequence mismatch")
        need(audit.get("step") == formal.get("expected_updates")
             and audit.get("tokens") == formal.get("expected_tokens"),
             "formal 4K audit final geometry mismatch")
        if formal.get("expected_audit_producer_sha256"):
            need(audit.get("producer_sha256") == formal["expected_audit_producer_sha256"],
                 "formal 4K audit producer pin mismatch")
    native_step = None
    if not isinstance(native, dict):
        gaps.append("FORMAL_4K_FULL_NATIVE_OBSERVER_RECEIPT_NOT_YET_PUBLISHED")
    else:
        need(native.get("status") ==
             "PASS_ACTUAL_NATIVE_CHECKPOINT_STRUCTURAL_AND_FULL_CONTROL_STATE",
             "formal 4K native admission status mismatch")
        need(native.get("run_identity_sha256") == identity_sha,
             "formal 4K native admission identity mismatch")
        native_step = native.get("step")
        need(type(native_step) is int and native_step > 0,
             "formal native receipt step malformed")
        need(isinstance(native.get("metadata_sha256"), str)
             and SHA256.fullmatch(native["metadata_sha256"]) is not None,
             "formal native metadata digest missing")
        scalar_names = {"dataloader.consumed_samples", "dataloader.seq_len", "lr_scheduler.last_epoch",
                        "train_state.global_tokens_seen", "train_state.samples_consumed", "train_state.step"}
        actual = native.get("actual_scalars")
        samples = native_step * formal.get("samples_per_update", 1024)
        expected_scalars = {"dataloader.consumed_samples": samples, "dataloader.seq_len": 4096,
            "lr_scheduler.last_epoch": native_step,
            "train_state.global_tokens_seen": native_step * 4_194_304,
            "train_state.samples_consumed": samples, "train_state.step": native_step}
        need(isinstance(actual, dict) and set(actual) == scalar_names and actual == expected_scalars,
             "formal native six-scalar values do not match 4K geometry")
        need(native.get("optimizer_lr_groups") == 164
             and native.get("adam_counter_groups") == 164 and native.get("rng_ranks") == 8,
             "formal native optimizer/RNG rosters are incomplete")
        if isinstance(handoff, dict):
            need(native.get("metadata_sha256") == handoff.get("metadata_sha256")
                 and native.get("checkpoint") == handoff.get("checkpoint"),
                 "formal native receipt does not bind handoff metadata/checkpoint")
        if native_step != formal.get("expected_updates"):
            gaps.append("FORMAL_4K_TERMINAL_NATIVE_RECEIPT_NOT_YET_PUBLISHED")
        if not isinstance(native_live, dict):
            gaps.append("FORMAL_4K_NATIVE_LIVE_STATUS_UNAVAILABLE")
        else:
            need(native_live.get("status") == "PASS_LATEST_COMPLETED_NATIVE_CHECKPOINT_CONTROL_STATE"
                 and native_live.get("latest_complete_step") == native_step,
                 "formal 4K live native observer does not identify the admitted checkpoint")
            admission_entry = by_id[formal["native_admission_id"]]
            expected_admission_path = os.path.join(authorized_root, admission_entry["path"])
            need(native_live.get("latest_admission") == expected_admission_path,
                 "formal native live row points outside the exact allowlist receipt")

    waiting_gaps = {"FORMAL_4K_RESULT_NOT_YET_PUBLISHED",
                    "FORMAL_4K_ACCOUNTING_NOT_YET_PUBLISHED",
                    "FORMAL_4K_HANDOFF_OR_NATIVE_AUDIT_NOT_YET_PUBLISHED",
                    "FORMAL_4K_FULL_NATIVE_OBSERVER_RECEIPT_NOT_YET_PUBLISHED",
                    "FORMAL_4K_TERMINAL_NATIVE_RECEIPT_NOT_YET_PUBLISHED"}
    state = ("WAITING_FOR_4K_RESULT_HANDOFF_AUDIT_OR_NATIVE_RECEIPT"
             if set(gaps) & waiting_gaps else
             "FORMAL_4K_PARENT_ARTIFACTS_BOUND_NOT_QUALIFIED")
    return {"state": state, "attempt_id": attempt_id, "identity_sha256": identity_sha,
            "native_step": native_step, "gaps": gaps}


def _verify_observer_source_inputs(role, record, plan, by_id, reader):
    expected = plan["producer_input_pins"].get(role)
    actual = record.get("source_inputs")
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return False
    if set(actual) != set(expected):
        return False
    for path, pin in expected.items():
        if actual.get(path) != pin["sha256"]:
            return False
        identifier = pin.get("file_id")
        if identifier is not None:
            row = next((item for item in reader.rows if item["id"] == identifier), None)
            if row is None or row.get("sha256") != pin["sha256"]:
                return False
    return True


def collect(plan, plan_bytes):
    by_id = _validate_plan(plan)
    root = plan["authorized_root"]
    reader = BoundedReader(root, plan["max_total_read_bytes"], plan_bytes=plan_bytes)
    values = {}
    initial = plan["read_sets"]["always"]
    health_id = plan["controller"]["health_id"]
    need(health_id in initial, "chain health must be in always read_set")
    for identifier in initial:
        if identifier == health_id:
            continue
        entry = by_id[identifier]
        values[identifier] = _read_entry(reader, entry, plan)
    controller = plan["controller"]
    for identifier in (controller["entry_source_id"], controller["pipeline_source_id"],
                       controller["collector_source_id"], controller["config_id"]):
        if values.get(identifier) is None:
            entry = by_id[identifier]
            values[identifier] = _read_entry(reader, entry, plan)
    process_before_health = _proc_sample(controller)
    health = reader.read(by_id[health_id], parse=True, max_depth=plan["max_json_depth"],
                         max_nodes=plan["max_json_nodes"])
    values[health_id] = health
    need(isinstance(health, dict), "chain health must be JSON object")
    need(health.get("config_sha256") == controller["config_sha256"],
         "chain health frozen config SHA differs")
    need(type(health.get("pid")) is int and health["pid"] == controller["pid"],
         "chain health writer PID differs from authorized historical process identity")
    chain_selection, seq, phase = _chain_selection(health, plan)
    source_pin_ids = (controller["entry_source_id"], controller["pipeline_source_id"],
                      controller["collector_source_id"])
    for identifier in source_pin_ids:
        expected = by_id[identifier].get("expected_sha256")
        need(expected is not None, "controller source allowlist entries must have frozen SHA pins")

    active_chain = chain_selection not in ("stopped", "terminal")
    if active_chain:
        _assert_live_process(process_before_health, controller)
        age = _utc_age(health.get("updated_at"))
        need(-10 <= age <= plan["freshness_seconds"], "active chain health heartbeat is stale/future")
        process_after_health = _proc_sample(controller)
        _assert_live_process(process_after_health, controller)
        controller_state = "LIVE_MATCHED"
    else:
        age = _utc_age(health.get("updated_at")) if health.get("updated_at") else None
        if process_before_health is None:
            controller_state = "HISTORICAL_WRITER_EXITED"
        elif (process_before_health["start_ticks"] == controller["start_ticks"]
              and process_before_health["cmdline_sha256"] == controller["cmdline_sha256"]):
            controller_state = "TERMINAL_OR_STOPPED_WRITER_STILL_PRESENT"
        else:
            controller_state = "HISTORICAL_PID_REUSED_OR_COMMAND_CHANGED"

    set_key = chain_selection
    read_ids = plan["read_sets"].get(set_key)
    need(isinstance(read_ids, list), "plan has no exact conditional read_set for selected chain state")
    for identifier in read_ids:
        if identifier in values:
            continue
        entry = by_id[identifier]
        values[identifier] = _read_entry(reader, entry, plan)

    outputs = {"schema_version": 1, "collector_status": "OBSERVED_METADATA_ONLY_NO_QUALIFICATION",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "chain": {"source_status": health.get("status"), "selection": chain_selection,
                  "seq_len": seq, "phase": phase, "config_sha256": health.get("config_sha256"),
                  "freshness_age_seconds": age},
        "controller_binding": {"state": controller_state},
        "identity_binding": {"status": "NOT_APPLICABLE"}, "attempt": None,
        "stage": None, "observer_summaries": {},
        "native_evidence": {"status": "GAP_FULL_NATIVE_RECEIPT_UNAVAILABLE"},
        "validation": {"receipt_count": 0, "receipts": []},
        "capability_record": {"status": "NOT_ASSESSED_BY_COLLECTOR"},
        "gaps": [],
        "read_accounting": {"plan_bytes": plan_bytes, "artifact_bytes": reader.used-plan_bytes,
                            "total_bytes": reader.used, "total_cap": reader.total_cap,
                            "files": reader.rows}, "source_pins": {}}
    if chain_selection == "stopped":
        outputs["gaps"].append("CHAIN_STOPPED_REQUIRES_REVIEW")
    elif chain_selection == "terminal":
        outputs["gaps"].append("CHAIN_TERMINAL_STATUS_NOT_REQUALIFIED_BY_COLLECTOR")
    elif chain_selection == "initializing":
        outputs["gaps"].append("CHAIN_HAS_NO_SELECTED_LONG_STAGE_YET")

    for entry in by_id.values():
        if entry["id"] not in values or values[entry["id"]] is None or not isinstance(values[entry["id"]], dict):
            continue
        summary = _summary(entry.get("role"), values[entry["id"]])
        if summary is None:
            continue
        if entry.get("role") in ("long_observer_live", "validation_live", "native_4k_live"):
            if not _verify_observer_source_inputs(entry["role"], values[entry["id"]],
                                                   plan, by_id, reader):
                raise CollectorError("observer source_inputs do not match externally pinned source closure")
            outputs["observer_summaries"][entry["id"]] = summary
            try:
                observer_age = _utc_age(values[entry["id"]].get("updated_at"))
            except CollectorError:
                observer_age = None
            if observer_age is None or not -10 <= observer_age <= plan["observer_freshness_seconds"]:
                outputs["gaps"].append("OBSERVER_HEARTBEAT_STALE_OR_MISSING:" + entry["id"])
            status = values[entry["id"]].get("status")
            if status in ("LONG_STAGE_OBSERVER_ERROR_REQUIRES_REVIEW",
                          "VALIDATION_OBSERVER_ERROR_FAIL_CLOSED",
                          "FAIL_CLOSED_NATIVE_CHECKPOINT_STATE_OBSERVER"):
                outputs["gaps"].append("OBSERVER_ERROR:" + entry["id"])
            if values[entry["id"]].get("alerts"):
                outputs["gaps"].append("OBSERVER_ALERTS_PRESENT:" + entry["id"])
            if seq in STAGES and entry.get("role") == "long_observer_live":
                row = values[entry["id"]].get("stages", {}).get(str(seq))
                if not isinstance(row, dict) or row.get("status") == "NOT_STARTED":
                    outputs["gaps"].append("LONG_STAGE_OBSERVER_HAS_NO_SELECTED_STAGE_ROW")
                else:
                    outputs["gaps"].append("LONG_STAGE_LR_COUNTER_ROW_NOT_ATTEMPT_OR_IDENTITY_BOUND")
                    if any(check.get("status") == "FAIL"
                           for check in row.get("actual_lr_checks", []) if isinstance(check, dict)):
                        outputs["gaps"].append("LONG_STAGE_OBSERVED_LR_MISMATCH")
            if seq in STAGES and entry.get("role") == "validation_live":
                row = values[entry["id"]].get("stages", {}).get(str(seq))
                if not isinstance(row, dict):
                    outputs["gaps"].append("VALIDATION_OBSERVER_HAS_NO_SELECTED_STAGE_ROW")
                elif row.get("status") in ("WAITING_FIRST_ATTEMPT", "WAITING_COMPLETE_VALIDATION"):
                    outputs["gaps"].append("VALIDATION_OBSERVER_WAITING_FOR_RECEIPTS")
        elif entry.get("role") == "capability_admission":
            outputs["capability_record"] = {"status": "SOURCE_REPORT_PRESENT_NOT_RECOMPUTED",
                "producer_status": summary.get("producer_status"), "seq_len": summary.get("seq_len"),
                "step": summary.get("step"), "suite_statuses": summary.get("suite_statuses", {})}
        elif entry.get("role") == "native_admission_4k":
            outputs["native_evidence"] = {"status": "4K_SOURCE_RECEIPT_PRESENT_NOT_REQUALIFIED",
                "step": summary.get("step"), "metadata_sha256": summary.get("metadata_sha256"),
                "adam_counter_groups": summary.get("adam_counter_groups"),
                "optimizer_lr_groups": summary.get("optimizer_lr_groups"),
                "rng_ranks": summary.get("rng_ranks")}

    if seq in STAGES:
        stage_map = plan.get("stage_bindings", {}).get(str(seq))
        need(isinstance(stage_map, dict) and stage_map.get("seq_len") == seq,
             "selected stage absent from exact stage_bindings plan")
        checked = _check_stage(stage_map, plan["allowlist"], values,
                               {r["id"]: r for r in reader.rows}, root)
        outputs["identity_binding"] = checked["identity_binding"]
        outputs["attempt"] = checked["attempt"]
        outputs["stage"] = {"seq_len": seq, "phase": phase,
                             "preparation_status": values.get(stage_map.get("preparation_id"), {}).get("status")
                             if isinstance(values.get(stage_map.get("preparation_id")), dict) else None,
                             "checkpoint_artifact_stat_count": checked["checkpoint_artifact_stat_count"]}
        attempt_value = values.get(stage_map.get("attempt_id"))
        completion_value = values.get(stage_map.get("completion_id"))
        result_value = values.get(stage_map.get("result_id"))
        handoff_value = values.get(stage_map.get("handoff_id"))
        audit_value = values.get(stage_map.get("audit_id"))
        prep_value = values.get(stage_map.get("preparation_id"))
        if phase == "preparing":
            progress = ("WAITING_FOR_STAGE_PREPARATION_PUBLICATION"
                        if not isinstance(prep_value, dict) else "STAGE_PREPARATION_PUBLISHED")
        elif phase == "training":
            if isinstance(attempt_value, dict) and attempt_value.get("status") == "RUNNING":
                progress = "STAGE_TRAINING_IN_PROGRESS"
            elif (isinstance(attempt_value, dict) and attempt_value.get("status") == "FAIL") or (
                    isinstance(completion_value, dict) and completion_value.get("status") != "PASS"):
                progress = "STAGE_TRAINING_FAILED"
            elif not all(isinstance(value, dict) for value in
                         (completion_value, result_value, handoff_value, audit_value)):
                progress = "WAITING_FOR_TERMINAL_TRAINING_PUBLICATIONS"
            else:
                progress = "TRAINING_TERMINAL_ARTIFACTS_PUBLISHED_NOT_QUALIFIED"
        else:
            training_terminal = all(isinstance(value, dict) for value in
                                    (completion_value, result_value, handoff_value, audit_value))
            if not training_terminal:
                progress = "WAITING_FOR_TERMINAL_TRAINING_PUBLICATIONS"
            elif isinstance(attempt_value, dict) and attempt_value.get("status") == "FAIL":
                progress = "STAGE_TRAINING_FAILED"
            elif phase == "measuring_baseline":
                progress = "BASELINE_MEASUREMENT_IN_PROGRESS"
            else:
                progress = "CANDIDATE_MEASUREMENT_IN_PROGRESS"
        outputs["stage"]["observed_progress"] = progress
        outputs["validation"] = {"receipt_count": len(checked["validation_receipts"]),
                                 "receipts": checked["validation_receipts"]}
        outputs["native_evidence"] = {"status": checked["native_evidence_status"]}
        outputs["capability_record"] = {"status": "SOURCE_REPORT_PRESENT_NOT_RECOMPUTED",
            "producer_status": checked["capability_source_status"],
            "suite_statuses": checked["capability_suite_statuses"]}
        outputs["gaps"].extend(checked["gaps"])
    elif chain_selection == "formal_wait":
        formal = plan.get("formal_4k_bindings", {})
        formal_state = _check_formal_4k(formal, values,
            {row["id"]: row for row in reader.rows}, plan["allowlist"], root)
        outputs["chain"]["formal_gate"] = formal_state["state"]
        outputs["chain"]["formal_attempt_id"] = formal_state.get("attempt_id")
        outputs["gaps"].extend(formal_state["gaps"])
        if formal_state.get("identity_sha256"):
            outputs["identity_binding"] = {"status": "4K_IDENTITY_CANONICAL_SEAL_MATCHED",
                "runtime_identity_sha256": formal_state["identity_sha256"]}
        if formal_state.get("attempt_id"):
            formal_info = values.get(formal.get("attempt_id"), {})
            outputs["attempt"] = {"attempt_id": formal_state["attempt_id"],
                "status": formal_info.get("status") if isinstance(formal_info, dict) else None}
        if formal_state.get("native_step") is not None:
            outputs["native_evidence"] = {"status": "4K_SOURCE_RECEIPT_PRESENT_NOT_REQUALIFIED",
                "step": formal_state["native_step"]}

    if active_chain:
        _assert_live_process(_proc_sample(controller), controller)
        health_after = stat_nofollow(reader.path_for(by_id[controller["health_id"]]["path"]))
        need(_stat_signature(health_after) == reader.stat_by_id[controller["health_id"]],
             "health file changed during collection")
        age_after = _utc_age(health.get("updated_at"))
        need(-10 <= age_after <= plan["freshness_seconds"],
             "active chain heartbeat became stale during collection")
    row_by_id = {row["id"]: row for row in reader.rows}
    all_pin_ids = set((*source_pin_ids, controller["config_id"]))
    for path_pins in plan["producer_input_pins"].values():
        all_pin_ids.update(pin["file_id"] for pin in path_pins.values() if pin.get("file_id"))
    outputs["source_pins"] = {identifier: row_by_id[identifier]["sha256"]
                              for identifier in sorted(all_pin_ids) if identifier in row_by_id}
    need(set(outputs) == TOP_KEYS, "output key allowlist changed")
    _assert_output_safe(outputs)
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        plan, plan_bytes = _read_plan(args.plan, args.plan_sha256)
        output = collect(plan, plan_bytes)
        sys.stdout.write(json.dumps(output, sort_keys=True, indent=2, allow_nan=False) + "\n")
        return 0
    except Exception as error:
        safe = {"schema_version": 1, "collector_status": "COLLECTOR_GAP_OR_ERROR",
                "error_code": type(error).__name__,
                "scope": "READ_ONLY_METADATA_ONLY_NOT_QUALIFICATION"}
        need(set(safe) == {"schema_version", "collector_status", "error_code", "scope"},
             "error output key allowlist changed")
        sys.stdout.write(json.dumps(safe, sort_keys=True) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

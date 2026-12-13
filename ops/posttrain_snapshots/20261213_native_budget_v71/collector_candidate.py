"""Stage-aware observer plus opt-in, root-ticketed bounded native-control worker.

Candidate only. This module never promotes selected controls to full tensor finiteness,
full checkpoint qualification, RNG engine restoration, or origin-stage provenance.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import resource
import stat
import subprocess
import sys
import tempfile

import stage_collector_v3 as stage_v3

SCHEMA = "stage-native-admission-scope-v1"
MAX_SCOPE_BYTES = 32 * 1024
MAX_BUILDER_AUTHORITY_BYTES = 1 << 20
MAX_TICKET_BYTES = 1 << 20
MAX_BUILDER_RESULT_BYTES = 1 << 20
MAX_WORKER_STREAM_READ_BYTES = 2 * (64 * 1024 + 1)
WORKER_SHA256 = "0527af810eb8e4ca902f7a08b6400f78a94836d4ec24f970d373500548a0b4e0"
V3_SHA256 = "21c67b34d7c4d7e85ac527e3881a84d9c6458b0226eb384ffd7795b1c1a41b11"
DECODER_SHA256 = {
    "dcp_metadata_decoder.py": "057417c5ed0d09a22db52bce469d0ebb413c7bfaa9e96c313335f3dbabd06214",
    "control_zip_decoder.py": "59779ce7f7501f78f217b9db2a2b7bcbfe369da532ad42374c2857a07fc0202f",
    "rng_pickle_decoder.py": "c071aa9b04dc2f4441bca68ab76e73384e17ef7e0364f9ceae9af0463cf034b1",
}
SCOPE_FIELDS = {
    "schema", "issued_at_utc", "expires_at_utc", "plan_path", "plan_sha256",
    "native_ticket_path", "native_ticket_sha256", "builder_authority_path", "builder_result_path",
    "builder_result_sha256", "builder_authority_sha256", "builder_sha256",
    "parent_scope_cap_bytes", "stage_seq_len", "stage_run",
    "attempt_id", "step", "runtime_identity_sha256", "resolved_config_sha256",
    "checkpoint_path", "collector_sha256", "worker_sha256", "global_read_cap_bytes",
    "worker_timeout_seconds", "scope_id",
}
TICKET_FIELDS = {
    "schema_version", "run_identity_path", "run_identity_file_sha256", "run_identity_sha256",
    "resolved_config_path", "resolved_config_file_sha256", "seq_len", "attempt_id",
    "checkpoint_path", "checkpoint_dir_stat", "step", "metadata_path", "metadata_sha256",
    "reference_metadata_path", "reference_metadata_sha256", "micro_batch_size", "grad_accum",
    "world_size", "metadata_byte_cap", "control_payload_byte_cap", "all_layer_byte_cap",
    "counter_keys", "lr_keys", "rng_key", "file_pins", "control_rows", "decoder_sha256",
}

class AdmissionError(ValueError):
    pass

def need(ok, message):
    if not ok:
        raise AdmissionError(message)

def _sha(s):
    return type(s) is str and re.fullmatch(r"[0-9a-f]{64}", s) is not None

def _path_parts(path):
    need(type(path) is str and path.startswith("/"), "absolute path required")
    parts = path.split("/")[1:]
    need(parts and all(x not in ("", ".", "..") and "\\" not in x for x in parts),
         "unsafe path component")
    return parts

def _open_dir(path):
    need(hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"), "no-follow directory open unavailable")
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in _path_parts(path):
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd); fd = nxt
        need(stat.S_ISDIR(os.fstat(fd).st_mode), "path parent not directory")
        return fd
    except Exception:
        os.close(fd)
        raise

def _safe_read(path, cap, expected_sha):
    parts = _path_parts(path)
    parent = "/" + "/".join(parts[:-1]) if len(parts) > 1 else "/"
    pfd = _open_dir(parent)
    fd = None
    try:
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=pfd)
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_size <= cap and before.st_nlink == 1,
             "input must be single-link bounded regular file")
        chunks, got = [], 0
        while got < before.st_size:
            block = os.read(fd, min(65536, before.st_size-got))
            need(block, "short read")
            chunks.append(block); got += len(block)
        after = os.fstat(fd)
        path_after = os.stat(parts[-1], dir_fd=pfd, follow_symlinks=False)
        key = lambda s: (s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        raw = b"".join(chunks)
        need(key(before) == key(after) == key(path_after) and got == before.st_size,
             "input changed while read")
        digest = hashlib.sha256(raw).hexdigest()
        if expected_sha is not None:
            need(digest == expected_sha, "externally pinned SHA mismatch")
        return raw, {"path":path,"bytes":got,"sha256":digest,"device":before.st_dev,
                     "inode":before.st_ino,"mtime_ns":before.st_mtime_ns,"role":"scope_or_ticket"}
    finally:
        if fd is not None: os.close(fd)
        os.close(pfd)

def _pairs(pairs):
    out = {}
    for k,v in pairs:
        if k in out: raise AdmissionError("duplicate JSON key")
        out[k] = v
    return out

def _finite_float(token):
    value = float(token)
    need(math.isfinite(value), "JSON float is not finite")
    return value

def _json(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_float=_finite_float,
                          parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except AdmissionError: raise
    except Exception as exc: raise AdmissionError("strict JSON parse failed") from exc

def _utc(value):
    need(type(value) is str, "UTC timestamp missing")
    try: dt = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc: raise AdmissionError("UTC timestamp malformed") from exc
    need(dt.tzinfo is not None, "UTC timestamp requires timezone")
    return dt.astimezone(datetime.timezone.utc)

def _scope(raw, external_sha):
    need(hashlib.sha256(raw).hexdigest() == external_sha, "scope digest mismatch")
    x = _json(raw)
    need(type(x) is dict and set(x) == SCOPE_FIELDS and x.get("schema") == SCHEMA,
         "scope exact schema mismatch")
    for k in ("plan_sha256","native_ticket_sha256","builder_result_sha256",
              "builder_authority_sha256","builder_sha256","runtime_identity_sha256",
              "resolved_config_sha256","collector_sha256","worker_sha256"):
        need(_sha(x[k]), "bad scope hash: "+k)
    need(x["worker_sha256"] == WORKER_SHA256, "worker source pin mismatch")
    need(type(x["stage_seq_len"]) is int and x["stage_seq_len"] in (16384,65536), "unsupported long stage")
    need(type(x["attempt_id"]) is str and 1 <= len(x["attempt_id"]) <= 128, "attempt id invalid")
    need(type(x["step"]) is int and x["step"] > 0, "scope step invalid")
    need(type(x["scope_id"]) is str and 1 <= len(x["scope_id"]) <= 128, "scope id invalid")
    minimum_preflight = MAX_SCOPE_BYTES + MAX_BUILDER_AUTHORITY_BYTES + MAX_BUILDER_RESULT_BYTES + MAX_TICKET_BYTES + (256<<10) + stage_v3.PLAN_MAX_BYTES
    need(type(x["global_read_cap_bytes"]) is int and minimum_preflight <= x["global_read_cap_bytes"] <= 64<<20,
         "global byte cap cannot reserve bounded scope/source/plan/ticket reads")
    need(type(x["parent_scope_cap_bytes"]) is int and 1 <= x["parent_scope_cap_bytes"] <= 64<<20
         and x["global_read_cap_bytes"] <= x["parent_scope_cap_bytes"],
         "parent scope cap invalid or smaller than collector read cap")
    need(type(x["worker_timeout_seconds"]) is int and 1 <= x["worker_timeout_seconds"] <= 180,
         "worker timeout invalid")
    now = datetime.datetime.now(datetime.timezone.utc)
    issued, expires = _utc(x["issued_at_utc"]), _utc(x["expires_at_utc"])
    need(issued <= now <= expires and expires > issued and (expires-issued).total_seconds() <= 3600,
         "root scope is not currently fresh")
    for k in ("plan_path","native_ticket_path","builder_authority_path","builder_result_path","stage_run","checkpoint_path"):
        _path_parts(x[k])
    need(x["builder_result_path"] != x["native_ticket_path"],
         "builder result wrapper and flat worker ticket must be separate inputs")
    need(len({x["plan_path"],x["native_ticket_path"],x["builder_authority_path"],
              x["builder_result_path"]}) == 4,
         "root-controlled plan, authority, result, and ticket paths must be distinct")
    need(x["checkpoint_path"].startswith(x["stage_run"].rstrip("/")+"/"),
         "checkpoint path is outside observed stage_run")
    return x

def _row(outputs, file_id):
    rows = [r for r in outputs["read_accounting"]["files"] if r.get("id") == file_id]
    need(len(rows) == 1 and _sha(rows[0].get("sha256")), "source row was not read exactly once")
    return rows[0]

def _bind_ticket(ticket, scope, outputs, plan):
    need(type(ticket) is dict and set(ticket) == TICKET_FIELDS, "native ticket exact worker schema mismatch")
    need(ticket["seq_len"] == scope["stage_seq_len"] and ticket["attempt_id"] == scope["attempt_id"],
         "native ticket stage/attempt does not bind current observation")
    need(ticket["run_identity_sha256"] == scope["runtime_identity_sha256"]
         and ticket["resolved_config_file_sha256"] == scope["resolved_config_sha256"],
         "native ticket identity/config hash differs from scope")
    need(ticket["checkpoint_path"] == scope["checkpoint_path"] and ticket["step"] == scope["step"],
         "native ticket checkpoint/step differs from scope")
    stage_map = plan["stage_bindings"][str(scope["stage_seq_len"])]
    by_id = {e["id"]:e for e in plan["allowlist"]}
    root = plan["authorized_root"]
    identity_row = _row(outputs, stage_map["identity_id"])
    config_row = _row(outputs, stage_map["resolved_config_id"])
    identity_path = os.path.join(root, by_id[stage_map["identity_id"]]["path"])
    config_path = os.path.join(root, by_id[stage_map["resolved_config_id"]]["path"])
    need(ticket["run_identity_path"] == identity_path
         and ticket["run_identity_file_sha256"] == identity_row["sha256"],
         "worker ticket identity file differs from collector observation")
    need(ticket["resolved_config_path"] == config_path
         and ticket["resolved_config_file_sha256"] == config_row["sha256"],
         "worker ticket config file differs from collector observation")
    need(ticket["all_layer_byte_cap"] > 0 and ticket["decoder_sha256"] == DECODER_SHA256,
         "worker ticket cap or decoder pins mismatch")
    need(type(ticket["step"]) is int and 1 <= ticket["step"] <= stage_map["expected_updates"],
         "native checkpoint step is outside frozen stage update budget")
    need(ticket["checkpoint_path"] == os.path.join(scope["stage_run"],"checkpoint","step-"+str(ticket["step"])),
         "native checkpoint path differs from observed run and ticketed step")
    return ticket

def _bind_builder_result(result, scope, authority, authority_raw, outputs, plan, source_rows):
    fields = {"schema", "status", "qualification", "authority_sha256", "authority_id",
        "ticket_candidate", "builder_read_bytes", "builder_source_sha256", "builder_read_bytes_total",
        "collector_budget_reserved_bytes", "worker_budget_reserved_bytes", "scope_budget_reserved_bytes",
        "scope_cap_bytes", "attempt_provenance_status", "formal_release"}
    need(type(result) is dict and set(result) == fields
         and result.get("schema") == "long-native-worker-ticket-builder-result-v1",
         "builder result exact schema mismatch")
    need(result["status"] == "NOT_EXECUTED_TICKET_CANDIDATE"
         and result["qualification"] == "NOT_RUN" and result["formal_release"] is False,
         "builder result must remain a non-qualified candidate")
    need(result["authority_sha256"] == scope["builder_authority_sha256"],
         "builder result does not bind root-issued authority SHA")
    need(type(authority) is dict and authority.get("schema") == "long-native-ticket-authority-v1"
         and hashlib.sha256(authority_raw).hexdigest() == scope["builder_authority_sha256"],
         "root authority schema or externally pinned bytes mismatch")
    need(result["attempt_provenance_status"] ==
         "AUTHORITY_ATTEMPT_LABEL_ONLY_CURRENT_ATTEMPT_FILE_NOT_READ",
         "builder result attempt-provenance status is unexpected")
    source_hashes = result["builder_source_sha256"]
    source_roles = {"builder_source", "worker_source", "metadata_decoder_source",
                    "control_decoder_source", "rng_decoder_source"}
    need(type(source_hashes) is dict and set(source_hashes) == source_roles
         and all(_sha(value) for value in source_hashes.values())
         and source_hashes["builder_source"] == scope["builder_sha256"],
         "builder result source pins do not match root scope")
    auth_pins = authority.get("source_pins")
    need(type(auth_pins) is dict and auth_pins.get("builder_sha256") == scope["builder_sha256"]
         and auth_pins.get("worker_sha256") == WORKER_SHA256
         and auth_pins.get("decoder_sha256") == DECODER_SHA256,
         "authority source pins differ from collector pins")
    byte_roles = {"authority", "builder_source", "worker_source", "metadata_decoder_source",
                  "control_decoder_source", "rng_decoder_source", "identity", "resolved_config",
                  "reference_metadata", "checkpoint_metadata"}
    read_bytes = result["builder_read_bytes"]
    need(type(read_bytes) is dict and set(read_bytes) == byte_roles
         and all(type(value) is int and value >= 0 for value in read_bytes.values()),
         "builder read-byte ledger schema invalid")
    stage_map = plan["stage_bindings"][str(scope["stage_seq_len"])]
    by_id = {entry["id"]: entry for entry in plan["allowlist"]}
    root = plan["authorized_root"]
    identity = _row(outputs, stage_map["identity_id"])
    config = _row(outputs, stage_map["resolved_config_id"])
    auth_identity = authority.get("run_identity")
    auth_config = authority.get("resolved_config")
    auth_reference = authority.get("reference_metadata")
    auth_checkpoint = authority.get("checkpoint")
    need(all(type(item) is dict for item in
         (auth_identity,auth_config,auth_reference,auth_checkpoint,
          auth_checkpoint.get("metadata") if type(auth_checkpoint) is dict else None)),
         "authority identity/config/metadata nesting malformed")
    auth_ref_stat = auth_reference.get("stat")
    auth_ck_meta_stat = auth_checkpoint["metadata"].get("stat")
    need(type(auth_ref_stat) is dict and type(auth_ck_meta_stat) is dict
         and type(auth_ref_stat.get("size_bytes")) is int
         and type(auth_ck_meta_stat.get("size_bytes")) is int,
         "authority metadata stat sizes are malformed")
    source_sizes = {os.path.basename(row["path"]): row["bytes"] for row in source_rows}
    source_digests = {os.path.basename(row["path"]): row["sha256"] for row in source_rows}
    expected_source_digests = {
        "builder_source": source_digests.get("builder.py"),
        "worker_source": source_digests.get("worker_candidate.py"),
        "metadata_decoder_source": source_digests.get("dcp_metadata_decoder.py"),
        "control_decoder_source": source_digests.get("control_zip_decoder.py"),
        "rng_decoder_source": source_digests.get("rng_pickle_decoder.py"),
    }
    need(source_hashes == expected_source_digests,
         "builder source hash ledger differs from collector-opened pinned source bytes")
    expected_reads = {
        "authority": len(authority_raw),
        "builder_source": source_sizes.get("builder.py", -1),
        "worker_source": source_sizes.get("worker_candidate.py", -1),
        "metadata_decoder_source": source_sizes.get("dcp_metadata_decoder.py", -1),
        "control_decoder_source": source_sizes.get("control_zip_decoder.py", -1),
        "rng_decoder_source": source_sizes.get("rng_pickle_decoder.py", -1),
        "identity": identity["bytes"], "resolved_config": config["bytes"],
        "reference_metadata": auth_ref_stat["size_bytes"],
        "checkpoint_metadata": auth_ck_meta_stat["size_bytes"],
    }
    need(all(type(value) is int and value >= 0 for value in expected_reads.values())
         and read_bytes == expected_reads,
         "builder role ledger differs from authority and collector-observed inputs")
    identity_path = os.path.join(root, by_id[stage_map["identity_id"]]["path"])
    config_path = os.path.join(root, by_id[stage_map["resolved_config_id"]]["path"])
    need(auth_identity.get("path") == identity_path
         and auth_identity.get("file_sha256") == identity["sha256"]
         and auth_config.get("path") == config_path
         and auth_config.get("sha256") == config["sha256"],
         "authority identity/config differs from collector-observed files")
    authority_stage = authority.get("stage")
    need(type(authority_stage) is dict
         and authority_stage.get("seq_len") == scope["stage_seq_len"]
         and authority_stage.get("attempt_id") == scope["attempt_id"]
         and authority_stage.get("step") == scope["step"]
         and authority_stage.get("stage_run_path") == scope["stage_run"],
         "authority stage/run/attempt differs from root scope")
    builder_bytes = result["builder_read_bytes_total"]
    collector_bytes = result["collector_budget_reserved_bytes"]
    worker_bytes = result["worker_budget_reserved_bytes"]
    parent_cap = result["scope_cap_bytes"]
    for value, label, lo in ((builder_bytes,"builder total",1),(collector_bytes,"collector reserve",1),
                             (worker_bytes,"worker reserve",1),(parent_cap,"parent scope cap",1)):
        need(type(value) is int and value >= lo,"builder "+label+" is not an exact positive integer")
    need(builder_bytes == sum(read_bytes.values()),"builder read-byte total differs from role ledger")
    need(parent_cap == scope["parent_scope_cap_bytes"] and parent_cap <= 64<<20,
         "builder result parent cap differs from root scope")
    need(authority.get("scope_cap_bytes") == parent_cap
         and type(authority.get("builder_read_cap_bytes")) is int
         and builder_bytes <= authority["builder_read_cap_bytes"]
         and authority.get("collector_reserved_read_cap_bytes") == collector_bytes
         and authority.get("worker_all_layer_byte_cap") == worker_bytes,
         "B/C/W result differs from the externally pinned authority")
    need(result["scope_budget_reserved_bytes"] == builder_bytes+collector_bytes+worker_bytes
         and builder_bytes+collector_bytes+worker_bytes <= parent_cap,
         "builder B+C+W reservations do not fit root parent cap")
    need(type(result["ticket_candidate"]) is dict,"builder result has no worker-ticket candidate")
    return result["ticket_candidate"], {"builder_bytes":builder_bytes,
        "collector_bytes":collector_bytes,"worker_bytes":worker_bytes,
        "parent_cap":parent_cap,"read_bytes":read_bytes}

def _canonical_json(value):
    try: return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")
    except Exception as exc: raise AdmissionError("canonical builder/ticket JSON serialization failed") from exc

def _cap_worker_resources():
    cap = 128 << 20
    _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        cap = min(cap, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    need(hasattr(resource, "RLIMIT_FSIZE"), "file-size resource limit unavailable")
    out_cap = 64*1024+1
    _out_soft, out_hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    if out_hard != resource.RLIM_INFINITY:
        out_cap = min(out_cap, out_hard)
    resource.setrlimit(resource.RLIMIT_FSIZE, (out_cap, out_cap))

def _read_bounded_temp(handle, cap, label):
    before = os.fstat(handle.fileno())
    need(stat.S_ISREG(before.st_mode) and before.st_size <= cap, label+" exceeded disk output cap")
    handle.seek(0)
    raw = handle.read(cap+1)
    after = os.fstat(handle.fileno())
    need(len(raw) == before.st_size and before.st_size == after.st_size
         and before.st_ino == after.st_ino and before.st_dev == after.st_dev,
         label+" changed or exceeded fixed read bound")
    return raw

def _completed_worker_json(returncode, stdout, stderr):
    need(type(returncode) is int and returncode == 0, "native worker exited nonzero")
    need(len(stdout) <= 64*1024+1 and len(stderr) <= 64*1024+1, "worker response exceeds fixed cap")
    return _json(stdout)

def _verify_worker_sources(collector_sha, builder_sha):
    base = os.path.dirname(os.path.abspath(__file__))
    expected = {
        "collector_candidate.py": collector_sha,
        "builder.py": builder_sha,
        "stage_collector_v3.py": V3_SHA256,
        "worker_candidate.py": WORKER_SHA256,
        **DECODER_SHA256,
    }
    rows = []
    for name, sha in expected.items():
        _raw, row = _safe_read(os.path.join(base,name), 128<<10, sha)
        row["role"] = "pinned_candidate_source"
        rows.append(row)
    return rows

def collect_v4(plan_path, plan_sha, scope_path, scope_sha, collector_sha, *, execute_native):
    need(_sha(collector_sha), "external collector source SHA required")
    scope_raw, scope_row = _safe_read(scope_path, MAX_SCOPE_BYTES, scope_sha)
    scope = _scope(scope_raw, scope_sha)
    need(scope["collector_sha256"] == collector_sha, "scope does not bind exact collector source")
    source_rows = _verify_worker_sources(collector_sha, scope["builder_sha256"])
    source_bytes = sum(r["bytes"] for r in source_rows)
    need(scope["plan_path"] == plan_path and scope["plan_sha256"] == plan_sha,
         "scope does not bind exact collector plan")
    # Reserve the maximum fixed preflight extent before opening the plan. The
    # plan's own read cap is then reserved before any conditional artifact read.
    need(scope["global_read_cap_bytes"] >= scope_row["bytes"] + source_bytes + stage_v3.PLAN_MAX_BYTES,
         "global cap cannot reserve scope, pinned sources, and bounded plan")
    plan, plan_bytes = stage_v3._read_plan(plan_path, plan_sha)
    plan_cap = plan.get("max_total_read_bytes") if type(plan) is dict else None
    need(type(plan_cap) is int and plan_cap >= plan_bytes, "plan read budget is malformed")
    need(scope["global_read_cap_bytes"] >= scope_row["bytes"]+source_bytes+plan_cap
         +MAX_BUILDER_AUTHORITY_BYTES+MAX_BUILDER_RESULT_BYTES+MAX_TICKET_BYTES,
         "global cap cannot reserve V3 artifacts, authority, builder result, and worker ticket")
    outputs = stage_v3.collect(plan, plan_bytes)
    outputs["source_pins"].update({os.path.basename(r["path"]):r["sha256"] for r in source_rows})
    chain, stage, attempt = outputs["chain"], outputs["stage"], outputs["attempt"]
    need(chain.get("selection") == "stage_"+str(scope["stage_seq_len"])
         and chain.get("phase") == "training" and chain.get("seq_len") == scope["stage_seq_len"],
         "actual ContextPipeline status does not identify ticketed training stage")
    expected_run = plan.get("expected_stage_runs", {}).get(str(scope["stage_seq_len"]))
    need(type(stage) is dict and stage.get("seq_len") == scope["stage_seq_len"]
         and expected_run == scope["stage_run"],
         "scope stage_run differs from the path validated by V3 chain selection")
    need(outputs["identity_binding"].get("runtime_identity_sha256") == scope["runtime_identity_sha256"],
         "observed runtime identity does not match root scope")
    need(type(attempt) is dict and attempt.get("status") == "RUNNING"
         and attempt.get("attempt_id") == scope["attempt_id"],
         "current attempt is not the exact scoped RUNNING attempt")
    # V3 _check_stage has already verified the attempt's identity_sha256 against
    # the sealed run identity. Its summary omits that field; carry the verified
    # identity binding forward without pretending V3 emitted it directly.
    attempt["identity_sha256"] = outputs["identity_binding"]["runtime_identity_sha256"]
    stage["stage_run"] = expected_run
    stage["stage_run_binding"] = "V3_TRAINING_STATUS_MATCHED_FROZEN_EXPECTED_RUN"
    stage_map = plan["stage_bindings"][str(scope["stage_seq_len"])]
    need(stage.get("preparation_status") == "PASS_PREPARED_PRODUCTION_CONTEXT_STAGE",
         "selected stage preparation absent")
    scope_row["role"] = "root_native_scope"
    total_prior = scope_row["bytes"] + outputs["read_accounting"]["total_bytes"] + source_bytes
    need(total_prior <= scope["global_read_cap_bytes"], "collector/source reads exhaust global byte cap")
    if not execute_native:
        outputs["native_evidence"] = {"status":"FRESH_SCOPE_AND_STAGE_BOUND_PLAN_ONLY_NOT_RUN",
            "qualification":"NOT_RUN", "full_checkpoint_finite":"OPEN",
            "rng_engine_restore":"OPEN", "stage_provenance":"OBSERVED_CURRENT_ATTEMPT_ONLY"}
        outputs["read_accounting"]["files"].extend([scope_row]+source_rows)
        extra_bytes = scope_row["bytes"]+source_bytes
        outputs["read_accounting"]["artifact_bytes"] += extra_bytes
        outputs["read_accounting"]["total_bytes"] += extra_bytes
        outputs["read_accounting"]["global_cap_bytes"] = scope["global_read_cap_bytes"]
        outputs["gaps"] = [g for g in outputs["gaps"] if g !=
            "FULL_NATIVE_RECEIPT_UNAVAILABLE_WORKER_CANDIDATE_NOT_RUN_RNG_SCHEMA_UNVERIFIED"]
        outputs["gaps"].append("NATIVE_WORKER_NOT_EXECUTED_READ_PLAN_ONLY")
        return outputs

    authority_raw, authority_row = _safe_read(scope["builder_authority_path"],
        MAX_BUILDER_AUTHORITY_BYTES,scope["builder_authority_sha256"])
    authority_obj = _json(authority_raw)
    builder_result_raw, builder_result_row = _safe_read(scope["builder_result_path"],
        MAX_BUILDER_RESULT_BYTES,scope["builder_result_sha256"])
    builder_result = _json(builder_result_raw)
    candidate_ticket, join = _bind_builder_result(builder_result,scope,authority_obj,
        authority_raw,outputs,plan,source_rows)
    ticket_raw, ticket_row = _safe_read(scope["native_ticket_path"], MAX_TICKET_BYTES,
                                        scope["native_ticket_sha256"])
    ticket_obj = _json(ticket_raw)
    need(_canonical_json(candidate_ticket) == _canonical_json(ticket_obj),
         "flat worker ticket differs from root-pinned builder result candidate")
    ticket = _bind_ticket(ticket_obj, scope, outputs, plan)
    prior = total_prior + authority_row["bytes"] + builder_result_row["bytes"] + ticket_row["bytes"]
    remaining = join["worker_bytes"]
    need(prior + MAX_WORKER_STREAM_READ_BYTES <= join["collector_bytes"],
         "collector reservation does not cover measured inputs plus bounded child streams")
    need(scope["global_read_cap_bytes"] == join["collector_bytes"]+join["worker_bytes"],
         "collector global cap is not exactly reserved C plus worker W")
    need(join["builder_bytes"]+scope["global_read_cap_bytes"] <= join["parent_cap"],
         "measured builder B plus collector C and worker W exceed root parent cap")
    need(remaining > 0 and ticket["all_layer_byte_cap"] == join["worker_bytes"] == remaining,
         "worker ticket cap must equal exact remaining global read budget")
    builder_result_row["role"] = "root_builder_result"
    authority_row["role"] = "root_builder_authority"
    ticket_row["role"] = "root_worker_ticket"
    worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_candidate.py")
    argv = [sys.executable, worker_path, scope["native_ticket_path"],
            "--ticket-sha256", scope["native_ticket_sha256"],
            "--all-layer-byte-cap", str(remaining)]
    try:
        # Temporary files keep output off unbounded in-memory PIPE buffers. The
        # child RLIMIT_FSIZE caps each stream; parent reads only after exit.
        with tempfile.TemporaryFile() as out_file, tempfile.TemporaryFile() as err_file:
            cp = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=out_file,
                stderr=err_file, timeout=scope["worker_timeout_seconds"],
                close_fds=True, preexec_fn=_cap_worker_resources, check=False)
            stdout = _read_bounded_temp(out_file, 64*1024+1, "worker stdout")
            stderr = _read_bounded_temp(err_file, 64*1024+1, "worker stderr")
    except subprocess.TimeoutExpired as exc:
        raise AdmissionError("bounded native worker timed out; no qualification") from exc
    try: result = _completed_worker_json(cp.returncode, stdout, stderr)
    except Exception as exc: raise AdmissionError("worker failed, returned nonzero, or emitted invalid bounded JSON") from exc
    collector_actual = prior + len(stdout) + len(stderr)
    need(collector_actual <= join["collector_bytes"],
         "measured collector reads exceeded root-reserved C")
    read_bytes = result.get("read_bytes", {}) if type(result) is dict else {}
    worker_bytes = result.get("read_bytes_total", -1) if type(result) is dict else -1
    need(type(worker_bytes) is int and worker_bytes == sum(read_bytes.values())
         and all(type(v) is int and v >= 0 for v in read_bytes.values()),
         "worker read accounting malformed")
    need(worker_bytes <= remaining and total_prior+ticket_row["bytes"]+worker_bytes <= scope["global_read_cap_bytes"],
         "worker exceeded remaining global read budget")
    outputs["read_accounting"]["files"].extend([scope_row,authority_row,builder_result_row,ticket_row]+source_rows)
    outputs["read_accounting"]["worker_read_bytes"] = read_bytes
    outputs["read_accounting"]["worker_stdout_bytes"] = len(stdout)
    outputs["read_accounting"]["worker_stderr_bytes"] = len(stderr)
    outputs["read_accounting"]["worker_returncode"] = cp.returncode
    extra_bytes = scope_row["bytes"]+authority_row["bytes"]+builder_result_row["bytes"]+ticket_row["bytes"]+source_bytes+worker_bytes+len(stdout)+len(stderr)
    outputs["read_accounting"]["artifact_bytes"] += extra_bytes
    outputs["read_accounting"]["total_bytes"] += extra_bytes
    outputs["read_accounting"]["global_cap_bytes"] = scope["global_read_cap_bytes"]
    outputs["read_accounting"]["parent_scope_cap_bytes"] = join["parent_cap"]
    outputs["read_accounting"]["builder_read_bytes"] = join["read_bytes"]
    outputs["read_accounting"]["builder_read_bytes_total"] = join["builder_bytes"]
    outputs["builder_budget_join"] = {"status":"ROOT_SHA_BOUND_B_C_W_JOIN",
        "authority_path":scope["builder_authority_path"],
        "builder_authority_sha256":scope["builder_authority_sha256"],
        "builder_result_sha256":scope["builder_result_sha256"],
        "builder_bytes_B":join["builder_bytes"],"collector_bytes_C":join["collector_bytes"],
        "worker_cap_W":join["worker_bytes"],"parent_cap_P":join["parent_cap"],
        "measured_collector_prior_bytes":prior,"measured_collector_actual_bytes":collector_actual,
        "collector_stream_bytes":len(stdout)+len(stderr),
        "collector_reserved_bytes_C":join["collector_bytes"]}
    outputs["native_evidence"] = {"status":result.get("status"),
        "qualification":result.get("qualification"), "scope":"TICKETED_METADATA_AND_SELECTED_CONTROL_BYTES_ONLY",
        "full_checkpoint_tensor_finiteness":"OPEN", "adam_moment_tensor_finiteness":"OPEN",
        "rng_engine_restore":"OPEN", "stage_provenance":"OBSERVED_CURRENT_ATTEMPT_ONLY",
        "attempt_id":scope["attempt_id"], "seq_len":scope["stage_seq_len"],
        "stage_run_binding":stage.get("stage_run_binding"),
        "step":result.get("step"), "metadata_sha256":result.get("metadata_sha256"),
        "adam_counter_groups":result.get("adam_counter_groups"),
        "optimizer_lr_groups":result.get("optimizer_lr_groups"),
        "rng_ranks":result.get("rng_ranks")}
    outputs["gaps"] = [g for g in outputs["gaps"] if g !=
        "FULL_NATIVE_RECEIPT_UNAVAILABLE_WORKER_CANDIDATE_NOT_RUN_RNG_SCHEMA_UNVERIFIED"]
    if result.get("status") != "PASS_TICKETED_METADATA_AND_SELECTED_CONTROL_CHECKS":
        outputs["gaps"].append("TICKETED_NATIVE_CONTROL_READ_DID_NOT_PASS")
    else:
        outputs["gaps"].append("FULL_CHECKPOINT_AND_ADAM_MOMENT_TENSOR_FINITE_UNCHECKED")
    outputs["collector_status"] = "OBSERVED_METADATA_AND_BOUNDED_SELECTED_CONTROLS_NOT_QUALIFICATION"
    return outputs

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True); p.add_argument("--plan-sha256", required=True)
    p.add_argument("--scope", required=True); p.add_argument("--scope-sha256", required=True)
    p.add_argument("--collector-sha256", required=True)
    p.add_argument("--execute-native", action="store_true",
                   help="requires the exact fresh external root scope and worker ticket")
    a = p.parse_args(argv)
    try:
        result = collect_v4(a.plan,a.plan_sha256,a.scope,a.scope_sha256,a.collector_sha256,
                            execute_native=a.execute_native)
        sys.stdout.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"schema":"stage-native-admission-result-v1",
            "status":"FAIL_CLOSED_NO_QUALIFICATION","error_type":type(exc).__name__,
            "scope":"NO_FULL_CHECKPOINT_QUALIFICATION"},sort_keys=True)+"\n")
        return 2

if __name__ == "__main__":
    raise SystemExit(main())

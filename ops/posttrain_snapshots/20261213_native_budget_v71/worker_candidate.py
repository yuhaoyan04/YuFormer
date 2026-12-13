"""One-shot source-bounded read-only DCP control observer; candidate only."""
import argparse
import hashlib
import json
import math
import os
import re
import resource
import stat
import sys

from dcp_metadata_decoder import (BytesMetadataView, MetadataDecodeError,
    TensorMetadataView, decode_metadata, to_worker_contract)
from control_zip_decoder import DecodeError as ZipDecodeError, TensorDescriptor, decode_torch_save_control
from rng_pickle_decoder import (RngFormatError, decode_rng_payload,
                                summarize_rng_payload)

MAX_TICKET_BYTES = 1 << 20
MAX_JSON_BYTES = 1 << 20
MAX_METADATA_BYTES = 8 << 20
MAX_CONTROL_BYTES = 32 << 20
MAX_ALL_LAYER_BYTES = 64 << 20
MAX_SCALAR_CHUNK_BYTES = 64 << 10
MAX_RNG_CHUNK_BYTES = 1 << 20
MAX_SHARDS = 512
MAX_WORKER_AS = 128 << 20
TOKENS_PER_UPDATE = 4_194_304
STAGES = {16_384: (7_152, 256, 72), 65_536: (4_768, 64, 48)}
SCALARS = (
    "train_state.step", "lr_scheduler.last_epoch", "dataloader.seq_len",
    "train_state.samples_consumed", "dataloader.consumed_samples",
    "train_state.global_tokens_seen",
)
TICKET_FIELDS = {
    "schema_version", "run_identity_path", "run_identity_file_sha256", "run_identity_sha256",
    "resolved_config_path", "resolved_config_file_sha256", "seq_len", "attempt_id",
    "checkpoint_path", "checkpoint_dir_stat", "step", "metadata_path", "metadata_sha256",
    "reference_metadata_path", "reference_metadata_sha256", "micro_batch_size", "grad_accum",
    "world_size", "metadata_byte_cap", "control_payload_byte_cap", "all_layer_byte_cap", "counter_keys", "lr_keys",
    "rng_key", "file_pins", "control_rows", "decoder_sha256",
}
DECODER_HASHES = {
    "dcp_metadata_decoder.py": "057417c5ed0d09a22db52bce469d0ebb413c7bfaa9e96c313335f3dbabd06214",
    "control_zip_decoder.py": "59779ce7f7501f78f217b9db2a2b7bcbfe369da532ad42374c2857a07fc0202f",
    "rng_pickle_decoder.py": "c071aa9b04dc2f4441bca68ab76e73384e17ef7e0364f9ceae9af0463cf034b1",
}

class WorkerError(ValueError):
    pass

class ReadBudget:
    def __init__(self, cap):
        _need(type(cap) is int and 0 < cap <= MAX_ALL_LAYER_BYTES, "external all-layer cap invalid")
        self.cap = cap
        self.control_cap = MAX_CONTROL_BYTES
        self.bytes = {"ticket": 0, "identity": 0, "resolved_config": 0,
            "reference_metadata": 0, "checkpoint_metadata": 0, "control_payloads": 0}
    def ensure(self, n):
        _need(type(n) is int and n >= 0 and sum(self.bytes.values()) + n <= self.cap,
              "all-layer read budget would be exceeded")
    def add(self, role, n):
        self.ensure(n)
        self.bytes[role] += n
        if role == "control_payloads" and self.bytes[role] > self.control_cap:
            raise WorkerError("aggregate selected-control bytes exceed ticket cap")

def _need(ok, message):
    if not ok: raise WorkerError(message)

def _int(v, label, minimum=0, maximum=(1 << 63)-1):
    _need(type(v) is int and minimum <= v <= maximum, label + " must be bounded exact int")
    return v

def _sha(v, label):
    _need(type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v) is not None,
          label + " must be lowercase SHA-256")
    return v

def _components(path):
    _need(type(path) is str and path.startswith("/"), "ticket paths must be absolute")
    parts = path.split("/")[1:]
    _need(parts and all(p not in ("", ".", "..") and "\\" not in p for p in parts), "unsafe path component")
    return parts

def _path_child(parent, name):
    _components(parent)
    _need(type(name) is str and name not in ("", ".", "..") and "/" not in name and "\\" not in name,
          "unsafe child basename")
    return parent.rstrip("/") + "/" + name

def _open_dir(path):
    _need(hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"), "required no-follow directory open unavailable")
    parts = _components(path)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in parts:
            nxt = os.open(part, flags, dir_fd=fd)
            os.close(fd); fd = nxt
        _need(stat.S_ISDIR(os.fstat(fd).st_mode), "path is not directory")
        return fd
    except Exception:
        os.close(fd); raise

def _open_file(path):
    parts = _components(path)
    dpath = "/" + "/".join(parts[:-1]) if len(parts) > 1 else "/"
    dfd = _open_dir(dpath)
    try:
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dfd)
        _need(stat.S_ISREG(os.fstat(fd).st_mode), "ticket file is not regular")
        return fd
    finally: os.close(dfd)

def _identity(st):
    return {"device": st.st_dev, "inode": st.st_ino, "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns, "mode": st.st_mode, "nlink": st.st_nlink}

def _stat_ticket(value, label):
    keys = {"device", "inode", "size_bytes", "mtime_ns", "ctime_ns", "mode", "nlink"}
    _need(type(value) is dict and set(value) == keys, label + " stat ticket schema invalid")
    for k in keys: _int(value[k], label + "." + k)
    return value

def _read_fd(fd, cap, role, budget, expected_stat=None):
    before = os.fstat(fd)
    _need(stat.S_ISREG(before.st_mode), role + " is not regular")
    ident = _identity(before)
    if expected_stat is not None: _need(ident == expected_stat, role + " stat differs from ticket")
    _need(before.st_size <= cap, role + " exceeds byte cap")
    budget.ensure(before.st_size)
    chunks, total = [], 0
    # Read only the admitted FD extent. A growing file is rejected by the
    # stable-stat postflight, without an unreserved EOF/probe read.
    while total < before.st_size:
        want = min(64 * 1024, before.st_size - total)
        budget.ensure(want)
        block = os.read(fd, want)
        if not block: break
        chunks.append(block); total += len(block); budget.add(role, len(block))
    after = os.fstat(fd)
    _need(total == before.st_size and _identity(before) == _identity(after), role + " changed during read")
    if expected_stat is not None: _need(_identity(after) == expected_stat, role + " stat changed")
    return b"".join(chunks), ident

def _read_path(path, cap, role, budget, expected_stat=None):
    fd = _open_file(path)
    try: return _read_fd(fd, cap, role, budget, expected_stat)
    finally: os.close(fd)

def _unique_pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d: raise WorkerError("duplicate JSON key")
        d[k] = v
    return d

def _json(raw, label):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs,
                          parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except WorkerError: raise
    except Exception as exc: raise WorkerError(label + " JSON malformed") from exc

def _require_as_cap():
    try: soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    except Exception as exc: raise WorkerError("address-space limit cannot be verified") from exc
    inf = resource.RLIM_INFINITY
    _need(soft != inf and hard != inf and soft <= MAX_WORKER_AS and hard <= MAX_WORKER_AS,
          "worker must start with hard/soft RLIMIT_AS <=128 MiB")

def _ticket_file_rows(ticket):
    raw = ticket["file_pins"]
    _need(type(raw) is list and 4 <= len(raw) <= MAX_SHARDS + 4, "file_pins roster invalid")
    by_path, roles = {}, {}
    allowed_roles = {"identity", "resolved_config", "reference_metadata", "checkpoint_metadata", "checkpoint_shard"}
    for row in raw:
        keys = {"path", "role", "sha256", "stat"}
        _need(type(row) is dict and set(row) == keys, "file pin fields invalid")
        path = row["path"]; _components(path)
        role = row["role"]
        _need(role in allowed_roles and path not in by_path, "file pin role/path invalid or duplicated")
        sha = row["sha256"]
        if role == "checkpoint_shard": _need(sha is None, "whole-shard hashes are forbidden")
        else: _sha(sha, role + " sha256")
        snap = _stat_ticket(row["stat"], role)
        _need(snap["size_bytes"] <= (MAX_METADATA_BYTES if role in ("reference_metadata", "checkpoint_metadata")
              else MAX_JSON_BYTES if role in ("identity", "resolved_config") else (1 << 63)-1),
              role + " file size exceeds role bound")
        by_path[path] = {"role": role, "sha256": sha, "stat": snap}
        roles.setdefault(role, []).append(path)
    _need(set(roles) == allowed_roles, "file pin role roster incomplete")
    _need(all(len(roles[r]) == 1 for r in allowed_roles - {"checkpoint_shard"}),
          "singleton input role duplicated")
    _need(len(roles["checkpoint_shard"]) >= 1, "shard roster empty")
    return by_path, roles

def _validate_ticket(t):
    _need(type(t) is dict and set(t) == TICKET_FIELDS, "ticket exact schema mismatch")
    _need(type(t["schema_version"]) is int and t["schema_version"] == 1, "ticket schema version unsupported")
    for k in ("run_identity_path", "resolved_config_path", "checkpoint_path", "metadata_path", "reference_metadata_path"):
        _components(t[k])
    for k in ("run_identity_file_sha256", "run_identity_sha256", "resolved_config_file_sha256",
              "metadata_sha256", "reference_metadata_sha256"):
        _sha(t[k], k)
    seq = _int(t["seq_len"], "seq_len", 1)
    _need(seq in STAGES, "unsupported stage sequence")
    step = _int(t["step"], "step", 1)
    total, samples_per_update, warm = STAGES[seq]
    _need(step <= total, "step exceeds frozen stage updates")
    for k in ("micro_batch_size", "grad_accum", "world_size", "metadata_byte_cap", "control_payload_byte_cap", "all_layer_byte_cap"):
        _int(t[k], k, 1)
    _need(t["world_size"] == 8 and t["metadata_byte_cap"] <= MAX_METADATA_BYTES
          and t["control_payload_byte_cap"] <= MAX_CONTROL_BYTES
          and t["all_layer_byte_cap"] <= MAX_ALL_LAYER_BYTES, "ticket cap/world bound invalid")
    _need(8*t["micro_batch_size"]*t["grad_accum"] == samples_per_update
          and samples_per_update*seq == TOKENS_PER_UPDATE, "ticket batch geometry differs from frozen stage")
    _need(type(t["attempt_id"]) is str and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", t["attempt_id"]),
          "attempt id invalid")
    identity_parts = _components(t["run_identity_path"])
    _need(identity_parts[-1] == "run_identity.json", "identity filename mismatch")
    _need(_components(t["resolved_config_path"]) == identity_parts[:-1] + ["resolved_config.yaml"],
          "resolved config must be sibling of identity")
    _need(_components(t["checkpoint_path"]) == identity_parts[:-1] + ["checkpoint", "step-" + str(step)],
          "checkpoint path must be pinned identity step")
    _need(t["metadata_path"] == _path_child(t["checkpoint_path"], ".metadata"),
          "metadata path must be exact checkpoint .metadata")
    dir_stat = _stat_ticket(t["checkpoint_dir_stat"], "checkpoint directory")
    _need(dir_stat["mode"] & 0o170000 == 0o040000, "checkpoint dir stat mode not directory")
    paths, roles = _ticket_file_rows(t)
    for role, pathfield, hashfield in (("identity", "run_identity_path", "run_identity_file_sha256"),
        ("resolved_config", "resolved_config_path", "resolved_config_file_sha256"),
        ("reference_metadata", "reference_metadata_path", "reference_metadata_sha256"),
        ("checkpoint_metadata", "metadata_path", "metadata_sha256")):
        path = t[pathfield]
        _need(roles[role] == [path] and paths[path]["sha256"] == t[hashfield], role + " file pin differs from ticket")
    shard_paths = roles["checkpoint_shard"]
    checkpoint_prefix = t["checkpoint_path"].rstrip("/") + "/"
    _need(all(p.startswith(checkpoint_prefix) and "/" not in p[len(checkpoint_prefix):]
              for p in shard_paths), "shard path escapes checkpoint root")
    _need(t["metadata_path"] not in paths or paths[t["metadata_path"]]["role"] == "checkpoint_metadata",
          "metadata file pin invalid")
    counters, lrs = t["counter_keys"], t["lr_keys"]
    _need(type(counters) is list and len(counters) == 164 and all(type(k) is str and k for k in counters)
          and len(set(counters)) == 164, "external exact counter key roster invalid")
    _need(type(lrs) is list and len(lrs) == 164 and all(type(k) is str and k for k in lrs)
          and len(set(lrs)) == 164, "external exact LR key roster invalid")
    rng_key = t["rng_key"]
    _need(type(rng_key) is str and rng_key and rng_key not in counters and rng_key not in lrs,
          "external RNG key invalid")
    wanted = set(SCALARS) | set(counters) | set(lrs) | {rng_key}
    _need(len(wanted) == 335, "control key rosters overlap")
    rows = t["control_rows"]
    row_fields = {"fqn", "path", "offset", "length", "kind", "dtype", "shape", "index_offset", "index_hint", "chunk_shape"}
    _need(type(rows) is list and len(rows) == len(wanted), "ticket control row count invalid")
    seen = set(); intervals = {}
    for row in rows:
        _need(type(row) is dict and set(row) == row_fields, "ticket control row schema invalid")
        fqn, path = row["fqn"], row["path"]
        _need(type(fqn) is str and fqn in wanted and fqn not in seen, "ticket control FQN invalid/duplicate")
        seen.add(fqn); _components(path)
        _need(path in paths and paths[path]["role"] == "checkpoint_shard", "control path not in ticket shard roster")
        offset = _int(row["offset"], "control offset"); length = _int(row["length"], "control length", 1)
        _need(offset+length <= paths[path]["stat"]["size_bytes"], "ticket control extent outside ticketed shard")
        kind = row["kind"]
        _need(kind in ("bytes", "tensor"), "control metadata kind invalid")
        if kind == "bytes":
            _need(row["dtype"] is None and row["shape"] is None and row["chunk_shape"] is None
                  and row["index_offset"] is None, "bytes control row has tensor geometry")
        else:
            _need(type(row["dtype"]) is str and row["dtype"]
                  and type(row["shape"]) is list and all(type(x) is int and x >= 0 for x in row["shape"])
                  and type(row["chunk_shape"]) is list and all(type(x) is int and x >= 0 for x in row["chunk_shape"]),
                  "tensor control geometry invalid")
            _need(row["index_offset"] is None or (type(row["index_offset"]) is list
                  and all(type(x) is int and x >= 0 for x in row["index_offset"])), "tensor index offset invalid")
        _need(row["index_hint"] is None or (type(row["index_hint"]) is int and row["index_hint"] >= 0),
              "storage index hint invalid")
        cap = MAX_RNG_CHUNK_BYTES if fqn == rng_key else MAX_SCALAR_CHUNK_BYTES
        _need(length <= cap, "control chunk exceeds per-role cap")
        intervals.setdefault(path, []).append((offset, offset+length, fqn))
    _need(seen == wanted, "ticket control rows do not exactly cover selected FQNs")
    for path, spans in intervals.items():
        spans.sort()
        for a, b in zip(spans, spans[1:]): _need(a[1] <= b[0], "ticketed selected-control extents overlap")
    _need(type(t["decoder_sha256"]) is dict and t["decoder_sha256"] == DECODER_HASHES,
          "ticket decoder source pins mismatch")
    return {"paths": paths, "roles": roles, "stage": (total, samples_per_update, warm)}

def _read_ticket(path, expected_sha, budget):
    _sha(expected_sha, "external ticket SHA")
    raw, _ = _read_path(path, MAX_TICKET_BYTES, "ticket", budget)
    _need(hashlib.sha256(raw).hexdigest() == expected_sha, "root ticket hash mismatch")
    ticket = _json(raw, "ticket")
    plan = _validate_ticket(ticket)
    _need(ticket["all_layer_byte_cap"] == budget.cap,
          "ticket all-layer cap differs from external cap")
    budget.control_cap = ticket["control_payload_byte_cap"]
    budget.ensure(0)
    return ticket, plan

def _read_pinned_json(path, cap, role, spec, budget, expected_sha):
    raw, ident = _read_path(path, cap, role, budget, spec["stat"])
    _need(len(raw) == spec["stat"]["size_bytes"], role + " size differs from ticket")
    _need(hashlib.sha256(raw).hexdigest() == expected_sha == spec["sha256"], role + " hash mismatch")
    return _json(raw, role), ident

def _identity_seal(identity):
    _need(type(identity) is dict and identity.get("identity_sha256") is not None,
          "run identity missing seal")
    unsigned = {k:v for k,v in identity.items() if k != "identity_sha256"}
    raw = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def _metadata_from_file(path, expected_sha, cap, role, spec, budget):
    fd = _open_file(path)
    try:
        raw, ident = _read_fd(fd, cap, role, budget, spec["stat"])
    finally: os.close(fd)
    _need(hashlib.sha256(raw).hexdigest() == expected_sha == spec["sha256"], role + " digest mismatch")
    try: view = decode_metadata(raw)
    except MetadataDecodeError as exc: raise WorkerError(role + " metadata decoder rejected input") from exc
    del raw
    return view, ident

def _geometry(view):
    structures, _rows = to_worker_contract(view)
    return structures

def _counter_rosters(ticket, reference_state):
    counters, lrs = ticket["counter_keys"], ticket["lr_keys"]
    _need(all(k in reference_state for k in counters+lrs), "ticketed optimizer keys absent from reference metadata")
    _need(all(k in reference_state for k in SCALARS), "six scalar keys absent from reference metadata")
    _need(ticket["rng_key"] in reference_state, "ticketed RNG key absent from reference metadata")
    return counters, lrs

def _validate_all_storage(metadata, checkpoint_files, shard_sizes):
    by_fqn = {}
    names = set()
    for row in metadata.storage_rows:
        name = row.relative_path
        _need(type(name) is str and name not in ("", ".", "..")
              and "/" not in name and "\\" not in name, "unsafe DCP shard basename")
        _need(name in checkpoint_files, "metadata references unticketed shard")
        _need(row.fqn in metadata.state, "storage row FQN missing from metadata state")
        _need(row.offset + row.length <= shard_sizes[name], "metadata extent exceeds ticketed shard bytes")
        _need(row.transform_descriptors is None, "DCP transforms are unsupported")
        by_fqn.setdefault(row.fqn, []).append(row); names.add(name)
    _need(names == checkpoint_files, "metadata shard roster differs from exact ticket")
    _need(set(by_fqn) == set(metadata.state), "metadata state/storage FQN roster differs")
    return by_fqn

def _meta_row_expectation(fqn, value, row, checkpoint_path):
    path = _path_child(checkpoint_path, row.relative_path)
    if isinstance(value, BytesMetadataView):
        kind, dtype, shape, chunk_shape = "bytes", None, None, None
    elif isinstance(value, TensorMetadataView):
        matches = [c for c in value.chunks if c.offsets == row.index_offset]
        _need(len(matches) == 1, "selected tensor DCP row must match one metadata chunk")
        kind, dtype = "tensor", value.dtype
        shape, chunk_shape = list(value.shape), list(matches[0].sizes)
    else: raise WorkerError("unknown normalized metadata kind")
    return {"fqn":fqn,"path":path,"offset":row.offset,"length":row.length,"kind":kind,
            "dtype":dtype,"shape":shape,"index_offset":None if row.index_offset is None else list(row.index_offset),
            "index_hint":row.index_hint,"chunk_shape":chunk_shape}

def _verify_ticket_rows(ticket, current):
    rows_by_fqn = {}
    for row in current.storage_rows: rows_by_fqn.setdefault(row.fqn, []).append(row)
    tickets = {row["fqn"]: row for row in ticket["control_rows"]}
    for fqn, expected in tickets.items():
        _need(len(rows_by_fqn.get(fqn, [])) == 1, "selected control must occupy exactly one chunk")
        actual = _meta_row_expectation(fqn, current.state[fqn], rows_by_fqn[fqn][0], ticket["checkpoint_path"])
        _need(actual == expected, "root ticket control row differs from current DCP metadata: " + fqn)
    return tickets

def _read_control(directory_fd, fqn, rowticket, file_specs, budget, initial_stats):
    path = rowticket["path"]
    spec = file_specs[path]
    expected_stat = spec["stat"]
    basename = path.rsplit("/", 1)[1]
    fd = os.open(basename, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
    try:
        before = os.fstat(fd)
        _need(_identity(before) == expected_stat == initial_stats[path], "shard stat differs before control read")
        offset, length = rowticket["offset"], rowticket["length"]
        _need(offset+length <= before.st_size, "selected control extent outside actual shard")
        _need(budget.bytes["control_payloads"] + length <= budget.control_cap, "control aggregate byte cap exceeded")
        budget.ensure(length)
        os.lseek(fd, offset, os.SEEK_SET)
        chunks=[]; remaining=length
        while remaining:
            block=os.read(fd,min(64*1024,remaining))
            _need(block,"short selected control read")
            chunks.append(block); remaining-=len(block); budget.add("control_payloads",len(block))
        after=os.fstat(fd)
        _need(_identity(after)==expected_stat==_identity(before),"shard stat changed during selected read")
        return b"".join(chunks)
    finally: os.close(fd)

def _decode_control(raw, ticket_row):
    try: value = decode_torch_save_control(raw)
    except ZipDecodeError as exc: raise WorkerError("bounded control ZIP decoder rejected payload") from exc
    kind = ticket_row["kind"]
    if kind == "bytes":
        _need(not isinstance(value, TensorDescriptor), "tensor descriptor cannot masquerade as BytesStorageMetadata")
        return value
    _need(isinstance(value, TensorDescriptor), "TensorStorageMetadata control lacks tensor descriptor")
    desc = value
    _need(desc.dtype == ticket_row["dtype"] and list(desc.shape) == ticket_row["chunk_shape"],
          "Torch tensor descriptor differs from DCP dtype/chunk shape")
    if desc.dtype == "uint8":
        _need(desc.payload is not None and desc.value is None,
              "RNG uint8 descriptor payload missing")
    else:
        _need(desc.payload is None and desc.value is not None and desc.numel == 1,
              "numeric tensor control must be scalar value only")
    return desc

def _validate_selected_geometries(ticket, current):
    """Reject role-incompatible selected geometry before reading any shard payload."""
    row_by_fqn = {row["fqn"]: row for row in ticket["control_rows"]}
    numeric = {"float32", "float64"}
    scalar_numeric = numeric | {"int64"}
    for fqn in ticket["counter_keys"]:
        row = row_by_fqn[fqn]
        _need(row["kind"] == "tensor" and row["dtype"] in numeric
              and row["shape"] == [] and row["chunk_shape"] == []
              and row["index_offset"] == [], "Adam counter must be a rank-0 float tensor")
    for fqn in ticket["lr_keys"]:
        row = row_by_fqn[fqn]
        _need(row["kind"] == "bytes" or (row["kind"] == "tensor"
              and row["dtype"] in numeric and row["shape"] == []
              and row["chunk_shape"] == [] and row["index_offset"] == []),
              "optimizer LR must be bytes or a rank-0 float tensor")
    for fqn in SCALARS:
        row = row_by_fqn[fqn]
        _need(row["kind"] == "bytes" or (row["kind"] == "tensor"
              and row["dtype"] in scalar_numeric and row["shape"] == []
              and row["chunk_shape"] == [] and row["index_offset"] == []),
              "required scalar must be bytes or a supported rank-0 numeric tensor")
    row = row_by_fqn[ticket["rng_key"]]
    _need(row["kind"] == "tensor" and row["dtype"] == "uint8"
          and type(row["shape"]) is list and len(row["shape"]) == 1
          and 0 < row["shape"][0] <= MAX_RNG_CHUNK_BYTES and row["chunk_shape"] == row["shape"]
          and row["index_offset"] == [0],
          "RNG control must be one nonempty rank-1 uint8 tensor")
    for fqn in SCALARS + tuple(ticket["counter_keys"]) + tuple(ticket["lr_keys"]) + (ticket["rng_key"],):
        meta = current.state[fqn]
        row = row_by_fqn[fqn]
        if row["kind"] == "bytes":
            _need(isinstance(meta, BytesMetadataView), "bytes control metadata kind mismatch")
        else:
            _need(isinstance(meta, TensorMetadataView), "tensor control metadata kind mismatch")
            _need(list(meta.shape) == row["shape"] and meta.dtype == row["dtype"],
                  "selected metadata shape/dtype differs from role geometry")

def _scalar(decoded, key, expect_int):
    if isinstance(decoded, TensorDescriptor):
        val = decoded.value
    else: val = decoded
    _need(type(val) in (int,float) and math.isfinite(val), key + " must be finite scalar")
    if expect_int:
        _need(type(val) is int, key + " must be exact integer")
        return val
    return float(val)

def _lr(step, frozen):
    total, warm = frozen["expected_updates"], frozen["warmup_steps"]
    peak, ratio = frozen["peak_lr"], frozen["min_lr_ratio"]
    update, decay, stable_end = step+1, total-warm, warm+1
    if update <= warm: factor=update/warm
    elif update <= stable_end: factor=1.0
    else: factor=ratio+(1-ratio)*0.5*(1+math.cos(math.pi*(update-stable_end)/decay))
    return peak*factor

def _check_run(ticket_path, ticket_sha, budget):
    _require_as_cap()
    ticket, tv = _read_ticket(ticket_path, ticket_sha, budget)
    file_specs, stage = tv["paths"], tv["stage"]
    # Root ticket authorizes exact files and byte ranges. No path discovery is used.
    identity, identity_stat = _read_pinned_json(ticket["run_identity_path"], MAX_JSON_BYTES, "identity",
        file_specs[ticket["run_identity_path"]], budget, ticket["run_identity_file_sha256"])
    _need(identity.get("identity_sha256") == ticket["run_identity_sha256"]
          and _identity_seal(identity) == ticket["run_identity_sha256"], "external identity seal mismatch")
    config_path=ticket["resolved_config_path"]
    config_raw, config_stat = _read_path(config_path, MAX_JSON_BYTES, "resolved_config", budget,
                                         file_specs[config_path]["stat"])
    _need(hashlib.sha256(config_raw).hexdigest()==ticket["resolved_config_file_sha256"]==file_specs[config_path]["sha256"],
          "resolved config hash mismatch")
    del config_raw
    _need(identity.get("resolved_config_sha256")==ticket["resolved_config_file_sha256"],
          "runtime identity does not bind resolved config")
    reference, ref_stat = _metadata_from_file(ticket["reference_metadata_path"],
        ticket["reference_metadata_sha256"],ticket["metadata_byte_cap"],"reference_metadata",
        file_specs[ticket["reference_metadata_path"]],budget)
    ref_state=_geometry(reference)
    counters,lrs=_counter_rosters(ticket,ref_state)

    dirfd=_open_dir(ticket["checkpoint_path"])
    try:
        dir_before=os.fstat(dirfd)
        _need(_identity(dir_before)==ticket["checkpoint_dir_stat"],"checkpoint directory stat differs from ticket")
        shard_paths=tv["roles"]["checkpoint_shard"]
        shard_names={p.rsplit("/",1)[1] for p in shard_paths}
        _need(len(shard_names)==len(shard_paths),"duplicate shard basename")
        current_names=set(os.listdir(dirfd))
        _need(current_names==shard_names|{".metadata"},"checkpoint roster differs from root ticket")
        initial_stats={}
        for path in shard_paths:
            basename=path.rsplit("/",1)[1]
            spec=file_specs[path]
            fd=os.open(basename,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=dirfd)
            try:
                st=os.fstat(fd); _need(stat.S_ISREG(st.st_mode) and _identity(st)==spec["stat"],
                                      "shard stat differs from exact ticket")
                initial_stats[path]=_identity(st)
            finally: os.close(fd)
        current, metadata_stat=_metadata_from_file(ticket["metadata_path"],ticket["metadata_sha256"],
            ticket["metadata_byte_cap"],"checkpoint_metadata",file_specs[ticket["metadata_path"]],budget)
        cur_state=_geometry(current)
        _need(set(cur_state)==set(ref_state),"qualified reference state key roster differs")
        for fqn in ref_state:
            if fqn == ticket["rng_key"]:
                # Serialized RNG state is a bounded byte vector, not a fixed
                # numeric model shape: valid Python/cache states change pickle size.
                for geometry in (cur_state[fqn], ref_state[fqn]):
                    _need(geometry[:2] == ("tensor", "uint8")
                          and len(geometry[2]) == 1
                          and 0 < geometry[2][0] <= MAX_RNG_CHUNK_BYTES,
                          "reference/current RNG descriptor geometry is invalid")
            else:
                _need(cur_state[fqn]==ref_state[fqn],"reference metadata geometry differs at key: "+fqn)
        file_names={p.rsplit("/",1)[1] for p in shard_paths}
        shard_sizes={p.rsplit("/",1)[1]:file_specs[p]["stat"]["size_bytes"] for p in shard_paths}
        _validate_all_storage(current,file_names,shard_sizes)
        ticket_rows=_verify_ticket_rows(ticket,current)
        _validate_selected_geometries(ticket,current)
        control_size=sum(row["length"] for row in ticket["control_rows"])
        _need(control_size<=ticket["control_payload_byte_cap"],"declared selected controls exceed aggregate ticket cap")
        values={}
        rng_payload=None
        for fqn in SCALARS + tuple(counters) + tuple(lrs) + (ticket["rng_key"],):
            row=ticket_rows[fqn]
            raw=_read_control(dirfd,fqn,row,file_specs,budget,initial_stats)
            decoded=_decode_control(raw,row)
            del raw
            if fqn==ticket["rng_key"]:
                _need(isinstance(decoded,TensorDescriptor) and decoded.dtype=="uint8",
                      "RNG control must be tensor uint8 descriptor")
                _need(decoded.shape==tuple(row["chunk_shape"]),"RNG DCP chunk shape differs")
                start=decoded.storage_offset; end=start+decoded.numel
                _need(decoded.payload is not None and 0<=start<=end<=len(decoded.payload),
                      "RNG tensor logical view outside backing bytes")
                rng_payload=decoded.payload[start:end]
                _need(len(rng_payload)==decoded.numel,"RNG logical payload length mismatch")
                continue
            expect_int=fqn in SCALARS
            values[fqn]=_scalar(decoded,fqn,expect_int)
        step,seq=ticket["step"],ticket["seq_len"]
        _need(values["train_state.step"]==step and values["lr_scheduler.last_epoch"]==step,
              "trainer/scheduler step mismatch")
        samples=step*(8*ticket["micro_batch_size"]*ticket["grad_accum"])
        expected={"train_state.step":step,"lr_scheduler.last_epoch":step,"dataloader.seq_len":seq,
            "train_state.samples_consumed":samples,"dataloader.consumed_samples":samples,
            "train_state.global_tokens_seen":samples*seq}
        _need({k:values[k] for k in SCALARS}==expected,"six scalar values differ from frozen geometry")
        wanted_lr=_lr(step,{"expected_updates":stage[0],"warmup_steps":stage[2],
                            "peak_lr":2e-5,"min_lr_ratio":0.1})
        for key in counters: _need(values[key]==float(step),"Adam step scalar differs from ticket step")
        for key in lrs: _need(math.isclose(values[key],wanted_lr,rel_tol=1e-12,abs_tol=1e-20),
                              "saved LR differs from frozen cosine formula")
        _need(type(rng_payload) is bytes and rng_payload,"RNG payload bytes missing")
        try:
            rng=decode_rng_payload(rng_payload,expected_world=8)
            rng_summary=summarize_rng_payload(rng)
        except RngFormatError as exc: raise WorkerError("bounded RNG decoder rejected payload") from exc
        # Stable post-observation checks for all ticketed checkpoint files.
        _need(set(os.listdir(dirfd))==current_names,"checkpoint roster changed during read")
        for path in shard_paths:
            name=path.rsplit("/",1)[1]
            fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=dirfd)
            try: _need(_identity(os.fstat(fd))==initial_stats[path],"shard changed after selected read")
            finally: os.close(fd)
        meta_fd=os.open(".metadata",os.O_RDONLY|os.O_NOFOLLOW,dir_fd=dirfd)
        try:
            st=os.fstat(meta_fd); _need(stat.S_ISREG(st.st_mode)
                and _identity(st)==file_specs[ticket["metadata_path"]]["stat"],"metadata file changed after read")
        finally: os.close(meta_fd)
        _need(_identity(os.fstat(dirfd))==ticket["checkpoint_dir_stat"],"checkpoint directory changed")
        return {"status":"PASS_TICKETED_METADATA_AND_SELECTED_CONTROL_CHECKS",
            "qualification":"ONE_SHOT_BOUNDED_READ_ONLY_EVIDENCE_ONLY",
            "attempt_provenance_status":"TICKET_BOUND_LABEL_ONLY_NOT_OBSERVED_IN_AUTHORITATIVE_ATTEMPT_STATE",
            "stage_qualification":"OPEN_NOT_QUALIFIED_BY_WORKER",
            "seq_len":seq,"step":step,"attempt_id":ticket["attempt_id"],
            "run_identity_sha256":ticket["run_identity_sha256"],
            "metadata_sha256":ticket["metadata_sha256"],
            "reference_metadata_sha256":ticket["reference_metadata_sha256"],
            "actual_scalars":expected,"adam_counter_groups":len(counters),
            "optimizer_lr_groups":len(lrs),"saved_next_update_lr":wanted_lr,
            "rng_descriptor_status":"RNG_DESCRIPTORS_VALIDATED","rng_descriptor_summary":rng_summary["states"],
            "rng_ranks":rng_summary["world_size"],"selected_control_rows":len(ticket_rows),
            "shard_count":len(shard_paths),
            "read_bytes":dict(budget.bytes),"read_bytes_total":sum(budget.bytes.values()),
            "scope":"METADATA_GEOMETRY_AND_SELECTED_SCALAR_RNG_CONTROLS_ONLY_MODEL_AND_ADAM_MOMENT_TENSOR_BYTES_NOT_READ"}
    finally: os.close(dirfd)

def run_ticket(path, expected_sha, all_layer_byte_cap):
    budget=None
    try:
        budget=ReadBudget(all_layer_byte_cap)
        result=_check_run(path,expected_sha,budget)
        result["read_bytes"]=dict(budget.bytes)
        result["read_bytes_total"]=sum(budget.bytes.values())
        return result
    except Exception as exc:
        if budget is None:
            return {"status":"FAIL_CLOSED_PURE_NATIVE_WORKER","qualification":"NOT_ADMITTED",
                    "error_type":type(exc).__name__,"error":str(exc),"read_bytes":{},"read_bytes_total":0}
        return {"status":"FAIL_CLOSED_PURE_NATIVE_WORKER","qualification":"NOT_ADMITTED",
                "error_type":type(exc).__name__,"error":str(exc),
                "read_bytes":dict(budget.bytes),"read_bytes_total":sum(budget.bytes.values())}

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket_path")
    parser.add_argument("--ticket-sha256",required=True)
    parser.add_argument("--all-layer-byte-cap",required=True,type=int)
    args=parser.parse_args(argv)
    result=run_ticket(args.ticket_path,args.ticket_sha256,args.all_layer_byte_cap)
    if result.get("status") == "FAIL_CLOSED_PURE_NATIVE_WORKER":
        result["error"] = str(result.get("error", "failure"))[:512]
    output=json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")
    if len(output)>64*1024:
        output=b'{"qualification":"NOT_ADMITTED","status":"FAIL_CLOSED_PURE_NATIVE_WORKER","error_type":"WorkerError","error":"response exceeds cap"}'
    sys.stdout.buffer.write(output+b"\n")
    return 0 if result.get("status")=="PASS_TICKETED_METADATA_AND_SELECTED_CONTROL_CHECKS" else 2

if __name__=="__main__":
    raise SystemExit(main())

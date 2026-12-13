#!/usr/bin/env python3
"""Root-ticketed one-pass proof that selected child JSONL records are an exact proper subset.

Candidate only. It reads only the two SHA/stat-pinned curation statuses and their selected shards,
plus this source and the external ticket. It never issues a data-release decision.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import stat
import sys
import tempfile

SCHEMA = "selected-parent-subset-proof-ticket-v3"
PROOF_SCHEMA = "selected-parent-subset-proof-v3"
MAX_TICKET_BYTES = 16 << 20
MAX_STATUS_BYTES = 16 << 20
MAX_WORKER_BYTES = 128 << 10
MAX_SCOPE_BYTES = 32 << 30
MAX_ROWS = 2_000_000
MAX_TOTAL_SCAN_ROWS = 2 * MAX_ROWS
MAX_LINE_BYTES = 8 << 20
MAX_DB_BYTES = 2 << 30
MAX_SCRATCH_BYTES = 3 << 30
MAX_PROOF_BYTES = 1 << 20
MAX_OUTER_STDIO_READ_BYTES = 4 << 10
OUTER_SCOPE_RESERVE_BYTES = 16 << 20  # fixed root controller/source/metadata/proof reserve
MAX_ALL_LAYER_BYTES = MAX_SCOPE_BYTES - OUTER_SCOPE_RESERVE_BYTES
PREFLIGHT_SOURCE = "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/sft/scripts/orchestrate_posttrain_cpu_pipeline.py"
PREFLIGHT_SOURCE_SHA256 = "a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499"
PREFLIGHT_CONFIG = "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/sft/configs/posttrain_cpu_pipeline_v2.json"
PREFLIGHT_CONFIG_SHA256 = "93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232"
RAW_MEMORY_FLOOR = 17 << 30
RECHECK_INTERVAL = 64 << 20
PREFLIGHT_CONTROL_CAP = 256 << 10
CGROUP_CONTROL_TOTAL_CAP = 16 << 20
DB_PAGE_BYTES = 4096
DB_MAX_PAGES = MAX_DB_BYTES // DB_PAGE_BYTES
STAT_FIELDS = {"device", "inode", "size_bytes", "mtime_ns", "ctime_ns", "mode", "nlink"}
INPUT_FIELDS = {"relative_path", "sha256", "bytes", "stat"}
SHARD_FIELDS = INPUT_FIELDS | {"rows"}
TICKET_FIELDS = {
    "schema", "issued_at_utc", "expires_at_utc", "ticket_id", "all_layer_read_cap_bytes",
    "expected_removed_rows", "outer_output_read_cap_bytes", "worker", "parent", "child", "parent_family_audit",
}
ROOT_FIELDS = {"path", "stat", "status", "shards"}
STATUS_FILE_FIELDS = {"relative_path", "sha256", "bytes", "stat"}
WORKER_FIELDS = {"path", "sha256", "bytes", "stat"}
AUDIT_FIELDS = {"path", "sha256", "bytes", "stat"}

class ProofError(ValueError):
    pass

def need(ok, message):
    if not ok:
        raise ProofError(message)

def _sha(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)

def _revision_sha(value):
    return type(value) is str and 40 <= len(value) <= 64 and all(c in "0123456789abcdef" for c in value)

def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ProofError("duplicate JSON key")
        out[key] = value
    return out

def _finite_float(raw):
    value = float(raw)
    need(math.isfinite(value), "non-finite JSON number")
    return value

def _json(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_float=_finite_float,
                          parse_constant=lambda token: (_ for _ in ()).throw(ProofError("invalid JSON constant")))
    except ProofError:
        raise
    except Exception as exc:
        raise ProofError("strict JSON parse failed") from exc

def _canonical(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")
    except Exception as exc:
        raise ProofError("record cannot be canonically encoded") from exc

def _components(path):
    need(type(path) is str and path.startswith("/"), "absolute path required")
    parts = path.split("/")[1:]
    need(parts and all(p not in ("", ".", "..") and "\\" not in p and "\0" not in p for p in parts),
         "unsafe absolute path")
    return parts

def _relative(path):
    need(type(path) is str and path and "\\" not in path and "\0" not in path,
         "relative path malformed")
    parts = path.split("/")
    need(all(p not in ("", ".", "..") for p in parts), "unsafe relative path component")
    return parts

def _open_dir(path):
    need(hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"), "no-follow directory open unavailable")
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    try:
        for part in _components(path):
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), dir_fd=fd)
            os.close(fd)
            fd = nxt
        need(stat.S_ISDIR(os.fstat(fd).st_mode), "input root is not a directory")
        return fd
    except BaseException:
        os.close(fd)
        raise

def _stat_snapshot(st):
    return {"device": st.st_dev, "inode": st.st_ino, "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns,
            "mode": st.st_mode, "nlink": st.st_nlink}

def _stat_relative(root, relative):
    parts=_relative(relative);root_fd=_open_dir(root);dfd=root_fd
    try:
        for component in parts[:-1]:
            nxt=os.open(component,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|getattr(os,"O_CLOEXEC",0),dir_fd=dfd)
            if dfd!=root_fd: os.close(dfd)
            dfd=nxt
        return _stat_snapshot(os.stat(parts[-1],dir_fd=dfd,follow_symlinks=False))
    finally:
        if dfd!=root_fd: os.close(dfd)
        os.close(root_fd)

def _check_snapshot(st, expected, *, directory=False):
    need(type(expected) is dict and set(expected) == STAT_FIELDS, "stat snapshot schema mismatch")
    need(all(type(expected[k]) is int and expected[k] >= 0 for k in STAT_FIELDS), "stat snapshot values invalid")
    need(_stat_snapshot(st) == expected, "file identity differs from root ticket")
    if not directory:
        need(st.st_nlink == 1, "input must have one link")
    need(stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode), "input type mismatch")

class ReadBudget:
    def __init__(self, cap):
        need(type(cap) is int and 1 <= cap <= MAX_ALL_LAYER_BYTES, "all-layer byte cap outside supported range")
        self.cap = cap
        self.total = 0
        self.roles = {}
        self.actual_roles = {}
        self.external_total = 0
        self.external_roles = {}
        self.outer_total = 0
        self.outer_roles = {}
        self._since_memory_check = 0
        self.guard_source_config_total = 0
        self.cgroup_control_total = 0
    def reserve(self, role, amount):
        need(type(amount) is int and amount >= 0, "read reservation is invalid")
        need(self.total + amount <= self.cap, "all-layer byte budget exhausted before input read")
        if role in {"guard_source","guard_config"}:
            need(self.guard_source_config_total+amount<=PREFLIGHT_CONTROL_CAP,
                 "guard source/config read budget exhausted before read")
            self.guard_source_config_total+=amount
        if role.startswith("cgroup_"):
            need(self.cgroup_control_total+amount<=CGROUP_CONTROL_TOTAL_CAP,
                 "cgroup control read budget exhausted before read")
            self.cgroup_control_total+=amount
        self.total += amount
        self.roles[role] = self.roles.get(role, 0) + amount
    def observe(self, role, amount):
        need(type(amount) is int and amount >= 0, "actual byte observation is invalid")
        value=self.actual_roles.get(role,0)+amount
        need(value<=self.roles.get(role,0),"actual read bytes exceed pre-reserved bound")
        self.actual_roles[role]=value
    def reserve_external(self, role, amount):
        need(type(amount) is int and amount >= 0, "external read reservation is invalid")
        need(self.total + amount <= self.cap, "all-layer byte budget exhausted before external read")
        self.total += amount
        self.external_total += amount
        self.external_roles[role] = self.external_roles.get(role, 0) + amount
    def reserve_outer(self, role, amount):
        need(type(amount) is int and amount >= 0, "outer scope reservation is invalid")
        need(self.outer_total+amount<=OUTER_SCOPE_RESERVE_BYTES,
             "outer controller reservation exceeds fixed scope reserve")
        self.outer_total+=amount
        self.outer_roles[role]=self.outer_roles.get(role,0)+amount

def _safe_read(path, expected, budget, role, cap):
    need(type(expected) is dict and set(expected) == INPUT_FIELDS, "input descriptor schema mismatch")
    n = expected["bytes"]
    need(type(n) is int and 0 <= n <= cap and _sha(expected["sha256"]), "input size/hash invalid")
    parts = _components(path)
    pfd = _open_dir("/" + "/".join(parts[:-1]))
    fd = None
    try:
        budget.reserve(role, n)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), dir_fd=pfd)
        before = os.fstat(fd)
        _check_snapshot(before, expected["stat"])
        need(before.st_size == n, "input extent differs from ticket")
        chunks = []
        left = n
        while left:
            block = os.read(fd, min(65536, left))
            need(block, "short input read")
            budget.observe(role,len(block))
            chunks.append(block)
            left -= len(block)
        after = os.fstat(fd)
        path_after = os.stat(parts[-1], dir_fd=pfd, follow_symlinks=False)
        need(_stat_snapshot(before) == _stat_snapshot(after) == _stat_snapshot(path_after),
             "input changed while read")
        check_parent = _open_dir("/" + "/".join(parts[:-1]))
        try:
            st_open=os.fstat(pfd);st_path=os.fstat(check_parent)
            need((st_open.st_dev,st_open.st_ino)==(st_path.st_dev,st_path.st_ino),
                 "input parent directory changed while read")
        finally: os.close(check_parent)
        raw = b"".join(chunks)
        need(hashlib.sha256(raw).hexdigest() == expected["sha256"], "input SHA differs from root ticket")
        return raw
    finally:
        if fd is not None:
            os.close(fd)
        os.close(pfd)

def _read_ticket(path, digest, budget):
    parts = _components(path)
    pfd = _open_dir("/" + "/".join(parts[:-1]))
    fd = None
    try:
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), dir_fd=pfd)
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size <= MAX_TICKET_BYTES,
             "ticket must be a bounded regular file")
        budget.reserve("root_ticket", before.st_size)
        chunks=[]; left=before.st_size
        while left:
            block=os.read(fd,min(65536,left)); need(block,"short ticket read")
            budget.observe("root_ticket",len(block))
            chunks.append(block); left-=len(block)
        after=os.fstat(fd); path_after=os.stat(parts[-1],dir_fd=pfd,follow_symlinks=False)
        need(_stat_snapshot(before)==_stat_snapshot(after)==_stat_snapshot(path_after),"ticket changed while read")
        check_parent=_open_dir("/"+"/".join(parts[:-1]) if len(parts)>1 else "/")
        try:
            st_open=os.fstat(pfd);st_path=os.fstat(check_parent)
            need((st_open.st_dev,st_open.st_ino)==(st_path.st_dev,st_path.st_ino),
                 "ticket parent directory changed while read")
        finally: os.close(check_parent)
        check_parent=_open_dir("/"+"/".join(parts[:-1]) if len(parts)>1 else "/")
        try:
            st_open=os.fstat(pfd);st_path=os.fstat(check_parent)
            need((st_open.st_dev,st_open.st_ino)==(st_path.st_dev,st_path.st_ino),
                 "ticket parent directory changed while read")
        finally: os.close(check_parent)
        raw=b"".join(chunks)
        need(hashlib.sha256(raw).hexdigest()==digest,"external ticket SHA mismatch")
        return raw
    finally:
        if fd is not None: os.close(fd)
        os.close(pfd)

def _root_and_status(role, descriptor, budget):
    need(type(descriptor) is dict and set(descriptor) == ROOT_FIELDS, role+" root schema mismatch")
    root=descriptor["path"]
    _components(root)
    dfd=_open_dir(root)
    try: _check_snapshot(os.fstat(dfd),descriptor["stat"],directory=True)
    finally: os.close(dfd)
    status_desc=descriptor["status"]
    need(type(status_desc) is dict and set(status_desc)==STATUS_FILE_FIELDS,role+" status descriptor malformed")
    rel=_relative(status_desc["relative_path"])
    need(len(rel)==1 and rel[0]=="curation_status.json",role+" status must be the pinned curation_status.json")
    raw=_safe_read(root+"/"+"/".join(rel),status_desc,budget,role+"_curation_status",MAX_STATUS_BYTES)
    state=_json(raw)
    need(type(state) is dict and state.get("status")=="CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE",
         role+" status is not a complete candidate pool")
    need(type(state.get("outputs")) is dict,"status has no selected output manifest")
    check_root=_open_dir(root)
    try: _check_snapshot(os.fstat(check_root),descriptor["stat"],directory=True)
    finally: os.close(check_root)
    return state,raw

def _manifest(root, status, descriptor, role):
    rows=descriptor["shards"]
    need(type(rows) is list and rows,"no selected shards in "+role)
    seen=set(); ticket_map={}
    for item in rows:
        need(type(item) is dict and set(item)==SHARD_FIELDS,"shard descriptor schema mismatch")
        rel=item["relative_path"]
        parts=_relative(rel)
        need(len(parts)==5 and parts[0] in {"sft","rl"}
             and parts[2] in {"train","validation","test"},
             "selected shard path must preserve branch/stage/split/source/file cohort")
        need(rel not in seen,"duplicate shard path")
        seen.add(rel)
        need(type(item["bytes"]) is int and 0<=item["bytes"]<=MAX_ALL_LAYER_BYTES
             and type(item.get("rows")) is int and 0<=item["rows"]<=MAX_ROWS
             and _sha(item["sha256"]),"shard size/hash/rows invalid")
        # The root ticket augments the curation manifest with a no-follow stat.
        ticket_map[rel]=item
    outputs=status["outputs"]
    need(set(outputs)==seen,"root shard list and curation status manifest differ")
    for rel, entry in outputs.items():
        item=ticket_map[rel]
        need(type(entry) is dict and set(entry) in ({"rows","bytes","sha256"},{"file","rows","bytes","sha256"}),
             "selected output manifest schema mismatch")
        expected_entry={"rows":item["rows"],"bytes":item["bytes"],"sha256":item["sha256"]}
        if "file" in entry:
            need(entry["file"]==rel,"output manifest file field differs from path key")
            expected_entry["file"]=rel
        need(entry==expected_entry,
             "status manifest entry differs from root ticket")
    return sorted(ticket_map.items())

def _record_projection(record):
    need(type(record) is dict and _sha(record.get("sample_id")),"record sample id must be a canonical 64-hex identifier")
    need(record.get("split") in ("train","validation","test"),"record split invalid")
    messages=record.get("messages")
    need(type(messages) is list,"record messages missing")
    meta=record.get("metadata")
    need(type(meta) is dict and type(meta.get("use")) is str and 1<=len(meta["use"])<=256
         and type(meta.get("source_id")) is str and 1<=len(meta["source_id"])<=256,
         "record source/use metadata malformed")
    revision=record.get("source_revision")
    need(_revision_sha(revision),"record source revision is not a 40-64 lowercase hex SHA")
    curation=meta.get("curation")
    need(type(curation) is dict,"record curation metadata missing")
    family=curation.get("canonical_question_sha256")
    need(family=="UNRESERVABLE" or _sha(family),"record canonical family key malformed")
    use=meta["use"]
    branch="rl" if use.startswith("rl_") else "sft"
    return (record["sample_id"],family,record["split"],branch,meta["source_id"],revision,use)

def _consume_line(raw, shard_hash, db, *, side, counters, coverage, expected_cohort):
    need(raw.endswith(b"\n") and len(raw)<=MAX_LINE_BYTES,"JSONL row truncated or over 8MiB")
    shard_hash.update(raw)
    record=_json(raw[:-1])
    sample,family,split,branch,source,revision,use=_record_projection(record)
    stage=record["metadata"].get("selected_curriculum")
    need(type(stage) is str and 1<=len(stage)<=64, "selected curriculum malformed")
    need((branch,stage,split,source)==expected_cohort,
         "record branch/stage/split/source differs from selected shard path")
    canonical_sha=hashlib.sha256(_canonical(record)).hexdigest()
    bucket=hashlib.sha256(_canonical([source,revision,use,split,branch])).hexdigest()
    dimensions={"source_id":source,"source_revision":revision,"use":use,"split":split,"branch":branch}
    counters[side]["rows"]+=1
    need(counters[side]["rows"]<=MAX_ROWS,"selected rows exceed 2M cap")
    db.execute("INSERT INTO coverage VALUES(?,?,1) ON CONFLICT(side,bucket) DO UPDATE SET count=count+1",
               (side,bucket))
    db.execute("INSERT INTO coverage_cohorts VALUES(?,?,?,1) ON CONFLICT(side,branch,split) DO UPDATE SET count=count+1",
               (side,branch,split))
    for dimension,value in dimensions.items():
        value_hash=hashlib.sha256(_canonical(value)).hexdigest()
        db.execute("INSERT INTO coverage_dimensions VALUES(?,?,?,1) ON CONFLICT(side,dimension,value_hash) DO UPDATE SET count=count+1",
                   (side,dimension,value_hash))
    if side=="parent":
        try:
            db.execute("INSERT INTO parent_records VALUES(?,?)",(sample,canonical_sha))
        except sqlite3.IntegrityError:
            raise ProofError("duplicate parent sample id") from None
    else:
        row=db.execute("SELECT record_sha FROM parent_records WHERE sample_id=?",
                       (sample,)).fetchone()
        need(row is not None,"child contains a record absent from parent")
        need(row[0]==canonical_sha,"child record content or preserved labels differ from parent")
        try: db.execute("INSERT INTO child_seen VALUES(?)",(sample,))
        except sqlite3.IntegrityError: raise ProofError("duplicate child sample id") from None

def _scan_shard(root, root_stat, relative, descriptor, budget, db, *, side, counters, coverage,
                memory_observation_callback):
    parts=_relative(relative)
    path=root+"/"+"/".join(parts)
    expected={"relative_path":relative,"sha256":descriptor["sha256"],"bytes":descriptor["bytes"],"stat":descriptor["stat"]}
    # Reserve the exact stat-pinned extent before opening the file.
    budget.reserve(side+"_selected_shard",descriptor["bytes"])
    parent_fd=_open_dir(root)
    fd=None; dropped=False
    dfd=parent_fd
    try:
        _check_snapshot(os.fstat(parent_fd),root_stat,directory=True)
        for component in parts[:-1]:
            nxt=os.open(component,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|getattr(os,"O_CLOEXEC",0),dir_fd=dfd)
            if dfd!=parent_fd: os.close(dfd)
            dfd=nxt
        fd=os.open(parts[-1],os.O_RDONLY|os.O_NOFOLLOW|getattr(os,"O_CLOEXEC",0),dir_fd=dfd)
        before=os.fstat(fd);_check_snapshot(before,expected["stat"])
        need(before.st_size==descriptor["bytes"],"shard extent differs from ticket")
        if parts[0] in {"sft","rl"}:
            need(hasattr(os,"posix_fadvise") and hasattr(os,"POSIX_FADV_SEQUENTIAL")
                 and hasattr(os,"POSIX_FADV_DONTNEED"),"owned selected-shard fadvise unavailable")
            os.posix_fadvise(fd,0,0,os.POSIX_FADV_SEQUENTIAL)
        h=hashlib.sha256(); rows=0; total=0; buffer=bytearray()
        while total<before.st_size:
            _maybe_memory_recheck(budget,memory_observation_callback)
            until_check=RECHECK_INTERVAL-budget._since_memory_check
            amount=min(65536,before.st_size-total,until_check)
            need(amount>0,"memory recheck boundary failed")
            block=os.read(fd,amount)
            need(block,"short selected shard read")
            budget.observe(side+"_selected_shard",len(block))
            total+=len(block);buffer.extend(block)
            budget._since_memory_check+=len(block)
            while True:
                end=buffer.find(b"\n")
                if end<0: break
                raw=bytes(buffer[:end+1]);del buffer[:end+1]
                rows+=1;need(rows<=descriptor["rows"],"shard contains extra rows")
                _consume_line(raw,h,db,side=side,counters=counters,coverage=coverage,expected_cohort=tuple(parts[:4]))
                if rows%10000==0:
                    db.commit();_check_scratch(db)
            need(len(buffer)<=MAX_LINE_BYTES,"unterminated JSONL line exceeds 8MiB")
        need(not buffer,"selected shard ends in a truncated JSONL line")
        after=os.fstat(fd);path_after=os.stat(parts[-1],dir_fd=dfd,follow_symlinks=False)
        need(_stat_snapshot(before)==_stat_snapshot(after)==_stat_snapshot(path_after),"shard changed during scan")
        need(_stat_relative(root,relative)==expected["stat"],"shard path no longer resolves to the pinned file")
        final_root=_open_dir(root)
        try: _check_snapshot(os.fstat(final_root),root_stat,directory=True)
        finally: os.close(final_root)
        need(total==descriptor["bytes"] and rows==descriptor["rows"]
             and h.hexdigest()==descriptor["sha256"],"shard bytes/rows/SHA differ from selected manifest")
        if parts[0] in {"sft","rl"}:
            os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
            dropped=True
    finally:
        if fd is not None and parts[0] in {"sft","rl"} and not dropped:
            try: os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
            except (AttributeError,OSError): pass
        if fd is not None:
            os.close(fd)
        if dfd!=parent_fd: os.close(dfd)
        os.close(parent_fd)

def _check_scratch(db):
    db.commit()
    path=Path(db.execute("PRAGMA database_list").fetchone()[2])
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<=MAX_DB_BYTES,
         "new proof database exceeds 2GiB cap")
    total=0
    for item in path.parent.iterdir():
        if item.is_symlink(): raise ProofError("scratch contains a symlink")
        if item.is_file(): total+=item.stat().st_size
    need(total<=MAX_SCRATCH_BYTES,"new proof scratch exceeds 3GiB cap")

def _read_worker_source(ticket, budget):
    descriptor=ticket["worker"]
    need(type(descriptor) is dict and set(descriptor)==WORKER_FIELDS,"worker pin schema mismatch")
    need(type(descriptor["bytes"]) is int and 0<descriptor["bytes"]<=MAX_WORKER_BYTES,
         "worker source exceeds 128KiB")
    expected={"relative_path":"__worker__","sha256":descriptor["sha256"],"bytes":descriptor["bytes"],"stat":descriptor["stat"]}
    return _safe_read(descriptor["path"],expected,budget,"worker_source",MAX_WORKER_BYTES)

def _validate_ticket(ticket):
    need(type(ticket) is dict and set(ticket)==TICKET_FIELDS and ticket.get("schema")==SCHEMA,
         "ticket exact schema mismatch")
    cap=ticket["all_layer_read_cap_bytes"]
    need(type(cap) is int and cap==MAX_ALL_LAYER_BYTES,
         "ticket cap must equal 32GiB scope minus fixed outer reserve")
    removed=ticket["expected_removed_rows"]
    need(type(removed) is int and 1<=removed<=MAX_ROWS,"ticket expected removal count invalid")
    output_cap=ticket["outer_output_read_cap_bytes"]
    need(type(output_cap) is int and output_cap==MAX_PROOF_BYTES,
         "outer proof-consumer reservation must equal the fixed 1MiB reserve")
    need(type(ticket["ticket_id"]) is str and 1<=len(ticket["ticket_id"])<=128,
         "ticket identifier invalid")
    worker=ticket["worker"]
    need(type(worker) is dict and set(worker)==WORKER_FIELDS
         and _sha(worker.get("sha256")) and type(worker.get("bytes")) is int
         and 0<worker["bytes"]<=MAX_WORKER_BYTES,
         "worker startup/source pin malformed")
    for role in ("parent","child"):
        need(type(ticket[role]) is dict and set(ticket[role])==ROOT_FIELDS,role+" ticket root invalid")
    return ticket

def _private_directory(path):
    absolute=os.path.abspath(path);parts=_components(absolute)
    parent="/"+"/".join(parts[:-1]) if len(parts)>1 else "/"
    pfd=_open_dir(parent)
    try:
        os.mkdir(parts[-1],0o700,dir_fd=pfd)
        fd=os.open(parts[-1],os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|getattr(os,"O_CLOEXEC",0),dir_fd=pfd)
        try:
            os.fchmod(fd,0o700)
            st=os.fstat(fd)
            need(stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode)==0o700,
                 "private directory creation failed")
        finally: os.close(fd)
    finally: os.close(pfd)
    return Path(absolute)

def _write_failure(out_path, reason, budget, details=None, phase="worker_rejected"):
    """Keep a private bounded failure ledger; never publish a proof on failure."""
    out = Path(os.path.abspath(out_path))
    if not out.exists():
        out = _private_directory(str(out))
    need(out.is_dir() and not out.is_symlink() and stat.S_IMODE(out.stat().st_mode)==0o700,
         "failure output directory is not private")
    final=out/"failure_ledger.json"
    payload={"schema":"selected-parent-subset-worker-failure-v3",
             "status":"FAIL_CLOSED_NO_SUBSET_PROOF","error_code":reason,
             "phase":phase,
             "reserved_bytes_upper_bound_by_role":dict(sorted(budget.roles.items())),
             "actual_bytes_read_by_role":dict(sorted(budget.actual_roles.items())),
             "reserved_bytes_upper_bound_total":budget.total,
             "actual_bytes_read_total":sum(budget.actual_roles.values()),
             "worker_startup_reservations_by_role":dict(sorted(budget.external_roles.items())),
             "worker_startup_reservations_total":budget.external_total,
             "outer_scope_reservations_by_role":dict(sorted(budget.outer_roles.items())),
             "outer_scope_reservations_total":budget.outer_total,"read_cap_bytes":budget.cap,
             "proof_published":False}
    if details:
            payload["failure_details"]=details
    raw=_canonical(payload)+b"\n"
    need(len(raw)<=MAX_PROOF_BYTES,"failure ledger exceeds bounded output")
    fd=os.open(final,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
    except BaseException:
        try: os.unlink(final)
        except OSError: pass
        raise

def _read_control_file(path, expected_sha, budget, role, cap):
    """Bounded no-follow source/config read, charged before any data ticket."""
    parts=_components(path); parent=_open_dir("/"+"/".join(parts[:-1]))
    fd=None
    try:
        fd=os.open(parts[-1],os.O_RDONLY|os.O_NOFOLLOW|getattr(os,"O_CLOEXEC",0),dir_fd=parent)
        before=os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_nlink==1 and 0<before.st_size<=cap,
             "preflight control file type/size invalid")
        budget.reserve(role,before.st_size)
        chunks=[];left=before.st_size
        while left:
            block=os.read(fd,min(65536,left));need(block,"short preflight control read")
            budget.observe(role,len(block))
            chunks.append(block);left-=len(block)
        after=os.fstat(fd); path_after=os.stat(parts[-1],dir_fd=parent,follow_symlinks=False)
        need(_stat_snapshot(before)==_stat_snapshot(after)==_stat_snapshot(path_after),
             "preflight control file changed while read")
        parent_check=_open_dir("/"+"/".join(parts[:-1]))
        try:
            need((os.fstat(parent).st_dev,os.fstat(parent).st_ino)==
                 (os.fstat(parent_check).st_dev,os.fstat(parent_check).st_ino),
                 "preflight control parent changed while read")
        finally: os.close(parent_check)
        raw=b"".join(chunks)
        need(hashlib.sha256(raw).hexdigest()==expected_sha,"preflight control pin mismatch")
        return raw
    finally:
        if fd is not None: os.close(fd)
        os.close(parent)

def _read_cgroup_value(path, budget, role):
    """Read only fixed cgroup control files, bounded even for virtual st_size=0 files."""
    parts=_components(path); parent=_open_dir("/"+"/".join(parts[:-1])); fd=None
    try:
        path_before=os.stat(parts[-1],dir_fd=parent,follow_symlinks=False)
        fd=os.open(parts[-1],os.O_RDONLY|os.O_NOFOLLOW|getattr(os,"O_CLOEXEC",0),dir_fd=parent)
        before=os.fstat(fd);need(stat.S_ISREG(before.st_mode) or stat.S_ISFIFO(before.st_mode),
                                "cgroup control type invalid")
        def identity(st): return (st.st_dev,st.st_ino,st.st_mode,st.st_nlink)
        need(identity(before)==identity(path_before),"cgroup control path changed while opening")
        chunks=[];total=0
        while True:
            amount=min(4096,65536-total+1)
            budget.reserve("cgroup_control_read_upper_bound",amount)
            block=os.read(fd,amount)
            budget.observe("cgroup_control_read_upper_bound",len(block))
            if not block: break
            total+=len(block);need(total<=65536,"cgroup control exceeds bound")
            chunks.append(block)
        after=os.fstat(fd)
        path_after=os.stat(parts[-1],dir_fd=parent,follow_symlinks=False)
        need(identity(before)==identity(after)==identity(path_after),"cgroup control identity changed while read")
        parent_check=_open_dir("/"+"/".join(parts[:-1]))
        try:
            need((os.fstat(parent).st_dev,os.fstat(parent).st_ino)==
                 (os.fstat(parent_check).st_dev,os.fstat(parent_check).st_ino),
                 "cgroup control parent changed while read")
        finally: os.close(parent_check)
        return b"".join(chunks).decode("ascii").strip()
    finally:
        if fd is not None: os.close(fd)
        os.close(parent)

def _parse_int_text(text, *, allow_max=False):
    if allow_max and text=="max": return None
    need(text.isascii() and text.isdecimal(),"cgroup numeric control malformed")
    return int(text)

def _memory_headroom(budget):
    """Fixed cgroup-v2/v1 current-scope observation; no ancestor or global cache walk."""
    base="/sys/fs/cgroup"
    try:
        limit=_parse_int_text(_read_cgroup_value(base+"/memory.max",budget,"cgroup_memory_max"),allow_max=True)
        if limit is None: raise ProofError("cgroup memory limit is unbounded")
        usage=_parse_int_text(_read_cgroup_value(base+"/memory.current",budget,"cgroup_memory_current"))
        stat_text=_read_cgroup_value(base+"/memory.stat",budget,"cgroup_memory_stat")
        values={}
        for line in stat_text.splitlines():
            fields=line.split()
            if len(fields)==2 and fields[0] in {"inactive_file","file","shmem","file_dirty","file_writeback"}:
                values[fields[0]]=_parse_int_text(fields[1])
        for key in ("inactive_file","file","shmem","file_dirty","file_writeback"):
            values.setdefault(key,0)
        under_oom=False
    except FileNotFoundError:
        base="/sys/fs/cgroup/memory"
        usage=_parse_int_text(_read_cgroup_value(base+"/memory.usage_in_bytes",budget,"cgroup_memory_usage"))
        limit=_parse_int_text(_read_cgroup_value(base+"/memory.limit_in_bytes",budget,"cgroup_memory_limit"))
        stat_text=_read_cgroup_value(base+"/memory.stat",budget,"cgroup_memory_stat")
        values={}
        for line in stat_text.splitlines():
            fields=line.split()
            if len(fields)==2:
                key=fields[0].removeprefix("total_")
                if key in {"inactive_file","cache","shmem","dirty","writeback"}:
                    values[key]=_parse_int_text(fields[1])
        for key in ("inactive_file","cache","shmem","dirty","writeback"):
            values.setdefault(key,0)
        oom_path=base+"/memory.oom_control"
        try:
            oom=_read_cgroup_value(oom_path,budget,"cgroup_memory_oom_control")
            under_oom="under_oom 1" in oom.splitlines()
        except FileNotFoundError:
            under_oom=False
        values={"inactive_file":values["inactive_file"],"file":values["cache"],
                "shmem":values["shmem"],"file_dirty":values["dirty"],
                "file_writeback":values["writeback"]}
    raw=limit-usage
    clean=max(0,min(values["inactive_file"],max(0,values["file"]-values["shmem"]))
              -values["file_dirty"]-values["file_writeback"])
    credit=min(16<<30,clean//4)
    return {"raw_headroom_bytes":raw,"effective_headroom_bytes":raw+credit,
            "under_oom":under_oom,"reclaim_credit_bytes":credit}

def _admit_memory(observation):
    need(not observation["under_oom"],"memory preflight reports under_oom")
    need(observation["raw_headroom_bytes"]>=RAW_MEMORY_FLOOR,
         "raw memory headroom below fixed 17GiB floor")
    need(observation["effective_headroom_bytes"]>=32<<30,
         "effective memory headroom below fixed 32GiB floor")

def _maybe_memory_recheck(budget, observation_callback):
    if budget._since_memory_check>=RECHECK_INTERVAL:
        obs=observation_callback()
        _admit_memory(obs)
        budget._since_memory_check=0

def _atomic_proof(out_dir, proof, output_cap):
    raw=json.dumps(proof,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n"
    need(len(raw)<=output_cap,"proof exceeds root-reserved output-read cap")
    temp=out_dir/(".proof-"+os.urandom(12).hex()+".tmp")
    final=out_dir/"subset_proof.json"
    fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    try:
        with os.fdopen(fd,"wb") as handle:
            handle.write(raw);handle.flush();os.fsync(handle.fileno())
        os.replace(temp,final)
        dirfd=os.open(out_dir,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try: os.fsync(dirfd)
        finally: os.close(dirfd)
    except BaseException:
        try: temp.unlink()
        except OSError: pass
        raise

def _preflight(budget):
    source=_read_control_file(PREFLIGHT_SOURCE,PREFLIGHT_SOURCE_SHA256,budget,
                              "guard_source",128<<10)
    config_raw=_read_control_file(PREFLIGHT_CONFIG,PREFLIGHT_CONFIG_SHA256,budget,
                                  "guard_config",64<<10)
    config=_json(config_raw)
    need(type(config) is dict and config.get("minimum_cgroup_headroom_bytes")==32<<30
         and config.get("minimum_unreclaimed_headroom_bytes")==16<<30
         and config.get("maximum_reclaim_credit_bytes")==16<<30
         and config.get("inactive_file_credit_divisor")==4,
         "pinned pipeline memory guard config differs from reviewed contract")
    need(len(source)>0,"pinned memory guard source is empty")
    observation=_memory_headroom(budget)
    budget._since_memory_check=0
    return observation

def _prove_impl(ticket_path, ticket_sha256, external_all_layer_cap, out_path, scratch_path, budget, out_dir, phase):
    phase["value"]="preflight"
    observation=_preflight(budget)
    _admit_memory(observation)
    def memory_callback():
        phase["value"]="periodic_memory_recheck"
        observation_now=_memory_headroom(budget)
        _admit_memory(observation_now)
        phase["value"]="scan"
        return observation_now
    phase["value"]="ticket_read"
    ticket_raw=_read_ticket(ticket_path,ticket_sha256,budget)
    phase["value"]="ticket_validation"
    ticket=_validate_ticket(_json(ticket_raw))
    need(ticket["all_layer_read_cap_bytes"]==external_all_layer_cap,
         "ticket cap differs from root command-line cap")
    budget.reserve_external("worker_program_startup_read",ticket["worker"]["bytes"])
    budget.reserve_outer("outer_proof_and_stdio_read",ticket["outer_output_read_cap_bytes"]+MAX_OUTER_STDIO_READ_BYTES)
    need(budget.total+budget.outer_total<=MAX_SCOPE_BYTES,"worker plus outer reservation exceeds fixed 32GiB scope")
    issued=dt.datetime.fromisoformat(ticket["issued_at_utc"].replace("Z","+00:00"))
    expires=dt.datetime.fromisoformat(ticket["expires_at_utc"].replace("Z","+00:00"))
    now=dt.datetime.now(dt.timezone.utc)
    need(issued.tzinfo is not None and expires.tzinfo is not None and issued<=now<=expires
         and expires>issued and (expires-issued).total_seconds()<=3600,"root ticket is stale or malformed")
    worker_raw=_read_worker_source(ticket,budget)
    need(hashlib.sha256(worker_raw).hexdigest()==ticket["worker"]["sha256"],"worker pin mismatch")
    parent_state,parent_raw=_root_and_status("parent",ticket["parent"],budget)
    child_state,child_raw=_root_and_status("child",ticket["child"],budget)
    audit_desc=ticket["parent_family_audit"]
    need(type(audit_desc) is dict and set(audit_desc)==AUDIT_FIELDS,"parent family audit ticket descriptor malformed")
    _components(audit_desc["path"])
    audit_file={"relative_path":"parent_family_audit","sha256":audit_desc["sha256"],
        "bytes":audit_desc["bytes"],"stat":audit_desc["stat"]}
    audit_raw=_safe_read(audit_desc["path"],audit_file,budget,"parent_family_audit",MAX_STATUS_BYTES)
    audit_state=_json(audit_raw)
    parent_status_digest=hashlib.sha256(parent_raw).hexdigest()
    audit_digest=hashlib.sha256(audit_raw).hexdigest()
    need(type(audit_state) is dict
         and audit_state.get("status")=="PASS_SELECTED_PAYLOAD_IDENTITY_ALL_INPUT_SPLIT_AND_FAMILY_HOLD_AUDIT_NOT_RELEASE"
         and audit_state.get("curation_status_sha256")==parent_status_digest
         and audit_state.get("final_data_release_issued") is False,
         "parent full family/all-input audit is missing or not bound to the parent status")
    audit_counts=audit_state.get("counts");parent_counts=parent_state.get("counts")
    need(type(audit_counts) is dict and type(parent_counts) is dict
         and type(audit_counts.get("selected_records")) is int
         and type(audit_counts.get("input_records")) is int
         and type(parent_counts.get("processed")) is int
         and audit_counts["input_records"]==parent_counts["processed"]
         and audit_counts["input_records"]>=audit_counts["selected_records"]>=0,
         "parent full-audit counts do not bind the parent input pool")
    need(type(audit_state.get("source_and_input_pins")) is dict and bool(audit_state["source_and_input_pins"])
         and _sha(audit_state.get("contract_audit_sha256")),
         "parent full-audit source pins or contract-audit binding are missing")
    child_recipe=child_state.get("scoped_recipe")
    if child_recipe is not None:
        need(type(child_recipe) is dict
             and child_recipe.get("parent_status_sha256")==parent_status_digest
             and child_recipe.get("parent_audit_sha256")==audit_state["contract_audit_sha256"]
             and type(child_recipe.get("selector")) is dict
             and child_recipe["selector"].get("branch")=="sft",
             "child scoped recipe does not bind this parent status and full audit")
        constraints=child_recipe.get("global_constraints")
        need(type(constraints) is dict
             and constraints.get("parent_status_sha256")==parent_status_digest
             and constraints.get("parent_audit_sha256")==audit_state["contract_audit_sha256"]
             and _sha(constraints.get("family_evidence_sha256"))
             and constraints.get("family_evidence_schema")=="yuformer-sft-global-family-split-evidence-v1",
             "child recipe lacks its V4 full-parent family evidence binding")
    need(ticket["parent"]["path"]!=ticket["child"]["path"],"parent and child roots must be distinct")
    root_common=os.path.commonpath((ticket["parent"]["path"],ticket["child"]["path"]))
    need(root_common not in (ticket["parent"]["path"],ticket["child"]["path"]),
         "parent and child roots must not overlap")
    worker_abs=os.path.abspath(ticket["worker"]["path"])
    for input_root in (ticket["parent"]["path"],ticket["child"]["path"]):
        common=os.path.commonpath((worker_abs,input_root))
        need(common not in (worker_abs,input_root),"worker source must be outside selected data roots")
    parent_entries=_manifest(ticket["parent"]["path"],parent_state,ticket["parent"],"parent")
    child_entries=_manifest(ticket["child"]["path"],child_state,ticket["child"],"child")
    parent_rows=sum(entry["rows"] for _,entry in parent_entries)
    child_rows=sum(entry["rows"] for _,entry in child_entries)
    cohort_rows=audit_state.get("cohort_rows")
    need(type(cohort_rows) is dict and all(type(v) is int and v>=0 for v in cohort_rows.values())
         and audit_counts["selected_records"]==parent_rows
         and sum(cohort_rows.values())==parent_rows,
         "full-audit selected/cohort counts do not cover the parent output manifest")
    need(parent_rows<=MAX_ROWS and child_rows<=MAX_ROWS and parent_rows+child_rows<=MAX_TOTAL_SCAN_ROWS,
         "selected rows exceed 2M per snapshot/4M combined scan caps")
    need(parent_rows-child_rows==ticket["expected_removed_rows"],"expected removed row count differs from manifests")
    planned_shard_bytes=sum(entry["bytes"] for _,entry in parent_entries+child_entries)
    need(budget.total+planned_shard_bytes<=budget.cap,
         "all selected shard extents do not fit remaining all-layer budget")
    ticket_abs=os.path.abspath(ticket_path);out_abs=os.path.abspath(out_path);scratch_abs=os.path.abspath(scratch_path)
    paths=[ticket_abs,ticket["worker"]["path"],ticket["parent"]["path"],ticket["child"]["path"],audit_desc["path"]]
    all_input_paths=[ticket_abs,ticket["worker"]["path"],
        audit_desc["path"],
        ticket["parent"]["path"]+"/curation_status.json",ticket["child"]["path"]+"/curation_status.json"]
    all_input_paths += [ticket["parent"]["path"]+"/"+rel for rel,_ in parent_entries]
    all_input_paths += [ticket["child"]["path"]+"/"+rel for rel,_ in child_entries]
    normalized_inputs=[os.path.abspath(path) for path in all_input_paths]
    need(len(set(normalized_inputs))==len(normalized_inputs),"root ticket aliases selected input files")
    for candidate in (out_abs,scratch_abs):
        _components(candidate)
        for protected in paths:
            protected=os.path.abspath(protected)
            _components(protected)
            need(os.path.commonpath((candidate,protected)) not in (candidate,protected),
                 "output/scratch overlaps a ticket, source, or input root")
    need(os.path.commonpath((out_abs,scratch_abs)) not in (out_abs,scratch_abs),
         "output and scratch must not overlap")
    scratch=_private_directory(scratch_abs)
    db_path=scratch/"parent_records.sqlite"
    db=None
    try:
        db=sqlite3.connect(str(db_path))
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA cache_size=-32768")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA page_size=4096")
        db.execute("PRAGMA max_page_count="+str(DB_MAX_PAGES))
        db.executescript("CREATE TABLE parent_records(sample_id TEXT PRIMARY KEY,record_sha TEXT); CREATE TABLE child_seen(sample_id TEXT PRIMARY KEY); CREATE TABLE coverage(side TEXT,bucket TEXT,count INTEGER,PRIMARY KEY(side,bucket)); CREATE TABLE coverage_cohorts(side TEXT,branch TEXT,split TEXT,count INTEGER,PRIMARY KEY(side,branch,split)); CREATE TABLE coverage_dimensions(side TEXT,dimension TEXT,value_hash TEXT,count INTEGER,PRIMARY KEY(side,dimension,value_hash));")
        counters={"parent":{"rows":0},"child":{"rows":0}}
        coverage={"parent":None,"child":None}
        phase["value"]="parent_scan"
        for relative,entry in parent_entries:
            _scan_shard(ticket["parent"]["path"],ticket["parent"]["stat"],relative,entry,budget,db,side="parent",counters=counters,coverage=coverage,memory_observation_callback=memory_callback)
        db.commit();_check_scratch(db)
        phase["value"]="child_scan"
        for relative,entry in child_entries:
            _scan_shard(ticket["child"]["path"],ticket["child"]["stat"],relative,entry,budget,db,side="child",counters=counters,coverage=coverage,memory_observation_callback=memory_callback)
        db.commit();_check_scratch(db)
        need(counters["parent"]["rows"]==parent_rows and counters["child"]["rows"]==child_rows,
             "scanned row totals differ from manifests")
        actual_cohorts={branch+"."+split:n for branch,split,n in
                        db.execute("SELECT branch,split,count FROM coverage_cohorts WHERE side='parent'")}
        need(actual_cohorts==cohort_rows,"parent full-audit branch/split coverage differs from scanned records")
        need(counters["parent"]["rows"]-counters["child"]["rows"]==ticket["expected_removed_rows"],
             "scanned strict subset size differs from root ticket")
        need(counters["child"]["rows"]<counters["parent"]["rows"],"child is not a proper subset")
        coverage_hashes={}
        coverage_counts={}
        dimension_coverage={}
        for side in ("parent","child"):
            digest=hashlib.sha256();groups=db.execute("SELECT bucket,count FROM coverage WHERE side=? ORDER BY bucket",(side,))
            count=0
            for bucket,n in groups:
                digest.update(_canonical([bucket,n])+b"\n");count+=1
            coverage_hashes[side]=digest.hexdigest();coverage_counts[side]=count
            dimension_coverage[side]={}
            for dimension in ("source_id","source_revision","use","split","branch"):
                digest=hashlib.sha256();distinct=0;rows_for_dimension=0
                for value_hash,n in db.execute("SELECT value_hash,count FROM coverage_dimensions WHERE side=? AND dimension=? ORDER BY value_hash",(side,dimension)):
                    digest.update(_canonical([value_hash,n])+b"\n");distinct+=1;rows_for_dimension+=n
                dimension_coverage[side][dimension]={"distinct_values":distinct,"rows":rows_for_dimension,
                    "value_count_digest_sha256":digest.hexdigest()}
        proof={"schema":PROOF_SCHEMA,"status":"PASS_EXACT_CANONICAL_RECORD_PROPER_SUBSET_NOT_RELEASE",
            "qualification":"NOT_A_DATA_RELEASE_OR_TRAINING_ADMISSION","ticket_sha256":ticket_sha256,
            "parent_curation_status_sha256":hashlib.sha256(parent_raw).hexdigest(),
            "parent_family_audit_sha256":audit_digest,
            "parent_contract_audit_sha256":audit_state["contract_audit_sha256"],
            "parent_input_rows_audited":audit_counts["input_records"],
            "child_curation_status_sha256":hashlib.sha256(child_raw).hexdigest(),
            "parent_manifest_sha256":hashlib.sha256(_canonical(parent_state["outputs"])).hexdigest(),
            "child_manifest_sha256":hashlib.sha256(_canonical(child_state["outputs"])).hexdigest(),
            "parent_rows_scanned":counters["parent"]["rows"],"child_rows_scanned":counters["child"]["rows"],
            "removed_rows":counters["parent"]["rows"]-counters["child"]["rows"],
            "exact_canonical_record_sha256_membership":"PASS",
            "record_sha256_binds_all_fields_including_messages_and_source_revision":True,
            "coverage_dimensions":["source_id","source_revision","use","split","branch"],
            "parent_coverage_bucket_count":coverage_counts["parent"],"child_coverage_bucket_count":coverage_counts["child"],
            "parent_coverage_sha256":coverage_hashes["parent"],"child_coverage_sha256":coverage_hashes["child"],
            "parent_coverage_dimensions":dimension_coverage["parent"],
            "child_coverage_dimensions":dimension_coverage["child"],
            "pre_reserved_input_extent_upper_bound_by_role":dict(sorted(budget.roles.items())),
            "actual_input_bytes_read_by_role":dict(sorted(budget.actual_roles.items())),
            "pre_reserved_input_upper_bound_total":budget.total,
            "actual_input_bytes_read_total":sum(budget.actual_roles.values()),
            "worker_startup_reservations_by_role":dict(sorted(budget.external_roles.items())),
            "worker_startup_reservations_total":budget.external_total,
            "outer_scope_reservations_by_role":dict(sorted(budget.outer_roles.items())),
            "outer_scope_reservations_total":budget.outer_total,
            "bounded_read_scope_bytes_charged":budget.total+budget.outer_total,
            "all_layer_read_cap_bytes":budget.cap,
            "worker_read_cap_bytes":budget.cap,"root_scope_cap_bytes":MAX_SCOPE_BYTES,"scratch_database_bytes":db_path.stat().st_size,
            "memory_admission":{"raw_headroom_bytes":observation["raw_headroom_bytes"],
                "effective_headroom_bytes":observation["effective_headroom_bytes"],
                "reclaim_credit_bytes":observation["reclaim_credit_bytes"],
                "under_oom":observation["under_oom"],"required_raw_floor_bytes":RAW_MEMORY_FLOOR,
                "required_effective_floor_bytes":32<<30,
                "guard_source_sha256":PREFLIGHT_SOURCE_SHA256,
                "guard_config_sha256":PREFLIGHT_CONFIG_SHA256,
                "guard_source_config_read_upper_bound_bytes":budget.guard_source_config_total,
                "cgroup_control_read_upper_bound_bytes":budget.cgroup_control_total},
            "selected_curation_records_read":True,"checkpoint_read":False,"semantic_release":"OPEN",
            "training_admission":"OPEN"}
        _atomic_proof(out_dir,proof,ticket["outer_output_read_cap_bytes"])
        return proof
    finally:
        if db is not None: db.close()
        import shutil
        shutil.rmtree(scratch,ignore_errors=True)

def prove(ticket_path, ticket_sha256, external_all_layer_cap, out_path, scratch_path):
    budget=ReadBudget(MAX_ALL_LAYER_BYTES)
    out_abs=os.path.abspath(out_path)
    out_dir=_private_directory(out_abs)
    phase={"value":"preflight"}
    try:
        need(_sha(ticket_sha256),"external ticket SHA malformed")
        need(type(external_all_layer_cap) is int and external_all_layer_cap==MAX_ALL_LAYER_BYTES,
             "command cap must equal 32GiB scope minus the fixed outer reservation")
        return _prove_impl(ticket_path,ticket_sha256,external_all_layer_cap,out_abs,scratch_path,
                           budget,out_dir,phase)
    except Exception:
        if not (out_dir/"subset_proof.json").exists():
            _write_failure(out_abs,"WORKER_REJECTED_NO_SUBSET_PROOF",budget,
                           {"actual_input_bytes_read_total":sum(budget.actual_roles.values()),
                            "requested_command_cap_bytes":external_all_layer_cap},
                           phase=phase["value"])
        raise ProofError("subset proof rejected") from None

def _limits():
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name]="1"
    try:
        current=os.getpriority(os.PRIO_PROCESS,0)
        if current<15: os.nice(15-current)
        need(os.getpriority(os.PRIO_PROCESS,0)>=15,"nice 15 admission unavailable")
    except OSError as exc:
        raise ProofError("nice 15 admission unavailable") from exc
    if hasattr(resource,"RLIMIT_AS"):
        soft,hard=resource.getrlimit(resource.RLIMIT_AS);cap=512<<20
        if hard!=resource.RLIM_INFINITY: cap=min(cap,hard)
        resource.setrlimit(resource.RLIMIT_AS,(cap,cap))
    if hasattr(resource,"RLIMIT_FSIZE"):
        soft,hard=resource.getrlimit(resource.RLIMIT_FSIZE);cap=MAX_SCRATCH_BYTES
        if hard!=resource.RLIM_INFINITY: cap=min(cap,hard)
        resource.setrlimit(resource.RLIMIT_FSIZE,(cap,cap))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticket",required=True);p.add_argument("--ticket-sha256",required=True)
    p.add_argument("--all-layer-read-cap-bytes",required=True,type=int)
    p.add_argument("--out",required=True);p.add_argument("--scratch",required=True)
    args=p.parse_args(argv)
    try:
        _limits()
        proof=prove(args.ticket,args.ticket_sha256,args.all_layer_read_cap_bytes,args.out,args.scratch)
        summary=json.dumps({"status":proof["status"],"ticket_sha256":proof["ticket_sha256"],
                          "parent_rows_scanned":proof["parent_rows_scanned"],
                          "child_rows_scanned":proof["child_rows_scanned"],
                          "removed_rows":proof["removed_rows"]},sort_keys=True)
        need(len(summary.encode("utf-8"))<=MAX_OUTER_STDIO_READ_BYTES,
             "CLI summary exceeds root-reserved stdout read cap")
        print(summary,flush=True)
        return 0
    except Exception as exc:
        # Do not echo paths, sample IDs, record contents, or parser excerpts.
        print(json.dumps({"status":"FAIL_CLOSED_NO_SUBSET_PROOF","error_type":type(exc).__name__},sort_keys=True),file=sys.stderr,flush=True)
        return 2

if __name__=="__main__":
    raise SystemExit(main())

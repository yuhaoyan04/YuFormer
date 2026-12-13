"""Build a non-executed V5 worker-ticket candidate from one root-pinned authority.

No checkpoint shard bytes are read. Output status is never a PASS or release.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import stat
import sys

SCHEMA = "long-native-ticket-authority-v1"
MAX_AUTHORITY_BYTES = 1 << 20
MAX_IDENTITY_CONFIG_BYTES = 1 << 20
MAX_METADATA_BYTES = 8 << 20
MAX_CONTROL_BYTES = 32 << 20
MAX_SCOPE_BYTES = 64 << 20
MAX_SHARDS = 512
MAX_SCALAR_CHUNK_BYTES = 64 << 10
MAX_RNG_CHUNK_BYTES = 1 << 20
TOKENS_PER_UPDATE = 4_194_304
STAGES = {16384: (7152, 256, 72), 65536: (4768, 64, 48)}
SCALARS = (
    "train_state.step", "lr_scheduler.last_epoch", "dataloader.seq_len",
    "train_state.samples_consumed", "dataloader.consumed_samples",
    "train_state.global_tokens_seen",
)
WORKER_SHA256 = "0527af810eb8e4ca902f7a08b6400f78a94836d4ec24f970d373500548a0b4e0"
DECODER_SHA256 = {
    "dcp_metadata_decoder.py": "057417c5ed0d09a22db52bce469d0ebb413c7bfaa9e96c313335f3dbabd06214",
    "control_zip_decoder.py": "59779ce7f7501f78f217b9db2a2b7bcbfe369da532ad42374c2857a07fc0202f",
    "rng_pickle_decoder.py": "c071aa9b04dc2f4441bca68ab76e73384e17ef7e0364f9ceae9af0463cf034b1",
}
AUTH_FIELDS = {
    "schema", "authority_id", "issued_at_utc", "expires_at_utc", "scope_cap_bytes",
    "builder_read_cap_bytes", "worker_all_layer_byte_cap", "metadata_byte_cap",
    "control_payload_byte_cap", "collector_reserved_read_cap_bytes", "stage", "run_identity", "resolved_config",
    "reference_metadata", "checkpoint", "optimizer_roster", "source_pins",
}
STAGE_FIELDS = {"stage_run_path", "seq_len", "attempt_id", "step", "micro_batch_size", "grad_accum", "world_size"}
IDENTITY_FIELDS = {"path", "file_sha256", "identity_sha256", "stat"}
CONFIG_FIELDS = {"path", "sha256", "stat"}
METADATA_FIELDS = {"path", "sha256", "stat"}
CHECKPOINT_FIELDS = {"path", "stat", "metadata", "shards"}
OPT_FIELDS = {"counter_keys", "lr_keys", "rng_key"}
SOURCE_FIELDS = {"builder_sha256", "worker_sha256", "decoder_sha256"}
STAT_FIELDS = {"device", "inode", "size_bytes", "mtime_ns", "ctime_ns", "mode", "nlink"}
TICKET_FIELDS = {
    "schema_version", "run_identity_path", "run_identity_file_sha256", "run_identity_sha256",
    "resolved_config_path", "resolved_config_file_sha256", "seq_len", "attempt_id",
    "checkpoint_path", "checkpoint_dir_stat", "step", "metadata_path", "metadata_sha256",
    "reference_metadata_path", "reference_metadata_sha256", "micro_batch_size", "grad_accum",
    "world_size", "metadata_byte_cap", "control_payload_byte_cap", "all_layer_byte_cap",
    "counter_keys", "lr_keys", "rng_key", "file_pins", "control_rows", "decoder_sha256",
}

class BuilderError(ValueError):
    pass

def need(ok, message):
    if not ok:
        raise BuilderError(message)

def _sha(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None

def _int(value, label, low=0, high=(1 << 63)-1):
    need(type(value) is int and low <= value <= high, label+" must be a bounded exact integer")
    return value

def _components(path):
    need(type(path) is str and path.startswith("/"), "absolute path required")
    parts=path.split("/")[1:]
    need(parts and all(p not in ("", ".", "..") and "\\" not in p and "\0" not in p for p in parts),
         "unsafe absolute path")
    return parts

def _open_parent(path):
    parts=_components(path)
    flags=os.O_RDONLY|getattr(os,"O_DIRECTORY",0)|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_CLOEXEC",0)
    need(hasattr(os,"O_NOFOLLOW") and hasattr(os,"O_DIRECTORY"),"no-follow directory opens unavailable")
    fd=os.open("/",flags)
    try:
        for part in parts[:-1]:
            nxt=os.open(part,flags,dir_fd=fd); os.close(fd); fd=nxt
        return fd,parts[-1]
    except BaseException:
        os.close(fd); raise

def _open_dir(path):
    parts=_components(path)
    flags=os.O_RDONLY|getattr(os,"O_DIRECTORY",0)|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_CLOEXEC",0)
    need(hasattr(os,"O_NOFOLLOW") and hasattr(os,"O_DIRECTORY"),"no-follow directory opens unavailable")
    fd=os.open("/",flags)
    try:
        for part in parts:
            nxt=os.open(part,flags,dir_fd=fd); os.close(fd); fd=nxt
        need(stat.S_ISDIR(os.fstat(fd).st_mode),"authorized directory is not a directory")
        return fd
    except BaseException:
        os.close(fd); raise

def _snapshot(st):
    return {"device":st.st_dev,"inode":st.st_ino,"size_bytes":st.st_size,
            "mtime_ns":st.st_mtime_ns,"ctime_ns":st.st_ctime_ns,"mode":st.st_mode,"nlink":st.st_nlink}

def _validate_snapshot(value,label):
    need(type(value) is dict and set(value)==STAT_FIELDS,label+" exact stat schema invalid")
    for k in STAT_FIELDS: _int(value[k],label+"."+k)
    return value

def _sig(st):
    return (st.st_dev,st.st_ino,st.st_mode,st.st_nlink,st.st_size,st.st_mtime_ns,st.st_ctime_ns)

def _lstat_file(path,expected,label,cap):
    parent,name=_open_parent(path)
    try:
        st=os.stat(name,dir_fd=parent,follow_symlinks=False)
        need(stat.S_ISREG(st.st_mode),label+" must be a regular non-symlink file")
        if expected is not None:
            need(_snapshot(st)==expected,label+" stat differs from root authority")
        need(st.st_size<=cap,label+" exceeds its role cap")
        return _snapshot(st)
    finally: os.close(parent)

def _path_file_snapshot(path,label):
    parent,name=_open_parent(path)
    try:
        st=os.stat(name,dir_fd=parent,follow_symlinks=False)
        need(stat.S_ISREG(st.st_mode),label+" path is no longer a regular non-symlink file")
        return _snapshot(st)
    finally: os.close(parent)

def _lstat_dir(path,expected,label):
    fd=_open_dir(path)
    try:
        st=os.fstat(fd)
        need(stat.S_ISDIR(st.st_mode) and _snapshot(st)==expected,label+" stat differs from root authority")
        return fd
    except BaseException:
        os.close(fd); raise

def _unique_pairs(pairs):
    out={}
    for key,value in pairs:
        if key in out: raise BuilderError("duplicate JSON key")
        out[key]=value
    return out

def _reject_number(value):
    raise BuilderError("non-integer JSON number is not allowed in authority")

def _strict_json(raw,label,allow_finite_float=False):
    def parse_float(value):
        if not allow_finite_float:
            raise BuilderError("non-integer JSON number is not allowed in authority")
        try:
            parsed=float(value)
        except (ValueError,OverflowError) as exc:
            raise BuilderError("invalid JSON float") from exc
        if not math.isfinite(parsed):
            raise BuilderError("non-finite JSON float rejected")
        return parsed
    try:
        return json.loads(raw.decode("utf-8"),object_pairs_hook=_unique_pairs,
            parse_float=parse_float,parse_constant=_reject_number)
    except BuilderError: raise
    except Exception as exc: raise BuilderError(label+" strict JSON rejected") from exc

class ReadBudget:
    def __init__(self,cap):
        self.cap=cap
        self.bytes={"authority":0,"builder_source":0,"worker_source":0,
            "metadata_decoder_source":0,"control_decoder_source":0,"rng_decoder_source":0,
            "identity":0,"resolved_config":0,"reference_metadata":0,"checkpoint_metadata":0}
    def reserve(self,n):
        need(type(n) is int and n>=0 and sum(self.bytes.values())+n<=self.cap,
             "builder read budget would be exceeded")
    def add(self,role,n):
        self.reserve(n); self.bytes[role]+=n

def _read_fd(fd,cap,expected_stat,label,budget,role):
    before=os.fstat(fd)
    need(stat.S_ISREG(before.st_mode),label+" is not regular")
    snap=_snapshot(before)
    if expected_stat is not None: need(snap==expected_stat,label+" FD stat differs from authority")
    need(before.st_size<=cap,label+" exceeds file cap")
    budget.reserve(before.st_size)
    chunks=[]; total=0; remaining=before.st_size
    while remaining:
        want=min(64*1024,remaining)
        block=os.read(fd,want)
        if not block: break
        chunks.append(block); total+=len(block); remaining-=len(block); budget.add(role,len(block))
    after=os.fstat(fd)
    need(total==before.st_size and _sig(before)==_sig(after),label+" short or unstable FD read")
    return b"".join(chunks),snap

def _read_path(path,cap,expected_stat,label,budget,role,expected_sha=None):
    parent,name=_open_parent(path); fd=None
    try:
        pre=os.stat(name,dir_fd=parent,follow_symlinks=False)
        need(stat.S_ISREG(pre.st_mode),label+" path is symlink or non-regular")
        pre_snap=_snapshot(pre)
        if expected_stat is not None: need(pre_snap==expected_stat,label+" path stat differs from authority")
        need(pre.st_size<=cap,label+" exceeds role byte cap")
        fd=os.open(name,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_CLOEXEC",0),dir_fd=parent)
        opened=os.fstat(fd)
        need(_sig(pre)==_sig(opened),label+" changed between lstat and open")
        raw,snap=_read_fd(fd,cap,expected_stat,label,budget,role)
        post=os.stat(name,dir_fd=parent,follow_symlinks=False)
        need(_sig(opened)==_sig(post),label+" path changed during read")
        need(_snapshot(opened)==_path_file_snapshot(path,label),
             label+" resolved path changed during read")
        if expected_sha is not None:
            need(_sha(expected_sha) and hashlib.sha256(raw).hexdigest()==expected_sha,label+" SHA differs from root authority")
        return raw,snap
    finally:
        if fd is not None: os.close(fd)
        os.close(parent)

def _utc(value):
    need(type(value) is str,"authority timestamp missing")
    try: dt=datetime.datetime.fromisoformat(value.replace("Z","+00:00"))
    except ValueError as exc: raise BuilderError("authority timestamp malformed") from exc
    need(dt.tzinfo is not None,"authority timestamp must be timezone-aware")
    return dt.astimezone(datetime.timezone.utc)

def _validate_authority(a,external_sha,external_scope_cap,external_builder_sha):
    need(type(a) is dict and set(a)==AUTH_FIELDS and a.get("schema")==SCHEMA,"authority exact schema mismatch")
    for k in ("authority_id",): need(type(a[k]) is str and 1<=len(a[k])<=128,"authority id invalid")
    now=datetime.datetime.now(datetime.timezone.utc); issued=_utc(a["issued_at_utc"]); expires=_utc(a["expires_at_utc"])
    need(issued<=now<=expires and expires>issued and (expires-issued).total_seconds()<=3600,
         "authority expired, future, or too long-lived")
    scope=_int(a["scope_cap_bytes"],"scope cap",1,MAX_SCOPE_BYTES)
    need(scope==external_scope_cap,"root scope cap CLI value differs from authority")
    builder_cap=_int(a["builder_read_cap_bytes"],"builder cap",1,32<<20)
    worker_cap=_int(a["worker_all_layer_byte_cap"],"worker cap",1,MAX_SCOPE_BYTES)
    meta_cap=_int(a["metadata_byte_cap"],"metadata cap",1,MAX_METADATA_BYTES)
    control_cap=_int(a["control_payload_byte_cap"],"control cap",1,MAX_CONTROL_BYTES)
    collector_cap=_int(a["collector_reserved_read_cap_bytes"],"collector reserved read cap",0,MAX_SCOPE_BYTES)
    need(type(a["source_pins"]) is dict and set(a["source_pins"])==SOURCE_FIELDS,"source pin schema mismatch")
    pins=a["source_pins"]
    need(_sha(pins["builder_sha256"]) and pins["builder_sha256"]==external_builder_sha,"builder external source pin mismatch")
    need(pins["worker_sha256"]==WORKER_SHA256 and _sha(pins["worker_sha256"]),"worker source pin mismatch")
    need(type(pins["decoder_sha256"]) is dict and pins["decoder_sha256"]==DECODER_SHA256,"decoder source pins mismatch")
    stage=a["stage"]
    need(type(stage) is dict and set(stage)==STAGE_FIELDS,"stage binding schema mismatch")
    for k in ("stage_run_path",): _components(stage[k])
    seq=_int(stage["seq_len"],"seq_len",1)
    need(seq in STAGES,"unsupported stage sequence")
    updates,samples,warm=STAGES[seq]
    step=_int(stage["step"],"step",1,updates)
    micro=_int(stage["micro_batch_size"],"micro_batch_size",1)
    accum=_int(stage["grad_accum"],"grad_accum",1)
    need(_int(stage["world_size"],"world_size",1)==8,"native worker requires externally authorized world size 8")
    need(8*micro*accum==samples and samples*seq==TOKENS_PER_UPDATE,"frozen stage batch geometry mismatch")
    need(type(stage["attempt_id"]) is str and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}",stage["attempt_id"]),"attempt label invalid")
    ident=a["run_identity"]
    need(type(ident) is dict and set(ident)==IDENTITY_FIELDS,"identity authority schema mismatch")
    cfg=a["resolved_config"]
    need(type(cfg) is dict and set(cfg)==CONFIG_FIELDS,"config authority schema mismatch")
    ref=a["reference_metadata"]
    need(type(ref) is dict and set(ref)==METADATA_FIELDS,"reference metadata authority schema mismatch")
    ck=a["checkpoint"]
    need(type(ck) is dict and set(ck)==CHECKPOINT_FIELDS,"checkpoint authority schema mismatch")
    for obj,label in ((ident,"identity"),(cfg,"config"),(ref,"reference metadata"),
                      (ck["metadata"],"checkpoint metadata")):
        _components(obj["path"]); need(_sha(obj["sha256"] if "sha256" in obj else obj.get("file_sha256")),label+" SHA invalid")
        _validate_snapshot(obj["stat"],label)
    need(_sha(ident["file_sha256"]) and _sha(ident["identity_sha256"]),"identity hashes invalid")
    need(_components(ck["path"])==_components(stage["stage_run_path"])+["checkpoint","step-"+str(step)],
         "checkpoint path differs from authorized stage/run/step")
    need(_components(ident["path"])==_components(stage["stage_run_path"])+["run_identity.json"],
         "identity path differs from authorized stage run")
    need(_components(cfg["path"])==_components(stage["stage_run_path"])+["resolved_config.yaml"],
         "resolved config path differs from identity run")
    need(ck["metadata"]["path"]==ck["path"].rstrip("/")+"/.metadata","metadata path is not checkpoint .metadata")
    need(_validate_snapshot(ck["stat"],"checkpoint directory")["mode"] & 0o170000 == 0o040000,
         "checkpoint authority stat must be directory")
    need(ident["stat"]["size_bytes"]<=MAX_IDENTITY_CONFIG_BYTES and cfg["stat"]["size_bytes"]<=MAX_IDENTITY_CONFIG_BYTES,
         "identity/config file exceeds role cap")
    for meta,label in ((ref,"reference metadata"),(ck["metadata"],"checkpoint metadata")):
        need(meta["stat"]["size_bytes"]<=meta_cap,label+" exceeds authorized metadata cap")
    need(type(ck["shards"]) is list and 1<=len(ck["shards"])<=MAX_SHARDS,"explicit bounded shard roster required")
    shard_paths=[]; shard_names=set()
    for row in ck["shards"]:
        need(type(row) is dict and set(row)=={"path","stat"},"shard authority row schema invalid")
        parts=_components(row["path"])
        need(parts[:-1]==_components(ck["path"]),"shard path must be direct child of checkpoint")
        name=parts[-1]
        need(name not in ("", ".", "..") and "/" not in name and "\\" not in name and name not in shard_names,
             "unsafe/duplicate shard basename")
        shard_names.add(name); _validate_snapshot(row["stat"],"shard")
        need(row["stat"]["mode"] & 0o170000 == 0o100000,"shard authority stat must be regular file")
        shard_paths.append(row)
    opt=a["optimizer_roster"]
    need(type(opt) is dict and set(opt)==OPT_FIELDS,"external optimizer roster schema mismatch")
    counters,lrs=opt["counter_keys"],opt["lr_keys"]
    need(type(counters) is list and len(counters)==164 and all(type(x) is str and x for x in counters)
         and len(set(counters))==164,"authority must bind exactly 164 Adam counter FQNs")
    need(type(lrs) is list and len(lrs)==164 and all(type(x) is str and x for x in lrs)
         and len(set(lrs))==164,"authority must bind exactly 164 LR FQNs")
    rng=opt["rng_key"]
    need(type(rng) is str and rng and rng not in counters and rng not in lrs,"authority RNG FQN invalid")
    wanted=set(SCALARS)|set(counters)|set(lrs)|{rng}
    need(len(wanted)==335,"scalar/optimizer/RNG rosters overlap")
    return {"stage":stage,"identity":ident,"config":cfg,"reference":ref,"checkpoint":ck,
            "shards":shard_paths,"counter_keys":counters,"lr_keys":lrs,"rng_key":rng,
            "wanted":wanted,"builder_cap":builder_cap,"worker_cap":worker_cap,
            "metadata_cap":meta_cap,"control_cap":control_cap,"collector_cap":collector_cap,
            "scope_cap":scope}

def _geometry(value):
    from dcp_metadata_decoder import BytesMetadataView,TensorMetadataView
    if isinstance(value,BytesMetadataView): return ("bytes",)
    if isinstance(value,TensorMetadataView): return ("tensor",value.dtype,value.shape)
    raise BuilderError("unsupported normalized DCP state geometry")

def _validate_metadata(current,reference,auth,shard_snapshots):
    from dcp_metadata_decoder import BytesMetadataView,TensorMetadataView
    need(set(current.state)==set(reference.state),"current/reference state FQN roster differs")
    for fqn in reference.state:
        cg,rg=_geometry(current.state[fqn]),_geometry(reference.state[fqn])
        if fqn==auth["rng_key"]:
            for geom in (cg,rg):
                need(geom[0:2]==("tensor","uint8") and len(geom[2])==1
                     and type(geom[2][0]) is int and 0<geom[2][0]<=MAX_RNG_CHUNK_BYTES,
                     "reference/current RNG geometry invalid")
        else: need(cg==rg,"reference/current DCP geometry mismatch")
    shard_sizes={os.path.basename(row["path"]):row["stat"]["size_bytes"] for row in auth["shards"]}
    by_fqn={}; names=set()
    for row in current.storage_rows:
        name=row.relative_path
        need(type(name) is str and name not in ("", ".", "..") and "/" not in name and "\\" not in name,
             "unsafe metadata shard basename")
        need(name in shard_sizes and row.fqn in current.state,"metadata references unapproved shard/FQN")
        need(type(row.offset) is int and row.offset>=0 and type(row.length) is int and row.length>0
             and row.offset+row.length<=shard_sizes[name],"metadata extent outside root-pinned shard stat")
        need(row.transform_descriptors is None,"unsupported DCP storage transform")
        by_fqn.setdefault(row.fqn,[]).append(row); names.add(name)
    need(names==set(shard_sizes) and set(by_fqn)==set(current.state),"metadata shard/state roster differs from authority")
    rows=[]
    for fqn in tuple(SCALARS)+tuple(auth["counter_keys"])+tuple(auth["lr_keys"])+(auth["rng_key"],):
        matches=by_fqn.get(fqn,[])
        need(len(matches)==1,"each selected FQN must have exactly one metadata storage chunk")
        item=current.state[fqn]; row=matches[0]
        if isinstance(item,BytesMetadataView):
            expected={"fqn":fqn,"path":auth["checkpoint"]["path"].rstrip("/")+"/"+row.relative_path,
                "offset":row.offset,"length":row.length,"kind":"bytes","dtype":None,"shape":None,
                "index_offset":None,"index_hint":row.index_hint,"chunk_shape":None}
        elif isinstance(item,TensorMetadataView):
            chunks=[chunk for chunk in item.chunks if chunk.offsets==row.index_offset]
            need(len(chunks)==1,"selected tensor index must match exactly one metadata chunk")
            expected={"fqn":fqn,"path":auth["checkpoint"]["path"].rstrip("/")+"/"+row.relative_path,
                "offset":row.offset,"length":row.length,"kind":"tensor","dtype":item.dtype,
                "shape":list(item.shape),"index_offset":None if row.index_offset is None else list(row.index_offset),
                "index_hint":row.index_hint,"chunk_shape":list(chunks[0].sizes)}
        else: raise BuilderError("selected DCP state geometry unsupported")
        rows.append(expected)
    by_selected={r["fqn"]:r for r in rows}
    numeric={"float32","float64"}; scalar_numeric=numeric|{"int64"}
    for fqn in auth["counter_keys"]:
        r=by_selected[fqn]
        need(r["kind"]=="tensor" and r["dtype"] in numeric and r["shape"]==[]
             and r["chunk_shape"]==[] and r["index_offset"]==[],"Adam counter must be rank-0 float tensor")
    for fqn in auth["lr_keys"]:
        r=by_selected[fqn]
        need(r["kind"]=="bytes" or (r["kind"]=="tensor" and r["dtype"] in numeric
             and r["shape"]==[] and r["chunk_shape"]==[] and r["index_offset"]==[]),
             "LR must be serialized bytes or rank-0 float tensor")
    for fqn in SCALARS:
        r=by_selected[fqn]
        need(r["kind"]=="bytes" or (r["kind"]=="tensor" and r["dtype"] in scalar_numeric
             and r["shape"]==[] and r["chunk_shape"]==[] and r["index_offset"]==[]),
             "required scalar must be bytes or rank-0 numeric tensor")
    rng=by_selected[auth["rng_key"]]
    need(rng["kind"]=="tensor" and rng["dtype"]=="uint8" and type(rng["shape"]) is list
         and len(rng["shape"])==1 and type(rng["shape"][0]) is int and 0<rng["shape"][0]<=MAX_RNG_CHUNK_BYTES
         and rng["chunk_shape"]==rng["shape"] and rng["index_offset"]==[0],
         "RNG payload must be one bounded rank-1 uint8 tensor")
    ranges={}; total=0
    for row in rows:
        cap=MAX_RNG_CHUNK_BYTES if row["fqn"]==auth["rng_key"] else MAX_SCALAR_CHUNK_BYTES
        need(row["length"]<=cap,"selected control chunk exceeds worker per-role bound")
        total+=row["length"]
        name=os.path.basename(row["path"]); ranges.setdefault(name,[]).append((row["offset"],row["offset"]+row["length"]))
    need(total<=auth["control_cap"],"selected control byte total exceeds root-authorized cap")
    for spans in ranges.values():
        spans.sort()
        need(all(a[1]<=b[0] for a,b in zip(spans,spans[1:])),"selected control ranges overlap")
    return rows

# Remaining builder functions follow below.

def _read_authority(path,expected_sha,external_scope_cap,external_builder_cap):
    need(_sha(expected_sha),"external root authority SHA is required")
    need(type(external_scope_cap) is int and 0<external_scope_cap<=MAX_SCOPE_BYTES,"external scope cap invalid")
    need(type(external_builder_cap) is int and 0<external_builder_cap<=32<<20,
         "externally supplied builder cap invalid")
    parent,name=_open_parent(path); fd=None
    try:
        pre=os.stat(name,dir_fd=parent,follow_symlinks=False)
        need(stat.S_ISREG(pre.st_mode) and pre.st_size<=MAX_AUTHORITY_BYTES,
             "authority must be a bounded regular non-symlink file")
        # Authority is the first read; reserve it against both external caps.
        need(pre.st_size<=external_scope_cap and pre.st_size<=external_builder_cap,
             "authority read cannot be reserved under external budgets")
        fd=os.open(name,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_CLOEXEC",0),dir_fd=parent)
        before=os.fstat(fd)
        need(_sig(pre)==_sig(before),"authority changed between lstat and open")
        chunks=[]; left=before.st_size
        while left:
            block=os.read(fd,min(64*1024,left))
            if not block: break
            chunks.append(block); left-=len(block)
        after=os.fstat(fd); post=os.stat(name,dir_fd=parent,follow_symlinks=False)
        raw=b"".join(chunks)
        need(len(raw)==before.st_size and _sig(before)==_sig(after) and _sig(after)==_sig(post),
             "authority short read or changed during read")
        need(_path_file_snapshot(path,"authority")==_snapshot(after),
             "authority resolved path changed during read")
        need(hashlib.sha256(raw).hexdigest()==expected_sha,"root authority digest mismatch")
        return raw
    finally:
        if fd is not None: os.close(fd)
        os.close(parent)

def _source_files():
    base=os.path.dirname(os.path.abspath(__file__))
    return {
        "builder_source":os.path.abspath(__file__),
        "worker_source":os.path.join(base,"worker_candidate.py"),
        "metadata_decoder_source":os.path.join(base,"dcp_metadata_decoder.py"),
        "control_decoder_source":os.path.join(base,"control_zip_decoder.py"),
        "rng_decoder_source":os.path.join(base,"rng_pickle_decoder.py"),
    }

def _authority_file_paths(a):
    ident=a["run_identity"]; cfg=a["resolved_config"]; ref=a["reference_metadata"]; ck=a["checkpoint"]
    return (("identity",ident["path"],ident["stat"],MAX_IDENTITY_CONFIG_BYTES),
            ("resolved_config",cfg["path"],cfg["stat"],MAX_IDENTITY_CONFIG_BYTES),
            ("reference_metadata",ref["path"],ref["stat"],a["metadata_byte_cap"]),
            ("checkpoint_metadata",ck["metadata"]["path"],ck["metadata"]["stat"],a["metadata_byte_cap"]))

def _validate_source_and_paths(a,source_paths):
    pins=a["source_pins"]
    expected={"builder_source":pins["builder_sha256"],"worker_source":pins["worker_sha256"],
        "metadata_decoder_source":pins["decoder_sha256"]["dcp_metadata_decoder.py"],
        "control_decoder_source":pins["decoder_sha256"]["control_zip_decoder.py"],
        "rng_decoder_source":pins["decoder_sha256"]["rng_pickle_decoder.py"]}
    source_stats={}
    for role,path in source_paths.items():
        expected_sha=expected[role]
        stat_row=_lstat_file(path,None,role,128<<10)
        source_stats[role]=(path,stat_row,expected_sha)
    ck=a["checkpoint"]
    checkpoint_fd=_lstat_dir(ck["path"],ck["stat"],"checkpoint directory")
    shard_stats={}
    try:
        for row in ck["shards"]:
            name=os.path.basename(row["path"])
            st=os.stat(name,dir_fd=checkpoint_fd,follow_symlinks=False)
            need(stat.S_ISREG(st.st_mode) and _snapshot(st)==row["stat"],
                 "root-authorized shard lstat differs; no shard bytes were opened")
            shard_stats[row["path"]]=_snapshot(st)
        file_stats={}
        for role,path,snapshot,cap in _authority_file_paths(a):
            file_stats[role]=_lstat_file(path,snapshot,role,cap)
        return source_stats,file_stats,shard_stats,checkpoint_fd
    except BaseException:
        os.close(checkpoint_fd)
        raise

def _identity_seal(identity):
    need(type(identity) is dict and type(identity.get("identity_sha256")) is str,
         "run identity seal missing")
    unsigned={k:v for k,v in identity.items() if k!="identity_sha256"}
    raw=json.dumps(unsigned,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def _make_ticket(a,auth,identity,source_hashes,metadata_view,reference_view,read_rows,shard_stats):
    stage=auth["stage"]; ident=auth["identity"]; cfg=auth["config"]
    ref=auth["reference"]; ck=auth["checkpoint"]
    control_rows=_validate_metadata(metadata_view,reference_view,auth,shard_stats)
    need(len(control_rows)==335 and {row["fqn"] for row in control_rows}==auth["wanted"],
         "selected control roster is not exactly 335 keys")
    need(type(identity) is dict and identity.get("identity_sha256")==ident["identity_sha256"]
         and _identity_seal(identity)==ident["identity_sha256"],"identity file seal differs from external authority")
    need(identity.get("resolved_config_sha256")==cfg["sha256"],
         "identity does not bind the exact resolved config bytes")
    file_pins=[
        {"path":ident["path"],"role":"identity","sha256":ident["file_sha256"],"stat":ident["stat"]},
        {"path":cfg["path"],"role":"resolved_config","sha256":cfg["sha256"],"stat":cfg["stat"]},
        {"path":ref["path"],"role":"reference_metadata","sha256":ref["sha256"],"stat":ref["stat"]},
        {"path":ck["metadata"]["path"],"role":"checkpoint_metadata","sha256":ck["metadata"]["sha256"],"stat":ck["metadata"]["stat"]},
    ]
    for shard in auth["shards"]:
        file_pins.append({"path":shard["path"],"role":"checkpoint_shard","sha256":None,"stat":shard["stat"]})
    ticket={"schema_version":1,"run_identity_path":ident["path"],
        "run_identity_file_sha256":ident["file_sha256"],"run_identity_sha256":ident["identity_sha256"],
        "resolved_config_path":cfg["path"],"resolved_config_file_sha256":cfg["sha256"],
        "seq_len":stage["seq_len"],"attempt_id":stage["attempt_id"],
        "checkpoint_path":ck["path"],"checkpoint_dir_stat":ck["stat"],"step":stage["step"],
        "metadata_path":ck["metadata"]["path"],"metadata_sha256":ck["metadata"]["sha256"],
        "reference_metadata_path":ref["path"],"reference_metadata_sha256":ref["sha256"],
        "micro_batch_size":stage["micro_batch_size"],"grad_accum":stage["grad_accum"],
        "world_size":stage["world_size"],"metadata_byte_cap":auth["metadata_cap"],
        "control_payload_byte_cap":auth["control_cap"],"all_layer_byte_cap":auth["worker_cap"],
        "counter_keys":auth["counter_keys"],"lr_keys":auth["lr_keys"],"rng_key":auth["rng_key"],
        "file_pins":file_pins,"control_rows":control_rows,"decoder_sha256":DECODER_SHA256}
    need(set(ticket)==TICKET_FIELDS,"constructed worker ticket schema drift")
    return ticket

def build_candidate(authority_path,authority_sha,scope_cap,builder_cap,builder_sha):
    raw_authority=_read_authority(authority_path,authority_sha,scope_cap,builder_cap)
    authority=_strict_json(raw_authority,"authority")
    auth=_validate_authority(authority,authority_sha,scope_cap,builder_sha)
    need(auth["builder_cap"]==builder_cap,"authority builder cap differs from external reservation")
    source_paths=_source_files()
    source_stats,file_stats,shard_stats,checkpoint_fd=_validate_source_and_paths(authority,source_paths)
    try:
        input_bytes=len(raw_authority)+sum(row[1]["size_bytes"] for row in source_stats.values())
        input_bytes+=sum(row["size_bytes"] for row in file_stats.values())
        need(input_bytes<=auth["builder_cap"],"builder cap cannot reserve authority/source/identity/config/metadata reads")
        need(input_bytes+auth["collector_cap"]+auth["worker_cap"]<=auth["scope_cap"],
             "builder, collector, and worker reservations exceed root scope cap")
        budget=ReadBudget(auth["builder_cap"])
        budget.add("authority",len(raw_authority))
        source_hashes={}
        source_roles={"builder_source":"builder_source","worker_source":"worker_source",
            "metadata_decoder_source":"metadata_decoder_source","control_decoder_source":"control_decoder_source",
            "rng_decoder_source":"rng_decoder_source"}
        for role,(path,snapshot,expected) in source_stats.items():
            raw,_=_read_path(path,128<<10,snapshot,role,budget,source_roles[role],expected)
            source_hashes[role]=hashlib.sha256(raw).hexdigest()
            del raw
        # The parser source has been hash-pinned before import; no framework modules are used.
        here=os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path: sys.path.insert(0,here)
        from dcp_metadata_decoder import decode_metadata, MetadataDecodeError
        data={}
        for role,path,snapshot,cap in _authority_file_paths(authority):
            field={"identity":authority["run_identity"]["file_sha256"],
                   "resolved_config":authority["resolved_config"]["sha256"],
                   "reference_metadata":authority["reference_metadata"]["sha256"],
                   "checkpoint_metadata":authority["checkpoint"]["metadata"]["sha256"]}[role]
            raw,_=_read_path(path,cap,snapshot,role,budget,role,field)
            data[role]=raw
        identity=_strict_json(data["identity"],"identity",allow_finite_float=True)
        need(hashlib.sha256(data["resolved_config"]).hexdigest()==authority["resolved_config"]["sha256"],
             "resolved config digest mismatch")
        try:
            reference=decode_metadata(data["reference_metadata"])
            current=decode_metadata(data["checkpoint_metadata"])
        except MetadataDecodeError as exc: raise BuilderError("bounded metadata parser rejected explicit metadata") from exc
        ticket=_make_ticket(authority,auth,identity,source_hashes,current,reference,budget.bytes,shard_stats)
        # Recheck directory and all explicitly authorized shard lstat snapshots.
        need(_snapshot(os.fstat(checkpoint_fd))==authority["checkpoint"]["stat"],"checkpoint directory changed after metadata reads")
        for shard in authority["checkpoint"]["shards"]:
            name=os.path.basename(shard["path"])
            st=os.stat(name,dir_fd=checkpoint_fd,follow_symlinks=False)
            need(stat.S_ISREG(st.st_mode) and _snapshot(st)==shard_stats[shard["path"]],
                 "authorized shard lstat changed; no shard bytes were read")
        current_dirfd=_open_dir(authority["checkpoint"]["path"])
        try:
            need(_snapshot(os.fstat(current_dirfd))==authority["checkpoint"]["stat"],
                 "checkpoint directory path changed during metadata reads")
        finally: os.close(current_dirfd)
        total=sum(budget.bytes.values())
        need(total+auth["collector_cap"]+auth["worker_cap"]<=auth["scope_cap"],
             "actual builder reads plus collector and worker reservations exceed root scope")
        return {"schema":"long-native-worker-ticket-builder-result-v1",
            "status":"NOT_EXECUTED_TICKET_CANDIDATE","qualification":"NOT_RUN",
            "authority_sha256":authority_sha,"authority_id":authority["authority_id"],
            "ticket_candidate":ticket,"builder_read_bytes":dict(budget.bytes),
            "builder_source_sha256":source_hashes,
            "builder_read_bytes_total":total,"collector_budget_reserved_bytes":auth["collector_cap"],
            "worker_budget_reserved_bytes":auth["worker_cap"],
            "scope_budget_reserved_bytes":total+auth["collector_cap"]+auth["worker_cap"],
            "scope_cap_bytes":auth["scope_cap"],
            "attempt_provenance_status":"AUTHORITY_ATTEMPT_LABEL_ONLY_CURRENT_ATTEMPT_FILE_NOT_READ",
            "formal_release":False}
    finally:
        os.close(checkpoint_fd)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authority",required=True)
    parser.add_argument("--authority-sha256",required=True)
    parser.add_argument("--scope-cap-bytes",required=True,type=int)
    parser.add_argument("--builder-read-cap-bytes",required=True,type=int)
    parser.add_argument("--builder-sha256",required=True)
    args=parser.parse_args(argv)
    try:
        result=build_candidate(args.authority,args.authority_sha256,args.scope_cap_bytes,
                               args.builder_read_cap_bytes,args.builder_sha256)
        sys.stdout.write(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"schema":"long-native-worker-ticket-builder-result-v1",
            "status":"FAIL_CLOSED_NO_TICKET_CANDIDATE","qualification":"NOT_RUN",
            "error_type":type(exc).__name__,"formal_release":False},sort_keys=True)+"\n")
        return 2

if __name__=="__main__":
    raise SystemExit(main())

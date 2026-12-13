"""NOT_RUN: root-only CPU full CLI test using generated synthetic DCP files."""
import base64
import hashlib
import json
import os
import resource
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dcp_metadata_decoder import decode_metadata
from control_zip_decoder import DecodeError as ZipDecodeError, TensorDescriptor, decode_torch_save_control

WORKER = Path(__file__).with_name("worker_candidate.py")
FIXTURE_PATH = Path(__file__).resolve().parents[2] / "fixtures/control_fixtures.json"
FIXTURE_SHA256 = "c0be8c9826673c737def7b82af96a55417565d476292e7c447650dce0a657110"
METADATA_FIXTURE_PATH = Path(__file__).resolve().parents[2] / "fixtures/metadata_fixture.json"
METADATA_FIXTURE_SHA256 = "bb4f150460a4689a3c61db8ba454a58165a31a085f3ef7599a1ee97c817d29e6"
SCALARS = ("train_state.step", "lr_scheduler.last_epoch", "dataloader.seq_len",
           "train_state.samples_consumed", "dataloader.consumed_samples", "train_state.global_tokens_seen")


def _sha(data): return hashlib.sha256(data).hexdigest()

def _read_json_path(path, expected_sha):
    st=path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size>128*1024:
        raise AssertionError("fixture type/size invalid")
    fd=os.open(path,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0))
    try:
        opened=os.fstat(fd)
        if (opened.st_dev,opened.st_ino,opened.st_size)!=(st.st_dev,st.st_ino,st.st_size):
            raise AssertionError("fixture identity changed")
        chunks=[]; n=opened.st_size
        while n:
            b=os.read(fd,min(n,65536))
            if not b: raise AssertionError("fixture short read")
            chunks.append(b); n-=len(b)
        after=os.fstat(fd)
        if (opened.st_dev,opened.st_ino,opened.st_size,opened.st_mtime_ns)!=(
                after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns):
            raise AssertionError("fixture changed")
    finally: os.close(fd)
    raw=b"".join(chunks)
    if _sha(raw)!=expected_sha: raise AssertionError("fixture digest mismatch")
    return json.loads(raw)

def _read_fixture(): return _read_json_path(FIXTURE_PATH,FIXTURE_SHA256)

def _torch_save(value):
    import io
    import torch
    stream=io.BytesIO(); torch.save(value,stream); return stream.getvalue()

def _tensor_meta(torch, dtype, shape):
    from torch.distributed.checkpoint.metadata import TensorProperties,TensorStorageMetadata,ChunkStorageMetadata
    dims=torch.Size(shape); offsets=torch.Size([0]*len(shape))
    chunk=ChunkStorageMetadata(offsets=offsets,sizes=dims)
    return TensorStorageMetadata(properties=TensorProperties(dtype=dtype),size=dims,chunks=[chunk])

def _snapshot(path):
    st=os.lstat(path)
    return {"device":st.st_dev,"inode":st.st_ino,"size_bytes":st.st_size,
            "mtime_ns":st.st_mtime_ns,"ctime_ns":st.st_ctime_ns,"mode":st.st_mode,"nlink":st.st_nlink}

def _write(path, raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw)
    return _sha(raw)

def _build_case(root, fixture):
    import pickle
    import torch
    from torch.distributed.checkpoint.metadata import (Metadata,BytesStorageMetadata,
        MetadataIndex,StorageMeta)
    from torch.distributed.checkpoint.filesystem import _StorageInfo

    seq,step,micro,accum=16384,9,4,8
    updates,warm=7152,72
    lr=2.0e-5*((step+1)/warm)
    samples=step*8*micro*accum
    scalar_values={"train_state.step":step,"lr_scheduler.last_epoch":step,
        "dataloader.seq_len":seq,"train_state.samples_consumed":samples,
        "dataloader.consumed_samples":samples,"train_state.global_tokens_seen":samples*seq}
    records={r["name"]:r for r in fixture["records"]}
    rng_zip=base64.b64decode(records["rng_state.payload"]["torch_save_zip_base64"],validate=True)
    model_zip=base64.b64decode(records["model.weight"]["torch_save_zip_base64"],validate=True)
    control_payloads={key:_torch_save(value) for key,value in scalar_values.items()}
    # Cross-join exact root synthetic DCP controls: use the writer's step scalar,
    # one real serialized Adam-step tensor, scheduler entries, param-group LR,
    # total-token scalar, RNG uint8 tensor, and model matrix archive.
    fixture_control_names=("lr_schedulers.0._last_lr","lr_schedulers.0.base_lrs",
        "lr_schedulers.0.last_epoch","optimizers.0.param_groups.0.lr",
        "optimizers.0.state.p.step","train_state.step","train_state.total_tokens")
    for name in fixture_control_names:
        control_payloads[name]=base64.b64decode(records[name]["torch_save_zip_base64"],validate=True)
    control_payloads["train_state.step"]=base64.b64decode(records["train_state.step"]["torch_save_zip_base64"],validate=True)
    counters=["optimizers.0.state.p.step"]+[f"optimizer.state.synthetic-{i:03d}.step" for i in range(163)]
    lrs=[f"optimizer.param_groups.synthetic-{i:03d}.lr" for i in range(164)]
    for key in counters[1:]:
        control_payloads[key]=_torch_save(torch.tensor(float(step),dtype=torch.float32))
    for key in lrs: control_payloads[key]=_torch_save(float(lr))
    control_payloads["rng_state.payload"]=rng_zip
    control_payloads["model.weight"]=model_zip

    state={key:BytesStorageMetadata() for key in scalar_values}
    for name in ("lr_schedulers.0._last_lr","lr_schedulers.0.base_lrs",
                 "lr_schedulers.0.last_epoch","optimizers.0.param_groups.0.lr",
                 "train_state.total_tokens"):
        state[name]=BytesStorageMetadata()
    for key in counters: state[key]=_tensor_meta(torch,torch.float32,())
    for key in lrs: state[key]=BytesStorageMetadata()
    state["rng_state.payload"]=_tensor_meta(torch,torch.uint8,(55415,))
    state["model.weight"]=_tensor_meta(torch,torch.float32,(2,3))
    run=root/"run"; ckpt=run/"checkpoint"/f"step-{step}"; ckpt.mkdir(parents=True)
    shard_name="rank0.distcp"; shard_path=ckpt/shard_name
    selected_names=set(SCALARS)|set(counters)|set(lrs)|{"rng_state.payload"}
    storage_data={}; control_rows=[]; rows_by_fqn={}; offset=0
    for fqn,raw in control_payloads.items():
        info=_StorageInfo(relative_path=shard_name,offset=offset,length=len(raw))
        if isinstance(state[fqn],BytesStorageMetadata):
            index=MetadataIndex(fqn=fqn,offset=None,index=None)
            row={"fqn":fqn,"path":str(shard_path),"offset":offset,"length":len(raw),
                 "kind":"bytes","dtype":None,"shape":None,"index_offset":None,
                 "index_hint":None,"chunk_shape":None}
        else:
            md=state[fqn]
            shape=list(md.size)
            index=MetadataIndex(fqn=fqn,offset=tuple([0]*len(shape)),index=0)
            row={"fqn":fqn,"path":str(shard_path),"offset":offset,"length":len(raw),
                 "kind":"tensor","dtype":str(md.properties.dtype).removeprefix("torch."),
                 "shape":shape,"index_offset":[0]*len(shape),"index_hint":0,"chunk_shape":shape}
        storage_data[index]=info
        rows_by_fqn[fqn]=row
        if fqn in selected_names: control_rows.append(row)
        offset+=len(raw)
    _write(shard_path,b"".join(control_payloads.values()))
    storage_meta=StorageMeta(checkpoint_id=ckpt,save_id="synthetic-save",load_id=None,modules=[])
    current=Metadata(state_dict_metadata=state,planner_data={},storage_data=storage_data,
                     storage_meta=storage_meta,version="1.0.0")
    current_bytes=pickle.dumps(current,protocol=4)
    metadata_path=ckpt/".metadata"; current_sha=_write(metadata_path,current_bytes)
    reference=Metadata(state_dict_metadata=state,planner_data={},storage_data={},
                       storage_meta=storage_meta,version="1.0.0")
    ref_path=root/"qualified-reference.metadata"; ref_sha=_write(ref_path,pickle.dumps(reference,protocol=4))
    config_path=run/"resolved_config.yaml"; config_sha=_write(config_path,b"synthetic: true\n")
    identity={"run_id":"synthetic-native-worker","resolved_config_sha256":config_sha}
    identity_sha=_sha(json.dumps(identity,sort_keys=True,separators=(",",":")).encode())
    identity["identity_sha256"]=identity_sha
    identity_path=run/"run_identity.json"
    identity_file_sha=_write(identity_path,json.dumps(identity,sort_keys=True,separators=(",",":")).encode())

    def pin(path,role,digest):
        return {"path":str(path),"role":role,"sha256":digest,"stat":_snapshot(path)}
    file_pins=[pin(identity_path,"identity",identity_file_sha),pin(config_path,"resolved_config",config_sha),
        pin(ref_path,"reference_metadata",ref_sha),pin(metadata_path,"checkpoint_metadata",current_sha),
        pin(shard_path,"checkpoint_shard",None)]
    ticket={"schema_version":1,"run_identity_path":str(identity_path),
        "run_identity_file_sha256":identity_file_sha,"run_identity_sha256":identity_sha,
        "resolved_config_path":str(config_path),"resolved_config_file_sha256":config_sha,
        "seq_len":seq,"attempt_id":"synthetic-attempt-1","checkpoint_path":str(ckpt),
        "checkpoint_dir_stat":_snapshot(ckpt),"step":step,"metadata_path":str(metadata_path),
        "metadata_sha256":current_sha,"reference_metadata_path":str(ref_path),
        "reference_metadata_sha256":ref_sha,"micro_batch_size":micro,"grad_accum":accum,
        "world_size":8,"metadata_byte_cap":8*1024*1024,"control_payload_byte_cap":32*1024*1024,
        "all_layer_byte_cap":64*1024*1024,
        "counter_keys":counters,"lr_keys":lrs,"rng_key":"rng_state.payload",
        "file_pins":file_pins,"control_rows":control_rows,
        "decoder_sha256":{"dcp_metadata_decoder.py":"057417c5ed0d09a22db52bce469d0ebb413c7bfaa9e96c313335f3dbabd06214",
            "control_zip_decoder.py":"59779ce7f7501f78f217b9db2a2b7bcbfe369da532ad42374c2857a07fc0202f",
            "rng_pickle_decoder.py":"c071aa9b04dc2f4441bca68ab76e73384e17ef7e0364f9ceae9af0463cf034b1"}}
    ticket_path=root/"ticket.json"
    ticket_raw=json.dumps(ticket,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    _write(ticket_path,ticket_raw)
    return ticket,ticket_path,_sha(ticket_raw),control_payloads,rows_by_fqn

def _worker_env():
    env=dict(os.environ); env["CUDA_VISIBLE_DEVICES"]=""
    return env

def _cap_child_as():
    soft,hard=resource.getrlimit(resource.RLIMIT_AS)
    cap=128<<20
    newhard=min(hard,cap) if hard!=resource.RLIM_INFINITY else cap
    newsoft=min(soft,newhard) if soft!=resource.RLIM_INFINITY else newhard
    resource.setrlimit(resource.RLIMIT_AS,(newsoft,newhard))

def _invoke(ticket_path,ticket_sha,all_layer_cap=64*1024*1024):
    proc=subprocess.run([sys.executable,str(WORKER),str(ticket_path),"--ticket-sha256",ticket_sha,
        "--all-layer-byte-cap",str(all_layer_cap)],
        cwd="/",env=_worker_env(),capture_output=True,text=True,timeout=120,check=False,preexec_fn=_cap_child_as)
    return proc,json.loads(proc.stdout)

class FullCliSyntheticDcpTests(unittest.TestCase):

    def test_actual_metadata_joins_eight_synthetic_controls_and_matrix_is_noncontrol(self):
        md_doc=_read_json_path(METADATA_FIXTURE_PATH,METADATA_FIXTURE_SHA256)
        control_doc=_read_fixture()
        self.assertFalse(md_doc["actual_checkpoint_read"])
        self.assertFalse(md_doc["actual_training_rng_capture"])
        self.assertEqual(md_doc["synthetic_dcp_world_size"],1)
        md_raw=base64.b64decode(md_doc["metadata_pickle_base64"],validate=True)
        view=decode_metadata(md_raw)
        records={r["name"]:r for r in control_doc["records"]}
        controls=[r for r in control_doc["records"] if r["name"]!="model.weight"
                  and r["storage_kind"] in ("BytesStorageMetadata","TensorStorageMetadata")]
        self.assertEqual(len(controls),8)
        for rec in controls:
            fqn=rec["name"]
            md=next(x for x in md_doc["expected_entries"] if x["fqn"]==fqn)
            self.assertEqual(type(view.state[fqn]).__name__,
                "TensorMetadataView" if rec["storage_kind"]=="TensorStorageMetadata" else "BytesMetadataView")
            row=next(x for x in view.storage_rows if x.fqn==fqn)
            self.assertEqual(row.length,rec["bytes"])
            raw=base64.b64decode(rec["torch_save_zip_base64"],validate=True)
            self.assertEqual(_sha(raw),rec["sha256"])
            decoded=decode_torch_save_control(raw)
            expected=rec["expected"]
            if rec["storage_kind"]=="BytesStorageMetadata":
                self.assertNotIsInstance(decoded,TensorDescriptor)
                self.assertEqual(decoded,expected["value"])
            else:
                self.assertIsInstance(decoded,TensorDescriptor)
                self.assertEqual(decoded.dtype,expected["dtype"].removeprefix("torch."))
                self.assertEqual(list(decoded.shape),expected["shape"])
                self.assertEqual(decoded.storage_offset,expected["storage_offset"])
                if fqn=="rng_state.payload":
                    start=decoded.storage_offset; end=start+decoded.numel
                    self.assertEqual(_sha(decoded.payload[start:end]),control_doc["rng_pickle_sha256"])
                else:
                    self.assertEqual(decoded.value,expected["scalar"])
        model=records["model.weight"]
        self.assertFalse(model["expected"]["control_shape_supported"])
        with self.assertRaises(ZipDecodeError):
            decode_torch_save_control(base64.b64decode(model["torch_save_zip_base64"],validate=True))

    def test_actual_cli_dcp_metadata_8_rng_descriptors_and_model_matrix_not_read(self):
        fixture=_read_fixture()
        self.assertEqual(fixture["schema"],"known-synthetic-dcp-control-records-v1")
        self.assertFalse(fixture["actual_checkpoint_read"])
        self.assertFalse(fixture["actual_training_rng_capture"])
        self.assertFalse(fixture["model_constructed"])
        self.assertEqual(fixture["explicit_cuda_api_calls"],0)
        self.assertEqual(fixture["synthetic_dcp_world_size"],1)
        with tempfile.TemporaryDirectory(prefix="pure-native-worker-") as td:
            root=Path(td)
            ticket,path,digest,payloads,rows_by_fqn=_build_case(root,fixture)
            proc,result=_invoke(path,digest)
            self.assertEqual(proc.returncode,0,proc.stderr+proc.stdout)
            self.assertEqual(result["status"],"PASS_TICKETED_METADATA_AND_SELECTED_CONTROL_CHECKS")
            self.assertEqual(result["attempt_provenance_status"],
                "TICKET_BOUND_LABEL_ONLY_NOT_OBSERVED_IN_AUTHORITATIVE_ATTEMPT_STATE")
            self.assertEqual(result["stage_qualification"],"OPEN_NOT_QUALIFIED_BY_WORKER")
            self.assertEqual(result["adam_counter_groups"],164)
            self.assertEqual(result["optimizer_lr_groups"],164)
            self.assertEqual(result["rng_ranks"],8)
            self.assertEqual(result["selected_control_rows"],335)
            selected=set(SCALARS)|set(ticket["counter_keys"])|set(ticket["lr_keys"])|{ticket["rng_key"]}
            self.assertEqual(result["read_bytes"]["control_payloads"],
                sum(len(v) for k,v in payloads.items() if k in selected))
            self.assertEqual(result["read_bytes"]["control_payloads"],
                sum(row["length"] for row in ticket["control_rows"]))
            self.assertIn("MODEL_AND_ADAM_MOMENT_TENSOR_BYTES_NOT_READ",result["scope"])
            # Replace one externally rostered counter and its row consistently
            # with the real matrix FQN/row. Geometry validation must reject it
            # before reading any selected shard payload.
            bad=dict(ticket); bad["counter_keys"]=list(ticket["counter_keys"])
            old_counter=bad["counter_keys"][-1]; bad["counter_keys"][-1]="model.weight"
            bad["control_rows"]=[row for row in ticket["control_rows"] if row["fqn"]!=old_counter]
            bad["control_rows"].append(rows_by_fqn["model.weight"])
            bad_path=root/"model-control-ticket.json"
            bad_raw=json.dumps(bad,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
            bad_path.write_bytes(bad_raw)
            bad_proc,bad_result=_invoke(bad_path,_sha(bad_raw))
            self.assertEqual(bad_proc.returncode,2)
            self.assertEqual(bad_result["status"],"FAIL_CLOSED_PURE_NATIVE_WORKER")
            self.assertEqual(bad_result["read_bytes"]["control_payloads"],0)
            cap_proc,cap_result=_invoke(path,digest,all_layer_cap=1)
            self.assertEqual(cap_proc.returncode,2)
            self.assertEqual(cap_result["read_bytes_total"],0)

if __name__=="__main__":
    unittest.main()

"""Real tensor bytes and exact DCP metadata negative branches, synthetic only."""
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch.distributed.checkpoint.metadata import (Metadata, MetadataIndex,
    TensorStorageMetadata, TensorProperties, ChunkStorageMetadata)

import yuformer_rl_ext.native_sft_checkpoint_reader as r

def metadata(*,dtype=torch.float32,size=(2,3),chunks=None,offset=(0,0),length=1024):
    chunks=chunks if chunks is not None else [ChunkStorageMetadata(torch.Size((0,0)),torch.Size(size))]
    item=TensorStorageMetadata(TensorProperties(dtype=dtype),torch.Size(size),chunks)
    index=MetadataIndex('core.weight',offset)
    storage={index:SimpleNamespace(relative_path='model.distcp',offset=0,length=length)}
    meta=Metadata({'core.weight':item},storage_data=storage)
    return meta,{'model.distcp':max(length,1024)},storage

def test_fp32_digest_exact_worker_bytes_and_block_bounds():
    tensor=torch.arange(6_000_000,dtype=torch.float32).reshape(2000,3000).t()
    class Observer:
        def __init__(self):self.inner=hashlib.sha256();self.blocks=[]
        def update(self,b):
            n=memoryview(b).nbytes;self.blocks.append(n);self.inner.update(b)
    actual=Observer();r._digest_loaded_tensor(actual,'core.weight',tensor)
    expected=hashlib.sha256();expected.update(repr(('core.weight','torch.float32',tuple(tensor.shape))).encode())
    expected.update(tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    assert actual.inner.hexdigest()==expected.hexdigest()
    assert max(actual.blocks)<=16*1024**2
    tensor[-1,-1]+=1
    changed=hashlib.sha256();r._digest_loaded_tensor(changed,'core.weight',tensor)
    assert changed.hexdigest()!=expected.hexdigest()

def test_fp32_metadata_positive_and_bf16_storage_rejected():
    meta,sizes,storage=metadata();assert r._validate_tensor_chunks(meta,sizes,storage)=={'model.distcp'}
    meta,sizes,storage=metadata(dtype=torch.bfloat16)
    with pytest.raises(r.ReaderError,match='native_parameter_dtype_mismatch'):r._validate_tensor_chunks(meta,sizes,storage)

def test_tensor_cap_checked_from_metadata_without_allocating(monkeypatch):
    meta,sizes,storage=metadata(size=(2**29,2))
    def forbidden(*args,**kwargs):raise AssertionError('allocation reached')
    monkeypatch.setattr(torch,'empty',forbidden)
    with pytest.raises(r.ReaderError,match='tensor_cap_before_allocation'):r._validate_tensor_chunks(meta,sizes,storage)

def test_wrong_storage_offset_rejected_even_when_count_matches():
    meta,sizes,storage=metadata(offset=(1,0))
    with pytest.raises(r.ReaderError,match='tensor_storage_chunk_mapping_mismatch'):r._validate_tensor_chunks(meta,sizes,storage)

def test_global_chunk_hole_rejected():
    partial=[ChunkStorageMetadata(torch.Size((0,0)),torch.Size((1,3)))]
    meta,sizes,storage=metadata(chunks=partial)
    with pytest.raises(r.ReaderError,match='tensor_chunk_volume_gap'):r._validate_tensor_chunks(meta,sizes,storage)

def test_serialized_slice_cap_rejected():
    meta,sizes,storage=metadata(length=r.MAX_SLICE_BYTES+1)
    with pytest.raises(r.ReaderError,match='storage_slice_cap'):r._validate_tensor_chunks(meta,sizes,storage)

def test_nonfinite_weight_rejected():
    with pytest.raises(r.ReaderError,match='nonfinite_native_parameter'):
        r._digest_loaded_tensor(hashlib.sha256(),'core.weight',torch.tensor([float('nan')]))

def test_actual_yuformer_meta_factory_is_meta_only():
    import json
    cfg={'vocab_size':128,'hidden_size':16,'intermediate_size':32,'num_layers':1,
         'num_heads':2,'num_kv_heads':1,'max_seq_len':64,'window_size':8,
         'attention_every':1,'tie_word_embeddings':True}
    raw=json.dumps({'presets':{'supported-16k':cfg}}).encode()
    state,sha=r._expected_meta_state(raw,'supported-16k')
    assert state and all(v.device.type=='meta' for v in state.values())
    from yuformer_model.config import ModelConfig
    expected=hashlib.sha256(json.dumps(ModelConfig(**cfg).to_dict(),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    assert sha==expected and all(k.startswith('core.') for k in state)


@pytest.mark.parametrize('kind',['hash','slice','accounting'])
def test_reserved_read_limit_is_enforced_before_any_payload_io(tmp_path,monkeypatch,kind):
    budget=r._ReadBudget(5)
    calls=[]
    if kind=='hash':
        path=tmp_path/'payload';path.write_bytes(b'123456')
        original=r.os.read
        def observed(*args,**kwargs):
            calls.append(True)
            return original(*args,**kwargs)
        monkeypatch.setattr(r.os,'read',observed)
        with pytest.raises(r.ReaderError,match='read_budget_exceeded'):
            r._hash_stable(path,r._identity(path.stat()),8,budget)
    elif kind=='accounting':
        path=tmp_path/'sft_training_accounting.json';path.write_bytes(b'{"x":1}')
        original=r.os.read
        def observed(*args,**kwargs):
            calls.append(True)
            return original(*args,**kwargs)
        monkeypatch.setattr(r.os,'read',observed)
        with pytest.raises(r.ReaderError,match='accounting_cap'):
            r._read_accounting(tmp_path,budget)
    else:
        index=MetadataIndex('core.weight',(0,0))
        storage={index:SimpleNamespace(relative_path='payload',offset=0,length=6)}
        bounded=r._BoundedReader(tmp_path,SimpleNamespace(),storage,budget)
        def forbidden(*args,**kwargs):
            calls.append(True)
            raise AssertionError('underlying payload read reached')
        monkeypatch.setattr(bounded._reader,'read_data',forbidden)
        plan=SimpleNamespace(items=[SimpleNamespace(storage_index=index)])
        with pytest.raises(r.ReaderError,match='dcp_read_budget_exceeded'):
            bounded.read_data(plan,None)
    assert budget[0]==0 and calls==[]

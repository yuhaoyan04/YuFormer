"""Native DCP parent reads and descriptor verification on synthetic fixtures."""
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp

import yuformer_rl_ext.native_sft_checkpoint_reader as reader


def _fixture(tmp_path, monkeypatch):
    run = tmp_path / "run"
    step = run / "checkpoint" / "step-2"
    step.mkdir(parents=True)
    identity = "a" * 64
    state = OrderedDict([
        ("core.weight", torch.arange(6, dtype=torch.float32).reshape(2, 3)),
        ("train_state.step", 2),
        ("train_state.global_input_positions", 4),
        ("train_state.global_pack_cursor", 4),
        ("train_state.identity", identity),
        ("lr_scheduler.last_epoch", 2),
        ("optimizer.state", {"ignored": torch.tensor([99.0])}),
    ])
    dcp.save(state, checkpoint_id=step)
    accounting = {
        "status": "PASS_ACCOUNTING_NOT_CAPABILITY",
        "identity": identity,
        "step": 2,
        "global_pack_cursor": 4,
        "global_assistant_targets": 4,
    }
    (run / "sft_training_accounting.json").write_text(
        json.dumps(accounting, sort_keys=True), encoding="utf-8")
    meta_weight = torch.empty((2, 3), dtype=torch.float32, device="meta")
    # MappingProxyType is intentional: the production contract accepts Mapping,
    # including state_dict OrderedDict-like results, rather than exact dict.
    from types import MappingProxyType
    monkeypatch.setattr(reader, "_expected_meta_state",
        lambda _yaml, _preset: (MappingProxyType({"core.weight": meta_weight}), "b" * 64))
    return run, step, identity, state


def test_native_tiny_dcp_single_tensor_and_accounting(tmp_path, monkeypatch):
    run, step, identity, state = _fixture(tmp_path, monkeypatch)
    result = reader.read_native_sft_checkpoint(checkpoint_path=step,
        model_config_yaml_bytes=b"synthetic: true\n", model_preset="supported-16k")
    assert result["step"] == 2
    assert result["scheduler_epoch"] == 2
    assert result["global_pack_cursor"] == 4
    assert result["global_assistant_targets"] == 4
    assert result["assistant_targets_source"] == "sft_training_accounting.json"
    assert result["accounting_sha256"] == hashlib.sha256(
        (run / "sft_training_accounting.json").read_bytes()).hexdigest()
    assert result["parameter_dtype"] == "torch.float32"
    assert [row["path"] for row in result["model_file_roster"]] == sorted(
        row["path"] for row in result["model_file_roster"])
    assert result["model_weight_sha256"]
    assert result["bytes_read"] < 1024 * 1024






def test_descriptor_callback_returns_native_integrity_proof(tmp_path, monkeypatch):
    run, step, identity, state = _fixture(tmp_path, monkeypatch)
    yaml_bytes = b"synthetic: true\n"
    result = reader.read_native_sft_checkpoint(checkpoint_path=step,
        model_config_yaml_bytes=yaml_bytes, model_preset="supported-16k")
    descriptor = {
        "schema": "yuformer-native-sft-parent-enrolment-v1",
        "status": "NATIVE_SFT_INTEGRITY_ENROLLED_NOT_MODEL_RELEASE",
        "formal_release": False,
        "checkpoint_path": str(step),
        "model_config_yaml_utf8": yaml_bytes.decode("utf-8"),
        "model_config_sha256": hashlib.sha256(yaml_bytes).hexdigest(),
        "model_preset": "supported-16k",
        "parameter_dtype": "torch.float32",
        **result,
    }
    descriptor_path = step.parent / (step.name + ".yuformer-parent.json")
    descriptor_path.write_text(json.dumps(descriptor, sort_keys=True), encoding="utf-8")
    pin = hashlib.sha256(Path(reader.__file__).read_bytes()).hexdigest()
    proof = reader.verify_native_sft_parent(checkpoint_path=step,
        model_config_sha256=descriptor["model_config_sha256"], world_size=2,
        reader_contract_sha256=pin)
    assert proof.parent_step == 2
    assert proof.expected_actor_weight_sha256_by_rank == {
        "0": result["model_weight_sha256"], "1": result["model_weight_sha256"]}


def test_descriptor_release_or_wrong_preset_rejected(tmp_path, monkeypatch):
    run, step, identity, state = _fixture(tmp_path, monkeypatch)
    yaml_bytes = b"synthetic: true\n"
    result = reader.read_native_sft_checkpoint(checkpoint_path=step,
        model_config_yaml_bytes=yaml_bytes, model_preset="supported-16k")
    desc = {"schema": "yuformer-native-sft-parent-enrolment-v1",
        "status": "NATIVE_SFT_INTEGRITY_ENROLLED_NOT_MODEL_RELEASE",
        "formal_release": True, "checkpoint_path": str(step),
        "model_config_yaml_utf8": yaml_bytes.decode(),
        "model_config_sha256": hashlib.sha256(yaml_bytes).hexdigest(),
        "model_preset": "supported-16k", "parameter_dtype": "torch.float32", **result}
    (step.parent / (step.name + ".yuformer-parent.json")).write_text(json.dumps(desc))
    pin = hashlib.sha256(Path(reader.__file__).read_bytes()).hexdigest()
    with pytest.raises(reader.ReaderError, match="descriptor_identity_mismatch"):
        reader.verify_native_sft_parent(checkpoint_path=step,
            model_config_sha256=desc["model_config_sha256"], world_size=1,
            reader_contract_sha256=pin)


def test_native_identity_string_is_preserved(tmp_path, monkeypatch):
    run, step, identity, state = _fixture(tmp_path, monkeypatch)
    native_id = "f" * 64
    state["train_state.identity"] = native_id
    # Rewrite through the native DCP API so identity has the captured SFT type.
    import shutil
    shutil.rmtree(step)
    step.mkdir(parents=True)
    dcp.save(state, checkpoint_id=step)
    accounting = {"status": "PASS_ACCOUNTING_NOT_CAPABILITY",
        "identity": native_id, "step": 2, "global_pack_cursor": 4,
        "global_assistant_targets": 4}
    (run / "sft_training_accounting.json").write_text(json.dumps(accounting))
    result = reader.read_native_sft_checkpoint(checkpoint_path=step,
        model_config_yaml_bytes=b"synthetic", model_preset="supported-16k")
    assert result["sft_identity_sha256"] == native_id


def test_native_dtype_mismatch_rejected_before_payload_load(tmp_path,monkeypatch):
    _run,step,_identity,state=_fixture(tmp_path,monkeypatch)
    state['core.weight']=state['core.weight'].to(torch.bfloat16)
    dcp.save(state,checkpoint_id=step)
    calls=[]
    def forbidden(*args,**kwargs):
        calls.append(True)
        raise AssertionError('payload load reached')
    monkeypatch.setattr(dcp,'load',forbidden)
    with pytest.raises(reader.ReaderError,match='native_parameter_dtype_mismatch'):
        reader.read_native_sft_checkpoint(checkpoint_path=step,
            model_config_yaml_bytes=b'synthetic: true\n',model_preset='supported-16k')
    assert calls==[]




def test_weight_digest_header_and_flattened_streaming_bytes():
    tensor = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    expected = hashlib.sha256()
    expected.update(repr(("core.weight", "torch.float32", (3, 8))).encode())
    payload = tensor.contiguous().view(torch.uint8).numpy().tobytes()
    for start in range(0, len(payload), reader.HASH_CHUNK):
        expected.update(payload[start:start + reader.HASH_CHUNK])
    actual = hashlib.sha256()
    reader._digest_loaded_tensor(actual, "core.weight", tensor)
    assert actual.hexdigest() == expected.hexdigest()


def test_valid_descriptor_above_old_64k_limit_is_supported(tmp_path, monkeypatch):
    run, step, identity, state = _fixture(tmp_path, monkeypatch)
    yaml_bytes = b"synthetic: true\n"
    result = reader.read_native_sft_checkpoint(checkpoint_path=step,
        model_config_yaml_bytes=yaml_bytes, model_preset="supported-16k")
    # Isolate descriptor sizing from DCP: a large legitimate roster is
    # possible for synchronous per-item layouts. The reader result itself is
    # still produced by the actual tiny DCP fixture above.
    large_result = dict(result)
    large_result["model_file_roster"] = [
        {"path": f"tensor-{i:04d}.distcp", "bytes": 1, "sha256": "a" * 64}
        for i in range(1200)]
    monkeypatch.setattr(reader, "read_native_sft_checkpoint", lambda **_kw: large_result)
    desc = {"schema": "yuformer-native-sft-parent-enrolment-v1",
        "status": "NATIVE_SFT_INTEGRITY_ENROLLED_NOT_MODEL_RELEASE",
        "formal_release": False, "checkpoint_path": str(step),
        "model_config_yaml_utf8": yaml_bytes.decode(),
        "model_config_sha256": hashlib.sha256(yaml_bytes).hexdigest(),
        "model_preset": "supported-16k", "parameter_dtype": "torch.float32", **large_result}
    (step.parent / (step.name + ".yuformer-parent.json")).write_text(json.dumps(desc))
    pin = hashlib.sha256(Path(reader.__file__).read_bytes()).hexdigest()
    proof = reader.verify_native_sft_parent(checkpoint_path=step,
        model_config_sha256=desc["model_config_sha256"], world_size=1,
        reader_contract_sha256=pin)
    assert proof.parent_step == 2

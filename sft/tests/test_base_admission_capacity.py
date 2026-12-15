"""Synthetic regression draft for the formal SFT base-capacity consumer.

NOT_RUN. Uses the existing tiny SFT fixture, synthetic files and a synthetic
gate only; it must never be treated as real admission evidence.
"""
import json
from pathlib import Path

import pytest
import yaml

from test_torchtitan_sft_candidate import fixture_contract
from yuformer_model.config import ModelConfig
from yuformer_sft.offline_dataset import file_sha
from yuformer_sft_ext.config import build_config, runtime_identity
import yuformer_sft_ext.config as config_module


_MISSING = object()


def _formal_contract(tmp_path, *, model_capacity, admitted_capacity=_MISSING):
    contract = fixture_contract(tmp_path)
    contract["mode"] = "production"
    # This fixture exercises capacity admission after the independent explicit
    # checkpoint-mode check, using the qualified synchronous save path.
    contract["checkpoint"] = {"async_mode": "disabled"}
    contract["source_roots"][-1] = str(Path(config_module.__file__).resolve().parents[1])
    model_path = Path(contract["model"]["configs"])
    model_yaml = yaml.safe_load(model_path.read_text())
    model_yaml["presets"]["tiny"]["max_seq_len"] = model_capacity
    model_path.write_text(yaml.safe_dump(model_yaml))

    checkpoint = tmp_path / "synthetic-base-checkpoint"
    checkpoint.mkdir()
    metadata = checkpoint / ".metadata"
    metadata.write_bytes(b"synthetic-metadata-only")
    contract["model"]["base_checkpoint"] = str(checkpoint)
    contract["production_gate"] = str(tmp_path / "synthetic-production-gate.json")
    chain_path = tmp_path / "synthetic-resource-chain.json"
    chain_path.write_text(json.dumps({
        "status": "PASS_COMPLETE_4K_WSD_16K_64K_TRAINING_AND_ACTUAL_CAPABILITY_GATES"
    }))
    contract["resource_release_receipt"] = str(chain_path)

    model_contract = ModelConfig.from_preset(
        contract["model"]["preset"], contract["model"]["configs"]
    ).to_dict()
    if admitted_capacity is _MISSING:
        model_contract.pop("max_seq_len")
    else:
        model_contract["max_seq_len"] = admitted_capacity

    manifest = json.loads(Path(contract["data"]["train_manifest"]).read_text())
    names = ["gpu_forward_backward_parity", "eight_gpu_throughput", "native_sigkill_resume",
             "base_checkpoint_admission", "data_quality_release", "downstream_baseline_protocol"]
    checks = {name: {"status": "PASS"} for name in names}
    checks["base_checkpoint_admission"].update({
        "model_contract": model_contract,
        "source_chain_health_sha256": file_sha(chain_path),
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_metadata_sha256": file_sha(metadata),
    })
    gate = {"status": "PASS", "checks": checks, "runtime_identity": runtime_identity(contract)}
    Path(contract["production_gate"]).write_text(json.dumps(gate, sort_keys=True))
    return contract


def test_valid_64k_admission_remains_accepted(tmp_path):
    contract = _formal_contract(tmp_path, model_capacity=65_536, admitted_capacity=65_536)
    config = build_config(contract)
    assert config.training.seq_len == 32  # tiny fixture; this is capacity wiring only


@pytest.mark.parametrize("bad", [_MISSING, None, True, False, 0, -1, 32.0, "65536", float("nan"), float("inf"), {}, []],
                         ids=["missing", "null", "bool-true", "bool-false", "zero", "negative", "float", "string", "nan", "inf", "dict", "list"])
def test_gate_requires_present_positive_exact_integer_capacity(tmp_path, bad):
    if bad is _MISSING:
        contract = _formal_contract(tmp_path, model_capacity=65_536)
    else:
        contract = _formal_contract(tmp_path, model_capacity=65_536, admitted_capacity=bad)
    with pytest.raises(ValueError, match="max_seq_len"):
        build_config(contract)


def test_model_capacity_below_admitted_capacity_still_fails(tmp_path):
    contract = _formal_contract(tmp_path, model_capacity=32_768, admitted_capacity=65_536)
    with pytest.raises(ValueError, match="semantics/RoPE/capacity"):
        build_config(contract)


def test_larger_model_capacity_than_admitted_remains_allowed(tmp_path):
    contract = _formal_contract(tmp_path, model_capacity=131_072, admitted_capacity=65_536)
    config = build_config(contract)
    assert ModelConfig.from_preset(config.model_spec.model.preset, config.model_spec.model.config_path).max_seq_len == 131_072

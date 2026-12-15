"""Producer-side SFT eval binding, source-only qualification candidate."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat

SFT_DCP_SCHEMA = "yuformer_sft_native_model_dcp_v1"
SFT_CHAT_PROTOCOL = "yuformer_sft_chat_history_v1"
MODEL_KEYSPACE = "bare_model_tensor_keys_plus_training_auxiliary"
_APPROVAL_KEYS = ("production_gate", "resource_release_receipt")


def _path_key(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _sha256_regular(path):
    path = Path(path)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or path.is_symlink():
        raise ValueError("bound input must be a regular nonsymlink file")
    expected = _path_key(before)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    digest = hashlib.sha256()
    total = 0
    try:
        if _path_key(os.fstat(fd)) != expected:
            raise ValueError("bound input changed before hashing")
        while total < before.st_size:
            block = os.read(fd, min(1 << 20, before.st_size - total))
            if not block:
                raise ValueError("bound input was truncated while hashing")
            total += len(block)
            digest.update(block)
        if (_path_key(os.fstat(fd)) != expected or _path_key(path.lstat()) != expected
                or total != before.st_size):
            raise ValueError("bound input changed while hashing")
    finally:
        os.close(fd)
    return digest.hexdigest()


def identity_sha256(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def capture_approval_sha256(contract):
    """Bind external gate bytes outside runtime identity to avoid a gate self-hash cycle."""
    if contract.get("mode") != "production":
        return {}
    result = {}
    for key in _APPROVAL_KEYS:
        path = contract.get(key)
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError("production approval path is missing or not absolute")
        result[key] = _sha256_regular(Path(path))
    return result


def _verify_payload_files(payload):
    artifacts = payload.get("artifact_sha256")
    sources = payload.get("source_sha256")
    if not isinstance(artifacts, dict) or not isinstance(sources, dict) or not sources:
        raise ValueError("SFT identity payload needs artifact and source maps")
    contract = payload.get("contract")
    if not isinstance(contract, dict) or contract.get("mode") != "production":
        raise ValueError("only production SFT may emit a native-eval binding")
    model = contract.get("model")
    data = contract.get("data")
    if not isinstance(model, dict) or not isinstance(data, dict):
        raise ValueError("SFT model/data identity is malformed")
    required = [str(model.get("configs", "")), str(data.get("tokenizer", "")),
                str(data.get("train_manifest", ""))]
    required.extend(str(x) for x in data.get("validation_manifests", []))
    if model.get("base_checkpoint"):
        required.append(str(Path(model["base_checkpoint"]) / ".metadata"))
    if data.get("release_manifest"):
        required.append(str(data["release_manifest"]))
    if any(not path or path not in artifacts for path in required):
        raise ValueError("SFT identity omits model/tokenizer/packed-data/base provenance")
    if not isinstance(payload.get("chat_contract_sha256"), str):
        raise ValueError("SFT chat contract identity is missing")
    merged = dict(artifacts)
    for path, expected in sources.items():
        if path in merged and merged[path] != expected:
            raise ValueError("SFT source/artifact aliases disagree")
        merged[path] = expected
    for path, expected in sorted(merged.items()):
        if not Path(path).is_absolute() or _sha256_regular(path) != expected:
            raise ValueError("SFT source/artifact changed during training")


def build_sft_eval_binding(*, checkpointer, step, runtime_identity_payload,
                           sft_identity, approval_sha256):
    """Called after final save + async finalization, before accounting is replaced."""
    if type(step) is not int or step < 1:
        raise ValueError("production SFT final checkpoint step must be positive")
    if identity_sha256(runtime_identity_payload) != sft_identity:
        raise ValueError("SFT runtime identity payload does not match trainer identity")
    _verify_payload_files(runtime_identity_payload)
    contract = runtime_identity_payload["contract"]
    if capture_approval_sha256(contract) != approval_sha256:
        raise ValueError("SFT production gate/release receipt changed during training")
    if getattr(checkpointer, "last_save_model_only", None) is not False:
        raise ValueError("SFT checkpoint must be the full-state DCP configuration")
    states = getattr(checkpointer, "states", None)
    if not isinstance(states, dict) or "model" not in states or "train_state" not in states:
        raise ValueError("SFT manager lacks the expected model/full-training state mapping")
    create_id = getattr(checkpointer, "_create_checkpoint_id", None)
    if not callable(create_id):
        raise ValueError("SFT manager lacks TorchTitan checkpoint-step mapping")
    checkpoint = Path(create_id(step))
    if checkpoint.is_symlink():
        raise ValueError("SFT final checkpoint directory must not be a symlink")
    checkpoint = checkpoint.resolve(strict=True)
    if not checkpoint.is_dir() or checkpoint.name != f"step-{step}":
        raise ValueError("SFT final checkpoint path does not match trainer step")
    metadata_sha = _sha256_regular(checkpoint / ".metadata")
    return {
        "schema": SFT_DCP_SCHEMA,
        "sft_identity_sha256": sft_identity,
        "runtime_identity_payload": runtime_identity_payload,
        "checkpoint_step": step,
        "checkpoint_dir": str(checkpoint),
        "checkpoint_metadata_sha256": metadata_sha,
        "model_state_keyspace": MODEL_KEYSPACE,
        "chat_contract_sha256": runtime_identity_payload["chat_contract_sha256"],
        "prompt_protocol": SFT_CHAT_PROTOCOL,
        "approval_sha256": dict(approval_sha256),
    }

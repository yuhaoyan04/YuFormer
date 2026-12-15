"""Minimal SFT full-state-DCP to native model-only loader proposal.

The producer currently writes a full training-state DCP. TorchTitan flattens
bare model state keys into the top-level DCP mapping; this helper loads only
the requested native model state keys. It requires a separate SFT accounting
binding and does not fabricate a midtrain handoff.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import stat

SFT_DCP_SCHEMA = "yuformer_sft_native_model_dcp_v1"
SFT_CHAT_PROTOCOL = "yuformer_sft_chat_history_v1"
ACCOUNTING_STATUS = "PASS_ACCOUNTING_NOT_CAPABILITY"


def _sha256_file(path: Path) -> str:
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.is_symlink():
        raise ValueError("bound file must be a regular nonsymlink")
    key = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    expected = key(info)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    digest = hashlib.sha256()
    total = 0
    try:
        if key(os.fstat(fd)) != expected:
            raise ValueError("bound file changed before hashing")
        while total <= info.st_size:
            block = os.read(fd, min(1 << 20, info.st_size - total + 1))
            if not block:
                break
            total += len(block)
            if total > info.st_size:
                raise ValueError("bound file grew while hashing")
            digest.update(block)
        if total != info.st_size or key(os.fstat(fd)) != expected or key(path.lstat()) != expected:
            raise ValueError("bound file changed while hashing")
    finally:
        os.close(fd)
    return digest.hexdigest()


def _identity_sha256(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class SFTModelDCPBinding:
    checkpoint_dir: Path
    sft_identity_sha256: str
    tokenizer_sha256: str
    model_config_sha256: str
    checkpoint_metadata_sha256: str
    chat_contract_sha256: str
    prompt_protocol: str
    approval_sha256: dict = field(default_factory=dict)


def verify_sft_accounting(accounting_path, *, model_config_path, tokenizer_path,
                          expected_case_tokenizer_sha256, expected_chat_contract_sha256,
                          prompt_protocol):
    """Verify the proposed extension to existing SFT accounting, measurement-only.

    The expected `sft_eval_binding` is emitted by the producer patch documented
    beside this module. Legacy accounting without the binding is rejected.
    """
    accounting_path = Path(accounting_path).resolve(strict=True)
    accounting = json.loads(accounting_path.read_bytes())
    if accounting.get("status") != ACCOUNTING_STATUS:
        raise ValueError("SFT accounting is not the existing non-capability status")
    binding = accounting.get("sft_eval_binding")
    if not isinstance(binding, dict) or binding.get("schema") != SFT_DCP_SCHEMA:
        raise ValueError("SFT DCP binding is absent or has an unsupported schema")
    accounting_step = accounting.get("step")
    if (type(accounting_step) is not int or accounting_step < 1
            or binding.get("checkpoint_step") != accounting_step
            or binding.get("model_state_keyspace") != "bare_model_tensor_keys_plus_training_auxiliary"):
        raise ValueError("SFT checkpoint step/model keyspace binding is invalid")
    payload = binding.get("runtime_identity_payload")
    if not isinstance(payload, dict):
        raise ValueError("SFT identity payload is required for independent revalidation")
    identity_sha = _identity_sha256(payload)
    if identity_sha != accounting.get("identity") or identity_sha != binding.get("sft_identity_sha256"):
        raise ValueError("SFT runtime identity digest mismatch")

    artifacts = payload.get("artifact_sha256")
    sources = payload.get("source_sha256")
    if not isinstance(artifacts, dict) or not isinstance(sources, dict):
        raise ValueError("SFT identity lacks artifact/source hash maps")
    bound_files = dict(artifacts)
    for path_text, expected in sources.items():
        if path_text in bound_files and bound_files[path_text] != expected:
            raise ValueError("SFT artifact/source identity aliases disagree")
        bound_files[path_text] = expected
    for path_text, expected in sorted(bound_files.items()):
        path = Path(path_text)
        if not path.is_absolute() or not _valid_sha(expected) or _sha256_file(path) != expected:
            raise ValueError("SFT identity artifact/source changed")

    contract = payload.get("contract")
    if not isinstance(contract, dict):
        raise ValueError("SFT contract identity is malformed")
    if contract.get("mode") != "production":
        raise ValueError("only a production SFT checkpoint can enter this evaluation path")
    base_checkpoint = contract.get("model", {}).get("base_checkpoint")
    if not isinstance(base_checkpoint, str) or not base_checkpoint:
        raise ValueError("SFT base-checkpoint provenance is missing")
    base_metadata = str(Path(base_checkpoint) / ".metadata")
    if base_metadata not in artifacts:
        raise ValueError("SFT identity does not bind initial base DCP metadata")
    model_contract = contract.get("model", {})
    data_contract = contract.get("data", {})
    required_artifacts = [model_contract.get("configs"), data_contract.get("tokenizer"),
                          data_contract.get("train_manifest"), *data_contract.get("validation_manifests", [])]
    if data_contract.get("release_manifest"):
        required_artifacts.append(data_contract["release_manifest"])
    if any(not isinstance(path, str) or path not in artifacts for path in required_artifacts):
        raise ValueError("SFT identity omits model/tokenizer/packed-data provenance")
    approvals = binding.get("approval_sha256")
    if not isinstance(approvals, dict) or set(approvals) != {"production_gate", "resource_release_receipt"}:
        raise ValueError("SFT approval provenance hashes are missing")
    for approval_name, contract_key in (("production_gate", "production_gate"),
                                         ("resource_release_receipt", "resource_release_receipt")):
        path_text = contract.get(contract_key)
        expected = approvals.get(approval_name)
        if (not isinstance(path_text, str) or not _valid_sha(expected)
                or _sha256_file(Path(path_text)) != expected):
            raise ValueError("SFT approval provenance changed")
    gate_path = Path(contract["production_gate"])
    release_path = Path(contract["resource_release_receipt"])
    try:
        gate_doc = json.loads(gate_path.read_bytes())
        release_doc = json.loads(release_path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("SFT approval provenance is not valid JSON") from exc
    if (_sha256_file(gate_path) != approvals["production_gate"]
            or _sha256_file(release_path) != approvals["resource_release_receipt"]):
        raise ValueError("SFT approval provenance changed while parsing")
    required_checks = {"gpu_forward_backward_parity", "eight_gpu_throughput", "native_sigkill_resume",
                       "base_checkpoint_admission", "data_quality_release", "downstream_baseline_protocol"}
    checks = gate_doc.get("checks")
    if (gate_doc.get("status") != "PASS" or gate_doc.get("runtime_identity") != identity_sha
            or not isinstance(checks, dict) or set(checks) != required_checks
            or any(not isinstance(checks[name], dict) or checks[name].get("status") != "PASS"
                   for name in required_checks)):
        raise ValueError("SFT production gate content/runtime identity is invalid")
    base_check = checks["base_checkpoint_admission"]
    expected_base = str(Path(base_checkpoint).resolve())
    expected_base_metadata = artifacts.get(str(Path(base_checkpoint) / ".metadata"))
    if (base_check.get("source_chain_health_sha256") != approvals["resource_release_receipt"]
            or base_check.get("tokenizer_sha256") != artifacts.get(contract.get("data", {}).get("tokenizer"))
            or base_check.get("checkpoint_path") != expected_base
            or base_check.get("checkpoint_metadata_sha256") != expected_base_metadata):
        raise ValueError("SFT production gate base/release/tokenizer binding is invalid")
    if release_doc.get("status") != "PASS_COMPLETE_4K_WSD_16K_64K_TRAINING_AND_ACTUAL_CAPABILITY_GATES":
        raise ValueError("SFT resource-release receipt content is invalid")
    expected_artifacts = {
        str(contract["model"]["configs"]): _sha256_file(Path(model_config_path)),
        str(contract["data"]["tokenizer"]): _sha256_file(Path(tokenizer_path)),
    }
    if any(artifacts.get(path) != digest for path, digest in expected_artifacts.items()):
        raise ValueError("evaluation model config/tokenizer differ from SFT training identity")
    model_config_sha = _sha256_file(Path(model_config_path))
    tokenizer_sha = _sha256_file(Path(tokenizer_path))
    if tokenizer_sha != expected_case_tokenizer_sha256:
        raise ValueError("SFT tokenizer differs from paired evaluation cases")
    chat_sha = payload.get("chat_contract_sha256")
    if chat_sha != expected_chat_contract_sha256:
        raise ValueError("SFT chat contract differs from the selected prompt adapter")
    if prompt_protocol != SFT_CHAT_PROTOCOL:
        raise ValueError("SFT DCP bridge requires the explicit SFT chat protocol")

    checkpoint_text = binding.get("checkpoint_dir")
    if not isinstance(checkpoint_text, str) or not checkpoint_text:
        raise ValueError("SFT checkpoint directory identity is missing")
    checkpoint = Path(checkpoint_text)
    if not checkpoint.is_absolute():
        checkpoint = accounting_path.parent / checkpoint
    if checkpoint.is_symlink():
        raise ValueError("SFT checkpoint directory must not be a symlink")
    checkpoint = checkpoint.resolve(strict=True)
    if not checkpoint.is_dir():
        raise ValueError("SFT checkpoint directory must be a real directory")
    if checkpoint.name != f"step-{accounting_step}":
        raise ValueError("SFT checkpoint directory does not match the accounted final step")
    metadata = checkpoint / ".metadata"
    metadata_sha = _sha256_file(metadata)
    if metadata_sha != binding.get("checkpoint_metadata_sha256"):
        raise ValueError("SFT DCP metadata changed after orderly training completion")
    return SFTModelDCPBinding(
        checkpoint_dir=checkpoint,
        sft_identity_sha256=identity_sha,
        tokenizer_sha256=tokenizer_sha,
        model_config_sha256=model_config_sha,
        checkpoint_metadata_sha256=metadata_sha,
        chat_contract_sha256=chat_sha,
        prompt_protocol=prompt_protocol,
        approval_sha256=dict(approvals),
    )


def load_sft_model_only_dcp(binding: SFTModelDCPBinding, model, dcp_api):
    """Load flat bare model keys from the SFT full-state DCP into native model."""
    if binding.prompt_protocol != SFT_CHAT_PROTOCOL:
        raise ValueError("SFT loader requires the explicit SFT chat protocol")
    checkpoint = Path(binding.checkpoint_dir)
    if checkpoint.is_symlink() or not checkpoint.is_dir():
        raise ValueError("SFT checkpoint must be a real nonsymlink directory")
    metadata = checkpoint / ".metadata"
    if (not _valid_sha(binding.checkpoint_metadata_sha256)
            or _sha256_file(metadata) != binding.checkpoint_metadata_sha256):
        raise ValueError("SFT DCP metadata differs from the verified binding")
    state = model.state_dict()
    if not state or any(not hasattr(value, "shape") for value in state.values()):
        raise ValueError("native model state must be a nonempty tensor mapping")
    dcp_api.load(state, checkpoint_id=binding.checkpoint_dir, no_dist=True)
    if _sha256_file(metadata) != binding.checkpoint_metadata_sha256:
        raise ValueError("SFT DCP metadata changed during weight load")
    model.load_state_dict(state, strict=True)
    return model


def _valid_sha(value):
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))

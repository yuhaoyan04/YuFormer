"""Synthetic end-to-end draft; requires Root's real verifier allowlist entry."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

# Reuse the existing tiny real-TorchTitan SFT saver; it creates only temporary
# data/model fixtures and an actual native DCP checkpoint.
from test_native_sft_parent_enrolment import (
    _save_real_tiny_sft_manager,
    _tiny_contract,
)

from yuformer_rl_ext.native_sft_parent_enrolment import enrol_native_sft_parent
from yuformer_rl_ext.rl_origin_launcher import (
    APPROVED_PARENT_VERIFIER_RELEASES,
    ParentVerifierApproval,
    bind_origin_to_config_factory,
    make_weight_only_origin,
    validate_origin_for_recipe,
)


VERIFIER_SELECTOR = "yuformer_rl_ext.native_sft_checkpoint_reader:verify_native_sft_parent"
VERIFIER_DEPENDENCIES = ('yuformer_ext.model:YuFormerTitanModel', 'yuformer_model.attention:GQAAttention', 'yuformer_model.config:ModelConfig', 'yuformer_model.layers:RMSNorm', 'yuformer_model.model:YuFormerModel', 'yuformer_model.transformer:TransformerBlock', 'yuformer_rl_ext.actor_weight_digest:_chunk_contiguous_logical', 'yuformer_rl_ext.actor_weight_digest:_hash_tensor_bytes')
VERIFIER_DEPENDENCIES_JSON = json.dumps(list(VERIFIER_DEPENDENCIES), separators=(",", ":"))
FACTORY_SELECTOR = "yuformer_rl_ext.rl_production_launcher:build_verified_trainer_config"


def _root_approval():
    rows = [item for item in APPROVED_PARENT_VERIFIER_RELEASES if item[0] == VERIFIER_SELECTOR]
    assert len(rows) == 1, "Root must install exactly one receipt-backed verifier release tuple"
    selector, identity_sha, reader_sha, receipt_sha = rows[0]
    return ParentVerifierApproval(
        schema="yuformer-parent-weight-verifier-approval-v1",
        status="PASS_RL_PARENT_WEIGHT_VERIFIER",
        selector=selector,
        verifier_identity_sha256=identity_sha,
        reader_contract_sha256=reader_sha,
        approval_receipt_sha256=receipt_sha,
        dependency_selectors_json=VERIFIER_DEPENDENCIES_JSON,
    )


def _factory_binding():
    from yuformer_rl_ext.rl_production_launcher import _factory_identity
    return _factory_identity(FACTORY_SELECTOR, ())


def _create_enrolled_tiny_parent(tmp_path):
    contract = _tiny_contract(tmp_path)
    cfg, checkpoint, live_weight_sha = _save_real_tiny_sft_manager(contract, tmp_path)
    result = enrol_native_sft_parent(checkpoint, contract)
    descriptor_path = checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")
    descriptor = json.loads(descriptor_path.read_bytes())
    assert result["status"] == "NATIVE_SFT_INTEGRITY_ENROLLED_NOT_MODEL_RELEASE"
    assert descriptor["formal_release"] is False
    assert descriptor["model_weight_sha256"] == live_weight_sha
    return contract, cfg, checkpoint, descriptor


def test_native_tiny_sft_to_weight_origin_factory_binding_and_worker_revalidation(tmp_path):
    contract, cfg, checkpoint, descriptor = _create_enrolled_tiny_parent(tmp_path)
    model_path = Path(contract["model"]["configs"])
    selector_approval = _root_approval()
    source_sha = hashlib.sha256(b"synthetic-RL-source-attestation").hexdigest()

    from yuformer_rl_ext.native_sft_checkpoint_reader import verify_native_sft_parent
    reader_contract_sha = hashlib.sha256(
        Path(verify_native_sft_parent.__code__.co_filename).read_bytes()).hexdigest()
    assert reader_contract_sha == selector_approval.reader_contract_sha256

    origin = make_weight_only_origin(
        checkpoint_path=checkpoint,
        model_config_path=model_path,
        source_attestation_sha256=source_sha,
        world_size=1,
        verifier_selector=VERIFIER_SELECTOR,
        approval=selector_approval,
        initial_load_path=str(checkpoint),
        initial_load_model_only=True,
        initial_load_in_hf=False,
        initial_load_in_hf_quantized=False,
    )
    assert origin.manifest.training_seed is None
    assert origin.manifest.parent_proof["parent_step"] == cfg.training.steps
    assert origin.manifest.parent_proof["expected_actor_weight_sha256_by_rank"] == {
        "0": descriptor["model_weight_sha256"]
    }

    factory_identity = _factory_binding()
    bound = bind_origin_to_config_factory(
        origin, selector=FACTORY_SELECTOR, identity_sha256=factory_identity)
    # The SFT seed is not inherited. This explicit worker recipe seed is
    # validated independently while the persisted parent origin keeps None.
    worker_debug_seed = 271828
    worker_origin = validate_origin_for_recipe(
        bound.manifest,
        run_intent="new_run",
        model_config_path=model_path,
        source_attestation_sha256=source_sha,
        training_seed=worker_debug_seed,
        config_factory_selector=FACTORY_SELECTOR,
        config_factory_identity_sha256=factory_identity,
    )
    assert worker_origin.manifest.training_seed is None
    assert worker_debug_seed != worker_origin.manifest.training_seed
    assert worker_origin.expected_parent_weights == {"0": descriptor["model_weight_sha256"]}

    forged = replace(selector_approval,
        approval_receipt_sha256=("0" * 64 if selector_approval.approval_receipt_sha256 != "0" * 64 else "1" * 64))
    with pytest.raises(ValueError, match="not pinned"):
        forged.validate()

    altered_proof = dict(bound.manifest.parent_proof)
    altered_proof["parent_step"] += 1
    altered_record = replace(bound.manifest, parent_proof=altered_proof)
    with pytest.raises(ValueError, match="did not reproduce the exact approved parent proof"):
        validate_origin_for_recipe(
            altered_record, run_intent="new_run", model_config_path=model_path,
            source_attestation_sha256=source_sha, training_seed=worker_debug_seed,
            config_factory_selector=FACTORY_SELECTOR,
            config_factory_identity_sha256=factory_identity)


def test_dependency_list_drift_cannot_reuse_root_verifier_identity(tmp_path):
    contract, _cfg, checkpoint, _descriptor = _create_enrolled_tiny_parent(tmp_path)
    approval = _root_approval()
    altered = replace(approval, dependency_selectors_json="[]")
    with pytest.raises(ValueError, match="source changed since its release approval"):
        make_weight_only_origin(
            checkpoint_path=checkpoint,
            model_config_path=Path(contract["model"]["configs"]),
            source_attestation_sha256=hashlib.sha256(b"synthetic-source").hexdigest(),
            world_size=1,
            verifier_selector=VERIFIER_SELECTOR,
            approval=altered,
            initial_load_path=str(checkpoint),
            initial_load_model_only=True,
            initial_load_in_hf=False,
            initial_load_in_hf_quantized=False)


def test_enrolled_descriptor_tamper_is_not_accepted_as_parent(tmp_path):
    contract, _cfg, checkpoint, descriptor = _create_enrolled_tiny_parent(tmp_path)
    from yuformer_rl_ext.native_sft_checkpoint_reader import verify_native_sft_parent, ReaderError
    path = checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")
    descriptor["formal_release"] = True
    path.write_text(json.dumps(descriptor, sort_keys=True, separators=(",", ":")))
    reader_sha = hashlib.sha256(Path(verify_native_sft_parent.__code__.co_filename).read_bytes()).hexdigest()
    with pytest.raises(ReaderError, match="descriptor_identity_mismatch"):
        verify_native_sft_parent(checkpoint_path=checkpoint,
            model_config_sha256=descriptor["model_config_sha256"],
            world_size=1, reader_contract_sha256=reader_sha)

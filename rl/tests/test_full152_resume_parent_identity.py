from types import SimpleNamespace

import pytest

from yuformer_rl_ext.full152_native_config import _require_resume_parent_binding
from yuformer_rl_ext.rl_origin_launcher import OriginManifest, ORIGIN_SCHEMA


def _origin():
    proof = {
        "schema": "yuformer-verified-parent-weight-proof-v1",
        "checkpoint_path": "/nonexistent/parent-dcp",
        "parent_run_identity_sha256": "a" * 64,
        "generation_id": "native-sft-step-0-" + "b" * 16,
        "parent_step": 0,
        "manifest_sha256": "b" * 64,
        "marker_sha256": "c" * 64,
        "model_config_sha256": "d" * 64,
        "reader_contract_sha256": "e" * 64,
        "expected_actor_weight_sha256_by_rank": {str(i): "f" * 64 for i in range(8)},
    }
    manifest = OriginManifest(
        schema=ORIGIN_SCHEMA, origin_kind="weight_only_new_run",
        initial_state_identity_sha256="1" * 64, evidence_manifest_sha256="2" * 64,
        verification_contract_sha256="3" * 64, source_attestation_sha256="4" * 64,
        model_config_sha256="5" * 64, training_seed=None, parent_proof=proof,
        parent_verifier_selector="yuformer_rl_ext.native_sft_checkpoint_reader:verify_native_sft_parent",
        parent_verifier_identity_sha256="6" * 64, parent_approval_receipt_sha256="7" * 64,
        parent_verifier_dependencies_json="[]", config_factory_selector=None,
        config_factory_identity_sha256=None)
    manifest.validate()
    return SimpleNamespace(manifest=manifest)


def test_same_run_resume_checks_parent_identity_without_opening_old_path():
    _require_resume_parent_binding(_origin(), checkpoint_path="/nonexistent/parent-dcp",
        descriptor_sha256="b" * 64, model_config_sha256="d" * 64,
        parent_weight_sha256="f" * 64)


def test_same_run_resume_rejects_stale_parent_binding_without_opening_path():
    with pytest.raises(ValueError, match="E_FULL152_RESUME_PARENT_BINDING"):
        _require_resume_parent_binding(_origin(), checkpoint_path="/nonexistent/other",
            descriptor_sha256="b" * 64, model_config_sha256="d" * 64,
            parent_weight_sha256="f" * 64)

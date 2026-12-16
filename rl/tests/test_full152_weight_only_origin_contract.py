import json
from dataclasses import replace

import pytest

from yuformer_rl_ext.rl_origin_launcher import OriginManifest, ORIGIN_SCHEMA
from yuformer_rl_ext.rl_production_launcher import _require_full152_weight_only_origin


def _weight_only_manifest():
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
    return manifest


def test_full152_origin_accepts_actual_typed_weight_only_manifest_with_no_parent_seed():
    manifest = _weight_only_manifest()
    _require_full152_weight_only_origin(manifest)


def test_full152_origin_rejects_inherited_parent_seed_and_wrong_origin_kind():
    manifest = _weight_only_manifest()
    with pytest.raises(ValueError):
        _require_full152_weight_only_origin(replace(manifest, training_seed=123))
    with pytest.raises(ValueError):
        _require_full152_weight_only_origin(replace(manifest, origin_kind="fresh_initialization"))

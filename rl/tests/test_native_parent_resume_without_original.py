"""Persisted origin metadata must not reopen a superseded SFT parent."""
import hashlib
from pathlib import Path

import pytest

from test_native_sft_weight_origin_integration import (
    FACTORY_SELECTOR, VERIFIER_SELECTOR, _create_enrolled_tiny_parent,
    _factory_binding, _root_approval,
)
from yuformer_rl_ext.rl_origin_launcher import (
    bind_origin_to_config_factory, make_weight_only_origin,
    validate_origin_for_recipe,
)


def test_same_run_metadata_uses_persisted_origin_without_original_parent(tmp_path):
    contract, _cfg, checkpoint, _descriptor = _create_enrolled_tiny_parent(tmp_path)
    model_path = Path(contract["model"]["configs"])
    source_sha = hashlib.sha256(b"synthetic-resume-source").hexdigest()
    origin = make_weight_only_origin(
        checkpoint_path=checkpoint, model_config_path=model_path,
        source_attestation_sha256=source_sha, world_size=1,
        verifier_selector=VERIFIER_SELECTOR, approval=_root_approval(),
        initial_load_path=str(checkpoint), initial_load_model_only=True,
        initial_load_in_hf=False, initial_load_in_hf_quantized=False,
    )
    factory_sha = _factory_binding()
    bound = bind_origin_to_config_factory(
        origin, selector=FACTORY_SELECTOR, identity_sha256=factory_sha)
    # These are newly generated temporary fixture files, never real assets.
    (checkpoint / ".metadata").unlink()
    (checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")).unlink()
    restored = validate_origin_for_recipe(
        bound.manifest, run_intent="same_run_resume", model_config_path=model_path,
        source_attestation_sha256=source_sha, training_seed=314159,
        config_factory_selector=FACTORY_SELECTOR,
        config_factory_identity_sha256=factory_sha,
    )
    assert restored.manifest.sha256 == bound.manifest.sha256
    assert restored.manifest.training_seed is None
    assert not (checkpoint / ".metadata").exists()
    # This is only origin metadata admission. The checkpoint manager must
    # independently validate this run's complete DCP/journal before training.
    with pytest.raises(ValueError, match="source attestation"):
        validate_origin_for_recipe(
            bound.manifest, run_intent="same_run_resume",
            model_config_path=model_path, source_attestation_sha256="0" * 64,
            training_seed=314159, config_factory_selector=FACTORY_SELECTOR,
            config_factory_identity_sha256=factory_sha,
        )

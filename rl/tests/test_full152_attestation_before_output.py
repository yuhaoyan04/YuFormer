"""Issue full-profile source identity before a fresh output directory exists."""
import json
from types import SimpleNamespace
from unittest.mock import patch

from yuformer_rl.tensor_cached_sampler import model_config_sha256
from yuformer_rl_ext.full152_native_config import make_source_attestation
from yuformer_rl_ext.rl_dcp_recipe import ModelConfig


def test_source_attestation_needs_no_output_parent_payload_or_model_allocation(tmp_path):
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "model": {"type": "WordLevel",
        "vocab": {"<eos>": 0, "[UNK]": 1}, "unk_token": "[UNK]"}}))
    (tokenizer / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}))
    config_path = tmp_path / "model.yaml"
    config_path.write_text(json.dumps({"presets": {"supported-16k": {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
        "max_seq_len": 64, "window_size": 4, "attention_every": 2,
        "rope_percent": .5, "qk_norm": True, "attention_output_gate": True,
        "tie_word_embeddings": True}}}))
    config = ModelConfig.from_preset("supported-16k", config_path)
    config_sha = model_config_sha256(SimpleNamespace(config=config))
    run_root = tmp_path / "not-created-run"
    missing_parent = tmp_path / "unopened-parent-checkpoint"
    with patch("yuformer_rl_ext.full152_native_callbacks.configure_sampler_model",
               side_effect=AssertionError("runtime binding before output reservation")) as bind, \
         patch("yuformer_model.model.YuFormerModel.__init__",
               side_effect=AssertionError("source identity must allocate no model")), \
         patch("torch.cuda._lazy_init", side_effect=AssertionError("no CUDA before admission")):
        attestation = make_source_attestation(
            tokenizer_path=str(tokenizer), model_config_path=str(config_path),
            context_handoff_sha256="a" * 64,
            expected_effective_model_config_sha256=config_sha,
            parent_weight_sha256="c" * 64,
            parent_checkpoint_path=str(missing_parent), node_context_out_dir=str(run_root))
    bind.assert_not_called()
    assert len(attestation.sha256) == 64
    assert not run_root.exists() and not missing_parent.exists()

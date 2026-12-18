from yuformer_rl.schema4_shadow_dcp_installer import _yuformer_state_upper_bound


def _tiny_config():
    return {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
        "max_seq_len": 64, "attention_every": 1, "qk_norm": True,
        "attention_output_gate": False, "tie_word_embeddings": True}


def test_cpu_estimator_keeps_eight_byte_default_and_cuda_profile_is_explicit_fp32():
    config = _tiny_config()
    cpu_default = _yuformer_state_upper_bound(config)
    cuda_bound = _yuformer_state_upper_bound(config, dtype_bytes=4,
        buffer_allowance_bytes=512 << 20)
    assert cuda_bound == (cpu_default // 2) + (512 << 20)
    assert cuda_bound > cpu_default // 2

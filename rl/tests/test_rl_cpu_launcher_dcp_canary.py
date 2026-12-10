"""Unrun two-rank B4 launcher-to-train_step/DCP CPU integration canary.

This test exercises a real CPU-qualification launch and real
RLActionTrainer.train_step on a manual method shell. It deliberately does not
call the CUDA-oriented Trainer constructor and is not a production sampler,
FSDP, GPU, or 1.52B checkpoint-transport qualification.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(_ROOT / "rl/backends/torchtitan"),
    str(_ROOT / "rl/src"),
    str(_ROOT / "model/src"),
    str(_ROOT / "pretrain/backends/torchtitan"),
    str(_ROOT / "sft/src"),
    str(_ROOT / "sft/backends/torchtitan"),
]

from yuformer_rl_ext.rl_cpu_canary_config import source_attestation
from yuformer_rl_ext.rl_origin_launcher import make_fresh_origin
from yuformer_rl_ext.rl_production_launcher import launch


def _launch_args(run_root: Path, tokenizer_root: Path, *, update_count: int,
        model_intent: Path, run_intent: str, origin):
    model_config_path = str(model_intent)
    factory_selector = "yuformer_rl_ext.rl_cpu_canary_config:build_config"
    return dict(
        run_root=run_root,
        run_intent=run_intent,
        origin=origin,
        config_factory_selector=factory_selector,
        config_factory_dependencies=(),
        factory_kwargs={
            "model_config_path": model_config_path,
            "tokenizer_path": str(tokenizer_root),
            "training_seed": 913,
            "source_attestation_sha256": source_attestation(
                tokenizer_path=str(tokenizer_root), model_config_path=model_config_path
            ).sha256,
        },
        nproc_per_node=2,
        timeout_seconds=180,
        mode="cpu_qualification",
        cpu_runner_selector=(
            "yuformer_rl_ext.rl_cpu_two_rank_canary:run_cpu_two_rank_dcp_trainstep"
        ),
        cpu_runner_dependencies=(),
        cpu_runner_args={"update_count": update_count},
    )


def _read_summary(root: Path, name: str):
    value = json.loads((root / name).read_text())
    assert value["scope"] == "CPU_DDP_method_shell_fixed_teacher_forced_rollouts_tiny_native_DCP_only"
    return value


def test_b4_launch_real_train_step_two_updates_matches_fresh_plus_resume(tmp_path, monkeypatch):
    """Continuous 0→2 equals fresh 0→1 plus same-run restored 1→2."""
    tokenizer_root = tmp_path / "tokenizer-assets"
    tokenizer_root.mkdir()
    # The qualified tokenizer binding is content-only here; no tokenizer is
    # constructed or used to render the synthetic fixture prompt.
    (tokenizer_root / "tokenizer.json").write_bytes(b"{}\n")
    (tokenizer_root / "chat_template.jinja").write_bytes(b"{{ messages }}\n")
    tiny_model_config = tmp_path / "tiny_model_config.json"
    tiny_model_config.write_text(json.dumps({"presets": {"tiny": {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_layers": 1, "num_heads": 4, "num_kv_heads": 2,
        "max_seq_len": 16, "window_size": 8, "attention_every": 2,
        "rope_every": 1, "rope_base": 5000000.0, "rope_percent": 0.5,
        "qk_norm": True, "attention_output_gate": True,
        "tie_word_embeddings": True, "pad_token_id": 0, "eos_token_id": 0,
    }}}, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    model_config_path = str(tiny_model_config)
    attestation = source_attestation(
        tokenizer_path=str(tokenizer_root), model_config_path=model_config_path
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    python_paths = [
        str(_ROOT / "rl/backends/torchtitan"), str(_ROOT / "rl/src"),
        str(_ROOT / "model/src"), str(_ROOT / "pretrain/backends/torchtitan"),
        str(_ROOT / "sft/src"), str(_ROOT / "sft/backends/torchtitan"),
    ]
    prior = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(python_paths + ([prior] if prior else [])))

    continuous = tmp_path / "continuous"
    first = make_fresh_origin(model_config_path=model_config_path,
        source_attestation_sha256=attestation.sha256, training_seed=913,
        initial_load_path=None, model_only=False, hf_load=False)
    assert launch(**_launch_args(continuous, tokenizer_root, update_count=2, model_intent=tiny_model_config,
        run_intent="new_run", origin=first)) == 0
    continuous_summary = _read_summary(continuous, "cpu-canary-0-2.json")

    resumed = tmp_path / "resumed"
    first_half = make_fresh_origin(model_config_path=model_config_path,
        source_attestation_sha256=attestation.sha256, training_seed=913,
        initial_load_path=None, model_only=False, hf_load=False)
    assert launch(**_launch_args(resumed, tokenizer_root, update_count=1, model_intent=tiny_model_config,
        run_intent="new_run", origin=first_half)) == 0
    first_summary = _read_summary(resumed, "cpu-canary-0-1.json")
    assert first_summary["end_step"] == 1
    assert launch(**_launch_args(resumed, tokenizer_root, update_count=1, model_intent=tiny_model_config,
        run_intent="same_run_resume", origin=None)) == 0
    resumed_summary = _read_summary(resumed, "cpu-canary-1-2.json")

    for field in (
        "run_identity", "end_step", "actor_state_sha256", "optimizer_state_sha256",
        "scheduler_state_sha256", "rng_sha256", "trainer_ntokens_seen",
        "action_tokens_seen_global", "journal_dispatch_cursor",
        "journal_weight_sha256", "journal_policy_revision",
    ):
        assert continuous_summary[field] == resumed_summary[field], field
    assert continuous_summary["start_step"] == 0
    assert resumed_summary["start_step"] == 1
    assert continuous_summary["end_step"] == resumed_summary["end_step"] == 2
    assert continuous_summary["action_tokens_seen_global"] == 16
    assert continuous_summary["action_tokens_per_update"] == [8, 8]
    assert resumed_summary["action_tokens_per_update"] == [8]
    assert continuous_summary["initial_actor_state_sha256"] != continuous_summary["actor_state_sha256"]
    assert resumed_summary["initial_actor_state_sha256"] != resumed_summary["actor_state_sha256"]
    assert continuous_summary["journal_dispatch_cursor"] == 2
    assert continuous_summary["worker_ack_current"] is True
    assert resumed_summary["worker_ack_current"] is True


def test_cpu_canary_state_digest_handles_scalar_and_noncontiguous_tensors():
    import torch
    from yuformer_rl_ext.rl_cpu_two_rank_canary import _sha_nested_state, _sha_tensor_state

    scalar = torch.tensor(1.0, dtype=torch.float32)
    scalar_copy = scalar.clone()
    vector = torch.tensor([1.0], dtype=torch.float32)
    vector_other_dtype = torch.tensor([1.0], dtype=torch.float64)
    noncontiguous = torch.arange(6, dtype=torch.float32).reshape(2, 3)[:, ::2]
    contiguous = noncontiguous.contiguous()
    assert _sha_nested_state({"step": scalar}) == _sha_nested_state({"step": scalar_copy})
    assert _sha_nested_state({"state": scalar}) != _sha_nested_state({"state": vector})
    assert _sha_nested_state({"state": vector}) != _sha_nested_state({"state": vector_other_dtype})
    assert _sha_nested_state({"state": noncontiguous}) == _sha_nested_state({"state": contiguous})
    assert _sha_tensor_state({"state": scalar}) != _sha_tensor_state({"state": vector})
    assert _sha_tensor_state({"state": vector}) != _sha_tensor_state({"state": vector_other_dtype})
    assert _sha_tensor_state({"state": noncontiguous}) == _sha_tensor_state({"state": contiguous})

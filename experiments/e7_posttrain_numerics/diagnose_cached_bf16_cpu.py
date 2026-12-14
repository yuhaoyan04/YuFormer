#!/usr/bin/env python3
"""CPU-only numerical diagnostic for cached decoding; independent of production training."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

ROOT = Path(__file__).resolve().parents[2]
MODEL_SRC = ROOT / "model/src"
RL_SRC = ROOT / "rl/src"
# This program imports only the explicit, pinned public overlay when Root runs it.
sys.path.insert(0, str(MODEL_SRC))
sys.path.insert(0, str(RL_SRC))

from yuformer_model.config import ModelConfig
from yuformer_model.model import create_model
from yuformer_rl.cached_policy import CachedYuFormerPolicy
from yuformer_rl.tensor_cached_sampler import (
    PolicyHead,
    SamplerLimits,
    TensorCachedSampler,
    WorkerBinding,
    model_config_sha256,
)

SCHEMA = "yuformer_cached_bf16_cpu_diagnostic_v3"
VOCAB = 256
EOS_ID = VOCAB - 1
CONTROL_EOS_ID = 0
PROMPT_LENGTHS = (17, 31)
CHUNK_SIZES = (1, 8, 32)
DECODE_CAP = 6
MODEL_SEED = 20261213
PROMPT_SEED = 20261214
TEACHER_SEED = 20261215
SAMPLE_SEED = 20261216
MAX_PARAMETERS = 10_000_000
MAX_ESTIMATED_TENSOR_BYTES = 128 * 1024 * 1024
TRANSIENT_ACCOUNTING_RESERVE = 32 * 1024 * 1024


PROFILE_SPECS = (
    ("baseline_synthetic", {
        "qk_norm": False,
        "attention_output_gate": False,
        "bf16_hygiene": False,
        "tie_word_embeddings": False,
    }),
    ("pretrain_final_mode_flags_tiny_geometry", {
        "qk_norm": True,
        "attention_output_gate": True,
        # The public pretrain-final preset omits bf16_hygiene; ModelConfig's
        # declared default is False, so this follows the effective preset.
        "bf16_hygiene": False,
        "tie_word_embeddings": True,
    }),
)


def _config(flags: dict[str, bool]) -> ModelConfig:
    return ModelConfig(
        vocab_size=VOCAB,
        hidden_size=256,
        intermediate_size=512,
        num_layers=6,
        num_heads=4,
        num_kv_heads=1,
        max_seq_len=64,
        window_size=16,
        attention_every=6,
        rope_every=1,
        rope_base=5_000_000.0,
        rope_percent=0.334,
        qk_norm=flags["qk_norm"],
        attention_output_gate=flags["attention_output_gate"],
        bf16_hygiene=flags["bf16_hygiene"],
        tie_word_embeddings=flags["tie_word_embeddings"],
        attn_impl="sdpa",
    )


def _expected_parameter_ceiling(config: ModelConfig) -> int:
    h = config.hidden_size
    q = config.num_heads * config.head_dim
    kv = config.num_kv_heads * config.head_dim
    qkv = config.num_layers * h * (q + 2 * kv)
    gated_qkv = (config.num_swa_layers * h * q
                 if config.attention_output_gate else 0)
    attention_output = config.num_layers * q * h
    mlp = config.num_layers * 3 * h * config.intermediate_size
    norms = (2 * config.num_layers + 1) * h
    qk_norms = config.num_layers * 2 * config.head_dim if config.qk_norm else 0
    embedding_heads = config.vocab_size * h * (1 if config.tie_word_embeddings else 2)
    return qkv + gated_qkv + attention_output + mlp + norms + qk_norms + embedding_heads


def _finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor).all().item())


def _delta(reference: torch.Tensor, candidate: torch.Tensor) -> tuple[float, float, bool]:
    reference = reference.float()
    candidate = candidate.float()
    finite = _finite(reference) and _finite(candidate)
    if not finite:
        return float("nan"), float("nan"), False
    absolute = float((reference - candidate).abs().max().item())
    scale = max(float(reference.abs().max().item()), 1e-12)
    relative = absolute / scale
    if not math.isfinite(absolute) or not math.isfinite(relative):
        return float("nan"), float("nan"), False
    return absolute, relative, True


def _distribution_delta(reference_logits: torch.Tensor,
                        candidate_logits: torch.Tensor) -> tuple[float, float, bool, bool]:
    """Float64 diagnostic: KL(reference || candidate), TV, and argmax change."""
    reference = reference_logits.to(dtype=torch.float64)
    candidate = candidate_logits.to(dtype=torch.float64)
    if not _finite(reference) or not _finite(candidate):
        return float("nan"), float("nan"), False, False
    reference_logp = torch.log_softmax(reference, dim=-1)
    candidate_logp = torch.log_softmax(candidate, dim=-1)
    reference_p = reference_logp.exp()
    candidate_p = candidate_logp.exp()
    kl = (reference_p * (reference_logp - candidate_logp)).sum(dim=-1)
    tv = 0.5 * (reference_p - candidate_p).abs().sum(dim=-1)
    finite = (_finite(reference_logp) and _finite(candidate_logp)
              and _finite(reference_p) and _finite(candidate_p)
              and _finite(kl) and _finite(tv))
    if not finite:
        return float("nan"), float("nan"), False, False
    kl_value = float(kl.max().item())
    tv_value = float(tv.max().item())
    argmax_changed = bool((reference.argmax(dim=-1) != candidate.argmax(dim=-1)).any().item())
    return kl_value, tv_value, argmax_changed, math.isfinite(kl_value) and math.isfinite(tv_value)


def _parameter_and_buffer_bytes(model: torch.nn.Module) -> tuple[int, int, int]:
    parameters = sum(p.numel() * p.element_size() for p in model.parameters())
    buffers = sum(b.numel() * b.element_size() for b in model.buffers())
    count = sum(p.numel() for p in model.parameters())
    return count, parameters, buffers


def _seed_cpu_global(seed: int) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.random.set_rng_state(generator.get_state())


def _cache_geometry(policy: CachedYuFormerPolicy, cache, prompt_length: int,
                    capacity: int) -> tuple[list[dict], int]:
    config = policy.config
    if cache.cursor != prompt_length or len(cache.layers) != config.num_layers:
        raise AssertionError("cache cursor/layer count differs from the requested geometry")
    records = []
    total = 0
    for index, (layer, entry) in enumerate(zip(policy.model.layers, cache.layers)):
        attention = layer.self_attn
        if entry is None:
            actual = None
            if attention.is_full or min(attention.window_size - 1, prompt_length) != 0:
                raise AssertionError("required K/V cache is missing")
        else:
            if type(entry) is not tuple or len(entry) != 2:
                raise AssertionError("K/V cache pair has invalid structure")
            key, value = entry
            if tuple(key.shape) != tuple(value.shape) or key.dtype != value.dtype:
                raise AssertionError("K/V cache geometry or dtype differs")
            expected_len = capacity if attention.is_full else min(attention.window_size - 1, prompt_length)
            expected = (1, config.num_kv_heads, expected_len, config.head_dim)
            if tuple(key.shape) != expected or key.dtype != next(policy.model.parameters()).dtype:
                raise AssertionError("K/V cache does not match attention geometry")
            total += key.numel() * key.element_size() + value.numel() * value.element_size()
            actual = list(key.shape)
        records.append({
            "layer_index": index,
            "kind": "full" if attention.is_full else "swa",
            "global_attention": bool(attention.is_full),
            "swa_attention": bool(not attention.is_full),
            "rope_enabled": bool(attention.use_rope),
            "gate_enabled": bool(attention.has_gate),
            "qk_norm_enabled": bool(config.qk_norm),
            "bf16_hygiene_enabled": bool(config.bf16_hygiene),
            "cache_shape": actual,
        })
    if sum(layer.self_attn.is_full for layer in policy.model.layers) != 1:
        raise AssertionError("tiny architecture must have exactly one full-attention layer")
    if sum(not layer.self_attn.is_full for layer in policy.model.layers) != 5:
        raise AssertionError("tiny architecture must have exactly five SWA layers")
    return records, total


def _full_prefix_logits(model: torch.nn.Module, prefix: torch.Tensor) -> torch.Tensor:
    logits = model(prefix.reshape(1, -1))[:, -1, :].float()
    if tuple(logits.shape) != (1, VOCAB):
        raise AssertionError("full-prefix logits have unexpected shape")
    return logits


def _full_prefix_group_logits(model: torch.nn.Module, prefixes: torch.Tensor) -> torch.Tensor:
    logits = model(prefixes)[:, -1, :].float()
    if tuple(logits.shape) != (prefixes.shape[0], VOCAB):
        raise AssertionError("group full-prefix logits have unexpected shape")
    return logits


def _case(model: torch.nn.Module, dtype_name: str, prompt_length: int,
          chunk_size: int, case_index: int, parameter_bytes: int,
          buffer_bytes: int, profile_name: str, model_seed: int) -> dict:
    prompt_gen = torch.Generator(device="cpu").manual_seed(PROMPT_SEED + prompt_length)
    prompt = torch.randint(1, VOCAB - 1, (prompt_length,),
                           generator=prompt_gen, dtype=torch.int64)
    teacher_gen = torch.Generator(device="cpu").manual_seed(
        TEACHER_SEED + prompt_length * 10 + chunk_size)
    teacher = torch.randint(1, VOCAB - 1, (DECODE_CAP,),
                            generator=teacher_gen, dtype=torch.int64)
    teacher[-1] = EOS_ID

    policy = CachedYuFormerPolicy(model, policy_version=0)
    capacity = prompt_length + DECODE_CAP
    with torch.inference_mode():
        cached_logits, cache = policy.prefill(
            prompt.unsqueeze(0), chunk_size=chunk_size, max_tokens=capacity)
        geometry, cache_bytes = _cache_geometry(policy, cache, prompt_length, capacity)
        teacher_abs = teacher_rel = teacher_lp_abs = teacher_lp_rel = 0.0
        teacher_kls = []
        teacher_tvs = []
        teacher_argmax_changes = 0
        all_finite = True
        prefix = prompt.clone()
        teacher_rows = []
        for step, selected_token in enumerate(teacher.tolist()):
            full_logits = _full_prefix_logits(model, prefix)
            abs_delta, rel_delta, finite = _delta(full_logits, cached_logits)
            kl_value, tv_value, argmax_changed, dist_finite = _distribution_delta(
                full_logits, cached_logits)
            all_finite &= finite and dist_finite
            if dist_finite:
                teacher_kls.append(kl_value)
                teacher_tvs.append(tv_value)
                teacher_argmax_changes += int(argmax_changed)
            full_lp = torch.log_softmax(full_logits, dim=-1)[0, selected_token]
            cached_lp = torch.log_softmax(cached_logits.float(), dim=-1)[0, selected_token]
            lp_abs, lp_rel, lp_finite = _delta(full_lp.reshape(1), cached_lp.reshape(1))
            all_finite &= lp_finite
            teacher_abs = max(teacher_abs, abs_delta)
            teacher_rel = max(teacher_rel, rel_delta)
            teacher_lp_abs = max(teacher_lp_abs, lp_abs)
            teacher_lp_rel = max(teacher_lp_rel, lp_rel)
            teacher_rows.append({
                "step": step + 1,
                "token": selected_token,
                "is_eos": selected_token == EOS_ID,
                "full_prefix_logprob": float(full_lp.item()) if lp_finite else None,
                "cached_logprob": float(cached_lp.item()) if lp_finite else None,
                "abs_delta": lp_abs if lp_finite else None,
                "kl_reference_to_cached": kl_value if dist_finite else None,
                "total_variation": tv_value if dist_finite else None,
                "argmax_changed": argmax_changed if dist_finite else None,
            })
            if step + 1 < DECODE_CAP:
                token = torch.tensor([[selected_token]], dtype=torch.int64)
                cached_logits = policy.forward_chunk(token, cache)
                prefix = torch.cat((prefix, token[0]))

        binding = WorkerBinding(
            worker_id="cpu-numerical-diagnostic",
            worker_incarnation=f"synthetic-{case_index:02d}",
            sync_epoch=0,
        )
        config_sha = model_config_sha256(model)
        head = PolicyHead(
            run_id="synthetic-run",
            trainer_incarnation="synthetic-trainer",
            journal_epoch=0,
            policy_revision=0,
            actor_weight_sha256="a" * 64,
            model_config_sha256=config_sha,
        )
        sampler = TensorCachedSampler(
            model,
            binding=binding,
            limits=SamplerLimits(
                max_group_size=2,
                max_prompt_tokens=max(PROMPT_LENGTHS),
                max_new_tokens=DECODE_CAP,
                max_group_action_tokens=2 * DECODE_CAP,
                max_estimated_kv_bytes=64 * 1024 * 1024,
                max_output_buffer_bytes=64 * 1024,
            ),
        )
        sampler.activate_after_install(
            head, worker_binding=WorkerBinding(binding.worker_id, binding.worker_incarnation,
                                               binding.sync_epoch + 1),
            observed_weight_sha256=head.actor_weight_sha256)
        group = sampler.generate_group(
            task_id=f"diag-{case_index:02d}",
            prompt_id=f"prompt-{prompt_length}",
            sampling_seed=SAMPLE_SEED + case_index,
            prompt_ids=prompt,
            group_size=2,
            max_new_tokens=DECODE_CAP,
            eos_token_id=EOS_ID,
            expected_head_sha256=head.digest,
            prefill_chunk_size=chunk_size,
        )
        sample_lp_abs = sample_lp_rel = 0.0
        eos_rows = []
        members = group.members
        if len(members) != 2:
            raise AssertionError("sampler group size differs from requested batch size")
        sample_prefixes = [prompt.clone() for _member in members]
        sample_steps_by_member = [[] for _member in members]
        for member in members:
            if (len(member.response_ids) != len(member.behavior_logprobs)
                    or len(member.response_ids) != len(member.action_mask)
                    or member.action_mask != (True,) * len(member.response_ids)):
                raise AssertionError("sampler token/logprob/action-mask rows differ")
            expected_terminated = bool(member.response_ids and member.response_ids[-1] == EOS_ID)
            expected_truncated = not expected_terminated and len(member.response_ids) == DECODE_CAP
            if member.terminated != expected_terminated or member.truncated != expected_truncated:
                raise AssertionError("sampler EOS/truncation flags disagree with emitted tokens")
        sampled_decode_steps = max((len(member.response_ids) for member in members), default=0)
        for step in range(sampled_decode_steps):
            # Match the sampler's actual group batch dimension. Inactive rows
            # receive a harmless synthetic suffix; rows never attend across batch.
            full_batch_logits = _full_prefix_group_logits(model, torch.stack(sample_prefixes))
            for member_index, member in enumerate(members):
                if step >= len(member.response_ids):
                    continue
                token_id = member.response_ids[step]
                cached_lp_value = member.behavior_logprobs[step]
                reference_logits = full_batch_logits[member_index:member_index + 1]
                reference_lp = torch.log_softmax(reference_logits, dim=-1)[0, token_id]
                cached_lp_tensor = torch.tensor([cached_lp_value], dtype=torch.float32)
                lp_abs, lp_rel, finite = _delta(reference_lp.reshape(1), cached_lp_tensor)
                all_finite &= finite
                sample_lp_abs = max(sample_lp_abs, lp_abs)
                sample_lp_rel = max(sample_lp_rel, lp_rel)
                sample_steps_by_member[member_index].append({
                    "token": token_id,
                    "full_prefix_logprob": float(reference_lp.item()) if finite else None,
                    "cached_logprob": float(cached_lp_value) if finite else None,
                    "abs_delta": lp_abs if finite else None,
                })
            for member_index, member in enumerate(members):
                token_id = (member.response_ids[step]
                            if step < len(member.response_ids) else EOS_ID)
                sample_prefixes[member_index] = torch.cat((
                    sample_prefixes[member_index],
                    torch.tensor([token_id], dtype=torch.int64),
                ))
        for member_index, member in enumerate(members):
            expected_terminated = bool(member.response_ids and member.response_ids[-1] == EOS_ID)
            expected_truncated = not expected_terminated and len(member.response_ids) == DECODE_CAP
            eos_rows.append({
                "member_index": member.member_index,
                "response_length": len(member.response_ids),
                "response_ids": list(member.response_ids),
                "last_token_is_eos": expected_terminated,
                "terminated": member.terminated,
                "truncated": member.truncated,
                "action_mask_length": len(member.action_mask),
                "selected_logprob_comparisons": sample_steps_by_member[member_index],
            })

    estimated_tensor_bytes = (parameter_bytes + buffer_bytes + cache_bytes
                              + (prompt.numel() + DECODE_CAP * 2) * 8
                              + TRANSIENT_ACCOUNTING_RESERVE)
    if estimated_tensor_bytes > MAX_ESTIMATED_TENSOR_BYTES:
        raise MemoryError("diagnostic tensor-storage estimate exceeds 128 MiB")
    return {
        "case": case_index,
        "profile": profile_name,
        "model_seed": model_seed,
        "dtype": dtype_name,
        "sampled_reference_batch_size": 2,
        "prompt_length": prompt_length,
        "prefill_chunk_size": chunk_size,
        "decode_cap": DECODE_CAP,
        "forced_teacher_tokens": teacher.tolist(),
        "teacher_forced_contains_eos": teacher[-1].item() == EOS_ID,
        "max_abs_logit_delta": teacher_abs if all_finite else None,
        "max_relative_logit_delta": teacher_rel if all_finite else None,
        "max_abs_teacher_logprob_delta": teacher_lp_abs if all_finite else None,
        "max_relative_teacher_logprob_delta": teacher_lp_rel if all_finite else None,
        "teacher_distribution_kl_reference_to_cached_max": max(teacher_kls) if all_finite and teacher_kls else None,
        "teacher_distribution_kl_reference_to_cached_mean": (sum(teacher_kls) / len(teacher_kls)) if all_finite and teacher_kls else None,
        "teacher_distribution_tv_max": max(teacher_tvs) if all_finite and teacher_tvs else None,
        "teacher_distribution_tv_mean": (sum(teacher_tvs) / len(teacher_tvs)) if all_finite and teacher_tvs else None,
        "teacher_distribution_argmax_changed_steps": teacher_argmax_changes if all_finite else None,
        "teacher_distribution_compared_steps": len(teacher_kls),
        "max_abs_sampled_logprob_delta": sample_lp_abs if all_finite else None,
        "max_relative_sampled_logprob_delta": sample_lp_rel if all_finite else None,
        "teacher_forced_selected_logprob_comparisons": teacher_rows,
        "all_compared_values_finite": all_finite,
        "cache_geometry_after_prefill": geometry,
        "cache_bytes_after_prefill": cache_bytes,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "parameter_bytes": parameter_bytes,
        "buffer_bytes": buffer_bytes,
        "estimated_tensor_storage_bytes": estimated_tensor_bytes,
        "estimate_limit_bytes": MAX_ESTIMATED_TENSOR_BYTES,
        "sampled_members": eos_rows,
    }


class _FixedControlConfig:
    vocab_size = 8
    hidden_size = 4
    num_heads = 1
    num_kv_heads = 1
    head_dim = 4
    num_layers = 0
    max_seq_len = 16
    window_size = 4
    tie_word_embeddings = False
    attn_impl = "sdpa"
    qk_norm = False
    bf16_hygiene = False
    attention_output_gate = False
    rope_base = 10_000.0
    rope_percent = 1.0
    rope_every = 1
    attention_every = 1

    @property
    def num_full_attn_layers(self):
        return 0

    @property
    def num_swa_layers(self):
        return 0

    def to_dict(self):
        return {"vocab_size": self.vocab_size, "hidden_size": self.hidden_size,
                "num_heads": self.num_heads, "num_kv_heads": self.num_kv_heads,
                "head_dim": self.head_dim, "num_layers": self.num_layers,
                "max_seq_len": self.max_seq_len, "window_size": self.window_size,
                "tie_word_embeddings": self.tie_word_embeddings,
                "attn_impl": self.attn_impl, "qk_norm": self.qk_norm,
                "bf16_hygiene": self.bf16_hygiene,
                "attention_output_gate": self.attention_output_gate,
                "rope_base": self.rope_base, "rope_percent": self.rope_percent,
                "rope_every": self.rope_every, "attention_every": self.attention_every}


class _FixedLogitAdapter(torch.nn.Module):
    """Tiny controllable adapter for sampler EOS mechanics, not YuFormer parity."""
    def __init__(self):
        super().__init__()
        self.config = _FixedControlConfig()
        self.embed_tokens = torch.nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.layers = torch.nn.ModuleList()
        self.final_norm = torch.nn.Identity()
        self.lm_head = torch.nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        with torch.no_grad():
            self.embed_tokens.weight.fill_(1.0)
            self.lm_head.weight.zero_()
            self.lm_head.weight[CONTROL_EOS_ID, :].fill_(100.0)

    def forward(self, input_ids):
        hidden = self.embed_tokens(input_ids)
        return torch.nn.functional.linear(hidden, self.lm_head.weight).float()


def _early_eos_control_case() -> dict:
    model = _FixedLogitAdapter().cpu().eval()
    prompt = torch.tensor([1, 2, 3], dtype=torch.int64)
    group_size = 2
    eos_id = CONTROL_EOS_ID
    with torch.inference_mode():
        reference_logits = model(prompt.unsqueeze(0).expand(group_size, -1))[:, -1, :]
        reference_logprobs = torch.log_softmax(reference_logits, dim=-1)
        binding = WorkerBinding("fixed-eos-control", "synthetic-fixed-eos", 0)
        head = PolicyHead(
            run_id="synthetic-eos-control",
            trainer_incarnation="fixed-logit-adapter",
            journal_epoch=0,
            policy_revision=0,
            actor_weight_sha256="e" * 64,
            model_config_sha256=model_config_sha256(model),
        )
        sampler = TensorCachedSampler(
            model,
            binding=binding,
            limits=SamplerLimits(
                max_group_size=group_size,
                max_prompt_tokens=3,
                max_new_tokens=DECODE_CAP,
                max_group_action_tokens=group_size * DECODE_CAP,
                max_estimated_kv_bytes=1024 * 1024,
                max_output_buffer_bytes=64 * 1024,
            ),
        )
        sampler.activate_after_install(
            head, worker_binding=WorkerBinding(binding.worker_id, binding.worker_incarnation,
                                               binding.sync_epoch + 1),
            observed_weight_sha256=head.actor_weight_sha256)
        group = sampler.generate_group(
            task_id="fixed-eos-control",
            prompt_id="known-control-prompt",
            sampling_seed=20261217,
            prompt_ids=prompt,
            group_size=group_size,
            max_new_tokens=DECODE_CAP,
            eos_token_id=eos_id,
            expected_head_sha256=head.digest,
            prefill_chunk_size=1,
        )
    member_records = []
    passed = len(group.members) == group_size
    for index, member in enumerate(group.members):
        expected_lp = float(reference_logprobs[index, eos_id].item())
        row_passed = (
            member.response_ids == (eos_id,)
            and member.behavior_logprobs == (expected_lp,)
            and member.action_mask == (True,)
            and member.terminated is True
            and member.truncated is False
        )
        passed = passed and row_passed
        member_records.append({
            "member_index": member.member_index,
            "response_ids": list(member.response_ids),
            "behavior_logprobs": list(member.behavior_logprobs),
            "reference_eos_logprob": expected_lp,
            "action_mask": list(member.action_mask),
            "terminated": member.terminated,
            "truncated": member.truncated,
            "early_eos_at_step_one": member.response_ids == (eos_id,) and member.terminated,
            "row_assertions_passed": row_passed,
        })
    early_count = sum(row["early_eos_at_step_one"] for row in member_records)
    return {
        "model_kind": "fixed_logit_torch_module_adapter_not_yuformer",
        "separate_from_full_yuformer_matrix": True,
        "seed": 20261217,
        "group_size": group_size,
        "decode_cap": DECODE_CAP,
        "eos_token_id": eos_id,
        "required_early_eos_members": 1,
        "observed_early_eos_members": early_count,
        "passed": passed and early_count >= 1,
        "members": member_records,
    }


def main() -> int:
    torch.set_num_threads(1)
    cases = []
    case_index = 0
    profile_records = []
    for profile_index, (profile_name, flags) in enumerate(PROFILE_SPECS):
        config = _config(flags)
        parameter_ceiling = _expected_parameter_ceiling(config)
        if parameter_ceiling > MAX_PARAMETERS:
            raise MemoryError("tiny profile parameter ceiling exceeds 10 million")
        model_seed = MODEL_SEED + profile_index * 100
        for dtype_name, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
            _seed_cpu_global(model_seed)
            model = create_model(config).to(device="cpu", dtype=dtype)
            model.eval()
            parameter_count, parameter_bytes, buffer_bytes = _parameter_and_buffer_bytes(model)
            if parameter_count > MAX_PARAMETERS:
                raise MemoryError("actual tiny profile exceeds 10 million parameters")
            profile_records.append({
                "profile": profile_name,
                "dtype": dtype_name,
                "model_seed": model_seed,
                "qk_norm": config.qk_norm,
                "attention_output_gate": config.attention_output_gate,
                "bf16_hygiene": config.bf16_hygiene,
                "tie_word_embeddings": config.tie_word_embeddings,
                "parameter_count": parameter_count,
                "parameter_bytes": parameter_bytes,
                "buffer_bytes": buffer_bytes,
                "layers": [{
                    "index": i,
                    "global_attention": config.is_full_attn(i),
                    "swa_attention": config.is_swa(i),
                    "rope_enabled": config.use_rope(i),
                    "rope_base": config.rope_base,
                    "rope_percent": config.rope_percent,
                    "rope_every": config.rope_every,
                    "attention_every": config.attention_every,
                    "qk_norm_enabled": config.qk_norm,
                    "bf16_hygiene_enabled": config.bf16_hygiene,
                    "gate_enabled": config.use_gate(i),
                } for i in range(config.num_layers)],
            })
            for prompt_length in PROMPT_LENGTHS:
                for chunk_size in CHUNK_SIZES:
                    if prompt_length + DECODE_CAP > config.max_seq_len:
                        raise AssertionError("case exceeds model context")
                    case_index += 1
                    cases.append(_case(model, dtype_name, prompt_length, chunk_size,
                                       case_index, parameter_bytes, buffer_bytes,
                                       profile_name, model_seed))
            del model

    eos_control = _early_eos_control_case()
    result = {
        "schema": SCHEMA,
        "status": "CPU_NUMERICAL_DIAGNOSTIC_ONLY_NOT_QUALIFICATION",
        "case_count": len(cases),
        "expected_case_count": 24,
        "profiles": profile_records,
        "model_geometry": {
            "device": "cpu",
            "vocab_size": VOCAB,
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "num_kv_heads": config.num_kv_heads,
            "window_size": config.window_size,
            "attention_every": config.attention_every,
            "rope_base": config.rope_base,
            "rope_percent": config.rope_percent,
            "attention_backend": "sdpa",
            "qk_norm": config.qk_norm,
            "attention_output_gate": config.attention_output_gate,
            "tie_word_embeddings": config.tie_word_embeddings,
            "bf16_hygiene": config.bf16_hygiene,
        },
        "seed_set": {"model": MODEL_SEED, "prompt": PROMPT_SEED,
                     "teacher_tokens": TEACHER_SEED, "sampler_base": SAMPLE_SEED},
        "comparison_definition": "same model/dtype/weights: cached prefill logits and selected token logprobs vs full-prefix forward; actual TensorCachedSampler behavior logprobs vs per-step full-prefix selected logprobs",
        "no_tolerance_or_pass_threshold_assumed": True,
        "early_eos_control_case": eos_control,
        "cases": cases,
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return 0 if (len(cases) == 24 and all(c["all_compared_values_finite"] for c in cases)
                 and eos_control["passed"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())

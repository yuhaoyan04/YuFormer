"""Bounded CPU diagnostic for YuFormer's production RoPE functions.

PREPARED ONLY: this file has not been imported or executed. Run only after the
separately authorized source-pin closure is verified and the runner applies
the CPU resource limits in README.md.
"""
from __future__ import annotations

import json
import random

import torch


HEAD_DIM = 64
ROPE_PERCENT = 0.334
BASE = 5_000_000.0
STAGES = (4096, 16384, 65536)
POSITIONS = (0, 1, 127, 128, 4095, 4096, 16383, 16384, 65535)


def reference_table(max_seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent Float64 mathematical reference for the source formula."""
    rot_dim = max(min(int(HEAD_DIM * ROPE_PERCENT) // 2 * 2, HEAD_DIM), 2)
    inv_freq = torch.pow(
        torch.tensor(BASE, dtype=torch.float64),
        -torch.arange(0, rot_dim, 2, dtype=torch.float64) / rot_dim,
    )
    phase = torch.arange(max_seq_len, dtype=torch.float64)[:, None] * inv_freq[None, :]
    return phase.cos(), phase.sin()


def apply_reference(x: torch.Tensor, cos_row: torch.Tensor, sin_row: torch.Tensor) -> torch.Tensor:
    """Complex128 reference, preserving production's split-half output layout."""
    assert x.ndim == 4 and x.shape[-1] == HEAD_DIM
    assert cos_row.ndim == 2 and sin_row.shape == cos_row.shape
    assert cos_row.shape[0] == x.shape[-2]
    pairs = cos_row.shape[-1]
    assert 2 * pairs <= x.shape[-1]
    xd = x.to(torch.float64)
    first, second, passthrough = xd[..., :pairs], xd[..., pairs : 2 * pairs], xd[..., 2 * pairs :]
    z = torch.complex(first, second)
    phase = torch.complex(cos_row[None, None, :, :], sin_row[None, None, :, :])
    rotated = z * phase
    return torch.cat((rotated.real, rotated.imag, passthrough), dim=-1)


def reference_self_checks() -> dict[str, bool]:
    """Small synthetic shape, identity, quarter-turn, and norm checks."""
    x = torch.arange(2 * 3 * HEAD_DIM, dtype=torch.float64).reshape(1, 2, 3, HEAD_DIM)
    zero_cos = torch.ones((3, 10), dtype=torch.float64)
    zero_sin = torch.zeros((3, 10), dtype=torch.float64)
    y = apply_reference(x, zero_cos, zero_sin)
    shape_ok = y.shape == x.shape
    zero_phase_ok = torch.equal(y, x)
    assert shape_ok
    assert zero_phase_ok

    c = torch.zeros((3, 10), dtype=torch.float64)
    s = torch.ones((3, 10), dtype=torch.float64)
    rotated = apply_reference(x, c, s)
    quarter_turn_ok = torch.equal(rotated[..., :10], -x[..., 10:20]) and torch.equal(
        rotated[..., 10:20], x[..., :10]
    ) and torch.equal(rotated[..., 20:], x[..., 20:])
    assert quarter_turn_ok
    before = torch.stack((x[..., :10], x[..., 10:20]), dim=-1).norm(dim=-1)
    after = torch.stack((rotated[..., :10], rotated[..., 10:20]), dim=-1).norm(dim=-1)
    pair_norm_ok = torch.allclose(before, after, rtol=1e-12, atol=1e-12)
    assert pair_norm_ok
    return {
        "shape": shape_ok,
        "zero_phase_identity": zero_phase_ok,
        "quarter_turn_split_half": quarter_turn_ok,
        "pair_norm_invariance": pair_norm_ok,
    }


def main() -> None:
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA must remain uninitialized for this CPU-only probe")
    torch.set_num_threads(1)
    random.seed(20261212)
    torch.manual_seed(20261212)

    # The authorized runner must put the pinned research package source root
    # on PYTHONPATH. Import the production implementation directly; no adapter
    # or model instance is constructed (avoids huge parameter allocations).
    from yuformer_model.attention import apply_rope, precompute_rope_freqs

    self_checks = reference_self_checks()

    results = {
        "status": "CPU_DIAGNOSTIC_MEASUREMENTS_ONLY",
        "cuda_execution_requested": False,
        "source_config_values": {
            "head_dim": HEAD_DIM,
            "rope_percent": ROPE_PERCENT,
            "rotary_dim": 20,
            "pairs": 10,
            "unrotated_dims": 44,
            "base": BASE,
            "stage_capacities": list(STAGES),
            "selected_position_ids": list(POSITIONS),
        },
        "declared_synthetic_check_count": 4,
        "reference_self_checks": self_checks,
        "stages": [],
    }
    for capacity in STAGES:
        cos, sin = precompute_rope_freqs(HEAD_DIM, capacity, BASE, ROPE_PERCENT)
        ref_cos, ref_sin = reference_table(capacity)
        selected = [p for p in POSITIONS if p < capacity]
        idx = torch.tensor([selected], dtype=torch.long)
        records = {
            "capacity": capacity,
            "selected_positions": selected,
            "cpu_measurements": {
            "table_shape": list(cos.shape),
            "table_dtype": str(cos.dtype),
            "sin_shape": list(sin.shape),
            "sin_dtype": str(sin.dtype),
            "cos_finite": bool(torch.isfinite(cos).all()),
            "sin_finite": bool(torch.isfinite(sin).all()),
            "max_abs_table_error_vs_float64": {
                "cos": float((cos[selected].double() - ref_cos[selected]).abs().max()),
                "sin": float((sin[selected].double() - ref_sin[selected]).abs().max()),
            },
            "dtypes": {},
            },
        }
        for dtype in (torch.float32, torch.bfloat16):
            # Small tensors only: [batch=1, heads=2, selected positions, dim=64].
            q = torch.randn((1, 2, len(selected), HEAD_DIM), dtype=dtype)
            k = torch.randn((1, 1, len(selected), HEAD_DIM), dtype=dtype)
            c, s = cos, sin
            actual_q = apply_rope(q, c, s, idx)
            actual_k = apply_rope(k, c, s, idx)
            # Check the implementation's implicit contiguous-position path
            # against explicit position IDs for the first 129 positions.
            contiguous_len = min(capacity, 129)
            contiguous_x = torch.randn((1, 1, contiguous_len, HEAD_DIM), dtype=dtype)
            explicit_ids = torch.arange(contiguous_len, dtype=torch.long)[None, :]
            implicit_out = apply_rope(contiguous_x, c, s)
            explicit_out = apply_rope(contiguous_x, c, s, explicit_ids)
            refq = apply_reference(q, ref_cos[selected], ref_sin[selected])
            refk = apply_reference(k, ref_cos[selected], ref_sin[selected])
            pass_exact_q = torch.equal(actual_q[..., 20:], q[..., 20:])
            pass_exact_k = torch.equal(actual_k[..., 20:], k[..., 20:])
            pair_norm_before_q = torch.stack((q[..., :10].float(), q[..., 10:20].float()), -1).norm(dim=-1)
            pair_norm_after_q = torch.stack((actual_q[..., :10].float(), actual_q[..., 10:20].float()), -1).norm(dim=-1)
            pair_norm_before_k = torch.stack((k[..., :10].float(), k[..., 10:20].float()), -1).norm(dim=-1)
            pair_norm_after_k = torch.stack((actual_k[..., :10].float(), actual_k[..., 10:20].float()), -1).norm(dim=-1)
            records["cpu_measurements"]["dtypes"][str(dtype)] = {
                "reference_input_note": "Float64 math uses values after conversion from the generated FP32 or BF16 input; reference output remains Float64/unrounded.",
                "q_reference_max_abs": float((actual_q.double() - refq).abs().max()),
                "k_reference_max_abs": float((actual_k.double() - refk).abs().max()),
                "q_reference_max_abs_by_position": [
                    float((actual_q[0, 0, i].double() - refq[0, 0, i]).abs().max())
                    for i in range(len(selected))
                ],
                "unrotated_q_bit_exact": pass_exact_q,
                "unrotated_k_bit_exact": pass_exact_k,
                "implicit_vs_explicit_contiguous_positions_bit_exact": torch.equal(implicit_out, explicit_out),
                "q_pair_norm_max_abs_delta": float((pair_norm_after_q - pair_norm_before_q).abs().max()),
                "k_pair_norm_max_abs_delta": float((pair_norm_after_k - pair_norm_before_k).abs().max()),
                "q_finite": bool(torch.isfinite(actual_q).all()),
                "k_finite": bool(torch.isfinite(actual_k).all()),
            }
        results["stages"].append(records)
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

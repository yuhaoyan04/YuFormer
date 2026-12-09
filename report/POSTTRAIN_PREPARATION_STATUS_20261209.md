# Post-training preparation status — 2026-12-09

Generated from terminal v31 receipts at `2026-12-09T08:14:47.659988+00:00`. Status: **CURRENT_SOURCE_CPU_AND_AUXILIARY_INTEGRATION_PASS_NOT_GPU_OR_CAPABILITY**.

Receipts establish current-source CPU/control behavior and isolated review-candidate handling. They do not establish a production recipe, GPU qualification, data release, or model capability.

## Fresh current-source evidence

The core SFT/RL suite is recorded as one suite count. Standalone controls and auxiliary receipts are reported separately and are not added to it.

- **core_cpu_suite** — `PASS_CPU_TESTS`; checked `2026-12-09T06:18:20.571710+00:00`; receipt SHA-256 `8ba960e45cd8720c17c3e7a09fafd00cf61a12bd48e1c6c00aeae6f4411fb88e`.
  Passed: 418; included subtests: 3 (nested, not added); scope: Full actual current SFT/RL CPU suite after Luna changes. New data/AST standalone controls partially overlap current core; never add counts. Native twoCPU-rank harness uses actual TT loss and optimizer contracts with explicit Gloo/SUM loop, not Trainer/FSDP2/NCCL. No full-model GPU, production recipe, data promotion or capability PASS.
- **sft_native_two_rank** — `PASS_TWO_RANK_GLOO_DDP_SFT_AND_NATIVE_DCP_CPU_RESUME`; checked `2026-12-09T06:17:19.058396+00:00`; receipt SHA-256 `23fd4e292be39ddaf9c980ab2e90fc2e82a1fb7d3fa4fe826a8e0d846602bd2e`.
- **rl_native_two_rank** — `PASS_NATIVE_RL_ACTOR_TWO_RANK_CPU_ONLY`; checked `2026-12-09T06:18:08.135497+00:00`; receipt SHA-256 `d2f110fe4e3c9f31e669c8d4c5a7955fce8eb1d5658af49e22848e8beba908ac`.
- **native_online** — `PASS_NATIVE_KEY_CPU_JOURNALED_ONLINE_RESTART_NOT_GPU_RELEASE`; checked `2026-12-09T06:19:01.658837+00:00`; receipt SHA-256 `7b0daff7640e299d3a7bd5666951a3c971b0935eeb18caaf979836efc075d853`.
- **durable_online** — `PASS_MULTISTEP_CPU_JOURNALED_ONLINE_RESTART_CONTROLS_NOT_GPU_RELEASE`; checked `2026-12-09T06:19:35.963305+00:00`; receipt SHA-256 `c6fd427cce45cebdfad3836379c1842a78ac0736ac0e441230bbe6f6d04252a4`.
- **zero_infra_recovery** — `PASS_CPU_DIRECTED_ZERO_VARIANCE_RECOVERY_AND_VERIFIER_INFRA_CONTROLS_NOT_GPU_RELEASE`; checked `2026-12-09T06:19:52.412801+00:00`; receipt SHA-256 `0951d78446ebb9933408ec52d9751de054d41d6aa7466cd3823e110b0d68a593`.
- **prefill_reuse** — `MEASURED_CPU_GROUP_PREFILL_REUSE_NOT_GPU_OR_RUNTIME_RELEASE`; checked `2026-12-09T06:20:06.706327+00:00`; receipt SHA-256 `4ed1c9ac906d0bf70cc57c647ed6e7e210a341ed0baae80d123f35e49832cec4`.
- **durable_driver_21** — `PASS_DURABLE_DRIVER_CURRENT_CPU_CONTROLS`; checked `2026-12-09T06:20:16.736881+00:00`; receipt SHA-256 `08cc3d6a2e322babd78d42a6ed7fef1eed771e6c726bf5f2789a67aaaf3d9d24`.
  Passed: 21; included subtests: 0 (nested, not added); scope: None

## Isolated research data

Pinned download status: 4/4 assets, 540821282 bytes. These assets remain isolated research candidates.
ToolACE conversion: 11300 review rows, 56236297 bytes; `REVIEW_CANDIDATE_NOT_RELEASED`. Output SHA-256: `1f986ba98de449448e9a1596161a324543f24c6f76ec89dad362dcd4780c75b9`.
Conversion review reasons include 4300 unparsed assistant call encodings, 58 ambiguous/missing tool pairings, and 11300 synthetic observations without independent verification.
Bounded ToolACE audit: 1000 records / 8339756 bytes; coverage `{'canonical_messages_shape_valid': 942, 'complete_tool_cycle_records': 624, 'multi_call_tool_records': 467, 'records_with_tool_calls': 791, 'tool_calls': 1438, 'tool_results': 1367}`; message-shape issues `{'tool_call_id_missing': 58}`, tool-schema issues `{'result_unknown_or_duplicate_call_id': 58, 'unanswered_calls_at_end': 132}`. Instruction markers are weak lexical indicators only: `{'format': 28, 'length': 9, 'lexical': 12, 'ordering': 185}`. Prefix digest only, content emitted: `False`.
The conversion and sample review do not establish tool-call execution correctness, answer truth, deduplication, contamination clearance, or training eligibility.

## EOS compatibility and historical pack evidence

EOS receipt `PASS_EOS_GUARD_COMPATIBILITY_NARROW_NOT_REENCODING` is narrowly scoped: Only the pinned current tokenizer's required special-token IDs, atomic encodings, uniqueness and EOS=0 are checked under the current packing module. The historical pilot receipts remain bound to their old packing.py SHA; no old pack bytes, databases, or arrays are rescanned or re-encoded.
Historical full-pack origin record remains `2026-12-07T01:40:06.181591+00:00` with 6/6 original stages. Whole-record pilot record remains `2026-12-06T23:55:34.421987+00:00`. These source dates and hashes are retained as historical evidence; current receipts do not rewrite that scope.
v28–v30 integration failures remain recorded separately: v28 `FAIL_CURRENT_INTEGRATION_PRESERVE_ACTUAL_STAGE_LOGS_NO_RELEASE` (ACTUAL_RUST_EOS_COMPATIBILITY), v29 `FAIL_CURRENT_INTEGRATION_PRESERVE_ACTUAL_STAGE_LOGS_NO_RELEASE` (FULL_CURRENT_SFT_RL_CPU_SUITE), v30 `FAIL_CURRENT_INTEGRATION_PRESERVE_ACTUAL_STAGE_LOGS_NO_RELEASE` (FULL_CURRENT_SFT_RL_CPU_SUITE).

## Receipt files

Metrics snapshot: `report/metrics/posttrain_parallel_integration_20261209_v31.json`.
Controller receipt: `data/posttrain/qualifications/parallel-posttrain-20261209-v31/controller_status.json` (SHA-256 `9bbdcd1bb7b97d562a5451647d2b0f5ff3d06e4cfa93853dc487a1f6c728fe60`).

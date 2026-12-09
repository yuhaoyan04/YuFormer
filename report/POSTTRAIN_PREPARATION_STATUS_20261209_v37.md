# Post-training preparation status — posttrain_research_20261209_v37

Generated from `posttrain_research_20261209_v37` at `2026-12-09T10:53:30.580440+00:00`.
Status: **PASS_CURRENT_CPU_AND_RESEARCH_REVIEW_WITH_QUARANTINE_NOT_TRAINING_RELEASE**.

This schema-3 bundle verifies one fresh current-source CPU controller attempt, current native receipts, reused narrowly scoped RL/EOS evidence, and isolated research review/quarantine. It does not issue a training release, production recipe, GPU qualification, or capability claim.

## Current CPU and native evidence

Core suite: `PASS_CPU_TESTS`, return code 0, 451 passed and 7 nested subtests.
Core receipt `data/posttrain/qualifications/posttrain-cpu-tests-20261209-v37.json` SHA-256 `33f8460d064056cb5cee29452f6af00c7e3e289fe65281c9513d22bba9d00739`; checked `2026-12-09T10:50:28.394257+00:00`.
- Native SFT: `PASS_TWO_RANK_GLOO_DDP_SFT_AND_NATIVE_DCP_CPU_RESUME`; original checked `2026-12-09T10:49:23.325200+00:00`, collected `2026-12-09T10:50:28.776630+00:00`; raw artifact SHA-256 `54e1f8d6a6f0c1a0d072e5861cdbcec73f52fa3e7e67ec5f4edf152573651fab`; current core SHA-256 `33f8460d064056cb5cee29452f6af00c7e3e289fe65281c9513d22bba9d00739`.
- Native RL: `PASS_NATIVE_RL_ACTOR_TWO_RANK_CPU_ONLY`; original checked `2026-12-09T10:50:15.770750+00:00`, collected `2026-12-09T10:50:28.871465+00:00`; raw artifact SHA-256 `3c188cc4916c5cbf584adf54e1a496f1865357972b415c524d4602579a3da6a9`; current core SHA-256 `33f8460d064056cb5cee29452f6af00c7e3e289fe65281c9513d22bba9d00739`.

## Fresh stage evidence

- `SMALL_CURRENT_DATA_AST_CONTROLS` — actual child exit 0; log SHA-256 `0150906ee4c470c1d2d72c8e27ea03bd403ae9a8576f516305d93977903e11b3`.
- `FULL_CURRENT_SFT_RL_CPU_SUITE` — actual child exit 0; log SHA-256 `f61fbc68c45d9ddab92f983e250a5c4054d64079776dd6a783e7f90a8c340caf`.
- `FRESH_DURABLE_DRIVER_CONTROLS` — actual child exit 0; log SHA-256 `bf79be69be63e7037ce5d82d62fc48f9c39a6fd6a04163e272893b55dd3ca04a`.
- `TOOLACE_V2_EXISTING_REVIEW_RECHECK` — actual child exit 0; log SHA-256 `c736d354ea85c38e5f2ce58f8fc4534ee4d9ff0854f62fd426a49e416c0e4993`.
- `ULTRAIF_V2_STREAMED_REVIEW` — actual child exit 0; log SHA-256 `cd4384313fd1a1d5d5503be81e5b420bce15b4af5fb7e6c4379630eb52b1ee9f`.
- `TOOLACE_V2_BOUNDED_SHAPE` — actual child exit 0; log SHA-256 `ba59de1b87c82233aed1772f80a2e2f90c7393722250c82ca24f30d1915e6e46`.
- `ULTRAIF_V2_BOUNDED_SHAPE` — actual child exit 0; log SHA-256 `75c45a9edf896315be22cdd5feb52e36846145422ee3fe135e054fcc4e58eec4`.

## Reused RL and EOS evidence

The four RL auxiliaries retain their original timestamps and source pins. This attempt recheck validates those pins and the fresh 21-test driver receipt; EOS evidence keeps its original narrow scope.

- `native-online-20261209-v1.json` — `PASS_NATIVE_KEY_CPU_JOURNALED_ONLINE_RESTART_NOT_GPU_RELEASE`; original checked `2026-12-09T06:19:01.658837+00:00`; SHA-256 `7b0daff7640e299d3a7bd5666951a3c971b0935eeb18caaf979836efc075d853`.
- `durable-online-20261209-v1.json` — `PASS_MULTISTEP_CPU_JOURNALED_ONLINE_RESTART_CONTROLS_NOT_GPU_RELEASE`; original checked `2026-12-09T06:19:35.963305+00:00`; SHA-256 `c6fd427cce45cebdfad3836379c1842a78ac0736ac0e441230bbe6f6d04252a4`.
- `zero-infra-recovery-20261209-v1.json` — `PASS_CPU_DIRECTED_ZERO_VARIANCE_RECOVERY_AND_VERIFIER_INFRA_CONTROLS_NOT_GPU_RELEASE`; original checked `2026-12-09T06:19:52.412801+00:00`; SHA-256 `0951d78446ebb9933408ec52d9751de054d41d6aa7466cd3823e110b0d68a593`.
- `prefill-reuse-20261209-v1.json` — `MEASURED_CPU_GROUP_PREFILL_REUSE_NOT_GPU_OR_RUNTIME_RELEASE`; original checked `2026-12-09T06:20:06.706327+00:00`; SHA-256 `4ed1c9ac906d0bf70cc57c647ed6e7e210a341ed0baae80d123f35e49832cec4`.
- Fresh durable driver: `PASS_DURABLE_DRIVER_CURRENT_CPU_CONTROLS`, 21 actual tests, receipt SHA-256 `c637e199bbea029a8bebbc8d956577153257e3c1c10a71766e5e31981cb13a36`.

## Isolated research review and quarantine

- ToolACE v2: 11300 inherited rows; 58782683 bytes; SHA-256 `47780eb8dd89f7c0c99d893164c0f701323cad4060f554fce8e357666468ef26`. This attempt freshly rehashed the existing converted bytes and rechecked narrow dependencies; conversion was not rerun.
- UltraIF v2: 181147 source rows = 181138 review rows + 9 quarantined rows. Review and quarantine remain isolated candidates; their recorded digests are bound to the v2 receipt and current sizes are checked.
- ToolACE call-prefix census: 11242 rows have call-prefix shape; 606 completed cycles and 8462 rows with pending final calls. This is a shallow structural profile only. No timestamp was added; its internal exit-code field is not external execution proof. Recorded RSS high-water measures differ, so it makes no node-safety claim.

UltraIF history-target masking remains unresolved. Quarantined rows are not included in review output or bounded review sampling. Neither dataset is a training release; the census is structural evidence only and contributes no model qualification count.

## Preserved history

v31 report and metrics remain unchanged. Existing pack-origin evidence remains historical only.

## Prior failed attempts

- `data/posttrain/qualifications/parallel-data-next-20261209-v32/controller_status.json` — `FAIL_CURRENT_DATA_ITERATION_PRESERVE_ACTUAL_LOGS_NO_RELEASE`, updated `2026-12-09T08:55:35.287920+00:00`, SHA-256 `7018134d5e43bc7cd1c3a047216509a255ae3ed6d0efc22c409bea53ea370201`.
- `data/posttrain/qualifications/parallel-data-next-20261209-v33/controller_status.json` — `FAIL_CURRENT_DATA_ITERATION_PRESERVE_ACTUAL_LOGS_NO_RELEASE`, updated `2026-12-09T09:13:05.642166+00:00`, SHA-256 `dd3df34d8d6981735734e3b393450016d587b244af6815223e05c11b4104c6c8`.
- `data/posttrain/qualifications/parallel-data-recovery-20261209-v34/controller_status.json` — `FAIL_RECOVERY_PRESERVE_ACTUAL_STAGES_AND_ORIGINAL_CORE`, updated `2026-12-09T09:37:17.910387+00:00`, SHA-256 `37322bc98eedbb69c8f02d4d6482afd00c51cd65469ec97a09fab957d8552c7e`.
- `data/posttrain/qualifications/parallel-data-qualified-20261209-v35/controller_status.json` — `FAIL_CURRENT_DATA_ITERATION_PRESERVE_ACTUAL_LOGS_NO_RELEASE`, updated `2026-12-09T10:27:19.258040+00:00`, SHA-256 `d98b9c995bb163cfcdfe3f4aceb8f105654c1b14cc3d1fe93397e0498a9d8956`.
- `data/posttrain/qualifications/parallel-data-qualified-20261209-v36/controller_status.json` — `FAIL_CURRENT_DATA_ITERATION_PRESERVE_ACTUAL_LOGS_NO_RELEASE`, updated `2026-12-09T10:32:33.314558+00:00`, SHA-256 `52a03afb7aada4ac55089b0ac761d324dd8ba9b1e024c6e003e94a664c8fb7a7`.

Manifest `tools/configs/posttrain_iteration_20261209_v37.json` SHA-256 `42b2cad5e1afb7cec27ad97eb3151008217e62e03edede526a651aa1e2595e7a`.
Controller `data/posttrain/qualifications/parallel-data-qualified-20261209-v37/controller_status.json` SHA-256 `9fa313cd1935280289a13b7593a4b498d3365c195d771533cc55fd509f7f4adf`.

# GPU RL 后续资格方案（设计，未执行）

此方案不能启动正式GPU后训练。八卡先完成PT→16K→64K及能力/资源交接；正式RL另需合格SFT checkpoint、数据与verifier release。短输入canary不等于任意修改最终context配置，必须绑定真实父模型配置和来源。

以下由独立设计V2派生；源文SHA `0adf9c3a49b93ca5457d8b46ae4492780c2fb7c894de8c44e99829a23c04bd20`。容量表仅公式核对，不是显存或吞吐测量。4+4是首先验正确性的提案，生产拆分与colocation由后续GPU测量决定。

# 1.5166B YuFormer: 8×H800 RL handoff and qualification design

**State: design only; no GPU, environment, model, checkpoint, tokenizer, dataset, database, test, import, or compile work was performed.** This document is not a GPU qualification, launch authorization, throughput result, or capability result. Current policy is to wait until the complete PT → 16K → 64K capability and resource handoff is accepted. It does not propose modifying the active pretrain environment.

## 1. Decision and first profile

The first post-handoff profile to qualify should be **four actor GPUs and four dedicated rollout GPUs**, if the handoff confirms eight devices with suitable topology. Use strict policy lag zero, synchronous generation/update boundaries, one complete K=1 DCP checkpoint per optimizer update, and no partial-trajectory version spans. The actor is DP/FSDP2 only; the current trainer rejects TP, CP, PP, and expert-parallel degrees other than one. Each rollout worker owns one GPU and one independent YuFormer sampler instance. Start with one prompt group per rollout worker and a bounded response-token budget; increase only after memory, quality, and queue accounting pass.

This is a proposed qualification order, not a claim that four-worker pool mode is currently implemented or supported. The current CPU sampler and shadow-worker candidate are bounded single-worker CPU paths. Their state-byte caps are not production limits to raise. A GPU-owned pool needs a new, typed recipe and source identity, an actual process/device lease, and an actual FSDP2-DCP-to-sampler installer before it is admissible.

Why use 4+4 as the first qualification profile:

- It separates actor optimizer/activation residency from rollout KV and decoder work, simplifying per-device memory accounting and fault isolation.
- The worker count and ownership map are explicit. Every worker can be fenced by `(worker_id, worker_incarnation, sync_epoch, policy_head_sha256)` and must ACK the actual installed tensor digest before the journal activates that head.
- A worker that may have partially loaded weights is discarded and restarted from the last complete DCP generation. It is never returned to service with an uncertain model.
- It is a conservative way to establish a real sampler load path before measuring colocation. It is not asserted to maximize throughput.
- Under the strict synchronous K=1 cycle, actor and sampler phases do not overlap. Four actor devices sit idle during generation and four rollout devices sit idle during training; this split is a correctness and isolation baseline, not an assumed efficient production allocation. The eventual split should follow measured actor/rollout utilization, HBM headroom, transfer cost, and end-to-end throughput.

**Eight-card time-sharing** is an alternative to measure, not the assumed default. At a durable boundary, an outer controller could release actor GPU ownership, let rollout engines sleep or unload model/KV state, grant those devices to the sampler pool, then reclaim the devices and restore the actor before the next update. Keeping a worker process alive with weights unloaded may avoid process teardown, but its CUDA contexts, cache release, and device ownership still need measurement. Reconstructing the actor from DCP is another option, with extra load cost and RNG/cursor restore checks. It requires the same exact actor/sampler parity and ACK gates. No current measured evidence says either 8-card mode is faster than 4+4.

A 2+6 or colocated profile should be considered only after the 4+4 correctness baseline and per-GPU headroom are measured. Colocation introduces simultaneous activation, optimizer, model, KV, temporary-weight, and CUDA allocator peaks on the same device. Do not choose a split using nominal weight/KV arithmetic alone.

## 2. Model identity and compatibility gates

The pinned pretrain YAML describes `hidden_size=2560`, `intermediate_size=6912`, 18 layers, 40 query heads, 10 KV heads, `head_dim=64`, QK norm, an attention output gate, `rope_percent=0.334`, tied word embeddings, `attention_every=6`, `window_size=128`, and vocabulary 65,536. The parent-provided unique parameter count is 1,516,600,064. With 18 layers and one global-attention layer per six-layer interval, the nominal stack is 15 sliding-window layers and 3 global-attention layers; verify this against the exact model source and checkpoint before launch.

The current YAML has `max_seq_len=4096`. 16K and 64K are future, separately versioned context configurations and capability stages. They must not be enabled by an untracked command-line override: the full recipe identity, RoPE semantics, cache implementation, and checkpoint compatibility must include the selected context version. Partial rotary encoding does **not** shrink cached keys to `rope_percent × head_dim`; KV accounting uses the full 64 dimensions per head.

Before any optimizer step, establish an exact compatibility chain:

1. Bind the parent checkpoint file/shard manifest, model-config file, model implementation closure, tokenizer asset manifest, selected template, source-attestation, objective, optimizer/scheduler, and run-origin. Distinguish this stable run identity from operational output paths and worker incarnations.
2. Construct the actual training actor from the approved configuration and verify parameter count, tied embedding/output-weight storage alias, layer types/attention cadence, Q/K/V ordering and dimensions, QK norm, output gate, RoPE frequency/partial-rotation logic, normalization, and vocabulary.
3. Load the same exact DCP generation into the rollout worker using a tested full-model or shard-aware path. Verify the generation marker and manifest, actual post-load canonical `core.*` tensor digest, model/config/tokenizer identity, and worker incarnation. An ACK that merely echoes the requested SHA is not evidence.
4. Compare full-prefix next-token logits and selected-token log probabilities against the native actor over padded and unpadded inputs, multiple positions, window boundaries, EOS, and long-context cases. Compare the cached path against a manual full-prefix path. The rollout must use the declared behavior distribution (temperature 1 and no unrecorded top-p/top-k transform for the current parity contract).
5. Keep host-inserted template separators and tool observations outside the action mask. Generated stop tokens and generated EOS are actions with behavior log probabilities. Explicit truncation, environment/tool failure, verifier result, and infra failure remain distinct outcomes.

No external engine has been qualified to load this architecture. A Llama-compatible checkpoint conversion or a generic model registry is not proof that this model's tied head, QGKV layout, gated attention, sliding/global attention schedule, and RoPE behavior match. An engine route requires an isolated environment qualification, an explicit custom model implementation, exact conversion/source identities, and the same actor-vs-sampler parity tests. Do not infer private OpenAI or Anthropic production recipes from public descriptions.

The source-level cache facts are narrower than an HBM claim: `attention.py` forms the SWA mask with a causal distance test `< window_size`, while the sampler calls `CachedYuFormerPolicy.prefill()` and `forward_chunk()` and reports per-member variable lengths, termination, and truncation. The sampler accepts early EOS and keeps the EOS token inside the action mask. Its `estimate_kv_bytes()` helper explicitly assumes a nominal four-byte K/V element and warns that old cache, concatenated cache, and cloned SWA tensors may overlap; with short prefill chunks it can understate simultaneously live storage. The architecture formula above uses BF16 payload arithmetic only. Qualification must compare actual per-layer cache lengths, `attention.py` window semantics, and the sampler cache implementation; do not call the table an HBM lower bound.

## 3. Memory arithmetic (lower bounds, not device measurements)

### 3.1 Parameter and optimizer bytes

Let `P=1,516,600,064` unique parameters and GiB=`2^30` bytes. The table counts logical tensor bytes and does not account for tied-key serialization duplicates, padding, FSDP all-gather buffers, fragmentation, CUDA graphs, kernels, temporary copies, or activations.

| Component | Assumption | Global logical bytes | GiB |
|---|---:|---:|---:|
| One BF16 model | 2 bytes/parameter | 3,033,200,128 | 2.824888 |
| Two BF16 copies | actor plus sampler/shadow | 6,066,400,256 | 5.649776 |
| One FP32 model/master | 4 bytes/parameter | 6,066,400,256 | 5.649776 |
| Adam FP32 `m` + `v` | 8 bytes/parameter | 12,132,800,512 | 11.299551 |
| BF16 model + FP32 master + FP32 gradient + Adam `m`/`v` | conditional 18 bytes/parameter | 27,298,801,152 | 25.423990 |

For a hypothetical evenly sharded eight-way FSDP2 distribution, just the BF16 parameters would be about 0.353111 GiB/rank and FP32 Adam moments about 1.412444 GiB/rank. These are arithmetic divisions, **not** expected GPU peaks or a claim about the actual optimizer/master/gradient dtypes. The current trainer's real TorchTitan dtype and optimizer contract, tied-state representation, sharding layout, and temporary all-gathers must be inspected and measured in the approved isolated environment.

A 4+4 layout still needs one sampler model per rollout GPU. A full BF16 actor and one full BF16 shadow on one GPU would already be about 5.65 GiB of logical model values before KV, activations, optimizer states, staging, and runtime. A cold-replacement worker avoids requiring two full sampler copies simultaneously, at the cost of reload time. In-place loading is rejected until it proves failure-safe old-head preservation; current shadow CPU behavior is not that proof for a GPU model.

### 3.2 Nominal KV cache

For each sequence of total prompt-plus-generated length `T`, BF16 K and V, 10 KV heads, and full head dimension 64:

`KV_bytes(T) = 2 (K,V) × 10 × 64 × 2 bytes × [3T + 15 × min(T,128)]`

or `2,560 × [3T + 15 × min(T,128)]` bytes. This assumes three global layers and fifteen sliding-window layers. The sliding-window cache is nominally bounded to 128 positions per layer; global layers retain all `T` positions. It charges the whole head dimension even though RoPE applies only to part of each head.

| Prompt + output tokens `T` | One-sequence nominal KV | Batch 1 | Batch 32 | Batch 64 |
|---:|---:|---:|---:|---:|
| 4,096 | 34.6875 MiB | 0.033875 GiB | 1.083984 GiB | 2.167969 GiB |
| 8,192 | 64.6875 MiB | 0.063171 GiB | 2.021484 GiB | 4.042969 GiB |
| 16,384 | 124.6875 MiB | 0.121765 GiB | 3.896484 GiB | 7.792969 GiB |
| 32,768 | 244.6875 MiB | 0.238953 GiB | 7.646484 GiB | 15.292969 GiB |
| 65,536 | 484.6875 MiB | 0.473328 GiB | 15.146484 GiB | 30.292969 GiB |

These are formula-based logical K/V payload estimates only. They are **not a lower bound on available/required HBM and not an actual retained-cache measurement or peak**. They exclude variable-length padding, prefill chunk concatenation and temporary tensors, attention/projection activations, logits, allocator rounding/fragmentation, CUDA context, graph capture, and any weight copies. The attention source defines an inclusive causal window of `window_size` positions; the cached sampler's own reservation code uses a separate, explicitly nominal approximation and documents that small prefill chunks can understate simultaneously live SWA tensors. The exact per-layer retained-cache length and tensor overlap must be measured against the real cache implementation. Treat these numbers only as an accounting worksheet for selecting measurements, never as a memory guarantee. Long-context rows are hypothetical until versioned 16K/64K configs and parity/quality gates pass.

### 3.3 Measurement inputs before selecting batch size

Record per rank and per phase: device total/free memory; allocated and reserved HBM; peak allocated and peak reserved after synchronization; actor parameter/gradient/optimizer-state bytes by dtype; FSDP all-gather and reduce-scatter peak buffers; rollout model and KV bytes; tokenizer/model CPU RSS; DCP staging/page cache; and separate timings for prefill, decode, DCP write+marker, manifest hashing, shard loading, actual tensor digest, ACK barrier, and end-to-end update. Report allocator peaks separately from process RSS. The nominal table is not a substitute for these readings. Confirm the actual sampler's per-layer K/V lengths and peak overlapping cache tensors with instrumented shapes; its `estimate_kv_bytes` helper explicitly is not a peak bound and can understate small-chunk SWA live storage.

## 4. Minimal worker/update protocol

Use one immutable head schema shared by the trainer, journal and every worker:

`{run_origin_sha, trainer_incarnation, journal_epoch, optimizer_step, revision, actor_weight_sha, model_config_sha, tokenizer_manifest_sha, sampler_contract_sha, dcp_generation_id, dcp_manifest_sha, completion_marker_sha}`.

A task/group request also binds immutable task ID, prompt-token digest, semantic seed, group size, generation limit, source cursor, objective/reward contract, and the exact head. Delivery metadata is separate: worker ID, worker incarnation, sync epoch, lease ID/expiry, attempt ID. Distinguish semantic sample/result digest from delivery provenance so reclaiming an incomplete task under a new worker incarnation does not pretend the semantic tokens changed. Same-lease duplicate completion is idempotent; stale/expired lease completion is rejected.

### Strict K=1 update cycle

The sampler phase must precede window admission. The actor update cannot start while an incomplete or unknown-head group is still being generated. A full cycle is:

`ACTIVE(current head) → RESERVE/DISPATCH → COLLECT/VERIFY COMPLETE GROUPS → CLOSE ADMISSION + DRAIN → SELECT/PREPARE WINDOW → ACTOR UPDATE → COMPLETE DCP + JOURNAL COMMIT → INSTALL + ALL ACKS → ACTIVATE(next head) → RESERVE/DISPATCH`

1. While the current head is ACTIVE, reserve and dispatch groups bound to that exact head, task, prompt digest, semantic seed, source cursor, objective/reward contract, generation limits, and worker lease. Queue, task, output-token, and byte budgets are checked before allocation.
2. Collect complete groups, score them through the declared verifier contract, and classify each result. Apply the explicit zero-variance and bounded replacement policy before the training window is presented to TorchTitan. No replacement may replay the same immutable task/cursor. Infra/unavailable is unscorable; policy errors and length truncation follow a separate declared reward/censoring policy.
3. Close new admission for the current update, finish or explicitly cancel remaining current-head work, and select the complete scored groups for the action window. Nothing is sampled between this fence and activation of the next exact head. Do not dispatch under a guessed or not-yet-ACKed head.
4. `RLActionTrainer.should_continue_training()` collectively admits a positive-action, nonzero-target window before TorchTitan increments its outer step. If no complete positive window exists within the finite replacement budget, stop without advancing optimizer/scheduler/cursor. The production launcher still needs a qualified sampler path into this typed window API.
5. Run the actor update once. The current recipe is DP/FSDP2 only and uses a global action-token denominator; loss/grad correctness needs actual eight-device validation.
6. Save a synchronous K=1 DCP generation, including model, optimizer, scheduler, trainer step/counters, RNG state, and data/journal cursor/source state. Verify all ranks agree on actor digest and generation. Require DCP metadata, complete shard set and sizes, and a versioned manifest/marker. Current bridge computes a manifest by hashing files after save; measure that read-pass cost. A completed framework save or scheduled upload is not the commit: the complete generation, marker and journal commit must agree.
7. Install only that complete DCP generation into all four rollout workers. The installer must read the real native FSDP2 DCP shard layout or a separately specified export, preserve names/dtypes/shapes/aliases, compare the post-load tensor digest and all model/tokenizer/head fields, clear every old KV cache, then return a structured ACK bound to worker incarnation and exact manifest/head. A mismatched or partial ACK keeps admission fenced.
8. After all required ACKs, atomically activate the new journal head and resume claims at the next source cursor. If any rank, save, load, digest, or ACK fails, poison the process/pool and restore only from the last complete generation. Do not claim in-memory rollback after DCP may have partially mutated state.

The current CPU DCP manager enforces synchronous K=1 and exact marker/journal binding, but it does not have a qualified large-model FSDP2 GPU worker installer. The CPU `no_dist=True` shadow path must not be repurposed as proof that a full FSDP2 shard set can be assembled on one GPU. PyTorch's public DCP docs explain distributed shard loads and `no_dist` as single-process behavior; that API description does not qualify this model's actual checkpoint layout or memory peak. [PyTorch DCP API](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)

### Strict lag zero before asynchronous rollout

Keep all workers on the exact installed head for the first profile. Do not permit queue dispatch until every worker ACKs; do not carry partial groups or policy-old log probabilities through a version change. The current plan’s lag-zero contract is the safe baseline. Later bounded staleness is a *new algorithm and sampler-distribution qualification*: define a max lag, whole-group drop/wait policy, behavior-policy version spans, ESS/importance correction, per-group oldest/newest version, retry side effects, bounded queue, and recovery checkpoint including sampler queue state. Do not port an external framework's threshold as if it were locally safe.

## 5. 8-GPU qualification sequence and stop conditions

| Stage | Scope and pass evidence | Stop if |
|---|---|---|
| 0. Handoff | Complete PT parent checkpoint, tokenizer/template, source/config identities, paired capability protocol results, explicit eight-GPU ownership and resource limits | Handoff is incomplete, capabilities/quality regress, or the devices are not reserved |
| 1. Environment | New isolated, pinned runtime; driver/runtime/model-kernel compatibility; no changes to PT environment | Lock remains blocked, host driver mismatch, or install would touch PT environment |
| 2. Model constructor | Real approved 1.5166B config on one selected GPU; parameter/tie/attention/RoPE inspection; memory baseline | Config drift, missing model implementation, or HBM headroom cannot be measured |
| 3. Sampler parity | Full model on one GPU; cached vs full-prefix logits/logprob, EOS/window/padding and exact behavior-policy test | Any tensor/logprob mismatch, unsupported model op, stale cache or actual digest mismatch |
| 4. DCP reshard | Actual 2-rank FSDP2 tiny-to-real-scaling bridge; save actor/optimizer/scheduler/RNG/source, load into sampler target, exact weight hash; step-0 save/restart/first-update parity | `no_dist` can't read layout, tied aliases change, optimizer clock changes, or full-state staging exceeds budget |
| 5. 8-GPU canary | Four FSDP2 actor ranks + four GPU workers; one complete group per worker; strict lag zero; K=1 save/install/ACK | Any unowned worker/device, partial ACK, all-zero step advance, OOM, loss/logprob divergence, source/cursor mismatch |
| 6. Recovery | Faults before optimizer, during DCP write, after marker before journal commit, during one worker install, after ACK before activation; latest complete generation wins | A stale head accepts a lease, incomplete DCP is called complete, state mutates with no recoverable generation, or supervisor leaves an owned process running |
| 7. Measured pilot | Bound update count/context/batch; collect per-device HBM/RSS, DCP/install/tokens/sec, queue/staleness and verifier-cost distributions | Resource guard exceeds, unbounded queue, infra becomes reward, or data/verifier source is unqualified |
| 8. Capability pilot | Predeclared paired evaluation vs actual PT and SFT, task/domain strata, uncertainty and regressions; separate agentic execution/tool reliability | No verified semantic improvement, significant regressions, contaminated/unauthorized evaluation, or no reproducible source identity |

The first full-sized capacity canary should be staged: low batch and short context, then increase one axis at a time (response length, prompt length, concurrent groups, then batch). Do not allocate the nominal B=32/B=64 table just because the formula fits a device. The full constructor, eight-GPU FSDP2 runtime, and 1.5166B transfer remain open qualifications.

### Proposed initial profile fields

Use versioned fields rather than hidden defaults:

- `backend_mode = "native_yuformer_fsdp2"` (exact enum spelling to be chosen in the implementation; never alias to a generic Llama backend).
- `sampler_mode = "owned_pool_gpu_v1"`, `worker_count=4`, `worker_devices=[4 explicit UUIDs]`, `worker_incarnation` generated on every process creation.
- `actor_world_size=4`, `dp=4`, `tp=cp=pp=ep=1`; topology accepted only if all eight owned devices and worker/actor placement are explicit.
- `policy_lag=0`, `max_version_spans_per_group=1`, `checkpoint_interval=1`, `checkpoint_async=false`, `require_all_worker_acks=true`.
- `group_size=8` only after group-level reward/verifier tests; initial `prompt_groups_per_worker=1`, finite `max_groups`, `max_response_tokens`, `max_total_live_tokens`, and finite infrastructure/replacement budget.
- `context_config_sha256` for a separately approved 4K, then 16K, then 64K config; no free-form max-sequence override.
- Exact `run_origin`, `source_attestation`, `model_config_sha`, `tokenizer_manifest_sha`, `objective_sha`, `reward_contract_sha`, `DCP manifest/marker`, and worker ACK schema version.
- Typed `optimizer_dtype`, `parameter_dtype`, `gradient_dtype`, `master_weight_dtype`, `moment_dtype`, accumulation/microbatch settings, global action-token mean denominator and clip norm. Missing dtype fields reject the recipe rather than guessing.
- `gpu_uuid` ownership lease and parent resource-handoff ID; without a live explicit lease, fail before process/device allocation.

This is a proposed API shape, not an existing accepted configuration. The current builder and DCP bridge are source-bound but still state that the trusted run-origin producer/production launcher is not integrated. The current backend lock remains explicitly unresolved, uninstalled, and not GPU-qualified. No GPU, model, tokenizer or data quality claim follows from this document.

## 6. What remains OPEN

- Completion of the full PT-to-16K-to-64K capability/resource handoff and explicit GPU reservation.
- Isolated compatible Torch/TorchTitan/CUDA runtime selection. The pinned verl/SGLang options in `rl/backend.lock.json` are blocked and must not be installed into PT.
- A production run-origin/evidence producer and production trainer constructor/launcher.
- Native FSDP2 DCP shard-to-worker installer, true 1.5166B state byte/I/O/time budget, failure isolation, worker/device lease and actual-tensor ACK.
- Full actor/sampler behavior/logprob parity for QGKV, gated attention, QK norm, tied weights, partial RoPE, SWA/global cache and 16K/64K contexts.
- Actual optimizer/master/gradient/moment dtype and optimizer step-zero/full-resume parity.
- 8-GPU memory peaks, all-reduce/FSDP collectives, install time, prefill/decode throughput, latency, queue stability and multi-update recovery.
- Authorized clean prompt/reward/verifier assets, contamination control, execution sandbox, correctness/error classification, group sampling quality and paired capability results.
- Any bounded-staleness/partial-rollout mode; it is not part of the K=1 first profile.

## 7. Public references (design comparison only)

- These PyTorch references are specifically the public **2.15 documentation**. The recorded qualification interpreter's installed `torch/version.py` reads **2.14.0+cu126** (`git_version=08187d9e0fba026dc8217405802ab5381dc88d90`, source SHA recorded in `SOURCE_PINS.json`). The 2.15 docs are not that runtime's API contract and are not installed-source evidence. The actual isolated post-handoff runtime must be pinned and its installed APIs/source checked before choosing a DCP/FSDP installer.
- PyTorch FSDP2 2.15 docs describe DTensor parameters, pre-forward/backward all-gathers and post-forward/backward resharding; wrapping granularity affects communication and memory. This is public framework behavior, not this model's local runtime qualification. [PyTorch FSDP2 2.15 documentation](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)
- PyTorch DCP 2.15 docs describe distributed shard loading and `no_dist` single-process operation. That does not prove the installed 2.14 runtime or current tiny CPU worker can assemble this model's FSDP2 checkpoint within H800 memory. [PyTorch DCP 2.15 documentation](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)
- The current public verl V1 async guide describes colocated and separate async modes, partial trajectories spanning model versions, staleness telemetry and checkpointing of model plus queue/dataloader state. It is useful as a design checklist only; its recipe/version and benchmark are not locally installed or reproduced. [verl V1 async trainer, last updated 2026-12-03](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html)

No private implementation details of OpenAI or Anthropic are assumed.

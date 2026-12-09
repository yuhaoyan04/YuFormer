# GPU post-training handoff and compute plan (2026-12-09)

**Status: planning only.** No GPU was polled or used, no model was instantiated, no training data was scanned, and no environment or source was changed. This plan becomes actionable only after the complete PT/context/capability/resource handoff is independently marked complete. It does not reserve GPUs or assert that any GPU is currently available.

## Frozen sizing assumptions

Use the pinned candidate geometry supplied for planning: 1,516,600,064 parameters; 18 layers; 15 sliding-window attention (SWA) layers with window 128 and 3 global-attention layers; 40 query heads, 10 KV heads, head dimension 64; eight H800s. The existing model description also records partial RoPE (rotary dimension 20 of head dimension 64), QK normalization, a gate on attention, and tied embeddings. The calculations below treat 4K/8K/32K/64K as total per-sequence context budgets, `T = prompt tokens + maximum generated tokens`, using 4096/8192/32768/65536 tokens.

These are logical BF16 tensor-size estimates. They do not predict allocator reservation, physical HBM residency, activation peaks, throughput, or safe batch size. BF16 KV width remains 64: partial RoPE changes positional rotation, not the dimensions stored for K and V.

### BF16 weights

For one full parameter copy, assuming every counted parameter occupies two bytes and tied weights are stored once:

`1,516,600,064 params × 2 bytes = 3,033,200,128 bytes = 2.824888 GiB`.

This is a conditional BF16 weight estimate, not a measurement of the actual checkpoint or actor, reference, and sampler copies. If the node holds one independent full replica on each of its eight ranks, the aggregate weight bytes across those replicas are 22.599102 GiB. With ideal equal 8-way parameter sharding, persistent parameter shards sum to 2.824888 GiB across the node, or 0.353111 GiB/rank, before any parameter all-gather/materialization. Real FSDP2 unit peaks, padding, flat-parameter metadata, buffers, and checkpoint staging must be measured.

### KV formulas and estimates

Let `B` be sequences whose KV tensors are allocated on **one GPU/rank**, `T` the total prompt-plus-output capacity, `W=128`, and `b=2` bytes per BF16 element. The formulas include both K and V:

- Global layers: `B × T × 3 × 10 KV heads × 64 × 2 (K,V) × b` bytes = `B × T × 7,680` bytes.
- SWA retained state after a forward step: `B × 15 × min(T, W−1) × 10 × 64 × 2 (K,V) × b` bytes. For these budgets, this is `B × 4,876,800` bytes because only the last 127 prior tokens are retained per SWA layer.
- The table's total is global allocated tensor capacity plus SWA retained values. It is not a complete GPU memory forecast.

| Context capacity T | B sequences on one rank | Global KV (GiB) | SWA retained (GiB) | Sum (GiB) |
|---:|---:|---:|---:|---:|
| 4,096 | 1 | 0.029297 | 0.004542 | 0.033839 |
| 4,096 | 32 | 0.937500 | 0.145340 | 1.082840 |
| 4,096 | 64 | 1.875000 | 0.290680 | 2.165680 |
| 8,192 | 1 | 0.058594 | 0.004542 | 0.063136 |
| 8,192 | 32 | 1.875000 | 0.145340 | 2.020340 |
| 8,192 | 64 | 3.750000 | 0.290680 | 4.040680 |
| 32,768 | 1 | 0.234375 | 0.004542 | 0.238917 |
| 32,768 | 32 | 7.500000 | 0.145340 | 7.645340 |
| 32,768 | 64 | 15.000000 | 0.290680 | 15.290680 |
| 65,536 | 1 | 0.468750 | 0.004542 | 0.473292 |
| 65,536 | 32 | 15.000000 | 0.145340 | 15.145340 |
| 65,536 | 64 | 30.000000 | 0.290680 | 30.290680 |

`B` is a per-rank cache batch. A global batch of 64 evenly split over eight data-parallel ranks would mean B=8/rank, only if each rank owns one cache replica and no rollout replication/overlap changes the placement. The table's B=32/64 rows instead mean 32/64 concurrent sequences resident on a single cache-owning rank. Do not multiply or divide by eight without first writing down the actual actor/rollout topology.

The existing native cache allocates each global-layer tensor at `max_tokens` capacity and fills the prefix as tokens are processed. Thus allocated tensor capacity can exceed the number of valid KV positions during prefill or after early EOS. SWA entries are rolling tensors bounded to `W−1` retained positions, but prefill/decode temporarily also holds newly projected K/V, concatenated old-plus-current keys, and a retained clone. The default prefill chunk is 128; that transient workspace is absent from the table. Measure tensor allocated, allocator reserved, per-process/device memory, and current/peak values separately. A tensor's logical bytes are not an assertion about physical residency or allocator fragmentation.

## Conditional train-state accounting

The following state sizes are arithmetic scenarios over all 1,516,600,064 parameters, not a claim about the actual candidate's dtype or optimizer contract:

| State, if present | Bytes/parameter | Full unsharded size |
|---|---:|---:|
| BF16 parameters | 2 | 2.824888 GiB |
| BF16 gradients | 2 | 2.824888 GiB |
| FP32 gradients | 4 | 5.649776 GiB |
| FP32 master parameters | 4 | 5.649776 GiB |
| Two FP32 Adam moments | 8 | 11.299551 GiB |
| BF16 param + BF16 grad + FP32 master + two FP32 moments | 16 | 22.599102 GiB |
| BF16 param + FP32 grad + FP32 master + two FP32 moments | 18 | 25.423990 GiB |

Before budgeting, inspect the exact candidate FSDP2/optimizer/dtype configuration and runtime state dict. Do not infer FP32 master copies, gradient dtype, moment dtype, optimizer-state sharding, or gradient sharding from “BF16 model.” With ideal equal DP sharding over eight ranks, divide a fully sharded state by eight (for example the 16-byte/parameter scenario is 2.824888 GiB/rank); with DDP replication, each rank holds the full per-rank scenario. Mixed policies, optimizer-in-state-dict behavior, unsharded modules, or offload have different numbers. Record persistent shards, all-gathered parameter units, gradients, optimizer step buffers, actor/reference/sampler copies, and checkpoint staging as distinct allocations.

Activation memory is deliberately not estimated here. It depends on actual per-rank microbatch and sequence geometry, gradient accumulation, attention backend, activation checkpointing, logprob vocabulary-projection chunking/recomputation, optimizer implementation, kernel workspaces, and whether reference scoring overlaps actor state. The native actor's CPU-only projection-chunk/recompute evidence is not a GPU peak-memory qualification. A reference model for KL and a rollout engine may each add a model copy or may share/offload state; establish which before adding any copy count.

## Entry gate and ordered canary

No step below starts before `COMPLETE_PT_CONTEXT_CAPABILITY_RESOURCE_HANDOFF` is independently true, all eight H800s are explicitly released for the stated window, and a new isolated GPU environment/driver/backend lock is qualified. The current native CPU strict-lag0 path is a correctness reference and cannot be treated as GPU qualification or used to bypass that gate. Do not install into or alter the active PT environment. `rl/backend.lock.json` remains blocked/unqualified: its recorded verl v0.9.1 commit and SGLang v0.5.20 commit do not form a qualified pair; the pinned verl metadata observation says Torch 2.11/cu130 and SGLang extra 0.5.12, and the host is recorded as R535. Select a mutually compatible set in a new environment and qualify its exact wheels, CUDA runtime, driver, collectives, kernels, and compile path first.

1. **Bind the handoff identity.** Record exact complete parent checkpoint shards and DCP manifest/tree hashes, parameter count, model config, tokenizer files, special-token IDs, chat-template bytes, data/recipe/reward/evaluator identities, source commit/dirty diff, framework/backend lock, and launch configuration. Confirm tied embedding mapping and that the checkpoint is the intended C0 or SFT child of C0. Preserve a mapping for every native parameter key; successful loading or matching parameter count alone is not parity.
2. **One-GPU native parity canary.** Load the full checkpoint on one released GPU in the selected precision. Compare native full-forward and cache decode logits and per-action-token logprobs for identical token IDs across short prompts, the 127/128/129 SWA boundary, long-context positions, 4K/8K/32K/64K budgets where supported, EOS=0, padding, varied batch shapes, and prefill/decode boundaries. Include QK norm, partial RoPE, gate, GQA, global layers and tied output embedding. Freeze precision-specific tolerances before observing results. Any fallback to all-global attention, full RoPE, different gate semantics, or mismatched sampler distribution is a stop.
3. **Two-rank gradient/update/DCP/online contract.** Run a real two-GPU collective path against a single-rank reference on the same frozen microbatch. Compare global action-token denominator, loss, gradients and one optimizer update with uneven response lengths, a dummy rank, zero-action handling and accumulation. Save and restore native DCP, rank RNG, prompt cursor and optimizer state, then compare the next update. In the online path require a complete group, strict lag zero, exact installed weight SHA and policy version ACK from every worker before issuing new work; invalidate KV after a weight change. Exercise journal/checkpoint recovery before claiming this boundary.
4. **Eight-GPU memory and throughput canary.** Start at the smallest measured geometry, then increase local batch and context in stages. Record per-rank `max_memory_allocated`, `max_memory_reserved`, `mem_get_info`, process/device memory, allocator fragmentation, actual KV tensor shapes, actor/reference/sampler overlap, and checkpoint staging. Keep a predeclared safety margin below measured device capacity. Compare candidate topologies (8 colocated; 4 actor + 4 rollout; 2 actor + 6 rollout) only as measured alternatives, not fixed recommendations. Measure accepted generated tokens/s, effective action tokens/update/s, update wall time, P50/P95 rollout latency, queue/tool wait, trainer/rollout idle time, weight-transfer and all-worker ACK latency, checkpoint/restart cost, failures/discards, and total GPU-hours. Include warmup and sustained windows, and report concurrency and context distributions. Do not invent target TPS or infer it from the CPU prefill microbenchmark.
5. **Small paired learning pilot.** Only after numerical, memory, throughput and restart gates pass, run an explicitly bounded, reviewable small recipe pilot from the verified SFT checkpoint. Freeze train/dev/test identities, grader and prompt source, tokens/update, group size, sequence caps, optimizer, LR, seeds, sample/drop rules, and cost ceiling first. Compare paired rollouts at identical budgets and seed sets; include an untrained C1 control and independent evaluator. A successful infrastructure pilot is not an ability result. Use the separate C0/C1/C2 capability protocol for the eventual gain and regression assessment; no minimum effect threshold is silently invented here.

A 32K SFT training recipe does not independently qualify 64K inference or retention. The final C0 parent includes a 64K stage; record the actual C1/C2 inference configuration and maximum-context identity, then run paired 64K controls (including the 32K boundary and last valid positions). Do not silently inherit the parent’s 64K capability or lengthen a runtime cache beyond its declared maximum.

## Correctness baseline and distinct engine gaps

**Strict lag-zero baseline:** each full group is generated by one immutable policy version; store behavior logprobs from the exact generating distribution and the installed weight SHA. The trainer may update only after full-group completion and durable result binding. New tasks issue only after every sampler acknowledges the new weight SHA/version. Any policy change invalidates old KV. Keep temperature/top-p and other sampling transforms identical to the probability contract; the native actor currently documents full-softmax, temperature=1, top-p=1 as its supported baseline. Report infrastructure failure separately from zero reward. This is the first GPU correctness target, not an efficiency feature.

The following remain separate future qualifications; none follows from strict lag-zero parity:

- **Paged KV:** requires a real allocator, block-table correctness, reclaim/eviction, fragmentation accounting and load/failure tests. The native fixed-capacity cache and group-prefill copy do not provide paging or cross-request sharing.
- **Continuous batching:** requires a scheduler that safely admits/removes requests, handles EOS/unequal lengths and backpressure while preserving per-request positions, masks and version identity. Current synchronous CPU/cache behavior is not evidence for it.
- **Nonzero policy lag:** requires trajectory age and behavior-version provenance, validated importance correction/ESS and stale/drop rules, and paired capability/cost experiments. A larger queue or `max_lag` setting is not qualification.
- **Mixed-version partial rollout:** the current per-sequence single `policy_version` cannot describe a response that crosses updates. It needs segment/token-level version and behavior-logprob provenance, cache invalidation/reconstruction, masks, recovery and correction tests.
- **GPU transport, FSDP2/NCCL online recovery and long-load service:** must qualify actual actors, samplers, durable journal, shard restoration, partial ACK failure and restart on the selected engine. CPU DCP/SIGKILL results do not transfer.

## Public reference boundary

The existing [`INDUSTRIAL_ASYNC_ALIGNMENT_20261209.md`](INDUSTRIAL_ASYNC_ALIGNMENT_20261209.md) is the local 2026-12-09 snapshot for official [verl V1 async trainer documentation](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html), [OpenRLHF async training documentation](https://openrlhf.readthedocs.io/en/latest/async_training.html), and [SGLang's RL interface documentation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/sglang_for_rl.mdx). This plan reuses those existing references without new online verification and does not claim an installed or compatible backend.

The existing [`INDUSTRIAL_PLAN_20261204.md`](INDUSTRIAL_PLAN_20261204.md) distinguishes published OpenAI InstructGPT/o1 and Anthropic Constitutional AI material from private implementation details. Public papers/docs do not disclose a complete private training recipe; this plan makes no claim to reproduce a hidden OpenAI or Anthropic system. DAPO/GRPO mechanics in this repository are a local algorithm/system candidate, not a reproduction claim for a published large-scale result.

## Existing handoff sources

- [RL industrial async snapshot](INDUSTRIAL_ASYNC_ALIGNMENT_20261209.md) and [backend lock](../backend.lock.json)
- [Native actor semantics and CPU-only boundary](NATIVE_ACTOR_20261205.md)
- [Current cached decode implementation](../src/yuformer_rl/cached_policy.py)
- [C0/C1/C2 capability protocol draft](../../eval/docs/POSTTRAIN_CAPABILITY_PROTOCOL_20261209.md)

All byte totals above are estimates from the pinned dimensions and dtype assumptions, not allocator measurements. Required GPUs, exact serving/training placement, peak HBM, maximum safe microbatch, tokens/s, total duration, and learning gain remain unknown until their respective post-handoff experiments run.

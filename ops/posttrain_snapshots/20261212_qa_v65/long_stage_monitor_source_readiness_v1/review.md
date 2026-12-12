# Long-stage monitor source readiness review

## Conclusion

The existing `review_pretrain_every12h_20261118_v3.py` is not stage-ready for 16K or 64K. Its source is explicitly tied to the live 4K attempt and 4K validation stream. When the authoritative chain status, resolved sequence length, or validation stage changes, it will fail closed before completing the review. It cannot produce a valid long-stage PASS. Its current checks also do not implement the long-stage capability policy, so a passing nine-domain loss comparison must not be interpreted as 16K/64K readiness.

This is a source-only assessment. No live state, metrics, logs, checkpoints, process, GPU, data, or cadence files were read, and no code was executed. Nothing here asserts which stage is actually running or whether any current run passes.

## Concrete transition blockers

1. **The status contract is 4K-only.** In `review()`, the monitor requires `chain['status'] == 'WAITING_FOR_ACTUAL_4K_COMPLETION'` and labels other values `CONTEXT_CHAIN_REQUIRES_MANUAL_REVIEW`. The long-context operating note says the old 4K-only reviewer should demand manual analysis on context change and use stage evidence instead. Therefore this monitor is intentionally not an automatic reviewer across the transition. It will fail closed when the chain status advances or changes.

2. **Resolved config is pinned to 4K dimensions.** It requires `seq_len == 4096` and `budget_tokens // expected_iters == 4,194,304`. The latter token count is shared by the 16K/64K plans, but sequence length is not. The 16K plan has 7,152 updates and 16,384 sequence length; 64K has 4,768 updates and 65,536 sequence length. The monitor's explicit `seq == 4096` assertion rejects both otherwise-authorized stage configurations.

3. **Checkpoint scalar validation assumes the 4K cursor geometry.** It derives `batch = tokens_per_update // seq`, then requires every receipt's consumed samples and `dataloader.seq_len` to match that calculation and the fixed 4,194,304-label update count. Long-stage receipts have different sequence lengths and corresponding sample counts; this exact-dictionary equality is not a generic stage validator.

4. **Validation selection and receipt names are hardcoded to stage 4096.** It reads `validation['stages']['4096']['completed_validation_steps'][-3:]` and opens receipts named `4096-{attempt_id}-step-{step}.json`. On a stage-shaped validation record without key `4096`, it raises; if the old 4096 entry remains present, it only examines those 4K validations. The monitor also insists on 64 validation samples and 262,144 target tokens per domain, whereas the frozen stage plan specifies 64 samples/domain for 16K and 16 for 64K. Thus it cannot validate the 64K receipt contract.

5. **The loaded long-stage state is unused, and the LR result is 4K-only.** The script reads and unpacks the `long-stage-actual-lr-native-counters-live-20261115.json` state as `long`, but no later expression checks it. The imported runtime/LR helper does collect each stage's checks in `stages`, but exposes top-level `actual_lr_contracts` as `rows[0]['lr_checks']`; the halfday monitor validates only `eta['actual_lr_contracts']`. It therefore confirms observed 4K LR scalars, not 16K/64K LR behavior or native counters. The presence of the separate long-stage state cannot make this reviewer stage-aware.

## False-pass and false-fail boundaries

- **Expected false-fail:** after a legitimate chain-status or resolved-sequence transition, the source assertions above produce the outer `HALF_DAY_REVIEW_REQUIRES_MANUAL_ATTENTION` path. This is a fail-closed refusal, not evidence that the new stage itself failed.
- **Stale-stage false-pass risk:** the validation loop is bound to the 4096 stage key and 4096 receipt filename. If a 4K entry is retained while a later stage is active, any successful comparison still describes the selected 4K receipts, not the active 16K/64K stage. The chain-status check reduces this risk when status advances, but the source alone does not establish that every producer updates the status atomically with the run. Do not use a 4K PASS as long-stage evidence.
- **Capability false-pass risk:** the compared values are three completed nine-domain loss observations and their relative changes. The emitted status can be `PASS_HALF_DAY_OPERATIONAL_REVIEW`; it does not evaluate the frozen context-stage capability gate. That gate separately requires RULER 13-task paired results (including non-needle checks), long BPB for books/code/math, six-language RepoQA with no-context controls, and all-domain short_core nonregression, with actual bound checkpoints/cases. None of those per-case suites or bindings are constructed in this halfday review. The monitor's status must not be promoted to a long-context capability PASS.
- **The source doc's new diagnostics remain manual.** `LONG_CONTEXT_DIAGNOSTICS_20261208.md` explicitly says it is an execution checklist and does not claim the new diagnostics are deployed automatic gates. The static RoPE inventory is analytical Float64 arithmetic and expressly does not establish actual FP32/BF16 tensor parity, position use, numerical stability, or effective 64K capability. The monitor does not perform the proposed tensor/position/kernel/data-window diagnostics.

## Existing controls versus missing monitor coverage

The source plan and policy do define controls that remain available to an independently authorized stage evaluator: exact 16K/64K stage budgets and recipe, 4,194,304 labels/update, 8 workers, the frozen `RULER`/`long_bpb`/`long_qa_code`/`short_core` suite list, and fail-stop behavior on capability regression. The window reader source also enforces S+1 independent windows, replay-group constraints, manifest-bound cursor restoration, and global sample cursor semantics. These are source-level contracts, not evidence that a current attempt has met them.

The halfday monitor does not check the diagnostic items requested for the long-stage start: actual RoPE tables/positions/dtype application; attention kernel and compiled strategy identity; source/offset/replay window traces and deduplication; per-rank cursor/RNG continuity; long-stage native LR/counters; sample-level distance/depth/length capability outputs; or suite completeness and actual parent/candidate/case binding. The existing capability JSON is a frozen policy definition, not a running result.

## Scope note: observer side effects

The module docstring says “never writes active training output,” but the source is not write-free: after a successful review it creates a machine evidence file, writes a report, rewrites the current gate-status document, appends to `ACTIVE_PRETRAIN_OPERATIONS.md`, and replaces the monitoring-cadence JSON. These are monitoring/reporting side effects rather than training/checkpoint writes, but they matter for calling the reviewer “read-only.” This review did not invoke the script or touch those destinations.

## Recommended disposition

Keep this artifact scoped to its 4K operational review contract. At long-stage start, treat its status as requiring manual/stage-specific review, as the operating note says. Any stage-aware replacement should select stage receipts by verified run identity and sequence length, validate the correct per-stage sample contract, and report operational telemetry separately from the frozen capability gate. No source change or runtime authorization is proposed by this audit.

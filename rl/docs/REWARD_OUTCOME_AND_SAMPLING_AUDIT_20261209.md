# RL outcome labels and sampling metrics: narrow follow-up proposal

**For root review; design only.** No repository files changed and no tests, runtime, durable run, data, DB, checkpoint, or model were accessed.

## 1. Budget-cutoff semantics: don't call the current zero an algorithm bug

The specific behavior is already explicit in the narrow integer verifier API and its test: `grade_integer(..., terminated=False)` returns reward `0.0`, and `rl/tests/test_verifiers.py:15` asserts it. The helper status is currently `INCORRECT_OR_FORMAT` (`rl/src/yuformer_rl/verifiers.py:32-38`), so the reward-zero choice is a declared policy for this verifier, not an accidental infrastructure-`None` fold.

The broader docs distinguish EOS/truncation/timeout and say generation-budget exhaustion must not be disguised as completion, but they do not state that every task must score cutoff as zero: `rl/docs/INDUSTRIAL_PLAN_20261204.md:38`; `rl/docs/DURABLE_DELIVERY_20261205.md:9-11` says a full generation-budget response is a complete rollout while partial/infrastructure failure is not an incorrect answer. The right fix is therefore to label the cutoff separately while preserving this verifier's `reward=0.0`, and let another evaluator register a different policy if needed.

**Candidate minimal verifier change:** in `grade_integer`, branch on `not terminated` before answer parsing and return status `BUDGET_EXHAUSTED`, reward `0.0`, prediction `None`, with the same grader identity. Keep the existing terminated-but-unparseable path as `INCORRECT_OR_FORMAT/0.0`. This changes only diagnostic classification; it must not change sampler acceptance, reward, replacement, or optimizer behavior. Add a test asserting both status distinction and unchanged zero reward. The current trainer API accepts only scalar rewards, so this status will not reach `Rollout` until a separate structured outcome interface exists.

## 2. Additive sampling metrics; preserve the existing variance-conditioned sampler

`DurableCPUOnline.one_update` receives every complete group in `all_tasks`, retains groups for which `grouped_advantages(...).eligible.any()` is true, and uses later groups to fill `groups_per_update` after zero-variance groups (`rl/scripts/durable_cpu_online.py:273-295`). The durable update's `durable_tasks_consumed` includes accepted and zero-variance tasks; only accepted groups reach `e.update` (`:296-322`). `AsyncReferenceGRPO.run` similarly acknowledges a zero-variance group and issues replacement credit (`rl/src/yuformer_rl/online_training.py:266-274`). This is an established DAPO-like replacement behavior; the proposal does not disable it or alter its distribution.

Add an observational per-update summary, computed from the actual complete groups already being examined:

- Raw groups sampled and raw groups per **original prompt ID**.
- Accepted nonzero-variance groups and zero-variance groups per prompt.
- Zero-variance reward-value buckets: all reward `0`, all reward `1`, and other constant reward. Name these by reward value, never `all_wrong`/`all_correct`; a generic grader's 0/1 is not proof of truth.
- Generated rollouts ending in EOS versus reaching the configured token cap (`terminated=False` is budget exhaustion in the current durable generator/validator), per prompt and reward bucket. Preserve `reward=0` for cutoff under `grade_integer`.
- For accepted groups, action-token counts by prompt. Current objective weights every selected response token equally: group share is its action-token count divided by total accepted action tokens; prompt share is its accepted action-token total divided by that denominator. Report this token weighting explicitly alongside the uniform raw-group counts. Zero-variance groups contribute no gradient tokens but remain counted as sampled/consumed tasks.

`rl/src/yuformer_rl/diagnostics.py::audit_rollouts` already reports complete eligible-group count, zero-variance fraction, exact all-zero/all-one reward groups, and truncation fraction (`:33-45,124-191`), but it consumes a supplied batch and does not report durable per-prompt sampled-vs-accepted counts. Reuse the same neutral reward-value vocabulary; do not interpret these buckets as correctness labels.

**No filtering change:** do not keep only correct responses, discard incorrect examples, turn zero variance into zero reward, or change replacement. The metric should expose (a) raw prompt sampling, (b) accepted prompt sampling, and (c) actual accepted token weights so later analysis can judge variance-conditioned prompt weighting.

## 3. Verifier callback retry contract

Current durable `sample` calls the supplied reward callback once per group member before atomically completing the group (`rl/scripts/durable_cpu_online.py:209-232`). If a later callback is unscorable, the whole task is failed/retried under its same immutable task ID and deterministic seed (`:234-264`; journal attempts and stable task spec at `rl/src/yuformer_rl/durable_rollouts.py:221-276,343-356`). Earlier member callbacks can therefore be called again. Current built-in graders are local deterministic functions; no current external tool/grader request is present. This is **not an observed duplicate external side effect**.

Before allowing an external callback, define one of these contracts:

1. Require a pure deterministic verifier on immutable `(grader_release, prompt, response, termination)` inputs; or
2. Require a durable idempotency key such as `(task_id, member_index, grader_release_sha)` and persist/cache each member outcome so a retry reuses it.

Do not add an external call or pretend it is exactly-once in this phase. A future pure synthetic test should force a later member infra error and prove earlier calls repeat with identical bytes/key, while proving only one complete group can enter one optimizer transaction.

## 4. Minimal file/API surface and fresh qualification needed

Proposed source surface after approval:

- `rl/src/yuformer_rl/verifiers.py`: distinguish `BUDGET_EXHAUSTED` status without changing numeric reward.
- `rl/tests/test_verifiers.py`: cutoff-vs-format status and reward-preservation cases.
- A future metrics helper in `rl/src/yuformer_rl/diagnostics.py` (or a small pure helper consumed by the durable driver): aggregate group outcomes and prompt/action-token weights without selecting or modifying samples.
- `rl/scripts/durable_cpu_online.py` plus a small durable test/receipt change only if metrics must be emitted and persisted in update results. Because driver SHA participates in durable reward/run identity (`:67-84,143-152`), use a fresh run directory/journal after this change; never reuse an old journal as if its contract matched.

A `verifiers.py` or helper change under `rl/src` changes `runtime_source_identity()` for online training (`rl/src/yuformer_rl/online_training.py:24-27`) and cannot inherit an old current-source CPU receipt. Run targeted verifier/diagnostics tests and the current full CPU suite under the parent resource ticket. If the durable driver, reward result schema, or metrics path changes, run a fresh bounded durable positive update with mixed and zero-variance groups, transient verifier retry, checkpoint/restart and exact task-consumption checks; add termination/cutoff counts and prompt/group/token weights to its receipt. Re-run the durable SIGKILL matrix only if journal schema, consumption, recovery, or task replay code changes. No multi-rank/GPU rerun is implied by these reporting-only changes.

## 5. Test design (not executed)

1. `grade_integer('Answer: 42','42',terminated=False)` reports `BUDGET_EXHAUSTED` with reward still `0.0`; a terminated malformed answer remains `INCORRECT_OR_FORMAT/0.0`; terminated correct answer remains `CORRECT/1.0`.
2. Feed a tiny synthetic per-prompt group ledger: A all-1 reward, B all-0 reward, C mixed 0/1, D a zero-reward cutoff plus an EOS-scored row. Assert raw groups/rollouts by prompt; accepted groups C only under the existing variance rule; separate all-zero/all-one buckets; cutoff count independent of its unchanged reward; and action-token weighting computed only from accepted group token counts.
3. Verify metrics reconcile: `raw_groups == accepted_groups + zero_variance_groups`, and sum of accepted per-prompt action tokens equals the exact denominator used by the update. Assert no reward value or group changes as metrics are computed.
4. In the durable retry fixture, fail a later synthetic pure callback once. Assert retry sees the same task/member inputs and seed, only one final READY group exists, and update/task consumption occurs once. This tests idempotent protocol only; it does not claim external side-effect safety.

## Unresolved semantics

A generic scalar reward callback cannot say whether reward `0` means wrong, policy error, environment error, or a declared budget cutoff. The proposed `BUDGET_EXHAUSTED` label is available in the standalone verifier result, but persistent rollout metrics need a future explicit outcome field or a verifiable inference from `(terminated, response_length, max_new_tokens)`. Tool-call parameter errors remain unimplemented in the current sampler. The proposed metrics show sample weighting; they do not correct it or prove capability gains.

# Reward callback retry contract

The current durable CPU runner accepts a scalar reward callback. It invokes that callback for each response before committing a complete group. If a later member is unscorable, the whole task may be retried with the same immutable task ID, member order, deterministic sampling seed, prompt, policy version and generated response bytes.

For the current in-process qualification, reward callbacks must be pure and deterministic on those immutable inputs. The callable/source identity pin records code and serializable state; it does not prove purity. The current built-in verifiers are local functions; this contract does not claim that the current runner calls an external verifier or tool.

Before any future external verifier is allowed, require a durable idempotency key scoped to at least `(task_id, member_index, grader_release_sha256)` and reuse the committed member result on retry, or keep the verifier fully local/pure. An external side effect without that contract can be repeated when another group member fails. This document does not provide exactly-once execution for external systems.

A verifier infrastructure outcome remains unscorable (`None`) and must abort group completion or enter a separately designed structured-outcome path. Do not silently convert it to reward zero. Task-specific policy errors, environment errors and token-budget exhaustion require an explicit evaluator policy; this callback contract alone does not choose their rewards.

# Multi-IF generation adapter candidate (review only)

This file documents an isolated adapter candidate. It is not connected to `evaluate_native_checkpoint.py`, `measurements.load_measurements`, `audit_result_manifest`, `completed_run`, `stage_admission`, or any PT/C0/C1/C2 coordinator. Do not treat its artifacts as publishable evaluation results or capability admission.

## Why this module is separate

The existing native worker accepts one flat prompt per case and writes a serial JSONL shard; the independent measurement loader verifies its RULER/RepoQA/NLL rosters. Neither implements Multi-IF's turn-wise self-history, instruction-count scoring contract, or a fixed Chinese turn-3 endpoint. The existing generic result auditor requires an lm-evaluation-harness backend and contamination report, so this candidate's records intentionally do not pass that release contract.

`yuformer_eval.multi_if_generation_adapter` is a pure state adapter: it freezes a hash-only case/turn roster and run identity, asks an injected generator for each turn using only that same run's earlier generated responses, records explicit generation/scorer failure states, and rejects incomplete or mixed-identity endpoint score rows. It contains no model, tokenizer, renderer, official grader, network client, or checkpoint loading. Model generation and score calculation remain caller responsibilities.

The v4 candidate adds an additive `PreparedRun` API while preserving the generic `run_case`, `adapt_grader_result`, and `aggregate_fixed_endpoint` entry points. `prepare_run` first takes owned canonical-JSON snapshots, validates the whole manifest/binding once, then stores recursively read-only snapshots and a case index. Prepared per-case input validation hashes only that case's prompts; prepared scoring and aggregation use the prepared lookup tables. Prepared journals are created through `PreparedRun.new_store` and are tied to that prepared instance, so a store from another prepared run or a generic store is rejected. The generic entry points continue to perform full validation for caller-owned inputs. The v4.1 candidate also makes each `TurnStore` take its own canonical binding snapshot at construction, persist it, then expose it read-only. Generic `run_case` compares the validated binding's run/common identities with the store before invoking the generator, preventing a caller-mutated binding or wrong-run journal from reaching generation.

The API does not expose a `skip_validate` flag. Prepared snapshots are immutable through their public methods, and later mutation of the original input dictionaries cannot alter them. Like other in-process Python objects, this is an API safety boundary rather than a security boundary against a caller deliberately introspecting private attributes.

## Identity and failure contract

- Case IDs bind dataset revision, source key and language; the manifest stores prompt hashes and instruction counts, not source keys or prompt bodies.
- A binding pins the manifest, checkpoint role, tokenizer, chat template, renderer, decoder, grader bundle, token-counter source hash, seed list and budgets. Paired runs must share all common identities; only checkpoint role differs.
- A scorer result must identify the exact sealed generation record and SHA-256 of its normalized response payload. The adapter rejects an identity mismatch before accepting a score.
- Each normalized score row receives its own `record_sha256` seal; its generation source is carried separately as `generation_record_sha256`. Aggregation verifies the score seal and checks language, prompt hash and instruction count against the frozen manifest, including when a caller presents a newly resealed but wrong metadata row.
- Endpoint aggregation takes the expected run binding, manifest and grader hash, requires the complete bound `(case, seed, endpoint turn)` cross-product, checks each score's run/grader identity, and ties instruction-result cardinality to the frozen manifest.
- Infra failures remain status records with no answer payload; later turns block after a failed turn. Missing, extra, duplicate or corrupt result rows cannot silently shrink the denominator.
- On resume, the supplied token counter is rerun over each available committed input context and its count is checked against the journal. Its caller-supplied implementation SHA must match the run binding. That SHA is an asserted pin; the adapter does not independently prove which Python callable produced it.
- The recorded output-token count is revalidated against the immutable generated token-ID list on resume; the adapter does not independently retokenize response text.

## What the fixtures cover

Synthetic tests cover own-history, idempotent resume, regenerated-history conflict, token-counter pin and recount mismatch, exact scorer-response binding, run/grader mixture rejection, manifest-bound score cardinality, exact endpoint roster, and infra failure with later-turn blocking. The fixtures use only synthetic prompts and callback results; they neither import nor execute the official Multi-IF grader.

The v3 fixture suite passed 12/12 tests and covers score-field tampering without resealing and self-consistent resealing of wrong prompt/language metadata. The v4 candidate extends fixtures to compare generic and prepared records/scores/endpoint hashes and reject original-dictionary mutation, wrong prompts/case/seed/store. The v4 synthetic suite passed 14/14 tests; exact command, source pins and resource observations are in its staging run receipt. The v4.1 candidate adds checks that mutating and resealing the caller's original binding cannot change an existing store or its persisted binding, and that a wrong-run store is rejected before a generator callback. This remains local synthetic contract evidence only; it is not actual Multi-IF evaluation.

The turn journal currently assumes one writer per candidate store. It uses the injected `publisher` callback for write-once publication, but the test publisher is a deliberately simple serial fixture and does not prove cross-process locking. Production use would need the project's cooperative write-once helper and a separately qualified multi-process/atomic-resume protocol. No multi-process safety or CUDA/model qualification is claimed.

### Invariants not yet tested

- The production publication helper's hardlink/replace fallback, two cooperating writers, lock-file identity, crash timing, and resume after a real process interruption are not covered by this serial fixture publisher.
- The claimed token-counter SHA is checked against the binding, but the adapter cannot prove the runtime callback's implementation is the file identified by that hash. A caller can provide a stale hash while swapping the callback.
- The adapter verifies grader-result identity fields; it cannot prove an external scorer actually received that exact response unless the future scorer wrapper constructs and logs those fields from the exact bytes it passed.
- Actual chat-template rendering, tokenizer version, context boundaries, EOS/stop behavior, seed semantics, and Multi-IF Chinese checker parity have no model/grader fixture here.
- The real frozen source roster, duplicate-family/cluster bootstrap treatment, contamination boundaries, and paired effect thresholds were not loaded or exercised.
- GPU generation, throughput, cancellation, CUDA failure recovery, and capability release remain untested and out of scope.
- In the v4 CPU metadata profile, a 4,501-case/13,503-turn synthetic manifest was 2,430,913 canonical bytes. One `prepare_run` including owned snapshot and full validation took 0.260 s; 4,501 selected-case input checks took 0.020 s total (median 4.16 μs each). The generic full validator median was 0.167 s; multiplying by 4,501 gives an estimated 751 s of repeated validation only. These are local synthetic CPU measurements; they do not include generation, journal writes, actual benchmark row parsing or GPU throughput.
- The bounded v4 suite/profile controller completed in 2.23 s; sampled process-tree RSS peaked at 64,786,432 bytes over 46 samples and child `ru_maxrss` was 48,432 KiB. The sampling is discrete. No dataset row, model, grader, generation, score, or per-case output file was used.
- If callers use one generic whole-manifest validator per case, the repeated-validation estimate is a material API cost. `PreparedRun` moves the full validation to construction and performs case-local checks thereafter. Its speed difference in this metadata-only profile is not a claim about end-to-end evaluation throughput.
- Prepared operations rely on a runner using the new prepared methods consistently. Crossing back to generic APIs revalidates full caller-provided manifests, as intended.

## Remaining qualification

The adapter does not prove that the caller's renderer/tokenizer, counter, grader invocation, or model response is correctly connected to the pinned hashes. In particular, the caller must render the exact message list through the approved chat template and tokenizer, pass the exact generated response to the pinned grader, then preserve the scorer-input hashes. The official grader dependency lock and Chinese checker parity are still separate gates. This candidate is synthetic-qualified only; no actual dataset roster, output, score, model capability, or training release is qualified.

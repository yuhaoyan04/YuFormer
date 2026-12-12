# Offline semantic-review binding controller V4 candidate

This is an unexecuted, source-only V4 candidate for converting reviewer proposals into a private, structurally bound review bundle. It does not read or judge any existing sample. The synthetic test file is also unrun. V3's separately reported 24-fixture result does not qualify V4. Its temporary output and proposal paths stay inside a unique private review sandbox; the production root check remains unchanged, with an explicit negative test for paths outside that root.

## Trust and identity

A future root ticket supplies each projection's exact path, byte length, **raw file SHA-256**, separate **canonical projection SHA-256**, file index, filename, full identity (`sample_id`, `scope`, `source_id`, `stratum_id`), and stratum provenance. The raw digest binds the bytes read; the canonical digest binds the parsed projection body through the qualified contract. They may differ for indented or otherwise noncanonical JSON. The caller separately pins the ticket SHA on the command line. A missing stratum provenance, a non-approved derivation, either digest mismatch, mismatched identity, symlink ancestor, changed stat, or budget violation fails before a candidate bundle is published.

The ticket's `filename` is the logical filename embedded in the canonical projection and proposal. The ticket's absolute `path` identifies the physical snapshot file and may have a different basename (for example, a `.projection.json` snapshot of logical `row-14.json`). These identities stay bound separately: the physical path must remain within `projection_root`, its raw length/SHA and stable FD/path identity are checked, and the parsed projection's logical `filename` must match the ticket entry. Logical filenames remain unique within a ticket. A plausible basename never overrides root containment.

`stratum_id` is never inferred from `split` or another field. The ticket must say whether it came from an identified producer field or an explicit root-approved derivation, and bind supporting evidence. This controller verifies that declaration is present and ticket-pinned; it does not independently prove the producer's semantics.

Each proposal row must identify the complete projection identity and its projection digest. Evidence is provided as an exact quote, message index, and role. The controller computes the unique codepoint range and substring SHA. It refuses zero or repeated exact matches as `REVIEW_REQUIRED`; it never normalizes text, silently strips whitespace, chooses an occurrence, or treats a token such as `MORE` as a control command.

## Validation and publication

The controller imports the existing `semantic_review_contract.py` only at future runtime and pins the source bytes to the listed SHA before executing that module. It reads the contract module schema constants at runtime and passes the projection digest separately from the canonical projection object; it never inserts a self-digest into that object. It then invokes its existing batch validator. This proves structural binding only; it does not prove a semantic claim true. Candidate labels remain `candidate_correct`, `candidate_incorrect`, `unverifiable`, or `review`, with `root_adjudication=NOT_ISSUED` and `formal_release=false`.

No review or aggregate is written until every projection, proposal, quote, identity, scope, stratum declaration, and contract batch passes. The result is staged in a new private directory, fsynced, and published once under a persistent cooperative per-destination lock. Publication reports `NOT_PUBLISHED`, `PUBLISHED_DURABILITY_UNKNOWN`, or `PUBLISHED_DURABLE`. If rename made the final path visible but parent-directory fsync failed, the final bundle is preserved and the CLI/capsule reports visible with durability unknown; it is not reported as `FAILED_NO_BUNDLE` and is never automatically retried. A failure capsule uses a separately supplied private path and contains only stage, error class/code, allowlisted fixed-field KeyError names, publication state, and byte counters—not quotes, IDs, or sample content. Returned-byte counters increment immediately after each successful read block, including when later reads or identity checks fail; they describe logical bytes returned by `os.read`, not physical device I/O.

The destination lock is a cooperation protocol among writers using this helper; it does not claim protection from an unrelated process that ignores the lock.

## Resource boundaries

The candidate caps ticket input at 256 KiB, proposals at 1 MiB, each projection at 2 MiB, all projections at 4 MiB, and the batch at 64 records. It applies a 128 MiB address-space ceiling without raising a lower inherited limit, sets nice 15, and requires `CUDA_VISIBLE_DEVICES` to be empty. The original raw/effective headroom floors (17 GiB / 32 GiB) must be checked by the external original guard immediately before a future execution; this source candidate does not substitute a different memory-headroom calculation.

The ticket, proposal, and projection paths reject symlink ancestors. The proposal and projection inputs use strict UTF-8 JSON parsing: duplicate object keys, NaN/Infinity, and overflowing float literals are rejected. Input bytes are read once with exact byte budgets and before/after identity checks. Failure metadata distinguishes fully validated byte counts from bytes returned by successful read calls.

## Future command shape

The root must supply a newly pinned ticket, proposals, fresh output paths, and a separate failure path. Example shape only:

```text
CUDA_VISIBLE_DEVICES='' nice -n 15 python3 controller.py \
  --ticket <root-pinned-ticket.json> \
  --expected-ticket-sha256 <root-pinned-ticket-sha256> \
  --failure-path <fresh-private-failure.json>
```

No ticket, private sample path, proposal, or source content is included in this candidate. Do not interpret the source-only status or synthetic fixtures as QA results or a training-release signal.

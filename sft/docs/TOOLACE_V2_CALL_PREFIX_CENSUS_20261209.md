# ToolACE v2 call-prefix structural census

## Scope and reproducibility

This read-only census covers the complete normalized v2 review JSONL only. It did not read ToolACE raw data, v1 review output, any other dataset, database, model, PT source, or cache. It did not call `validate_record`, run code from the dataset, execute tools/checkers, launch GPU work, or change repository sources. It is a shape classification, not training eligibility, semantic validation, or evidence that API observations are true.

Input was pinned to the existing review receipt and matched exactly: 11,300 JSONL records, 58,782,683 bytes, SHA-256 `47780eb8dd89f7c0c99d893164c0f701323cad4060f554fce8e357666468ef26`. The receipt says `REVIEW_CANDIDATE_NOT_RELEASED`; adapter SHA-256 is `49150faffbeb0cc6865913773df00b26363734d41b7fafff218b89d312fc26c1`. Largest line was 21,337 bytes (the per-record ceiling was 2 MiB). The script streamed/hash-checked the whole file and emitted only aggregate counts and at most three hashed sample IDs per category.

The final audit script is `/opt/yuformer-build/audit_toolace_v2_call_prefixes_20261209_v2.py`, SHA-256 `33607fde2db5ea6241b817cf26b6dd9053aa0b1c715ff2c6486e8dd6cae074c0`. Its receipt is `/opt/yuformer-build/audit_toolace_v2_call_prefixes_20261209_v2.json`, SHA-256 `72c6138c60843f44d393e1c7b324c0a9129ebbc49b8b18f26bde9560316102f8`. Five synthetic classifier self-checks passed inside the script; these are not pytest or a framework qualification.

Execution command:

```text
ulimit -v 131072; nice -n 15 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOOLACE_AUDIT_RAW_HEADROOM_BYTES=81698062336 TOOLACE_AUDIT_EFFECTIVE_HEADROOM_BYTES=98877931520 /opt/yuformer-torchtitan/bin/python /opt/yuformer-build/audit_toolace_v2_call_prefixes_20261209_v2.py
```

The guard admitted the run with raw/effective headroom 81,698,062,336 / 98,877,931,520 bytes. Exit status was 0. Process PID/session ID were `1305662`, start ticks `1202049374`; nice was 15, CUDA was hidden, OMP was 1, and `RLIMIT_AS` was 134,217,728 bytes. Sampled current RSS maximum and `/proc` `VmHWM` were both 19,410,944 bytes; final `VmRSS` was also 19,410,944 bytes. `resource.getrusage(RUSAGE_SELF).ru_maxrss` reported 787,080 KiB, inconsistent with both `/proc` measurements. All three values are retained in the receipt; no whole-node or OOM-safety claim is made. The process enforced the 128 MiB current-`VmRSS` cap after each row.

An initial v1 pass read the same pinned file once and produced the same SHA/counts. Its two per-record strict-reason counters incorrectly looked for stable strings, while row metadata retains index/ID-bearing validator messages. The v1 receipt is preserved at `/opt/yuformer-build/audit_toolace_v2_call_prefixes_20261209_v1.json` and marked superseded by v2. The v2 pass corrected that classification. Each pass stayed under its own exact 58,782,683-byte / 11,300-row cap; combined reads across both passes were 117,565,366 bytes. No raw source bytes were read.

## Full-file structural counts

| Metric | Rows / count |
| --- | ---: |
| Canonical message prefix shape under this audit's shallow role/call checks | 11,242 rows |
| Rows with an assistant `tool_calls` array | 9,117 rows / 9,819 call-bearing assistant messages |
| Assistant tool-call declarations | 17,778 calls |
| Conversation ends with an assistant tool-call message | 8,472 rows |
| Pending calls exist only in the final assistant call message | 8,462 rows |
| Pending calls remain from a non-final assistant call message | 39 rows |
| Ending assistant call message, with no tool observation anywhere, and pending only at the end | 8,325 rows |
| Rows with any tool observation | 797 rows / 1,367 tool messages |
| Tool turns in `source_turn_map` | 1,367; matched the canonical tool-message count for all 11,300 rows |
| Unique-tool-name pairings recorded in the turn map | 1,306 pairings |
| Rows with no call and no tool observation, but assistant text | 2,178 rows |
| Fully completed tool-cycle rows under the strict structural definition below | 606 rows |
| Rows with an unknown tool-call ID in a result | 0 |
| Rows with duplicate call-ID declarations or duplicate result references | 0 |
| Rows with a tool result missing `tool_call_id` | 58 rows / 61 tool messages |
| Rows marked with unparsed assistant call encoding | 273 rows |
| Rows with nonempty structured `metadata.source_tool_schemas` | 0 of 11,300 |

“Fully completed tool-cycle row” here means at least one declared call, every declaration paired to exactly one tool message by ID, no pending/unknown/duplicate/missing IDs, the tool-message count equals the call count, and a nonempty assistant text answer occurs after the final tool message. It is a deliberately strict structural metric, not semantic correctness. The 606 completed-cycle count and 2,178 no-call-text rows are separate profile categories; neither establishes task quality.

The converter receipt's stable reason counts report 8,501 rows with `record_unanswered_tool_calls`, 58 rows with `tool_result_pairing_missing_or_ambiguous`, 61 missing-call-ID validator occurrences, and 104 `record_message_before_pending_tool_calls` occurrences. The structural census independently found 8,501 rows with pending calls and 39 rows whose pending calls were non-final. “104 occurrences” is not a row count; one row can have multiple pending-call ordering messages. This difference is expected from occurrence-vs-row counting, not a contradiction.

## Interpretation and design boundary

The central hypothesis is structurally plausible: 8,462 of the 8,501 pending-call rows have pending calls only in the final assistant tool-call message, and 8,325 of these end-call rows have no tool observation anywhere. That resembles a call-only SFT prefix profile. It does **not** prove that the source intended these as valid incomplete prefixes; the audit did not inspect user/system dialogue content or source semantics. The 39 rows with calls still pending before the final message are distinct earlier-turn integrity concerns and should remain review items.

The current strict `validate_record` logic in `sft/src/yuformer_sft/data_contract.py` flags a message that appears before pending calls are answered and flags pending IDs at end of record. The ToolACE adapter records those validator reasons (`toolace_research.py` calls `validate_record` after constructing the row). Thus the gap is between a full-cycle conversation contract and a possible call-prefix SFT task profile, not evidence that the converter's strict check is semantically wrong. Do not weaken the shared data contract or packing path based on this census.

If a future source-specific profile decides call-only prefixes are admissible, keep two explicit categories: (1) complete cycles and (2) final-assistant-call prefixes with **no** earlier pending calls. Continue to reject/quarantine non-final pending calls, missing/ambiguous result IDs, malformed call schemas, and unparsed calls until independently reviewed. The profile would need to state that an assistant tool call at EOS is the intended supervised target, preserve call labels/IDs, and remain review-only until all other quality checks pass. This is a proposed design boundary, not an applied contract change.

Structured schema metadata is absent in every row. The system message is preserved by the adapter, but this census intentionally did not parse it; therefore API-family identity, schema conformance, unseen-tool split quality, and structured-schema completeness remain unknown. Synthetic tool observations and final answers remain unverified. No training eligibility, API truth, intentional-prefix label, or full-pool semantic quality is established.

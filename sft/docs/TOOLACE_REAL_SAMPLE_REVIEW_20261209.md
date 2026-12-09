# ToolACE bounded real-sample diagnostic (2026-12-09)

## Scope and interpretation

This is a structural diagnostic of the newly isolated ToolACE candidate only. It is not semantic dataset qualification, a training-data approval, or evidence that simulated tool observations are correct. No old data, database, model checkpoint, or PT source was inspected. No source code or dataset was changed.

Raw input inspected:

`data/raw/posttrain_research_20261209/raw/team_ace_toolace/6bda777c88d21e5a204703c1ee45597a8fa4f734/data.json`

The raw file is 37,154,735 bytes and its pinned SHA-256 is `ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e`. The diagnostic used the repository adapter's `adapt_row` and `parse_call_bundle` against the first 100 complete top-level rows. A byte-counted, string/escape-aware JSON-array reader stopped after row 99, having consumed 726,507 bytes of the raw file. Its SHA-256 over exactly that input prefix was `124388c263349c936d90b047949c57de579c220285107a7166fd29df164da1aa`. The 1,048,576-byte and 100-record caps were not reached simultaneously: the record cap stopped the scan first.

Execution used `nice -n 15`, `CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1` (also OpenBLAS/MKL threads set to 1), `/opt/yuformer-torchtitan/bin/python`, and a 131,072 KiB virtual-memory limit (`ulimit -v 131072`). Exit status was 0; observed `ru_maxrss` was 19,384 KiB. The prior memory-guard check admitted the process with raw headroom 17,701,965,824 bytes and effective headroom 34,881,835,008 bytes, above the configured 16 GiB / 32 GiB floors. This bounded run did not launch pytest, torchrun, GPU work, or a metadata replay.

## Observations in the 100 raw rows

The adapter found `assistant_call_encoding_unparsed` in 19 rows, representing 20 assistant turns. The parser errors were:

| Parser error category | Assistant turns |
| --- | ---: |
| `unbalanced brackets in function-call text` | 19 |
| `unterminated bracketed function call` | 1 |

The unbalanced-delimiter category is raised by `_split_top_level` while separating call arguments. The bounded scan did not retain or emit offending call text, so it cannot establish which delimiter/value form triggered each failure, whether the source expression is malformed, or whether a valid source form is unsupported. The single unterminated-call result likewise does not identify whether the source is incomplete or outside the adapter grammar. The additional bundle-shape probe below supplies narrower evidence for a compatible subset, but not for the remaining failures.

## Parent-coordinated bundle-shape probe

A second raw-only pass used the same first 100 complete rows and the same 726,507-byte prefix (`124388c263349c936d90b047949c57de579c220285107a7166fd29df164da1aa`). It inspected only assistant turns for which the existing `parse_call_bundle` raised an error and whose trimmed content began with `[` and ended with `]`. The probe removed that outer pair, called the adapter's safe `_split_top_level` on the interior, and attempted `parse_call_expression` independently on each resulting top-level part. It did not execute a tool or code, and emitted no source content.

| Bounded structural result | Count |
| --- | ---: |
| Previously unparsed turns recovered as comma-separated outer bundles | 15 turns |
| Individually parseable calls within those recovered bundles | 35 calls |
| Bracketed turns that did not split into multiple top-level calls | 3 turns |
| Bracketed turns whose split or per-call parsing still failed | 2 turns |

This is direct evidence for a narrow parser compatibility gap: in this prefix, 15 failing turns have an outer bracket pair whose interior is a comma-separated sequence of expressions that each satisfy the existing safe single-call grammar. A minimal fix recommendation is to let `parse_call_bundle` recognize that form by splitting the interior with `_split_top_level` and accepting it only when there are at least two nonempty parts and every part passes `parse_call_expression`. Keep the existing single-call and adjacent-bracket behavior; leave all other forms as review failures. This recommendation is limited to structural parsing and does not establish that the arguments, tool outputs, or answers are correct.

The reproducible diagnostic script is `/opt/yuformer-build/diagnose_toolace_bundle_shape_20261209_v1.py` (SHA-256 `7dca1432db0268433e6a69b5aec669ba5488fe0ffcc9eeccb10ebbab66aacfa1`); its small JSON receipt is `/opt/yuformer-build/diagnose_toolace_bundle_shape_20261209_v1.json` (SHA-256 `7736d7e29613c360f1b72330ca4d8e9450fcd23be0d0582b86415b42ecf36303`). The receipt binds the raw prefix hash/byte count and adapter SHA-256 `34cc062b8995d347a52e90f7ffce951b6ba8aa6d6d10fbf804199b579a1dfc7c`.

The exact command was `ulimit -v 131072; nice -n 15 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/yuformer-torchtitan/bin/python /opt/yuformer-build/diagnose_toolace_bundle_shape_20261209_v1.py`; it exited 0. The pre-run guard admitted the process with raw headroom 19,378,880,512 bytes and effective headroom 36,558,749,696 bytes. The receipt records `RLIMIT_AS=134,217,728` bytes but `ru_maxrss=747,388 KiB`, unexpectedly above the 128 MiB own-process target. Therefore this second pass did not meet the requested RSS limit and makes no claim that the process stayed below 128 MiB. The raw byte and record caps were respected. This RSS discrepancy is recorded as-is; no rerun or further raw read was made. The earlier independent raw scan reported 19,384 KiB RSS and is not substituted for this second run's measurement. These are process measurements only, not an OOM or whole-node safety claim.

Pairing diagnostics overlap and are not mutually exclusive:

| Adapter finding | Rows / pairings |
| --- | ---: |
| Rows with `tool_result_pairing_missing_or_ambiguous` | 14 rows |
| Rows with pending calls at the end (`unanswered_tool_calls`) | 31 rows |
| Pairings resolved by a unique tool name found in the simulated result | 130 pairings |
| Rows where upstream call IDs were absent and adapter IDs were derived | 97 rows |

These counts describe adapter behavior on this prefix. They do not demonstrate correct semantic association. In particular, a unique name extracted from a synthetic result is a heuristic pairing basis; unresolved or unanswered calls remain review items. The adapter's row validation also emitted per-record messages containing generated call identifiers for some unpaired/unanswered cases. Those dynamic values should be aggregated to stable reason codes in machine-readable summaries; they are not meaningful categorical labels.

Eight bounded examples were represented in the diagnostic output only by source row index, row SHA-256, turn index, turn-value SHA-256, parser error category, and coarse shape (`bracket_prefix`, `bracket_suffix`, `singleline`). No source text was included here. Example hashes are omitted from this report because they do not add reproducible explanatory evidence beyond the prefix digest and aggregate counts; the bounded scan's output was not retained as a separate artifact.

## Read-protocol incident

Before the capped raw scan, a command included `sed -n '1,8p'` against:

`data/raw/posttrain_research_20261209/review/toolace/toolace-review-v1.jsonl`

The command selected the first eight JSONL rows for display. Because `sed` was not told to quit after row 8, it streamed the input while seeking end-of-file. The number of bytes actually read was not instrumented and cannot be stated exactly; the eight selected rows were very large, and the tool output was truncated. The output included raw conversation content. This was an accidental protocol violation of the review-input byte ceiling and the no-raw-content-output requirement. It is not represented as a bounded review-file inspection, and the review file was not reopened or retried. No PT input was involved. The raw-only result above is independently byte-counted and remains within its own cap, but it does not repair or erase this incident.

## Follow-up boundary

Do not treat this diagnostic as a reason to recode all 11,300 rows, rewrite existing receipts, or promote the candidate. Any parser change should be reviewed against this narrow structural evidence and validated under a parent-coordinated, resource-budgeted qualification plan. Existing review rows and prior bounded-sample counts may be cited as separate artifacts, but were not used as evidence for the raw-prefix counts above.

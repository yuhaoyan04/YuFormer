# Public-data preparation update — 2026-12-10

## Scope

The V5 SFT pool remains unchanged. Salesforce xLAM Function Calling 60K remains an isolated review candidate, not part of V5, a training recipe, or a model capability result. Its recorded identity is revision `26d14ebfe18b1f7b524bd39b404b50af5dc97866`, file `xlam_function_calling_60k.json`, with `CC-BY-4.0` license metadata; rows do not declare a split.

The original full-source duplicate-name classifier failed with child and controller return codes 1. Its error cause and source-read state remain unknown. Recovery created a local review index and verified 60,000 ordinal/offset rows plus the pre-existing SQLite classification projection, but `full_projection_equal` is false. Per-row `tool_entry_count` and `call_entry_count` remain unbound; only their whole-file sums were checked. Recovery does not convert the original failed classifier run into a pass.

In the recovered index, 59,740 rows have no duplicate-name group, 260 have duplicate-name groups, 147 have referenced ambiguity markers, and 113 are in the unused-duplicate stratum; none are in the referenced-identical stratum. These are structural counts, not evidence of executable calls or correct answers.

## Bounded seek audit

On 2026-12-10 from 00:23:00 to 00:23:01 UTC, a bounded CPU audit sampled 18 rows. It read 53,192 bytes from selected normalized-input offsets and independently recomputed 27 calls and 77 available-tool entries in those rows. The sample included one missing argument key. The original sample audit had 27 argument-type comparisons marked `UNKNOWN` under its canonical JSON-type vocabulary. Eight private detail rows were retained for root review; root found unresolved same-name service ambiguity. No query text, tool names, argument values, sample IDs, or row-level hashes are included here.

The audit hashed the recovered 9,879,552-byte local index once. It recorded 9,879,552 bytes each as logical estimates for SQLite quick-check and row-scan pages, plus the hash, for 29,638,656 estimated logical bytes. This is not a physical I/O measurement. The normalized input was not fully scanned or rehashed by the seek audit. The audit did not execute tools or establish semantic correctness, contamination clearance, or training release.

The seek stage was bounded by 17 GiB raw and 32 GiB effective headroom, 128 MiB parent/child address-space and sampled process-tree limits, nice 15, and a 120-second deadline; no GPU was allowed.

## Source-alias diagnostic on the existing private details

On 2026-12-10 from 01:06:26 to 01:06:27 UTC, a root-authorized private-only run read the existing eight-detail envelope once (52,442 bytes). The controller and child returned 0, source pins were stable, and no descendants remained. The run read no normalized input, SQLite index, or original source payload.

A separate earlier run passed six synthetic alias/default fixtures; those fixtures did not inspect real rows. The private-envelope run used 17 GiB raw and 32 GiB effective headroom, 128 MiB parent/child address-space and sampled process-tree limits, nice 15, and no GPU.

For this eight-row subset, the profile saw 13 calls. Two calls referenced conflicting duplicate definitions and were left unresolved; they were not assigned an argument type. The other 11 calls supplied 15 argument values: three mapped to `int`→integer and twelve to `str`→string, with all 15 matching those explicit aliases. There were zero mismatches or unknown labels among those scored values. This is limited to the 15 supplied argument values in this subset, not a claim about all xLAM rows or all 18 sampled rows.

The same subset contained 13 supplied-default occurrences: 11 values matched the mapped alias and two did not. These are structural annotation/default-placeholder comparisons only; they do not establish that a tool or call is erroneous. The profile applied no coercion or defaults and inferred no requiredness. The earlier 18-row report’s 27 `UNKNOWN` results remain unchanged: the new alias mapping applies only to the eight private detail rows and does not retroactively revise that earlier result.

## Remaining quality gates

- Establish precise teacher, collection, and generation provenance and review rights and attribution for the intended use.
- Resolve duplicate-name ambiguity and inspect the missing-argument case through bounded, authorized private review. Do not choose a tool definition automatically.
- Compare selected content with existing training and evaluation pools; contamination status remains unknown.
- Validate source-specific argument, optionality, default, and requiredness semantics on representative real rows. The alias mapping is a diagnostic vocabulary, not a canonical schema or semantic guarantee.
- Keep xLAM call completions distinct from full agent trajectories. This review path does not provide verified tool observations or a final assistant answer; do not synthesize them or claim execution success.
- Keep GPQA, HLE, and IFEval as evaluation/reference material only, not training data.

No xLAM candidate has been added to V5 or authorized for formal training. These data checks do not establish model capability or guarantee future gains. Model, trainer, and broader CPU qualification are tracked separately.

## Evidence sidecars

The following metadata-only sidecars preserve the recorded evidence. Their outer return codes are null because those JSON files do not record the tool-layer result:

- [Recovery metrics](metrics/xlam_recovery_20261210_v50.json)
- [Seek-audit metrics](metrics/xlam_seek_audit_20261210_v50.json)
- [Type-alias fixture metrics](metrics/xlam_type_alias_fixtures_20261210_v50.json)
- [Type-alias private-sample metrics](metrics/xlam_type_alias_real_20261210_v50.json)

The seek-audit sidecar must preserve its sample-only scope and the two unbound per-row count fields. The fixture sidecar must say synthetic fixtures only. The real alias sidecar must say eight private details only and must not imply full-source type qualification.

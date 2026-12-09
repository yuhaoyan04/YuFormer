# SFT pack gate candidate: schema contract and registry boundary

## Stable contract used by the patch

The canonical posttrain v1 and curated v2 JSON schemas both enumerate exactly four SFT training `metadata.use` values: `sft`, `sft_math`, `sft_code`, and `sft_bilingual`; they separately enumerate `rl_math`, `rl_code`, and `review_only`. The patch allows only the four SFT values. LongWriter's source configuration uses a source-side purpose label, but its adapter maps it to canonical `sft_bilingual`; it is not a canonical record `use` value. Isolated research configs can have noncanonical purpose strings; they are outside the canonical SFT record schema and should not be accepted by this packer.

`metadata.quality.decision` is a required canonical field with candidate/review/drop enum values. The patch requires candidate. These schema fields are stable at this boundary.

The review-status keys (`candidate_status`, `training_release_status`, `diagnostic_packing_status`, `review_status`, `review_registry`) are **not** fields guaranteed by either schema; metadata allows source-specific extensions. The patch treats the presence of any of these markers as a hard refusal, regardless of their value or `quality.decision`. It also rejects `canonical_task_reference_only: true`, which is emitted by the reservation roster builder. This is fail-closed compatibility behavior: these markers are excluded from the canonical pack API until a separately reviewed positive-release contract defines an allowed value.

## Independent registry gate proposal (not implemented or claimed wired)

The UltraIF blocker registry is an external artifact, not currently passed into `build_packs`. A later release integration should require a content-addressed registry receipt, and before packing compare each canonical record against exact selectors bound to:

- source normalized asset SHA-256;
- canonical `sample_id` (or its declared SHA-256 selector);
- source-row ordinal and exact normalized line SHA-256/byte count;
- registry schema/version and registry file SHA-256.

A match with decision `review` or `EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED` must fail release/packing even if someone changed the row's quality decision. If a corrected row has new exact source bytes/identity, the registry must be explicitly superseded by a new reviewed receipt; do not silently exempt by approximate prompt matching. The release manifest should bind both the packed manifest SHA and registry receipt SHA. Until that API is implemented, the patch only blocks explicit per-record metadata markers and the `review_only` use value; it cannot enforce the separate blocker registry.

## Scope and checks

Patch changes only `offline_dataset.py` and adds tests to `test_offline_dataset.py`. Four canonical SFT uses are checked for continued packing, while review-only/RL/unknown uses and the named review fields/reference flag are rejected even when `quality.decision` is candidate. The tests are fixtures only. They were not run; no repository file was modified.

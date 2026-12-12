# Blind review rubric v3

Status: structural regressions qualified in V68; no semantic truth determination or release authorization is automated.

## Exact binding expected by the API

Use the qualified renderer's complete blind packet, plus three independently pinned external hashes: the emitted case packet file SHA-256, the renderer projection SHA-256, and the complete messages SHA-256. Recompute the messages digest from the current packet messages during every review validation; do not trust a previously computed digest that may be stale after a message mutation. Recompute the packet file digest as canonical renderer packet JSON plus exactly one LF. This matches the renderer's write format and catches mutations in message content, unknown packet fields, or packet metadata.

The renderer projection digest is the SHA of its canonical projection bytes including the renderer's trailing LF. It is not an upstream/raw source file SHA. `canonical_object_sha256(value)` intentionally hashes canonical JSON with no LF; `raw_file_sha256(raw)` hashes exact provided bytes. Keep these names and interfaces distinct. If the source projection file SHA is needed, pass and record it through a separate explicit raw-byte interface; this blind review API does not invent or infer it.

Review records bind only `case_number`, packet-file hash, projection hash, and messages hash. `task_mode` is a reviewer annotation; it does not mutate the source projection or require exposing sample/source IDs. The blind packet should remain immutable. Do not backfill hidden sample/source identities into review records.

## Axes and interpretation

Assess `FINAL`, `REASONING`, `INSTRUCTION`, `DOMAIN_BOUNDARY`, and `FACTUAL_GROUNDING` independently, each as `pass`, `issue`, `uncertain`, or `not_applicable`. A correct final answer does not establish that every reasoning claim is correct. An `issue` needs an exact bound evidence span. If a claim cannot be settled with the provided prompt and permitted evidence, use uncertainty and route to `review`/`unverifiable`; do not guess.

Record a review-side `task_mode` such as `fiction_continuation`, `illustrative_edit`, `factual_answer`, `math_reasoning`, `code_generation`, `tool_use`, or `mixed_or_unspecified`:

- Fictional continuation may invent details. Unprovided details alone are not errors; check for contradiction with premises, broken explicit constraints, or confusion with real-world factual claims.
- Illustrative editing has no implied factual-preservation requirement unless requested. If fidelity is material but unspecified, mark uncertainty/review.
- For an empty tree, zero value, empty set, or zero domain, state conditions and assumptions instead of silently generalizing across the undefined case.
- A fixed 50+50 scenario supports that instance only unless the answer proves a general result for arbitrary `n`.
- Preserve self-correction context and distinguish the corrected final position from reasoning assertions that remain false.

## Limits of structural PASS

A structurally valid record means only that hashes, schemas, spans, and axis-label consistency match the pinned packet. Quote validity says the quoted range exists in the bound message field; it does not establish fair interpretation, semantic correctness, dataset suitability, or release readiness. `root_adjudication` remains `NOT_ISSUED`; `formal_release` remains false.

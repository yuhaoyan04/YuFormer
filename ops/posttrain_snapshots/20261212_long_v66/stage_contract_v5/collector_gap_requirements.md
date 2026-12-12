# Collector gaps (no producer schema invented)

The normalized contract is ready for an adapter, but the reviewed source copies
do not expose enough future-stage receipt schemas to claim implemented live
integration. The adapter needs a source-backed producer for each item below.

- `source-00.py`: the current half-day reviewer hard-requires the 4K chain
  waiting state, validates only 4K receipts, and fixes `seq_len == 4096`.
  It cannot select an active 16K/64K stage.
- `source-02.py`: the stage observer builds per-stage rows with `seq_len`,
  progress, phase, LR checks, completion, and alerts, but its published row does
  not include actual attempt/identity fields or native checkpoint receipt
  detail. Its top-level `actual_lr_contracts` aliases only the 4K row; an
  adapter must select the chosen stage's `stages[]` row and bind its LR evidence
  to actual stage run identity.
- `source-01.py`: the shown formal validation receipt schema is explicitly 4K
  (`STEP=2000`, `seq_len=4096`, 64 samples/domain). No 16K/64K nine-domain
  receipt schema is included in the opened source copies.
- `source-02.py` and `source-03.md`: stage plans specify 16K/64K validation
  sample counts and native/control/data invariants, but do not define the
  serialized future-stage native receipt or validation receipt fields. Obtain
  the producer contract before mapping them to the normalized rows.

Until those source-backed mappings exist, missing identity, attempt, native
receipt or new-stage validation fields must remain collector gaps and cause a
fail-closed adapter result. Do not reuse 4096 validation/LR as 16K/64K evidence.

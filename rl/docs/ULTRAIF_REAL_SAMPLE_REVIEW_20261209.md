# UltraIF real sample review (2026-12-09)

## Scope and evidence

This is a bounded structural review of the newly isolated raw file at
`data/raw/posttrain_research_20261209/raw/ultraif_sft_175k/1c14ef537756de2a41ee75a61c34711719f18d74/UltraIF_llama31_8B_generated_sft_175k.jsonl`.
The adjacent download receipt records 503,664,171 bytes and SHA-256
`a79953464e7ccdb8f83ef9b603b87532142f6cbd20c61a4b555c4ce04fe5cc9d`,
with status `VERIFIED_DOWNLOAD` and intended use
`isolated_instruction_following_research_candidate_not_training_release`.
The receipt was read; the full 503 MB asset was not rehashed for this review.

Two bounded Python standard-library readers parsed the first 100 JSONL rows
(486,305 bytes per pass, below the 1 MiB cap). Both ran at nice 15 with CUDA
hidden and OMP/OpenBLAS threads set to one, under `ulimit -v 131072`; both
completed with exit code 0. The readers counted field names and JSON types,
lengths, role names and coarse Unicode/keyword signals. They emitted only
counts and SHA-256 digests of short sample strings; no source text was copied
into this report. The sample is a file-prefix sample, not a random or
position-stratified sample, so its proportions do not estimate the full
dataset. No downloaded code or checker was run, and there were no network
calls.

Each reader used this shell invocation and a Python standard-library script
fed on stdin. The first pass produced schema/type counters and hashed string
examples; the second produced history-length/role and coarse cue summaries.
Both used `readline(remaining_byte_budget)` and stopped after 100 valid rows.
The shell/reader invocation was:

```bash
stat -c 'size_bytes=%s mtime=%y' data/raw/posttrain_research_20261209/raw/ultraif_sft_175k/1c14ef537756de2a41ee75a61c34711719f18d74/UltraIF_llama31_8B_generated_sft_175k.jsonl
ulimit -v 131072
nice -n 15 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -
```

The two actual `python -` stdin bodies are summarized above rather than
reproduced; the first returned JSON type/string-hash aggregates and the second
returned history/cue aggregates. Each command returned exit code 0.

The metadata README declares CC-BY-4.0, describes a 175k SFT release with
150k single-turn and 25k multi-turn examples, says instructions may have up to
three added constraints, and attributes outputs to Llama-3.1-8B-Instruct.
Those are upstream dataset-level statements, not per-record validation or an
independent correctness guarantee.

## What appeared in the 100-row prefix

- All 100 rows were JSON objects with exactly the observed top-level fields
  `instruction` (string), `output` (string), and `history` (array). No numeric
  fields were observed. There were no malformed JSON lines in the bounded
  sample.
- Each `history` turn inspected had string `from` and `value` fields. History
  length was 2 for 60 rows and 4 for 40 rows; roles were `human` and `gpt`,
  140 turns each, in alternating order. There were no missing or malformed
  history turns in this sample. This is not the target SFT message schema, so
  the adapter must explicitly map `human`/`gpt` to user/assistant and preserve
  turn order.
- `instruction` length was 14–5,227 characters (median 130); `output` was
  29–14,478 characters (median 1,524). These are character counts, not tokenizer
  lengths or evidence that long rows fit a chosen training context.
- A deliberately crude script scan found obligation words in 18 instructions,
  format words in 12, count/length expressions in 6, and include/exclude words
  in 25; categories overlap. These are search cues only, not atomized
  constraints and not evidence that any response obeyed them. Code/Python-like
  marker strings appeared 31 times across the sampled strings; they do not
  establish that code is executable or correct.
- Unicode script counting found Latin-dominant text in all 100 sampled rows
  and CJK characters in one row. This is not a language classifier and says
  nothing about the full file's language distribution.

The observed schema has no `chosen`/`rejected` pair, preference label,
per-response reasoning-trace field, explicit constraint list, checker,
question/test suite, verification result, or teacher self-score. A message
inside `instruction`, `output`, or history may contain prose that looks like a
constraint or reasoning, but it is not a structured checker or calibrated
score. The README's statement that outputs derive from Llama-3.1-8B-Instruct
does not provide per-row model/version/prompt provenance or independently
verified teacher quality. Since there is no self-score field, self-score
reliability cannot be assessed from this asset; inventing a score from answer
style or a second LLM judge would not establish correctness.

## Data handling implications

For SFT research, retain the raw row and hash, source revision, file identity,
and row index. Normalize each prior `history` turn in order, append the
`instruction` as the current user turn, and treat only `output` as the
candidate assistant target. Validate role sequence, empty turns, size/context
limits, and loss masks after mapping. Do not silently flatten history or
discard it: earlier turns can contain user constraints and assistant context.
Keep source-specific fields and a reversible mapping in metadata.

For an RL prompt, expose the normalized instruction/history but withhold the
teacher `output` from the sampler. Store that output in a separate
reference-only field with explicit access controls; it is a candidate reference,
not a reward or gold answer. The current rows supply no checker or per-row
tests, so they cannot support an automatic RL reward by themselves. Before
using any example for reward, extract atomic constraints, write deterministic
checkers for constraints that are mechanically decidable, validate those
checkers against independently authored positive and negative fixtures, and
retain an explicit `unverifiable` state for semantic constraints. Have
independent reviewers assess a bounded sample of the remaining responses;
never fold missing checker output or infrastructure failures into reward zero.

Before any training proposal, inspect the pinned paper/release artifacts for
additional evaluation-question or checker files, obtain a row-level view of
constraint coverage, and do separate source/attribution/privacy review. Compare
prompts, outputs, and template families against the existing curated train
pool and held-out evaluation material. Deduplicate and split by prompt/template
family (and relevant seed/source groups), not by independent rows. Keep
IFEval, GPQA, and HLE material out of training; use only approved evaluation
side artifacts for contamination checks. Any newly authored holdout should
use unseen prompt/template families. Neither the README's claim of evaluation
questions in the research nor the sampled JSONL structure proves that
question/checker assets are bundled with this file or that the published
output is correct.

## Decision

This prefix supports a useful candidate schema diagnosis and a possible
instruction-following SFT normalization design. It does not qualify the file,
any row, a verifier, an RL reward, a language mix, or model capability. No
formal `TRAIN` decision or performance claim is made. Full-file field/length
and language statistics, checker discovery, privacy/attribution review,
teacher correctness review, deduplication, contamination analysis, and any
training conversion remain open and require parent-coordinated resource budgets and separate
qualification evidence under the existing user-authorized data task.

# Base-model diagnostics — 18 December 2026

The 1.5166B-parameter base model has completed 4K and 16K training. **64K, formal SFT and formal RL remain unstarted or paused.** The results below are diagnostic evidence, not a capability release. Historical short-domain and RepoQA gate failures remain recorded.

## Matched checkpoint evaluation

The canonical scoring path uses resident BF16 parameters, preserved FP32 buffers, a fixed 4096-token compute shape, the same tokenizer/templates, and independent native-versus-batched likelihood checks. The first 240 ordered questions of each task have been evaluated on both checkpoints. Root independently recomputed every option ranking and metric flag.

| Task, first 240 questions | 4K character-normalized accuracy | 16K character-normalized accuracy | Wrong→right / right→wrong |
| --- | ---: | ---: | ---: |
| ARC Challenge | 93/240 (38.75%) | 86/240 (35.83%) | 3 / 10 |
| ARC Easy | 146/240 (60.83%) | 148/240 (61.67%) | 9 / 7 |
| HellaSwag | 126/240 (52.50%) | 128/240 (53.33%) | 5 / 3 |
| PIQA | 181/240 (75.42%) | 183/240 (76.25%) | 6 / 4 |

These are ordered subsets, **not full-split benchmark scores**. They demonstrate some learned knowledge and commonsense, while leaving reasoning, Chinese and long-context qualification open. The ARC Challenge decline requires investigation; the unadjusted paired exact test is p=0.0923. Lack of significance would not prove equivalence. The other three subsets improve slightly, so these observations do not establish a broad 16K collapse. Full-split paired evaluations are running.

An older FP32-parameter/BF16-autocast protocol gave different scores. Those measurements compare 4K with 16K checkpoints under that older protocol; they are not a precision experiment and are not pooled with this table.

## Precision and causal checks

Training uses FSDP BF16 forward parameters. FP32 master parameters plus BF16 autocast can differ: an FP32 RMSNorm weight promotes the activation result, and embeddings and rotary operations can round at different points.

A separate precision experiment held the **same 4K checkpoint and 64 ARC Challenge questions** fixed. Across 256 choices, BF16 versus FP32/autocast log-likelihood sums differed by at most 0.50248; mean absolute per-target-token difference was 0.03636. Raw correct answers changed 25→26/64; character-normalized correct answers stayed 21/64. The BF16 scorer's own independent native/batched oracle maximum sum error was 2.16e-6. This confirms a real numerical-path difference, without showing that it explains the observed capability concerns.

Both original checkpoints passed four future-suffix causal checks at evaluation capacity 4096: changes beyond positions 16, 127, 129 and 257 left the compared prefix hidden states and logits exactly unchanged. Conversion also checked finite values, BF16 overflow, tied parameters and unchanged buffers. This does not qualify native 16K/64K attention, all past-token visibility, or end-to-end distributed training parity.

The repository native evaluator now resolves parameter dtype from the exact boolean training configuration before model construction. BF16 training selects resident BF16 parameters with BF16 autocast; FP32 training disables autocast. The explicit legacy FP32/autocast option remains available for reproducing old measurements. The receipt records this policy and conversion proof, and helper/policy source identities are guarded. Current-source CPU validation passed 25 tests plus five subtests, covering real tiny Torch conversion, policy rejection, mocked constructor wiring and generation. Mocked DCP boundaries are not real DCP/GPU qualification; the updated repository wrapper still needs independent full-model qualification. This result is separate from historical suite totals.

## Chinese evaluation inputs and training-data risk

C-Eval reference preparation covered 104 files, 52 subjects, 260 development and 1,346 validation questions. Both 0-shot and 5-shot actual-tokenizer preflights checked 5,384 choices each: four choices per question, no empty target, prefix mismatch or truncation. Maximum full-input lengths were 334 and 1,231 tokens respectively. One duplicate question with conflicting official labels is retained and flagged; labels are not silently changed. Both evaluation-only bundles have now been built from the exact source files; the shared manifest is 290,991 bytes, below its unchanged 512 KiB cap. Ten synthetic adapter/range/manifest tests and the actual Arrow construction passed. These checks concern evaluation inputs. Model scores are not yet available.

A bounded sample of 32 consumed 16K windows and 32 planned 64K windows produced 704 nested measurements including common-length 4,097-token subwindows. They are not 704 independent samples. For the long-source cohorts, repeated-4-gram fractions had:

| Common-length statistic | 16K cohort | Planned 64K cohort |
| --- | ---: | ---: |
| Median | 0.1332 | 0.0945 |
| Mean | 0.2201 | 0.2960 |
| 90th percentile | 0.5757 | 0.7474 |

The planned 64K sample has a lower median and a heavier repetition tail. It cannot be described as uniformly worse, or as evidence of a population-level defect. Private fragment inspection found both repetitive generated-code candidates and ordinary text. Repetition alone does not invalidate code, tables or mathematical material. One cross-stage source-coordinate overlap covers 16,384 target tokens; no within-stage target overlap was found in this selected roster. These are not corpus-wide duplicate estimates.

Planned Chinese proportions also change between stages. Plan metadata is distinct from actual consumed-token exposure; the latter needs its own audit. No data-mix cause is established by these samples.

## RepoQA adapter correction

The adapter previously compared a UTF-8 byte slice with a Python character slice, rejecting valid non-ASCII references. The correction validates byte bounds and codepoint boundaries, then converts only a metadata copy for the pinned upstream string-slicing builder. Original reference metadata and scoring remain intact. Ten current-source synthetic regressions passed, including Unicode/CRLF, invalid ranges, builder-copy preservation and ASCII compatibility. No historical actual-case impact or recovered model score is claimed; the old RepoQA failure remains open.

## What distinguishes the hypotheses

1. First fix the inference/scoring protocol and finish paired English and Chinese measurements, plus fixed-domain held-out NLL and controlled generation.
2. Use checkpoint trajectories and actual exposure to distinguish stage regression, domain dilution and inadequate learning. Verify the historical loaded trainer, mesh, optimizer and cursor from genuine run evidence; present-day source correctness cannot certify an old execution.
3. If evidence warrants intervention, compare short continued-pretraining forks from the same checkpoint with matched token/optimizer/LR budgets, changing one mixture or quality factor at a time. Preserve a separate final evaluation set.
4. Investigate attention reference parity and controlled architecture comparisons before asserting a capacity ceiling. Neither parameter count nor nominal training tokens determines that ceiling alone.

External work helps set expectations, not pass/fail thresholds. [SmolLM2](https://arxiv.org/html/2502.02737v1) reports roughly 11T training tokens for its 1.7B model and uses data ablations and stage-wise mixture refinement. [TinyLlama](https://github.com/jzhang38/TinyLlama) publishes a 1.1B training trajectory to 3T tokens, with documented training issues. [Qwen2.5](https://qwenlm.github.io/blog/qwen2.5-llm/) reports a family-level maximum of 18T pretraining tokens and evaluates base models separately from instruction models; its 1.5B configuration has 28 layers. These have different data, architecture and evaluation protocols. Their published scores cannot be compared directly with our ordered subsets, and family-level token figures do not prove the exact exposure of every size.

## Engineering lessons and remaining gates

Keep forward parameter dtype explicit; preserve aliases/buffers; reject nonfinite values and conversion overflow. Compare length-normalized repetition at a common scale and distinguish within-stage duplication from cross-stage reuse. Bind file identities using full mode bits. Bound Arrow concurrency and avoid source filenames that shadow standard-library modules.

Still open: full benchmark interpretation, Chinese/model-generation diagnostics, historical execution provenance, native long-context qualification and the existing capability gates. No SFT/RL release, universal bug-free claim, or model-capacity ceiling follows from this note.

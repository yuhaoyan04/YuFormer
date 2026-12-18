# Base-model diagnostics — 18 December 2026

The 1.5166B-parameter base model completed the 4K and 16K stages, with 946,255,953,920 reported labels in total. This does not establish that one trillion labels were completed or how many were unique. **64K has not started; formal SFT and RL remain paused.** These are diagnostic results, not a capability release. Existing short-domain, RepoQA and capacity failures remain recorded.

## Matched checkpoint evaluation

The eager diagnostic uses resident BF16 parameters, preserved FP32 buffers, a fixed 4096-token evaluation shape, the same tokenizer and task templates, and native-versus-batched likelihood checks. These are ordered prefixes, not complete benchmark splits.

| Task | Questions per checkpoint | 4K correct | 16K correct |
| --- | ---: | ---: | ---: |
| ARC Challenge | 720 | 264 (36.67%) | 261 (36.25%) |
| ARC Easy | 720 | 459 (63.75%) | 451 (62.64%) |
| HellaSwag | 480 | 251 (52.29%) | 249 (51.88%) |
| PIQA | 480 | 364 (75.83%) | 362 (75.42%) |

The figures use character-normalized accuracy under the same eager BF16 protocol. They show task-dependent capability on the measured subsets; they neither establish full-split performance nor prove equivalent checkpoints or a causal effect of the 16K stage. Full evaluation and matched held-out domain likelihood remain open.

## Chinese evaluation: full compiled letter-choice protocol

A complete 1,346-question C-Eval run compared the 4K and 16K checkpoints under the same independent compiled evaluation protocol. The aggregate correct counts were:

| Shot setting | 4K | 16K |
| --- | ---: | ---: |
| 0-shot | 346 / 1,346 (25.71%) | 344 / 1,346 (25.56%) |
| 5-shot | 359 / 1,346 (26.67%) | 331 / 1,346 (24.59%) |

The paired exact p-value for the 5-shot checkpoint comparison was 0.098908. This is descriptive and does not establish equivalence or a causal effect of context-length training. A separate answer-bias review found that option D was selected 2 times at 4K and 4 times at 16K, while 353 gold answers used D. This aggregate imbalance warrants protocol-aware interpretation; it does not show that the model lacks the underlying knowledge. The earlier eager first-240 results remain a separate historical subset and must not be generalized to the full split.

The full-split compiled results do not erase the earlier cross-backend numerical failure: compiled BF16 scoring differed materially from the canonical eager BF16 protocol on the 240-question comparison. The compiled results are their own protocol and do not replace eager results.

## Cloze diagnostic: first 240 rows

An independent eager cloze diagnostic on the first 240 rows produced these correct counts:

| Metric | 4K | 16K | Cases |
| --- | ---: | ---: | ---: |
| Unnormalized answer-likelihood accuracy | 70 | 67 | 240 |
| Character-normalized | 88 | 84 | 240 |
| Token-normalized | 77 | 75 | 240 |
| Character-normalized, flag-free subset | 83 | 79 | 228 |

The cloze prompt and answer format changed together. The difference cannot be attributed to letter formatting alone. This is a separate answer-text diagnostic, not an official C-Eval or ARC score, and it is only a 240-row prefix. The changed prompt and answer format must remain explicit when interpreting this contrast; neither pool its scores with letter-choice scores nor treat the flag-free subset as a replacement benchmark.

Source review ruled out the proposed demonstration/continuation delimiter mismatch: both insert the same leading ASCII space between the prompt and answer. That does not resolve other prompt, answer-format, checkpoint, or capability questions.

The earlier eager first-240 letter-choice counts were 56/61 (4K/16K) at 0-shot and 73/61 at 5-shot. They remain a historical subset under a different backend. They do not establish a general loss of in-context learning or represent the full validation split. [SmolLM2](https://arxiv.org/html/2502.02737v1) motivates examining how answer formulations affect small models; it does not identify this model's cause.

A matched BF16 generation review is complete for twelve owned document-continuation probes per checkpoint, with the first four also evaluated eagerly. The 40 saved continuations contain no Unicode replacement characters; all reach the 48-token limit without EOS. English and Chinese factual continuations and the initial simple addition/parity code are readable. Both checkpoints nevertheless answer the same elementary apple word problem incorrectly and give invalid explanations after initially completing a valid syllogism. Clear content loops occur in both stages. These are weaknesses already present at 4K, not evidence of an extension-only collapse.

The repeated compiled run exactly reproduces the first four compiled continuations. Eager versus compiled generated token sequences agree on three of four probes at 4K and four of four at 16K; one later continuation diverges. This small comparison does not establish backend parity or whole-output correctness. Manual examples are not a benchmark accuracy, and the older FP32 probe set is not a controlled precision comparison because its prompts and protocol differ. Base capability is **not accepted**; all existing failures and training holds are retained.

## Precision, compiled execution and causal checks

A same-checkpoint precision diagnostic showed that BF16-resident parameters and FP32-resident parameters under BF16 autocast can produce materially different likelihoods. The two protocols remain separately identified.

In a separate 240-question comparison of eager and compiled BF16-resident scoring with precision-cast emulation enabled, all 959 option scores were measured. Maximum absolute difference was 0.503007 in summed NLL and 0.197998 in mean NLL; 653 sum differences exceeded 0.05 and 652 mean differences exceeded 0.01. Raw, character-normalized and token-normalized predictions changed on 2, 3 and 1 questions respectively. Scoring time was 376.878 seconds eager versus 20.527 seconds compiled, approximately 18.36× for this matched comparison. The cross-backend numerical gate **failed and remains failed**; compiled scoring does not replace canonical eager results.

A subsequent intervention used the same loaded BF16 model and two real padded inputs. A kept the model and FlexAttention eager; B compiled only the public FlexAttention call; C compiled the whole model. At the two selected hidden/logit positions, A–B maximum differences were 0.5/0.25, A–C were the same, and B–C were zero. This localizes the observed difference to the attention execution path for those sampled positions; it does not establish parity at all positions or a historical training defect. Peak allocated CUDA memory was approximately 20.86/3.70/3.50 GB for A/B/C. These intervention timings include lazy compilation and are not steady-state throughput. Parameters, buffers, inputs and RNG were preserved, the temporary attention override was restored, and original scoring checks passed. The installed source distinguishes an unfused outer-eager path from a compiled higher-order operation; see [PyTorch FlexAttention source](https://github.com/pytorch/pytorch/blob/main/torch/nn/attention/flex_attention.py).

Both original checkpoints passed the reported four-position future-suffix causal check at 4096 evaluation capacity. A separate tiny CPU attention oracle passed local/global, window-boundary, grouped-head and partial-RoPE checks with injected faults. These tests do not establish full-model GPU, long-context backward or historical distributed-training parity.

## Old RepoQA failure: input and generation forensics

All 192 saved generations from the two checkpoints were checked against the fixed 48-function, six-language subset and its 48 no-context controls per checkpoint. All 48 context prompts contained the exact reference; none of the no-context prompts did. Case identities and references matched the saved measurements. All generations reached the 768-token budget, none contained EOS=0 or the Unicode replacement character. Repeated text was already present at 4K; the median repeated-fourgram fraction in context outputs decreased from approximately 0.801 to 0.433 at 16K. This is a selected diagnostic subset, not a population estimate or semantic pass.

One 16K context output contained the complete literal reference while the original task score remained zero. Literal containment is not the official metric: upstream sanitizes completed code fences, otherwise falls back to the output, then requires the correct best-matching function and BLEU at least 0.8. A correct substring inside a much longer output may still fail. The saved prompt therefore was not uniformly missing its target, and output formatting, stopping behavior, retrieval and scoring must be separated before assigning a cause. The old zero score remains FAIL. Source inspection found no evident next-token index or write-order defect; absence of EOS alone is not evidence of a stopping bug. Both checkpoints were measured at a 16K evaluation shape, including the 4K-trained checkpoint. See the [RepoQA task](https://evalplus.github.io/repoqa.html) and [upstream scorer](https://github.com/evalplus/repoqa/blob/main/repoqa/compute_score.py).

## Data and interpretation

A bounded sample compared 32 consumed 16K windows with 32 planned 64K windows using nested, common-length measurements. In the long-source cohorts, repeated-fourgram medians were 0.1332 and 0.0945, means 0.2201 and 0.2960, and 90th percentiles 0.5757 and 0.7474. The planned cohort had a lower median and heavier tail in this sample. Nested measurements are not independent documents or a corpus-wide estimate; generated code, tables and mathematics can legitimately repeat. Planned stage language proportions do not establish actual consumed exposure.

A separate full-index check covered 1,830,912 prepared 16K window records and 29,997,662,208 label positions, with exact source/index identity and capacity checks. Every group of eight contained two short-replay records (25%); no duplicate starts or overlapping label intervals were found within the same source file. This establishes index geometry, not semantic uniqueness, language balance or proof every row contributed to a committed optimizer update. Two diagnostic attempts initially failed a memory peak assertion; the preserved second result showed `getrusage` reporting about 810 MB while kernel process `VmHWM` was about 91 MB and `VmPeak` about 98 MB. A supplemental review used those per-process kernel counters against the unchanged 128 MiB cap; the original failed receipts remain intact. No token payload was read for this check.

Current source review has not established a clear data-parallel rank or global-valid-label normalization defect, but present-day source cannot certify a historical run. Bounded historical metadata checks found eight distinct ranks and a coherent world size in both stages, internally consistent label accounting, and 16K model-only stage-reset receipts. These are useful metadata checks; they do not prove which loader/reducer was imported or establish unique exposure. Historical execution provenance remains open. Same-distribution held-out NLL, checkpoint trajectories and controlled data or optimization comparisons are needed before attributing weak scores to a training bug, insufficient training, data mix or model capacity.

Initial CPU and metadata-preparation failures were traced to diagnostic tooling and setup; they are not evidence of model corruption. All proposed additional experiments require their own reviewed scope. No existing failure is overwritten, no gate is lowered, and no post-training release follows from this report.

## Capacity comparison and next decisions

Parameter count and reported training tokens alone cannot identify a capacity ceiling. [TinyLlama's evaluation table](https://github.com/jzhang38/TinyLlama/blob/main/EVAL.md) provides nearby 1.1B baselines across training checkpoints; [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) is another base-model reference, with a different architecture and training recipe. Our ordered prefixes, normalization and kernels do not yet support a direct leaderboard comparison. Conversational fluency must also be separated from base-model completion and likelihood tests.

The diagnostic sequence is: finish each checkpoint's matched task split; compare letter-choice and answer-text formats; inspect held-out likelihood and generation by domain; reconstruct consumed mixture and stream wrapping where historical records permit; then test any proposed repair using fixed data and optimization controls. [OLMo 2](https://arxiv.org/abs/2501.00656) reports capability gains from late-stage curated data, motivating a controlled annealing comparison rather than assuming context extension alone caused weakness. Any updated data mix requires a separate experiment and preservation of the original failure record.

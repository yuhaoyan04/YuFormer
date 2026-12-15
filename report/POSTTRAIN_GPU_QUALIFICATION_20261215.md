# SFT pilot GPU and held-out diagnostic update — 2026-12-15

Follow-up: the [99-update format curriculum](POSTTRAIN_ONLINE_FORMAT_QUALIFICATION_20261215.md) improved strict formatting to 64/64 and format-compliant correct answers to 33/64. The zero-format result below is the preserved pre-curriculum failure. General reasoning and retention remain open.

**Status: verified diagnostic pilot; formal data release and benchmark
capability qualification remain open.** The pilot used a bounded real-data subset. It does not replace
the separate semantic-data review, the Main CPU qualification, or the paused
pretraining capability gate.

## Pilot run

The selected subset contained 2,042 training records and 507 held-out records,
with 2,090,929 assistant target tokens for training and 523,073 for held-out
evaluation. Effective training targets were Chinese 149,662 (7.16%), English
465,791 (22.28%), code 197,609 (9.45%), and math 1,277,867 (61.11%). This
is the diagnostic mixture, not a frozen production recipe; balancing record
counts does not balance supervised token counts. Training used the
1.5166B-parameter YuFormer on eight H800 GPUs,
HSDP 2×4, Flex attention at sequence length 4,096, and 96 updates. The five
warmup learning rates were 2e-6, 4e-6, 6e-6, 8e-6, and 1e-5; the decay ended
at 1e-6. Elapsed training time was 63.8111 seconds.

Full DCP saves at updates 48 and 96 each contained 4,119 files and
18,877,531,872 bytes. A fresh eight-rank process restored full training state
at update 96, global pack cursor 768, and scheduler step 96. It then ran
evaluation only; it made no additional optimizer update. Peak PSS was
16,228,827,136 bytes during training and 13,325,972,480 bytes during
post-restore evaluation.

The 33 frozen SFT source files used for this pilot are individually byte-identical
to Git commit `6b665f2`. That binds the training snapshot; it does
not qualify the current Main release-gate implementation.

## Held-out next-token results

| Cohort | Before NLL | After NLL | Before perplexity | After perplexity |
|---|---:|---:|---:|---:|
| Overall, 523,073 targets | 1.244380517564216 | 1.0043942019482766 | 3.4707840434745343 | 2.7302527899144207 |
| Chinese, Infinity Core | 1.1841944356490173 | 1.0205903741839832 | — | — |
| English, SmolTalk | 1.2148334366942861 | 1.1035791319936636 | — | — |
| Code, OpenCoder | 1.111997878295865 | 0.9345268129776294 | — | — |
| Math, OpenR1 Math | 1.2828866847474416 | 0.9778592444968579 | — | — |

Overall NLL fell 19.29%, and perplexity fell 21.34%. All listed cohort NLL values decreased. This is held-out next-token fit on the
fixed pilot roster. It is not a benchmark accuracy result, an agentic-capability
result, or proof that answers are correct.

## Procedural generation: historical pre-curriculum failure

Separate fresh eight-rank processes decoded the same 64 arithmetic prompts,
16 each for integer-only, `Result: <integer>`, one-field JSON and answer tags,
with greedy decoding and a 128-new-token cap. The PT base produced 0/64 valid
chat responses; SFT96 produced 54/64, with ten truncated responses. **Both had
0/64 strict-format successes and 0/64 strict-format-and-answer successes.**

Own synthetic output inspection also found arithmetic errors: `77 - 45`
produced `-2`, and `95 * 65` produced `6,250` instead of `6,175`. These examples
show actual errors; they do not estimate overall math accuracy. The lower
held-out NLL does not establish instruction or reasoning improvement.

The first diagnostic loader failed before inference because it wrongly added
a `model.` prefix. The pinned TorchTitan implementation flattens model keys on
disk. The corrected loader passed a real native tiny DCP roundtrip and both
full-model generation arms. Failed evidence was retained; no optimizer update
occurred in any generation attempt. Portable source is in the
[generation diagnostic](../sft/experiments/format_generation_diagnostic/README.md).

A bounded, oracle-verified format curriculum is being prepared with disjoint
question families, excluding these 64 prompts from training. Strict scores
remain unchanged; this is not an official benchmark or a full-pool release.

## Data review and release status

The biased 24-record semantic diagnostic led to isolation of 11 problem
families. These issues include violations of system constraints, wrong
math/code reasoning, and mistakes in multi-turn answer handling. The sample
was not uniform, so it does not estimate a population error rate. The 2,042
training and 507 held-out records remain a pilot subset; the full candidate
pool has not received a quality release.

Main now has eight gates, including label correctness, instruction adherence,
and semantic coverage bound to actual assistant-turn counts, plus a generic
domain-target view. The complete [V80 CPU qualification](metrics/posttrain_cpu_qualification_20261215_v80.json)
passed 1,105 tests and 66 subtests: SFT/tools 648/50 and RL 457/16. Both groups
used 425 planned pins and 428 runtime pins, with 427 common pins identical.
This tests the checks; actual population-quality evidence remains open.

The historical V79 CPU result remains 1,073 tests and 62 subtests, for its
then-pinned Main `6b665f2` source set. It does not qualify the current eight-gate
candidate. Pretraining remains stopped at the 16K step-7152 capability gate;
64K pretraining has not started. The formal overall data-quality release and
downstream capability evaluation remain open.

## Additional hardware checks

The same 1.5166B model completed three synthetic updates, durable full saves,
and fresh eight-rank full-state restores at both 2K and 4K with Flex attention.
A separate tiny-model DP8 HSDP2×4 oracle compared native gradients, active
clipping and AdamW updates against the original model with per-segment SDPA:
rank target counts `[10,14,18,0,0,0,0,0]`, global 42, pre/post-clipping relative
L2 errors `6.15e-7`/`5.76e-7`, and maximum parameter error `1.19e-7`. This
qualifies the tested reduction path; it is not a full-model numerical oracle.

The 10.75M-parameter RL canary completed actual construction and one real
eight-GPU `train_step`, with 32 global action tokens and consistent changed
weights across all ranks. Public FSDP `reshard()` after the no-grad behavior
forward preserves the native optimizer ownership guard. The full RL outer loop,
online rollout/install ACK chain, 1.52B online scaling and GPU rollout throughput
are separate open checks.

The earlier 512-token save/restore result and its exact historical scope remain
in the [previous report](https://github.com/yuhaoyan04/YuFormer/blob/6b665f2039d614b511d12c6702ff331ab39c0bcb/report/POSTTRAIN_GPU_QUALIFICATION_20261215.md).

Aggregate results are in [machine-readable metrics](metrics/posttrain_gpu_qualification_20261215.json);
the [96-update trace](metrics/sft_96_step_pilot_training_trace_20261215.json)
contains only losses, gradient norms, learning rates and elapsed time.

![Training loss, learning rate and fixed held-out cohort NLL](figures/sft_pilot_96_steps_20261215.png)

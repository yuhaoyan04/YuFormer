# UltraIF v2 targeted context review

Status: two preselected records now have complete normalized `messages` context saved within the authorized content budget. The observations below apply only to these two records; they are not a pool-quality estimate or training-release decision. No prompt or answer text is reproduced here.

## Input, index, and resource evidence

- Input: `data/raw/posttrain_research_20261209/review/ultraif/attempt-20261209-v37/ultraif-review-v2.jsonl`.
- One strict full stream passed: 181,138 rows, 1,083,397,819 bytes, SHA-256 `106b66b3640f7bb1c63f740c8553c894893719e7406d57581d5bd7bf4f2156d8`.
- Before/after device, inode, size, mtime, and ctime matched. Largest line was 112,200 bytes, below the 2 MiB ceiling.
- Added one complete input stream to the earlier two attempts. Cumulative authorized input bytes are 3,367,758,823; this v4 attempt read only the UltraIF normalized v2 file. No ToolACE/raw/v1/database/cache input was read.
- Original guard admitted the worker: raw headroom 63,960,645,632 bytes; effective headroom 81,140,514,816 bytes; under-OOM false. The worker used nice 15, hidden CUDA, OMP 1, and RLIMIT_AS 128 MiB. `/proc` VmHWM/current RSS were 18,554,880 bytes; `getrusage(RUSAGE_SELF).ru_maxrss` again reported 808,284 KiB, inconsistent with `/proc` VmHWM and VmSize 24,444,928 bytes. Both measurements are retained; no rusage-based cap or node-safety claim is made.
- The reusable offset sidecar contains exactly 181,139 little-endian uint64 offsets (1,449,112 bytes), starts at zero, and has EOF offset 1,083,397,819. Its SHA-256 is `f9ba703ee3e1dcb63de4ccf82f6df4de6b786f91c8316497c68555b125e5d953`. Its target offsets agree with the offsets captured during the validated stream. The sidecar is bound to the full input SHA/stat receipt.
- The private sample file holds 6,821 bytes of message content total; both rows are marked fully reviewable, with no message truncation. Sample, index, and receipt are mode 0600.

## Record observations

| Sample ID SHA-256 | Line ordinal (1-based) | Byte offset | Line bytes | Source line SHA-256 | Review finding |
|---|---:|---:|---:|---|---|
| `0000e36de11febf096a483ab483956d64a6359c88568357a74e168a8263b9a5a` | 142,709 | 878,482,636 | 6,566 | `200b863a084410f950fbdb1b9d3fec3b856420d7c6ad465e2f7879e23ba7c2b7` | Confirmed mathematical correctness defect for the complete visible user request and answer. The prompt asks for rank and determinant of a complex line bundle on the circle with first Chern class 2; the answer asserts the circle has nonzero second cohomology, then compounds this with an invalid line-bundle decomposition and rank/determinant reasoning. In fact, the premise is inconsistent because the circle has zero second integral cohomology, so such a line bundle cannot have that Chern class. The complete messages do not ask for a counterexample or otherwise explain the erroneous reasoning. |
| `0008a3788da105a1aef9a8008847cb917c7d13149a092c784165d5dcca0114c4` | 17,221 | 143,147,083 | 7,670 | `9badc9d8c71c60c93206a69301baf631161e516e14737daea7fc240bbd18d659` | Confirmed code correctness defect in the complete visible conversation. Earlier assistant code creates `samples` as a Python list and extends it by iterating DataFrames; the final answer then uses string-column indexing and boolean DataFrame filtering on that list. This continuation is incompatible with the variable type established in context and will fail. The user asked to continue the provided code; no request for a counterexample or intentionally invalid snippet appears. Code was not executed. |

These are confirmed defects in these two reviewed examples, not estimates of prevalence or teacher quality across UltraIF. The code sample also contains earlier assistant responses in its history; this audit does not establish which assistant turns the SFT loss will supervise.

## Artifacts and boundaries

- Script SHA-256: `8494b8b4ecaf6c2e36d161e7d73e2885bb9022cbde41463366af95dead4bdb12`.
- Plan: `/opt/yuformer-build/posttrain_semantic_probe_20261209_v4.plan.json`.
- Receipt: `/opt/yuformer-build/posttrain_semantic_probe_20261209_v4.receipt.json`, SHA-256 `766c5adc1d1fd7a5d29830c280cacc36aa3ae1eb65b42f6ddb2a7a91c3503de6`.
- Samples: `/opt/yuformer-build/posttrain_semantic_probe_20261209_v4.ultraif-context.json`, SHA-256 `f7ffe651ad7ec59cf121c6466b3f1173e7f4e37717c996c3deb03ef7c40abcf7`.
- Index: `/opt/yuformer-build/posttrain_semantic_probe_20261209_v4.ultraif-offsets.u64le`.
- No dataset code, API, tool, model, or GPU was executed. Text in the records was treated as untrusted data.

## Parent check and curation consequence

[Hatcher, Example 1.12](https://pi.math.cornell.edu/~hatcher/VBKT/VB.pdf#page=28) states that complex vector bundles on the circle are trivial. This independently supports rejecting the mathematical premise in the selected record; it is not an automated grading result for this dataset. See the [two-record blocker registry](../configs/isolated_research_review_blockers_20261209_v1.json). These records must not become positive-supervision targets without correction and re-verification; the entire source still remains review-only. The registry is metadata pending release integration, not an already-wired independent packer filter. No model effect or corpus-wide error rate is inferred.

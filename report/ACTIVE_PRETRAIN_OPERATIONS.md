# Active pretrain operations

Updated 2026-12-04T12:49:04.695492+00:00. This file is the current handoff. Historical diaries were consolidated into `report/history/operations-consolidation-20261123/`; dated technical evidence remains in the report and incident registry.

## User instructions

- Keep the session open and monitor every12hours using interruptible clock.sleep, without continuous LLM polling. Background guards handle automatic heartbeats. Do not send a final answer merely because a review passes.
- Full 8GPU1.5166B pretrain is authorized and running. Budget966254395392labels includes4KWSD/16K/64K; whole-chain ceiling33days. Quantified small single-domain tradeoffs are accepted; data/numeric/recovery and future actual capability gates remain strict.
- On2026-11-23 the user explicitly authorized committing/pushing latest code, experimental metrics and reports to `git@github.com:yuhaoyan04/YuFormer.git` and deleting confirmed obsolete local artifacts. This supersedes old no-commit/no-push handoff notes. Do not force-push unknown remote changes.
- Do not spawn agents. Workspace is this inner `YuFormer` directory. Do not change live training dependencies or the locked environment.

## Current training and state

Latest complete review: 2026-12-04T12:46:41.290133+00:00, statusHALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION, step152620, 640,134,676,480labels, phasestable. Regressed domains={'validation_metrics/domain/multilingual/loss': 0.03044507209781777, 'validation_metrics/domain/qa/loss': 0.0016029400680794836}. Sameattempt/source/cursor/LR checks passed;610native control receipts and15264actual LR scalars rechecked. Forecast total30.739days, remaining11.641days. See report/PRETRAIN_HALF_DAY_REVIEW_20261204T1246.md and report/metrics/latest_pretrain_status.json for losses and reference steps. P016/P018 histories and unknown causes stay preserved; later lower points are not causal repairs. Prior domain census covers72000..80000 only. Fixed64samples/domain are point estimates; final capability remains unmeasured.

Actual run: `data/runs/pretrain-final-1t-8gpu`, original attempt `c5bc01ad619700958f8fdac0967605f2`, identity85e119790f052669f2950847d93a749649eb21353e676fc01637320d7512521a, training sourceaf54b5e072aafbdae6033e04dc7434a4167ea1654d19b3882f08b8a2711dfc3a. Physical run_identity SHA8eeae4ac539490c01ed9987b027434fafc82d8f24df473efb3350a19cff05b5d.

Actual original bash430884, torchrun430905, workers430909..430916 remain live. Original outer430805/430858 and old auxiliary PIDs died bySIGKILL onNov18; sender unknown, cgroup oom_kill0. Guardian539905 explicitly adopted the same generation6/token, maintaining the still-live workers. Never launch a replacement training or mint a new formal generation while these workers run. Lease values stay in external live state, not public report code.

## Background helpers

Guardian source `/opt/yuformer-build/recover_live_pretrain_supervisors_20261118.py`; health `data/health/live-pretrain-supervisor-recovery-20261118.json`. It renews the existing formal generation and observes helper exits. Original monitor193642 remains alive. Helper PIDs at handoff:

- context_chain: 539979, source `/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/eval/scripts/run_context_extension_pipeline.py`.
- eta_lr: 539911, source `/opt/yuformer-build/observe_total_runtime_and_actual_lr_20261115_v3.py`.
- long_lr: 539914, source `/opt/yuformer-build/observe_frozen_long_stage_lr_and_native_counters_20261115.py`.
- native: 539912, source `/opt/yuformer-build/watch_formal_native_checkpoint_states_20261115.py`.
- nine_domain: 539913, source `/opt/yuformer-build/watch_all_production_nine_domain_validation_20261115_v2.py`.
- prefetch: 539915, source `/opt/yuformer-build/prefetch_frozen_future_blocks_20261115.py`.

Preserve these exact original sources; `ops/active_sources/` contains audit copies, including a redacted recovery token, and is not a deployment replacement. Native observer restart checked_steps covers retained checkpoints; immutable historical admissions remain in `data/health/formal-native-checkpoint-state-admissions-20261115/` and the reviewv3 independently verifies the complete contiguous history.

The context controller `eval/scripts/run_context_extension_pipeline.py` uses the frozen114-file closure and `eval/configs/authorized_context_chain_20261115_v1.json`. It waits for actual full4K terminal, invokes finalcollector only after actual completion, then audits native full budget before16K. Actual paired4suite capability admission after16K is required for64K. Do not run finalcollector on live training or handwrite PASS.

## Frozen recipe and system qualifications

4K218453updates: warmup11921/50,000,297,984labels, stable170770/716,261,294,080, decay35762/149,996,699,648. Global4194304labels/update, eightGPU micro8/accum16; peakLR1e-4, endratio.1. Warmup→stable actual boundary verified. Data stage_sample_limits12207104/174868480/36620288 with B8 independent block permutation.

16K7152updates/29,997,662,208labels micro2/accum16;64K4768/19,998,441,472 micro1/accum8. Both HSDP2×4,25%short replay, peakLR2e-5→2e-6 warm72/48. Cross-stage weight-only, same-stage full-state resume. Full production windows and actual eightGPU transitions/bothSIGKILL resumes passed; future actual final capability remains unmeasured.

First250 native fullfinite9file18.88GB scan and independent copy passed; archive under `data/checkpoint_archives/pretrain-final-1t-8gpu-first250-20261115/verified_native_copy`. Periodic checks cover structure, six counters,164Adam/LR and8rankRNG; do not describe them as repeated full-floating scans. Frozen recipe inputs314/outputs7 and controller114 remain unchanged. Formal dataset/tokenizer/release/order inputs must not be retokenized or rebound for cleanup.

Use `/opt/yuformer-torchtitan/bin/python`3.12 for CPU audits with CUDA_VISIBLE_DEVICES=''. DefaultPython3.10 lacks hashlib.file_digest. Do not install dependencies in the live environment. Existing source-bound fullCPU suites and GPU qualifications remain valid; rerun only for relevant changes/failures.

## Next review and repository maintenance

Next review 2026-12-05T00:46:12.619001+00:00. CPU-only source `/opt/yuformer-build/review_pretrain_every12h_20261118_v3.py`. Run once when due, inspect real exceptions/domain regression, report briefly, then sleep returned wait_ms. Do not restart a full12h countdown after user input; calculate remaining time from `data/health/assistant-monitoring-cadence.json`. V3 requires actual original process startup times and full history, intentionally requests manual review at a phase/attempt change.

After a completed review, prefer `GH_CONFIG_DIR=/opt/yuformer-build/github-auth-yuhaoyan04 YUFORMER_GH_CLI=/opt/yuformer-build/github-cli-2.105.0/gh CUDA_VISIBLE_DEVICES='' /opt/yuformer-torchtitan/bin/python tools/maintain_pretrain_repository.py --publish`. It exports/plots/updates the handoff/audits/commits/pushes and verifies remote SHA with no training mutation. For attention, first investigate and append the current timestamp to the incident/followup record, then provide `--observation-note docs/engineering/INCIDENTS.md` and explicit `--include-path` values for reviewed case files. Unexpected source changes require manual review and explicit inclusion; do not pass broad extra paths. See docs/engineering/REPOSITORY_MAINTENANCE.md. Separate exporter/plot/audit commands remain available. GitHub publication is unblocked: the user completed official device authorization as yuhaoyan04; first snapshot b41084f4d14565b1449f59f482d63c507ea12b8b was pushed and remote main independently verified at2026-11-23T04:46:22.980598+00:00. Public receipt: report/metrics/repository_publication_20261123.json. This repository has an HTTPS origin.pushurl and a repository-local credential helper using /opt/yuformer-build/github-cli-2.105.0/gh with isolated GH_CONFIG_DIR=/opt/yuformer-build/github-auth-yuhaoyan04 (directory700, credential file600). No global Git config, SSH identity or chat connector account was changed. Use normal non-force git push origin main, then verify remote SHA. Current publication details and initial bundle are recorded in data/health/repository-publication-20261123.json. Do not expose credential contents or overwrite unknown remote changes.

Cleanup20261123 removed961files/13,661,559,135bytes from52obsolete caches/retired pre-calibration canary directories.391frozen dependencies unchanged; machine proof `report/metrics/cleanup_dependency_verification.json`, manifest `report/metrics/cleanup_20261123.json`. Training/weights/token streams/active releases untouched. Avoid broad deletion of data/ or all historical configs. Historical failure cases and referenced fixtures have a retention purpose.

Current docs: `report/TECHNICAL_REPORT.md`, `report/metrics/README.md`, `docs/engineering/PLAYBOOK.md`, `docs/engineering/INCIDENTS.md`, `docs/engineering/REPOSITORY_MAINTENANCE.md`. Registry has44historical+24recent cases; append new facts with evidence and unresolved causes, do not invent completed SFT/RL results. User wants transferable full-pipeline engineering experience across future projects.


### 2026-11-23T12:51:56.040119+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual64800steps/271,790,899,200labels/phasestable/loss2.29423/TPS48624. 259nativecontrolreceipts250..64750 independentlyverified;6482LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[60000, 62000, 64000],latestaggregate2.305698395,change-0.11%,domainregressions{"validation_metrics/domain/code/loss": 0.17952900417330664, "validation_metrics/domain/math/loss": 0.11231479107300935, "validation_metrics/domain/multilingual/loss": 0.04669020355232423};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.9400days/remaining23.8378days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261123T1246.json`,SHA97153ff0415437cd95f34e3b2d879f0796e1d97ae7d56da29ef4806d5c04edaa;report `report/PRETRAIN_HALF_DAY_REVIEW_20261123T1246.md`. Next2026-11-24T00:46:12.619001+00:00,no pollingbetween.


### 2026-11-24T00:46:27.565310+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual68780steps/288,484,229,120labels/phasestable/loss2.32859/TPS48621. 275nativecontrolreceipts250..68750 independentlyverified;6880LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[64000, 66000, 68000],latestaggregate2.292660475,change-0.57%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.8863days/remaining23.2876days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261124T0046.json`,SHA40b51f5b767a96286e4bdf7d6ecd49f0d5019b4c96667a5e7671f8f4f3737447;report `report/PRETRAIN_HALF_DAY_REVIEW_20261124T0046.md`. Next2026-11-24T12:46:12.619001+00:00,no pollingbetween.


### 2026-11-24T12:47:05.469873+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual72780steps/305,261,445,120labels/phasestable/loss2.3427/TPS48506. 291nativecontrolreceipts250..72750 independentlyverified;7280LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[68000, 70000, 72000],latestaggregate2.287684441,change-0.22%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.8430days/remaining22.7442days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261124T1246.json`,SHAab8927c6f9bbc254b78c8d6bf8fade41f6cd2901acdd8e5ec0874c08f1e6d7a1;report `report/PRETRAIN_HALF_DAY_REVIEW_20261124T1246.md`. Next2026-11-25T00:46:12.619001+00:00,no pollingbetween.


### 2026-11-25T00:46:29.843851+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual76760steps/321,954,775,040labels/phasestable/loss2.33865/TPS48527. 307nativecontrolreceipts250..76750 independentlyverified;7678LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[72000, 74000, 76000],latestaggregate2.281638384,change-0.26%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.8508days/remaining22.2523days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261125T0046.json`,SHA78149b64cfb32c15ddc227488581f38b5f34869b50c8e8b846a646c08dd90b8e;report `report/PRETRAIN_HALF_DAY_REVIEW_20261125T0046.md`. Next2026-11-25T12:46:12.619001+00:00,no pollingbetween.


### 2026-11-25T12:46:37.393748+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual80760steps/338,731,991,040labels/phasestable/loss2.25622/TPS48377. 323nativecontrolreceipts250..80750 independentlyverified;8078LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[76000, 78000, 80000],latestaggregate2.278514385,change-0.14%,domainregressions{"validation_metrics/domain/multilingual/loss": 0.8671031254352535};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.7362days/remaining21.6377days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261125T1246.json`,SHAaa034dd7657862ae04d8c806a26fca51c28b7176a2c9a4bbd315d117460533a6;report `report/PRETRAIN_HALF_DAY_REVIEW_20261125T1246.md`. Next2026-11-26T00:46:12.619001+00:00,no pollingbetween.


### 2026-11-26T00:46:28.827005+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual84760steps/355,509,207,040labels/phasestable/loss2.28012/TPS47894. 339nativecontrolreceipts250..84750 independentlyverified;8478LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[80000, 82000, 84000],latestaggregate2.273166895,change-0.23%,domainregressions{"validation_metrics/domain/books/loss": 0.0595506593523476, "validation_metrics/domain/code/loss": 0.3622287703848759};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.6865days/remaining21.0879days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261126T0046.json`,SHA2df09b9b44d38c4b9bfeaee2bac0c5294664efd9f4d87bad72d768e36ecad871;report `report/PRETRAIN_HALF_DAY_REVIEW_20261126T0046.md`. Next2026-11-26T12:46:12.619001+00:00,no pollingbetween.


### 2026-11-26T12:46:44.410020+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual88740steps/372,202,536,960labels/phasestable/loss2.26952/TPS48456. 355nativecontrolreceipts250..88750 independentlyverified;8876LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[84000, 86000, 88000],latestaggregate2.266660929,change-0.29%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.6245days/remaining20.5259days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261126T1246.json`,SHA11fecff43c788bc9661bdb7f09d6daec26101e5bd8fc9c051d57fda5379c45d8;report `report/PRETRAIN_HALF_DAY_REVIEW_20261126T1246.md`. Next2026-11-27T00:46:12.619001+00:00,no pollingbetween.


### 2026-11-27T00:46:29.572923+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual92740steps/388,979,752,960labels/phasestable/loss2.26414/TPS48055. 370nativecontrolreceipts250..92500 independentlyverified;9276LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[88000, 90000, 92000],latestaggregate2.264391184,change-0.10%,domainregressions{"validation_metrics/domain/code/loss": 0.15587173881770333, "validation_metrics/domain/multilingual/loss": 0.0042214927833184035};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.5677days/remaining19.9690days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261127T0046.json`,SHAbade74656697faa0800161ef66355a5e088f1f657f1aba62bc68368422f6406c;report `report/PRETRAIN_HALF_DAY_REVIEW_20261127T0046.md`. Next2026-11-27T12:46:12.619001+00:00,no pollingbetween.


### 2026-11-27T13:14:47.643807+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual96880steps/406,344,171,520labels/phasestable/loss2.29189/TPS48521. 387nativecontrolreceipts250..96750 independentlyverified;9690LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[92000, 94000, 96000],latestaggregate2.260527849,change-0.17%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.5363days/remaining19.4181days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261127T1246.json`,SHA00c0fa45cad5cbedef48c3db17d472235cf9fa28c7bfa79211c7001bf2dd7a02;report `report/PRETRAIN_HALF_DAY_REVIEW_20261127T1246.md`. Next2026-11-28T00:46:12.619001+00:00,no pollingbetween.


### 2026-11-28T00:46:34.221772+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual100720steps/422,450,298,880labels/phasestable/loss2.31/TPS47186. 402nativecontrolreceipts250..100500 independentlyverified;10074LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[96000, 98000, 100000],latestaggregate2.255627871,change-0.22%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.4782days/remaining18.8795days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261128T0046.json`,SHA6ec2baaa80eac3bd2b78aecdec6fa59460eb553a1dba99766e3c4b32983e7517;report `report/PRETRAIN_HALF_DAY_REVIEW_20261128T0046.md`. Next2026-11-28T12:46:12.619001+00:00,no pollingbetween.


### 2026-11-28T12:46:35.050561+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual104700steps/439,143,628,800labels/phasestable/loss2.32981/TPS48485. 418nativecontrolreceipts250..104500 independentlyverified;10472LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[100000, 102000, 104000],latestaggregate2.252658606,change-0.13%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.4524days/remaining18.3538days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261128T1246.json`,SHA2e13028c77e8775fbc2a97db0ce0de8dcafdb78fa435a25bd3b8982830063397;report `report/PRETRAIN_HALF_DAY_REVIEW_20261128T1246.md`. Next2026-11-29T00:46:12.619001+00:00,no pollingbetween.


### 2026-11-29T00:46:27.907831+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual108700steps/455,920,844,800labels/phasestable/loss2.25349/TPS48301. 434nativecontrolreceipts250..108500 independentlyverified;10872LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[104000, 106000, 108000],latestaggregate2.250511646,change-0.10%,domainregressions{"validation_metrics/domain/code/loss": 0.031040560925377214};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.3876days/remaining17.7890days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261129T0046.json`,SHA8f127c3e01b1ef53ed1cffc26faf0f1e00d94b8c483d51b16a22d3a6bc491156;report `report/PRETRAIN_HALF_DAY_REVIEW_20261129T0046.md`. Next2026-11-29T12:46:12.619001+00:00,no pollingbetween.


### 2026-11-29T12:46:34.080447+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual112700steps/472,698,060,800labels/phasestable/loss2.22707/TPS48507. 450nativecontrolreceipts250..112500 independentlyverified;11272LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[108000, 110000, 112000],latestaggregate2.248996496,change-0.07%,domainregressions{"validation_metrics/domain/multilingual/loss": 0.5466908214767363};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.3221days/remaining17.2236days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261129T1246.json`,SHAeab9f96d9cd6c7dad83417bd1101fc12a9a88216fe88bd6215cdce66d6a5ca9e;report `report/PRETRAIN_HALF_DAY_REVIEW_20261129T1246.md`. Next2026-11-30T00:46:12.619001+00:00,no pollingbetween.


### 2026-11-30T00:46:30.050970+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual116680steps/489,391,390,720labels/phasestable/loss2.27696/TPS48470. 466nativecontrolreceipts250..116500 independentlyverified;11670LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[112000, 114000, 116000],latestaggregate2.243932009,change-0.23%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.2546days/remaining16.6559days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261130T0046.json`,SHAca456d4dc7c19af8f9963b15f2e709f001dd59a0f521a0c2a555e9c0b434faaf;report `report/PRETRAIN_HALF_DAY_REVIEW_20261130T0046.md`. Next2026-11-30T12:46:12.619001+00:00,no pollingbetween.


### 2026-11-30T12:46:27.623783+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual120680steps/506,168,606,720labels/phasestable/loss2.28172/TPS48506. 482nativecontrolreceipts250..120500 independentlyverified;12070LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[116000, 118000, 120000],latestaggregate2.242680550,change-0.06%,domainregressions{"validation_metrics/domain/academic/loss": 0.04316702152573626, "validation_metrics/domain/code/loss": 0.014047092235180969, "validation_metrics/domain/multilingual/loss": 0.21548708914225223};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.1915days/remaining16.0929days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261130T1246.json`,SHAc22ee1c94a76837266d1428a859c2038761ae1dcdc0228ad94869cf67d78d0fc;report `report/PRETRAIN_HALF_DAY_REVIEW_20261130T1246.md`. Next2026-12-01T00:46:12.619001+00:00,no pollingbetween.

## Additional user-requested quality audit2026-11-30

See report/INDUSTRY_TRAINING_QUALITY_COMPARISON_20261130.md and P019OPEN_EVALUATION_COVERAGE_GAP. Actual fixedheldout120000CE2.24268055/PPL9.41854, all9domains improve vs100000. Sparse stable log7sigma proxy4498points: loss0flags,gradient8flags, including preclip2.1612/1.6015 at78660/100640; nextloggednorms normal, cause unknown. Public downstream and per-document CI remain unmeasured; independent baseline100000/candidate120000native evaluation plan is specification only. No GPU work scheduled or launched, no change to frozen capability gate. Original monitoring cadence unchanged.


### 2026-12-01T00:47:22.110502+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual124680steps/522,945,822,720labels/phasestable/loss2.26879/TPS47867. 498nativecontrolreceipts250..124500 independentlyverified;12470LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[120000, 122000, 124000],latestaggregate2.241186857,change-0.07%,domainregressions{"validation_metrics/domain/code/loss": 0.046285305793158926, "validation_metrics/domain/math/loss": 0.35898915648082674, "validation_metrics/domain/qa/loss": 0.06093119699430716};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.1180days/remaining15.5189days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261201T0046.json`,SHA381b0135a514b30e324bbdc774b4e391ef996b63fb0c9f688b1cb22700d5995d;report `report/PRETRAIN_HALF_DAY_REVIEW_20261201T0046.md`. Next2026-12-01T12:46:12.619001+00:00,no pollingbetween.


### 2026-12-01T12:46:31.094903+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual128660steps/539,639,152,640labels/phasestable/loss2.26639/TPS48502. 514nativecontrolreceipts250..128500 independentlyverified;12868LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[124000, 126000, 128000],latestaggregate2.240053654,change-0.05%,domainregressions{"validation_metrics/domain/books/loss": 0.15375463280344892, "validation_metrics/domain/chinese/loss": 0.13656006710180968, "validation_metrics/domain/code/loss": 0.014361989255928798};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.0685days/remaining14.9701days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261201T1246.json`,SHAc1de0f7d93693e2c7d2c754c549780844685bfc65d2f2c8e66c5a9ac70bb80b3;report `report/PRETRAIN_HALF_DAY_REVIEW_20261201T1246.md`. Next2026-12-02T00:46:12.619001+00:00,no pollingbetween.


### 2026-12-02T00:46:33.476336+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual132660steps/556,416,368,640labels/phasestable/loss2.28033/TPS48135. 530nativecontrolreceipts250..132500 independentlyverified;13268LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[128000, 130000, 132000],latestaggregate2.235051632,change-0.22%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast31.0089days/remaining14.4102days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261202T0046.json`,SHAcc5068f965120d156fd6a21894f60301dadb86dd18e9330fd0d6b51180a9433e;report `report/PRETRAIN_HALF_DAY_REVIEW_20261202T0046.md`. Next2026-12-02T12:46:12.619001+00:00,no pollingbetween.


### 2026-12-02T12:46:40.588249+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual136660steps/573,193,584,640labels/phasestable/loss2.2461/TPS48629. 546nativecontrolreceipts250..136500 independentlyverified;13668LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[132000, 134000, 136000],latestaggregate2.233671427,change-0.06%,domainregressions{"validation_metrics/domain/encyclopedia/loss": 0.03391718048768588};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.9490days/remaining13.8502days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261202T1246.json`,SHAac943dc445ed6f834a233c509a7012785207426ed9b0a57489b3d0e6716d106b;report `report/PRETRAIN_HALF_DAY_REVIEW_20261202T1246.md`. Next2026-12-03T00:46:12.619001+00:00,no pollingbetween.


### 2026-12-03T00:46:34.180654+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual140660steps/589,970,800,640labels/phasestable/loss2.29708/TPS48033. 562nativecontrolreceipts250..140500 independentlyverified;14068LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[136000, 138000, 140000],latestaggregate2.230554104,change-0.14%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.8836days/remaining13.2850days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261203T0046.json`,SHA0e46be9aa9a81c44f455787e896f30b13c3d3d275b19ca7004540635cd919ff3;report `report/PRETRAIN_HALF_DAY_REVIEW_20261203T0046.md`. Next2026-12-03T12:46:12.619001+00:00,no pollingbetween.


### 2026-12-03T12:46:41.519398+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual144640steps/606,664,130,560labels/phasestable/loss2.24023/TPS48442. 578nativecontrolreceipts250..144500 independentlyverified;14466LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[140000, 142000, 144000],latestaggregate2.230868816,change+0.01%,domainregressions{"validation_metrics/domain/books/loss": 0.04478732074983949, "validation_metrics/domain/code/loss": 0.027171179782747856, "validation_metrics/domain/encyclopedia/loss": 0.04935465991551258, "validation_metrics/domain/multilingual/loss": 0.3650091549992407};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.8578days/remaining12.7590days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261203T1246.json`,SHAb0a3cf0b62cbaa1ffd8af622c997776f0cba5f6d4befca58e91f6814d4d52776;report `report/PRETRAIN_HALF_DAY_REVIEW_20261203T1246.md`. Next2026-12-04T00:46:12.619001+00:00,no pollingbetween.


### 2026-12-04T00:46:39.544154+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual148640steps/623,441,346,560labels/phasestable/loss2.24875/TPS47639. 594nativecontrolreceipts250..148500 independentlyverified;14866LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[144000, 146000, 148000],latestaggregate2.229172707,change-0.08%,domainregressions{"validation_metrics/domain/books/loss": 0.02360763048889769, "validation_metrics/domain/code/loss": 0.14333262583727802, "validation_metrics/domain/encyclopedia/loss": 0.030509510917742233};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.7886days/remaining12.1898days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261204T0046.json`,SHAdc7b60afc76259affe55fc0de2b9b866b16b5a4e4eb59ae5416f63dafabf5689;report `report/PRETRAIN_HALF_DAY_REVIEW_20261204T0046.md`. Next2026-12-04T12:46:12.619001+00:00,no pollingbetween.

## Active parallel posttrain preparation2026-12-04

User authorized data downloads/governance, SFT framework and industrial RL design/implementation while original eightGPUpretrain continues. See report/POSTTRAIN_PREPARATION_STATUS_20261204.md and rl/docs/INDUSTRIAL_PLAN_20261204.md. All new workers CVDempty/nice15, max4sourcejobs/RSS8GiB each. Source orchestrator PID1040036 and data/posttrain/prepared-20261204-v1/orchestrator_status.json. Do not edit its pinned worker/orchestrator/governance sources while live; stop affected source after preserving snapshot and create a new attempt on a real fix.

Acquisition main data/posttrain/preparation-20261204-v1:60/67 verified,7Infinity401; original statusINCOMPLETE. Addon chinese-addon-20261204-v1:4/4verified. Optional userHFaccess question pending, not a blocker for accessible sources. CPU source pipeline10cohorts includes openthoughts-v2; oldopenthoughts attempt aborted and archived for marker fix. Global dedup/decontamination/quality merge and production release still pending; do not publish source-internal candidates as final high-quality release. Raw selectedOpenR1data93733rows, not220k by name.

44SFT/RLCPUtests pass, tiny real-sourceSFT20updates/exactnextupdateresume and tinyYuFormerGRPO80updates pass; no productionSFT/RL launched. Raw experimental receipts underdata/posttrain/qualifications, lightweightreport/metrics copies. RLbackend.lock isBLOCKEDdue upstreamTorch2.11/cu130/SGLang.512 mismatch; no liveenv/driver changes. NativeKVcachedCPUparity and Pythonnamespace/seccompgrader tests passed, productionGPU/nativehandoff/throughput/distributedresume still pending. Continue pretrain review at cadence file due, even while implementing posttraining.

## Posttrain increment2026-12-04~09UTC

62CPUtests pass. New independentTorchTitanSFT candidate/model/loader/validator/config and binarypackcursor qualified at CPUmechanism scope; FlexCPUforward only, GPUbackward/8GPUresume pending. APPS5000+MBPP464 actual gold/negative controls yield701local candidates/4763review; upstreamMBPPvalidationheldout, globalmerge still required. GlobalmergePID1045145 active at data/posttrain/global-20261204-v1; do not edit merge_posttrain_corpus.py/global_corpus.py/decontamination.py while live. Codegold initialattempt complete, source version still retained. TACOtrain/test downloads independent; support/calibration pending. P026known-wrapper question reservation remains mandatory before finalrelease. No formalSFT/RL orGPUusage. Originalpretrain review still due2026-12-04T12:46:12.619001+00:00.

## Active posttrain engineering~2026-12-04T10:25UTC (unpublished increment)

Latest published local/remote main0bf2a13b80cde73ad1ec69eb12b8b939a5d30ffb, state remote SHA verified. Many newer posttrain files currently uncommitted: question_reservation/canonical_benchmarks/curation/global shuffle reader/materializer; native two-rank SFT CPU qualification; real multiworker online GRPO. Do not lose these changes. Root activepretrain still sameattempt, 391frozen source deps were independently unchanged before0bf publish. Next12hreview remains12:46:12.619001UTC.

Active data jobs: globalmergePID1045145 at data/posttrain/global-20261204-v1 (10:20~1.217M input unique records; planned2.565M), TACOgoldPID1449670 at data/posttrain/taco-reward-prepared-20261204-v1 (~2210/25443 rows,294localcandidates at10:20). Do not edit live merge_posttrain_corpus.py/global_corpus.py/decontamination.py, or prepare_code_rewards.py/verifiers.py/python_sandbox.py/prepare_posttrain_corpus.py while respective workers live. Both jobs CUDAhidden/nice15, original training untouched. Source workers10complete. CodeAPPS/MBPPinitial5464rows/701candidates complete, sourceimplementation archived before addingTACO. TACOallraw train/test assets downloaded andverified.

Taskreservation rosterdata/posttrain/question-reservations-20261204-v2 complete:58282source rows,1Codeforcesunreservable review,52063canonical tasks/6218aliases; JSONL107976738bytes SHA67858a315aad7a61dbf67d940bfe12abc7a6f80e73c3ed90d03e81189f3c4e11. v1builder failed on that short description, failuremanifest/log/sourceSHA preserved. Rare64charanchor index verifies fullquestion and capsnormalizedbytes512MiB; no fullquestion trie. DAPOunique17398all wrappers recognized. FinalcrossSFTwholepoolscan pendingcuration. Newcuration plan/script/config built and syntheticintegrationtested; NOTLAUNCHED untilglobalpool complete. Addsrawtaskreservation incl teacheranswerexamples,11benchmark full/short8char/delimiter scans, literalintegerchecks/PythonASTsyntax, sourcecaps(995Kmax), v2schema, independentselection/shufflehashes with K-waymerge required beforepack. Scratch shouldbe local/opt/yuformer-posttrain-scratch, NOTsharedNFS. Curation audit+pipelineorchestrator still need finish; no finalrelease issued. Need include8Kpack materialization afterindependentpoolaudit. Long32Kshortreplay stillfuturegate, notsilentlyqualified.

SFT independentTorchTitancandidate typedmodel/loader/validator/runtime/config was published0bf. New Gloo/DDPtwoCPUrank qualified globaltokenobjective delta4.6566e-10 and nativeDCPresume nextupdatedelta0/allTorchPythonNumPyRNGexact. Permanentfirstreceipt data/posttrain/qualifications/sft-native-distributed-cpu-20261204-v1/qualification.json; currentqualifier nowalsoincludesactualTorchTitanLRscheduler, per-moduletest running. Need newpermanentv2receipt aftertests; FSDP2/NCCL/GPUasyncSIGKILL NOTqualified.

NativeonlineGRPO: old60updates/2workers strictlag0 generated292stalegroups, multitaskaccuracy25%near chance. Changed toper-versiongenerationcredits+2groups/update+batchedatomicqueuefence+globaltoken-normalizedgradientaccum; 60updatev2 discards0stale, workerACKversion60, same multitask18.75%near chance (NOTcapabilitypass). Positiveconstantclasscontrol improvesprobability.2402428→.6386356,60updates,0stale. Receiptsdata/posttrain/qualifications/async-native-grpo-cpu-20261204-v2.json andonline-grpo-positive-control-cpu-20261204-v2.json. Current targetedRLtests14pass (includingvariablelengthglobalobjective). Newshared generationprefix/parser roundtrip finaltokenizer SFTpassed. DurableRLcheckpoint/fullGPUasynclag>0 stillpending. Qualsource snapshots preserved outsideGit bySHA.

User requested HF网页登录. No localUI/browsertools/display, butinstalledhuggingface_hub1.33supports officialdevicebrowserflow. InitialCLI failedmissingSOCKSio; isolatedloginprocess removesSOCKSproxy envonly, noactiveenvinstalls. HF_HOME=/opt/yuformer-build/huggingface-posttrain-auth(700,umask077),noGitcredentialwrite. Priorbrowsercode expired after300s; session49666 ended. CURRENTASYNCQUESTION asksuser“刷新授权码”whenbrowserready orcontinuepublic. NOAUTHYET, do notprint/readtokens intochat. Uponreadyreply generatefresh hf auth login --formatagent inisolatedenv(removetokenenv+SOCKSproxies,HF_ENDPOINTofficial) andrelaycodeimmediately; afterreplyverifywhoami/access anddatasetconditionsuseraccept. Downloadermodifiedsupportsget_token onlyexplicitHFenv, onlyHFhostbearer, stripsauthonredirect, cacheSHAreceiptcheck andquarantinescorruptcompletepartials;3CPUtestsPASS. No gateddownloadlaunched. NewauthorizedInfinityattempt mustpreserveoriginal60/67INCOMPLETE andfetchonly7missingpinnedfiles intoindependentattempt.

Isolatedposttraindata deps /opt/yuformer-posttrain-data-deps now alsojsonschema4.26.0/attrs26.1.0/specifications2025.9.1/referencing.37/rpds2026.9.1/typing_extensions4.16.0, actualwheelSHAaddeddata_environment.lock. InstallerhadimplicitNGCextraindexretrywarnings butcompleted; activepretrainenvunchanged. FuturepipisolatedcommandsusePIP_CONFIG_FILE=/dev/null toavoidunneededindextimeouts. FullCPU suite lastpublished62; newtargetedtestsallpassing, needfreshfullsuite+receipt beforepublishingnextincrement. Publicreports/incidentledgerstillneed refresh for allnewwork (P026fullSFTscanpending, newonlinewaste/backpressure androster/authfailures; reuseP001hashbiaslesson). Maintainrepo helper cannot publish dirtyunexpectedposttrain files; finishmanualmilestonecommit/push before12:46review ifpossible. No subagents authorized orused.

## Posttrain checkpoint2026-12-04T11:05UTC

Fresh88CPUtests/24.16s pass, sourcepinnedreceiptv3 storeddata/posttrain/qualifications andreport/metrics. CPU pipeline launchedPID4174520 state data/posttrain/cpu-pipeline-20261204-v1, waitscompleteglobalpool thencuration/audit/8K train-val-testpacks. ALLsft/src +curation/audit/materializer/config/schema sourcepinned; DO NOT hotedit whilelive. GlobalPID1045145 andTACO1449670 stillactive. Native2rankCPU DCPV2 permanentreceipt includesactualLRscheduler restored; nextupdatedelta0, serialobjective4.6566e-10. OnlineGRPOv2 andpositivecontrolv2 publishedlightcopies; noGPU/RLdurablecheckpointqualified. CurrentHFdevicequestion stillpending, oldcodeexpired; nogatedaccess. Nextpretrainfullreview unchanged12:46:12.619001UTC.

11:20UTC online geometry followup: sourceonline_training.py andtestonly modified after4a46913 to rejectfractional/bool geometry. Originale83d9806...source archivedoutsideGit; priorv2online60update receipts retainhistoricalidentity. Wronginitialcapacity-deadlock suspicion disproved: asyncio.Queue capacitycountsqueuednotleased; removedunneededrestriction, actualcapacity1/groups_per_update2 finishes3updates. Targeted6testsPASS3.15s. Freshbroadtests running beforefollowupcommit; pipelineSFTsourcepins untouched. Gitmain4a469134672127566334e36b22b09b5107bb4c90 remoteverified andstateupdatedremote_verified_commit. HFrefreshquestionstillpending; noauth.

## 2026-12-04T11:52UTC — P031 admission refinement and pipelineV2

Globalpool finished11:30:12,2464780actualsourceunique rows (earlier2.565Mestimateincorrect); no trainingrelease. Originalpipeline4174520 waitedrawmemory32GiB, nochildrenstarted; stoppedSIGTERMwithfailurestatus/source7739f550...andconfigSHA snapshot retained. Realv1cgroup limit1949999996928,usage1930140897280,raw19859099648,cleaninactive244060934144 bytes,oom_kill0/failcnt4. Newpolicycredits min(cleaninactive/4,16GiB), keepsraw16GiB+effective32GiB; noactivecache/shmem/dirtycredit,no kernelcacheeviction. P031documentsactualguardstall, notOOMincident. V2ownerPID1000099 state data/posttrain/cpu-pipeline-20261204-v2, configs/posttrain_cpu_pipeline_v2.json (v1configremovedfromcurrenttreeafterSHAarchive). AllSFTsrc/consumer/config sourcespinnedagain; do nothotedit untilownerstopped/replaced. Fresh96CPUtests24.48spass,v5receipt. Nextpretrainreview12:46:12.619001UTCunchanged, originalrunmustnotrestart.


### 2026-12-04T12:46:41.290133+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual152620steps/640,134,676,480labels/phasestable/loss2.28495/TPS48483. 610nativecontrolreceipts250..152500 independentlyverified;15264LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[148000, 150000, 152000],latestaggregate2.227047682,change-0.10%,domainregressions{"validation_metrics/domain/multilingual/loss": 0.03044507209781777, "validation_metrics/domain/qa/loss": 0.0016029400680794836};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.7393days/remaining11.6405days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261204T1246.json`,SHAad567b1a5b5ad8efabfd68fca48473aedda8e0f8cea986616f641c2cbbecfa1f;report `report/PRETRAIN_HALF_DAY_REVIEW_20261204T1246.md`. Next2026-12-05T00:46:12.619001+00:00,no pollingbetween.

## 2026-12-04T13:42UTC posttrain milestone and next work

Latestremoteverified28b914707ab2da85e60dfe10dcf8197960f370f9; freshreview152620/640134676480 stable, CE2.227047682,multilingual+.030445%/qa+.001603%vs148000 attention preserved. Nextfullpretrainreview2026-12-05T00:46:12.619001UTC. No restart/GPUposttrain.

Curator1000158 completed13:18 with2470244inputs,995000SFTtrain/16940RLtrain andheldouts. Sourcecapsallfilled; sourceChinese145000rows but13,987,317targets only1.4143%8K/.95385%all. TotalSFT1,668,155,548serialized/1,466,407,054assistanttokens; packingmustfullreencode. At13:31V2owner waitedraw~12GB evenaftercuratorgone. Keptpolicy: verifiedcompletedworker0, onlyper-filefsync+DONTNEEDon/opt/yuformer-posttrain-scratch/cpu-pipeline-20261204-v2/selection/candidate_selection.sqlite(18,463,838,208bytes), filekept/statunchanged. cgroupusage1937853763584→1918987018240 includesconcurrentwork;failcnt4/oomkill0unchanged. Receiptdata/posttrain/cpu-pipeline-20261204-v2/completed_scratch_cache_advice.json. AuditPID3142211 nowruns; wholeSFTsrc/curation/audit/materializer remainsbounduntilownercompletes. Next8Kpacktrain/val/testautomaticmax2, semantic/nearreviewandtokenmix/32KreplayNOTqualified. Limitedcontentreview5complete/2unreviewedrecords only, storedreport/metrics; not qualityrate.

LongWriteraddon downloaded2/2 verified149,217,838bytes, pinnedzai-org/LongWriter-6k0db15c0624f19d63e2efe1021595af933cc5b6ccApache2. Newconfigposttrain_longwriter_addon_v1.json haspurpose tag sft_long_bilingual; futurequalifiedadapter mustmapcanonicaluse=sft_bilingual andretainoriginaltag. DO NOTeditlivegovernance/sourceworkers. No longwritersourcepreparedyet. LongAlignHFcardlicensenull; no assumptionfromcodeApache, notdownloaded. HFofficialdevicequestionstillpending, priorcodeexpired noauth; donotrefreshuntiluserready.

## 2026-12-04T13:55UTC checkpoint

Latestremote58400add1e1e18be89862007ce3b6f0983f46ddc verified,state remote_verified_commitupdated. Source100CPUtests25.05spassed, fullnewreceiptv6 underdata/posttrain/qualifications andreport/metrics; prior96/v5historical. Newprepare_longwriter_addon.py standaloneadapter (doesnoteditsharedgovernance/prepare) tested4casesinclendtoendNaNmetadata/duplicate/counterconservation/schema. NowPID3629796 state data/posttrain/longwriter-prepared-20261204-v1. DO NOTeditthisscript or itswholeSFTsrc/baseprepare closurewhilelive. Actualall6000expectedsource stillprocessing, no globaladmission. Purposealiascanonicalizedsft_bilingualandoriginaltagretained, over32kreviewnoforcetruncate.

Candidatecontractaudit1018347rowspassed13:47:15; publiccopyreport/metrics/posttrain_candidate_contract_audit_20261204_v1.json. P026specificwrapper/fullbodypolicybugfixedwithactualscan; broadsemantic/paraphraseheldseparatelyOPEN. V2owner1000099 tasks:curation/audit/8Ktest/8KvalidationPASS,8KtrainRUNNING. KeepallSFTsrc/consumer/config/schema pinned. Nextwhenallpacksfinishinspectactualmanifesttoken/label/mix totals, thenplannewtoken-balanced/longwriter/replaycandidate ratherthantrainoneepochunbalancedrawpool. TACO1449670continuesgoldcalibration, sixpinnedsources nothotedited. NoGPUposttrain. HFdevicequestionstillpendingnoauth, waituserreadybeforefresh5mincode; latestpretrainreview12:46done/published28b9147, next2026-12-05T00:46:12.619001UTC.

## 2026-12-04T14:24UTC — P032 actual repair/recovery

Remote195971b8ccf8a224fc0b8bbc5e2c7162a56d0c04 verified; repositorypublicationstate remote_verified_commitmatches. Currentuncommittedincrement: LongWriter source_qualitywrapper+1newtest (101fullCPUtests26.08s,receiptv7); tools/recover_short_prompt_reviews.py andconfig/recoveryproofs; exporter/dynamicdocs/P032. LongWriter v1sourcea7f4029f7804cdbe1b791fa6c44f4e579090cdcc26cc6a7cd016adcbb8dc6e77archivedoutsideGit beforeeditingcompletedworker. SixvalidChinese shortrequests werepurelengthdrops. Newv2 PID3929167 completed14:11:53,5971candidate/22drop/7review(raw6000), prior3candidateoutputSHAunchanged. Newhelperonlysolelength→review,unsafeotherreasonsstilldrop. Legacy7sourcecensus1932(Opencoder3/Alpaca1374/BELLE555)recoveredbyPID3963810,complete14:18:48 withrawSHA/row replay+fullV1schema+countguards; REVIEWONLYneverpromote. Publicproofsreport/metrics/posttrain_short_prompt_*.json.

Sharedgovernance.qualitystillhasoldlengthdrop; DO NOT hotedit whileTACO/importedbaseprepareor8Kpacksourceclosureslive. Nextsafe-windowmigration mustchangecentralrule+tests, keepnewreviewsemanticsandexplicitqualityadmission; recoveredshortSFTnotautomaticallytrainingeligible. Baselinecurationmain still995000SFTtrain/16940RLtrain, audit1018347PASS, semantic/near/tokenmixture/32Kreplay/GPUgatesOPEN. Main8KtrainpackwasRUNNING14:13, val/testPASS; inspectfinalreceiptnear14:30thencloseownerpinonlyifalltasksactualPASS. TACO1449670stillrunningremainingcodegold. AllGPUscontinueoriginalpretrain, nextfullreview00:46UTCDec5. HFdeviceflowpriorcodeexpired, pendinguserready, noauthsuccess.


## 2026-12-04T16:24UTC — HF access, full-pack audit and online recovery milestone

HF official OAuth verified as Yuhao04 with isolated HF_HOME=/opt/yuformer-build/huggingface-posttrain-auth (700, tokenfiles600; never print token). User confirmed dataset access; no new device code needed. Authorized Infinity attempt infinity-authorized-addon-20261204-v1 completed8/8 (7parquet+README),1235209015bytes at16:04:45; originalpreparation60/67 INCOMPLETE unchanged. prepare_infinity_addon.py PID2398391/startticks1161034668 now processes659808 rows. Pin exact wrapper/baseprepare + __init__/governance/packing/data_contract/schema and rawlock/tokenizer; do NOT edit these while running. New wrapper maps sole-length drop to review and validates every output schema/count before terminal status. Keep CC-BY-SA-4.0 attribution cohort; global decontamination/mix not yet done. TACO1449670 remains active, sharedquality migration pending.

Baseline CPU pipeline1000099 completed15:50:28 all5stages PASS, may now be unpinned except shared TACO/Infinity dependencies. Full binary independent audit train/validation/test PASS at data/posttrain/qualifications/packed-full-accounting-20261204-v1.json, publicreport/metrics/posttrain_packed_full_accounting_20261204_v1.json. Train956513records/171392packs/989018729targets/1185499659serialized,9padding-only packs,944targetmixwindows,84.4244%occupancy/70.4408%lossdensity. 8K mainChinese-source proxy1.4143%targets remains unbalanced; do not train this as a frozen recipe. Need Infinity/LongWriter global governance, broadersemantic review, token-balanced curriculum+32Kshortreplay, GPU gates.

Current onlineRL source includes online_checkpoint.py and periodic quiescent save. Permanentv2 CPU qualification passed exactstate/RNG/nextupdate delta0 and ownchild actualSIGKILL before/aftermarker, complete4→6actualcontinuation. Runtime freezes reward/prompt/config/reference/source identity. v4 protocol60updates/2workers/G8/2groups, stale0, syntheticaccuracy25→25%; positiveprob.240242779→.648940504, no natural-language claim. CPUfixedLR/lag0/no inflight only; nativeGPU and in-flight recovery open. qv9 had132 tests; newInfinity5/fullpack4 raise current141 tests. Firstv10 fullrun140pass/1MBPP review failure, detailedreason missing in originalassert; single+5directgoldcontrols passed, causeunknown. Addedassertmetadata; v11 complete141pass/53.82s. Do not erasev10 or claimcausalfix (P034). qv11lightcopy andsourcepins current.

Pretrain nextreview remains2026-12-05T00:46:12.619001UTC, no extraGPU probes/restarts; last12:46review152620steps/640.135Bstable/CE2.227047682 andP018smallmultilingual/qa rises retained. Keep sessionopen/lowtoken waits per user. No subagents. Before review finish manualposttrain commit/push so maintenancehelper has no unexpectedWIP.

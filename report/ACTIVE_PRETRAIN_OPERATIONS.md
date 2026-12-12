# Active pretrain operations

Updated 2026-12-09T13:01:09.830504+00:00. This file is the current handoff. Historical diaries were consolidated into `report/history/operations-consolidation-20261123/`; dated technical evidence remains in the report and incident registry.

## User instructions

- Keep the session open and monitor every12hours using interruptible clock.sleep, without continuous LLM polling. Background guards handle automatic heartbeats. Do not send a final answer merely because a review passes.
- Full 8GPU1.5166B pretrain is authorized and running. Budget966254395392labels includes4KWSD/16K/64K; whole-chain ceiling33days. Quantified small single-domain tradeoffs are accepted; data/numeric/recovery and future actual capability gates remain strict.
- On2026-11-23 the user explicitly authorized committing/pushing latest code, experimental metrics and reports to `git@github.com:yuhaoyan04/YuFormer.git` and deleting confirmed obsolete local artifacts. This supersedes old no-commit/no-push handoff notes. Do not force-push unknown remote changes.
- Do not spawn agents. Workspace is this inner `YuFormer` directory. Do not change live training dependencies or the locked environment.

## Current training and state

Latest complete review: 2026-12-09T12:46:12.833018+00:00, statusHALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION, step192520, 807,487,406,080labels, phasedecay. Regressed domains={'validation_metrics/domain/code/loss': 0.08264169689453649, 'validation_metrics/domain/multilingual/loss': 0.15073445007074415, 'validation_metrics/domain/web/loss': 0.26399727852948196}. Sameattempt/source/cursor/LR checks passed;770native control receipts and19254actual LR scalars rechecked. Forecast total30.177days, remaining6.079days. See report/PRETRAIN_HALF_DAY_REVIEW_20261209T1246.md and report/metrics/latest_pretrain_status.json for losses and reference steps. P016/P018 histories and unknown causes stay preserved; later lower points are not causal repairs. Domain census has explicit step coverage; see report/metrics/live_domain_window_census_*.json. It does not explain within-domain quality or validation changes. Fixed64samples/domain are point estimates; final capability remains unmeasured.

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

Next review 2026-12-10T00:46:12.619001+00:00. CPU-only source `/opt/yuformer-build/review_pretrain_every12h_20261118_v3.py`. Run once when due, inspect real exceptions/domain regression, report briefly, then sleep returned wait_ms. Do not restart a full12h countdown after user input; calculate remaining time from `data/health/assistant-monitoring-cadence.json`. V3 requires actual original process startup times and full history, intentionally requests manual review at a phase/attempt change.

After a completed review, prefer `GH_CONFIG_DIR=/opt/yuformer-build/github-auth-yuhaoyan04 YUFORMER_GH_CLI=/opt/yuformer-build/github-cli-2.105.0/gh CUDA_VISIBLE_DEVICES='' /opt/yuformer-torchtitan/bin/python tools/maintain_pretrain_repository.py --publish`. It exports/plots/updates the handoff/audits/commits/pushes and verifies remote SHA with no training mutation. For attention, first investigate and append the current timestamp to the incident/followup record, then provide `--observation-note docs/engineering/INCIDENTS.md` and explicit `--include-path` values for reviewed case files. Unexpected source changes require manual review and explicit inclusion; do not pass broad extra paths. See docs/engineering/REPOSITORY_MAINTENANCE.md. Separate exporter/plot/audit commands remain available. GitHub publication is unblocked: the user completed official device authorization as yuhaoyan04; first snapshot b41084f4d14565b1449f59f482d63c507ea12b8b was pushed and remote main independently verified at2026-11-23T04:46:22.980598+00:00. Public receipt: report/metrics/repository_publication_20261123.json. This repository has an HTTPS origin.pushurl and a repository-local credential helper using /opt/yuformer-build/github-cli-2.105.0/gh with isolated GH_CONFIG_DIR=/opt/yuformer-build/github-auth-yuhaoyan04 (directory700, credential file600). No global Git config, SSH identity or chat connector account was changed. Use normal non-force git push origin main, then verify remote SHA. Current publication details and initial bundle are recorded in data/health/repository-publication-20261123.json. Do not expose credential contents or overwrite unknown remote changes.

Cleanup20261123 removed961files/13,661,559,135bytes from52obsolete caches/retired pre-calibration canary directories.391frozen dependencies unchanged; machine proof `report/metrics/cleanup_dependency_verification.json`, manifest `report/metrics/cleanup_20261123.json`. Training/weights/token streams/active releases untouched. Avoid broad deletion of data/ or all historical configs. Historical failure cases and referenced fixtures have a retention purpose.

Current docs: `report/TECHNICAL_REPORT.md`, `report/metrics/README.md`, `docs/engineering/PLAYBOOK.md`, `docs/engineering/INCIDENTS.md`, `docs/engineering/REPOSITORY_MAINTENANCE.md`. Registry has44historical+67recent cases; append new facts with evidence and unresolved causes, do not invent completed SFT/RL results. User wants transferable full-pipeline engineering experience across future projects.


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


## 2026-12-04T17:12UTC — P035 heldout coverage and queued expanded candidate DAG

Current145SFT/RL CPU tests55.25spassed(v12) +separate6controller realCPUchild tests. Firstfullv10 140pass/1review failure retainedP034, causeunknown despitev11/v12fullpass. NoGPU posttrain. Latestremoteverifiedabdc9a9d755c271ae2b3c63c8e0b7dd1266be0a4, NEW uncommittedincrement since then: Infinitywrappervariants/newmetadata+benchmarkprofiles,13benchmark v2global/curationconfigs+controller, P035fullscan andprogressreport. Finishaudit/commit/push before00:46review.

0625 source2398391completed16:40:58 andzombie beforeeditingwrapper; oldSHA d9e9a306c62a776bc5573e293599d56b9e1e7669dbb492022b84dd5015d8c673 savedoutsideGit bySHA (alsoabdc9a9Gitversion).659808raw=654223candidate+5320drop+263review+2adapterreview;654486retaineduniqueoutputs fullschemaaudited. Allsource=Subjective, upstreamen641610/zh8077(1.224%), so not a successfulChinese-balancedsupplement. NewCore/Gencombined32/32downloadverified4,150,231,310bytes. ProfileentirefileswithbyteSHA: Core1483097rows/89233zh-cn/19upstreamsubsources; Gen1456927rows/306149zh/sourceSubjective. These are rowmetadata tags, not actual assistanttargettokens.

Newwrapper SHA1376970d8441e74de5c1fddcdad59a9bedc158a736e2860296623c059e6f854d CPUworker3387673(Core)/3387704(Gen), processes receipts include startticks andcommands; exactscript/baseprepare+init/governance/packing/data_contract/schema/tokenizer/rawlock pinned. DO NOTeditliveclosures. TACO1449670 originalalive; new read-only starttickadoptionreceipt taco-reward-prepared-20261204-v1.process-identity.json, no restart.

P035: original11benchmarkscope excludedMMLU/MMLU-Pro. Newreference7/7files have27960rows(MMLU15858incldev/val/test;MMLUPro12102). QuestionadapterCPUtestsadded. Readonlyentire49files/1018347selectedrecords additionalaudit finished17:05:59:11506conservativepolicyhits (11411SFTtrain/50RLtrain/45heldout), overlapJSONLSHA309d94aac52c0028c879151bcb889a7de8987e2a2803b4501345128988b00280. Fiveinitialhitsindependentlyreadfromoriginalparquet+curatedlines, fullnormalizedquestiontextpresenceconfirmed. This is not a claim all11506are semanticcontamination; allrequirequarantine/contextreview. Publicfullreceipt report/metrics/posttrain_additional_benchmark_audit_20261204_v1.json. Explicitreleaseblocker under data/posttrain/release_blockers/expanded-heldout-20261204-v1.json; OLDv1 packs cannottrain even thoughbinarygeometryauditPASS. Do not editimmutableoldstatus to fakepriorbroadercoverage.

NewtestedCPU DAG tools/run_posttrain_candidate_stages.py, config sft/configs/posttrain_extension_pipeline_v2.json, owner3684945/startticks1161387552, statedata/posttrain/extension-pipeline-20261204-v2/controller_status.json. Waitscomplete14sourcepreparations then globalmergeV2 with expandedreferences, waitsTACO thencurationV2 including13benchmarkcategories, thenindependent selectedpoolaudit. Eachstage actual0exit+expectedartifact+source/dependencySHAguard+raw16/effective32GiB; no automaticpack/GPU/release. FullALLsft/src+merge/curate/audit scripts+v2configs/schema+memorypolicy+controller pinned whilewaiting/running. Cannot hoteditthese! Ifnecessary stopowncontroller before firstchild andarchivefailure, or waitcomplete andnewattempt; neverstoppretrain. Source rowcaps inV2 remaincandidatescreeningONLY, notfinaltokenbalancedrecipe. Chineseassistantmix/semantic-nearreview/32Kreplay andGPUqualifications remainOPEN.

P031cachefollowup: newCPUlaunchraw~5.14GBdeferred. Closedlocal18.46GBscratchwasalreadyresident0; no blind repeatedadvice. Verifiedcompletedowners+noopenfds+nonintersection391protectedinodes, onlytwooldposttraintrainbinarypacksandfourcompleted0625JSONLs per-filefsync+DONTNEEDonNFS. fincorebeforeconfirmed~14GBresident, afterall0;filedev/inode/size/mtimeunchanged,filekept. usage1931706806272→1917509799936 includesconcurrency;rawsubsequently32.45GBadmittedbothnewsourceworkers. Receiptqualifications/completed-posttrain-cache-advice-20261204-v2.json/publiccopy. No systemdropcache/pretrainmmap/env/driver/source changes.

250/250uniqueupstreamrepo/revision/fileassetsverifiedcovered,0missing; attemptsum256/263 includes7historical401failuresnowcoveredbynewattemptandduplicateddocs. No new HFdevicecode needed; user confirmedaccessagain. HFcredentialsisolated neverprint. Nextpretrainfullreviewunchanged2026-12-05T00:46:12.619001UTC. Userwantskeepopen/lowtokenwaiting, nofrequentGPU/pretrainpolls. No subagents.


## 2026-12-04T18:24UTC — source variants complete and global V2 actually running

Bothsourceworkers ended/zombie: Core3387673 finalraw1483097=1478651candidate decisions+4242drop+203review+1adapterreview;285594exactnormalizeddialogueduplicates, unique1193058candidate/202review,1193260outputs fullyschemaaudited. Gen3387704 finalraw1456927=1447128candidate+7744drop+2053review+2adapterreview,1449181outputs schemaaudited, noexactduplicates. Allsource14parentsnowcomplete; expectedglobalinput sumemittedrows5767685 (notfinalglobalunique/trainrows). Publicsourcecompletionreceipt report/metrics/infinity_core_gen_preparation_complete_20261204_v1.json.

Controller3684945 initiallyWAITING_MEMORYraw8.76GB at18:20. Extraone-offclosedcacheadvice helper rejectedatidleboundarycheck BEFOREanysignals/fsync/fadvise becausecontrollerhadnaturallystartedglobalchild; NO extraaction/retry. Receiptqualifications/closed-cache-advice-skipped-20261204-v3.json explicitlySKIPPED (no completedv3advice receipt). Priorv2advice16:52remainsactualonly. Naturalheadroom18:22:01 raw17709682688/effective34889551872admittedoriginalpolicy. Child1053324/startticks1161827624 nowglobal-20261204-v2, log data/posttrain/extension-pipeline-20261204-v2/global_merge.log. DO NOTtouchitsinput sourceSQLite/JSONL/cache now; also allSFTsrc/merge+curate+audit/config/controller remainpinned. TACO1449670stillgoldcalibrates~14910raw at18:07, subsequentcurationwillwaitactualcomplete. No automaticpack/GPU release.

Repositorycurrentlyremoteverified515ab64b525d526ca26d5373dd667b7adbb06f73 beforethisobservationupdate. Needpublishfinalsourcecompletionandnewstageobservation beforeidle. Nextpretrainfullreviewunchanged2026-12-05T00:46:12.619001UTC; do notprobeGPU/pretrainbetween. Keep sessionopenwithlowtokeninterruptiblewaits. SFT/RLproduction anddatarelease remainblocked byP035recure/tokenmix/content/GPU/basehandoffgates.


## 2026-12-04T21:05UTC — independent lexical review tool and actual CPU control

Newuncommittedtools/review_posttrain_near_duplicates.py +tools/qualify_posttrain_lexical_review.py +tools/tests/test_posttrain_near_review.py, configposttrain_near_review_v1.json andsft/docs/LEXICAL_NEAR_REVIEW_20261204.md. They do NOT edit currentlypinnedSFTsrc or3consumers/controller.145SFT/RL tests unchanged/sourcevalid; separateaux22tests/.81s includes16near+6DAG, do notcountold6again. Permanentlexicalcontrolv2data/posttrain/qualifications/lexical-near-retrieval-control-20261204-v2/qualification.json sourcepins current:1000eligiblefixedreferencequestions(500eachMMLU/MMLUPro),onechar#perturbations,1000pairedneighborsretrieved. Min/median/maxJaccard .873239/.954082/.996369; fullqualification3.4058568s, index/query1.1906817s (excludesreferenceverification/screening). Python3.12.16/NumPy2.5.4/SQLite3.53.1; peakRSS170352KiB(166.36MiB). Empiricalcontrolonly; no model/downstream/million-scale/semanticorparaphraserecallcertificate. Earlierqualifierv1fe90db28b7629566cd8f2b57b0190ce7784b514abb8be41e5978203a0cb7d7b7savedoutsideGitbysourceSHA beforeaddingmetadata fields; historicalv1receiptkeptlocal, publiccopyusescurrentv2only.

Algorithm32modprimeaffineperms/8x4LSH/Unicodechar5shingles, exactoriginalnormalizedshingleJaccardverification, threshold.85. NFKCcanconflatex²/x2andnumericaleditscanretainhighscores; alloutputedgesREVIEWonlyandbothsourcecopieskept. Hotbuckets includeprior/futuremembers, long/short/candidatebudgeteventsunresolved. LRU64MiB+SQLite64MiB/localexternal scratch, block4096shingles, max2Mrecords/64KiBbody/RSS5GiB; source/corpusSHA/rows/statfences. NOTLAUNCHED onrealV2selectedpool becausecuration/independentauditpending. AftertheyactualPASS andoriginalmemoryflooradmit, runCLIindocs withnewdata/posttrain/near-review-20261204-v1 andlocal scratch; laterresolvecomponents/semanticreviewandfreezeactualtargettokenmixture/32Kreplay beforedatarelease. P036ispreventivefixturequalification, notactualGPUincident.

Rawmemoryfloorinitiallyblockedonlymetadatacompletev2control. TemporarywaiterPID157675 (alreadycompleteat21:03), script/opt/yuformer-build/qualify_lexical_when_memory_admitted_20261204_v2.py SHA f1c58f9c11d500c8de258387b8d3c85ead62c2ca4543ea473fea195a64c50c9f, statedata/posttrain/qualifications/lexical-near-qualification-wait-20261204-v2/status.json nowPASS_MEMORY_ADMITTED_CPU_LEXICAL_CONTROL. Weverified49OLDcurated-v1JSONLs completed/noopenfd/notprotectedANDdisjointfromallglobal-v2/futurecuration-v2inputs. Per-filefsync+DONTNEEDonlytheseoldfiles:fincore9108709376→0,allstatsunchanged/filesretained,usage1935242125312→1926117801984includesconcurrentwork. Actualv4receiptqualifications/completed-posttrain-cache-advice-20261204-v4.json/publiccopy. NoSIGSTOPorotherpauseandnoliveinput/pretraincache touched. v3stillSKIPPEDnotactualadvice. Thenmemoryadmissionraw23799357440/effective40979226624allowedtinycontrol.

Lastposttrainobservation20:26:globalV2owner3684945/child1053324 RUNNING,1394000/expected5767685inputrows, nodescurrentlythroughUltrachat;TACO1449670actual18610/25443,2442candidate/16168review. No source/global/curationPASSyet. Currentremoteverified76e85b838027e5920bf7825b06e188283adadc1a beforethisnewauxincrement; publishallcode/config/docs/lightreceipts andverifyactualremoteSHA before00:46review. NeedmainthelpercleanWIP. NextpretrainfullreviewUNCHANGED2026-12-05T00:46:12.619001UTC, no extraGPU/step polls. Userrequireskeepopen+lowtokenwaiting; nofinaljustbecausemilestonepassed. No subagents.


### 2026-12-05T00:46:29.871053+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual156620steps/656,911,892,480labels/phasestable/loss2.24323/TPS48030. 626nativecontrolreceipts250..156500 independentlyverified;15664LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[152000, 154000, 156000],latestaggregate2.223504543,change-0.16%,domainregressions{"validation_metrics/domain/math/loss": 0.0300140175429231};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.6803days/remaining11.0817days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261205T0046.json`,SHAc47bc92fd05b7a6a09dcb949b8e808df8248aef1ebb09da071540d1eeef710dc;report `report/PRETRAIN_HALF_DAY_REVIEW_20261205T0046.md`. Next2026-12-05T12:46:12.619001+00:00,no pollingbetween.


## 2026-12-05T00:46:29.871053+00:00 — next12h review and actual expanded curation

156620steps/656911892480labels stable (67.9854%total),trainloss2.24323,TPS48030/card,MFU46.31,peak67.46GiB.152000→154000→156000macroCE2.227047682/2.223893166/2.223504543(-.159096%).Math1.805971622/1.808230042/1.806513667(+.030014%vs152000,below154000), P018attention causeunknown; code/multilingual/QAendsbelow152000 buthistorynotcausallyrepaired.626nativecontrols250..156500 and15664LRscalar/source/cursor/RNGchecksPASS,notfullfloatrescan.8GPUs100%util/ECC0/failcnt4unchanged,deviceVRAMidenticalto12:46. Forecast30.6803282days/remain11.0816636days,ETA2026-12-16T02:44:00.077450UTCincludeslongstages/duty;capabilityunmeasuredP019. EvidenceSHAc47bc92fd05b7a6a09dcb949b8e808df8248aef1ebb09da071540d1eeef710dc. Next2026-12-05T12:46:12.619001UTC. Needmaintain_pretrain_repository --publishwithcurrentP018observationnote andexplicitincludesAGENTS/docsincidents/posttrain sourceupdate; HEADremotepriora26272bff30c769e3aba11ee5229d998e8eed8e9. No unexpectedcodeWIP.

Posttrainmilestones:global1053324completed all5767685source-internalretainedinputs,713083cross-sourceexactdialogueduplicates,5054602emittedrecords(candidates+reviews,nottraincount). Controller recordedactualglobalstagePASS at00:19:31;statusupdated_at00:17:15 wasconstructedbeforefinalhash/publication, notexactexit timestamp. Publicfullreceiptmetrics/posttrain_global_merge_20261204_v2.json. TACO1449670completed25443raw=3316localgold/3negativecontrolcandidates+22127review at00:43:57marker(noactualmodelscore,unsupportedvariantsstillreview). Publicmetrics/taco_reward_source_preparation_20261205_v1.json.

DAG3684945 nowcuration child741634/startticks1164123134,started2026-12-05T00:44:36.324137UTC, logdata/posttrain/extension-pipeline-20261204-v2/curation.log. Actual00:54processed294000; plannedinputs5054602global+25443TACO+5464APPS/MBPP retainedrecords(candidatesandreviews;3316/701arelocalcandidateevents,notentireinputcounts);benchmarkcountsall13sourcesverified. Global-v2andpreparedsourcesMUSTremainimmutable inputs. ALLsft/src/merge+curate+audit/config/schema/memorypolicy/controller stillsourcepinned, nohot edits. Aftercurationfinalindependentcontractauditautomatically runsunderoriginalmemoryfloor. Thenneededmanualreview/lexicalfullV2graph/semantic-nearcomponents/targettokenlanguage-taskprofile+frozen32Kshortreplay andGPUqualification. Do NOTautopackortrain. P035staysBLOCKED untilactualnewcuration/audit andadditionalfinalqualitygates,notclosedbecauseglobalcomplete. P032sharedshortpolicy migrationstillwaitspipeline sourceclosure.

Newnearreviewcode/16tests+6DAG(aux22) andactual1000pairedcontrolv2 alreadypublisheda26272b, SFT/RL145unchanged. FullV2graphNOTstarted. Waitnewselectedpool+auditPASS andoriginalraw16/effective32GiB beforeusingtools/review_posttrain_near_duplicates.py; preserve16K/64KcompletedbasegateallGPU release. Sourcequalifierv1fe90savedoutsideGit; currentv2testenvironment/timingexplicit. Actualcacheadvv4onlyoldindependentcurated-v1files9.1087GBresident→0keptstats/files;v3SKIPPEDnoactions. No newHFOAuthcodesneeded,250/250uniqueassetscomplete. No subagents. Keep sessionopenandwaitlowtokenbetween12hreviews, nofinaljustreviewdone.


## 2026-12-05T01UTC — generated index ownership fix

Halfdayreview156620publishedandremoteverified8db350cc1643334dc5cff9d4dda5b190e64b8840,nextreview2026-12-05T12:46:12.619001UTC. Itsautomaticpretrainexport exposedP037: manuallyappendedposttrainmetricslinks erasedfromgeneratedREADME; experimentfilesintact. Uncommittedsmallfix nowtools/export_pretrain_report.py posttrain_metric_links auto-selectsexistingreceiptsbytimestamp, tools/export_posttrain_progress.py reusesfunctionandupdatesonlysameuniquegeneratedmoduleblockwithoutreadingnewtrainingstate. Realpretrainexport+realposttrainexport checkedcorrectv12notv9,nearcontrolv2present,pretrainlinkkept,andoneblockonly;functiondeterministic. Main145SFT/RL/aux22/codequalifications untouched; thisisdocument-onlylogic, no fulltrainingtestsneeded. P037recordeddocsledger/PLAYBOOK. Needmanualauditcommit/pushverifythissmallpost-reviewfix; maintainhelpercannotrepublishthealreadyrecordedreviewwithnewWIP. Currentcuration741634andDAG3684945 live/sourcepinned, no source editsallowed. Latestpostexportreadcurrentcurationprogressonly, notGPUs/pretrain. ContinuewaitingforV2curation+contractauditthenlexicalgraphandactualtokenmix/replay/semanticgates. Nextpretrainfullcheck12:46, keepturnopen.


## 2026-12-05T01:27UTC — supervision accounting tool qualified, real pool still pending

新增 tools/profile_curated_supervision.py 和 tools/tests/test_posttrain_supervision_profile.py，21项CPU合成反例通过。独立于145项SFT/RL及既有22项辅助检查。资格回执 data/posttrain/qualifications/supervision-profile-cpu-20261205-v1.json / public report/metrics/posttrain_supervision_profile_cpu_20261205_v1.json，源码SHA绑定。没有对真实V2池扫描、没有GPU或模型训练。使用说明 sft/docs/SUPERVISION_PROFILE_20261205.md。

按branch/stage/split/source/task/metadata language/显式reasoning字段/assistant基本汉字character band/license分组，精确加总已审计metadata目标数并分别对账curation和独立审计。中文prompt可能配英文teacher推理，字段非空的记录也包含final目标；这些record-conditioned权重绝非精确中文或thinking token比例。basic-CJK范围排除扩展字、tool-call JSON和chat控制token，最终pack仍须重编码。

实际使用等待V2候选DAG和独立契约审计完成，保留原raw16/effective32GiB准入，RSS1GiB/单行8MiB/最多2M记录和20K分组；只读文件全SHA/stat/计数/路径守卫。不要现在启动全扫描，也不要热改仍被DAG绑定的sft/src、consumer/config或memory policy。下一实际工作：V2完成后全池profile与lexical review，再完成语义/组件split/目标配方和32K短replay，最后pack及GPU门禁。

当前已核验远端1b5ae7994b70a97820e63eb9afc656fb56daba59包含生成索引修复P037；这次新增代码/21项回执/文档待单独审计提交。下一pretrain复核仍2026-12-05T12:46:12.619001UTC，本轮没有新增预训练/GPU查询。保持会话，等待期间不重复跑145项或高频轮询。


## 2026-12-05T04:18UTC — actual P038 reward-variant blocker, V2 audit still runs

V2 curation741634 exited0 and controller recordedPASS03:34:02; actual5084901 input records, not earlier planned5085509. Correctsum=5054602global+5464APPS/MBPP SQLite+24835TACO SQLite. TACO25443raw/JSONL events include608duplicates across534exact-dialogue groups. All43largeexternalassets correctlyexternalnotJSONL; largest49033960bytes. V2selected SFTtrain1529958/RLtrain19252, total1558822across83shards/12356618851bytes. Notrelease.

P038actualfullsourceanalysis:440groups have different serialized effective kind/tests,44candidate/reviewmixed. Correct source_file+row+asset join impacts90RLtrain+3validation, ofwhich19/1mixed. Initiallocalimpactv1 usednonunique file-localrow and wasmarkedINVALID, evidencekept; v2correctfullprivate receipt data/posttrain/qualifications/taco-duplicate-selected-impact-20261205-v2.json/publicmetrics/taco_duplicate_reward_variants_20261205_v2.json. Differenttests notautomaticallysemanticcontradictions; allconflictgroups mustreviewbeforefreshcuration/audit. Explicitreleaseblocker data/posttrain/release_blockers/code-reward-variants-20261205-v1.json. P035andP038bothremainBLOCKED.

Memoryonlyaction: confirmed completedcurator0, localcandidate_selection.sqlite35077742592bytes hasnofd/maps/nonprotectedinode, thenfsync+DONTNEEDonlythisclosedfile. fincore24672038912→0, stat+sourcecurationSHAunchanged/allfileskept. NoGPU/selectedinputcache/signals/drop_caches. Receiptqualifications/completed-posttrain-cache-advice-20261205-v5.json/publicmetrics/posttrain_completed_cache_advice_20261205_v5.json. Originalmemoryfloor admittedV2 independentcontractaudit at04:03:07, PID748339/startticks1165314244; controller3684945 stillsourcepinsALLSFTsrc/3consumers/config/schema/memorypolicy. DO NOTHOTEDITthem untilthisDAGactualcomplete. ActualauditmayPASSbutP038stillblocks.

Newindependent tool tools/reconcile_code_reward_variants.py and12CPUtests tools/tests/test_code_reward_variant_reconciliation.py, qualifiedcurrentreceipt code-reward-variant-cpu-20261205-v3.json/publiccode_reward_variant_cpu_20261205_v3.json. Keepsallsourcevariantrecord/file/rev/row/asset identities; differing effective tests/decisions/splits→reviewonly, noautomaticpromotionoruncalibratedtestunion. Actualcurrentworker749097/startticks1165404764, sourceSHA09a971b93538a1e4a937d0bfce7c44b14a4e31be464960b7bd8ca3091aff11dd, started04:18:12.620404, outdata/posttrain/taco-reconciled-20261205-v4, logadjacent .log/process.json. DO NOTEDITtool/memorypolicy/oldTACOsource whileit runs. Originalraw16/effective32GiB floor;RSS2GiB,max100Kraw,JSONL8MiB,externalassets64MiB. v2attempt rejectedzerobyteWALbeforeoutput (source1e4bea...archived); v3failed171rowsbecauseexternalasset32.4MBwronglyshared8MiBrowcap (source03f230...archived). Bothfailuresandpartialoutputsretained; no originaldatachanged. Currentallowsstat-boundemptyWALanddbfullSHA, rejectsnonemptyWAL; executionlimitsnotrelaxed.

Next: waitrealreconciliationterminalPASSandV2auditowneractualexit, thensafeSFTsourcewindow allowsP032sharedshortpromptmigration and necessaryfulltests. Enforcefuturecodepreparerraw-events marker/reconciliation beforecuration (currentlyoriginalpreparerstilloldterminalSTRUCTURAL, MUSTNOTconsumeitsnewrawattemptdirectly). Newconfig sft/configs/posttrain_curation_v3.json alreadycreated,pointsTACO-v4, otherwiseunchanged13benchmarks/caps/global-v2; NOTLAUNCHED. Needfreshcurationdata/posttrain/curated-20261205-v3 +independentaudit, thenstandaloneprofileandlexicalfullpooldocsupdatedtonewV3path. DoNOTstartprofile/lexicalonunsafeV2orautopack. Sourcequalification145SFT/RL,22aux,21supervisionunchanged;12newrewardtestsseparate. NewWIPcode/docs/receiptsstillneedpublication (verifiedHEAD0d513a740109fefc380dd8b33d02c4f7b1a42696). NextpretrainfullreviewUNCHANGED12:46:12.619001UTC, keepturnopen/lowtokenwait.


## 2026-12-05T04:56UTC — source reconciliation complete; repaired V3 actually running

TACO source v4 completed04:31:49 with25443raw/24835unique,608duplicate rows/534groups,440conflict groups,99candidate→review,3122candidate/21713review. Archived standalone toolSHA09a971b93538a1e4a937d0bfce7c44b14a4e31be464960b7bd8ca3091aff11dd plus12controls now in LOCAL commit b316383 (not yet pushed; remote remains0d513a7). Actualsource sourcepins retained; publicmetrics/taco_reward_variant_reconciliation_20261205_v4.json. Do not retag historical actual source as latest tool.

APPS/MBPP first real attempt code-reward-reconciled-20261205-v2 failed after1row: MBPP bundles use assertions/setup rather than stdio tests. Allfailedoutputs/log/process retained. Current tool57954b1e2609f516094c897c2868dee128cfdb7cc06646927313fee9be66b50d imports shared pureCPU reward_sources effective fingerprint (stdio kind/tests; literal-call kind/assertions/setup; references excluded). Source/helper/question/init pinned. NewAPPS/MBPP attempt v3 PID752906/startticks1165584061 completed04:48:53,5464unique/no duplicates,701candidate/4763review unchanged. Publicmetrics/code_reward_variant_reconciliation_20261205_v3.json. Allsourceworkers nowended; no hoteditrestrictionfromthose, but newDAG below supersedes.

SFTsourcechanges in SAFEWINDOW afteroriginalV2controller3684945 wasZ/exit0: sharedgovernance sole-length→review, otherdrop reasons preserved including unknownlicense review. P032nowFIXED, historical1932recovered remainreview. New sft/src/yuformer_sft/reward_sources.py enforces source marker/output+DB SHA/counts, selectedvariant/actualasset tests and origin, cross-source reward families. Curation consumes onlyreconciledsource, usesOR4familyrisk from ORIGINAL source records (laterprivacy/benchmark decisionsmustnot erase sourceevidence). ExistingCONFLICT_REVIEW sourcegroup or differentpositive effective contracts quarantineswholecanonicalRLfamily. Independent audit reloads allsource records andraw_task_reference_map fromsamefrozenroster, rechecks selectedasset; startercodemustnot changecanonicalcomparison. Fullsource actualindex25517canonicalcodefamilies/452blocked (not452semanticcontradictions), privatequalifications/reconciled-code-source-family-index-20261205-v1.json/publiccondensedmetrics.

Final mainCPU suite163passed/54.96s/1knownCPUFlexforwardwarning+3subtests INCLUDED, receiptqualifications/posttrain-cpu-tests-20261205-v15.json/publicposttrain_cpu_qualification_20261205_v15.json,82sourcepins.149v13 and163v14 intermediate logs/receipts retained, notextra tests; v14curatoroldr-vs-rawhashd433497...archived source_snapshots beforefinalv15.163 includes4sharedquality+14SFT rewardguard cases. Separatetool14controls (jointsubset28 includes14SFT cases ALREADYin163), receiptcode-reward-variant-cpu-20261205-v4.json/publiccode_reward_variant_cpu_20261205_v4.json. Separateoldaux22(16near+6DAG) andsupervision21stillvalid; do notaddpast12/10/9 orsubtests again.

BecauseSFTsrc changed, actuallexical1000pairedcontrol reranunderoriginalmemoryguard: qualifications/lexical-near-retrieval-control-20261205-v3/qualification.json, publicposttrain_lexical_near_retrieval_control_20261205_v3.json.1000/1000 eligiblepairs, sameJaccardmin/median/max, index/query1.1835285686s, peak179844KiB; total/env/pins inreceipt. NOTfullpool/semantic/modelbenchmark. Allcurrentqualifications checkedsourceSHA beforelaunch.

NEW ACTIVE OWNER: tools/run_posttrain_candidate_stages.py PID758333/startticks1165634909, config sft/configs/posttrain_extension_pipeline_v3.json SHAa586df718561279f37a2c02360b94c141f3ea036fdf40f65bd1cb64902f7f13c, started2026-12-05T04:56:34.073165UTC. State data/posttrain/extension-pipeline-20261205-v3/controller_status.json, logadjacent .log, processadjacent .process.json. Actualcurationchild758335/startticks1165634933 started04:56:34.313687, afterdependenciescomplete andoriginalmemoryguard. It runs sft/configs/posttrain_curation_v3.json -> data/posttrain/curated-20261205-v3, scratch /opt/yuformer-posttrain-scratch/extension-20261205-v3/selection. Then independentaudit -> data/posttrain/curated-20261205-v3.contract-audit.json. Dependencies includeCPUv15PASS, originalglobalV2, bothreconciledsources, andoldV2DAGPASS. Expectedinput5084901samecountbutchangedvariantmetadata/decisions; original13benchmarks/caps/seed unchanged. NOTautomaticpack/GPU/release.

ALLsft/src/**/*.py, merge/curate/audit scripts, V3configs/schema/memorypolicy/controller NOWFROZEN untilnewDAGend. Do NOTfix moreinsidewhileit runs. Docs/exporters/independentnewtools maychange. Originalpretrain source/env/data/generation and391protectedinputs neverchanged, noGPU queriedthisround. Nextpretraincompletecheckunchanged2026-12-05T12:46:12.619001UTC. AfterV3audit actualPASS, standalone supervisionprofile andfulllexicalgraph docsnowpointV3, thensemantic/component-split/actualtargetrecipe32Kshortreplay/finalpack/GPU/basehandoffgates. Ifauditwaitsmemoryaftercuration, onlyclosedownselectionSQLite cacheadvice afterverifiedchild0/nofd/maps/nonprotectedinodes, no selected/liveinput/pretrain cache. Keep sessionopen/lowtokenwait; nofinalafterpublication.

Publication stillpending newmainchanges/docs/metrics beyondlocalb316383; remote verified0d513a7. Needcurrentrepositoryaudit/linkcheck,391protectedcheck, stage onlycode+smallreceipts (no corpora/SQLite/assets/credentials), commit/pushallthen verifyactualremoteSHA andcleanworktree. Maintainhelper cannotrepublishsame00:46reviewwithnewWIP; usemanualfollowup asbefore. NextCPUstagecheck canwaitseveralhours (~09UTC), nohighfrequencypoll; originalPT fullcheck12:46 only.


### 2026-12-05 08:30UTC 后训练实测接力（不触发pretrain轮询）

V3新筛选及独立13类声明基准契约审计于08:03完成，1558716选中；SFT训练1529958、RL训练19150。全部19519条RL再次核查原93个受影响ID与受阻题族，0残留。P035/P038仅对新V3候选契约关闭，旧产物仍未获准入。全池监督盘点08:19完成，8K/32K中文标签记录目标份额6.82%/0.97%，非精确中文token；最终配方尚未冻结。

RL持久投递实测v2通过，6次自有CPU子进程SIGKILL，真实恢复后参数差0/Adam精确相同；主CPU184项59.37s通过，52目标为子集。首次脚本重复resume失败保留P039。长期journaled online producer和GPU/native DCP仍未合格，不触碰pretrain资源。

全池词面near-review PID766897/startticks1166838705于08:17开始；状态data/posttrain/near-review-20261205-v1/near_review_status.json，SFT全部src/tool/config/input仍冻结。profile766896已终态，无需重复启动。下一pretrain完整复核仍12:46:12.619001UTC，不因CPU里程碑高频检查GPU。发布SHA以data/health/repository-publication-20261123.json实际远端核验为准。


### 2026-12-05 09:00UTC CPU数据与持续RL进展

全V3词面图已完成，48310边/1440跨split/470跨branch；组件独立扫完1558716行，91922成员review、336跨split组件/421跨branch组件，原数据不改写，不签发补集release。组件22项工具反例另计。RL持续runner真实8更新/普通重启/4次自有CPU SIGKILL通过，参数差0/Adam及采样计数相同；专项13项4.54s通过。此轮零方差0，继续定向补测；不占GPU或修改生产环境。

科学源download768179仍限速；受限64KiB页脚显示input/output/expected_answer三列、声明1600812行，只是元数据，完整资产未完成。原HF Hub SDK遇ALL_PROXY SOCKS缺socksio、viewer501保留，未安装/修改依赖；已有urllib HTTPS元信息与有界Range检查成功，候选不合入V3。

仍按12:46:12.619001UTC做下一pretrain完整复核，此前不新增GPU/训练轮询。最新已核验远端基线f7348d8，后续实际发布值见data/health/repository-publication-20261123.json。


### 2026-12-05 09:30UTC 当前RL实现与来源资格

可选prefill_compute_reuse默认false，policy/source/布尔选项与driver参数绑定run/native checkpoint且冻结。当前15专项CPU检查6.03s、独立14 policy控制2.50s通过；820480参数FP32单CPU的5设置prefill旧/新耗时2.82–12.49，含32token生成1.08–3.36，不外推GPU。当前源码开启后8更新/正常重启+4次自有CPU SIGKILL通过（28.3593s），模型/Adam/采样计数精确一致，实际1个零方差、17任务DONE。关闭路径定向4更新/10零方差/2次强杀及预算/verifier预期不step边界再次通过（12.9108s）。当前回执v2替代v1作当前证明，不累加旧次数；main184源不变，各专项独立统计。

科学源下载限速仍运行，prefix-inspection watcher770362/startticks1167209804在完整资产/真实writer退出/原内存守卫后才读取完整SHA及前8行，不是源质量release。未改pretrain source/config/env/data/generation，也未读新训练/GPU状态；下一完整半日复核仍12:46:12.619001UTC。


### 2026-12-05 10:20UTC 全科学源处理已启动，当前CPU资格已更新

主SFT/RL231项59.84s/1已知CPU Flex warning/3已计入subtests通过，其中47项科学源控制已包含；driver21项7.02s和prefill policy14项独立。P042已用显式sampling_seed修复，current v3开启复用8更新/fresh容器/正常重启/4次CPU强杀精确恢复；关闭路径4更新/11零方差/2次强杀及两种不step边界通过。旧源码在本地c417c62，远端此前a8d6608；最终推送值以publication JSON实际核验为准。

科学源252/252唯一资产完整覆盖。controller777641/startticks1167572029，worker777642/startticks1167572080开始1600812行处理，首7000行已完成6935candidate/57review/8drop（只是当时前缀）。SQLite本地scratch，RSS8GiB、原raw16/effective32GiB门槛、CPU1/16MiB/s发布；不自动全局合并/pack/release。冻结全部sft/src、prepare_science_addon.py、prepare_posttrain_corpus.py、memory policy/config、source schema、tokenizer、下载state/lock和content-review配置直至实际writer退出。仅Git/文档更新不改这些内容。

GPQA/HLE官方现有账号访问403，已异步请用户本人接受各自条件，未自动接受条款/发送个人信息；只作去污染/评测，source准备继续。下一pretrain完整复核仍12:46:12.619001UTC，之前不读新GPU/训练状态。


### 2026-12-05T12:46:45.960533+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual160600steps/673,605,222,400labels/phasestable/loss2.28182/TPS48451. 642nativecontrolreceipts250..160500 independentlyverified;16062LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[156000, 158000, 160000],latestaggregate2.224107265,change+0.03%,domainregressions{"validation_metrics/domain/books/loss": 0.2344526770237998, "validation_metrics/domain/chinese/loss": 0.081515274701216, "validation_metrics/domain/code/loss": 0.06646585126497406, "validation_metrics/domain/encyclopedia/loss": 0.05269469991251441, "validation_metrics/domain/math/loss": 0.05233555065993212, "validation_metrics/domain/multilingual/loss": 0.03510579447743023};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.6276days/remaining10.5289days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261205T1246.json`,SHA2a89930dd3fd17966343b0e36bffdd96c1fcd9ec20cbca5547ff573d64aaf6a9;report `report/PRETRAIN_HALF_DAY_REVIEW_20261205T1246.md`. Next2026-12-06T00:46:12.619001+00:00,no pollingbetween.


### 2026-12-06T00:47:01.164876+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual164600steps/690,382,438,400labels/phasestable/loss2.26936/TPS48427. 658nativecontrolreceipts250..164500 independentlyverified;16462LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[160000, 162000, 164000],latestaggregate2.222387552,change-0.08%,domainregressions{"validation_metrics/domain/academic/loss": 0.042796511451226316, "validation_metrics/domain/multilingual/loss": 0.24483220604336609};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.5966days/remaining9.9976days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261206T0046.json`,SHA4560648cdcf6cd9135c7f42ec99768f04051f67bce08221af2e5ec80b6b6f758;report `report/PRETRAIN_HALF_DAY_REVIEW_20261206T0046.md`. Next2026-12-06T12:46:12.619001+00:00,no pollingbetween.


### 2026-12-06T12:46:26.033604+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual168580steps/707,075,768,320labels/phasestable/loss2.3062/TPS48455. 674nativecontrolreceipts250..168500 independentlyverified;16860LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[164000, 166000, 168000],latestaggregate2.218900442,change-0.16%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.5107days/remaining9.4122days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261206T1246.json`,SHAa1b0aaca4a652bc50cb340aa01250519214baf7140d70f9d9b6b607a83e901fb;report `report/PRETRAIN_HALF_DAY_REVIEW_20261206T1246.md`. Next2026-12-07T00:46:12.619001+00:00,no pollingbetween.


### 2026-12-07T00:46:39.553664+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual172580steps/723,852,984,320labels/phasestable/loss2.28533/TPS48594. 690nativecontrolreceipts250..172500 independentlyverified;17260LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[168000, 170000, 172000],latestaggregate2.222693443,change+0.17%,domainregressions{"validation_metrics/domain/code/loss": 0.21723274084233246, "validation_metrics/domain/math/loss": 0.022375217309877904, "validation_metrics/domain/multilingual/loss": 1.7191613014126528};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.4532days/remaining8.8545days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261207T0046.json`,SHAbb4d5a741d5da3bd5c84cb123cdfa347f3cd0a8f4483a3c3814d865deb794fef;report `report/PRETRAIN_HALF_DAY_REVIEW_20261207T0046.md`. Next2026-12-07T12:46:12.619001+00:00,no pollingbetween.


### 2026-12-07T12:46:42.425683+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual176580steps/740,630,200,320labels/phasestable/loss2.27519/TPS48454. 706nativecontrolreceipts250..176500 independentlyverified;17660LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[172000, 174000, 176000],latestaggregate2.217945099,change-0.21%,domainregressions{"validation_metrics/domain/chinese/loss": 0.06829691583667419, "validation_metrics/domain/encyclopedia/loss": 0.09082570306637727};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.4021days/remaining8.3035days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261207T1246.json`,SHA33f3c18a42b8720e29705041d17204d3193e165f0b32f365a2ece13bbb33550e;report `report/PRETRAIN_HALF_DAY_REVIEW_20261207T1246.md`. Next2026-12-08T00:46:12.619001+00:00,no pollingbetween.


### 2026-12-08T00:46:51.743502+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual180580steps/757,407,416,320labels/phasestable/loss2.2225/TPS48360. 722nativecontrolreceipts250..180500 independentlyverified;18060LRscalarsmatched;actualcursorstreamstable.tokens.bin. Fixedvalidation[176000, 178000, 180000],latestaggregate2.216385603,change-0.07%,domainregressions{"validation_metrics/domain/books/loss": 0.0580978551108835, "validation_metrics/domain/qa/loss": 0.0008417786463210675, "validation_metrics/domain/web/loss": 0.002169004035446065};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.3510days/remaining7.7521days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261208T0046.json`,SHAda3b47088e0e601dfe50eb3fafba8cba5ad5d6be59b2a688c023caa7bbb7d898;report `report/PRETRAIN_HALF_DAY_REVIEW_20261208T0046.md`. Next2026-12-08T12:46:12.619001+00:00,no pollingbetween.


### 2026-12-08T12:46:34.771025+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual184560steps/774,100,746,240labels/phasedecay/loss2.13692/TPS47912. 738nativecontrolreceipts250..184500 independentlyverified;18458LRscalarsmatched;actualcursorstreamanneal.tokens.bin. Fixedvalidation[180000, 182000, 184000],latestaggregate2.214450359,change-0.09%,domainregressions{"validation_metrics/domain/code/loss": 0.8062887846730371, "validation_metrics/domain/encyclopedia/loss": 0.04856085434337132, "validation_metrics/domain/multilingual/loss": 1.107914612425076, "validation_metrics/domain/web/loss": 1.3800149008260432};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.3346days/remaining7.2358days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261208T1246.json`,SHAdd4861f408729e8055af633e8d805dd5a85038fc77ca6f24809f18825e91b14f;report `report/PRETRAIN_HALF_DAY_REVIEW_20261208T1246.md`. Next2026-12-09T00:46:12.619001+00:00,no pollingbetween.


### 2026-12-09T00:47:05.098359+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual188540steps/790,794,076,160labels/phasedecay/loss2.12634/TPS47031. 754nativecontrolreceipts250..188500 independentlyverified;18856LRscalarsmatched;actualcursorstreamanneal.tokens.bin. Fixedvalidation[184000, 186000, 188000],latestaggregate2.214941025,change+0.02%,domainregressions{"validation_metrics/domain/code/loss": 0.3098053383973509, "validation_metrics/domain/multilingual/loss": 1.3824782014794756, "validation_metrics/domain/web/loss": 1.1289613804448928};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.2689days/remaining6.6698days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261209T0046.json`,SHAa7a3f05cac5092d6f124cc2da783bfd6fff952de17aa8df33b6c7060f30f7765;report `report/PRETRAIN_HALF_DAY_REVIEW_20261209T0046.md`. Next2026-12-09T12:46:12.619001+00:00,no pollingbetween.


### 2026-12-09T12:46:12.833018+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual192520steps/807,487,406,080labels/phasedecay/loss2.10143/TPS48450. 770nativecontrolreceipts250..192500 independentlyverified;19254LRscalarsmatched;actualcursorstreamanneal.tokens.bin. Fixedvalidation[188000, 190000, 192000],latestaggregate2.210346937,change-0.21%,domainregressions{"validation_metrics/domain/code/loss": 0.08264169689453649, "validation_metrics/domain/multilingual/loss": 0.15073445007074415, "validation_metrics/domain/web/loss": 0.26399727852948196};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.1773days/remaining6.0791days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261209T1246.json`,SHA3ac41d34ba817c1e65523f9d2804d8f0f675fdb81998e3e61931ea497b682b79;report `report/PRETRAIN_HALF_DAY_REVIEW_20261209T1246.md`. Next2026-12-10T00:46:12.619001+00:00,no pollingbetween.


### 2026-12-10T00:46:12.826540+00:00 —12h review HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION

Actual196520steps/824,264,622,080labels/phasedecay/loss2.03338/TPS48434. 786nativecontrolreceipts250..196500 independentlyverified;19654LRscalarsmatched;actualcursorstreamanneal.tokens.bin. Fixedvalidation[192000, 194000, 196000],latestaggregate2.202177286,change-0.37%,domainregressions{"validation_metrics/domain/web/loss": 0.04487042862477697};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.1204days/remaining5.5222days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261210T0046.json`,SHA6e7eb466a26288b7ace38ffae10b1705eac227cfd954ffe6a7594fe46775a94a;report `report/PRETRAIN_HALF_DAY_REVIEW_20261210T0046.md`. Next2026-12-10T12:46:12.619001+00:00,no pollingbetween.


### 2026-12-10T12:46:12.782048+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual200520steps/841,041,838,080labels/phasedecay/loss2.04918/TPS48472. 802nativecontrolreceipts250..200500 independentlyverified;20054LRscalarsmatched;actualcursorstreamanneal.tokens.bin. Fixedvalidation[196000, 198000, 200000],latestaggregate2.191683292,change-0.48%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.0642days/remaining4.9658days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261210T1246.json`,SHA0824769ade769a53d2b9f5c1b2e3fc0262c8524c812c9737d970286f64ae23ef;report `report/PRETRAIN_HALF_DAY_REVIEW_20261210T1246.md`. Next2026-12-11T00:46:12.619001+00:00,no pollingbetween.


### 2026-12-11T00:46:12.858912+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual204500steps/857,735,168,000labels/phasedecay/loss2.08425/TPS48487. 818nativecontrolreceipts250..204500 independentlyverified;20452LRscalarsmatched;actualcursorstreamanneal.tokens.bin. Fixedvalidation[200000, 202000, 204000],latestaggregate2.180730104,change-0.50%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast30.0079days/remaining4.4097days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261211T0046.json`,SHA866e3508d8dd11aa3db441af388a913153879f1f902657a26014916bf6414e2c;report `report/PRETRAIN_HALF_DAY_REVIEW_20261211T0046.md`. Next2026-12-11T12:46:12.619001+00:00,no pollingbetween.


### 2026-12-11T12:46:12.823684+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual208500steps/874,512,384,000labels/phasedecay/loss2.0174/TPS48590. 834nativecontrolreceipts250..208500 independentlyverified;20854LRscalarsmatched;actualcursorstreamanneal.tokens.bin. Fixedvalidation[204000, 206000, 208000],latestaggregate2.170858860,change-0.45%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast29.9494days/remaining3.8510days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261211T1246.json`,SHA9570dc656e02de4329fa9d64e3e7c480a9fe3b512d0994f16fa1159e97137e6a;report `report/PRETRAIN_HALF_DAY_REVIEW_20261211T1246.md`. Next2026-12-12T00:46:12.619001+00:00,no pollingbetween.


### 2026-12-12T00:46:12.876173+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual212520steps/891,373,486,080labels/phasedecay/loss2.0342/TPS48519. 850nativecontrolreceipts250..212500 independentlyverified;21254LRscalarsmatched;actualcursorstreamanneal.tokens.bin. Fixedvalidation[208000, 210000, 212000],latestaggregate2.162971735,change-0.36%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast29.8923days/remaining3.2939days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261212T0046.json`,SHAa3f5c00b33077311ed9f79631189d2ae7da65bf55851c27fecb63f31e1416bbd;report `report/PRETRAIN_HALF_DAY_REVIEW_20261212T0046.md`. Next2026-12-12T12:46:12.619001+00:00,no pollingbetween.


### 2026-12-12T12:48:37.132036+00:00 —12h review PASS_HALF_DAY_OPERATIONAL_REVIEW

Actual216520steps/908,150,702,080labels/phasedecay/loss2.05058/TPS48354. 866nativecontrolreceipts250..216500 independentlyverified;21654LRscalarsmatched;actualcursorstreamanneal.tokens.bin. Fixedvalidation[212000, 214000, 216000],latestaggregate2.157429695,change-0.26%,domainregressions{};prefixesSHAandindependentreadPASS.8GPUECC0,memoryfailcnt4,sourceAF54 unchanged. Forecast29.8380days/remaining2.7381days includes4KWSD/16K/64K. Evidence `data/health/assistant-half-day-pretrain-review-20261212T1246.json`,SHAf0cd70fc595fe9f4a95b38a6686381f405c111068f9abca23013283df494b2bb;report `report/PRETRAIN_HALF_DAY_REVIEW_20261212T1246.md`. Next2026-12-13T00:46:12.619001+00:00,no pollingbetween.

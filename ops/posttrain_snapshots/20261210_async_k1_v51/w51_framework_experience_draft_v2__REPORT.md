# YuFormer post-training framework qualification — V51 draft

**Status:** Internal report draft. This records the V51 complete CPU suite and prior failure evidence. It does not claim GPU, full Trainer construction, production RL updates, full-size worker transport, or data-release qualification. Separate fresh controls are still pending and are not folded into this report.

## V51 complete CPU suite

The fresh Main suite completed with **595 passed, 14 subtests**, in **132.47 seconds**. It reports **338 source pins** and a maximum sampled parent-plus-descendant RSS of **3,311,685,632 bytes across 1,264 discrete samples**. This is sampled process-tree RSS, not a continuous peak measurement.

- Core metrics: `report/metrics/posttrain_cpu_qualification_20261210_v51.json`, SHA256 `fd74cb45a6c1a00d3fe235e5611458f665f46e33dccd5daf2ec7aaa75876d193`.
- Full-run status: `/opt/yuformer-build/main-postintegration-v51-full-a1/status.json`, SHA256 `dca759f66a4371c820a4280e098e60497691c1ae0bcef491b587c9fd172fc010`.
- Full-run log SHA256: `aaee62817af811b597d25f3cc2662352879693c152356f57815cf4db96362239`.

The suite includes the SFT async staging fence and CPU async DCP save/upload/fresh-load continuity. It also includes the synchronous schema-v4 RL journal/DCP/tiny-installer path and the method-shell tests described below. A two-rank CPU artifact was collected within this same suite; it is not an additional experiment.

Five broader RL controls are separate evidence. One native control was still running when this draft was prepared; the remaining controls had not run. Their results must be added only after their own terminal receipts.

## SFT async checkpoint scope

The rank-divergent staging-hook failure was reproduced with a two-rank CPU harness and injected Future: rank 0 received a checkpoint exception and did not step its optimizer; rank 1 continued and changed its optimizer/model. The current path puts a collective-success fence before the optimizer step so a local staging failure rejects the update across ranks. This reproduction used a synthetic Future. It does not show that a CUDA or production DCP staging race occurred.

V51 exercised a real, small CPU async DCP save, upload completion, fresh load, and next-update continuity. This confirms that bounded CPU async path only. The separate pinned-memory CPU qualification remains a failure and is not part of the standard suite:

- Attempt a1 ended in a generic manager save failure. Its underlying cause is **UNKNOWN** and is not inferred from later attempts.
- Attempt a2 exposed `AssertionError: Non-blocking copy requires that the current accelerator is available.` The pinned-memory path also warned that pinning memory is ignored without CUDA. The explicit failure belongs to this CPU environment; it says nothing about a CUDA run.

The W51 v3→v4 async targeted failure was a fixture error: the assertion read LR from a recipe-only attribute rather than the live optimizer’s parameter groups. The fixture was corrected to inspect actual optimizer groups; production checks were not weakened. Earlier fixture and hardware attempts remain separate evidence.

## RL journal and DCP path

The V51 composed two-rank CPU target passed **10/10** with outer, controller, and child exit codes 0 and no remaining owned child processes. It exercised a synchronous K=1 schema-v4 journal/checkpointer flow: step-zero baseline, native DCP save/restore, journal reconciliation, tiny local worker installation, and manifest-bound worker ACK before advancing the dispatch cursor.

- Target status SHA256: `a03f22fb45d0b03ff6bc9ca49530a9420edde47318512a722af4fbdfa6a5c979`.
- Target log SHA256: `8750272100384c3f267f3ecd50439f9cb22fd887af42f74ee68d770c148168bd`.

The test uses an actual `RLActionTrainer` allocated as a method shell. It calls production state/load methods, but does not run the TorchTitan Trainer constructor or `RLActionTrainer.train_step`; the updates use synthetic gradients. The tiny CPU installer is not a sharded production transport. Accordingly, the result does **not** qualify production policy-gradient training, full constructor wiring, FSDP/NCCL, an 1.52B actor, full-size worker installation, or GPU execution.

The bridge's iteration history is preserved rather than collapsed into the final pass: early attempts failed at config-field lookup (0/5), a private scheduler field (0/6), SQL/journal fixture assumptions (3/6), and an invalid ACTIVE-state fixture (5/6). The final composed target passed after those corrections. Fixture corrections should be described as fixture corrections where evidenced; they are not proof that production training was previously broken.

## Suggested experience cases for the incident ledger

These are proposed case topics, not statements that the corresponding public incident entries already exist.

| Suggested ID | Case | Evidence classification | Safe summary |
|---|---|---|---|
| P151 | Staging Future failure across ranks | Actual two-rank CPU synthetic-Future reproduction | Without a collective pre-step fence, one rank can step while its peer rejects. The current fence is qualified in CPU harness scope only. |
| P152 | CPU async DCP lifecycle | Actual bounded CPU DCP test | Distinguish staging completion before an update from upload completion before durable reuse/exit; the tested save/load/next-update path is tiny CPU only. |
| P153 | Pinned-memory CPU attempt | Actual failure, cause differs by attempt | Preserve a1's underlying cause as UNKNOWN; a2 shows the no-accelerator assertion. Do not convert failure to skip or call ordinary async a pinned pass. |
| P154 | Async LR fixture mismatch | Actual targeted fixture failure and correction | The LR lived on live optimizer parameter groups, not the recipe object. Correct the fixture without weakening production LR checks. |
| P155 | Step-zero DCP self-reference | Actual tiny DCP/journal coverage in final composed target | A baseline cannot contain its own final manifest digest; accept only the narrowly verified baseline transaction, then keep positive-step manifest binding strict. |
| P156 | Stable dataloader DCP leaf structure | Actual tiny DCP/journal coverage in final composed target | Keep a fixed outer envelope and canonical payload leaf across empty and positive-update states so strict DCP planners see a stable key tree. |
| P157 | Rank-zero worker installer isolation | Actual two-rank CPU manager path with tiny installer | `no_dist=True` keeps the rank-zero local installer out of the training WORLD collective while peers await the manager broadcast. This does not qualify production sharded install. |
| P158 | RL method-shell scope | Actual CPU target with explicit method-shell boundary | State/load and journal/checkpoint integration can be tested without claiming full Trainer constructor, objective, or production update qualification. |

## Open gates

- Production RL Trainer construction and the actual policy-gradient `train_step` path remain open.
- FSDP/NCCL, eight-GPU behavior, 1.52B memory/throughput, and full-size worker-weight installation remain open.
- Pinned-memory/CUDA checkpoint staging remains open; the CPU hardware attempt failed as recorded above.
- Data-release evidence is not established by this framework qualification. Six exact-pack candidates were found in scratch, but the typed release fields, 36 scope-bound receipts, and fresh binary hashes have not been verified here. This does not imply that packs are absent, valid, or semantically accepted.
- The five separate RL controls must be reported from their own terminal evidence and current source pins.

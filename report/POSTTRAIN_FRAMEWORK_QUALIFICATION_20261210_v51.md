# YuFormer post-training framework qualification — V51

**Status:** Actual Main CPU qualification. This records the V51 complete CPU suite and prior failure evidence. It does not claim GPU, full Trainer construction, production RL updates, full-size worker transport, or data-release qualification. Five separate fresh CPU controls are recorded in the component snapshot, within their own scope.

## V51 complete CPU suite

The fresh Main suite completed with **595 passed, 14 subtests**, in **132.47 seconds**. It reports **338 source pins** and a maximum sampled parent-plus-descendant RSS of **3,311,685,632 bytes across 1,264 discrete samples**. This is sampled process-tree RSS, not a continuous peak measurement.

- Core metrics: `report/metrics/posttrain_cpu_qualification_20261210_v51.json`, SHA256 `fd74cb45a6c1a00d3fe235e5611458f665f46e33dccd5daf2ec7aaa75876d193`.
- Full-run status: `/opt/yuformer-build/main-postintegration-v51-full-a1/status.json`, SHA256 `dca759f66a4371c820a4280e098e60497691c1ae0bcef491b587c9fd172fc010`.
- Full-run log SHA256: `aaee62817af811b597d25f3cc2662352879693c152356f57815cf4db96362239`.

The suite includes the SFT async staging fence and CPU async DCP save/upload/fresh-load continuity. It also includes the synchronous schema-v4 RL journal/DCP/tiny-installer path and the method-shell tests described below. A two-rank CPU artifact was collected within this same suite; it is not an additional experiment.

Five broader controls have now rerun on current source. Their own receipts are linked from [the component snapshot](metrics/posttrain_parallel_integration_20261210_v51.json); they are not extra full-suite tests.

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

The bridge's iteration history is preserved rather than collapsed into the final pass: early attempts failed at config-field lookup (0/5), an unsupported private lambda scheduler (0/6), SQL/journal fixture assumptions (3/6), and an invalid ACTIVE-state fixture (5/6). The final composed target passed after those corrections. Fixture corrections should be described as fixture corrections where evidenced; they are not proof that production training was previously broken.


Production full-constructor, policy-gradient-plus-DCP, full-size sharded install, CUDA/FSDP/NCCL, data release and capability gates remain OPEN.

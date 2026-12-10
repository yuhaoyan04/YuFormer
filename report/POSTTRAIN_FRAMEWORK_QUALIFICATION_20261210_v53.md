# Framework qualification — V53

Actual Main CPU regression: **651 passed / 14 subtests**, 394 stable pins. This is not a production training release.

## RL train-step/DCP evidence

The tiny V5 target runs actual `RLActionTrainer.train_step`, actor forward and behavior-logprob scoring, GRPO backward, guarded Adam and a nonconstant TorchTitan cosine schedule. It performs step-zero baseline and per-update synchronous native DCP, installs into a separate tiny worker model and requires the worker ACK before dispatch advancement. The test compares two continuous updates against one update, close, a fresh same-run restore and continuation; it checks parameters, optimizer moments/clocks, used and next LR, RNG and schema-4 cursor.

The test is a Trainer method shell, not a full constructor or `Trainer.train()` loop. Responses are fixed teacher-forced token sequences; rewards are synthetic parity values. No actual cache sampling, external rollout service, production verifier, multi-rank training, FSDP, NCCL, production-size sharded install, GPU, or task capability is covered. The origin identity is fixture-generated.

## Failure chain and reusable fixes

- V2 was correctly rejected before update because `DispatchLimits` requires a positive total replacement cap.
- V3 baseline install ACK correctly rejected a fixture digest using the wrong serialization. V5 uses production canonical metadata serialization plus tensor bytes, and passes the concrete worker model instead of assuming the resolved loader callable is an installer object.
- V4 exposed a real optimizer typed-identity mismatch at runtime binding. V10 tuple normalization and drift negatives subsequently passed.
- Tiny test cleanup owns both checkpoint manager and journal on failure. A failed attempt must not leave handles open or hide the original exception.
- Native DCP persistence, manifest commit, independent worker ACK and cursor activation remain separate boundaries. Controlled RECOVERING/ACK tests prove only their local fixture branches; they are not production service crash tests.

## Separate controls and remaining gates

The five fresh CPU controls have individual receipts in the component metrics. They are not summed into the full-suite count or called capability metrics. V52 source/roster identity evidence is preserved, but semantic quality, rights and held-out contamination remain open. Production launcher/origin, full Trainer, live rollout, complete online DCP installation, full-size transport, CUDA/FSDP/NCCL, eight-GPU recovery and capability remain open.

## Typed configuration and rank identity

Builder-time whole-config sealing is checked before Trainer construction. The process-local random seal is excluded only from the deterministic runtime snapshot; typed recipe fields and callable module/selector/source hashes remain bound. Two independently built rank configs agree, while LR and loader selector drift are rejected. Runtime optimizer/scheduler dictionaries are normalized consistently at bind and live checks; tuple-valued Adam betas remain valid and semantic mutations remain refused.

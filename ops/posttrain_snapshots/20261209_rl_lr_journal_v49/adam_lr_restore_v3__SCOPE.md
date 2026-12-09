# RL AdamW / TT LambdaLR restore guard, candidate v2

Status: prepared in `/opt` only; no probe, pytest, optimizer step, Trainer constructor, DCP, or model was run for this candidate. It is not applied to the repository.

## Failure being closed

`RLClockedGuardedOptimizers._validate_flat_state` currently accepts any finite Python LR, including negative values, and accepts scalar bool/complex tensors if they pass its limited finite check. The RL trainer compares AdamW step with `LRSchedulersContainer.state_dict()['last_epoch']`, but does not tie the optimizer's live group LR to the schedule. `NativeActionUpdateRuntime._live_update_contract` currently compares to `LambdaLR.get_last_lr()` cache.

The candidate rejects non-real, boolean, nonfinite, and negative serialized LR values while allowing zero. It recomputes the next-update LR by invoking the actual pinned TorchTitan v0.3.0 `LambdaLR` callable at the live `last_epoch`, multiplying by the live `base_lrs`, and checking the resulting values against optimizer groups. It validates the expected TT partial schedule schema and verifies the group/scheduler/optimizer identities. There is no scheduler or optimizer mutation in this check. Zero is legal if the actual bound schedule returns zero (or a base LR is zero).

The check is wired at Trainer save/load, native runtime binding for both Trainer and CPU DDP qualification, and before every live runtime update. A post-`super().load_state_dict()` failure poisons the Trainer because base restore may already have mutated state. Existing AdamW/scheduler step-clock checks remain unchanged.

TorchTitan `LRSchedulersContainer.load_state_dict` in the pinned v0.3.0 source sets each scheduler's `last_epoch`, `_step_count`, and `_last_lr = scheduler.get_lr()` (source lines 226–247); it does not write optimizer group LR. Thus this proposal does not claim the cache is always stale. Recomputing from the callable independently checks the actual expected next-update LR and does not rely on cache sequencing.

## Candidate test scope

`rl/tests/test_rl_lr_schedule_restore_guard.py` is a proposed real tiny-CPU method fixture. It covers invalid LR scalar forms, valid schedule zero, group-LR/schedule mismatch, Trainer load poisoning on mismatch, and interrupted-vs-restored next-step numerical equality for warmup-disabled linear and warmup+cosine schedules. It does not construct the production RL Trainer, call DCP, use distributed execution, FSDP2, CUDA, or test `fused_opt_states_bf16`.

The separate pre-fix counterexample is `/opt/yuformer-build/adam_lr_restore_v1/negative_lr_probe.py` (SHA `a8197e2ee5345c26784511432f0d266a307d4f7ce080a19a06e394c591858e1e`), still unrun. It demonstrates the current method path expected to accept `-0.05` before a scalar AdamW step; it is not a production DCP failure.

## Static source pins

- Current RL optimizer adapter: `f7eb46e5e23024e49cc928d09668954ad29a829227e6341cd7d4ea9b63928013`
- Current RL native runtime: `69a3731024850a693926e6b0913c899e52a392481e82102f7ac644fb14abbc0d`
- Current RL Trainer seam: `3cc9f6c9bb243ece18ba50fb72da88a0ce8863ee76fdb1a3dc6026204704fd33`
- TorchTitan v0.3.0 LR scheduler source: `b76299da76a222db0980ad0cbd5d9c2e2a938a3dcb34dbad1ebfd69c7b2da146`
- Installed PyTorch 2.14 Adam source: `6f4a96e7bccd5e233a66f846c39f7a9da0157cf657c2275d2a269a78a6b90921`

## v3 dtype-preserving schedule arithmetic

V3 retains all v2 guards and changes expected-LR evaluation to match PyTorch `LambdaLR.get_lr` operation order: compute `base_lr * lambda(last_epoch)` while `base_lr` is still its original real scalar or scalar Tensor, then convert the result for finite/range/comparison checks. This avoids converting a float32 Tensor base rate to Python double before multiplication, which can create a roughly 1e-9 mismatch for a legal nonbinary warmup factor despite identical live schedule behavior.

Two additional unrun fixtures cover a float32 Tensor LR with 3-step linear warmup (epoch 1) and a float32 Tensor LR in cosine decay (epoch 5). Each captures flat optimizer state plus scheduler epoch, restores into a fresh optimizer/scheduler, checks the LR at that epoch, and compares the next update's model and optimizer state with uninterrupted continuation. These tests do not claim that production configs currently use Tensor LRs.

## Observed pre-fix negative-LR probe (root-run)

Root reports `/opt/yuformer-build/adam_lr_restore_v1/negative_lr_probe.py` ran in exec 61638 with outer exit 0. At scheduler/Adam clock 0, actual flat restore accepted `lr=-0.05`; a positive scalar parameter moved from `1` to `1.0504999160766602`, reversing the descent direction. Result status SHA: `90cc520560551d2c1b7cb9ba35fe2969ab9c175b8c8b791fd541e5a47122f9da`. This confirms the method-level invalid-state path for the old source. It is not a production DCP corruption observation, Trainer update qualification, or GPU/FSDP result.

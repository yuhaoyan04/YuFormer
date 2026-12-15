# Independent GPU qualification

These entries run separately from the CPU suite. They consume synthetic assets and do not issue production or capability release. Allocate the node first; verify GPU idleness, retain the resource lease through descendant cleanup, and provide a short private `TMPDIR` (0700, owned by the current user). A long run-root-derived temporary path can break multiprocessing AF_UNIX socket creation during PROCESS checkpoints.

`make_gpu_synthetic_contract.py --fixture-dir <new-fixture> --out-dir <new-run>` creates a tiny YuFormer contract. Set the five source-root variables named in the script to the locked TorchTitan, SFT, model and adapter sources. The manifest determines the update count: 32 conversations produced 16 packs and two updates in the measured case.

Run `gpu_synthetic_worker.py --contract <contract> --phase train` and `--phase resume` under an owned eight-rank torchrun supervisor. They use the real SFTTrainer, HSDP 2x4 and synchronous full DCP. The resume entry checks the native load result, step, scheduler and pack cursor. The wrapper itself provides no node allocation.

`gpu_synthetic_continuation.py` provides `probe`, `resume`, and `capture` phases with `--contract` and `--receipt-dir`. Probe stops collectively after the first completed native checkpoint; resume finishes the unchanged two-update horizon. Capture restores final checkpoints and records each rank's model, optimizer, CPU/CUDA RNG, scheduler, cursor and counters for comparison with an uninterrupted run. Keep each run's contract and topology unchanged across stop/resume.

`test_cuda_pinned_resume.py` requires one visible GPU and the locked backend PYTHONPATH. It tests actual CUDA CE/backward and SFT optimizer/scheduler, PROCESS+pinned full save, fresh restore and bitwise next-update continuity on TinyNet. It is not a YuFormer or full SFTTrainer test.

`role_aware_view.py` renders every message with its explicit role/index and all content, reasoning and tool fields. It splits at UTF-8 boundaries up to 4096 bytes and validates exact coverage. `test_role_aware_view.py` covers system openers, multiple assistant turns, tools, empty fields, UTF-8 and lost/duplicate chunks. A complete view does not certify semantic quality; review decisions remain separate from data release.

Measured scope and remaining gates: [GPU qualification report](../../report/POSTTRAIN_GPU_QUALIFICATION_20261215.md).

# Distributed logical actor digest diagnostic

`worker.py` checks the Main bounded digest on eight CUDA ranks with a2×4 DeviceMesh. Tiny FP32 row shards, BF16 column shards and a scalar are compared byte-for-byte with the independent sampler-worker reference. Actual replica divergence must reject on every rank; one-rank Tensor/DTensor metadata mismatch must reject before any full-tensor gather.

A managed supervisor supplies the current NodeContext, output binding, exclusive eight GPUs, source pins and memory/time limits. The worker accepts `--output-dir`, initializes NCCL after validating ownership, writes one small JSON result per rank and destroys its process group.

This performs no model construction, optimizer update, checkpoint or corpus IO. CPU parity/cap tests live in `rl/tests/test_actor_weight_digest.py`. The [measured scope](../../../report/metrics/actor_weight_digest_gpu_20261215.json) does not qualify full1.52B digest throughput or native HSDP training.

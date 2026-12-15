# Native eight-rank online diagnostic

`online_driver.py` uses Main's native actor, Trainer, schema-4 journal, and sampler pool. It defaults to the repository RL backend; an isolated backend is an explicit option. There is one maintained runtime implementation.

The fixed diagnostic has 1,263,104 parameters, eight learner replicas, one CPU cached rollout worker, two updates, and synchronous full-state DCP generations 0/1/2. A synthetic parity reward supplies nonzero group-relative advantages. Reference KL is explicitly disabled. This measures execution and recovery; it does not measure task reward quality, a full 1.52B online run, or efficient GPU rollout.

Use the same run directory in this order: `fresh`, `continue`, `restore`. Fresh performs one real update and durably stops at step1 while the sealed scheduler horizon remains2. Continue starts eight new processes, verifies the complete step1 load before reserving another action window, and performs update2. Restore uses a third eight-process group, performs zero updates and requests zero rollouts.

All phases require a managed supervisor using the [node reservation SDK](../../../posttrain-control/README.md). It supplies GPU exclusivity, resource admission, source pins, process registration, bounded cleanup and node closure. LaunchSpec v5 binds the phase and its three source-pinned worker functions. Recovery preserves model weights, revision and manifest while rotating the lease epoch and valid head digest. Private authorization tickets and local plans stay outside Git.

CPU tests live in `rl/tests/test_native_online_*.py`. The driver supports `--help` without building a model. See [current readiness](../../../docs/POSTTRAIN_READINESS.md) for measured results and remaining gates.

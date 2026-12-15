# Native eight-rank online diagnostic

`online_driver.py` uses Main's native actor, Trainer, schema-4 journal, and sampler pool. It defaults to the repository RL backend; an isolated backend is an explicit option. There is one maintained runtime implementation.

The fixed diagnostic has 1,263,104 parameters, eight learner replicas, one CPU cached rollout worker, two updates, and synchronous full-state DCP generations 0/1/2. A synthetic parity reward supplies nonzero group-relative advantages. Reference KL is explicitly disabled. This measures execution and recovery; it does not measure task reward quality, a full 1.52B online run, or efficient GPU rollout.

Run the `fresh` phase and then `restore` with the same run directory. The first phase performs two real updates and an in-process full-state restore. The second must use eight new processes and do zero updates and zero rollout requests. Both must install/ACK the exact committed checkpoint. Recovery preserves the actor-weight digest, run/model/sampler identities, policy revision and checkpoint manifest while advancing the lease epoch. Reusing the old head hash is incorrect because that hash includes the recovery epoch.

Both phases require an external managed supervisor using the [node reservation SDK](../../../posttrain-control/README.md). The supervisor owns GPU exclusivity, admission, source pins, process registration, time/memory limits, cleanup and node closure. Direct unmanaged invocation fails before training. Local authorization tickets and private run plans are deliberately excluded from Git.

CPU tests live in `rl/tests/test_native_online_*.py`. The driver supports `--help` without building a model. See [current readiness](../../../docs/POSTTRAIN_READINESS.md) for measured results and remaining gates.

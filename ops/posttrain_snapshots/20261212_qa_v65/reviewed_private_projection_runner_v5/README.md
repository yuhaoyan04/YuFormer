# Owned stdlib runner extension: private projection batches

This directory is a source-only candidate. Nothing here has been executed, imported, or compiled by the preparer. It does not read any private projection. The existing V4 runner is unchanged.

The V5 runner adds one asset kind, `private_projection_batch_only`, under the existing `corpus_reads_allowed` authorization path. For this kind the child command is the qualified semantic-review controller CLI directly and must omit `--execute`. Every older asset kind retains its previous `--execute` requirement and branch validation.

The outer authorization ticket is exact-schema and binds its `plan_sha256` to the externally pinned worker-plan SHA. The worker plan is the controller's ticket JSON. The pure validator checks that the controller ticket's projection root and ordered projection paths, byte lengths, raw-file SHA values, and canonical projection SHA values match the outer authorization. It also enforces the Main contract SHA, exact boolean flags, 1–64 unique absolute paths beneath `/opt/yuformer-build/private-semantic-reviews`, per-file limits of 2 MiB, total limit of 4 MiB, and an exact byte maximum equal to the listed sizes. The pure validator performs no file I/O; before the child starts, the existing bounded runner verifies the pinned metadata files. The controller itself remains responsible for path-component symlink checks, regular-file/link-count checks, exact file hashes, canonical hashes, and its own write-once publication protocol.

The child receives the controller worker-plan path and SHA as `--ticket` and `--expected-ticket-sha256`, plus a separate private failure path. It does not receive the outer authorization ticket as its controller ticket. The runner retains the V4 headroom guard, 128 MiB parent/child address-space and sampled-tree RSS limits, owned-process observer, cleanup, source-pin snapshots, timeout and log caps. It does not use process-lifetime `ru_maxrss` as a tree-stage measurement.

The authorization only permits one bounded private projection batch read for review. It does not authorize normalized/index/old-raw reads, training, GPU use, release, or replay. The controller's candidate semantic labels remain unadjudicated and are not a training-release signal.

`test_authorization.py` contains pure synthetic boundary cases. They are declared but unrun; no fixture status is inherited from the V4 runner.

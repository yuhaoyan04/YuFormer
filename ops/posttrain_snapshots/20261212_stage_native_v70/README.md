# Bounded long-stage metadata/control diagnostic snapshot

This snapshot contains public code and tiny synthetic DCP fixtures only. It preserves the qualified collector and worker implementations; source pins name every included input. Run the three test files with the project CPU Torch environment and this directory on PYTHONPATH. Synthetic state is created under TMPDIR, which must support directory rename.

The collector binds an exact stage/run/attempt observation to a root-issued scope and worker ticket. It observes metadata and 335 selected control entries: six counters, 164 Adam step values, 164 LR values, and one bounded eight-rank RNG descriptor payload. The builder only produces NOT_EXECUTED_TICKET_CANDIDATE and requires separate fresh root authority. Builder, collector and worker reads require a combined explicit reservation; a builder result does not authorize a collector execution.

The tests create new small CPU metadata/control files. They do not read real PT state, weights, Adam moments, dataset contents, or actual training RNG. Full tensor finiteness, RNG engine restoration, actual stage-attempt provenance, capability admission and GPU qualification remain open. A synthetic PASS never admits production training. The real controller and its protected source closure remain unchanged.

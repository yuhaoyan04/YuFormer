# Guarded PT/SFT/RL meta namespace test

Run from the repository root with the pinned CPU test environment and CUDA hidden. The test constructs only meta-device graphs for the exact1,516,600,064-parameter preset, compares165 state entries across PT/SFT/RL, checks shape/dtype/tied Parameter identity, and blocks large non-meta ATen allocation before delegation. It leaves Torch factories intact and tests explicit device=None. Initializer entrypoints are meta-only no-ops; no forward or weight initialization algorithm runs.

This is symbolic module-graph coverage. It never loads real model weights, parent checkpoints or corpus data. Full Trainer construction, FSDP/DTensor, actual DCP key matching and dtype/tied-storage restoration, GPU/HBM and trusted parent admission remain separate qualifications. SOURCE_PINS.json is a frozen preexecution declaration; QUALIFICATION.json, when present, records the public-location execution.

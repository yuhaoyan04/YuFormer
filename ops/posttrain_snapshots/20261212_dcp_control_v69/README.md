# Known synthetic DCP control format diagnostics (V69)

This immutable experiment parses known tiny CPU-writer metadata, Torch ZIP control records and eight synthetic RNG descriptors. It is not an actual training checkpoint loader or finite/restore certificate. Production training sources, leases and environments are unchanged.

The root candidate passed30 tests under128MiB AS/tree, with no Torch/NumPy imports or GPU API calls. The retained RNG parser uses a restricted stdlib Unpickler with approved local wrappers only, never an unrestricted pickle fallback. This portable copy separately passed30 tests (status SHA a5da6405eea1e344ef2c67220c0b98471a43baaf441377fc2d19ea5b05d373d8), peak tree RSS41,472,000B, pins stable and no descendants. Earlier two preflights were refused at the unchanged root raw17GiB admission floor before a child started; they remain separate records. Synthetic writer fixture generation itself used installed CPU Torch in a separate bounded process; fixture checkpoint world size is1, opaque synthetic RNG descriptor count is8.

From this directory, in an isolated shell with Python3.10+, set `ulimit -v 131072` and run `python3 -m unittest -v test_dcp_metadata_decoder test_synthetic_torch_dcp_fixture test_control_zip_decoder test_dcp_control_crossjoin test_adversarial_contract`. Hide CUDA devices and set BLAS/OMP threads to1. No external assets are needed.

`BytesStorageMetadata` may have no BUILD opcode; tensor controls require explicit shape/dtype/chunk/FQN binding. cuda:0..7 are inert location labels. uint8 descriptor payload is the full backing storage, so consumers must check or slice storage_offset/numel before decoding the logical vector. Unknown globals, unsupported matrices/control shapes, cyclic trees and ZIP size mismatch fail closed.

The hand-written fixture fixes and oracle base64/hash normalization are separate from decoder compatibility fixes; failed attempts are retained locally. These fixtures do not prove an actual Torch RNG engine accepts synthetic vectors, full model/Adam finiteness, distributed world8 checkpoint restore, or current stage/attempt provenance. Those gates remain OPEN.

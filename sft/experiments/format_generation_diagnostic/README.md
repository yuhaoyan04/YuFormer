# Procedural generation diagnostic

This experiment uses the actual YuFormer decoder, the SFT chat encoder/parser,
and 64 deterministic arithmetic prompts with four exact output formats.
Run baseline and candidate arms separately under an eight-rank Root-issued node
reservation and fresh asset scopes. The JSON plan binds source, model, tokenizer,
checkpoint, context and decoding identities; private execution plans and assets
are not published here. No optimizer update occurs.

The loader uses TorchTitan's actual flattened on-disk model keys. The CPU
roundtrip test invokes the pinned native state transformations and real tiny
DCP save/load, including tied weights. The worker allocates the full model on
CUDA through meta initialization and fences each generation step.

Response diagnostics are bounded to 2 MiB and contain only these own procedural
prompts' model outputs. Treat them as private diagnostic artifacts. The metric
is a small synthetic test, not an official benchmark or a general capability
claim. Strict format failures remain failures.

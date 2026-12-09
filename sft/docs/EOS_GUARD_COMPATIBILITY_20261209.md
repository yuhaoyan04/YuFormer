# EOS guard compatibility check (2026-12-09)

## Purpose and boundary

`packing.py::validate_tokenizer_contract` now rejects a tokenizer when the frozen EOS special token does not have ID 0. The V5 pilot receipts were produced against the prior `packing.py` bytes, so those receipts must remain bound to their original source SHA. This check does not rewrite or refresh any receipt and does not re-open old pack arrays, SQLite databases, or source datasets.

The new tool produces a narrow, source-bound receipt only after all checks succeed. Its scope is limited to:

1. The baseline is exactly `a9b74161a6c3f117e48447a8901d18f5211f64ec:sft/src/yuformer_sft/packing.py`, SHA-256 `6e9e28b5d6560f87135e46c3fa2c2fce6d71f400ec74e8e37d0efe77c3d9d2ab`.
2. The current module AST is exactly the baseline AST plus one exact guard, `if ids[EOS_TOKEN] != 0: raise ValueError(...)`, immediately before the pre-existing `return ids`. Removing that node must reproduce the full baseline module AST. Encoding, rendering, token order, and all other module statements therefore remain AST-identical.
3. The existing V5 pilot index, SHA-256 `20e788ea0ca28c660091e3e10b5822511891e1849b21394649e0969941649120`, and its 12 indexed producer/audit JSON receipts match their recorded byte hashes. Their `packing.py` source pin must be the historical SHA above; all other pinned source files must still match their historical hashes. A metadata-only inspection checked all 12 receipt bytes and all 13 other pinned source files successfully. These receipts remain experimental historical evidence.
4. The frozen tokenizer JSON is `tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json`, SHA-256 `5dd6bb3f9f587c301e2bb6bb8c987b725fa04d5c49230849038c7d7ec8c5cf9e`. The probe loads it using the native Rust `tokenizers.Tokenizer` API and calls the current `validate_tokenizer_contract`, checking every required special token is present, atomic, uniquely assigned, and EOS is ID 0.
5. The new receipt is published through [`publication.py`](../src/yuformer_sft/publication.py), currently SHA-256 `78fd3417797078b17127b0164bf6f97ec601a2a989b12843831e76ee303c0052`, and records its source SHA, exact API and write-once contract, plus the helper-test source SHA `294d5fd74553f79e2817d4ca8a0cdc253afd3ee3d2172274e447bf09147f37c2`. The tool creates and fsyncs a same-directory private partial, then calls `publish_partial_once(partial_path, destination_path)`. The helper serializes cooperating writers with a persistent per-destination lock, refuses existing destinations, tries a hardlink first and uses its locked atomic-replace fallback for unsupported-link errors such as EPERM. This protocol does not protect against a writer that bypasses the helper.

The earlier v28 probe reached the compatibility check but failed while publishing on workspace `os.link` EPERM; its failure result remains historical and unchanged. No successful compatibility receipt is claimed by this document.

This is not a re-encoding of any old asset, a new full origin/pack audit, a new source-data scan, or a model-quality result. The six historical source-reencoding scopes are preserved as historical receipts only. The proof says nothing about task semantics, model quality, or a training release.

## Tool and tests

The pure-standard-library AST checker and receipt verifier are in [`qualify_sft_eos_guard_compatibility.py`](../../tools/qualify_sft_eos_guard_compatibility.py). It temporarily adds `sft/src` to `sys.path` to import the shared publisher, verifies the imported file path and source SHA, then removes that temporary path; CLI use does not require a caller-provided `PYTHONPATH`. The actual Rust tokenizer probe is in the same entry point and is intentionally separate from the unit tests. The tests in [`test_sft_eos_guard_compatibility.py`](../../tools/tests/test_sft_eos_guard_compatibility.py) cover AST guard mutations and the receipt writer integration, including an EPERM fixture, fallback publication and existing-destination refusal. The shared publisher's own [`test_publication.py`](../tests/test_publication.py) provides the lock, EPERM and competing-writer controls.

After resource scheduling, run the standard-library AST test suite:

```bash
pytest -q tools/tests/test_sft_eos_guard_compatibility.py sft/tests/test_publication.py
```

Then run the actual tokenizer probe in an environment with the project’s `tokenizers` package available. It writes a new receipt once and refuses to overwrite an existing path:

```bash
/opt/yuformer-torchtitan/bin/python tools/qualify_sft_eos_guard_compatibility.py \
  --out data/posttrain/qualifications/sft-eos-guard-compatibility-20261209-v1.json
```

No unit test or Rust tokenizer probe has been executed for this change. Work so far was limited to source/receipt metadata hash review and syntax compilation. The new compatibility result remains pending until both checks are actually run and their receipts reviewed.

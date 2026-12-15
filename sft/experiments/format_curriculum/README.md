# Procedural format curriculum diagnostic

The generator and packer are the exact sources used for the measured 99-update diagnostic. They produce 8,192 training records and 512 held-out records with balanced English/Chinese and four formats: integer, `Result:`, JSON and answer tags. Python arithmetic checks every target. Splits share no mathematical family, and both exclude the 63 unique families represented by the original 64 diagnostic prompts.

`generate_synthetic_sft_curriculum.py` requires an explicit source ID, source revision, license assertion and its own algorithm SHA. It marks those caller assertions as unverified diagnostic provenance; it does not issue a training-data release.

`pack_format_curriculum.py` takes `--plan` and `--plan-sha256`. Its plan binds the exact train/validation JSONL and final-tokenizer bytes with SHA, seven-field file identities and a single read pass. It validates all records, targets and family exclusions, encodes without truncation, and verifies assistant-only labels and EOS 0 in persisted 512-token packs. An operator must issue a fresh local plan; actual data paths and plans are not stored here.

The measured packs contained 792 training packs (788 real, four padding) and 56 validation packs (50 real, six padding), giving 99 updates at eight global packs/update. All 8,704 supervised turns retained EOS 0. Native SFT model/data/source and optimizer identities remain bound; `UNBOUND_SYNTHETIC_CANDIDATE` is preserved.

The corresponding full-size run starts from the earlier SFT checkpoint with a new optimizer, scheduler and data cursor. Strict format scores improved from 0/64 to 64/64, but format-compliant correct answers reached only 33/64. This short curriculum diagnoses formatting; broader instruction following, mathematical reasoning and retention remain separate requirements. See [readiness](../../../docs/POSTTRAIN_READINESS.md).

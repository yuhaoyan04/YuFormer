#!/usr/bin/env python3
"""Create a fresh synthetic-only tiny SFT contract for the GPU probe."""
import argparse
import json
import os
from pathlib import Path
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    if not a.fixture_dir.is_absolute() or not a.out_dir.is_absolute():
        raise ValueError("fixture and output directories must be absolute")
    a.fixture_dir.mkdir(parents=True, exist_ok=False)
    a.out_dir.mkdir(parents=True, exist_ok=False)
    env_names = ("YUFORMER_TORCHTITAN_ROOT", "YUFORMER_SFT_SRC", "YUFORMER_MODEL_SRC",
                 "YUFORMER_PRETRAIN_ADAPTER_ROOT", "YUFORMER_SFT_ADAPTER_ROOT")
    roots = [os.environ.get(name) for name in env_names]
    if any(not value or not Path(value).is_absolute() for value in roots):
        raise ValueError("Root launcher must provide the five pinned source roots")
    sys.path[:0] = roots[1:]

    import yaml
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
    from yuformer_sft.offline_dataset import build_packs, file_sha
    from yuformer_sft.packing import REQUIRED_SPECIAL_TOKENS

    fixture = a.fixture_dir
    vocab = {word: i for i, word in enumerate(
        [*REQUIRED_SPECIAL_TOKENS, "[UNK]", "user", "assistant", "q", "a"])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(token, special=True) for token in REQUIRED_SPECIAL_TOKENS])
    tokenizer_path = fixture / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    def records(split: str, count: int):
        return [{"sample_id": f"synthetic-{split}-{i}", "split": split,
                 "messages": [{"role": "user", "content": f"q {i}"},
                              {"role": "assistant", "content": f"a {i}"}],
                 "metadata": {"use": "sft", "quality": {"decision": "candidate"}}}
                for i in range(count)]

    manifests = {}
    for split, count in (("train", 32), ("validation", 8)):
        destination = fixture / split
        build_packs(records(split, count), destination, tokenizer=tokenizer,
                    tokenizer_sha256=file_sha(tokenizer_path), input_identity={"fixture": True},
                    seq_len=32, alignment_packs=8, split=split)
        manifests[split] = str(destination / "manifest.json")
    train_manifest = json.loads(Path(manifests["train"]).read_text())
    steps = train_manifest["num_packs"] // 8
    if train_manifest["num_packs"] % 8 or steps < 2:
        raise ValueError("synthetic builder produced fewer than two complete 8-rank updates")

    model_config = fixture / "tiny_model.yaml"
    model_config.write_text(yaml.safe_dump({"presets": {"tiny": {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
        "max_seq_len": 32, "window_size": 4, "attention_every": 2,
        "rope_percent": 0.5, "qk_norm": True, "attention_output_gate": True,
        "tie_word_embeddings": True}}}, sort_keys=True))
    contract = {
        "backend": "torchtitan-v0.3.0", "mode": "qualification", "seed": 17,
        "out_dir": str(a.out_dir), "source_roots": roots,
        "model": {"preset": "tiny", "configs": str(model_config), "vocab_size": 64,
                  "base_checkpoint": None},
        "data": {"train_manifest": manifests["train"], "tokenizer": str(tokenizer_path),
                 "validation_manifests": [manifests["validation"]],
                 "validation_cohorts": ["synthetic"]},
        "parallel": {"world_size": 8, "replicate_degree": 2, "shard_degree": 4},
        "train": {"micro_batch_size": 1, "grad_accum": 1, "activation_checkpointing": False,
                  "save_every": 1, "keep_every": 8, "eval_every": steps, "log_every": 1},
        "optim": {"schedule": "sft-actual-update-warmup-cosine-v1", "lr": 1e-4,
                  "warmup_steps": 1, "min_lr_ratio": 0.1, "weight_decay": 0.01,
                  "clip_grad": 1.0, "adam_betas": [0.9, 0.95], "adam_eps": 1e-8},
        "attention": {"backend": "sdpa"}, "compile": {"enable": False},
        "loss": {"num_chunks": 2},
        "hardware": {"gpu_name": "NVIDIA H800", "bf16_dense_peak_flops_per_device": 989e12},
    }
    path = fixture / "contract.json"
    path.write_text(json.dumps(contract, sort_keys=True) + "\n")
    print(json.dumps({"status": "SYNTHETIC_CONTRACT_CREATED_NOT_QUALIFICATION",
                      "contract": str(path), "steps": steps,
                      "train_packs": train_manifest["num_packs"], "world_size": 8}, sort_keys=True))


if __name__ == "__main__":
    main()

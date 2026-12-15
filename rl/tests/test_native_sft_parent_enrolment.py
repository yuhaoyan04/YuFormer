"""Actual tiny SFT manager DCP to cold RL parent proof, without real data."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.stateful import Stateful
from tokenizers import Tokenizer, models, pre_tokenizers, AddedToken
import yaml

ROOT = Path(os.environ.get("YUFORMER_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path[:0] = [str(ROOT / item) for item in (
    "model/src", "pretrain/backends/torchtitan", "sft/backends/torchtitan",
    "rl/backends/torchtitan",
)]

from yuformer_sft.packing import REQUIRED_SPECIAL_TOKENS
from yuformer_sft.offline_dataset import build_packs, file_sha
from yuformer_sft_ext.config import build_config
from yuformer_sft_ext.runtime import SFTTrainer
from yuformer_rl_ext.native_sft_parent_enrolment import enrol_native_sft_parent


def _tiny_contract(tmp_path):
    vocab = {word: i for i, word in enumerate(
        [*REQUIRED_SPECIAL_TOKENS, "[UNK]", "user", "assistant", "q", "a"])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(token, special=True) for token in REQUIRED_SPECIAL_TOKENS])
    token_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(token_path))

    def records(split, count):
        return [{"sample_id": f"{split}-{index}", "split": split,
                 "messages": [{"role": "user", "content": "q " + str(index)},
                              {"role": "assistant", "content": "a " + str(index)}],
                 "metadata": {"use": "sft", "quality": {"decision": "candidate"}}}
                for index in range(count)]

    for split, count in (("train", 4), ("validation", 4)):
        build_packs(records(split, count), tmp_path / split, tokenizer=tokenizer,
                    tokenizer_sha256=file_sha(token_path), input_identity={"fixture": True},
                    seq_len=32, alignment_packs=2, split=split)
    model_path = tmp_path / "model.yaml"
    model_path.write_text(yaml.safe_dump({"presets": {"supported-16k": {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
        "max_seq_len": 32, "window_size": 4, "attention_every": 2,
        "rope_percent": .5, "qk_norm": True, "attention_output_gate": True,
        "tie_word_embeddings": True,
    }}}))
    return {
        "backend": "torchtitan-v0.3.0", "mode": "qualification", "seed": 17,
        "out_dir": str(tmp_path / "run"),
        "source_roots": [str(Path(sys.modules["torchtitan.trainer"].__file__).resolve().parents[1]),
                         str(ROOT / "sft/src"), str(ROOT / "model/src"),
                         str(ROOT / "pretrain/backends/torchtitan"),
                         str(ROOT / "sft/backends/torchtitan")],
        "model": {"preset": "supported-16k", "configs": str(model_path),
                  "vocab_size": 64, "base_checkpoint": None},
        "data": {"train_manifest": str(tmp_path / "train/manifest.json"),
                 "tokenizer": str(token_path),
                 "validation_manifests": [str(tmp_path / "validation/manifest.json")],
                 "validation_cohorts": ["fixture"]},
        "parallel": {"world_size": 1, "replicate_degree": 1, "shard_degree": 1},
        "train": {"micro_batch_size": 1, "grad_accum": 1,
                  "activation_checkpointing": False, "save_every": 2,
                  "keep_every": 10, "eval_every": 2, "log_every": 1},
        "optim": {"schedule": "sft-actual-update-warmup-cosine-v1", "lr": 1e-4,
                  "warmup_steps": 1, "min_lr_ratio": .1, "weight_decay": .01,
                  "clip_grad": 1.},
        "attention": {"backend": "sdpa"}, "compile": {"enable": False},
        "loss": {"num_chunks": 2},
        "hardware": {"gpu_name": "NVIDIA H800", "bf16_dense_peak_flops_per_device": 989e12},
        "checkpoint": {"async_mode": "disabled"},
    }


class _TinyCursor(Stateful):
    def __init__(self):
        self.consumed_global_packs = 0

    def state_dict(self):
        return {"consumed_global_packs": self.consumed_global_packs}

    def load_state_dict(self, state):
        self.consumed_global_packs = int(state["consumed_global_packs"])


def _write_existing_runtime_accounting(run_root, cfg, targets=12):
    record = {"status": "PASS_ACCOUNTING_NOT_CAPABILITY", "identity": cfg.sft_identity,
              "step": cfg.training.steps,
              "global_pack_cursor": cfg.training.steps * cfg.training.global_batch_size,
              "global_assistant_targets": targets}
    (run_root / "sft_training_accounting.json").write_text(
        json.dumps(record, sort_keys=True) + "\n")


def _save_real_tiny_sft_manager(contract, tmp_path):
    cfg = build_config(contract)
    run_root = Path(cfg.dump_folder)
    run_root.mkdir()
    model = cfg.model_spec.model.build()  # tiny test fixture only
    cfg.optimizer.implementation = "for-loop"
    optimizers = cfg.optimizer.build(model_parts=[model])
    schedulers = cfg.lr_scheduler.build(optimizers=optimizers, training_steps=cfg.training.steps)
    cursor = _TinyCursor()
    trainer = SFTTrainer.__new__(SFTTrainer)
    trainer.config = SimpleNamespace(sft_identity=cfg.sft_identity)
    trainer._sft_terminal = False
    trainer._sft_checkpoint_poisoned = False
    trainer.step = 0
    trainer.ntokens_seen = 0
    trainer._assistant_targets = 12
    trainer.dataloader = cursor

    manager = cfg.checkpoint.build(
        dataloader=cursor, model_parts=[model], optimizers=optimizers,
        lr_schedulers=schedulers, states={"train_state": trainer},
        sd_adapter=None, base_folder=str(run_root))
    if dist.is_initialized():
        raise AssertionError("tiny enrolment draft requires an isolated one-rank test process")
    init_file = tmp_path / "gloo-init"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    try:
        for _ in range(cfg.training.steps):
            optimizers.zero_grad(set_to_none=True)
            for parameter in model.parameters():
                parameter.grad = torch.full_like(parameter, 0.125)
            optimizers.step()
            schedulers.step()
            trainer.step += 1
            cursor.consumed_global_packs = trainer.step * cfg.training.global_batch_size
            trainer.ntokens_seen = cursor.consumed_global_packs * cfg.training.seq_len
        assert manager.save(cfg.training.steps, last_step=True)
        checkpoint = Path(manager._create_checkpoint_id(cfg.training.steps))
        _write_existing_runtime_accounting(run_root, cfg)
        from yuformer_rl.schema4_sampler_worker import _prefixed_weight_digest
        live_weight_sha = _prefixed_weight_digest(model.state_dict())
    finally:
        manager.close()
        dist.destroy_process_group()
    return cfg, checkpoint, live_weight_sha


def test_real_tiny_sft_manager_native_dcp_enrolment_roundtrip_and_no_overwrite(tmp_path):
    contract = _tiny_contract(tmp_path)
    model_yaml = Path(contract["model"]["configs"])
    model_yaml.write_bytes(model_yaml.read_bytes().replace(b"\n", b"\r\n"))
    cfg, checkpoint, live_weight_sha = _save_real_tiny_sft_manager(contract, tmp_path)
    result = enrol_native_sft_parent(checkpoint, contract)
    descriptor_path = checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")
    descriptor = json.loads(descriptor_path.read_bytes())
    assert result["descriptor_path"] == str(descriptor_path)
    assert descriptor["schema"] == "yuformer-native-sft-parent-enrolment-v1"
    assert descriptor["status"] == "NATIVE_SFT_INTEGRITY_ENROLLED_NOT_MODEL_RELEASE"
    assert descriptor["formal_release"] is False
    assert descriptor["sft_identity_sha256"] == cfg.sft_identity
    assert descriptor["step"] == cfg.training.steps
    assert descriptor["scheduler_epoch"] == cfg.training.steps
    assert descriptor["global_pack_cursor"] == cfg.training.steps * cfg.training.global_batch_size
    assert descriptor["global_assistant_targets"] == 12
    assert descriptor["model_config_yaml_utf8"].encode("utf-8") == model_yaml.read_bytes()
    assert descriptor["parameter_dtype"] == "torch.float32"
    assert descriptor["assistant_targets_source"] == "sft_training_accounting.json"
    assert descriptor["model_weight_sha256"] == live_weight_sha
    import yuformer_rl_ext.native_sft_checkpoint_reader as native_reader
    reader_sha=hashlib.sha256(Path(native_reader.__file__).read_bytes()).hexdigest()
    proof=native_reader.verify_native_sft_parent(checkpoint_path=checkpoint,
        model_config_sha256=descriptor['model_config_sha256'],world_size=1,
        reader_contract_sha256=reader_sha)
    assert proof.parent_run_identity_sha256==cfg.sft_identity
    assert proof.parent_step==cfg.training.steps
    assert proof.manifest_sha256==result['descriptor_sha256']
    assert proof.marker_sha256==descriptor['metadata_sha256']
    assert proof.expected_actor_weight_sha256_by_rank=={'0':live_weight_sha}
    before = descriptor_path.read_bytes()
    with pytest.raises(FileExistsError, match="create-only"):
        enrol_native_sft_parent(checkpoint, contract)
    assert descriptor_path.read_bytes() == before


def test_wrong_contract_identity_clock_or_model_preset_does_not_publish(tmp_path):
    contract = _tiny_contract(tmp_path)
    cfg, checkpoint, live_weight_sha = _save_real_tiny_sft_manager(contract, tmp_path)
    wrong = json.loads(json.dumps(contract))
    wrong["seed"] += 1
    with pytest.raises(ValueError, match="accounting"):
        enrol_native_sft_parent(checkpoint, wrong)
    assert not (checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")).exists()

    wrong_preset = json.loads(json.dumps(contract))
    wrong_preset["model"]["preset"] = "missing-preset"
    with pytest.raises(ValueError):
        enrol_native_sft_parent(checkpoint, wrong_preset)
    assert not (checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")).exists()

    accounting = Path(cfg.dump_folder) / "sft_training_accounting.json"
    old = json.loads(accounting.read_text())
    old["step"] += 1
    accounting.write_text(json.dumps(old, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="accounting"):
        enrol_native_sft_parent(checkpoint, contract)
    assert not (checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")).exists()


def test_reader_or_source_mutation_failure_leaves_no_complete_descriptor(tmp_path, monkeypatch):
    contract = _tiny_contract(tmp_path)
    _, checkpoint, _live_weight_sha = _save_real_tiny_sft_manager(contract, tmp_path)
    import yuformer_rl_ext.native_sft_checkpoint_reader as reader_module
    original = reader_module.read_native_sft_checkpoint

    def mutate_after_read(**kwargs):
        result = original(**kwargs)
        shard = next(path for path in checkpoint.rglob("*")
                     if path.is_file() and path.name != ".metadata")
        shard.write_bytes(shard.read_bytes() + b"mutation")
        return result

    monkeypatch.setattr(reader_module, "read_native_sft_checkpoint", mutate_after_read)
    with pytest.raises(ValueError, match="changed during enrolment"):
        enrol_native_sft_parent(checkpoint, contract)
    assert not (checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")).exists()

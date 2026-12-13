"""Root-run synthetic packer integration; Synthetic inputs only."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "sft" / "src"
sys.path.insert(0, str(SOURCE))
import yuformer_sft.offline_dataset as offline_dataset
from yuformer_sft.offline_dataset import build_packs


SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|think_start|>",
            "<|think_end|>", "<|tool_call_start|>", "<|tool_call_end|>")
SPECIAL_IDS = {token: i for i, token in enumerate(SPECIALS)}


def test_sourcebyte_packer_module_is_from_isolated_candidate():
    assert Path(offline_dataset.__file__).resolve() == (SOURCE / "yuformer_sft" / "offline_dataset.py").resolve()


class _Encoded:
    def __init__(self, ids): self.ids = ids


class SyntheticTokenizer:
    def token_to_id(self, token): return SPECIAL_IDS.get(token)
    def encode(self, text, add_special_tokens=False):
        ids = []
        i = 0
        while i < len(text):
            match = next((token for token in SPECIALS if text.startswith(token, i)), None)
            if match is not None:
                ids.append(SPECIAL_IDS[match]); i += len(match)
            else:
                ids.append(ord(text[i]) + 16); i += 1
        return _Encoded(ids)


def _sha(raw): return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _registry(path, blocked_id, messages):
    value = {
        "schema_version": 2,
        "status": "REVIEW_BLOCKER_ANNOTATIONS_NOT_TRAINING_RELEASE",
        "registry_id": "synthetic-sourcebyte-registry-v2",
        "source_output_sha256": "a" * 64,
        "selector_kind": "source_byte_v1",
        "source_recipe_sha256": "b" * 64,
        "source_implementation_sha256": "c" * 64,
        "root_review_inventory_sha256": "d" * 64,
        "records": [{
            "selector_kind": "source_byte_v1",
            "sample_id_sha256": _sha(blocked_id.encode("utf-8")),
            "decision": "review",
            "positive_supervision": "EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED",
            "source_file_sha256": "e" * 64, "source_asset_sha256": "a" * 64,
            "source_file_bytes": 1024,
            "source_byte_offset": 128,
            "source_line_bytes": 512,
            "source_line_sha256": "f" * 64,
            "messages_sha256": _sha(_canonical(messages)),
            "root_review_evidence_sha256": "9" * 64,
        }],
    }
    raw = _canonical(value)
    path.write_bytes(raw)
    return value, _sha(raw)


def _record(sample_id):
    messages = [{"role": "user", "content": "Synthetic question."},
                {"role": "assistant", "content": "Synthetic answer."}]
    return {"sample_id": sample_id, "split": "train", "messages": messages,
            "metadata": {"use": "sft_math", "quality": {"decision": "candidate"},
                         "source_id": "synthetic", "source_asset_sha256": "a" * 64}}


def _identity(registry_sha):
    return {"stage": "8k", "split": "train", "release_blocker_registry_sha256": registry_sha,
            "release_blocker_selector_kind": "source_byte_v1",
            "release_blocker_source_output_sha256": "a" * 64,
            "release_blocker_source_recipe_sha256": "b" * 64,
            "release_blocker_source_implementation_sha256": "c" * 64,
            "release_blocker_root_review_inventory_sha256": "d" * 64}


def test_packer_rejects_sourcebyte_blocked_canonical_sample_id(tmp_path):
    blocked_id = "ab" * 32
    messages = _record(blocked_id)["messages"]
    path = tmp_path / "registry.json"
    _, registry_sha = _registry(path, blocked_id, messages)
    out = tmp_path / "blocked-packs"
    with pytest.raises(ValueError, match="exact sample is blocked"):
        build_packs([_record(blocked_id)], out, tokenizer=SyntheticTokenizer(),
                    tokenizer_sha256="7" * 64, input_identity=_identity(registry_sha),
                    seq_len=64, alignment_packs=1, split="train",
                    blocker_registry_path=path, blocker_registry_sha256=registry_sha)
    assert out.is_dir()
    assert not (out / "manifest.json").exists()


def test_packer_manifest_binds_all_sourcebyte_pins_and_rechecks_safe_id(tmp_path):
    blocked_id = "ab" * 32
    safe_id = "cd" * 32
    messages = _record(blocked_id)["messages"]
    path = tmp_path / "registry.json"
    _, registry_sha = _registry(path, blocked_id, messages)
    out = tmp_path / "safe-packs"
    manifest = build_packs([_record(safe_id)], out, tokenizer=SyntheticTokenizer(),
                           tokenizer_sha256="7" * 64, input_identity=_identity(registry_sha),
                           seq_len=64, alignment_packs=1, split="train",
                           blocker_registry_path=path, blocker_registry_sha256=registry_sha)
    binding = manifest["release_blocker_registry"]
    assert binding["schema_version"] == 2
    assert binding["selector_kind"] == "source_byte_v1"
    assert binding["source_recipe_sha256"] == "b" * 64
    assert binding["source_implementation_sha256"] == "c" * 64
    assert binding["root_review_inventory_sha256"] == "d" * 64
    assert binding["checked_records"] == 1 and binding["blocked_matches"] == 0


def test_packer_requires_external_recipe_and_implementation_identity_pins(tmp_path):
    blocked_id = "ab" * 32
    path = tmp_path / "registry.json"
    _, registry_sha = _registry(path, blocked_id, _record(blocked_id)["messages"])
    identity = _identity(registry_sha)
    identity.pop("release_blocker_source_implementation_sha256")
    out = tmp_path / "missing-source-pin"
    with pytest.raises(ValueError, match="bind every source-byte blocker pin"):
        build_packs([_record("cd" * 32)], out, tokenizer=SyntheticTokenizer(),
                    tokenizer_sha256="7" * 64, input_identity=identity,
                    seq_len=64, alignment_packs=1, split="train",
                    blocker_registry_path=path, blocker_registry_sha256=registry_sha)
    assert not out.exists()


def test_packer_rejects_mismatched_recipe_and_review_inventory_pins(tmp_path):
    blocked_id = "ab" * 32
    path = tmp_path / "registry.json"
    _, registry_sha = _registry(path, blocked_id, _record(blocked_id)["messages"])
    for field, value in (("release_blocker_source_recipe_sha256", "8" * 64),
                         ("release_blocker_root_review_inventory_sha256", "6" * 64)):
        identity = _identity(registry_sha)
        identity[field] = value
        out = tmp_path / (field + "-mismatch")
        with pytest.raises(ValueError, match="bind every source-byte blocker pin"):
            build_packs([_record("cd" * 32)], out, tokenizer=SyntheticTokenizer(),
                        tokenizer_sha256="7" * 64, input_identity=identity,
                        seq_len=64, alignment_packs=1, split="train",
                        blocker_registry_path=path, blocker_registry_sha256=registry_sha)
        assert not out.exists()


def test_empty_sourcebyte_identity_fields_are_not_ignored_without_registry(tmp_path):
    identity = {"stage": "8k", "split": "train", "release_blocker_selector_kind": None}
    out = tmp_path / "unconsumed-empty-sourcebyte-claim"
    with pytest.raises(ValueError, match="claims a blocker registry that was not consumed"):
        build_packs([_record("cd" * 32)], out, tokenizer=SyntheticTokenizer(),
                    tokenizer_sha256="7" * 64, input_identity=identity,
                    seq_len=64, alignment_packs=1, split="train")
    assert not out.exists()

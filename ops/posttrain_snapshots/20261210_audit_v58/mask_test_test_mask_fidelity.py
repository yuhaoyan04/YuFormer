"""Synthetic-only tests; root must run these after source review/guarding."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import struct
import sys
from pathlib import Path

import pytest

REPO = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer")
CANDIDATE_DIR = Path(__file__).resolve().parent
WORKER_PATH = (CANDIDATE_DIR / "worker.py").resolve()
CANDIDATE_MANIFEST_PATH = CANDIDATE_DIR / "candidate_manifest.json"
CANDIDATE_MANIFEST_BYTES = CANDIDATE_MANIFEST_PATH.read_bytes()
CANDIDATE_MANIFEST = json.loads(CANDIDATE_MANIFEST_BYTES.decode("utf-8"))
PLAN = json.loads((CANDIDATE_DIR / "plan.json").read_text(encoding="utf-8"))
assert hashlib.sha256(CANDIDATE_MANIFEST_BYTES).hexdigest() == PLAN["candidate_manifest_sha256"]
assert PLAN["candidate_worker_sha256"] == CANDIDATE_MANIFEST["worker"]["sha256"]
assert PLAN["candidate_tests_sha256"] == CANDIDATE_MANIFEST["tests"]["sha256"]
assert PLAN["candidate_worker_path"] == CANDIDATE_MANIFEST["worker"]["path"]
assert PLAN["candidate_tests_path"] == CANDIDATE_MANIFEST["tests"]["path"]
assert (CANDIDATE_DIR / CANDIDATE_MANIFEST["worker"]["path"]).resolve() == WORKER_PATH
assert hashlib.sha256(WORKER_PATH.read_bytes()).hexdigest() == CANDIDATE_MANIFEST["worker"]["sha256"]
assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == CANDIDATE_MANIFEST["tests"]["sha256"]
assert (CANDIDATE_DIR / CANDIDATE_MANIFEST["tests"]["path"]).resolve() == Path(__file__).resolve()
sys.path.insert(0, str(REPO / "sft" / "src"))
_WORKER_SPEC = importlib.util.spec_from_file_location("sft_mask_fidelity_audit_v3_worker", WORKER_PATH)
assert _WORKER_SPEC is not None and _WORKER_SPEC.loader is not None
worker = importlib.util.module_from_spec(_WORKER_SPEC)
sys.modules[_WORKER_SPEC.name] = worker
_WORKER_SPEC.loader.exec_module(worker)
assert Path(worker.__file__).resolve() == WORKER_PATH
from yuformer_sft.data_contract import validate_record
from yuformer_sft.offline_dataset import PackedDataset, build_packs
from yuformer_sft.packing import (
    EOS_TOKEN, IM_END, IM_START, REQUIRED_SPECIAL_TOKENS,
    chat_contract_sha256, encode_chat, render_chat, validate_tokenizer_contract,
)


TOKENIZER_SHA = hashlib.sha256(b"fixture tokenizer identity; no tokenizer asset").hexdigest()
SOURCE_PINS = {
    "sft/src/yuformer_sft/__init__.py": {"bytes": 309, "sha256": "e62914fee12116026ef0e4ac3d77b204119642ec3b2888ad4e032f6679ffdc0c"},
    "sft/src/yuformer_sft/packing.py": {"bytes": 6819, "sha256": "be7e0b77916b4de66ab132ff4f7b07aeb34d6039f471109dd0d44ef697835b0e"},
    "sft/src/yuformer_sft/data_contract.py": {"bytes": 10260, "sha256": "ccf17cb82924b1e9114b8305c58b020c3e986d260dbd4778bff91283b7174ca8"},
    "sft/src/yuformer_sft/offline_dataset.py": {"bytes": 16163, "sha256": "861dfa41d519383c53e642a884458ea13b1c0dc309a9294964c7bbbaaa12ccd2"},
    "sft/src/yuformer_sft/training.py": {"bytes": 4689, "sha256": "8955fd35d5987b7cc0478f2e5dab498c3445513976ee2cea74d1af505ca06fc5"},
    "sft/src/yuformer_sft/packed_attention.py": {"bytes": 4659, "sha256": "c5b21c2d45a222aa52e0db4415c86d7922d8dac5b1c4c6752eeb4e58a83ef338"},
    "sft/backends/torchtitan/yuformer_sft_ext/data.py": {"bytes": 1655, "sha256": "a09ca943e18616d40252a0d085b5476f14840ee871744c4cad6f969d55e2c1d3"},
    "sft/backends/torchtitan/yuformer_sft_ext/model.py": {"bytes": 1319, "sha256": "8616ffd852a42b22bb0da6e253be943cb4cce02f8502cca32b8b0f0ae81baa2e"},
    "sft/backends/torchtitan/yuformer_sft_ext/runtime.py": {"bytes": 6752, "sha256": "e3a2e949d09dfdbadda3d1726da60c35b9ee03f071c1bf512a1796429dc7291a"},
    "sft/scripts/materialize_curated_packs.py": {"bytes": 3058, "sha256": "e52d7fec90cd7fb61ae2731e28c92332fa03ab56b642d652496035e7ee3a1543"},
}


class TinyTokenizer:
    """Deterministic test double implementing the production TokenizerLike API."""

    def __init__(self):
        self.special = {token: index for index, token in enumerate(REQUIRED_SPECIAL_TOKENS)}
        self.pattern = re.compile(r"<\|[^|]+\|>|\S+")

    def token_to_id(self, token):
        return self.special.get(token)

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        ids = []
        for part in self.pattern.findall(text):
            if part in self.special:
                ids.append(self.special[part])
            else:
                ids.append(7 + int(hashlib.sha256(part.encode("utf-8")).hexdigest()[:7], 16))
        return ids


def _record(sample_id, messages, *, split="train"):
    return {
        "sample_id": sample_id,
        "source": "synthetic-fixture",
        "source_revision": "a" * 40,
        "license": "fixture-only",
        "split": split,
        "messages": messages,
        "metadata": {"use": "sft", "quality": {"decision": "candidate"}},
    }


def _identity(path):
    st = path.stat(follow_symlinks=False)
    return {
        "device": st.st_dev, "inode": st.st_ino, "bytes": st.st_size,
        "mode": st.st_mode & 0o7777, "nlink": st.st_nlink,
        "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns,
    }


def _file_pin(path, digest=None):
    data = path.read_bytes()
    return {"path": str(path), "bytes": len(data),
            "sha256": digest or hashlib.sha256(data).hexdigest(), "stat": _identity(path)}


def _source_api():
    import yuformer_sft.data_contract as dc
    import yuformer_sft.packing as pk
    return {
        "render_chat": pk.render_chat,
        "encode_chat": pk.encode_chat,
        "validate_tokenizer_contract": pk.validate_tokenizer_contract,
        "chat_contract_sha256": pk.chat_contract_sha256,
        "validate_record": dc.validate_record,
        "source_pins": SOURCE_PINS,
    }


def _build(tmp_path, records=None):
    tokenizer = TinyTokenizer()
    records = records or [
        _record("sample-a", [
            {"role": "system", "content": "follow instructions"},
            {"role": "user", "content": "Compute 2 plus 2."},
            {"role": "assistant", "reasoning_content": "Add the two values.", "content": "4"},
        ]),
        _record("sample-b", [
            {"role": "user", "content": "Look up a place."},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call-1", "type": "function", "function": {
                    "name": "lookup", "arguments": {"place": "Paris"},
                },
            }]},
            {"role": "tool", "tool_call_id": "call-1", "content": "Found one result."},
            {"role": "assistant", "content": "Here is the result."},
        ]),
    ]
    source = tmp_path / "selected.jsonl"
    source_data = b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode() for row in records)
    source.write_bytes(source_data)
    pack_dir = tmp_path / "pack"
    manifest = build_packs(iter(records), pack_dir, tokenizer=tokenizer,
                           tokenizer_sha256=TOKENIZER_SHA,
                           input_identity={"fixture": "synthetic-only"},
                           seq_len=128, alignment_packs=1, split="train")
    manifest_path = pack_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_pin = {"path": str(manifest_path), "bytes": len(manifest_bytes),
                    "sha256": hashlib.sha256(manifest_bytes).hexdigest(), "stat": _identity(manifest_path)}
    lines = source_data.splitlines(keepends=True)
    starts = []
    cursor = 0
    for line in lines:
        starts.append(cursor)
        cursor += len(line)
    records_path = pack_dir / "pack_records.jsonl"
    record_lines = records_path.read_bytes().splitlines(keepends=True)
    assert len(record_lines) == 1
    source_pins = SOURCE_PINS.copy()
    api = _source_api()
    specs = []
    cursor = 0
    for sample_index, (row, line, offset) in enumerate(zip(records, lines, starts)):
        row_sha = hashlib.sha256(line).hexdigest()
        source_pin = _file_pin(source, hashlib.sha256(source_data).hexdigest())
        source_pin.update({"offset": offset, "length": len(line), "line_sha256": row_sha,
                           "sample_id": row["sample_id"], "ordinal": sample_index + 1})
        pack_line = record_lines[0]
        pack_pin = _file_pin(records_path, manifest["audit_files"]["pack_records.jsonl"]["sha256"])
        pack_pin.update({"offset": 0, "length": len(pack_line), "line_sha256": hashlib.sha256(pack_line).hexdigest(),
                         "ordinal": 1})
        array_files = {}
        for key, entry in manifest["files"].items():
            array_files[key] = _file_pin(pack_dir / entry["path"], entry["sha256"])
        specs.append({
            "schema": "yuformer-sft-mask-audit-selection-v1",
            "manifest_file": manifest_pin,
            "manifest_sha256": manifest_pin["sha256"],
            "source_line": source_pin,
            "pack_record_line": pack_pin,
            "array_files": array_files,
            "production_source_pins": source_pins,
            "sample_id_sha256": hashlib.sha256(row["sample_id"].encode()).hexdigest(),
            "pack_index": 0,
            "sample_index": sample_index,
        })
    binding = {"sha256": TOKENIZER_SHA, "bytes": 123}
    return tokenizer, binding, api, manifest_path, specs, records, source, pack_dir


def _audit(fixture, index=0):
    tokenizer, binding, api, _manifest, specs, _records, _source, _pack = fixture
    return worker.audit_selected(specs[index], tokenizer=tokenizer,
                                 tokenizer_binding=binding, production_api=api)


def _bundle_plan_for_preflight(fixture, index=0):
    tokenizer, binding, api, manifest_path, specs, _records, _source, _pack = fixture
    spec = specs[index]
    token_pin = {
        "path": str(manifest_path.parent / "fixture-tokenizer.json"),
        "bytes": binding["bytes"], "sha256": binding["sha256"],
        "stat": {"device": 1, "inode": 2, "bytes": binding["bytes"], "mode": 0o600,
                 "nlink": 1, "mtime_ns": 3, "ctime_ns": 3},
    }
    bundle = {
        "schema": "yuformer-sft-mask-audit-bundle-v1",
        "manifest_path": str(manifest_path), "manifest_sha256": spec["manifest_sha256"],
        "manifest_file": spec["manifest_file"],
        "production_source_pins": SOURCE_PINS, "tokenizer_file": token_pin,
        "selectors": [spec],
    }
    plan = {
        "schema": "yuformer-sft-mask-fidelity-plan-v1",
        "execution_authorized": False, "selection_sha256": "0" * 64,
        "output_path": str(manifest_path.parent / "result.json"),
        "manifest_path": str(manifest_path), "manifest_sha256": spec["manifest_sha256"],
        "tokenizer_path": token_pin["path"], "tokenizer_sha256": token_pin["sha256"],
        "tokenizer_bytes": token_pin["bytes"], "allowed_source_artifacts": [{
            "path": spec["source_line"]["path"], "bytes": spec["source_line"]["bytes"],
            "sha256": spec["source_line"]["sha256"],
        }], "production_source_pins": SOURCE_PINS,
    }
    return bundle, plan, api


def test_production_renderer_tokenizer_reasoning_tool_cycles_and_padding(tmp_path):
    fixture = _build(tmp_path)
    tokenizer, binding, api, manifest_path, specs, records, _source, _pack = fixture
    assert validate_tokenizer_contract(tokenizer)[EOS_TOKEN] == 0
    assert render_chat(records[1]["messages"]).startswith(IM_START + "user\n")
    assert encode_chat(records[1]["messages"], tokenizer).labels[-1] == 0
    user_only = encode_chat([records[0]["messages"][1]], tokenizer, append_eos=False)
    assert all(label == -100 for label in user_only.labels)
    reasoning_target = encode_chat([records[0]["messages"][-1]], tokenizer)
    assistant_header_len = len(tokenizer.encode(IM_START + "assistant\n", add_special_tokens=False))
    assert all(label == -100 for label in reasoning_target.labels[:assistant_header_len])
    assert any(label != -100 for label in reasoning_target.labels[assistant_header_len:])
    assert reasoning_target.labels[-1] == 0
    tool_only = encode_chat([records[1]["messages"][2]], tokenizer)
    assert all(label == -100 for label in tool_only.labels)
    for index in range(2):
        result = _audit(fixture, index)
        expected_shifted_targets = encode_chat(records[index]["messages"], tokenizer).labels[1:]
        assert result["status"] == "MATCH_SELECTED_ROW_ONLY"
        assert result["release"] is False
        assert result["training_release"] == "NOT_ISSUED"
        assert result["semantic_answer_correctness_evaluated"] is False
        assert result["position_reset_checked"] and result["cross_segment_shift_mask_checked"]
        assert result["supervised_shifted_targets_in_segment"] == sum(
            label != -100 for label in expected_shifted_targets
        )
    manifest = json.loads(manifest_path.read_text())
    dataset = PackedDataset(manifest_path)
    item, labels = dataset.item(0)
    assert len(item["input"]) == manifest["seq_len"]
    assert len(item["position_ids"]) == manifest["seq_len"]
    assert any(int(label) != -100 for label in labels)


def test_second_segment_has_reset_positions_and_no_cross_sample_prediction(tmp_path):
    fixture = _build(tmp_path)
    result = _audit(fixture, 1)
    assert result["sample_index"] == 1
    assert result["position_reset_checked"] is True
    dataset = PackedDataset(fixture[3])
    inputs, labels = dataset.item(0)
    assert inputs["position_ids"].min().item() == 0
    # A boundary transition is ignored even when its stored target is non-ignored.
    bounds_path = fixture[7] / "boundaries.u32"
    offsets_path = fixture[7] / "offsets.u64"
    bounds = list(struct.iter_unpack("<I", bounds_path.read_bytes()))
    offsets = list(struct.iter_unpack("<Q", offsets_path.read_bytes()))
    start = bounds[offsets[0][0] + 1][0]
    assert int(labels[start - 1]) == -100
    # Targets are pack-global after the one-step shift. For the second
    # segment, input at global `start` predicts the segment's local label 1;
    # local label 0 has no same-segment predecessor and cannot leak across.
    expected = encode_chat(fixture[5][1]["messages"], fixture[0]).labels[1:]
    assert result["supervised_shifted_targets_in_segment"] == sum(v != -100 for v in expected)


def test_unknown_duplicate_or_nonfinite_json_is_rejected():
    with pytest.raises(worker.AuditFailure, match="E_JSON_DUPLICATE_KEY"):
        worker.strict_json(b'{"role":"user","role":"assistant"}')
    with pytest.raises(worker.AuditFailure, match="E_JSON_NONFINITE"):
        worker.strict_json(b'{"n":1e309}')


def test_production_implementation_pins_match_current_small_sources():
    api = worker.load_production_api(REPO, SOURCE_PINS)
    assert api["source_pins"] == SOURCE_PINS
    assert api["chat_contract_sha256"]() == chat_contract_sha256()


def test_metadata_preflight_binds_manifest_selector_and_all_asset_stats(tmp_path):
    fixture = _build(tmp_path)
    bundle, plan, api = _bundle_plan_for_preflight(fixture)
    worker.preflight_bundle(bundle, plan, api)


def test_metadata_preflight_rejects_stale_manifest_before_tokenizer_load(tmp_path):
    fixture = _build(tmp_path)
    bundle, plan, api = _bundle_plan_for_preflight(fixture)
    plan["manifest_sha256"] = "0" * 64
    bundle["manifest_sha256"] = "0" * 64
    with pytest.raises(worker.AuditFailure, match="E_PREFLIGHT_MANIFEST_SHA"):
        worker.preflight_bundle(bundle, plan, api)


def test_output_preflight_rejects_existing_and_input_scope_alias(tmp_path):
    input_dir = tmp_path / "input"
    review_dir = tmp_path / "review"
    input_dir.mkdir()
    review_dir.mkdir()
    selection = {
        "manifest_path": str(input_dir / "manifest.json"),
        "tokenizer_file": {"path": str(input_dir / "tokenizer.json")},
        "selectors": [{"source_line": {"path": str(input_dir / "source.jsonl")}}],
    }
    worker.preflight_output(str(review_dir / "result.json"), selection)
    with pytest.raises(worker.AuditFailure, match="E_OUTPUT_DATA_ALIAS"):
        worker.preflight_output(str(input_dir / "result.json"), selection)
    existing = review_dir / "existing.json"
    existing.write_text("existing", encoding="utf-8")
    with pytest.raises(worker.AuditFailure, match="E_OUTPUT_PATH_EXISTS_OR_PARENT"):
        worker.preflight_output(str(existing), selection)


def test_tokenizer_binding_mismatch_fails_before_source_or_arrays(tmp_path):
    fixture = _build(tmp_path)
    tokenizer, _binding, api, _manifest, specs, *_ = fixture
    with pytest.raises(worker.AuditFailure, match="E_TOKENIZER_IDENTITY_MISMATCH"):
        worker.audit_selected(specs[0], tokenizer=tokenizer,
                              tokenizer_binding={"sha256": "0" * 64, "bytes": 1},
                              production_api=api)


def test_sample_identity_cannot_be_crosswired_to_other_packed_row(tmp_path):
    fixture = _build(tmp_path)
    tokenizer, binding, api, _manifest, specs, records, source, _pack = fixture
    changed = dict(records[0])
    changed["sample_id"] = "different-id"
    raw = (json.dumps(changed, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    original = source.read_bytes()
    old_first_len = len(original.splitlines(keepends=True)[0])
    source.write_bytes(raw + original[old_first_len:])
    pin = _file_pin(source, hashlib.sha256(source.read_bytes()).hexdigest())
    pin.update({"offset": 0, "length": len(raw), "line_sha256": hashlib.sha256(raw).hexdigest(),
                "sample_id": changed["sample_id"], "ordinal": 1})
    specs[0]["source_line"] = pin
    specs[0]["sample_id_sha256"] = hashlib.sha256(changed["sample_id"].encode()).hexdigest()
    with pytest.raises(worker.AuditFailure, match="E_PACK_LOCATOR_SAMPLE_BINDING"):
        worker.audit_selected(specs[0], tokenizer=tokenizer, tokenizer_binding=binding, production_api=api)


def test_corrupt_selected_token_or_label_is_detected(tmp_path):
    fixture = _build(tmp_path)
    tokenizer, binding, api, _manifest, specs, *_ = fixture
    tokens = fixture[7] / "tokens.u32"
    raw = bytearray(tokens.read_bytes())
    raw[0:4] = struct.pack("<I", 424242)
    tokens.write_bytes(raw)
    specs[0]["array_files"]["tokens"]["stat"] = _identity(tokens)
    with pytest.raises(worker.AuditFailure, match="E_PACKED_SEGMENT_MISMATCH"):
        worker.audit_selected(specs[0], tokenizer=tokenizer, tokenizer_binding=binding, production_api=api)


def test_corrupt_assistant_eos_label_is_detected(tmp_path):
    fixture = _build(tmp_path)
    tokenizer, binding, api, _manifest, specs, *_ = fixture
    pack_dir = fixture[7]
    bounds = [v[0] for v in struct.iter_unpack("<I", (pack_dir / "boundaries.u32").read_bytes())]
    targets_path = pack_dir / "targets.i32"
    raw = bytearray(targets_path.read_bytes())
    last = bounds[1] - 1
    raw[last * 4:(last + 1) * 4] = struct.pack("<i", -100)
    targets_path.write_bytes(raw)
    specs[0]["array_files"]["targets"]["stat"] = _identity(targets_path)
    with pytest.raises(worker.AuditFailure, match="E_PACKED_SEGMENT_MISMATCH"):
        worker.audit_selected(specs[0], tokenizer=tokenizer, tokenizer_binding=binding, production_api=api)


def test_out_of_range_or_wrong_line_locator_rejected(tmp_path):
    fixture = _build(tmp_path)
    tokenizer, binding, api, _manifest, specs, *_ = fixture
    specs[0]["source_line"]["offset"] = specs[0]["source_line"]["bytes"] + 1
    with pytest.raises(worker.AuditFailure, match="E_SOURCE_LOCATOR_BOUNDS"):
        worker.audit_selected(specs[0], tokenizer=tokenizer, tokenizer_binding=binding, production_api=api)


def test_overlength_record_is_rejected_without_truncating(tmp_path):
    fixture = _build(tmp_path)
    tokenizer, binding, api, _manifest, specs, records, source, _pack = fixture
    changed = dict(records[0])
    changed["messages"] = list(changed["messages"])
    changed["messages"][-1] = {"role": "assistant", "content": "word " * 1000}
    raw = (json.dumps(changed, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    original = source.read_bytes()
    old_first_len = len(original.splitlines(keepends=True)[0])
    source.write_bytes(raw + original[old_first_len:])
    pin = _file_pin(source, hashlib.sha256(source.read_bytes()).hexdigest())
    pin.update({"offset": 0, "length": len(raw), "line_sha256": hashlib.sha256(raw).hexdigest(),
                "sample_id": changed["sample_id"], "ordinal": 1})
    specs[0]["source_line"] = pin
    with pytest.raises(worker.AuditFailure, match="E_ENCODED_LENGTH_OR_ALIGNMENT"):
        worker.audit_selected(specs[0], tokenizer=tokenizer, tokenizer_binding=binding, production_api=api)


def test_review_result_does_not_claim_release_or_answer_correctness(tmp_path):
    result = _audit(_build(tmp_path))
    assert result["release"] is False
    assert result["training_release"] == "NOT_ISSUED"
    assert result["semantic_answer_correctness_evaluated"] is False
    assert result["teacher_truth_evaluated"] is False

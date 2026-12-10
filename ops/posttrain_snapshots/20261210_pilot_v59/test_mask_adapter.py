"""Fully synthetic producer -> selector -> adapter -> V3 audit fixtures.

The fixture rewrites source/pack/index bytes before the producer runs. The
producer and selector outputs are then consumed unchanged by the adapter.
Root executes this suite; this preparation agent does not import or run it.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
V3_DIR = Path("/opt/yuformer-build/sft_mask_fidelity_audit_20261210_v3")
REPO = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer")
SELECTOR_DIR = Path("/opt/yuformer-build/sft_pilot_bounded_reader_source_only_v1/pilot_selector_v3")
REFERENCE_DIR = SELECTOR_DIR.parent / "reference"
EXPECTED = {
    "adapter.py": "dce05445f92e0603f4b3fc487d7fd70c7f108366da462cc32745a621c9ff434a",
    "selector_worker.py": "174948a38031a6bdb318c3a44e241bc34d01bfcd4a34746ed52218d88bffe6c9",
    "bounded_reader.py": "e6b51c5a45c3ada6ff60aca333252c197eca44d0b33e1bc45a1a0e05b33d0a8c",
    "producer.py": "172d59ab49d0f8a38997f04b71a0c9408795e382d80b02fb1a9c4b893ce27159",
    "producer_test.py": "306b39d54c2624afc289c36a39dfaa19eaad62355770d661ccd613a8f8f285f0",
    "selector_test.py": "a0cac0e1640f18d7c7a28d5b9f0f71df1b5364ee7f01de8882c38bed09cde00d",
    "mask_worker.py": "b7464b9df8db1f737e1c9563214cf6b04f219ea1c8a1ac04dfa8b5f1f2a13be8",
    "mask_test.py": "16b7f9a8b0d0bc2314210147b0404c410c2b9aec78271f1a49b9f6943ac664be",
}


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _load(name: str, path: Path, expected: str):
    raw = path.read_bytes()
    assert _sha(raw) == expected
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == path.resolve()
    return module


def _pin(path: Path) -> dict:
    raw = path.read_bytes()
    st = path.lstat()
    return {"path": str(path), "bytes": len(raw), "sha256": _sha(raw),
            "stat": {"device": st.st_dev, "inode": st.st_ino, "bytes": st.st_size,
                     "mode": st.st_mode & 0o7777, "nlink": st.st_nlink,
                     "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}}


@pytest.fixture(scope="module")
def modules():
    repo_src = str(REPO / "sft" / "src")
    if repo_src not in sys.path:
        sys.path.insert(0, repo_src)
    adapter = _load("mask_pilot_adapter_v6", HERE / "adapter.py", EXPECTED["adapter.py"])
    mask_test = _load("mask_test_v3_pinned_v6", V3_DIR / "test_mask_fidelity.py",
                      EXPECTED["mask_test.py"])
    mask_worker = _load("mask_worker_v3_pinned_v6", V3_DIR / "worker.py",
                        EXPECTED["mask_worker.py"])
    selector_test = _load("selector_v3_joint_pinned_v6",
                          SELECTOR_DIR / "test_selector_v3_joint.py",
                          EXPECTED["selector_test.py"])
    return adapter, mask_test, mask_worker, selector_test


def _write_json(producer, path: Path, value) -> tuple[int, str]:
    raw = producer._canonical(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return len(raw), _sha(raw)


def _write_jsonl(producer, path: Path, rows) -> tuple[int, str]:
    raw = b"".join(producer._canonical(row) + b"\n" for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return len(raw), _sha(raw)


def _fixture_stat(path: Path) -> dict:
    st = path.lstat()
    return {"ctime_ns": st.st_ctime_ns, "device": st.st_dev, "inode": st.st_ino,
            "mode": st.st_mode & 0o7777, "mtime_ns": st.st_mtime_ns,
            "nlink": st.st_nlink, "regular": True, "size_bytes": st.st_size,
            "symlink": False}


def _build_consistent_producer_fixture(root: Path, fixture_module, producer, mask_test,
                                      original_builder):
    """Convert the fixture's schema skeleton to real synthetic source bytes.

    This runs before `produce_hash_frame`: source JSONL, curation identities,
    pack manifests/rosters, scope bindings, family-index offsets, and receipts
    are all recomputed as one dependency chain. No selected output is edited.
    """
    fixture = fixture_module.HashFrameProducerTests()
    plan_path, _old_plan_sha, sample_ids = original_builder(fixture, root)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    curation_path = Path(plan["curation_status"]["path"])
    curation = json.loads(curation_path.read_text(encoding="utf-8"))
    rights_path = Path(plan["source_use_rights_inventory"]["path"])
    rights_rows = [json.loads(line) for line in rights_path.read_bytes().splitlines()]
    for right in rights_rows:
        right["source_revision"] = "d" * 40
    rights_bytes, rights_sha = _write_jsonl(producer, rights_path, rights_rows)
    plan["source_use_rights_inventory"].update({"bytes": rights_bytes, "sha256": rights_sha})
    scope_records: dict[str, list[dict]] = {}
    sample_locations: dict[tuple[str, str], tuple[str, int, int]] = {}

    for scope in plan["scopes"]:
        key = f"{scope['stage']}/{scope['split']}"
        ids = sample_ids[key]
        files = scope["source_files"]
        source_id = files[0]["source_id"]
        matching_rights = [r for r in rights_rows
                           if r["scope"] == key and r["source_id"] == source_id]
        assets = []
        for right in matching_rights:
            assets.extend([right["source_asset_sha256"]] * right["rows_in_selected_scope"])
        assert len(assets) == len(ids)
        rows = []
        for ordinal, (sample_id, asset_sha) in enumerate(zip(ids, assets), 1):
            right = next(r for r in matching_rights if r["source_asset_sha256"] == asset_sha)
            row = mask_test._record(sample_id, [
                {"role": "user", "content": f"Synthetic prompt {key} row {ordinal}."},
                {"role": "assistant", "content": f"Synthetic answer {ordinal}."},
            ], split=scope["split"])
            row["source"] = right["source"]
            row["source_revision"] = right["source_revision"]
            row["license"] = right["license_annotation"]
            row["metadata"].update({"source_id": source_id,
                "source_asset_sha256": asset_sha, "use": "sft"})
            rows.append(row)
        scope_records[key] = rows

        cursor = 0
        for file_spec in files:
            subset = rows[cursor:cursor + file_spec["rows"]]
            relative = file_spec["relative_path"]
            source_path = root / relative
            raw_lines = [(producer._canonical(row) + b"\n") for row in subset]
            raw_file = b"".join(raw_lines)
            source_path.parent.mkdir(parents=True, exist_ok=True)
            source_path.write_bytes(raw_file)
            file_spec["bytes"] = len(raw_file)
            file_spec["sha256"] = _sha(raw_file)
            curation["outputs"][relative] = {"bytes": len(raw_file),
                "rows": len(subset), "sha256": _sha(raw_file)}
            for local_index, line in enumerate(raw_lines):
                sample_locations[(key, subset[local_index]["sample_id"])] = (
                    relative, sum(len(x) for x in raw_lines[:local_index]), len(line))
            cursor += len(subset)
        assert cursor == len(rows)

    curation_bytes, curation_sha = _write_json(producer, curation_path, curation)
    plan["curation_status"].update({"bytes": curation_bytes, "sha256": curation_sha})

    # Replace each skeleton pack directory with output from the pinned production
    # packer, using exactly the same source rows and preserving ID order.
    scope_by_key = {f"{x['stage']}/{x['split']}": x for x in plan["scopes"]}
    for key, scope in scope_by_key.items():
        pack_dir = Path(scope["manifest"]["path"]).parent
        if pack_dir.exists():
            shutil.rmtree(pack_dir)
        manifest = mask_test.build_packs(iter(scope_records[key]), pack_dir,
            tokenizer=mask_test.TinyTokenizer(), tokenizer_sha256=mask_test.TOKENIZER_SHA,
            input_identity={"stage": scope["stage"], "split": scope["split"],
                            "curation_status_sha256": curation_sha},
            seq_len=128, alignment_packs=1, split=scope["split"])
        manifest_path = pack_dir / "manifest.json"
        roster_path = pack_dir / "pack_records.jsonl"
        scope["manifest"] = {"path": str(manifest_path),
            "bytes": manifest_path.stat().st_size, "sha256": _sha(manifest_path.read_bytes())}
        scope["roster"] = {"path": str(roster_path),
            "bytes": roster_path.stat().st_size, "sha256": _sha(roster_path.read_bytes())}

    # Keep original scope-binding schema, but bind the newly generated V3 pack
    # manifests and roster bytes before rewriting the binder receipt.
    bindings_path = Path(plan["scope_bindings"]["path"])
    binding_rows = [json.loads(line) for line in bindings_path.read_bytes().splitlines()]
    for binding in binding_rows:
        scope_obj = binding.get("scope", {})
        if scope_obj.get("branch") != "sft":
            continue
        key = f"{scope_obj['stage']}/{scope_obj['split']}"
        scope = scope_by_key[key]
        manifest = json.loads(Path(scope["manifest"]["path"]).read_text(encoding="utf-8"))
        binding["candidate_pack_manifest_path"] = scope["manifest"]["path"]
        binding["candidate_pack_manifest_sha256"] = scope["manifest"]["sha256"]
        binding["candidate_pack_input_identity_sha256"] = _sha(
            producer._canonical(manifest["input_identity"]))
        binding["packed_record_roster_path"] = scope["roster"]["path"]
        binding["packed_record_roster_bytes"] = scope["roster"]["bytes"]
        binding["packed_record_roster_sha256"] = scope["roster"]["sha256"]
        manifest_path = Path(scope["manifest"]["path"])
        roster_path = Path(scope["roster"]["path"])
        binding["candidate_pack_manifest_stat_before"] = _fixture_stat(manifest_path)
        binding["candidate_pack_manifest_stat_after"] = _fixture_stat(manifest_path)
        binding["packed_record_roster_stat_before"] = _fixture_stat(roster_path)
        binding["packed_record_roster_stat_after"] = _fixture_stat(roster_path)
        binding["packed_binary_files"] = [
            {"content_sha_verified": False, "declared_bytes": manifest["files"][key]["bytes"],
             "declared_sha256": manifest["files"][key]["sha256"], "name": key,
             "path": str(manifest_path.parent / manifest["files"][key]["path"]),
             "stat": _fixture_stat(manifest_path.parent / manifest["files"][key]["path"])}
            for key in ("boundaries", "offsets", "targets", "tokens")]
    binding_bytes, binding_sha = _write_jsonl(producer, bindings_path, binding_rows)
    plan["scope_bindings"].update({"bytes": binding_bytes, "sha256": binding_sha})

    binder_path = Path(plan["binder_receipt"]["path"])
    binder = json.loads(binder_path.read_text(encoding="utf-8"))
    binder["curation_status"] = {"path": plan["curation_status"]["path"],
        "bytes": curation_bytes, "sha256": curation_sha}
    binder["scope_roster_bindings"] = {"path": plan["scope_bindings"]["path"],
        "bytes": binding_bytes, "sha256": binding_sha}
    binder_bytes, binder_sha = _write_json(producer, binder_path, binder)
    plan["binder_receipt"].update({"bytes": binder_bytes, "sha256": binder_sha})

    # Repoint the tiny pinned family index to the exact JSONL byte offsets.
    index_path = Path(plan["family_index"]["path"])
    db = sqlite3.connect(index_path)
    try:
        for (scope_key, sample_id), (relative, offset, length) in sample_locations.items():
            updated = db.execute("UPDATE family SET first_relative=?,first_offset=?,first_length=? "
                "WHERE axis='prompt' AND first_scope=? AND first_ordinal=?",
                (relative, offset, length, scope_key,
                 next(i for i, row in enumerate(scope_records[scope_key], 1)
                      if row["sample_id"] == sample_id))).rowcount
            assert updated == 1
        db.commit()
    finally:
        db.close()
    plan["family_index"].update({"bytes": index_path.stat().st_size,
                                 "sha256": _sha(index_path.read_bytes())})

    index_receipt_path = Path(plan["index_audit_receipt"]["path"])
    index_receipt = json.loads(index_receipt_path.read_text(encoding="utf-8"))
    index_receipt["source_status_sha256"] = curation_sha
    index_receipt["cross_split_index"].update({"path": str(index_path),
        "bytes": plan["family_index"]["bytes"], "sha256": plan["family_index"]["sha256"]})
    index_bytes, index_receipt_sha = _write_json(producer, index_receipt_path, index_receipt)
    plan["index_audit_receipt"].update({"bytes": index_bytes, "sha256": index_receipt_sha})

    outer_path = Path(plan["audit_outer_receipt"]["path"])
    outer = json.loads(outer_path.read_text(encoding="utf-8"))
    outer["aggregate"].update({"path": str(index_receipt_path),
        "bytes": index_bytes, "sha256": index_receipt_sha})
    outer["rights_inventory"].update({"path": str(rights_path),
        "bytes": rights_bytes, "sha256": rights_sha})
    outer_bytes, outer_sha = _write_json(producer, outer_path, outer)
    plan["audit_outer_receipt"].update({"bytes": outer_bytes, "sha256": outer_sha})

    plan_raw = producer._canonical(plan)
    plan_path.write_bytes(plan_raw)
    return plan_path, _sha(plan_raw), sample_ids, scope_records, sample_locations, plan


def _build_joint_case_with_real_source_bytes(root: Path, selector_test, mask_test):
    worker, producer, fixture_module = selector_test.load_unique_modules()
    original = fixture_module.HashFrameProducerTests._build_fixture
    captured = {}

    def consistent_fixture(self, fixture_root):
        result = _build_consistent_producer_fixture(fixture_root, fixture_module,
                                                    producer, mask_test, original)
        captured["source_root"] = fixture_root.resolve()
        captured["sample_ids"] = result[2]
        captured["scope_records"] = result[3]
        captured["sample_locations"] = result[4]
        captured["producer_input_plan"] = result[5]
        return result[0], result[1], result[2]

    fixture_module.HashFrameProducerTests._build_fixture = consistent_fixture
    try:
        case = selector_test.build_joint_case(root, worker, producer, fixture_module)
    finally:
        fixture_module.HashFrameProducerTests._build_fixture = original
    case.update(captured)
    case["worker"], case["producer"] = worker, producer
    return case


def test_real_synthetic_producer_selector_adapter_v3_join(tmp_path, modules):
    adapter, mask_test, mask_worker, selector_test = modules
    case = _build_joint_case_with_real_source_bytes(tmp_path.resolve(), selector_test, mask_test)
    worker = case["worker"]
    selector_run = worker.run(case["plan_path"], case["plan_bytes"],
                              case["plan_sha256"], True, "false")
    output_raw = case["output_path"].read_bytes()
    assert _sha(output_raw) == selector_run["output_sha256"]
    selector_output = json.loads(output_raw)
    selected_scope = next(x for x in selector_output["scopes"]
                          if x["scope"] == "8k/train" and x["selected"])
    chosen = selected_scope["selected"][0]
    locator = chosen["locator"]
    sample_id = chosen["sample_id_sha256"]
    source_path = case["source_root"] / locator["source_relative"]
    manifest_ref = next(x for x in case["producer_input_plan"]["scopes"]
                        if x["stage"] == "8k" and x["split"] == "train")["manifest"]
    manifest_path = Path(manifest_ref["path"])
    token_path = manifest_path.parent / "fixture-tokenizer.json"
    token_path.write_bytes(b"fixture tokenizer identity; no tokenizer asset")
    token_pin = _pin(token_path)
    api = mask_test._source_api()
    selector_pin = _pin(case["output_path"])
    bundle, receipt = adapter.prepare_bundle(
        selector_output_pin=selector_pin,
        selector_output_sha256=selector_run["output_sha256"],
        expected_selector_plan_sha256=case["plan_sha256"],
        expected_producer_receipt_sha256=case["producer_result"]["receipt_sha256"],
        scope_key="8k/train", selected_sample_ids=[sample_id], source_root=case["source_root"],
        manifest_file_pin=_pin(manifest_path), tokenizer_file_pin=token_pin,
        production_source_pins=api["source_pins"])
    selected = bundle["selectors"][0]

    # The exact selector locator must survive. Only V3's distinct hash-of-text
    # field is derived; selector IDs and index positions are never normalized.
    assert selected["source_line"]["sample_id"] == sample_id
    assert selected["source_line"]["offset"] == locator["source_byte_offset"]
    assert selected["source_line"]["length"] == locator["source_line_bytes"]
    assert selected["pack_index"] == locator["pack_index_0based"]
    assert selected["sample_index"] == locator["sample_index_0based"]
    assert selected["pack_record_line"]["offset"] == locator["roster_line_byte_offset"]
    assert selected["pack_record_line"]["length"] == locator["roster_line_bytes"]
    assert selected["sample_id_sha256"] == _sha(sample_id.encode("utf-8"))
    source_line = source_path.read_bytes()[locator["source_byte_offset"]:
        locator["source_byte_offset"] + locator["source_line_bytes"]]
    source_record = json.loads(source_line)
    assert receipt["private_selected_bindings"][0]["upstream_asset_sha256_from_selected_row"] == \
        source_record["metadata"]["source_asset_sha256"]
    assert receipt["release"] is False and receipt["training_release"] == "NOT_ISSUED"

    plan = receipt["v3_plan_template"]
    plan["output_path"] = str(tmp_path / "v3-result.json")
    mask_worker.preflight_bundle(bundle, plan, api)
    result = mask_worker.audit_selected(selected, tokenizer=mask_test.TinyTokenizer(),
        tokenizer_binding={"sha256": token_pin["sha256"], "bytes": token_pin["bytes"]},
        production_api=api)
    assert result["status"] == "MATCH_SELECTED_ROW_ONLY"
    assert result["pack_index"] == locator["pack_index_0based"]
    assert result["sample_index"] == locator["sample_index_0based"]
    assert result["sample_id_sha256"] == _sha(sample_id.encode("utf-8"))
    assert result["release"] is False

    # A rehashed selector output cannot substitute a different ID while keeping
    # the original source locator. The adapter rejects the mismatch at the row.
    bad_selector = json.loads(output_raw)
    bad_scope = next(x for x in bad_selector["scopes"] if x["scope"] == "8k/train")
    bad_scope["selected"][0]["sample_id_sha256"] = "0" * 64
    bad_path = tmp_path / "selector-tampered.json"
    bad_path.write_text(json.dumps(bad_selector, sort_keys=True), encoding="utf-8")
    with pytest.raises(adapter.AdapterFailure, match="E_PREDECLARED_ID_NOT_IN_SCOPE"):
        adapter.prepare_bundle(
            selector_output_pin=_pin(bad_path), selector_output_sha256=_sha(bad_path.read_bytes()),
            expected_selector_plan_sha256=case["plan_sha256"],
            expected_producer_receipt_sha256=case["producer_result"]["receipt_sha256"],
            scope_key="8k/train", selected_sample_ids=[sample_id], source_root=case["source_root"],
            manifest_file_pin=_pin(manifest_path), tokenizer_file_pin=token_pin,
            production_source_pins=api["source_pins"])


def test_selector_id_and_v3_hash_are_distinct_and_bound(modules):
    adapter = modules[0]
    sample_id = _sha(b"synthetic source id")
    row = {"sample_id": sample_id, "split": "train", "source": "fixture",
        "source_revision": "revision", "license": "fixture-only",
        "metadata": {"source_id": "src", "source_asset_sha256": "a" * 64,
                     "use": "sft"}}
    result = adapter._record_source_binding(row,
        expected_selector_sample_id=sample_id, expected_source_id_sha=_sha(b"src"),
        source_id_segment="src", stage="8k", split="train")
    assert result["selector_sample_id"] == sample_id
    assert result["v3_sample_id_sha256"] == _sha(sample_id.encode("utf-8"))
    with pytest.raises(adapter.AdapterFailure, match="E_SELECTOR_SAMPLE_ID_BINDING"):
        adapter._record_source_binding(row, expected_selector_sample_id="f" * 64,
            expected_source_id_sha=_sha(b"src"), source_id_segment="src",
            stage="8k", split="train")


def test_predeclared_subset_rejects_unknown_duplicate_and_cross_scope_before_source_read(
        tmp_path, modules, monkeypatch):
    adapter = modules[0]
    ids = [_sha(b"scope-train-id"), _sha(b"scope-test-id")]
    selector = {"schema": adapter.SELECTOR_SCHEMA,
        "status": "PILOT_SELECTION_AND_LOCATORS_ONLY_NOT_RELEASE",
        "release_authorized": False, "formal_training_release": False,
        "release_gates": "NOT_EVALUATED", "source_payloads_read": False,
        "pack_contents_read": False, "tokenizer_or_database_read": False,
        "plan_sha256": "b" * 64, "producer_receipt_sha256": "c" * 64,
        "total_selected": 2, "total_selected_cap": 2,
        "scopes": [{"scope": "8k/train", "selected": [{"sample_id_sha256": ids[0]}]},
                   {"scope": "8k/test", "selected": [{"sample_id_sha256": ids[1]}]}]}
    path = tmp_path / "selector.json"
    path.write_text(json.dumps(selector), encoding="utf-8")
    pin = _pin(path)
    original_pread = adapter._pread
    read_calls = []

    def tracked_pread(fd, offset, length, total_bytes, cap):
        read_calls.append((offset, length))
        return original_pread(fd, offset, length, total_bytes, cap)

    monkeypatch.setattr(adapter, "_pread", tracked_pread)
    common = {"selector_output_pin": pin, "selector_output_sha256": pin["sha256"],
        "expected_selector_plan_sha256": "b" * 64,
        "expected_producer_receipt_sha256": "c" * 64,
        "scope_key": "8k/train", "source_root": tmp_path / "no-source-open",
        "manifest_file_pin": {}, "tokenizer_file_pin": {},
        "production_source_pins": {"fixture": {"sha256": "a" * 64}}}
    with pytest.raises(adapter.AdapterFailure, match="E_PREDECLARED_ID_NOT_IN_SCOPE"):
        adapter.prepare_bundle(**common, selected_sample_ids=["f" * 64])
    assert len(read_calls) == 1  # selector JSON only; no manifest/source/roster pread
    read_calls.clear()
    with pytest.raises(adapter.AdapterFailure, match="E_PREDECLARED_SUBSET_DUPLICATE"):
        adapter.prepare_bundle(**common, selected_sample_ids=[ids[0], ids[0]])
    assert len(read_calls) == 1
    read_calls.clear()
    with pytest.raises(adapter.AdapterFailure, match="E_PREDECLARED_ID_NOT_IN_SCOPE"):
        adapter.prepare_bundle(**common, selected_sample_ids=[ids[1]])
    assert len(read_calls) == 1

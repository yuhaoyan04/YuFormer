"""Synthetic CLI-main regressions for manifest identity tracking."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest import mock

import pytest

_WORKER_PATH = Path(__file__).resolve().with_name("worker.py")
_PIN_PATH = Path(__file__).resolve().with_name("candidate_pins.json")
_PINS = json.loads(_PIN_PATH.read_text(encoding="utf-8"))
_WORKER_SHA256 = "94cb01cc61c80dd5cbd90e127796ecc66e9b3afbe205053fb844533c6cb30284"
if hashlib.sha256(_WORKER_PATH.read_bytes()).hexdigest() != _WORKER_SHA256:
    raise RuntimeError("V4 worker source pin mismatch")
if (_PINS.get("worker", {}).get("sha256") != _WORKER_SHA256
        or _PINS.get("tests", {}).get("path") != Path(__file__).name
        or _PINS.get("tests", {}).get("sha256") != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        or _PINS.get("production_source_pins", {}).get("sha256") !=
           hashlib.sha256(Path(__file__).with_name("production_source_pins.json").read_bytes()).hexdigest()):
    raise RuntimeError("V4 candidate pins mismatch")
_SPEC = importlib.util.spec_from_file_location("mask_auditor_mainloop_v4_worker", _WORKER_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("V4 worker origin unavailable")
worker = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = worker
_SPEC.loader.exec_module(worker)
if Path(worker.__file__).resolve() != _WORKER_PATH:
    raise RuntimeError("V4 worker origin mismatch")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _invoke(tmp_path, monkeypatch, capsys, selector_hashes):
    manifest_path = str(tmp_path / "manifest.json")
    manifest_sha = _sha(b"synthetic-verified-manifest")
    tokenizer_sha = _sha(b"synthetic-tokenizer")
    production_pins = {"synthetic/source.py": {"bytes": 1, "sha256": "a" * 64}}
    source = {"path": str(tmp_path / "source.jsonl"), "bytes": 3, "sha256": "b" * 64}
    selectors = [{"production_source_pins": production_pins,
        "source_line": dict(source),
        "manifest_file": {"path": manifest_path, "sha256": digest}}
        for digest in selector_hashes]
    selection = {"schema": "yuformer-sft-mask-audit-bundle-v1",
        "production_source_pins": production_pins,
        "manifest_sha256": manifest_sha, "manifest_path": manifest_path,
        "tokenizer_file": {"path": str(tmp_path / "tokenizer.json"),
            "sha256": tokenizer_sha, "bytes": 4},
        "selectors": selectors}
    selection_raw = _canonical(selection)
    output_path = tmp_path / "receipt.json"
    plan = {"schema": "yuformer-sft-mask-fidelity-plan-v1",
        "execution_authorized": True,
        "selection_sha256": _sha(selection_raw),
        "production_source_pins": production_pins,
        "manifest_path": manifest_path, "manifest_sha256": manifest_sha,
        "tokenizer_path": str(tmp_path / "tokenizer.json"),
        "tokenizer_sha256": tokenizer_sha, "tokenizer_bytes": 4,
        "allowed_source_artifacts": [source], "output_path": str(output_path)}
    plan_raw = _canonical(plan)
    selection_path, plan_path = tmp_path / "selection.json", tmp_path / "plan.json"
    selection_path.write_bytes(selection_raw)
    plan_path.write_bytes(plan_raw)
    monkeypatch.setattr(sys, "argv", ["worker.py", "--selection", str(selection_path),
        "--repo-root", str(tmp_path), "--plan", str(plan_path),
        "--expected-plan-sha256", _sha(plan_raw), "--execute", "--output", str(output_path)])
    calls = []
    monkeypatch.setattr(worker, "load_production_api", lambda *_args: {"source_pins": production_pins})
    monkeypatch.setattr(worker, "preflight_bundle", lambda *_args: None)
    monkeypatch.setattr(worker, "preflight_output", lambda *_args: None)
    monkeypatch.setattr(worker, "load_tokenizer_asset", lambda *_args: (object(),
        {"sha256": tokenizer_sha, "bytes": 4}))
    def audit_selected(spec, **_kwargs):
        calls.append(spec["manifest_file"]["sha256"])
        return {"status": "MATCH_SELECTED_ROW_ONLY", "release": False}
    monkeypatch.setattr(worker, "audit_selected", audit_selected)
    code = worker.main()
    stdout = capsys.readouterr().out
    return code, stdout, output_path, calls


def test_main_cli_initializes_manifest_from_verified_plan_and_writes_receipt(
        tmp_path, monkeypatch, capsys):
    digest = _sha(b"synthetic-verified-manifest")
    code, stdout, output_path, calls = _invoke(tmp_path, monkeypatch, capsys, [digest])
    assert code == 0
    assert stdout == ""
    assert calls == [digest]
    receipt = json.loads(output_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "MATCH_SELECTED_ROWS_ONLY"
    assert receipt["manifest_sha256"] == digest
    assert receipt["selected_rows"] == 1
    assert receipt["release"] is False
    assert receipt["training_release"] == "NOT_ISSUED"


def test_main_cli_rejects_first_selector_manifest_mismatch(tmp_path, monkeypatch, capsys):
    code, stdout, output_path, calls = _invoke(tmp_path, monkeypatch, capsys,
        [_sha(b"different-first-manifest")])
    status = json.loads(stdout)
    assert code == 1
    assert status["failure_code"] == "E_SELECTION_MANIFEST_PATH"
    assert calls == []
    assert not output_path.exists()


def test_main_cli_rejects_later_cross_manifest_selector(tmp_path, monkeypatch, capsys):
    expected = _sha(b"synthetic-verified-manifest")
    code, stdout, output_path, calls = _invoke(tmp_path, monkeypatch, capsys,
        [expected, _sha(b"different-later-manifest")])
    status = json.loads(stdout)
    assert code == 1
    assert status["failure_code"] == "E_SELECTION_CROSS_MANIFEST_BUNDLE"
    assert calls == [expected]
    assert not output_path.exists()

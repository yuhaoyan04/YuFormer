"""Synthetic source-guard regressions; source-only candidate, not run here."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

_repo = Path(os.environ.get("YUFORMER_SFT_TEST_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(_repo / "sft" / "backends" / "torchtitan"))
from yuformer_sft_ext import backend_contract as guard


TRAINER = b"synthetic locked trainer source\n"
TRAINER_SHA = hashlib.sha256(TRAINER).hexdigest()
COMMIT = "086bf6c166ec85c1298eb5596fa9bf95f6a2d840"
PATCH_SHA = "cda102d4fdf88a5dfea68b137401f7298d839beb05c30b4cb4e6043df00dc1b1"
STOCK_SHA = "95530e42aa1f719f2df90d3d5bc3f15c9e4d215d24a50a8c4c6a8f74678b59c9"


@pytest.fixture
def prepared_vendor(tmp_path, monkeypatch):
    """A one-file synthetic stage; constants are narrowed only for this unit fixture."""
    monkeypatch.setattr(guard, "_EXPECTED_TRAINER_SHA256", TRAINER_SHA)
    monkeypatch.setattr(guard, "_SOURCE_COUNT", 1)
    monkeypatch.setattr(guard, "_STOCK_SOURCE_BYTES", 4562967)
    root = tmp_path / "vendor"
    package = root / "torchtitan"
    package.mkdir(parents=True)
    trainer = package / "trainer.py"
    trainer.write_bytes(TRAINER)

    lock = {
        "schema": "yuformer_sft_torchtitan_source_lock_v1",
        "git_commit": COMMIT,
        "trainer_relative_path": "torchtitan/trainer.py",
        "stock_trainer_sha256": STOCK_SHA,
        "patched_trainer_sha256": TRAINER_SHA,
        "patch_sha256": PATCH_SHA,
        "tracked_python_file_count": 1,
        "tracked_python_bytes": 4562967,
        "per_file_limit_bytes": 1048576,
        "total_limit_bytes": 16777216,
    }
    (root / "source.lock.json").write_text(json.dumps(lock, sort_keys=True) + "\n")
    manifest = {
        "schema": "yuformer_sft_torchtitan_source_manifest_v1",
        "status": "SFT_ONLY_VENDOR_SOURCE_CANDIDATE_NOT_TRAINING_RELEASE",
        "git_commit": COMMIT,
        "patch_sha256": PATCH_SHA,
        "stock_trainer_sha256": STOCK_SHA,
        "patched_trainer_sha256": TRAINER_SHA,
        "tracked_python_file_count": 1,
        "stock_tracked_python_bytes": 4562967,
        "published_python_bytes": len(TRAINER),
        "files": [{
            "path": "torchtitan/trainer.py",
            "git_blob_sha1": "a" * 40,
            "bytes": len(TRAINER),
            "sha256": TRAINER_SHA,
        }],
    }
    manifest_raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    (root / "source_manifest.json").write_bytes(manifest_raw)
    ready = {
        "schema": "yuformer_sft_torchtitan_source_ready_v1",
        "status": "SOURCE_READY_VERIFIED",
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "git_commit": COMMIT,
        "patch_sha256": PATCH_SHA,
        "patched_trainer_sha256": TRAINER_SHA,
        "tracked_python_file_count": 1,
    }
    (root / "source_ready.json").write_text(json.dumps(ready, sort_keys=True, separators=(",", ":")) + "\n")
    monkeypatch.setitem(sys.modules, "torchtitan.trainer", SimpleNamespace(__file__=str(trainer)))
    return root


def test_selected_valid_vendor_root_accepts_regular_pyc(prepared_vendor):
    root = prepared_vendor
    cache = root / "torchtitan" / "__pycache__"
    cache.mkdir()
    (cache / "trainer.cpython-312.pyc").write_bytes(b"synthetic bytecode cache")

    result = guard.validate_torchtitan_source(root)

    assert result["git_commit"] == COMMIT
    assert result["trainer_sha256"] == TRAINER_SHA
    assert result["source_file_count"] == 1


def test_imported_trainer_from_different_root_is_rejected(prepared_vendor, monkeypatch, tmp_path):
    other = tmp_path / "other" / "trainer.py"
    other.parent.mkdir()
    other.write_bytes(TRAINER)
    monkeypatch.setitem(sys.modules, "torchtitan.trainer", SimpleNamespace(__file__=str(other)))

    with pytest.raises(RuntimeError, match="imported TorchTitan trainer from"):
        guard.validate_torchtitan_source(prepared_vendor)


def test_missing_ready_marker_is_rejected(prepared_vendor):
    (prepared_vendor / "source_ready.json").unlink()

    with pytest.raises(RuntimeError, match="source readiness file is missing"):
        guard.validate_torchtitan_source(prepared_vendor)


def test_extra_python_file_is_rejected(prepared_vendor):
    (prepared_vendor / "torchtitan" / "unlisted.py").write_text("# extra source\n")

    with pytest.raises(RuntimeError, match="unlisted file"):
        guard.validate_torchtitan_source(prepared_vendor)

"""SFT-only readiness, full source-manifest and imported-trainer validation."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys

_EXPECTED_COMMIT = "086bf6c166ec85c1298eb5596fa9bf95f6a2d840"
_EXPECTED_STOCK_TRAINER_SHA256 = "95530e42aa1f719f2df90d3d5bc3f15c9e4d215d24a50a8c4c6a8f74678b59c9"
_EXPECTED_TRAINER_SHA256 = "a542227c42b20262fb06fe78e220e5190d7ee036e253714c567273f500e644ae"
_EXPECTED_PATCH_SHA256 = "cda102d4fdf88a5dfea68b137401f7298d839beb05c30b4cb4e6043df00dc1b1"
_SOURCE_COUNT = 374
_STOCK_SOURCE_BYTES = 4562967
_PER_FILE_LIMIT = 1 << 20
_TOTAL_LIMIT = 16 << 20
_JSON_LIMIT = 128 << 10
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")


def _reject_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("non-finite JSON number is forbidden: " + value)


def _read_json(path):
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("SFT source readiness file is missing or not a regular file: " + str(path.name))
    with path.open("rb") as handle:
        raw = handle.read(_JSON_LIMIT + 1)
    if len(raw) > _JSON_LIMIT:
        raise RuntimeError("SFT source JSON exceeds 128 KiB cap: " + str(path.name))
    try:
        value = json.loads(raw, object_pairs_hook=_reject_pairs, parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError("SFT source JSON is invalid: " + str(path.name)) from exc
    if not isinstance(value, dict):
        raise RuntimeError("SFT source JSON must contain an object: " + str(path.name))
    return raw, value


def _safe_relative(name):
    if not isinstance(name, str) or "\\" in name:
        raise RuntimeError("invalid source manifest path")
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or rel.as_posix() != name:
        raise RuntimeError("unsafe source manifest path: " + name)
    if not name.startswith("torchtitan/") or rel.suffix != ".py":
        raise RuntimeError("manifest may list only torchtitan Python files: " + name)
    return rel


def _validate_layout(root, expected_files):
    allowed_files = set(expected_files) | {"source.lock.json", "source_manifest.json", "source_ready.json"}
    found_files = set()
    for current, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        for dirname in dirs:
            candidate = current_path / dirname
            if candidate.is_symlink() or not stat.S_ISDIR(candidate.stat(follow_symlinks=False).st_mode):
                raise RuntimeError("symlink/non-directory is forbidden in prepared source tree")
        for filename in files:
            candidate = current_path / filename
            relative = candidate.relative_to(root).as_posix()
            if candidate.is_symlink() or not stat.S_ISREG(candidate.stat(follow_symlinks=False).st_mode):
                raise RuntimeError("symlink/non-regular file is forbidden: " + relative)
            if relative not in allowed_files:
                parts = PurePosixPath(relative).parts
                is_bytecode_cache = (
                    parts[0] == "torchtitan"
                    and "__pycache__" in parts
                    and candidate.suffix == ".pyc"
                )
                if is_bytecode_cache:
                    continue
                raise RuntimeError("unlisted file in prepared source root: " + relative)
            found_files.add(relative)
    if found_files != allowed_files:
        missing = sorted(allowed_files - found_files)
        raise RuntimeError("prepared source tree is incomplete: " + ", ".join(missing[:4]))


def validate_torchtitan_source(source_root):
    """Accept only a completed pinned source tree and its exact imported trainer.

    The root is supplied by the first configured `source_roots` entry. No
    installation-specific mount path is embedded in this module.
    """
    requested_root = Path(source_root)
    if requested_root.is_symlink():
        raise RuntimeError("SFT TorchTitan source root must not be a symlink")
    try:
        root = requested_root.resolve(strict=True)
    except OSError as exc:
        raise RuntimeError("SFT TorchTitan source root is missing; run prepare_source.py first") from exc
    if not root.is_dir():
        raise RuntimeError("SFT TorchTitan source root is not a directory")

    _lock_raw, lock = _read_json(root / "source.lock.json")
    required_lock = {
        "schema": "yuformer_sft_torchtitan_source_lock_v1",
        "git_commit": _EXPECTED_COMMIT,
        "trainer_relative_path": "torchtitan/trainer.py",
        "stock_trainer_sha256": _EXPECTED_STOCK_TRAINER_SHA256,
        "patched_trainer_sha256": _EXPECTED_TRAINER_SHA256,
        "patch_sha256": _EXPECTED_PATCH_SHA256,
        "tracked_python_file_count": _SOURCE_COUNT,
        "tracked_python_bytes": _STOCK_SOURCE_BYTES,
        "per_file_limit_bytes": _PER_FILE_LIMIT,
        "total_limit_bytes": _TOTAL_LIMIT,
    }
    if any(lock.get(key) != expected for key, expected in required_lock.items()):
        raise RuntimeError("SFT source.lock.json differs from the required TorchTitan vendor pin")

    manifest_raw, manifest = _read_json(root / "source_manifest.json")
    ready_raw, ready = _read_json(root / "source_ready.json")
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    required_ready = {
        "schema": "yuformer_sft_torchtitan_source_ready_v1",
        "status": "SOURCE_READY_VERIFIED",
        "manifest_sha256": manifest_sha,
        "git_commit": _EXPECTED_COMMIT,
        "patch_sha256": _EXPECTED_PATCH_SHA256,
        "patched_trainer_sha256": _EXPECTED_TRAINER_SHA256,
        "tracked_python_file_count": _SOURCE_COUNT,
    }
    if any(ready.get(key) != expected for key, expected in required_ready.items()):
        raise RuntimeError("SFT source_ready.json is absent, incomplete, or bound to another manifest")
    if (manifest.get("schema") != "yuformer_sft_torchtitan_source_manifest_v1"
            or manifest.get("status") != "SFT_ONLY_VENDOR_SOURCE_CANDIDATE_NOT_TRAINING_RELEASE"
            or manifest.get("git_commit") != _EXPECTED_COMMIT
            or manifest.get("patch_sha256") != _EXPECTED_PATCH_SHA256
            or manifest.get("stock_trainer_sha256") != _EXPECTED_STOCK_TRAINER_SHA256
            or manifest.get("patched_trainer_sha256") != _EXPECTED_TRAINER_SHA256
            or manifest.get("tracked_python_file_count") != _SOURCE_COUNT
            or manifest.get("stock_tracked_python_bytes") != _STOCK_SOURCE_BYTES):
        raise RuntimeError("SFT source manifest does not match the required source pin")

    rows = manifest.get("files")
    if not isinstance(rows, list) or len(rows) != _SOURCE_COUNT:
        raise RuntimeError("SFT source manifest must contain exactly 374 Python files")
    expected_hashes = {}
    published_total = 0
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError("invalid source manifest entry")
        rel = _safe_relative(row.get("path"))
        name = rel.as_posix()
        size = row.get("bytes")
        digest = row.get("sha256")
        blob = row.get("git_blob_sha1")
        if (name in expected_hashes or type(size) is not int or size < 0 or size > _PER_FILE_LIMIT
                or not isinstance(digest, str) or not _HEX64.fullmatch(digest)
                or not isinstance(blob, str) or not _HEX40.fullmatch(blob)):
            raise RuntimeError("invalid or duplicate source manifest entry: " + name)
        expected_hashes[name] = (size, digest)
        published_total += size
    if (published_total > _TOTAL_LIMIT
            or manifest.get("published_python_bytes") != published_total):
        raise RuntimeError("SFT source manifest exceeds or misstates source byte limits")
    if (ready.get("tracked_python_file_count") != len(expected_hashes)
            or len(expected_hashes) != _SOURCE_COUNT):
        raise RuntimeError("SFT ready marker entry count mismatch")

    _validate_layout(root, expected_hashes)
    for relative, (expected_size, expected_sha) in expected_hashes.items():
        path = root.joinpath(*PurePosixPath(relative).parts)
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("SFT source file is absent or unsafe: " + relative)
        if path.stat().st_size != expected_size:
            raise RuntimeError("SFT source file size mismatch: " + relative)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_sha:
            raise RuntimeError("SFT source file SHA-256 mismatch: " + relative)

    trainer_path = root / "torchtitan" / "trainer.py"
    if expected_hashes.get("torchtitan/trainer.py") != (_expected_size(trainer_path), _EXPECTED_TRAINER_SHA256):
        raise RuntimeError("SFT manifest trainer entry differs from locked patched trainer")
    module = sys.modules.get("torchtitan.trainer")
    if module is None or not getattr(module, "__file__", None):
        raise RuntimeError("SFT requires imported torchtitan.trainer; prepare the pinned SFT-only fork first")
    imported_path = Path(module.__file__).resolve(strict=True)
    expected_path = trainer_path.resolve(strict=True)
    if imported_path != expected_path:
        raise RuntimeError(
            "SFT imported TorchTitan trainer from " + str(imported_path)
            + "; expected prepared SFT-only source at " + str(expected_path)
        )
    actual_trainer_sha = hashlib.sha256(imported_path.read_bytes()).hexdigest()
    if actual_trainer_sha != _EXPECTED_TRAINER_SHA256:
        raise RuntimeError("SFT imported trainer SHA-256 mismatch; rerun prepare_source.py and select its root first")
    return {
        "git_commit": _EXPECTED_COMMIT,
        "manifest_sha256": manifest_sha,
        "patch_sha256": _EXPECTED_PATCH_SHA256,
        "trainer_sha256": actual_trainer_sha,
        "source_file_count": _SOURCE_COUNT,
        "source_bytes": published_total,
        "trainer_path": str(imported_path),
    }


def _expected_size(path):
    if path.is_symlink() or not path.is_file():
        return -1
    return path.stat().st_size

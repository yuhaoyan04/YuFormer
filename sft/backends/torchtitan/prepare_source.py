#!/usr/bin/env python3
"""Prepare a hash-pinned SFT-only TorchTitan tree without importing or installing it.

Only Git index metadata/blobs and the explicitly supplied patch are read. A fully
verified staging tree is published atomically where supported. If the one rename
attempt fails with a known shared-filesystem limitation, an exclusive output
mkdir starts a verified copy; the readiness marker is written last in either
publication path. Existing output paths are never reused.
"""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile

PINNED = {
    "git_commit": "086bf6c166ec85c1298eb5596fa9bf95f6a2d840",
    "trainer_relative_path": "torchtitan/trainer.py",
    "stock_trainer_sha256": "95530e42aa1f719f2df90d3d5bc3f15c9e4d215d24a50a8c4c6a8f74678b59c9",
    "patched_trainer_sha256": "a542227c42b20262fb06fe78e220e5190d7ee036e253714c567273f500e644ae",
    "patch_sha256": "cda102d4fdf88a5dfea68b137401f7298d839beb05c30b4cb4e6043df00dc1b1",
    "tracked_python_file_count": 374,
    "tracked_python_bytes": 4562967,
    "per_file_limit_bytes": 1 << 20,
    "total_limit_bytes": 16 << 20,
}
RENAME_FALLBACK_ERRNOS = {
    errno.EPERM, errno.EACCES, errno.EXDEV,
    getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
}


class PrepareError(RuntimeError):
    pass


def run_git(root, *args):
    result = subprocess.run(
        ["git", "-C", str(root), *args], check=False,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise PrepareError("git command failed: " + " ".join(args) + ": " + result.stderr.decode("utf-8", "replace").strip())
    return result.stdout


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def reject_duplicate_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise PrepareError("duplicate JSON key: " + key)
        out[key] = value
    return out


def reject_constant(value):
    raise PrepareError("non-finite JSON number is forbidden: " + value)


def strict_json(raw):
    return json.loads(raw, object_pairs_hook=reject_duplicate_pairs, parse_constant=reject_constant)


def parse_lock(path):
    raw = path.read_bytes()
    if len(raw) > 128 * 1024:
        raise PrepareError("source lock exceeds JSON size cap")
    lock = strict_json(raw)
    for key, expected in PINNED.items():
        if lock.get(key) != expected:
            raise PrepareError("source lock mismatch for " + key)
    if lock.get("schema") != "yuformer_sft_torchtitan_source_lock_v1":
        raise PrepareError("unsupported source lock schema")
    return raw, lock


def parse_index(raw):
    entries = {}
    for item in raw.split(b"\0"):
        if not item:
            continue
        try:
            metadata, raw_path = item.split(b"\t", 1)
            mode, blob, stage = metadata.decode("ascii").split()
            name = raw_path.decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise PrepareError("cannot parse Git index entry") from exc
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not name.startswith("torchtitan/") or path.suffix != ".py":
            continue
        if mode == "120000":
            raise PrepareError("tracked Python symlink is forbidden: " + name)
        if mode not in ("100644", "100755") or stage != "0":
            raise PrepareError("non-regular or conflicted tracked Python entry: " + name)
        if name in entries:
            raise PrepareError("duplicate tracked path: " + name)
        entries[name] = (mode, blob)
    return entries


def git_blob(root, blob_id, relative):
    try:
        declared_size = int(run_git(root, "cat-file", "-s", blob_id).strip())
    except ValueError as exc:
        raise PrepareError("invalid Git blob size: " + relative) from exc
    if declared_size < 0 or declared_size > PINNED["per_file_limit_bytes"]:
        raise PrepareError("per-file byte limit exceeded: " + relative)
    data = run_git(root, "cat-file", "blob", blob_id)
    if len(data) != declared_size:
        raise PrepareError("Git blob size mismatch: " + relative)
    got = hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
    if got != blob_id:
        raise PrepareError("Git blob verification failed: " + relative)
    if len(data) > PINNED["per_file_limit_bytes"]:
        raise PrepareError("per-file byte limit exceeded: " + relative)
    return data


def validate_patch(path):
    if path.stat().st_size > 128 * 1024:
        raise PrepareError("patch exceeds 128 KiB cap")
    raw = path.read_bytes()
    if sha256(raw) != PINNED["patch_sha256"]:
        raise PrepareError("corrected patch SHA-256 does not match source lock")
    headers = [line for line in raw.decode("utf-8").splitlines() if line.startswith(("--- ", "+++ "))]
    if headers != ["--- a/torchtitan/trainer.py", "+++ b/torchtitan/trainer.py"]:
        raise PrepareError("patch must target exactly torchtitan/trainer.py")
    return raw


def safe_child(root, relative):
    path = root.joinpath(*PurePosixPath(relative).parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise PrepareError("copy path escapes staging root")
    return path


def validate_output_tree(root, expected_paths, require_ready=True):
    """Reject links, non-regular files and anything outside the allowlist."""
    package = root / "torchtitan"
    if not package.is_dir() or package.is_symlink():
        raise PrepareError("published source tree lacks a regular torchtitan package directory")
    controls = {"source.lock.json", "source_manifest.json"}
    if require_ready:
        controls.add("source_ready.json")
    allowed_files = set(expected_paths) | controls
    found_files = set()
    found_python = set()
    for current, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        for name in list(dirs):
            path = current_path / name
            if path.is_symlink() or not stat.S_ISDIR(path.stat(follow_symlinks=False).st_mode):
                raise PrepareError("symlink/non-directory is forbidden: " + str(path.relative_to(root)))
        for name in files:
            path = current_path / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink() or not stat.S_ISREG(path.stat(follow_symlinks=False).st_mode):
                raise PrepareError("symlink/non-regular file is forbidden: " + relative)
            if relative not in allowed_files:
                rel_parts = PurePosixPath(relative).parts
                is_bytecode_cache = (
                    rel_parts[0] == "torchtitan"
                    and "__pycache__" in rel_parts
                    and path.suffix == ".pyc"
                )
                if is_bytecode_cache:
                    continue
                raise PrepareError("unlisted file in prepared source: " + relative)
            found_files.add(relative)
            if path.suffix == ".py":
                found_python.add(relative)
    if found_files != allowed_files or found_python != expected_paths:
        raise PrepareError("source files do not exactly match the verified allowlist")


def write_exclusive(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def failure_receipt(output, exc, manifest_sha):
    receipt = {
        "status": "FAILED_UNQUALIFIED_NO_SOURCE_READY",
        "error_type": type(exc).__name__,
        "error": str(exc)[:1000],
        "manifest_sha256": manifest_sha,
    }
    try:
        write_exclusive(output / "prepare_failure.json", (json.dumps(receipt, sort_keys=True) + "\n").encode())
    except OSError:
        pass


def copy_verified_stage(stage, output, relative_paths, lock_raw, manifest_raw, ready_raw):
    """Copy only the verified Python allowlist and three control files."""
    manifest = strict_json(manifest_raw)
    expected_entries = {row["path"]: (row["bytes"], row["sha256"]) for row in manifest["files"]}
    if set(expected_entries) != relative_paths or len(expected_entries) != len(manifest["files"]):
        raise PrepareError("fallback allowlist differs from verified manifest")
    output.mkdir(mode=0o755, parents=False, exist_ok=False)
    try:
        for relative in sorted(relative_paths):
            source = safe_child(stage, relative)
            payload = source.read_bytes()
            expected_size, expected_sha = expected_entries[relative]
            if len(payload) != expected_size or sha256(payload) != expected_sha:
                raise PrepareError("staging source changed during fallback copy: " + relative)
            target = safe_child(output, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            write_exclusive(target, payload)
        write_exclusive(output / "source.lock.json", lock_raw)
        write_exclusive(output / "source_manifest.json", manifest_raw)
        validate_output_tree(output, relative_paths, require_ready=False)
        for relative, (expected_size, expected_sha) in expected_entries.items():
            copied = safe_child(output, relative).read_bytes()
            if len(copied) != expected_size or sha256(copied) != expected_sha:
                raise PrepareError("fallback destination verification failed: " + relative)
        if ((output / "source.lock.json").read_bytes() != lock_raw
                or (output / "source_manifest.json").read_bytes() != manifest_raw):
            raise PrepareError("fallback control-file copy verification failed")
        # Commit point for the non-atomic directory-copy path: this is the final
        # artifact. Runtime also rechecks every manifest entry before acceptance.
        write_exclusive(output / "source_ready.json", ready_raw)
    except BaseException as exc:
        ready_path = output / "source_ready.json"
        try:
            if ready_path.is_file() and not ready_path.is_symlink():
                ready_path.unlink()
        except OSError:
            pass
        failure_receipt(output, exc, sha256(manifest_raw))
        raise


def publish(stage, output, relative_paths, lock_raw, manifest_raw, ready_raw):
    if output.exists() or output.is_symlink():
        raise PrepareError("output root already exists; refusing to overwrite")
    try:
        os.rename(stage, output)
        return "atomic_rename"
    except OSError as exc:
        if exc.errno not in RENAME_FALLBACK_ERRNOS:
            raise
        # Do not retry rename. The destination must still be absent, and the
        # exclusive mkdir guarantees fallback cannot replace an older tree.
        if output.exists() or output.is_symlink():
            raise PrepareError("output path appeared after rename failure; refusing to overwrite") from exc
        copy_verified_stage(stage, output, relative_paths, lock_raw, manifest_raw, ready_raw)
        return "exclusive_mkdir_verified_copy_fallback"


def prepare(upstream, output, lock_path, patch_path):
    upstream = upstream.resolve(strict=True)
    output = output.absolute()
    lock_path = lock_path.resolve(strict=True)
    patch_path = patch_path.resolve(strict=True)
    lock_raw, _lock = parse_lock(lock_path)
    patch_raw = validate_patch(patch_path)
    if output.exists() or output.is_symlink():
        raise PrepareError("output root must be an unused absolute path")
    parent = output.parent.resolve(strict=True)
    if parent != output.parent:
        output = parent / output.name
    if output == upstream or output.is_relative_to(upstream):
        raise PrepareError("output root must be outside upstream checkout")
    if not (upstream / ".git").exists():
        raise PrepareError("upstream root must be a Git checkout")
    top = Path(os.fsdecode(run_git(upstream, "rev-parse", "--show-toplevel")).strip()).resolve(strict=True)
    if top != upstream:
        raise PrepareError("upstream-root must be the checkout root")
    commit = os.fsdecode(run_git(upstream, "rev-parse", "HEAD")).strip()
    if commit != PINNED["git_commit"]:
        raise PrepareError("upstream HEAD differs from pinned commit")
    if run_git(upstream, "status", "--porcelain=v1", "--untracked-files=all").strip():
        raise PrepareError("upstream checkout is not clean")

    entries = parse_index(run_git(upstream, "ls-files", "-s", "-z", "--", "torchtitan"))
    if len(entries) != PINNED["tracked_python_file_count"]:
        raise PrepareError("tracked Python file count differs from lock")
    blobs = {}
    stock_bytes = 0
    for relative, (_mode, blob_id) in sorted(entries.items()):
        data = git_blob(upstream, blob_id, relative)
        stock_bytes += len(data)
        if stock_bytes > PINNED["total_limit_bytes"]:
            raise PrepareError("total byte limit exceeded")
        blobs[relative] = (blob_id, data)
    if stock_bytes != PINNED["tracked_python_bytes"]:
        raise PrepareError("tracked Python byte total differs from lock")
    stock_trainer = blobs[PINNED["trainer_relative_path"]][1]
    if sha256(stock_trainer) != PINNED["stock_trainer_sha256"]:
        raise PrepareError("stock trainer SHA-256 differs from lock")

    stage = Path(tempfile.mkdtemp(prefix="." + output.name + ".staging-", dir=parent))
    published = False
    try:
        expected_paths = set(blobs)
        for relative, (_blob, data) in blobs.items():
            target = safe_child(stage, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        trainer = safe_child(stage, PINNED["trainer_relative_path"])
        proc = subprocess.run(
            ["patch", "-p1", "--forward", "--batch", "--input", str(patch_path)],
            cwd=stage, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        if proc.returncode:
            raise PrepareError("patch failed: " + proc.stderr.decode("utf-8", "replace").strip())
        if sha256(trainer.read_bytes()) != PINNED["patched_trainer_sha256"]:
            raise PrepareError("patched trainer SHA-256 differs from lock")
        changed = []
        file_rows = []
        for relative, (blob_id, original) in sorted(blobs.items()):
            payload = safe_child(stage, relative).read_bytes()
            expected_sha = PINNED["patched_trainer_sha256"] if relative == PINNED["trainer_relative_path"] else sha256(original)
            if sha256(payload) != expected_sha:
                raise PrepareError("unexpected modified source file: " + relative)
            if payload != original:
                changed.append(relative)
            file_rows.append({"path": relative, "git_blob_sha1": blob_id, "bytes": len(payload), "sha256": sha256(payload)})
        if changed != [PINNED["trainer_relative_path"]]:
            raise PrepareError("patch changed paths other than the single locked trainer")
        published_bytes = sum(row["bytes"] for row in file_rows)
        if published_bytes > PINNED["total_limit_bytes"]:
            raise PrepareError("patched source tree exceeds total byte limit")
        (stage / "source.lock.json").write_bytes(lock_raw)
        manifest = {
            "schema": "yuformer_sft_torchtitan_source_manifest_v1",
            "status": "SFT_ONLY_VENDOR_SOURCE_CANDIDATE_NOT_TRAINING_RELEASE",
            "git_commit": commit,
            "patch_sha256": sha256(patch_raw),
            "stock_trainer_sha256": PINNED["stock_trainer_sha256"],
            "patched_trainer_sha256": PINNED["patched_trainer_sha256"],
            "tracked_python_file_count": len(file_rows),
            "stock_tracked_python_bytes": stock_bytes,
            "published_python_bytes": published_bytes,
            "files": file_rows,
        }
        manifest_raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
        if len(manifest_raw) > 128 * 1024:
            raise PrepareError("source manifest exceeds runtime JSON size cap")
        (stage / "source_manifest.json").write_bytes(manifest_raw)
        validate_output_tree(stage, expected_paths, require_ready=False)
        ready = {
            "schema": "yuformer_sft_torchtitan_source_ready_v1",
            "status": "SOURCE_READY_VERIFIED",
            "manifest_sha256": sha256(manifest_raw),
            "git_commit": commit,
            "patch_sha256": sha256(patch_raw),
            "patched_trainer_sha256": PINNED["patched_trainer_sha256"],
            "tracked_python_file_count": len(file_rows),
        }
        ready_raw = (json.dumps(ready, sort_keys=True, separators=(",", ":")) + "\n").encode()
        (stage / "source_ready.json").write_bytes(ready_raw)
        validate_output_tree(stage, expected_paths)
        mode = publish(stage, output, expected_paths, lock_raw, manifest_raw, ready_raw)
        if mode == "exclusive_mkdir_verified_copy_fallback":
            # This staging sibling belongs to this invocation; remove it only
            # after the copied destination has its completion marker.
            shutil.rmtree(stage, ignore_errors=True)
        published = True
    except BaseException as exc:
        if not published:
            # The staging path was created by this invocation; remove only it.
            # The fallback routine writes a failure receipt only after it owns
            # the destination via exclusive mkdir; do not touch any other path.
            shutil.rmtree(stage, ignore_errors=True)
        raise
    print("published verified SFT-only TorchTitan source at", output)
    print("publication:", mode, "source files:", len(entries), "stock bytes:", stock_bytes)
    print("trainer sha256:", PINNED["patched_trainer_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("source.lock.json"))
    parser.add_argument("--patch", required=True, type=Path, help="path to corrected, hash-pinned patch file")
    args = parser.parse_args()
    try:
        prepare(args.upstream_root, args.output_root, args.lock, args.patch)
    except (PrepareError, OSError, ValueError, json.JSONDecodeError) as exc:
        print("prepare_source: ERROR:", exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

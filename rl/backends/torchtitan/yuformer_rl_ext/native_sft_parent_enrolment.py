"""Post-training integrity enrolment for an existing native SFT checkpoint.

This writes one adjacent descriptor; it does not copy or rewrite DCP files and
is not a model-quality or formal-release operation. The caller must separately
scope cold build_config/config/accounting/source reads; the shared reader budget
covers native DCP, its accounting read, and the adjacent proof descriptor.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import uuid

from yuformer_model.config import ModelConfig
from yuformer_sft_ext.config import build_config

SCHEMA = "yuformer-native-sft-parent-enrolment-v1"
STATUS = "NATIVE_SFT_INTEGRITY_ENROLLED_NOT_MODEL_RELEASE"
ACCOUNTING_STATUS = "PASS_ACCOUNTING_NOT_CAPABILITY"
MAX_CONFIG_BYTES = 64 << 10
MAX_ACCOUNTING_BYTES = 64 << 10
MAX_DESCRIPTOR_BYTES = 1 << 20


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _is_sha256(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _stat_identity(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_mode, st.st_nlink, st.st_size,
            st.st_mtime_ns, st.st_ctime_ns)


def _read_regular_nofollow(path: Path, cap: int) -> tuple[bytes, tuple[int, ...]]:
    """Read one bounded file through one FD and fence its inode/size/timestamps."""
    if not path.is_absolute():
        raise ValueError("identity input path must be absolute")
    before_path = path.lstat()
    if stat.S_ISLNK(before_path.st_mode) or not stat.S_ISREG(before_path.st_mode):
        raise ValueError("identity input must be a nonsymlink regular file")
    if before_path.st_size <= 0 or before_path.st_size > cap:
        raise ValueError("identity input exceeds its positive byte bound")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        before_fd = os.fstat(fd)
        if _stat_identity(before_fd) != _stat_identity(before_path):
            raise ValueError("identity input changed between lstat and open")
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, min(1 << 20, cap + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > cap:
                raise ValueError("identity input exceeds its byte bound")
        after_fd = os.fstat(fd)
        after_path = path.lstat()
        if (total != before_fd.st_size
                or _stat_identity(before_fd) != _stat_identity(after_fd)
                or _stat_identity(after_fd) != _stat_identity(after_path)):
            raise ValueError("identity input changed during read")
        return b"".join(chunks), _stat_identity(after_fd)
    finally:
        os.close(fd)


def _assert_real_path(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError("checkpoint and output paths must be absolute")
    resolved = path.resolve(strict=True)
    if str(resolved) != str(path):
        raise ValueError("checkpoint path must be normalized and contain no symlink alias")
    return resolved


def _sync_existing_file(path: Path, expected_identity: tuple[int, ...]) -> None:
    """Durably fence the existing accounting entry without changing its bytes."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if _stat_identity(st) != expected_identity:
            raise ValueError("accounting identity changed before durability fence")
        os.fsync(fd)
        if _stat_identity(os.fstat(fd)) != expected_identity:
            raise ValueError("accounting identity changed during durability fence")
    finally:
        os.close(fd)
    dirfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        os.fsync(dirfd)
    finally:
        os.close(dirfd)


def _checkpoint_census(root: Path) -> tuple[tuple[int, ...], dict[str, tuple[int, ...]]]:
    """Capture every native DCP file identity without reading its payload."""
    st_root = root.lstat()
    if stat.S_ISLNK(st_root.st_mode) or not stat.S_ISDIR(st_root.st_mode):
        raise ValueError("native checkpoint root must be a nonsymlink directory")
    root_id = _stat_identity(st_root)
    found: dict[str, tuple[int, ...]] = {}

    def visit(directory: Path, prefix: PurePosixPath) -> None:
        with os.scandir(directory) as entries:
            names = sorted(entries, key=lambda entry: entry.name)
        for entry in names:
            path = directory / entry.name
            rel = (prefix / entry.name).as_posix()
            if rel.startswith("/") or ".." in PurePosixPath(rel).parts:
                raise ValueError("native DCP path escapes checkpoint root")
            st = path.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise ValueError("native DCP cannot contain symlinks")
            if stat.S_ISDIR(st.st_mode):
                visit(path, PurePosixPath(rel))
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                raise ValueError("native DCP files must be regular and have no hardlink aliases")
            found[rel] = _stat_identity(st)
            if len(found)>65536:
                raise ValueError("checkpoint file count cap exceeded")

    visit(root, PurePosixPath())
    if ".metadata" not in found:
        raise ValueError("native SFT checkpoint has no .metadata file")
    if len(found) < 2:
        raise ValueError("native SFT checkpoint has no model data file")
    return root_id, found


def _validate_roster(value: object, census: dict[str, tuple[int, ...]], metadata_sha256: str) -> list[dict[str, object]]:
    if type(value) is not list or not value:
        raise ValueError("native reader returned an empty model file roster")
    rows: list[dict[str, object]] = []
    seen = set()
    previous = None
    for row in value:
        if type(row) is not dict or set(row) != {"path", "bytes", "sha256"}:
            raise ValueError("native reader model-file row has an unexpected shape")
        rel = row["path"]
        if type(rel) is not str or not rel:
            raise ValueError("native reader model-file path must be nonempty text")
        pure = PurePosixPath(rel)
        if pure.is_absolute() or ".." in pure.parts or rel in seen:
            raise ValueError("native reader model-file path is duplicate or escaping")
        if previous is not None and rel <= previous:
            raise ValueError("native reader model-file roster must be strictly sorted")
        if type(row["bytes"]) is not int or row["bytes"] <= 0 or not _is_sha256(row["sha256"]):
            raise ValueError("native reader model-file size/hash is invalid")
        if rel not in census or census[rel][4] != row["bytes"]:
            raise ValueError("reader roster does not match the native checkpoint census")
        seen.add(rel)
        previous = rel
        rows.append({"path": rel, "bytes": row["bytes"], "sha256": row["sha256"]})
    if ".metadata" not in seen:
        raise ValueError("native reader roster must include .metadata")
    metadata_row = next(row for row in rows if row["path"] == ".metadata")
    if metadata_row["sha256"] != metadata_sha256:
        raise ValueError("reader metadata roster hash differs from native metadata hash")
    if not seen.issubset(census):
        raise ValueError("reader roster references a file outside the complete checkpoint census")
    return rows


def _validate_accounting(accounting_raw: bytes, expected_identity: str,
                         expected_step: int, expected_cursor: int) -> dict[str, object]:
    try:
        record = json.loads(accounting_raw)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError("SFT training accounting is invalid JSON") from exc
    required = {"status", "identity", "step", "global_pack_cursor", "global_assistant_targets"}
    if type(record) is not dict or set(record) != required:
        raise ValueError("SFT accounting fields differ from the captured runtime writer")
    if (record["status"] != ACCOUNTING_STATUS
            or type(record["identity"]) is not str
            or record["identity"] != expected_identity
            or type(record["step"]) is not int or record["step"] != expected_step
            or type(record["global_pack_cursor"]) is not int
            or record["global_pack_cursor"] != expected_cursor
            or type(record["global_assistant_targets"]) is not int
            or record["global_assistant_targets"] <= 0):
        raise ValueError("SFT accounting is not bound to the recomputed final contract clock")
    return record


def _publish_once(path: Path, raw: bytes, before_publish) -> None:
    """Same-directory, create-only atomic link publication with fsync fences."""
    if path.exists() or path.is_symlink():
        raise FileExistsError("native SFT parent enrolment already exists")
    parent = path.parent
    parent_st = parent.lstat()
    if stat.S_ISLNK(parent_st.st_mode) or not stat.S_ISDIR(parent_st.st_mode):
        raise ValueError("enrolment descriptor parent must be a real directory")
    temp = parent / ("." + path.name + ".tmp-" + uuid.uuid4().hex)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    published = False
    try:
        view = memoryview(raw)
        while view:
            count = os.write(fd, view)
            if count <= 0:
                raise OSError("short write of enrolment descriptor")
            view = view[count:]
        os.fsync(fd)
        os.close(fd)
        fd = -1
        before_publish()
        os.link(temp, path, follow_symlinks=False)
        published = True
        os.unlink(temp)
        dirfd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            temp.unlink()
        except FileNotFoundError:
            pass
        if published:
            try:
                path.unlink()
                dirfd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
                try:
                    os.fsync(dirfd)
                finally:
                    os.close(dirfd)
            except FileNotFoundError:
                pass
        raise


def enrol_native_sft_parent(checkpoint_path: Path, normalized_sft_contract: dict) -> dict[str, object]:
    """Enroll one complete native SFT checkpoint without changing its DCP files.

    `normalized_sft_contract` is the existing SFT build_config input only; it
    must not be a caller-supplied PASS wrapper. Step, identity, model preset,
    scheduler, cursor, accounting, metadata and all file hashes are checked
    from the live typed config and native checkpoint reader.
    """
    if type(normalized_sft_contract) is not dict:
        raise TypeError("normalized SFT contract must be the existing build_config mapping")
    contract = json.loads(json.dumps(normalized_sft_contract, allow_nan=False))
    cfg = build_config(contract)  # cold config construction only; no ModelSpec.build()

    model = contract.get("model")
    if type(model) is not dict or type(model.get("preset")) is not str:
        raise ValueError("SFT contract does not declare its selected model preset")
    preset = model["preset"]
    model_config_path = Path(model.get("configs", ""))
    config_raw, config_identity = _read_regular_nofollow(model_config_path, MAX_CONFIG_BYTES)
    try:
        config_text = config_raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("model config must be UTF-8") from exc
    config_sha = _sha256(config_raw)
    cfg_identity = getattr(cfg, "sft_identity", None)
    if not _is_sha256(cfg_identity):
        raise ValueError("build_config did not produce a canonical SFT runtime identity")

    spec = getattr(cfg, "model_spec", None)
    spec_model = getattr(spec, "model", None)
    if (getattr(spec, "flavor", None) != preset
            or getattr(spec_model, "preset", None) != preset
            or Path(getattr(spec_model, "config_path", "")).resolve(strict=True) != model_config_path.resolve(strict=True)):
        raise ValueError("declared preset/config differs from the model spec selected by build_config")
    effective_model = ModelConfig.from_preset(preset, model_config_path)
    effective_sha = _sha256(_canonical(effective_model.to_dict()))

    training = getattr(cfg, "training", None)
    step = getattr(training, "steps", None)
    global_batch = getattr(training, "global_batch_size", None)
    if type(step) is not int or step < 1 or type(global_batch) is not int or global_batch < 1:
        raise ValueError("typed SFT config has no positive final step/global batch")
    if (getattr(training, "dtype", None) != "float32"
            or getattr(training, "mixed_precision_param", None) != "bfloat16"):
        raise ValueError("SFT master/compute dtype differs from FP32/BF16 contract")
    cursor = step * global_batch

    run_root = Path(getattr(cfg, "dump_folder", ""))
    run_root = _assert_real_path(run_root)
    expected_checkpoint = run_root / "checkpoint" / f"step-{step}"
    checkpoint = _assert_real_path(Path(checkpoint_path))
    if checkpoint != expected_checkpoint:
        raise ValueError("checkpoint path is not the configured final native SFT checkpoint")
    descriptor_path = checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")
    if descriptor_path.exists() or descriptor_path.is_symlink():
        raise FileExistsError("native SFT parent enrolment is create-only")

    accounting_path = run_root / "sft_training_accounting.json"
    accounting_raw, accounting_identity = _read_regular_nofollow(accounting_path, MAX_ACCOUNTING_BYTES)
    _sync_existing_file(accounting_path, accounting_identity)
    accounting = _validate_accounting(accounting_raw, cfg_identity, step, cursor)
    accounting_sha = _sha256(accounting_raw)
    before_root, before_files = _checkpoint_census(checkpoint)

    # The independently maintained reader parses native DCP state and hashes
    # selected model/scalar files. Its global target count is sourced from the already
    # validated accounting file, never from untrusted pickle decoding.
    from yuformer_rl_ext.native_sft_checkpoint_reader import read_native_sft_checkpoint
    inspected = read_native_sft_checkpoint(
        checkpoint_path=checkpoint,
        model_config_yaml_bytes=config_raw,
        model_preset=preset,
    )
    expected_reader_keys = {
        "metadata_sha256", "sft_identity_sha256", "step", "scheduler_epoch",
        "global_pack_cursor", "global_assistant_targets", "model_weight_sha256",
        "effective_model_config_sha256", "model_file_roster", "accounting_sha256",
        "accounting_file", "assistant_targets_source", "parameter_dtype", "bytes_read",
    }
    if type(inspected) is not dict or set(inspected) != expected_reader_keys:
        raise ValueError("native reader result differs from its pinned enrolment interface")
    if (not _is_sha256(inspected["metadata_sha256"])
            or not _is_sha256(inspected["sft_identity_sha256"])
            or not _is_sha256(inspected["model_weight_sha256"])
            or not _is_sha256(inspected["effective_model_config_sha256"])):
        raise ValueError("native reader returned an invalid digest")
    if (inspected["sft_identity_sha256"] != cfg_identity
            or inspected["step"] != step or type(inspected["step"]) is not int
            or inspected["scheduler_epoch"] != step or type(inspected["scheduler_epoch"]) is not int
            or inspected["global_pack_cursor"] != cursor or type(inspected["global_pack_cursor"]) is not int
            or inspected["global_assistant_targets"] != accounting["global_assistant_targets"]
            or type(inspected["global_assistant_targets"]) is not int
            or inspected["accounting_sha256"] != accounting_sha
            or Path(inspected["accounting_file"]) != accounting_path
            or inspected["assistant_targets_source"] != "sft_training_accounting.json"
            or inspected["effective_model_config_sha256"] != effective_sha
            or inspected["parameter_dtype"] != "torch.float32"
            or type(inspected["bytes_read"]) is not int or not 0<inspected["bytes_read"]<=32*1024**3):
        raise ValueError("native DCP/accounting/config does not match the recomputed SFT contract")
    roster = _validate_roster(inspected["model_file_roster"], before_files, inspected["metadata_sha256"])
    after_root, after_files = _checkpoint_census(checkpoint)
    if before_root != after_root or before_files != after_files:
        raise ValueError("native SFT checkpoint files changed during enrolment read")
    config_raw_after, config_identity_after = _read_regular_nofollow(model_config_path, MAX_CONFIG_BYTES)
    account_raw_after, account_identity_after = _read_regular_nofollow(accounting_path, MAX_ACCOUNTING_BYTES)
    if (config_raw_after != config_raw or config_identity_after != config_identity
            or account_raw_after != accounting_raw or account_identity_after != accounting_identity):
        raise ValueError("SFT config/accounting changed during enrolment")

    descriptor = {
        "schema": SCHEMA,
        "status": STATUS,
        "formal_release": False,
        "checkpoint_path": str(checkpoint),
        "metadata_sha256": inspected["metadata_sha256"],
        "sft_identity_sha256": inspected["sft_identity_sha256"],
        "step": inspected["step"],
        "scheduler_epoch": inspected["scheduler_epoch"],
        "global_pack_cursor": inspected["global_pack_cursor"],
        "global_batch_size": global_batch,
        "global_assistant_targets": inspected["global_assistant_targets"],
        "accounting_file": str(accounting_path),
        "accounting_sha256": accounting_sha,
        "assistant_targets_source": "sft_training_accounting.json",
        "model_weight_sha256": inspected["model_weight_sha256"],
        "effective_model_config_sha256": effective_sha,
        "model_file_roster": roster,
        "model_config_yaml_utf8": config_text,
        "model_config_sha256": config_sha,
        "model_preset": preset,
        "parameter_dtype": "torch.float32",
        "compute_dtype": "torch.bfloat16",
        "bytes_read": inspected["bytes_read"],
    }
    raw = _canonical(descriptor)
    if len(raw) > MAX_DESCRIPTOR_BYTES:
        raise ValueError("native SFT enrolment descriptor exceeds its fixed byte bound")

    def final_source_recheck() -> None:
        root_now, files_now = _checkpoint_census(checkpoint)
        config_now, config_id_now = _read_regular_nofollow(model_config_path, MAX_CONFIG_BYTES)
        account_now, account_id_now = _read_regular_nofollow(accounting_path, MAX_ACCOUNTING_BYTES)
        if (root_now != before_root or files_now != before_files
                or config_now != config_raw or config_id_now != config_identity
                or account_now != accounting_raw or account_id_now != accounting_identity):
            raise ValueError("native SFT enrolment sources changed before descriptor publication")

    _publish_once(descriptor_path, raw, final_source_recheck)
    return {"descriptor_path": str(descriptor_path), "descriptor_sha256": _sha256(raw),
            "status": STATUS, "formal_release": False}

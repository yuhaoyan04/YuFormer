"""Bounded, read-only integrity reader for a completed native SFT DCP step.

This reads an existing native SFT checkpoint without loading optimizer state
or constructing a full CPU model. It issues integrity evidence, separately
from model quality and training data releases.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath


MAX_FILES = 65_536
MAX_FILE_BYTES = 8 * 1024**3
MAX_METADATA_BYTES = 64 * 1024**2
MAX_TENSOR_BYTES = 1024**3
MAX_SLICE_BYTES = 1024**3 + 16 * 1024**2
MAX_TOTAL_READ_BYTES = 32 * 1024**3
MAX_ACCOUNTING_BYTES = 64 * 1024
MAX_DESCRIPTOR_BYTES = 1024**2
MAX_MODEL_STATE_BYTES = 8 * 1024**3
MAX_MODEL_ENTRIES = 4096
MAX_TENSOR_CHUNKS = 256
HASH_CHUNK = 4 * 1024**2
_META = ".metadata"


class ReaderError(RuntimeError):
    pass


class _ReadBudget(list):
    """Native-asset budget; descriptor reserve is enforced before every read."""
    def __init__(self, limit):
        if type(limit) is not int or not 0 <= limit <= MAX_TOTAL_READ_BYTES:
            raise ReaderError("invalid_read_budget_limit")
        super().__init__([0])
        self.limit = limit


def _identity(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns,
            st.st_ctime_ns, st.st_nlink)


def _check_regular(path: Path):
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ReaderError("unsafe_checkpoint_file")
    if st.st_size < 0:
        raise ReaderError("invalid_checkpoint_file_size")
    return st


def _safe_relative(raw):
    p = PurePosixPath(str(raw))
    if p.is_absolute() or not p.parts or any(x in ("", ".", "..") for x in p.parts):
        raise ReaderError("unsafe_dcp_relative_path")
    return p.as_posix()


def _census(root: Path):
    rows = {}
    # os.walk is constrained to this one checkpoint directory. Do not follow
    # directory symlinks; reject every symlink and non-regular leaf encountered.
    for base, dirs, names in os.walk(root, topdown=True, followlinks=False):
        bp = Path(base)
        for name in list(dirs):
            p = bp / name
            st = p.lstat()
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise ReaderError("unsafe_checkpoint_directory")
        for name in names:
            p = bp / name
            rel = p.relative_to(root).as_posix()
            rows[rel] = _identity(_check_regular(p))
            if len(rows) > MAX_FILES:
                raise ReaderError("checkpoint_file_count_cap")
    if _META not in rows:
        raise ReaderError("missing_dcp_metadata")
    return rows


def _hash_stable(path: Path, expected_identity, limit, budget):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    h = hashlib.sha256()
    total = 0
    try:
        before = os.fstat(fd)
        if _identity(before) != expected_identity:
            raise ReaderError("file_changed_before_read")
        if before.st_size > limit or budget[0] + before.st_size > budget.limit:
            raise ReaderError("read_budget_exceeded")
        while True:
            chunk = os.read(fd, min(HASH_CHUNK, before.st_size - total)) if total < before.st_size else b""
            if not chunk:
                break
            total += len(chunk)
            budget[0] += len(chunk)
            h.update(chunk)
        after = os.fstat(fd)
        if total != before.st_size or _identity(after) != expected_identity:
            raise ReaderError("file_changed_during_read")
        return h.hexdigest(), total
    finally:
        os.close(fd)


def _read_accounting(run_root: Path, budget):
    p = run_root / "sft_training_accounting.json"
    st = _check_regular(p)
    ident = _identity(st)
    if st.st_size > MAX_ACCOUNTING_BYTES or budget[0] + st.st_size > budget.limit:
        raise ReaderError("accounting_cap")
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if _identity(os.fstat(fd)) != ident:
            raise ReaderError("accounting_changed_before_read")
        h, raw = hashlib.sha256(), bytearray()
        while len(raw) < st.st_size:
            part = os.read(fd, min(16 * 1024, st.st_size - len(raw)))
            if not part:
                break
            budget[0] += len(part)
            h.update(part)
            raw.extend(part)
        if len(raw) != st.st_size or _identity(os.fstat(fd)) != ident:
            raise ReaderError("accounting_changed_during_read")
    finally:
        os.close(fd)
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReaderError("accounting_invalid_json") from exc
    if _identity(p.lstat()) != ident:
        raise ReaderError("accounting_path_changed")
    return p, h.hexdigest(), obj


def _validate_tensor_chunks(meta, file_sizes, storage_data):
    """Validate the selected DCP tensor metadata before asking DCP to read it."""
    import torch
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata, BytesStorageMetadata
    if not isinstance(meta.state_dict_metadata, Mapping) or not isinstance(storage_data, Mapping):
        raise ReaderError('invalid_dcp_metadata_mapping')
    if len(meta.state_dict_metadata) > 65536 or len(storage_data) > 65536:
        raise ReaderError('metadata_entry_cap')
    (selected_files, selected_ranges) = (set(), {})
    by_fqn = {}
    for (index, info) in storage_data.items():
        by_fqn.setdefault(index.fqn, []).append((index, info))
    scalar_names = {'train_state.step', 'train_state.global_input_positions', 'train_state.global_pack_cursor', 'train_state.identity', 'lr_scheduler.last_epoch'}
    model_count = 0
    state_bytes = 0
    for (fqn, item) in meta.state_dict_metadata.items():
        if type(fqn) is not str or not fqn.startswith(('core.', 'optimizer.', 'lr_scheduler.', 'train_state.', 'dataloader.')):
            raise ReaderError('unknown_native_state_root')
        if not fqn.startswith('core.') and fqn not in scalar_names:
            continue
        entries = by_fqn.get(fqn, [])
        if fqn.startswith('core.'):
            model_count += 1
            if model_count > MAX_MODEL_ENTRIES or not isinstance(item, TensorStorageMetadata):
                raise ReaderError('invalid_model_tensor_metadata')
            if item.properties.dtype != torch.float32:
                raise ReaderError('native_parameter_dtype_mismatch')
            size = tuple(item.size)
            if not 1 <= len(size) <= 8 or any((type(x) is not int or x <= 0 for x in size)):
                raise ReaderError('invalid_tensor_shape')
            volume = 1
            for dim in size:
                volume *= dim
            if volume * 4 > MAX_TENSOR_BYTES:
                raise ReaderError('tensor_cap_before_allocation')
            state_bytes += volume * 4
            if state_bytes > MAX_MODEL_STATE_BYTES:
                raise ReaderError('model_state_cap')
            chunks = list(item.chunks)
            if not 1 <= len(chunks) <= MAX_TENSOR_CHUNKS:
                raise ReaderError('tensor_chunk_count_cap')
            rectangles = {}
            covered = 0
            for chunk in chunks:
                (offsets, lengths) = (tuple(chunk.offsets), tuple(chunk.sizes))
                if len(offsets) != len(size) or len(lengths) != len(size) or any((type(x) is not int for x in offsets + lengths)):
                    raise ReaderError('invalid_chunk_rank')
                if any((o < 0 or n <= 0 or o + n > d for (o, n, d) in zip(offsets, lengths, size))):
                    raise ReaderError('chunk_out_of_bounds')
                if offsets in rectangles:
                    raise ReaderError('duplicate_chunk')
                for (prior, pn) in rectangles.items():
                    if all((max(a, b) < min(a + na, b + nb) for (a, na, b, nb) in zip(offsets, lengths, prior, pn))):
                        raise ReaderError('overlapping_tensor_chunks')
                rectangles[offsets] = lengths
                v = 1
                for n in lengths:
                    v *= n
                covered += v
            if covered != volume:
                raise ReaderError('tensor_chunk_volume_gap')
            actual = []
            for (index, _info) in entries:
                if index.offset is None:
                    raise ReaderError('tensor_storage_missing_offset')
                actual.append(tuple(index.offset))
            if len(actual) != len(rectangles) or len(set(actual)) != len(actual) or set(actual) != set(rectangles):
                raise ReaderError('tensor_storage_chunk_mapping_mismatch')
        elif not isinstance(item, BytesStorageMetadata) or len(entries) != 1 or entries[0][0].offset is not None:
            raise ReaderError('invalid_scalar_storage')
        for (index, info) in entries:
            rel = _safe_relative(info.relative_path)
            if rel not in file_sizes:
                raise ReaderError('storage_file_missing')
            (off, length) = (info.offset, info.length)
            if type(off) is not int or type(length) is not int or off < 0 or (length <= 0) or (length > MAX_SLICE_BYTES):
                raise ReaderError('storage_slice_cap')
            if off + length > file_sizes[rel]:
                raise ReaderError('storage_slice_out_of_bounds')
            selected_files.add(rel)
            selected_ranges.setdefault(rel, []).append((off, off + length, fqn))
    if not selected_files or model_count == 0:
        raise ReaderError('no_selected_dcp_payload')
    for ranges in selected_ranges.values():
        ranges.sort()
        for (left, right) in zip(ranges, ranges[1:]):
            if right[0] < left[1]:
                raise ReaderError('overlapping_storage_ranges')
    return selected_files


class _BoundedReader:
    """FileSystemReader adapter that caches metadata and charges planned reads."""
    def __init__(self, root, metadata, storage_data, budget):
        from torch.distributed.checkpoint import FileSystemReader
        self._reader = FileSystemReader(root)
        self._root = root
        self._metadata = metadata
        self._storage_data = storage_data
        self._budget = budget

    def read_metadata(self):
        return self._metadata

    def reset(self, checkpoint_id):
        return self._reader.reset(checkpoint_id)

    def read_data(self, plan, planner):
        charge = 0
        for item in plan.items:
            info = self._storage_data.get(item.storage_index)
            if info is None:
                raise ReaderError("unmapped_dcp_read")
            charge += int(info.length)
        if charge < 0 or self._budget[0] + charge > self._budget.limit:
            raise ReaderError("dcp_read_budget_exceeded")
        self._budget[0] += charge
        return self._reader.read_data(plan, planner)

    def __getattr__(self, name):
        return getattr(self._reader, name)


def _expected_meta_state(model_config_yaml_bytes, model_preset):
    """Build the pinned YuFormer model on meta, returning a plain mapping.

    The factory is deliberately imported lazily so source inspection and other
    callers do not import torch. The temporary file contains only caller-supplied
    config bytes, never model/checkpoint data.
    """
    import torch
    import yaml
    from yuformer_model.config import ModelConfig
    from yuformer_ext.model import YuFormerTitanModel

    if (not isinstance(model_config_yaml_bytes, bytes) or not 0<len(model_config_yaml_bytes)<=65536
            or type(model_preset) is not str or not 0<len(model_preset)<=128):
        raise ReaderError("model_config_bytes_required")
    with tempfile.TemporaryDirectory(prefix="native-sft-meta-") as td:
        cfg_path = Path(td) / "model.yaml"
        cfg_path.write_bytes(model_config_yaml_bytes)
        parsed = yaml.safe_load(model_config_yaml_bytes)
        presets = parsed.get("presets") if isinstance(parsed, dict) else None
        if not isinstance(presets, dict) or model_preset not in presets:
            raise ReaderError("model_preset_missing")
        effective = ModelConfig(**presets[model_preset])
        effective_sha = hashlib.sha256(json.dumps(effective.to_dict(),
            sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        with torch.device("meta"):
            native_config = YuFormerTitanModel.Config(preset=model_preset, config_path=str(cfg_path))
            model = YuFormerTitanModel(native_config)
            state = model.state_dict()
    if not isinstance(state, Mapping):
        raise ReaderError("model_state_not_mapping")
    return dict(state), effective_sha


def _digest_loaded_tensor(hasher, name, tensor):
    import torch
    from yuformer_rl_ext.actor_weight_digest import _hash_tensor_bytes
    if tensor.device.type != 'cpu' or tensor.dtype != torch.float32:
        raise ReaderError('native_parameter_dtype_mismatch')
    if tensor.numel() * tensor.element_size() > MAX_TENSOR_BYTES:
        raise ReaderError('tensor_cap')
    hasher.update(repr((name, str(tensor.dtype), tuple(tensor.shape))).encode())
    from yuformer_rl_ext.actor_weight_digest import _chunk_contiguous_logical
    for chunk in _chunk_contiguous_logical(tensor, max_block_bytes=16 * 1024 ** 2):
        if not bool(torch.isfinite(chunk).all()):
            raise ReaderError('nonfinite_native_parameter')
        _hash_tensor_bytes([hasher], chunk, max_block_bytes=16 * 1024 ** 2)


def read_native_sft_checkpoint(*, checkpoint_path, model_config_yaml_bytes, model_preset):
    """Read model tensors one-at-a-time and verify native SFT scalars/accounting.

    Returns integrity evidence only. It intentionally never loads optimizer or
    rank_states pickle payloads.
    """
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

    root = Path(checkpoint_path).absolute()
    if str(root)!=os.path.normpath(str(root)) or any(p.is_symlink() for p in (root,*root.parents)) or not root.is_dir():
        raise ReaderError("checkpoint_directory_required")
    initial = _census(root)
    # Reserve 1 MiB for the adjacent enrollment descriptor consumed by the
    # selector callback; standalone calls remain conservatively bounded too.
    read_cap = MAX_TOTAL_READ_BYTES - MAX_DESCRIPTOR_BYTES
    budget = _ReadBudget(read_cap)
    meta_path = root / _META
    # DCP metadata is a trusted, Root-owned pickle-bearing control file; it is
    # bounded by the selected-file and aggregate budgets and hashed before use.
    meta_sha, meta_size = _hash_stable(meta_path, initial[_META], MAX_METADATA_BYTES, budget)
    if budget[0] + meta_size > read_cap:
        raise ReaderError("read_budget_exceeded")
    budget[0] += meta_size  # FileSystemReader deserializes .metadata exactly once.
    reader = FileSystemReader(root)
    metadata = reader.read_metadata()
    state_meta = metadata.state_dict_metadata
    storage_data = metadata.storage_data
    selected = _validate_tensor_chunks(metadata, {k: v[3] for k, v in initial.items()}, storage_data)
    content_hashes = {_META: meta_sha}
    for rel in sorted(selected):
        if rel == _META:
            continue
        content_hashes[rel], _ = _hash_stable(root / rel, initial[rel], MAX_FILE_BYTES, budget)
    if budget[0] > read_cap:
        raise ReaderError("read_budget_exceeded")

    expected, effective_config_sha = _expected_meta_state(model_config_yaml_bytes, model_preset)
    expected_core = {k: v for k, v in expected.items() if k.startswith("core.")}
    native_core = {k: v for k, v in state_meta.items() if k.startswith("core.")}
    if not expected_core or set(expected_core) != set(native_core):
        raise ReaderError("model_key_roster_mismatch")
    h = hashlib.sha256()
    bounded_reader = _BoundedReader(root, metadata, storage_data, budget)
    for name in sorted(expected_core):
        target = expected_core[name]
        desc = native_core[name]
        shape = tuple(int(x) for x in desc.size)
        if tuple(target.shape) != shape or str(target.dtype) != "torch.float32":
            raise ReaderError("model_shape_or_dtype_mismatch")
        one = {name: torch.empty(shape, dtype=torch.float32, device="cpu")}
        dcp.load(one, storage_reader=bounded_reader, planner=DefaultLoadPlanner(), no_dist=True)
        _digest_loaded_tensor(h, name, one[name])
        del one

    def scalar(fqn):
        desc = state_meta.get(fqn)
        if desc is None or hasattr(desc, "chunks"):
            raise ReaderError("required_native_scalar_missing")
        cell = {fqn: None}
        dcp.load(cell, storage_reader=bounded_reader, planner=DefaultLoadPlanner(), no_dist=True)
        return cell[fqn]

    step = scalar("train_state.step")
    positions = scalar("train_state.global_input_positions")
    cursor = scalar("train_state.global_pack_cursor")
    identity = scalar("train_state.identity")
    scheduler_epoch = scalar("lr_scheduler.last_epoch")
    for value in (step, positions, cursor, scheduler_epoch):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ReaderError("invalid_native_scalar")
    if scheduler_epoch != step:
        raise ReaderError("scheduler_step_mismatch")
    if (type(identity) is not str or len(identity)!=64
            or any(c not in "0123456789abcdef" for c in identity)):
        raise ReaderError("invalid_native_identity")

    accounting_path, accounting_sha, accounting = _read_accounting(root.parent.parent, budget)
    if (not isinstance(accounting, dict)
            or accounting.get("status") != "PASS_ACCOUNTING_NOT_CAPABILITY"
            or accounting.get("identity") != identity
            or accounting.get("step") != step
            or accounting.get("global_pack_cursor") != cursor):
        raise ReaderError("accounting_native_mismatch")
    targets = accounting.get("global_assistant_targets")
    if isinstance(targets, bool) or not isinstance(targets, int) or targets <= 0:
        raise ReaderError("invalid_accounting_targets")
    if isinstance(positions, int) and targets > positions:
        raise ReaderError("accounting_targets_exceed_input_positions")
    if budget[0] > read_cap:
        raise ReaderError("read_budget_exceeded")
    if _census(root) != initial:
        raise ReaderError("checkpoint_roster_changed")

    roster = []
    # Selected physical files include metadata; optimizer-only files are stat-only.
    for rel in sorted(selected | {_META}):
        roster.append({"path": rel, "bytes": initial[rel][3], "sha256": content_hashes[rel]})
    return {
        "metadata_sha256": meta_sha,
        "sft_identity_sha256": identity,
        "step": step,
        "scheduler_epoch": scheduler_epoch,
        "global_pack_cursor": cursor,
        "global_assistant_targets": targets,
        "assistant_targets_source": "sft_training_accounting.json",
        "accounting_sha256": accounting_sha,
        "accounting_file": str(accounting_path),
        "model_weight_sha256": h.hexdigest(),
        "effective_model_config_sha256": effective_config_sha,
        "model_file_roster": roster,
        "parameter_dtype": "torch.float32",
        "bytes_read": budget[0],
    }


def verify_native_sft_parent(*, checkpoint_path, model_config_sha256, world_size,
                             reader_contract_sha256):
    """Four-argument selector callback; integrity enrollment is not release."""
    import yuformer_rl_ext.rl_origin_launcher as origin

    checkpoint = Path(checkpoint_path).absolute()
    descriptor_path = checkpoint.parent / (checkpoint.name + ".yuformer-parent.json")
    desc_st = _check_regular(descriptor_path)
    if desc_st.st_size > MAX_DESCRIPTOR_BYTES:
        raise ReaderError("descriptor_cap")
    desc_id = _identity(desc_st)
    fd = os.open(descriptor_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if _identity(os.fstat(fd)) != desc_id:
            raise ReaderError("descriptor_changed_before_read")
        dh, raw = hashlib.sha256(), bytearray()
        while len(raw) < desc_st.st_size:
            chunk = os.read(fd, min(16 * 1024, desc_st.st_size - len(raw)))
            if not chunk:
                break
            raw.extend(chunk)
            dh.update(chunk)
        if len(raw) != desc_st.st_size or _identity(os.fstat(fd)) != desc_id:
            raise ReaderError("descriptor_changed_during_read")
    finally:
        os.close(fd)
    if desc_st.st_size + MAX_TOTAL_READ_BYTES - MAX_DESCRIPTOR_BYTES > MAX_TOTAL_READ_BYTES:
        raise ReaderError("read_budget_exceeded")
    try:
        descriptor = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReaderError("descriptor_invalid_json") from exc
    if (not isinstance(descriptor, dict)
            or descriptor.get("schema") != "yuformer-native-sft-parent-enrolment-v1"
            or descriptor.get("status") != "NATIVE_SFT_INTEGRITY_ENROLLED_NOT_MODEL_RELEASE"
            or descriptor.get("formal_release") is not False
            or descriptor.get("checkpoint_path") != str(checkpoint)
            or descriptor.get("model_preset") != "supported-16k"
            or descriptor.get("parameter_dtype") != "torch.float32"
            or descriptor.get("model_config_sha256") != model_config_sha256):
        raise ReaderError("descriptor_identity_mismatch")
    yaml_text = descriptor.get("model_config_yaml_utf8")
    if not isinstance(yaml_text, str):
        raise ReaderError("descriptor_yaml_missing")
    yaml_bytes = yaml_text.encode("utf-8")
    if hashlib.sha256(yaml_bytes).hexdigest() != model_config_sha256:
        raise ReaderError("descriptor_yaml_sha_mismatch")
    if (type(world_size) is not int or not 1 <= world_size <= 256
            or type(reader_contract_sha256) is not str or len(reader_contract_sha256) != 64):
        raise ReaderError("invalid_verifier_call")
    own_source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if own_source_sha != reader_contract_sha256:
        raise ReaderError("reader_source_pin_mismatch")
    result = read_native_sft_checkpoint(checkpoint_path=checkpoint,
        model_config_yaml_bytes=yaml_bytes, model_preset="supported-16k")
    if result["bytes_read"] + desc_st.st_size > MAX_TOTAL_READ_BYTES:
        raise ReaderError("combined_read_budget_exceeded")
    for key, value in result.items():
        if descriptor.get(key) != value:
            raise ReaderError("descriptor_reader_value_mismatch:" + key)
    if _identity(descriptor_path.lstat()) != desc_id:
        raise ReaderError("descriptor_path_changed")
    proof = origin.ParentWeightProof(
        schema=origin.PARENT_PROOF_SCHEMA,
        checkpoint_path=str(checkpoint),
        parent_run_identity_sha256=result["sft_identity_sha256"],
        generation_id=f"native-sft-step-{result['step']}-{result['metadata_sha256'][:16]}",
        parent_step=result["step"],
        manifest_sha256=dh.hexdigest(),
        marker_sha256=result["metadata_sha256"],
        model_config_sha256=model_config_sha256,
        reader_contract_sha256=reader_contract_sha256,
        expected_actor_weight_sha256_by_rank={str(r): result["model_weight_sha256"]
            for r in range(world_size)},
    )
    proof.validate(expected_path=checkpoint,
        expected_model_config_sha256=model_config_sha256,
        world_size=world_size,
        expected_reader_contract_sha256=reader_contract_sha256)
    return proof


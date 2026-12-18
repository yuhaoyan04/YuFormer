"""Small strict launcher boundary for the native K=1 RL trainer.

The parent holds OutputReservation for the entire child lifetime. Every worker
rebuilds its own sealed Trainer.Config through one source-pinned factory,
agrees on its path-free HMAC-excluded typed snapshot before model construction,
then enters TorchTitan. This is a single-node torchrun launcher; no GPU
availability is assumed by config preflight or CPU qualification mode.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import stat
import subprocess
import sys
import types
import time
from typing import Any

from yuformer_rl_ext.rl_origin_launcher import (
    OriginManifest, OutputReservation, VerifiedRunOrigin, _canonical,
    _issue, _selector_identity, bind_origin_to_config_factory, load_same_run_origin,
    validate_origin_for_recipe, write_origin_once,
)

_LAUNCH_SPEC_SCHEMA = "yuformer-rl-launch-spec-v5"
_MAX_SPEC_BYTES = 65_536
_MAX_RANKS = 8
_MAX_WAIT_SECONDS = 3600
_NODE_CONTROL_ENV = "YUFORMER_POSTTRAIN_CONTROL_SRC"
_NODE_CONTROL_FILES = ("__init__.py", "config.py", "lease.py", "managed_child.py",
                       "node_reservation.py", "runtime_context.py")
_NODE_CONTROL_IDENTITY_SHA256 = "8035c416bab7520fb630f954d7ed40e73bf2ccd326ce6368e63f1f10047cb8f5"


_NODE_CONTROL_LOAD_ORDER = ("config.py", "lease.py", "node_reservation.py",
                           "managed_child.py", "runtime_context.py")
_NODE_MAX_FILE_BYTES = 128 * 1024
_NODE_MAX_TOTAL_BYTES = 512 * 1024


def _require_full152_weight_only_origin(manifest: OriginManifest) -> None:
    """A model-only parent has no parent RNG seed; RL seed is separately explicit."""
    if not isinstance(manifest, OriginManifest):
        raise TypeError("full152 diagnostic requires the typed persisted OriginManifest")
    manifest.validate()
    if (manifest.origin_kind != "weight_only_new_run"
            or type(manifest.parent_proof) is not dict
            or manifest.training_seed is not None):
        raise ValueError("full152 diagnostic requires a legal weight-only origin with no inherited seed")


def _directory_key(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_uid, st.st_gid)


def _file_key(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_nlink, st.st_uid, st.st_gid,
            st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _node_control_snapshot(root: str):
    source_root = Path(root)
    if not source_root.is_absolute() or os.path.normpath(root) != root:
        raise ValueError("node control source root must be absolute and normalized")
    if not _NODE_CONTROL_FILES:
        raise ValueError("node control source roster is empty")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    held = []
    package_fd = None
    opened_files = []
    members = {}
    sources = {}
    total = 0
    try:
        current_fd = os.open("/", flags)
        held.append((current_fd, None, None, None))
        root_st = os.fstat(current_fd)
        held[-1] = (current_fd, None, None, _directory_key(root_st))
        parts = source_root.parts[1:]
        if not parts:
            raise ValueError("node control source root cannot be filesystem root")
        for part in parts:
            parent_fd = current_fd
            before_named = os.stat(part, dir_fd=parent_fd, follow_symlinks=False)
            if not stat.S_ISDIR(before_named.st_mode):
                raise ValueError("node control source path has a symlink or non-directory component")
            child_fd = os.open(part, flags, dir_fd=parent_fd)
            held.append((child_fd, parent_fd, part, None))
            opened = os.fstat(child_fd)
            if _directory_key(before_named) != _directory_key(opened):
                raise ValueError("node control source directory changed during open")
            held[-1] = (child_fd, parent_fd, part, _directory_key(opened))
            current_fd = child_fd

        source_fd = current_fd
        package_named = os.stat("yuformer_posttrain_control", dir_fd=source_fd,
                                follow_symlinks=False)
        if not stat.S_ISDIR(package_named.st_mode):
            raise ValueError("node control package directory is not real")
        package_fd = os.open("yuformer_posttrain_control", flags, dir_fd=source_fd)
        package_opened = os.fstat(package_fd)
        if _directory_key(package_named) != _directory_key(package_opened):
            raise ValueError("node control package directory changed during open")

        for name in _NODE_CONTROL_FILES:
            before_named = os.stat(name, dir_fd=package_fd, follow_symlinks=False)
            if not stat.S_ISREG(before_named.st_mode) or before_named.st_nlink != 1:
                raise ValueError("node control source member is not a single-link regular file")
            fd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=package_fd)
            opened_files.append(fd)
            before_fd = os.fstat(fd)
            if _file_key(before_named) != _file_key(before_fd):
                raise ValueError("node control source member changed during open")
            if before_fd.st_size > _NODE_MAX_FILE_BYTES:
                raise ValueError("node control source member exceeds its byte cap")
            total += before_fd.st_size
            if total > _NODE_MAX_TOTAL_BYTES:
                raise ValueError("node control package exceeds its aggregate byte cap")
            raw = bytearray()
            while len(raw) < before_fd.st_size:
                chunk = os.read(fd, min(65536, before_fd.st_size - len(raw)))
                if not chunk:
                    raise ValueError("node control source member was truncated")
                raw.extend(chunk)
            after_fd = os.fstat(fd)
            after_named = os.stat(name, dir_fd=package_fd, follow_symlinks=False)
            if (_file_key(before_fd) != _file_key(after_fd)
                    or _file_key(before_fd) != _file_key(after_named)):
                raise ValueError("node control source member changed while reading")
            content = bytes(raw)
            sources[name] = content
            members[name] = _sha(content)

        package_after = os.fstat(package_fd)
        package_named_after = os.stat("yuformer_posttrain_control", dir_fd=source_fd,
                                      follow_symlinks=False)
        if (_directory_key(package_opened) != _directory_key(package_after)
                or _directory_key(package_opened) != _directory_key(package_named_after)):
            raise ValueError("node control package directory identity changed")
        for fd, parent_fd, part, expected in held[1:]:
            opened_after = os.fstat(fd)
            named_after = os.stat(part, dir_fd=parent_fd, follow_symlinks=False)
            if (_directory_key(opened_after) != expected or _directory_key(named_after) != expected):
                raise ValueError("node control source ancestor identity changed")
        identity = _sha(_canonical(members))
        return identity, sources, members
    finally:
        for fd in reversed(opened_files):
            os.close(fd)
        if package_fd is not None:
            os.close(package_fd)
        for fd, _parent, _part, _key in reversed(held):
            os.close(fd)


def _node_control_identity(root: str) -> str:
    return _node_control_snapshot(root)[0]


def _load_verified_node_package(root: str, identity: str, sources: dict, member_hashes: dict):
    package_dir = Path(root) / "yuformer_posttrain_control"
    package_name = "yuformer_posttrain_control"
    module_files = [(package_name, "__init__.py")] + [
        (package_name + "." + name[:-3], name) for name in _NODE_CONTROL_LOAD_ORDER]
    present = [fullname in sys.modules for fullname, _filename in module_files]
    if any(present):
        if not all(present):
            raise ValueError("E_NODE_CONTROL_PARTIAL_PRELOAD")
        for fullname, filename in module_files:
            module = sys.modules[fullname]
            expected_path = str(package_dir / filename)
            if (getattr(module, "__file__", None) != expected_path
                    or getattr(module, "_posttrain_node_source_sha256", None) != member_hashes[filename]
                    or getattr(module, "_posttrain_node_source_identity", None) != identity):
                raise ValueError("E_NODE_CONTROL_FOREIGN_PRELOAD")
        return sys.modules[package_name + ".runtime_context"]

    inserted = []
    try:
        package = types.ModuleType(package_name)
        package.__file__ = str(package_dir / "__init__.py")
        package.__package__ = package_name
        package.__path__ = [str(package_dir)]
        package._posttrain_node_source_sha256 = member_hashes["__init__.py"]
        package._posttrain_node_source_identity = identity
        sys.modules[package_name] = package
        inserted.append(package_name)
        exec(compile(sources["__init__.py"].decode("utf-8"), package.__file__, "exec"), package.__dict__)
        for filename in _NODE_CONTROL_LOAD_ORDER:
            short = filename[:-3]
            fullname = package_name + "." + short
            module = types.ModuleType(fullname)
            module.__file__ = str(package_dir / filename)
            module.__package__ = package_name
            module._posttrain_node_source_sha256 = member_hashes[filename]
            module._posttrain_node_source_identity = identity
            sys.modules[fullname] = module
            inserted.append(fullname)
            exec(compile(sources[filename].decode("utf-8"), module.__file__, "exec"), module.__dict__)
            setattr(package, short, module)
        return sys.modules[package_name + ".runtime_context"]
    except BaseException:
        for fullname in reversed(inserted):
            sys.modules.pop(fullname, None)
        raise


def _require_common_node_context(output_dir: str, *, expected_root: str = "",
                                 expected_identity: str = ""):
    env_root = os.environ.get(_NODE_CONTROL_ENV, "")
    if expected_root and env_root != expected_root:
        raise ValueError("node control source root differs from launch binding")
    root = expected_root or env_root
    if not root:
        raise ValueError("E_NODE_CONTROL_SOURCE_MISSING")
    if expected_identity and expected_identity != _NODE_CONTROL_IDENTITY_SHA256:
        raise ValueError("E_NODE_CONTROL_SOURCE_PIN")
    identity, sources, member_hashes = _node_control_snapshot(root)
    if identity != _NODE_CONTROL_IDENTITY_SHA256:
        raise ValueError("E_NODE_CONTROL_SOURCE_CHANGED")
    runtime = _load_verified_node_package(root, identity, sources, member_hashes)
    context = runtime.require_node_context({"out_dir": output_dir})
    return root, identity, context

_RUNTIME_LAUNCH_APPROVAL_SHA256 = ""
_RUNTIME_RESOURCE_APPROVAL_SHA256 = ""
_ONLINE_DIAGNOSTIC_FACTORY = 'yuformer_rl_ext.rl_online_gpu_config:build_config'
_ONLINE_PHASE_WORKER_DEPENDENCIES = frozenset({
    'yuformer_rl_ext.rl_online_gpu_phases:run_fresh_step1',
    'yuformer_rl_ext.rl_online_gpu_phases:run_continue_step1_to_step2',
    'yuformer_rl_ext.rl_online_gpu_phases:run_restore_step2',
})
_FULL152_NATIVE_FACTORY = 'yuformer_rl_ext.full152_native_config:build_config'
_FULL152_PHASE_WORKER_DEPENDENCIES = frozenset({
    'yuformer_rl_ext.full152_native_phases:run_fresh_step1',
    'yuformer_rl_ext.full152_native_phases:run_continue_step1_to_step2',
    'yuformer_rl_ext.full152_native_phases:run_restore_step2',
})


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _hex(value: Any, label: str) -> str:
    if (type(value) is not str or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise ValueError(f"{label} must be lowercase SHA256")
    return value


def _read_bounded(path: Path, limit: int) -> bytes:
    import os
    import stat
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError("launch record is not a bounded regular file")
        raw = bytearray()
        while len(raw) <= limit:
            block = os.read(fd, min(8192, limit + 1 - len(raw)))
            if not block:
                break
            raw.extend(block)
        after = os.fstat(fd)
        if (len(raw) != before.st_size or len(raw) > limit
                or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError("launch record changed while reading")
        return bytes(raw)
    finally:
        os.close(fd)


def _process_group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_process_group(pgid: int, *, grace_seconds: float = 10.0) -> None:
    """Bounded group cleanup, including ranks left after torchrun exits."""
    if not _process_group_alive(pgid):
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_seconds
    while _process_group_alive(pgid) and time.monotonic() < deadline:
        time.sleep(0.05)
    if _process_group_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + 5.0
        while _process_group_alive(pgid) and time.monotonic() < deadline:
            time.sleep(0.05)
    if _process_group_alive(pgid):
        raise RuntimeError("RL torchrun process group survived bounded cleanup")


def _factory_identity(selector: str, dependencies: tuple[str, ...] | list[str]) -> str:
    if (not isinstance(dependencies, (tuple, list)) or len(dependencies) > 16
            or any(type(value) is not str for value in dependencies)
            or len(set(dependencies)) != len(dependencies)):
        raise ValueError("config factory requires a bounded explicit dependency selector list")
    _factory, selected_identity = _selector_identity(selector)
    rows = []
    for dependency in sorted(dependencies):
        _obj, identity = _selector_identity(dependency)
        rows.append({"selector": dependency, "identity_sha256": identity})
    return _sha(_canonical({"schema": "rl-config-factory-closure-v1",
        "selector": selector, "selected_identity_sha256": selected_identity,
        "dependencies": rows}))


def _proc_start_ticks(pid: int) -> int:
    """Return Linux /proc starttime (field 22), guarding PID reuse."""
    if type(pid) is not int or pid <= 0:
        raise ValueError("process identity PID is invalid")
    fd = os.open(f"/proc/{pid}/stat", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        raw_bytes = bytearray()
        while len(raw_bytes) <= 4096:
            block = os.read(fd, min(1024, 4097 - len(raw_bytes)))
            if not block:
                break
            raw_bytes.extend(block)
        after = os.fstat(fd)
        if (not raw_bytes or len(raw_bytes) > 4096
                or (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino)):
            raise ValueError("process stat record changed or exceeded its byte bound")
        raw = raw_bytes.decode("ascii")
    finally:
        os.close(fd)
    close = raw.rfind(")")
    if close < 0:
        raise ValueError("process stat record is malformed")
    fields = raw[close + 1:].split()
    # The suffix starts at field 3 (state); starttime is field 22.
    if len(fields) <= 19 or not fields[19].isdigit():
        raise ValueError("process stat record has no valid starttime")
    return int(fields[19])


def _active_owner_path(root: Path) -> Path:
    return root.parent / f".{root.name}.rl-active-owner.json"


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_active_owner(root: Path, *, launch_id: str,
                        child_pid: int | None = None) -> None:
    """Persist a quarantine record before launch; update only our own record."""
    path = _active_owner_path(root)
    launcher_pid = os.getpid()
    launcher_ticks = _proc_start_ticks(launcher_pid)
    if child_pid is None:
        payload = {
            "schema": "yuformer-rl-active-owner-v1", "launch_id": launch_id,
            "launcher_pid": launcher_pid, "launcher_start_ticks": launcher_ticks,
            "child_pid": None, "child_start_ticks": None, "pgid": None,
        }
        raw = _canonical(payload)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        _fsync_directory(path.parent)
    else:
        current = json.loads(_read_bounded(path, 1024))
        if (type(current) is not dict or current.get("launch_id") != launch_id
                or current.get("launcher_pid") != launcher_pid
                or current.get("launcher_start_ticks") != launcher_ticks
                or current.get("child_pid") is not None):
            raise ValueError("active-owner quarantine record changed during launch")
        current.update({"child_pid": child_pid,
                        "child_start_ticks": _proc_start_ticks(child_pid),
                        "pgid": child_pid})
        partial = path.with_name(path.name + f".{launch_id}.partial")
        fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(_canonical(current))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(partial, path)
        _fsync_directory(path.parent)


def _remove_active_owner(root: Path, *, launch_id: str) -> None:
    path = _active_owner_path(root)
    current = json.loads(_read_bounded(path, 1024))
    if type(current) is not dict or current.get("launch_id") != launch_id:
        raise ValueError("refusing to remove another launcher's quarantine record")
    pgid = current.get("pgid")
    if type(pgid) is int and _process_group_alive(pgid):
        raise RuntimeError("cannot release launch quarantine while its process group is alive")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("active-owner quarantine path changed before removal")
    path.unlink()
    _fsync_directory(path.parent)


def validate_worker_roster(environ: dict[str, str], *, expected_world_size: int) -> tuple[int, int]:
    """Fail before config/model work unless torchrun matches the launch roster."""
    rank_text, world_text = environ.get("RANK"), environ.get("WORLD_SIZE")
    if rank_text is None or world_text is None or not rank_text.isdigit() or not world_text.isdigit():
        raise ValueError("torchrun must set numeric RANK and WORLD_SIZE before config construction")
    rank, world = int(rank_text), int(world_text)
    if world != expected_world_size or not 0 <= rank < world:
        raise ValueError("worker environment does not match the exact launch-spec rank roster")
    local_text = environ.get("LOCAL_RANK")
    if local_text is not None and (not local_text.isdigit() or int(local_text) >= expected_world_size):
        raise ValueError("LOCAL_RANK is outside the single-node launch roster")
    return rank, world


def invoke_cpu_method_shell_runner(runner, *, config: Any, run_root: Path,
        rank: int, world_size: int, launch_id: str, runner_args: dict[str, Any]):
    """Call the source-bound CPU runner without entering Config.build()."""
    if not callable(runner):
        raise TypeError("CPU method-shell runner is not callable")
    return runner(config=config, run_root=run_root, rank=rank,
                  world_size=world_size, launch_id=launch_id, runner_args=runner_args)


def build_verified_trainer_config(*, origin: VerifiedRunOrigin,
        run_intent: str, run_root: str | Path, attestation,
        config_factory_selector: str, config_factory_identity_sha256: str,
        recipe_kwargs: dict[str, Any]):
    """Inject verified origin into the actual typed recipe before deriving IDs.

    ``recipe_kwargs`` contains the typed model/tokenizer/optimizer/etc. inputs
    accepted by ``build_rl_dcp_trainer_config`` except ``attestation``,
    ``run_origin``, ``source_identity``, ``dcp_checkpoint_contract_sha256`` and
    ``rl_identity``. Caller-supplied DCP/run IDs are not accepted.
    """
    from dataclasses import replace
    from torchtitan.config.configs import DebugConfig
    from torchtitan.trainer import Trainer
    from yuformer_rl_ext.rl_dcp_recipe import (
        RLSourceAttestation, build_rl_dcp_trainer_config,
        derive_dcp_checkpoint_contract_sha256,
    )

    recipe_kwargs = dict(recipe_kwargs)

    if not isinstance(origin, VerifiedRunOrigin):
        raise TypeError("recipe requires a producer-issued VerifiedRunOrigin")
    origin.verify()
    if (origin.manifest.config_factory_selector != config_factory_selector
            or origin.manifest.config_factory_identity_sha256 != config_factory_identity_sha256):
        raise ValueError("origin is not bound to this exact source-pinned config factory")
    if not isinstance(attestation, RLSourceAttestation):
        raise TypeError("recipe requires the complete typed RLSourceAttestation")
    if run_intent not in {"new_run", "same_run_resume"}:
        raise ValueError("launcher requires explicit new_run or same_run_resume intent")
    root = Path(run_root)
    if not root.is_absolute() or os.path.normpath(str(root)) != str(root):
        raise ValueError("run root must be absolute and normalized")
    if run_intent == "same_run_resume":
        disk_origin = load_same_run_origin(root, source_attestation_sha256=attestation.sha256,
            model_config_path=recipe_kwargs["model_config_path"])
        if disk_origin.manifest.sha256 != origin.manifest.sha256:
            raise ValueError("same-run config origin differs from the stored canonical manifest")
        origin = disk_origin
    else:
        manifest_path = root / "rl-origin-manifest.json"
        if manifest_path.is_file() and not manifest_path.is_symlink():
            disk = OriginManifest.parse(_read_bounded(manifest_path, 65_536))
            if disk.sha256 != origin.manifest.sha256:
                raise ValueError("new-run config origin differs from its reserved manifest")
        elif root.exists():
            raise ValueError("new-run directory must be launcher-reserved before config construction")

    origin_attestation = origin.attestation()
    if origin.manifest.source_attestation_sha256 != attestation.sha256:
        raise ValueError("run origin and complete source attestation differ")
    checkpoint = recipe_kwargs.get("checkpoint_config")
    dataloader = recipe_kwargs.get("dataloader_config")
    if checkpoint is None or dataloader is None:
        raise TypeError("typed checkpoint and journal-loader configs are required")
    parent = origin.expected_parent_weights
    checkpoint = replace(checkpoint,
        run_intent=run_intent,
        run_origin_kind=origin.manifest.origin_kind,
        run_origin_manifest_sha256=origin.manifest.sha256,
        expected_parent_weight_sha256_by_rank_json=json.dumps(
            parent, sort_keys=True, separators=(",", ":"), allow_nan=False))
    # Source-attestation fields are producer-owned and must already match the
    # selected typed source; paths remain operational and are never origin IDs.
    if attestation.model_config_sha256 != origin.manifest.model_config_sha256:
        raise ValueError("run origin and source attestation model configs differ")
    debug_config = recipe_kwargs.get("debug_config")
    if debug_config is None:
        base_config = recipe_kwargs.get("base_config")
        defaults = base_config if isinstance(base_config, Trainer.Config) else Trainer.Config()
        debug_config = defaults.debug
        if (origin.manifest.origin_kind == "fresh_initialization"
                and debug_config.seed is None):
            debug_config = replace(debug_config, seed=origin.manifest.training_seed)
    recipe_kwargs["debug_config"] = debug_config
    if (type(debug_config) is not DebugConfig
            or type(debug_config.seed) is not int
            or debug_config.seed < 0):
        raise ValueError("verified RL recipe requires an explicit nonnegative DebugConfig.seed")
    # Fresh initialization inherits the seed that created its initial state.
    # A weight-only origin has no parent RNG state to inherit; its explicit
    # seed is part of this run's recipe identity instead.
    if (origin.manifest.origin_kind == "fresh_initialization"
            and debug_config.seed != origin.manifest.training_seed):
        raise ValueError("fresh-origin DebugConfig.seed differs from the verified origin seed")
    contract = derive_dcp_checkpoint_contract_sha256(
        source_identity=attestation.sha256, checkpoint_config=checkpoint,
        run_origin=origin_attestation)
    checkpoint = replace(checkpoint, dcp_checkpoint_contract_sha256=contract)
    dataloader = replace(dataloader,
        dcp_checkpoint_contract_sha256=contract,
        builder_attestation_sha256=attestation.sha256,
        window_source_identity=attestation.sha256,
        checkpoint_root=str(checkpoint.folder))
    kwargs = dict(recipe_kwargs)
    kwargs.pop("rl_identity", None)
    kwargs.pop("source_identity", None)
    kwargs.pop("dcp_checkpoint_contract_sha256", None)
    kwargs.update({
        "attestation": attestation,
        "run_origin": origin_attestation,
        "source_identity": attestation.sha256,
        "dcp_checkpoint_contract_sha256": contract,
        "rl_identity": None,
        "checkpoint_config": checkpoint,
        "dataloader_config": dataloader,
    })
    return build_rl_dcp_trainer_config(**kwargs)


def stable_config_sha256(config: Any) -> str:
    """Cross-process identity excluding only the per-process entry HMAC."""
    from yuformer_rl_ext.rl_config_seal import canonical_config_snapshot
    return _sha(_canonical(canonical_config_snapshot(config)))


def _validate_built_config(config: Any, *, origin: VerifiedRunOrigin,
                           run_intent: str, gpu_diagnostic: bool = False,
                           online_diagnostic: bool = False) -> None:
    """Check the actual typed owners, rather than trusting the factory label."""
    from torchtitan.config.configs import DebugConfig
    from yuformer_rl_ext.actor import RLTitanActor
    from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader
    from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager
    from yuformer_rl_ext.rl_config_seal import verify_builder_entry_seal
    from yuformer_rl_ext.trainer import RLActionTrainer

    if type(config) is not RLActionTrainer.Config or not verify_builder_entry_seal(config):
        raise ValueError("config factory did not return a sealed RLActionTrainer.Config")
    if config.run_origin_identity_sha256 != origin.attestation().sha256:
        raise ValueError("typed Trainer.Config has a different stable run origin")
    if config.window_source_identity != origin.manifest.source_attestation_sha256:
        raise ValueError("typed Trainer.Config has a different source-attestation identity")
    dataloader_owner = getattr(config.dataloader, "_owner", None)
    if online_diagnostic:
        if dataloader_owner is not JournalActionWindowDataLoader:
            raise TypeError("online diagnostic requires the typed native journal loader")
    elif gpu_diagnostic:
        from yuformer_rl_ext.rl_gpu_tiny_canary import SyntheticOneStepWindowDataLoader
        if dataloader_owner is not SyntheticOneStepWindowDataLoader:
            raise TypeError("GPU diagnostic requires its explicitly typed synthetic one-window loader")
    elif dataloader_owner is not JournalActionWindowDataLoader:
        raise TypeError("typed Trainer.Config has an unsupported journal-loader owner")
    if getattr(config.checkpoint, "_owner", None) is not RLActionDurableCheckpointManager:
        raise TypeError("typed Trainer.Config has an unsupported DCP-manager owner")
    manager = config.checkpoint
    loader = config.dataloader
    expected_parent = json.dumps(origin.expected_parent_weights,
        sort_keys=True, separators=(",", ":"), allow_nan=False)
    if (manager.run_intent != run_intent
            or manager.run_origin_kind != origin.manifest.origin_kind
            or manager.run_origin_manifest_sha256 != origin.manifest.sha256
            or manager.expected_parent_weight_sha256_by_rank_json != expected_parent
            or manager.dcp_checkpoint_contract_sha256 != loader.dcp_checkpoint_contract_sha256
            or manager.folder != loader.checkpoint_root):
        raise ValueError("manager/loader typed run-origin or DCP contract fields disagree")
    if run_intent == "same_run_resume":
        if (manager.initial_load_path is not None or manager.initial_load_model_only
                or manager.initial_load_in_hf or manager.initial_load_in_hf_quantized):
            raise ValueError("same-run resume cannot reapply the step-zero parent/model-only load")
    elif origin.manifest.origin_kind == "fresh_initialization":
        if (manager.initial_load_path is not None or manager.initial_load_model_only
                or manager.initial_load_in_hf or manager.initial_load_in_hf_quantized):
            raise ValueError("fresh run config enables an external/model-only initial load")
    else:
        proof = origin.manifest.parent_proof
        if (not isinstance(proof, dict)
                or manager.initial_load_path != proof.get("checkpoint_path")
                or manager.initial_load_model_only is not True
                or manager.initial_load_in_hf is not False
                or manager.initial_load_in_hf_quantized is not False):
            raise ValueError("weight-only config load mode differs from the verified parent proof")
    model_config = getattr(config.model_spec, "model", None)
    if getattr(model_config, "_owner", None) is not RLTitanActor:
        raise TypeError("typed Trainer.Config does not select the attested RLTitanActor")
    if (type(getattr(config, "debug", None)) is not DebugConfig
            or type(config.debug.seed) is not int or config.debug.seed < 0):
        raise ValueError("typed RL Trainer config requires an explicit nonnegative DebugConfig.seed")
    # Keep the same origin-kind rule at the pre-model construction boundary.
    if (origin.manifest.origin_kind == "fresh_initialization"
            and config.debug.seed != origin.manifest.training_seed):
        raise ValueError("fresh-origin DebugConfig.seed differs from the verified origin seed")


@dataclass(frozen=True, slots=True)
class LaunchSpec:
    schema: str
    run_root: str
    run_intent: str
    origin_manifest_sha256: str
    config_factory_selector: str
    config_factory_identity_sha256: str
    config_factory_dependencies_json: str
    factory_kwargs_json: str
    expected_config_sha256: str
    nproc_per_node: int
    rendezvous_timeout_seconds: int
    mode: str
    launch_id: str
    production_approval_sha256: str
    resource_approval_sha256: str
    cpu_runner_selector: str
    cpu_runner_identity_sha256: str
    cpu_runner_dependencies_json: str
    cpu_runner_args_json: str
    node_control_source_root: str = ""
    node_control_identity_sha256: str = ""
    node_output_dir: str = ""
    diagnostic_phase: str = ""

    def validate(self) -> None:
        if self.schema != _LAUNCH_SPEC_SCHEMA:
            raise ValueError("unsupported RL launch spec")
        root = Path(self.run_root)
        if not root.is_absolute() or os.path.normpath(self.run_root) != self.run_root:
            raise ValueError("launch run root must be absolute and normalized")
        if self.run_intent not in {"new_run", "same_run_resume"}:
            raise ValueError("launch intent is invalid")
        _hex(self.origin_manifest_sha256, "origin manifest identity")
        _hex(self.config_factory_identity_sha256, "config factory identity")
        _hex(self.expected_config_sha256, "preflight typed-config identity")
        if (type(self.launch_id) is not str or len(self.launch_id) != 32
                or any(char not in "0123456789abcdef" for char in self.launch_id)):
            raise ValueError("launch id must be 128-bit lowercase hex")
        if type(self.nproc_per_node) is not int or not 1 <= self.nproc_per_node <= _MAX_RANKS:
            raise ValueError("single-node worker count exceeds the admitted bound")
        if (type(self.rendezvous_timeout_seconds) is not int
                or not 1 <= self.rendezvous_timeout_seconds <= _MAX_WAIT_SECONDS):
            raise ValueError("rendezvous timeout is out of bounds")
        if self.mode not in {"cpu_qualification", "gpu_qualification", "production"}:
            raise ValueError("launch mode must be explicit")
        if self.mode != "gpu_qualification" and self.diagnostic_phase:
            raise ValueError("diagnostic phase is restricted to online GPU qualification")
        if self.mode == "production":
            if (not _RUNTIME_LAUNCH_APPROVAL_SHA256
                    or self.production_approval_sha256 != _RUNTIME_LAUNCH_APPROVAL_SHA256
                    or not _RUNTIME_RESOURCE_APPROVAL_SHA256
                    or self.resource_approval_sha256 != _RUNTIME_RESOURCE_APPROVAL_SHA256):
                raise ValueError("production launch spec lacks source-pinned release and resource receipts")
            if (self.cpu_runner_selector or self.cpu_runner_identity_sha256
                    or self.cpu_runner_dependencies_json != "[]"
                    or self.cpu_runner_args_json != "{}"):
                raise ValueError("production launch cannot carry a CPU qualification runner")
        elif self.production_approval_sha256 or self.resource_approval_sha256:
            raise ValueError("CPU qualification spec cannot carry production receipts")
        if self.mode == "gpu_qualification":
            if self.nproc_per_node not in {1, 2, 8}:
                raise ValueError("GPU qualification supports only 1/2/8 ranks")
            online = (self.nproc_per_node == 8
                and self.config_factory_selector in {_ONLINE_DIAGNOSTIC_FACTORY,
                    _FULL152_NATIVE_FACTORY})
            allowed = {"yuformer_rl_ext.rl_gpu_tiny_config:build_config"}
            if self.nproc_per_node == 8:
                allowed.update({_ONLINE_DIAGNOSTIC_FACTORY, _FULL152_NATIVE_FACTORY})
            if (self.config_factory_selector not in allowed
                    or self.run_intent not in {"new_run", "same_run_resume"}
                    or (self.run_intent == "same_run_resume" and not online)):
                raise ValueError("GPU diagnostic factory/intent is not admitted")
            phase_intent = {"fresh": "new_run", "continue": "same_run_resume",
                            "restore": "same_run_resume"}
            if online:
                if (self.diagnostic_phase not in phase_intent
                        or phase_intent[self.diagnostic_phase] != self.run_intent):
                    raise ValueError("online diagnostic phase/intent is not admitted")
                dependencies = set(json.loads(self.config_factory_dependencies_json))
                required = (_FULL152_PHASE_WORKER_DEPENDENCIES
                    if self.config_factory_selector == _FULL152_NATIVE_FACTORY
                    else _ONLINE_PHASE_WORKER_DEPENDENCIES)
                if not required.issubset(dependencies):
                    raise ValueError("online phase worker functions must be source-pinned dependencies")
            elif self.diagnostic_phase:
                raise ValueError("diagnostic phase requires the exact eight-rank online factory")
            if (self.cpu_runner_selector or self.cpu_runner_identity_sha256
                    or self.cpu_runner_dependencies_json != "[]" or self.cpu_runner_args_json != "{}"):
                raise ValueError("GPU qualification cannot carry a CPU method-shell runner")
        if self.mode == "cpu_qualification":
            if self.node_control_source_root or self.node_control_identity_sha256 or self.node_output_dir:
                raise ValueError("CPU qualification cannot carry a node-control admission")
            if (type(self.cpu_runner_selector) is not str or not self.cpu_runner_selector
                    or len(self.cpu_runner_selector.encode()) > 256):
                raise ValueError("CPU qualification requires an explicit method-shell runner selector")
            _hex(self.cpu_runner_identity_sha256, "CPU method-shell runner identity")
        if self.mode != "cpu_qualification":
            if (type(self.node_control_source_root) is not str
                    or not Path(self.node_control_source_root).is_absolute()
                    or os.path.normpath(self.node_control_source_root) != self.node_control_source_root):
                raise ValueError("GPU-capable modes require an absolute common node-control source root")
            if self.node_control_identity_sha256 != _NODE_CONTROL_IDENTITY_SHA256:
                raise ValueError("GPU-capable modes require the source-pinned node-control identity")
            if (type(self.node_output_dir) is not str or not Path(self.node_output_dir).is_absolute()
                    or os.path.normpath(self.node_output_dir) != self.node_output_dir
                    or self.node_output_dir != self.run_root):
                raise ValueError("GPU-capable modes require the RL run root as node output binding")
        try:
            runner_dependencies = json.loads(self.cpu_runner_dependencies_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("CPU runner dependencies must be canonical JSON") from exc
        if (type(runner_dependencies) is not list or len(runner_dependencies) > 16
                or any(type(value) is not str for value in runner_dependencies)
                or len(set(runner_dependencies)) != len(runner_dependencies)
                or _canonical(runner_dependencies).decode() != self.cpu_runner_dependencies_json):
            raise ValueError("CPU runner dependency selectors are invalid")
        try:
            runner_args = json.loads(self.cpu_runner_args_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("CPU runner args must be canonical JSON") from exc
        if (type(runner_args) is not dict or len(self.cpu_runner_args_json.encode()) > 4096
                or _canonical(runner_args).decode() != self.cpu_runner_args_json):
            raise ValueError("CPU runner args must be a bounded canonical object")
        try:
            kwargs = json.loads(self.factory_kwargs_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("factory kwargs must be canonical JSON") from exc
        if (type(kwargs) is not dict or _canonical(kwargs).decode() != self.factory_kwargs_json
                or len(self.factory_kwargs_json.encode()) > 16_384):
            raise ValueError("factory kwargs JSON is malformed, noncanonical, or oversized")
        try:
            dependencies = json.loads(self.config_factory_dependencies_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("factory dependencies must be canonical JSON") from exc
        if (type(dependencies) is not list or len(dependencies) > 16
                or any(type(value) is not str for value in dependencies)
                or len(set(dependencies)) != len(dependencies)
                or _canonical(dependencies).decode() != self.config_factory_dependencies_json):
            raise ValueError("factory dependency selectors are invalid")

    def serialized(self) -> bytes:
        self.validate()
        return _canonical(asdict(self))

    @classmethod
    def parse(cls, raw: bytes):
        if not raw or len(raw) > _MAX_SPEC_BYTES:
            raise ValueError("launch spec is empty or oversized")
        value = json.loads(raw)
        spec = cls(**value)
        spec.validate()
        if spec.serialized() != raw:
            raise ValueError("launch spec is not canonical")
        return spec


def _rank_record_present(path: Path) -> bool:
    """Use lstat so dangling symlinks and non-regular rank records fail closed."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("rank agreement record must be a regular non-symlink file")
    return True


def _cleanup_rank_rendezvous(directory: Path, *, world_size: int,
                             pgid: int | None) -> None:
    """Remove only this launch's known rank records after its worker group exits.

    The per-rank lock files are persistent while rendezvous is live. The
    launcher owns this private, unique directory, so it may remove each known
    record and its lock after the process group is dead and it can acquire the
    lock nonblocking. Unknown partials and files are deliberately retained;
    the final rmdir then fails closed instead of deleting arbitrary evidence.
    """
    if type(world_size) is not int or not 1 <= world_size <= _MAX_RANKS:
        raise ValueError("rendezvous cleanup world size is invalid")
    if pgid is not None and _process_group_alive(pgid):
        raise RuntimeError("cannot clean rank rendezvous while worker process group is alive")
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("rank rendezvous path is not a real directory")

    for rank in range(world_size):
        marker = directory / f"rank-{rank}.json"
        lock_path = directory / f".{marker.name}.publication.lock"
        lock_fd = None
        try:
            try:
                lock_fd = os.open(lock_path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
            except FileNotFoundError:
                lock_fd = None
            if lock_fd is not None:
                lock_fd_info = os.fstat(lock_fd)
                lock_path_info = lock_path.lstat()
                if (not stat.S_ISREG(lock_fd_info.st_mode)
                        or not stat.S_ISREG(lock_path_info.st_mode)
                        or (lock_fd_info.st_dev, lock_fd_info.st_ino)
                        != (lock_path_info.st_dev, lock_path_info.st_ino)):
                    raise ValueError("rank publication lock changed before rendezvous cleanup")
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError("rank publication lock is still held during cleanup") from exc
                current_lock = lock_path.lstat()
                if (not stat.S_ISREG(current_lock.st_mode)
                        or (current_lock.st_dev, current_lock.st_ino)
                        != (lock_fd_info.st_dev, lock_fd_info.st_ino)):
                    raise ValueError("rank publication lock path changed during cleanup")

            try:
                marker_info = marker.lstat()
            except FileNotFoundError:
                marker_info = None
            if marker_info is not None:
                if not stat.S_ISREG(marker_info.st_mode):
                    raise ValueError("rank record changed to a non-regular file during cleanup")
                marker.unlink()

            if lock_fd is not None:
                # Unlink while holding the old inode's lock. A late writer
                # must recheck inode identity before publishing and will fail.
                lock_path.unlink()
        finally:
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)

    try:
        directory.rmdir()
    except FileNotFoundError:
        pass


def _fsync_rank_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                 | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("rank agreement directory changed during publication")
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish_rank_record(directory: Path, marker: Path, raw: bytes) -> None:
    """Cooperating-writer atomic write-once publication for one rank record."""
    lock_path = directory / f".{marker.name}.publication.lock"
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    partial = None
    try:
        lock_info = os.fstat(lock_fd)
        path_info = lock_path.lstat()
        if (not stat.S_ISREG(lock_info.st_mode) or not stat.S_ISREG(path_info.st_mode)
                or (lock_info.st_dev, lock_info.st_ino) != (path_info.st_dev, path_info.st_ino)):
            raise ValueError("rank agreement publication lock is not a stable regular file")
        # A duplicate live writer for this rank fails quickly rather than
        # blocking the bounded rendezvous indefinitely.
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current_info = lock_path.lstat()
        if (not stat.S_ISREG(current_info.st_mode)
                or (lock_info.st_dev, lock_info.st_ino) != (current_info.st_dev, current_info.st_ino)):
            raise ValueError("rank agreement publication lock changed while acquiring it")
        if _rank_record_present(marker):
            raise FileExistsError("rank agreement record is write-once")
        partial = directory / f".{marker.name}.{os.getpid()}.{secrets.token_hex(8)}.partial"
        partial_fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                             | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(partial_fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # Recheck under the persistent per-rank lock immediately before publish.
        if _rank_record_present(marker):
            raise FileExistsError("rank agreement record appeared before publication")
        # Same-directory atomic rename exposes either no final name or all bytes.
        # The flock protects cooperating rank writers; bypass writers are outside
        # this protocol's write-once guarantee.
        os.replace(partial, marker)
        partial = None
        _fsync_rank_directory(directory)
    finally:
        if partial is not None:
            try:
                partial.unlink()
            except FileNotFoundError:
                pass
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


class RankAgreement:
    """Bounded filesystem agreement before any Trainer/model construction."""
    def __init__(self, directory: Path, *, world_size: int, rank: int,
                 timeout_seconds: int):
        self.directory = directory
        self.world_size = world_size
        self.rank = rank
        self.timeout_seconds = timeout_seconds

    def agree(self, config_sha256: str) -> None:
        _hex(config_sha256, "stable config identity")
        if type(self.world_size) is not int or not 1 <= self.world_size <= _MAX_RANKS:
            raise ValueError("rank agreement world size exceeds its bound")
        if type(self.rank) is not int or not 0 <= self.rank < self.world_size:
            raise ValueError("rank agreement rank is invalid")
        directory = self.directory
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("rank agreement directory must be a real directory")
        marker = directory / f"rank-{self.rank}.json"
        raw = _canonical({"rank": self.rank, "world_size": self.world_size,
                          "config_sha256": config_sha256})
        _publish_rank_record(directory, marker, raw)
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            rows = []
            complete = True
            for rank in range(self.world_size):
                path = directory / f"rank-{rank}.json"
                if not _rank_record_present(path):
                    complete = False
                    break
                row = json.loads(_read_bounded(path, 512))
                if (type(row) is not dict or set(row) != {"rank", "world_size", "config_sha256"}
                        or row["rank"] != rank or row["world_size"] != self.world_size):
                    raise ValueError("rank config agreement record is malformed")
                rows.append(row["config_sha256"])
            if complete:
                if any(value != config_sha256 for value in rows):
                    raise ValueError("ranks built different typed RL trainer configurations")
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("rank config agreement did not receive all workers")
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))


def _resolve_factory(selector: str, dependencies: tuple[str, ...], expected_identity: str):
    callback, actual_identity = _selector_identity(selector)
    if _factory_identity(selector, dependencies) != expected_identity:
        raise ValueError("config factory source changed after launch spec creation")
    return callback


def worker_main(spec_path: str) -> None:
    """torchrun child entry: rebuild, agree, then construct/train/close TT."""
    path = Path(spec_path)
    spec = LaunchSpec.parse(_read_bounded(path, _MAX_SPEC_BYTES))
    rank, world = validate_worker_roster(os.environ, expected_world_size=spec.nproc_per_node)
    node_context = None
    if spec.mode != "cpu_qualification":
        _root, _identity, node_context = _require_common_node_context(
            spec.node_output_dir, expected_root=spec.node_control_source_root,
            expected_identity=spec.node_control_identity_sha256)
    dependencies = tuple(json.loads(spec.config_factory_dependencies_json))
    if _factory_identity(spec.config_factory_selector, dependencies) != spec.config_factory_identity_sha256:
        raise ValueError("launch config-factory identity mismatch")
    if (spec.mode == "cpu_qualification"
            and _factory_identity(spec.cpu_runner_selector,
                tuple(json.loads(spec.cpu_runner_dependencies_json)))
            != spec.cpu_runner_identity_sha256):
        raise ValueError("CPU qualification runner source identity mismatch")
    root = Path(spec.run_root)
    online_diagnostic = (spec.mode == "gpu_qualification"
        and spec.config_factory_selector == _ONLINE_DIAGNOSTIC_FACTORY)
    full152_diagnostic = (spec.mode == "gpu_qualification"
        and spec.config_factory_selector == _FULL152_NATIVE_FACTORY)
    phased_online = online_diagnostic or full152_diagnostic
    if phased_online:
        receipt_names = ("online-prefix-step1.json", "online-diagnostic-result.json",
            "online-fresh-process-restore-result.json") if online_diagnostic else (
            "full152-prefix-step1.json", "full152-step2-result.json",
            "full152-restore-result.json")
        receipt_paths = dict(zip(("prefix", "step2", "restore"),
            (root / name for name in receipt_names)))
        def regular_present(candidate):
            try:
                info = candidate.lstat()
            except FileNotFoundError:
                return False
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("online phase receipt must be a regular non-symlink file")
            return True
        prefix_present = regular_present(receipt_paths["prefix"])
        step2_present = regular_present(receipt_paths["step2"])
        restore_present = regular_present(receipt_paths["restore"])
        if spec.diagnostic_phase == "fresh" and (prefix_present or step2_present or restore_present):
            raise ValueError("fresh phase requires absent online receipts")
        if spec.diagnostic_phase == "continue" and (not prefix_present or step2_present or restore_present):
            raise ValueError("continue phase requires only the step-1 prefix")
        if spec.diagnostic_phase == "restore" and (not prefix_present or not step2_present or restore_present):
            raise ValueError("restore phase requires step-1 prefix and step-2 result")
    origin_path = root / "rl-origin-manifest.json"
    manifest = OriginManifest.parse(_read_bounded(origin_path, 65_536))
    if manifest.sha256 != spec.origin_manifest_sha256:
        raise ValueError("launch spec and persisted run-origin manifest disagree")
    if spec.mode == "gpu_qualification":
        if online_diagnostic and (manifest.origin_kind != "fresh_initialization"
                or manifest.parent_proof is not None or manifest.training_seed is None):
            raise ValueError("GPU tiny diagnostic requires its exact fresh synthetic origin")
        if full152_diagnostic:
            _require_full152_weight_only_origin(manifest)
        if not phased_online and not online_diagnostic and (
                manifest.origin_kind != "fresh_initialization"
                or manifest.parent_proof is not None or manifest.training_seed is None):
            raise ValueError("GPU tiny diagnostic requires a producer-issued fresh origin")
    if (manifest.config_factory_selector != spec.config_factory_selector
            or manifest.config_factory_identity_sha256 != spec.config_factory_identity_sha256):
        raise ValueError("persisted origin and launch spec factory bindings differ")
    origin = _issue(manifest)
    factory = _resolve_factory(spec.config_factory_selector, dependencies,
        spec.config_factory_identity_sha256)
    kwargs = json.loads(spec.factory_kwargs_json)
    config = factory(run_root=str(root), run_intent=spec.run_intent,
                     origin=origin,
                     config_factory_selector=spec.config_factory_selector,
                     config_factory_identity_sha256=spec.config_factory_identity_sha256,
                     **kwargs)
    origin = validate_origin_for_recipe(manifest, run_intent=spec.run_intent,
        model_config_path=kwargs["model_config_path"],
        source_attestation_sha256=config.window_source_identity,
        training_seed=getattr(config.debug, "seed", None),
        config_factory_selector=spec.config_factory_selector,
        config_factory_identity_sha256=spec.config_factory_identity_sha256)
    _validate_built_config(config, origin=origin, run_intent=spec.run_intent,
        gpu_diagnostic=(spec.mode == "gpu_qualification" and not phased_online),
        online_diagnostic=phased_online)
    observed_config_sha = stable_config_sha256(config)
    if observed_config_sha != spec.expected_config_sha256:
        raise ValueError("worker typed config differs from launcher preflight")
    rendezvous = root.parent / f".{root.name}.rl-launch-ranks-{spec.launch_id}"
    RankAgreement(rendezvous, world_size=world, rank=rank,
        timeout_seconds=spec.rendezvous_timeout_seconds).agree(stable_config_sha256(config))
    if spec.mode == "cpu_qualification":
        runner_dependencies = tuple(json.loads(spec.cpu_runner_dependencies_json))
        runner = _resolve_factory(spec.cpu_runner_selector, runner_dependencies,
            spec.cpu_runner_identity_sha256)
        invoke_cpu_method_shell_runner(runner, config=config, run_root=root,
            rank=rank, world_size=world, launch_id=spec.launch_id,
            runner_args=json.loads(spec.cpu_runner_args_json))
        return
    if phased_online:
        if online_diagnostic:
            from yuformer_rl_ext.rl_online_gpu_phases import (
                run_fresh_step1, run_continue_step1_to_step2, run_restore_step2)
            phase_functions = (run_fresh_step1, run_continue_step1_to_step2, run_restore_step2)
            phase_receipts = (root / "online-prefix-step1.json",
                root / "online-diagnostic-result.json",
                root / "online-fresh-process-restore-result.json")
        else:
            from yuformer_rl_ext.full152_native_phases import (
                run_fresh_step1, run_continue_step1_to_step2, run_restore_step2)
            phase_functions = (run_fresh_step1, run_continue_step1_to_step2, run_restore_step2)
            phase_receipts = (root / "full152-prefix-step1.json",
                root / "full152-step2-result.json", root / "full152-restore-result.json")
        def make_trainer(candidate_config):
            candidate = candidate_config.build()
            if node_context is not None:
                from yuformer_posttrain_control.runtime_context import install_train_step_fence
                install_train_step_fence(candidate, node_context, terminal_attribute="_rl_terminal")
            return candidate
        common = dict(
            build_config=lambda *, origin, run_intent, **extra: factory(
                run_root=str(root), run_intent=run_intent, origin=origin,
                config_factory_selector=spec.config_factory_selector,
                config_factory_identity_sha256=spec.config_factory_identity_sha256, **extra),
            build_origin=lambda *, run_intent, **_extra: origin, make_trainer=make_trainer,
            origin_kwargs={}, config_kwargs=kwargs,
            model_config_path=kwargs["model_config_path"])
        if spec.diagnostic_phase == "fresh":
            phase_functions[0](**common, run_root=str(root),
                prefix_path=str(phase_receipts[0]))
        elif spec.diagnostic_phase == "continue":
            phase_functions[1](**common, run_root=str(root),
                prefix_path=str(phase_receipts[0]), result_path=str(phase_receipts[1]))
        elif spec.diagnostic_phase == "restore":
            phase_functions[2](**common, run_root=str(root),
                prefix_path=str(phase_receipts[0]), step2_result_path=str(phase_receipts[1]),
                restore_result_path=str(phase_receipts[2]))
        else:
            raise ValueError("E_ONLINE_DIAGNOSTIC_PHASE")
        return
    trainer = config.build()
    try:
        if node_context is not None:
            from yuformer_posttrain_control.runtime_context import install_train_step_fence
            install_train_step_fence(trainer, node_context, terminal_attribute="_rl_terminal")
        if spec.mode == "gpu_qualification":
            from yuformer_rl_ext.rl_gpu_tiny_canary import run_full_trainer_one_update
            run_full_trainer_one_update(
                trainer=trainer, config=config, run_root=root, rank=rank, world_size=world,
                launch_id=spec.launch_id, selected_gpu_indices=kwargs["selected_gpu_indices"],
                handoff_identity_sha256=json.loads(spec.factory_kwargs_json)["context_handoff_sha256"],
                model_config_path=json.loads(spec.factory_kwargs_json)["model_config_path"],
            )
            return
        trainer.train()
    finally:
        close = getattr(trainer, "close", None)
        if callable(close):
            close()


def launch(*, run_root: str | Path, run_intent: str,
        origin: VerifiedRunOrigin | None, config_factory_selector: str,
        config_factory_dependencies: tuple[str, ...], factory_kwargs: dict[str, Any], nproc_per_node: int,
        timeout_seconds: int, mode: str,
        production_approval_sha256: str = "",
        resource_approval_sha256: str = "",
        cpu_runner_selector: str = "",
        cpu_runner_dependencies: tuple[str, ...] = (),
         cpu_runner_args: dict[str, Any] | None = None,
         gpu_indices: tuple[int, ...] = (),
         node_control_source_root: str = "",
         node_control_identity_sha256: str = "",
         node_output_dir: str = "", diagnostic_phase: str = "") -> int:
    """Reserve output and invoke the pinned one-node torchrun worker.

    Production is disabled until its exact launcher qualification receipt is
    pinned in this source. ``cpu_qualification`` is an explicit distinct mode
    and does not imply CUDA, full-size checkpoint, or production approval.
    """
    root = Path(run_root)
    if mode == "production" and (not _RUNTIME_LAUNCH_APPROVAL_SHA256
            or production_approval_sha256 != _RUNTIME_LAUNCH_APPROVAL_SHA256
            or not _RUNTIME_RESOURCE_APPROVAL_SHA256
            or resource_approval_sha256 != _RUNTIME_RESOURCE_APPROVAL_SHA256):
        raise ValueError("production RL launcher has no admitted release and resource receipts")
    if mode not in {"production", "cpu_qualification", "gpu_qualification"}:
        raise ValueError("unsupported RL launch mode")
    if mode == "cpu_qualification":
        if node_control_source_root or node_control_identity_sha256 or node_output_dir:
            raise ValueError("CPU qualification cannot request node admission")
    else:
        if not node_control_source_root:
            node_control_source_root = os.environ.get(_NODE_CONTROL_ENV, "")
        if not node_control_identity_sha256:
            node_control_identity_sha256 = _NODE_CONTROL_IDENTITY_SHA256
        if not node_output_dir:
            node_output_dir = str(root)
        if node_output_dir != str(root):
            raise ValueError("node reservation output must equal the RL run root")
        _require_common_node_context(node_output_dir, expected_root=node_control_source_root,
                                     expected_identity=node_control_identity_sha256)
    if mode == "cpu_qualification":
        if not cpu_runner_selector:
            raise ValueError("CPU qualification must name a method-shell runner; Config.build is not CPU-safe")
        cpu_runner_identity = _factory_identity(cpu_runner_selector, cpu_runner_dependencies)
    else:
        if cpu_runner_selector or cpu_runner_dependencies or cpu_runner_args:
            raise ValueError("non-CPU launch cannot accept a CPU-only runner")
        cpu_runner_identity = ""
    if mode == "gpu_qualification":
        if nproc_per_node not in {1, 2, 8} or len(gpu_indices) != nproc_per_node:
            raise ValueError("GPU qualification requires an exact 1/2/8 physical device roster")
        online = (nproc_per_node == 8
            and config_factory_selector in {_ONLINE_DIAGNOSTIC_FACTORY,
                _FULL152_NATIVE_FACTORY})
        allowed = {"yuformer_rl_ext.rl_gpu_tiny_config:build_config"}
        if nproc_per_node == 8:
            allowed.update({_ONLINE_DIAGNOSTIC_FACTORY, _FULL152_NATIVE_FACTORY})
        if (config_factory_selector not in allowed
                or run_intent not in {"new_run", "same_run_resume"}
                or (run_intent == "same_run_resume" and not online)):
            raise ValueError("GPU qualification factory/intent is not admitted")
        phase_intent = {"fresh": "new_run", "continue": "same_run_resume",
                        "restore": "same_run_resume"}
        if online:
            if (diagnostic_phase not in phase_intent
                    or phase_intent[diagnostic_phase] != run_intent):
                raise ValueError("online diagnostic phase/intent is not admitted")
            required = (_FULL152_PHASE_WORKER_DEPENDENCIES
                if config_factory_selector == _FULL152_NATIVE_FACTORY
                else _ONLINE_PHASE_WORKER_DEPENDENCIES)
            if not required.issubset(set(config_factory_dependencies)):
                raise ValueError("online phase worker functions must be source-pinned dependencies")
        elif diagnostic_phase:
            raise ValueError("diagnostic phase requires the exact eight-rank online factory")
        full152 = (nproc_per_node == 8
            and config_factory_selector == _FULL152_NATIVE_FACTORY)
        if run_intent == "new_run":
            if not isinstance(origin, VerifiedRunOrigin):
                raise ValueError("GPU diagnostic requires a producer-issued run origin")
            if full152:
                _require_full152_weight_only_origin(origin.manifest)
            elif (origin.manifest.origin_kind != "fresh_initialization"
                    or origin.manifest.parent_proof is not None
                    or origin.manifest.training_seed is None):
                raise ValueError("tiny GPU diagnostic requires producer-issued fresh synthetic origin")
        elif not online or origin is not None:
            raise ValueError("only an admitted eight-rank online diagnostic may resume its own run")
        if (any(type(i) is not int or not 0 <= i < 8 for i in gpu_indices)
                or len(set(gpu_indices)) != len(gpu_indices)):
            raise ValueError("GPU qualification device roster is invalid")
    elif gpu_indices:
        raise ValueError("only GPU qualification may bind physical GPU indices")
    elif diagnostic_phase:
        raise ValueError("diagnostic phase is unavailable outside online GPU qualification")
    if cpu_runner_args is None:
        cpu_runner_args = {}
    if (type(cpu_runner_args) is not dict or len(_canonical(cpu_runner_args)) > 4096
            or _canonical(json.loads(_canonical(cpu_runner_args).decode())) != _canonical(cpu_runner_args)):
        raise ValueError("CPU runner args must be a bounded canonical JSON object")
    if not isinstance(factory_kwargs, dict) or _canonical(factory_kwargs).decode() != json.dumps(
            factory_kwargs, sort_keys=True, separators=(",", ":"), allow_nan=False):
        raise ValueError("factory kwargs must be canonical JSON-compatible values")
    callback_identity = _factory_identity(config_factory_selector, config_factory_dependencies)
    if run_intent == "new_run":
        if not isinstance(origin, VerifiedRunOrigin):
            raise TypeError("new run requires producer-issued origin")
        origin.verify()
        origin = bind_origin_to_config_factory(origin,
            selector=config_factory_selector, identity_sha256=callback_identity)
    elif run_intent == "same_run_resume":
        if origin is not None:
            raise ValueError("same-run resume loads its origin from the existing run directory")
    else:
        raise ValueError("launch intent must be new_run or same_run_resume")
    with OutputReservation(root, mode=run_intent):
        if run_intent == "new_run":
            try:
                write_origin_once(root, origin)
            except BaseException:
                try:
                    root.rmdir()
                except OSError:
                    pass
                raise
        else:
            # Existing canonical manifest must be usable before launching;
            # manager.load later authenticates the matching complete DCP head.
            origin = load_same_run_origin(root,
                source_attestation_sha256=factory_kwargs.get("source_attestation_sha256", ""),
                model_config_path=factory_kwargs.get("model_config_path", ""))
            if (origin.manifest.config_factory_selector != config_factory_selector
                    or origin.manifest.config_factory_identity_sha256 != callback_identity):
                raise ValueError("same-run config factory differs from the persisted origin binding")
        try:
            factory = _resolve_factory(config_factory_selector,
                config_factory_dependencies, callback_identity)
            preflight_config = factory(run_root=str(root), run_intent=run_intent,
                origin=origin, config_factory_selector=config_factory_selector,
                config_factory_identity_sha256=callback_identity, **factory_kwargs)
            online_diagnostic = (mode == "gpu_qualification"
                and config_factory_selector in {_ONLINE_DIAGNOSTIC_FACTORY,
                    _FULL152_NATIVE_FACTORY})
            _validate_built_config(preflight_config, origin=origin, run_intent=run_intent,
                gpu_diagnostic=(mode == "gpu_qualification" and not online_diagnostic),
                online_diagnostic=online_diagnostic)
            validate_origin_for_recipe(origin.manifest, run_intent=run_intent,
                model_config_path=factory_kwargs["model_config_path"],
                source_attestation_sha256=preflight_config.window_source_identity,
                training_seed=getattr(preflight_config.debug, "seed", None),
                config_factory_selector=config_factory_selector,
                config_factory_identity_sha256=callback_identity)
            expected_config_sha = stable_config_sha256(preflight_config)
        except BaseException:
            if run_intent == "new_run":
                try:
                    (root / "rl-origin-manifest.json").unlink()
                    root.rmdir()
                except OSError:
                    pass
            raise
        launch_id = secrets.token_hex(16)
        spec = LaunchSpec(
            schema=_LAUNCH_SPEC_SCHEMA, run_root=str(root), run_intent=run_intent,
            origin_manifest_sha256=origin.manifest.sha256,
            config_factory_selector=config_factory_selector,
            config_factory_identity_sha256=callback_identity,
            config_factory_dependencies_json=_canonical(list(config_factory_dependencies)).decode(),
            factory_kwargs_json=_canonical(factory_kwargs).decode(),
            expected_config_sha256=expected_config_sha,
            nproc_per_node=nproc_per_node,
            rendezvous_timeout_seconds=timeout_seconds, mode=mode,
            launch_id=launch_id,
            production_approval_sha256=(production_approval_sha256 if mode == "production" else ""),
            resource_approval_sha256=(resource_approval_sha256 if mode == "production" else ""),
            cpu_runner_selector=cpu_runner_selector,
            cpu_runner_identity_sha256=cpu_runner_identity,
            cpu_runner_dependencies_json=_canonical(list(cpu_runner_dependencies)).decode(),
            cpu_runner_args_json=_canonical(cpu_runner_args).decode(),
            node_control_source_root=node_control_source_root,
            node_control_identity_sha256=node_control_identity_sha256,
            node_output_dir=node_output_dir,
            diagnostic_phase=diagnostic_phase)
        spec_path = root.parent / f".{root.name}.rl-launch-spec-{launch_id}.json"
        fd = os.open(spec_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(spec.serialized())
            stream.flush()
            os.fsync(stream.fileno())
        rendezvous = root.parent / f".{root.name}.rl-launch-ranks-{launch_id}"
        rendezvous.mkdir(mode=0o700)
        argv = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                "--nnodes=1", f"--nproc-per-node={nproc_per_node}",
                "-m", "yuformer_rl_ext.rl_production_launcher", "--worker-spec", str(spec_path)]
        env = dict(os.environ)
        if mode == "cpu_qualification":
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif mode == "gpu_qualification":
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_indices)
        child = None
        _write_active_owner(root, launch_id=launch_id)
        try:
            child = subprocess.Popen(argv, env=env, start_new_session=True,
                stdin=subprocess.DEVNULL)
            _write_active_owner(root, launch_id=launch_id, child_pid=child.pid)
            try:
                returncode = child.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("RL torchrun launcher exceeded its bounded timeout") from exc
            if returncode != 0:
                raise RuntimeError(f"RL torchrun exited with status {returncode}")
            return returncode
        finally:
            primary_error = sys.exc_info()[1]
            cleanup_error = None
            # An interrupt/error must not release the folder lock while this
            # launcher's worker process group may still be training.
            try:
                if child is not None:
                    _terminate_process_group(child.pid)
                    if child.poll() is None:
                        child.wait()
                    if _process_group_alive(child.pid):
                        raise RuntimeError("worker process group remains alive after cleanup")
                    _remove_active_owner(root, launch_id=launch_id)
                    _cleanup_rank_rendezvous(rendezvous,
                        world_size=nproc_per_node, pgid=child.pid)
                else:
                    _remove_active_owner(root, launch_id=launch_id)
                    # No child started, so this unique rendezvous directory
                    # cannot have live workers. The helper still refuses to
                    # remove any unexpected entries.
                    _cleanup_rank_rendezvous(rendezvous,
                        world_size=nproc_per_node, pgid=None)
                spec_path.unlink(missing_ok=True)
            except BaseException as exc:
                cleanup_error = exc
            if cleanup_error is not None:
                if primary_error is not None:
                    primary_error.add_note(
                        f"launcher cleanup also failed; artifacts retained where possible: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}")
                else:
                    raise cleanup_error


def _main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] != "--worker-spec":
        raise SystemExit("expected --worker-spec PATH")
    worker_main(sys.argv[2])
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

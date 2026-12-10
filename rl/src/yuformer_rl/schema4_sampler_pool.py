"""Prepare-only typed process pool around the reviewed schema-v4 Pipe adapter.

This module is a candidate delta for C1, not applied to the repository.  It
owns the Pipes and child processes; it deliberately supports fresh EMPTY
journals only until a durable worker-reincarnation transition is qualified.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import secrets
import stat
import time
from typing import Any, Mapping

import torch

from .durable_rollouts import RolloutJournal, canonical
from .online_training import NativeRolloutWorker
from .schema4_sampler_worker import PipeDCPInstallCoordinator, serve_schema4_sampler_worker
from .tensor_cached_sampler import SamplerLimits, model_config_sha256

_MAX_CONFIG_BYTES = 32 << 10
_MAX_CONTROL_BYTES = 4096
_MAX_BOOTSTRAP_BYTES = 64 << 10
_SHA_CHARS = frozenset("0123456789abcdef")


def _canonical_sha(value: Any, label: str) -> str:
    if (type(value) is not str or len(value) != 64
            or any(char not in _SHA_CHARS for char in value)):
        raise ValueError(f"{label} must be lowercase SHA256")
    return value


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _resolve_source_bound(selector: str, expected_file_sha256: str):
    if (type(selector) is not str or selector.count(":") != 1
            or len(selector.encode()) > 256):
        raise ValueError("worker factories must be bounded module:attribute selectors")
    _canonical_sha(expected_file_sha256, "factory source SHA")
    module_name, attr = selector.split(":", 1)
    module = importlib.import_module(module_name)
    path = getattr(module, "__file__", None)
    if not isinstance(path, str):
        raise ValueError("worker factory module has no regular source file")
    before = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_size > (4 << 20):
        raise ValueError("worker factory source must be a regular file no larger than 4 MiB")
    h = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    after = os.stat(path, follow_symlinks=False)
    if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
        raise ValueError("worker factory source changed while being verified")
    if h.hexdigest() != expected_file_sha256:
        raise ValueError("worker factory source differs from typed recipe pin")
    value = getattr(module, attr, None)
    if not callable(value) or getattr(value, "__module__", None) != module_name:
        raise ValueError("worker selector must name a module-defined callable")
    return value


@dataclass(frozen=True, slots=True)
class WorkerFactoryPin:
    selector: str
    module_file_sha256: str

    def __post_init__(self):
        _canonical_sha(self.module_file_sha256, "worker factory module SHA")
        if self.selector.count(":") != 1 or len(self.selector.encode()) > 256:
            raise ValueError("invalid worker factory selector")


@dataclass(frozen=True, slots=True)
class Schema4SamplerPoolConfig:
    """Content-addressed worker recipe; paths are confined to explicit roots.

    Factory contracts:
      journal_factory(config: dict) -> non-owner schema-4 RolloutJournal
      model_factory(config: dict) -> fresh CPU torch.nn.Module
      prompt_resolver(prompt_id: str) -> immutable token-ID sequence
      reward_function(prompt_id, response_ids, terminated) -> finite numeric reward

    The prompt/reward factories are separately bound in ``WorkerFactoryPin``;
    verifier truth and task data remain the journal/task producer's contract.
    """

    worker_ids: tuple[str, ...]
    journal_factory: WorkerFactoryPin
    model_factory: WorkerFactoryPin
    prompt_resolver: WorkerFactoryPin
    reward_function: WorkerFactoryPin
    worker_journal_config_json: str
    model_config_json: str
    group_size: int
    max_new_tokens: int
    eos_token_id: int
    sampler_max_group_size: int
    sampler_max_prompt_tokens: int
    sampler_max_new_tokens: int
    sampler_max_group_action_tokens: int
    sampler_max_estimated_kv_bytes: int
    sampler_max_output_buffer_bytes: int
    trainer_dp_world_size: int = 1
    lease_seconds: int = 30
    rpc_timeout_seconds: float = 30.0
    child_start_timeout_seconds: float = 30.0
    child_stop_timeout_seconds: float = 10.0
    max_install_state_bytes: int = 64 << 20

    def __post_init__(self):
        if (not isinstance(self.worker_ids, tuple) or not self.worker_ids
                or len(self.worker_ids) > 16 or len(set(self.worker_ids)) != len(self.worker_ids)
                or any(type(v) is not str or not v or len(v.encode()) > 128 for v in self.worker_ids)):
            raise ValueError("worker IDs must be a unique bounded 1..16 tuple")
        for name in ("journal_factory", "model_factory", "prompt_resolver", "reward_function"):
            if not isinstance(getattr(self, name), WorkerFactoryPin):
                raise TypeError(f"{name} must be a typed WorkerFactoryPin")
        for name in ("worker_journal_config_json", "model_config_json"):
            raw = getattr(self, name)
            if type(raw) is not str or not raw or len(raw.encode()) > _MAX_CONFIG_BYTES:
                raise ValueError(f"{name} must be bounded canonical JSON")
            body = json.loads(raw)
            if _canonical(body).decode() != raw or type(body) is not dict:
                raise ValueError(f"{name} must be a canonical JSON object")
        worker_journal = json.loads(self.worker_journal_config_json)
        journal_root = worker_journal.get("directory")
        if (type(journal_root) is not str or not os.path.isabs(journal_root)
                or len(journal_root.encode()) > 4096):
            raise ValueError("worker journal directory must be a bounded absolute path")
        for name in ("group_size", "max_new_tokens", "sampler_max_group_size",
                     "sampler_max_prompt_tokens", "sampler_max_new_tokens",
                     "sampler_max_group_action_tokens", "sampler_max_estimated_kv_bytes",
                     "sampler_max_output_buffer_bytes", "lease_seconds", "max_install_state_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (type(self.eos_token_id) is not int or self.eos_token_id < 0
                or type(self.trainer_dp_world_size) is not int or self.trainer_dp_world_size != 1
                or self.group_size > self.sampler_max_group_size
                or self.max_new_tokens > self.sampler_max_new_tokens
                or self.lease_seconds > 3600
                or self.max_install_state_bytes > 64 << 20):
            raise ValueError("worker generation/install limits exceed the reviewed tiny-CPU contract")
        for name in ("rpc_timeout_seconds", "child_start_timeout_seconds", "child_stop_timeout_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 3600:
                raise ValueError(f"{name} must be finite, positive and bounded")
        _canonical(self.identity_dict())

    def identity_dict(self) -> dict[str, Any]:
        return {
            "schema": "schema4-sampler-process-pool-config-v1",
            "worker_ids": list(self.worker_ids),
            "factories": {name: {"selector": getattr(self, name).selector,
                                  "module_file_sha256": getattr(self, name).module_file_sha256}
                          for name in ("journal_factory", "model_factory", "prompt_resolver", "reward_function")},
            "worker_journal_config": json.loads(self.worker_journal_config_json),
            "model_config": json.loads(self.model_config_json),
            "group_size": self.group_size, "max_new_tokens": self.max_new_tokens,
            "eos_token_id": self.eos_token_id,
            "sampler_max_group_size": self.sampler_max_group_size,
            "sampler_max_prompt_tokens": self.sampler_max_prompt_tokens,
            "sampler_max_new_tokens": self.sampler_max_new_tokens,
            "sampler_max_group_action_tokens": self.sampler_max_group_action_tokens,
            "sampler_max_estimated_kv_bytes": self.sampler_max_estimated_kv_bytes,
            "sampler_max_output_buffer_bytes": self.sampler_max_output_buffer_bytes,
            "trainer_dp_world_size": self.trainer_dp_world_size,
            "lease_seconds": self.lease_seconds,
            "rpc_timeout_seconds": self.rpc_timeout_seconds,
            "child_start_timeout_seconds": self.child_start_timeout_seconds,
            "child_stop_timeout_seconds": self.child_stop_timeout_seconds,
            "max_install_state_bytes": self.max_install_state_bytes,
        }

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical(self.identity_dict())).hexdigest()

    def build(self) -> "Schema4SamplerPool":
        return Schema4SamplerPool(self)


def _control_packet(kind: str, worker_id: str, incarnation: str, *,
                    model_sha: str | None = None, stage: str | None = None,
                    error_type: str | None = None) -> bytes:
    body = {"schema": "schema4-sampler-pool-control-v1", "kind": kind,
            "worker_id": worker_id, "worker_incarnation": incarnation}
    if kind == "READY" and model_sha is not None:
        body["model_config_sha256"] = model_sha
    elif kind == "START_FAILED" and stage is not None and error_type is not None:
        body["stage"] = stage
        body["error_type"] = error_type
    else:
        raise ValueError("worker control packet kind/fields mismatch")
    raw = _canonical(body)
    if len(raw) > _MAX_CONTROL_BYTES:
        raise ValueError("worker control packet exceeds bound")
    return raw


def _encode_worker_bootstrap(config: Schema4SamplerPoolConfig, *,
        expected_journal_config: Mapping[str, Any], worker_id: str,
        worker_incarnation: str) -> bytes:
    """Serialize the exact typed recipe shape used by the spawned child."""
    if not isinstance(config, Schema4SamplerPoolConfig):
        raise TypeError("worker bootstrap requires the typed pool config")
    if worker_id not in config.worker_ids or type(worker_incarnation) is not str or not worker_incarnation:
        raise ValueError("worker bootstrap identity is outside the typed roster")
    if not isinstance(expected_journal_config, Mapping):
        raise TypeError("worker bootstrap requires the coordinator's typed journal config")
    body = config.identity_dict()
    body.update({
        "expected_journal_config": dict(expected_journal_config),
        "worker_id": worker_id,
        "worker_incarnation": worker_incarnation,
        "recipe_sha256": config.sha256,
    })
    raw = _canonical(body)
    if len(raw) > _MAX_BOOTSTRAP_BYTES:
        raise ValueError("worker bootstrap payload exceeds its 64 KiB bound")
    return raw


def _decode_worker_bootstrap(raw: bytes) -> dict[str, Any]:
    if type(raw) is not bytes or not 0 < len(raw) <= _MAX_BOOTSTRAP_BYTES:
        raise ValueError("worker bootstrap bytes exceed the configured bound")
    body = json.loads(raw)
    identity_fields = {
        "schema", "worker_ids", "factories", "worker_journal_config", "model_config",
        "group_size", "max_new_tokens", "eos_token_id", "sampler_max_group_size",
        "sampler_max_prompt_tokens", "sampler_max_new_tokens", "sampler_max_group_action_tokens",
        "sampler_max_estimated_kv_bytes", "sampler_max_output_buffer_bytes",
        "trainer_dp_world_size", "lease_seconds", "rpc_timeout_seconds",
        "child_start_timeout_seconds", "child_stop_timeout_seconds", "max_install_state_bytes",
    }
    required = identity_fields | {
        "expected_journal_config", "worker_id", "worker_incarnation", "recipe_sha256",
    }
    if (type(body) is not dict or set(body) != required
            or body.get("schema") != "schema4-sampler-process-pool-config-v1"
            or _canonical(body) != raw):
        raise ValueError("worker bootstrap schema or canonical encoding mismatch")
    identity_body = {key: body[key] for key in identity_fields}
    if hashlib.sha256(_canonical(identity_body)).hexdigest() != body["recipe_sha256"]:
        raise ValueError("worker bootstrap config digest mismatch")
    typed_pool = build_schema4_sampler_pool(_canonical(identity_body).decode())
    if typed_pool.config.identity_dict() != identity_body:
        raise ValueError("worker bootstrap config does not round-trip through its typed recipe")
    if (type(body["worker_ids"]) is not list or body["worker_id"] not in body["worker_ids"]
            or type(body["worker_incarnation"]) is not str or not body["worker_incarnation"]
            or len(body["worker_incarnation"].encode()) > 256
            or type(body["factories"]) is not dict
            or set(body["factories"]) != {"journal_factory", "model_factory", "prompt_resolver", "reward_function"}
            or type(body["worker_journal_config"]) is not dict
            or type(body["expected_journal_config"]) is not dict
            or type(body["model_config"]) is not dict):
        raise ValueError("worker bootstrap typed field shapes mismatch")
    return body


def _worker_process_main(connection, *, bootstrap_packet: bytes, worker_id: str,
                         incarnation: str, stop_event) -> None:
    """Spawn target; safe startup failures expose only stage and exception type."""
    journal = None
    stage = "bootstrap_decode"
    try:
        config = _decode_worker_bootstrap(bootstrap_packet)
        if (config["worker_id"] != worker_id
                or config["worker_incarnation"] != incarnation):
            raise ValueError("bootstrap packet does not match the spawn identity")
        stage = "source_bindings"
        pins = config["factories"]
        journal_factory = _resolve_source_bound(pins["journal_factory"]["selector"],
                                                 pins["journal_factory"]["module_file_sha256"])
        model_factory = _resolve_source_bound(pins["model_factory"]["selector"],
                                              pins["model_factory"]["module_file_sha256"])
        prompt_resolver = _resolve_source_bound(pins["prompt_resolver"]["selector"],
                                                 pins["prompt_resolver"]["module_file_sha256"])
        reward_function = _resolve_source_bound(pins["reward_function"]["selector"],
                                                pins["reward_function"]["module_file_sha256"])
        stage = "journal_open"
        journal = journal_factory(config["worker_journal_config"])
        expected_journal = config["expected_journal_config"]
        if (not isinstance(journal, RolloutJournal) or journal.owner or journal.schema_version != 4
                or _canonical(journal.config) != _canonical(expected_journal)
                or journal.config.get("workers") != sorted(config["worker_ids"])):
            raise ValueError("worker journal factory returned an incompatible non-owner schema-4 journal")
        stage = "model_build"
        model = model_factory(config["model_config"])
        if not isinstance(model, torch.nn.Module):
            raise TypeError("worker model factory did not return a torch module")
        if any(parameter.device.type != "cpu" for parameter in model.parameters()):
            raise ValueError("C2 worker pool is CPU-only")
        if model_config_sha256(model) != journal.config.get("model_config_sha256"):
            raise ValueError("worker model config SHA differs from immutable journal")
        worker = NativeRolloutWorker(worker_id, model, seed=int.from_bytes(os.urandom(8), "big"),
            group_size=config["group_size"], max_new_tokens=config["max_new_tokens"],
            eos_token_id=config["eos_token_id"], worker_incarnation=incarnation)
        connection.send_bytes(_control_packet("READY", worker_id, incarnation,
            model_sha=model_config_sha256(model)))
        limits = SamplerLimits(max_group_size=config["sampler_max_group_size"],
            max_prompt_tokens=config["sampler_max_prompt_tokens"],
            max_new_tokens=config["sampler_max_new_tokens"],
            max_group_action_tokens=config["sampler_max_group_action_tokens"],
            max_estimated_kv_bytes=config["sampler_max_estimated_kv_bytes"],
            max_output_buffer_bytes=config["sampler_max_output_buffer_bytes"])
        import asyncio
        asyncio.run(serve_schema4_sampler_worker(connection, worker=worker, journal=journal,
            sampler_limits=limits, prompt_resolver=prompt_resolver,
            reward_function=reward_function, stop_event=stop_event,
            lease_seconds=config["lease_seconds"]))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        try:
            safe_type = type(exc).__name__
            if (type(safe_type) is not str or not safe_type.isascii()
                    or not safe_type.replace("_", "").isalnum() or len(safe_type) > 64):
                safe_type = "UnknownError"
            connection.send_bytes(_control_packet("START_FAILED", worker_id, incarnation,
                stage=stage, error_type=safe_type))
        except BaseException:
            pass
        raise
    finally:
        if journal is not None:
            journal.close()
        connection.close()


class Schema4SamplerPool:
    """Lazy owned process roster, install callback, and explicit cleanup."""
    def __init__(self, config: Schema4SamplerPoolConfig):
        if not isinstance(config, Schema4SamplerPoolConfig):
            raise TypeError("typed schema-4 sampler pool config required")
        self.config = config
        self._processes: dict[str, Any] = {}
        self._connections: dict[str, Any] = {}
        self._events: dict[str, Any] = {}
        self._incarnations: dict[str, str] = {}
        self._coordinator: PipeDCPInstallCoordinator | None = None
        self._journal: RolloutJournal | None = None
        self._terminal = False
        self.failed_exitcodes: dict[str, int] = {}

    def worker_incarnations(self, *, journal: RolloutJournal, trainer) -> Mapping[str, str]:
        if self._terminal:
            raise RuntimeError("sampler pool is terminal")
        if not isinstance(journal, RolloutJournal) or journal.schema_version != 4 or not journal.owner:
            raise ValueError("pool startup requires the real owner schema-4 journal")
        if set(journal.config["workers"]) != set(self.config.worker_ids):
            raise ValueError("typed process roster differs from immutable journal worker roster")
        bridge = journal.dcp_bridge_state()
        bridge_state = bridge.get("state")
        if bridge_state not in ("EMPTY", "RECOVERING", "INSTALL_PENDING"):
            raise ValueError("owned pool startup requires EMPTY bootstrap or a fenced durable restore")
        if bridge_state == "EMPTY" and journal.meta("version") != journal.config["base_version"]:
            raise ValueError("fresh owned pool version differs from immutable journal base")
        restoring = bridge_state in ("RECOVERING", "INSTALL_PENDING")
        resume = journal.active_dcp_resume_context() if restoring else None
        if restoring:
            cursor = journal.meta("dispatch_next_update")
            tx = None if resume is None else journal.dcp_checkpoint_transaction(resume["transaction_id"])
            if (resume is None or resume["state"] != bridge_state
                    or tx is None
                    or tx["state"] not in ("ACTIVE", "INSTALL_PENDING")
                    or tx["generation_id"] != resume["generation_id"]
                    or tx["manifest_sha"] != resume["manifest_sha256"]
                    or tx["expected_post_step"] != resume["step"]
                    or journal.meta("dcp_durable_step") != resume["step"]
                    or trainer.step != resume["step"]
                    or not resume["manifest_sha256"]):
                raise ValueError("owned pool recovery requires the exact journal-selected DCP step and manifest")
            if bridge_state == "RECOVERING":
                if tx["state"] == "ACTIVE" and resume["step"] != cursor:
                    raise ValueError("active-head reinstall must preserve the committed dispatch cursor")
                if tx["state"] == "INSTALL_PENDING" and resume["step"] not in (cursor, cursor + 1):
                    raise ValueError("marker-complete pending generation is not adjacent to the cursor")
            if bridge_state == "INSTALL_PENDING" and resume["step"] not in (cursor, cursor + 1):
                raise ValueError("pending durable restore is not adjacent to the unadvanced dispatch cursor")
        old_bindings = {}
        for worker_id in self.config.worker_ids:
            try:
                old_bindings[worker_id] = journal.worker_binding(worker_id)
            except ValueError:
                if restoring:
                    raise ValueError("recovery refuses missing historical worker binding")
                old_bindings[worker_id] = None
        if self._processes:
            raise RuntimeError("process pool startup is exactly once")
        self._journal = journal
        # Bind each new process incarnation before it can observe the journal
        # service loop. During recovery this advances the persisted sync epoch
        # and invalidates every old lease/ACK before a worker can receive a
        # DCP reinstall request.
        for worker_id in self.config.worker_ids:
            prior = old_bindings[worker_id]
            if prior is None:
                if restoring:
                    raise ValueError("recovery cannot manufacture a missing worker epoch")
                epoch = 1
            else:
                if (type(prior["sync_epoch"]) is not int or prior["sync_epoch"] < 1
                        or not isinstance(prior["incarnation"], str) or not prior["incarnation"]):
                    raise ValueError("pool restart refuses a malformed historical worker epoch")
                if not restoring and (bridge_state != "EMPTY" or any(prior[name] is not None
                        for name in ("policy_head_sha", "version", "weights", "sampler_contract_sha",
                                     "acknowledged_epoch"))):
                    raise ValueError("fresh pool may rotate only an unacknowledged empty-head binding")
                epoch = prior["sync_epoch"] + 1
            journal.register_sampler_worker(worker_id,
                incarnation=secrets.token_hex(32), sync_epoch=epoch)
            self._incarnations[worker_id] = journal.worker_binding(worker_id)["incarnation"]
        ctx = mp.get_context("spawn")
        try:
            for worker_id in self.config.worker_ids:
                incarnation = self._incarnations[worker_id]
                bootstrap_packet = _encode_worker_bootstrap(self.config,
                    expected_journal_config=journal.config,
                    worker_id=worker_id, worker_incarnation=incarnation)
                parent_conn, child_conn = ctx.Pipe(duplex=True)
                stop_event = ctx.Event()
                process = ctx.Process(target=_worker_process_main, kwargs={
                    "connection": child_conn, "bootstrap_packet": bootstrap_packet,
                    "worker_id": worker_id, "incarnation": incarnation,
                    "stop_event": stop_event,
                }, name=f"yuformer-schema4-{worker_id}", daemon=False)
                process.start()
                child_conn.close()
                self._processes[worker_id] = process
                self._connections[worker_id] = parent_conn
                self._events[worker_id] = stop_event
                self._incarnations[worker_id] = incarnation
            deadline = time.monotonic() + self.config.child_start_timeout_seconds
            for worker_id in self.config.worker_ids:
                conn = self._connections[worker_id]
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not conn.poll(remaining):
                    raise TimeoutError("sampler child startup deadline expired")
                raw = conn.recv_bytes(_MAX_CONTROL_BYTES)
                packet = json.loads(raw)
                common = {"schema", "kind", "worker_id", "worker_incarnation"}
                if (not isinstance(packet, dict) or not common.issubset(packet)
                        or packet["schema"] != "schema4-sampler-pool-control-v1"
                        or packet["worker_id"] != worker_id
                        or packet["worker_incarnation"] != self._incarnations[worker_id]
                        or _canonical(packet) != raw):
                    raise RuntimeError("sampler worker startup identity/config ACK mismatch")
                if packet["kind"] == "START_FAILED":
                    if set(packet) != common | {"stage", "error_type"}:
                        raise RuntimeError("sampler worker startup failure packet schema mismatch")
                    raise RuntimeError(f"sampler worker startup failed at {packet['stage']} ({packet['error_type']})")
                if (packet["kind"] != "READY"
                        or set(packet) != common | {"model_config_sha256"}
                        or packet["model_config_sha256"] != journal.config["model_config_sha256"]):
                    raise RuntimeError("sampler worker startup identity/config ACK mismatch")
            self._coordinator = PipeDCPInstallCoordinator(journal=journal,
                worker_connections=self._connections,
                timeout_seconds=self.config.rpc_timeout_seconds)
            return dict(self._incarnations)
        except BaseException as startup_error:
            try:
                self.close()
            except BaseException as cleanup_error:
                if hasattr(startup_error, "add_note"):
                    startup_error.add_note(
                        f"sampler startup cleanup also failed: {type(cleanup_error).__name__}; "
                        f"worker exit codes={self.failed_exitcodes}")
            raise

    def install_checkpoint(self, *, transaction_id, generation_path, manifest,
                           checkpoint_manifest_sha256):
        if self._terminal or self._coordinator is None:
            raise RuntimeError("sampler process pool is not started or is terminal")
        if not isinstance(manifest, dict) or manifest.get("generation_id") is None:
            raise ValueError("verified DCP manifest is required")
        try:
            return self._coordinator(transaction_id=transaction_id,
                generation_path=generation_path, manifest=manifest,
                checkpoint_manifest_sha256=checkpoint_manifest_sha256)
        except BaseException:
            self._terminal = True
            raise

    def close(self) -> None:
        """Bounded shutdown; any surviving child makes the pool terminal."""
        if self._terminal and not self._processes:
            return
        for event in self._events.values():
            event.set()
        deadline = time.monotonic() + self.config.child_stop_timeout_seconds
        for process in self._processes.values():
            process.join(max(0.0, deadline - time.monotonic()))
        alive = [worker for worker, process in self._processes.items() if process.is_alive()]
        for worker in alive:
            self._processes[worker].terminate()
        kill_deadline = time.monotonic() + 2.0
        for worker in alive:
            self._processes[worker].join(max(0.0, kill_deadline - time.monotonic()))
        stubborn = [worker for worker, process in self._processes.items() if process.is_alive()]
        for worker in stubborn:
            self._processes[worker].kill()
        final_deadline = time.monotonic() + 2.0
        for worker in stubborn:
            self._processes[worker].join(max(0.0, final_deadline - time.monotonic()))
        surviving = [worker for worker, process in self._processes.items() if process.is_alive()]
        failed_exits = {worker: process.exitcode for worker, process in self._processes.items()
                        if process.exitcode not in (0, None)}
        self.failed_exitcodes = dict(failed_exits)
        for conn in self._connections.values():
            try:
                conn.close()
            except OSError:
                pass
        if self._coordinator is not None:
            self._coordinator.close()
        self._terminal = True
        if surviving:
            raise RuntimeError("sampler children survived bounded terminate; caller must quarantine run output")
        for process in self._processes.values():
            process.close()
        self._processes.clear()
        self._connections.clear()
        self._events.clear()
        self._incarnations.clear()
        self._coordinator = None
        if failed_exits:
            raise RuntimeError("sampler child exited unexpectedly; failed worker exit codes are retained")


def make_pool_callbacks(config: Schema4SamplerPoolConfig):
    """Factory exposed to a typed Loader.Config selector; no global registry."""
    pool = config.build()
    return pool.worker_incarnations, pool.install_checkpoint, pool


def build_schema4_sampler_pool(config_json: str) -> Schema4SamplerPool:
    """Loader.Config selector: parse a fully typed, canonical pool recipe."""
    if type(config_json) is not str or not 0 < len(config_json.encode()) <= _MAX_CONFIG_BYTES:
        raise ValueError("sampler pool config JSON is outside its byte bound")
    body = json.loads(config_json)
    if type(body) is not dict or _canonical(body).decode() != config_json:
        raise ValueError("sampler pool config must be canonical JSON")
    expected = {
        "schema", "worker_ids", "factories", "worker_journal_config",
        "model_config", "group_size", "max_new_tokens", "eos_token_id",
        "sampler_max_group_size", "sampler_max_prompt_tokens", "sampler_max_new_tokens",
        "sampler_max_group_action_tokens", "sampler_max_estimated_kv_bytes",
        "sampler_max_output_buffer_bytes", "trainer_dp_world_size", "lease_seconds",
        "rpc_timeout_seconds", "child_start_timeout_seconds", "child_stop_timeout_seconds",
        "max_install_state_bytes",
    }
    if set(body) != expected or body["schema"] != "schema4-sampler-process-pool-config-v1":
        raise ValueError("sampler pool config schema mismatch")
    factories = body["factories"]
    if type(factories) is not dict or set(factories) != {
            "journal_factory", "model_factory", "prompt_resolver", "reward_function"}:
        raise ValueError("sampler worker factory set differs from typed schema")
    pins = {}
    for name, item in factories.items():
        if type(item) is not dict or set(item) != {"selector", "module_file_sha256"}:
            raise ValueError("sampler factory pin is malformed")
        pins[name] = WorkerFactoryPin(**item)
    config = Schema4SamplerPoolConfig(
        worker_ids=tuple(body["worker_ids"]),
        journal_factory=pins["journal_factory"], model_factory=pins["model_factory"],
        prompt_resolver=pins["prompt_resolver"], reward_function=pins["reward_function"],
        worker_journal_config_json=_canonical(body["worker_journal_config"]).decode(),
        model_config_json=_canonical(body["model_config"]).decode(),
        **{key: body[key] for key in expected - {
            "schema", "worker_ids", "factories", "worker_journal_config",
            "model_config"}},
    )
    return config.build()

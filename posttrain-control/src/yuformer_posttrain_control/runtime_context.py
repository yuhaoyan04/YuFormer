"""Fresh environment ticket adapter for a Root-registered node reservation.

This is a verifier, not an issuer. Its ticket is trustworthy only when injected
by the separately pinned Root controller into its registered process tree.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Mapping

from . import node_reservation

ENV_TICKET = "YUFORMER_POSTTRAIN_NODE_TICKET"
MAX_TICKET_BYTES = 8192
MAX_TICKET_LIFETIME = 3600
MAX_ISSUED_AGE = 300
_HEX32 = re.compile(r"[0-9a-f]{32}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_UUID = re.compile(r"GPU-[0-9a-fA-F-]{16,128}\Z")
_TICKET_KEYS = frozenset({"schema", "shared_node_root", "witness_path", "attempt_id",
    "generation", "lease_token", "parent_pid", "parent_start_ticks", "full_gpu_uuids",
    "output_dir", "issued_at_epoch", "expires_epoch"})


class NodeFenceError(RuntimeError):
    pass


def _fail(code: str):
    raise NodeFenceError(code)


def _pairs_unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            _fail("E_TICKET_DUPLICATE_KEY")
        out[key] = value
    return out


def _reject_constant(_value):
    _fail("E_TICKET_NONFINITE")


def _absolute(value):
    return (type(value) is str and bool(value) and Path(value).is_absolute()
            and os.path.normpath(value) == value)


def _ticket(raw: str, contract: Mapping):
    if type(raw) is not str or len(raw.encode("utf-8")) > MAX_TICKET_BYTES:
        _fail("E_TICKET_SIZE")
    try:
        value = json.loads(raw, object_pairs_hook=_pairs_unique, parse_constant=_reject_constant)
    except NodeFenceError:
        raise
    except (UnicodeError, ValueError, RecursionError):
        _fail("E_TICKET_JSON")
    if type(value) is not dict or set(value) != _TICKET_KEYS:
        _fail("E_TICKET_SCHEMA")
    if value["schema"] != "posttrain-stage-node-ticket-v1":
        _fail("E_TICKET_SCHEMA")
    for field in ("shared_node_root", "witness_path", "output_dir"):
        if not _absolute(value[field]):
            _fail("E_TICKET_PATH")
    if value["output_dir"] != contract.get("out_dir"):
        _fail("E_TICKET_OUTPUT_MISMATCH")
    if type(value["attempt_id"]) is not str or not _HEX32.fullmatch(value["attempt_id"]):
        _fail("E_TICKET_ATTEMPT")
    if type(value["lease_token"]) is not str or not _HEX32.fullmatch(value["lease_token"]):
        _fail("E_TICKET_TOKEN")
    for field, minimum in (("generation", 1), ("parent_pid", 1),
                           ("parent_start_ticks", 1), ("issued_at_epoch", 1),
                           ("expires_epoch", 1)):
        if type(value[field]) is not int or value[field] < minimum:
            _fail("E_TICKET_INTEGER")
    if value["expires_epoch"] <= value["issued_at_epoch"] or value["expires_epoch"] - value["issued_at_epoch"] > MAX_TICKET_LIFETIME:
        _fail("E_TICKET_WINDOW")
    now = int(time.time())
    if value["issued_at_epoch"] > now + 5 or now - value["issued_at_epoch"] > MAX_ISSUED_AGE or now >= value["expires_epoch"]:
        _fail("E_TICKET_STALE")
    uuids = value["full_gpu_uuids"]
    if (type(uuids) is not list or len(uuids) != 8
            or any(type(item) is not str or not _UUID.fullmatch(item) for item in uuids)
            or uuids != sorted(uuids) or len(set(uuids)) != 8):
        _fail("E_TICKET_GPU_ROSTER")
    return value


def make_stage_ticket(reservation, *, expires_at_epoch: int, issued_at_epoch: int | None = None) -> dict:
    """Outer-controller helper: snapshot a currently acquired reservation."""
    reservation.assert_owner()
    if reservation.generation is None or reservation.generation_path is None or reservation.token is None:
        _fail("E_RESERVATION_NOT_ACQUIRED")
    try:
        witness = node_reservation._json_object(
            node_reservation._read_regular(reservation.witness_path, node_reservation.MAX_WITNESS_BYTES))
    except BaseException:
        _fail("E_RESERVATION_WITNESS")
    if (witness.get("phase") != "RESERVED"
            or witness.get("attempt_id") != reservation.attempt_id
            or witness.get("generation") != reservation.generation
            or witness.get("lease_token") != reservation.token
            or witness.get("output_dir") != reservation.output_dir):
        _fail("E_RESERVATION_NOT_RESERVED")
    now = int(time.time()) if issued_at_epoch is None else issued_at_epoch
    current = int(time.time())
    if type(now) is not int or type(expires_at_epoch) is not int:
        _fail("E_TICKET_INTEGER")
    if (now > current + 5 or current - now > MAX_ISSUED_AGE
            or expires_at_epoch <= current or expires_at_epoch <= now
            or expires_at_epoch - now > MAX_TICKET_LIFETIME):
        _fail("E_TICKET_WINDOW")
    return {"schema": "posttrain-stage-node-ticket-v1",
        "shared_node_root": str(reservation.root),
        "witness_path": str(reservation.witness_path),
        "attempt_id": reservation.attempt_id,
        "generation": reservation.generation,
        "lease_token": reservation.token,
        "parent_pid": reservation.parent_pid,
        "parent_start_ticks": reservation.parent_start_ticks,
        "full_gpu_uuids": list(reservation.full_gpu_uuids),
        "output_dir": reservation.output_dir,
        "issued_at_epoch": now, "expires_epoch": expires_at_epoch}


def _verify_waitable_registration(ticket):
    # Ticket expiry governs startup admission only, including this bounded
    # registration window. After admission, each fence checks the live lease,
    # current witness, owner generation, and process ancestry.
    now = int(time.time())
    if now >= ticket["expires_epoch"] or now - ticket["issued_at_epoch"] > MAX_ISSUED_AGE:
        _fail("E_TICKET_STALE")
    try:
        if not node_reservation._is_descendant(
                os.getpid(), ticket["parent_pid"], ticket["parent_start_ticks"]):
            _fail("E_STAGE_NOT_PARENT_DESCENDANT")
        number, generation_path, owner = node_reservation._latest_owner(
            Path(ticket["shared_node_root"]))
        if (number != ticket["generation"]
                or generation_path != Path(ticket["witness_path"]).parent
                or owner.get("token") != ticket["lease_token"]
                or owner.get("pid") != ticket["parent_pid"]):
            _fail("E_LEASE_FENCED")
        witness = node_reservation._json_object(node_reservation._read_regular(
            Path(ticket["witness_path"]), node_reservation.MAX_WITNESS_BYTES))
        if (witness.get("phase") != "RESERVED"
                or witness.get("attempt_id") != ticket["attempt_id"]
                or witness.get("generation") != ticket["generation"]
                or witness.get("lease_token") != ticket["lease_token"]
                or witness.get("parent_pid") != ticket["parent_pid"]
                or witness.get("parent_start_ticks") != ticket["parent_start_ticks"]
                or witness.get("output_dir") != ticket["output_dir"]):
            _fail("E_REGISTRATION_NOT_WAITABLE")
    except NodeFenceError:
        raise
    except BaseException:
        _fail("E_REGISTRATION_STATE")


@dataclass(frozen=True)
class NodeContext:
    ticket: dict
    registration_wait_seconds: float = 5.0

    def _assert_current(self):
        t = self.ticket
        try:
            node_reservation.assert_worker_current(
                witness_path=t["witness_path"], shared_node_root=t["shared_node_root"],
                expected_attempt_id=t["attempt_id"], expected_generation=t["generation"],
                expected_token=t["lease_token"], expected_parent_pid=t["parent_pid"],
                expected_parent_start_ticks=t["parent_start_ticks"],
                expected_full_gpu_uuids=t["full_gpu_uuids"])
            witness = node_reservation._json_object(
                node_reservation._read_regular(Path(t["witness_path"]), node_reservation.MAX_WITNESS_BYTES))
        except BaseException as exc:
            msg = str(exc)
            code = msg if re.fullmatch(r"E_[A-Z0-9_]+", msg) else "E_NODE_ASSERTION"
            _fail(code)
        if (witness.get("output_dir") != t["output_dir"]
                or witness.get("attempt_id") != t["attempt_id"]
                or witness.get("generation") != t["generation"]
                or witness.get("lease_token") != t["lease_token"]
                or witness.get("phase") != "CHILD_RUNNING"):
            _fail("E_WITNESS_BINDING")

    def assert_current(self):
        try:
            self._assert_current()
            return
        except NodeFenceError as exc:
            if str(exc) != "E_WORKER_WITNESS_PHASE":
                raise
        # Wait only while this process is a real descendant of the current
        # parent and the exact current witness remains RESERVED. Re-read all
        # fence facts before every wait; a changed owner/phase is immediate fail.
        t = self.ticket
        deadline = time.monotonic() + self.registration_wait_seconds
        while True:
            _verify_waitable_registration(t)
            try:
                self._assert_current()
                return
            except NodeFenceError as exc:
                if str(exc) != "E_WORKER_WITNESS_PHASE":
                    raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _fail("E_REGISTRATION_TIMEOUT")
            time.sleep(min(0.05, remaining))


def require_node_context(contract: Mapping, *, environ=None, registration_wait_seconds=5.0) -> NodeContext:
    env = os.environ if environ is None else environ
    raw = env.get(ENV_TICKET)
    if raw is None:
        _fail("E_NODE_CONTEXT_MISSING")
    ticket = _ticket(raw, contract)
    if (isinstance(registration_wait_seconds, bool)
            or not isinstance(registration_wait_seconds, (int, float))
            or not 0 < registration_wait_seconds <= 10):
        _fail("E_REGISTRATION_WAIT_LIMIT")
    context = NodeContext(ticket, float(registration_wait_seconds))
    context.assert_current()
    return context


def install_train_step_fence(trainer, context: NodeContext, *, terminal_attribute="_sft_terminal") -> None:
    """Fence each update; poison the selected SFT or RL trainer terminal flag."""
    if terminal_attribute not in {"_sft_terminal", "_rl_terminal"}:
        _fail("E_STEP_FENCE_TERMINAL_ATTRIBUTE")
    if terminal_attribute == "_rl_terminal" and type(getattr(trainer, terminal_attribute, None)) is not bool:
        _fail("E_RL_TERMINAL_FLAG_MISSING")
    import types
    if getattr(trainer, "_posttrain_node_fence_installed", False):
        _fail("E_STEP_FENCE_ALREADY_INSTALLED")
    original = getattr(trainer, "train_step", None)
    if not callable(original):
        _fail("E_TRAIN_STEP_MISSING")

    state = {"poisoned": False}

    def fenced(self, data_iterator):
        if state["poisoned"]:
            _fail("E_STEP_FENCE_POISONED")
        try:
            context.assert_current()
            result = original(data_iterator)
            context.assert_current()
            return result
        except BaseException as original_error:
            # A lost/failed fence or failed update makes this instance
            # permanently unusable, even if the ticket later becomes valid.
            state["poisoned"] = True
            try:
                setattr(self, terminal_attribute, True)
            except BaseException as terminal_error:
                if terminal_attribute == "_rl_terminal":
                    raise NodeFenceError("E_RL_TERMINAL_FLAG_SET") from terminal_error
                raise original_error
            raise
    try:
        trainer.train_step = types.MethodType(fenced, trainer)
        trainer._posttrain_node_fence_installed = True
    except BaseException:
        _fail("E_STEP_FENCE_INSTALL")

"""Pure-metadata decisions for reusing pinned post-training assets.

No filesystem, network, payload hashing, deletion, or publication is performed.
Trust in registry signatures and historical receipt digests must be established
by the caller and supplied as separate attestations.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Iterable

MAX_INPUT_BYTES = 2 * 1024 * 1024
MAX_ITEMS = 1024
MAX_TEXT = 512
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

DECISIONS = {
    "REUSE_INHERITED_VERIFIED_IDENTITY",
    "VERIFY_OR_RECOVER_CHANGED_IDENTITY",
    "ACQUIRE_UNSEEN_PIN",
    "REVIEW_CONFLICT",
    "REVIEW_MISSING",
    "UNVERIFIED_OWNER_REGISTRY",
    "UNVERIFIED_HISTORICAL_EVIDENCE",
}


class ReuseContractError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class _DuplicateKey(ValueError):
    pass


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ReuseContractError("METADATA_NONFINITE_CONSTANT")


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ReuseContractError("METADATA_NONFINITE_FLOAT")
    return value


def parse_metadata(raw: bytes) -> Any:
    """Strict parser for caller-supplied small metadata bytes only."""
    if not isinstance(raw, bytes) or len(raw) > MAX_INPUT_BYTES:
        raise ReuseContractError("METADATA_SIZE_INVALID")
    try:
        text = raw.decode("utf-8", errors="strict")
        return json.loads(
            text,
            object_pairs_hook=_pairs,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except _DuplicateKey:
        raise ReuseContractError("METADATA_DUPLICATE_OBJECT_KEY") from None
    except ReuseContractError:
        raise
    except (UnicodeError, json.JSONDecodeError, ValueError):
        raise ReuseContractError("METADATA_JSON_INVALID") from None


def canonical_metadata_sha256(value: Any) -> str:
    try:
        encoded = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8", errors="strict")
    except (TypeError, ValueError, UnicodeError):
        raise ReuseContractError("METADATA_NOT_CANONICAL_JSON") from None
    if len(encoded) > MAX_INPUT_BYTES:
        raise ReuseContractError("METADATA_SIZE_INVALID")
    return hashlib.sha256(encoded).hexdigest()


def _text(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= MAX_TEXT and "\x00" not in value


def _key(record: Any) -> tuple[str, str, str]:
    if not isinstance(record, dict):
        raise ReuseContractError("ASSET_RECORD_NOT_OBJECT")
    repo, revision, filename = record.get("repo"), record.get("revision"), record.get("file")
    if not all(_text(v) for v in (repo, revision, filename)):
        raise ReuseContractError("ASSET_KEY_INVALID")
    if "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise ReuseContractError("ASSET_FILE_NOT_BASENAME")
    return repo, revision, filename


def _strict_fields(record: Any, expected: set[str], code: str) -> None:
    if not isinstance(record, dict) or set(record) != expected:
        raise ReuseContractError(code)


def _pin(record: Any, *, code: str) -> tuple[int, str]:
    if not isinstance(record, dict):
        raise ReuseContractError(code)
    size = record.get("bytes")
    digest = record.get("sha256")
    if type(size) is not int or size <= 0 or not isinstance(digest, str) or SHA256_RE.fullmatch(digest) is None:
        raise ReuseContractError(code)
    return size, digest


def _identity(value: Any) -> tuple[Any, ...] | None:
    fields = {"device", "inode", "size_bytes", "mode", "nlink", "mtime_ns", "ctime_ns", "regular", "symlink"}
    if not isinstance(value, dict) or set(value) != fields:
        return None
    int_fields = fields - {"regular", "symlink"}
    if any(type(value[name]) is not int or value[name] < 0 for name in int_fields):
        return None
    if type(value["regular"]) is not bool or type(value["symlink"]) is not bool:
        return None
    if value["regular"] is not True or value["symlink"] is not False or value["nlink"] != 1:
        return None
    return tuple(value[name] for name in (
        "device", "inode", "size_bytes", "mode", "nlink", "mtime_ns", "ctime_ns", "regular", "symlink"
    ))


def _build_unique_index(items: Iterable[Any], key_fn, duplicate_code: str) -> dict[Any, Any]:
    result = {}
    count = 0
    for item in items:
        count += 1
        if count > MAX_ITEMS:
            raise ReuseContractError("METADATA_ITEM_LIMIT")
        key = key_fn(item)
        if key in result:
            raise ReuseContractError(duplicate_code)
        result[key] = item
    return result


def _collect(items: Iterable[Any], code: str) -> list[Any]:
    result = []
    for item in items:
        if len(result) >= MAX_ITEMS:
            raise ReuseContractError(code)
        result.append(item)
    return result


def _receipt_key(receipt: dict[str, Any]) -> tuple[str, str, str]:
    return _key(receipt.get("source"))


def _registry_key(entry: dict[str, Any]) -> tuple[str, str, str]:
    return _key(entry)


def _observation_key(observation: dict[str, Any]) -> tuple[str, str, str]:
    return _key(observation)


def _trusted_receipt(
    receipt: Any,
    receipt_sha256: str,
    trusted_receipt_bindings: dict[str, str],
    expected_key: tuple[str, str, str],
    request_pin: tuple[int, str],
) -> tuple[bool, tuple[Any, ...] | None]:
    if not isinstance(receipt, dict) or receipt_sha256 not in trusted_receipt_bindings:
        return False, None
    _strict_fields(receipt, {
        "receipt_sha256", "source", "digest_verified", "status",
        "source_identity_before", "source_identity_after",
    }, "HISTORICAL_RECEIPT_SHAPE")
    receipt_body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if canonical_metadata_sha256(receipt_body) != trusted_receipt_bindings[receipt_sha256]:
        return False, None
    try:
        _strict_fields(receipt.get("source"), {"repo", "revision", "file", "bytes", "sha256"}, "HISTORICAL_SOURCE_SHAPE")
        key = _receipt_key(receipt)
        size, digest = _pin(receipt.get("source"), code="HISTORICAL_PIN_INVALID")
    except ReuseContractError:
        return False, None
    if key != expected_key or (size, digest) != request_pin:
        raise ReuseContractError("HISTORICAL_RECEIPT_PIN_CONFLICT")
    if receipt.get("digest_verified") is not True or type(receipt.get("digest_verified")) is not bool:
        return False, None
    if receipt.get("status") not in {"PASS_SOURCE_DIGEST_VERIFIED", "PASS_REVIEW_CANDIDATE_ONLY"}:
        return False, None
    before = _identity(receipt.get("source_identity_before"))
    after = _identity(receipt.get("source_identity_after"))
    if before is None or after is None or before != after:
        return False, None
    if receipt["source_identity_after"].get("size_bytes") != request_pin[0]:
        return False, None
    return True, after


def plan_reuse(
    *,
    requests: Iterable[dict[str, Any]],
    owner_registry: dict[str, Any],
    owner_registry_attestation: dict[str, Any],
    historical_receipts: Iterable[dict[str, Any]],
    trusted_receipt_bindings: Iterable[dict[str, str]],
    current_stat_observations: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return one typed, non-executing decision per unique asset key.

    The caller must independently validate registry/signature and receipt SHA
    attestations. This function never treats file paths from these inputs as an
    instruction to access or modify files.
    """
    _strict_fields(owner_registry, {"registry_sha256", "assets"}, "OWNER_REGISTRY_SHAPE")
    _strict_fields(owner_registry_attestation, {"signature_verified", "registry_sha256", "canonical_body_sha256"}, "REGISTRY_ATTESTATION_SHAPE")
    if type(owner_registry_attestation["signature_verified"]) is not bool:
        raise ReuseContractError("REGISTRY_TRUST_FLAG_NOT_BOOLEAN")
    registry_sha = owner_registry.get("registry_sha256")
    if not isinstance(registry_sha, str) or SHA256_RE.fullmatch(registry_sha) is None:
        raise ReuseContractError("OWNER_REGISTRY_SHA_INVALID")
    registry_body = {key: value for key, value in owner_registry.items() if key != "registry_sha256"}
    registry_body_sha = canonical_metadata_sha256(registry_body)
    if owner_registry_attestation.get("registry_sha256") != registry_sha or owner_registry_attestation.get("canonical_body_sha256") != registry_body_sha:
        raise ReuseContractError("OWNER_REGISTRY_CONTENT_BINDING_MISMATCH")
    registry_entries = owner_registry.get("assets")
    if not isinstance(registry_entries, list) or len(registry_entries) > MAX_ITEMS:
        raise ReuseContractError("OWNER_REGISTRY_ASSETS_INVALID")
    registry_index = _build_unique_index(registry_entries, _registry_key, "OWNER_REGISTRY_DUPLICATE_KEY")
    for entry in registry_entries:
        _strict_fields(entry, {"repo", "revision", "file", "bytes", "sha256"}, "OWNER_REGISTRY_ENTRY_SHAPE")
        _pin(entry, code="OWNER_REGISTRY_PIN_INVALID")

    request_items = _collect(requests, "REQUEST_COUNT_INVALID")
    if not request_items:
        raise ReuseContractError("REQUEST_COUNT_INVALID")
    request_groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    for request in request_items:
        _strict_fields(request, {"repo", "revision", "file", "bytes", "sha256", "source_id"}, "REQUEST_SHAPE")
        key = _key(request)
        pin = _pin(request, code="REQUEST_PIN_INVALID")
        source_id = request.get("source_id")
        if not _text(source_id):
            raise ReuseContractError("REQUEST_SOURCE_ID_INVALID")
        existing = request_groups.get(key)
        if existing is None:
            request_groups[key] = {"pin": pin, "source_ids": {source_id}}
        elif existing["pin"] != pin:
            existing["conflict"] = True
            existing["source_ids"].add(source_id)
        else:
            existing["source_ids"].add(source_id)

    receipt_bindings = _collect(trusted_receipt_bindings, "TRUSTED_RECEIPT_BINDING_COUNT_INVALID")
    trusted_receipt_map: dict[str, str] = {}
    for binding in receipt_bindings:
        _strict_fields(binding, {"receipt_sha256", "canonical_body_sha256"}, "TRUSTED_RECEIPT_BINDING_SHAPE")
        receipt_sha, body_sha = binding["receipt_sha256"], binding["canonical_body_sha256"]
        if not isinstance(receipt_sha, str) or SHA256_RE.fullmatch(receipt_sha) is None or not isinstance(body_sha, str) or SHA256_RE.fullmatch(body_sha) is None:
            raise ReuseContractError("TRUSTED_RECEIPT_BINDING_HASH_INVALID")
        if receipt_sha in trusted_receipt_map:
            raise ReuseContractError("TRUSTED_RECEIPT_BINDING_DUPLICATE")
        trusted_receipt_map[receipt_sha] = body_sha

    receipt_items = _collect(historical_receipts, "HISTORICAL_RECEIPT_COUNT_INVALID")
    receipt_groups: dict[tuple[str, str, str], list[tuple[dict[str, Any], str]]] = {}
    seen_receipt_shas: set[str] = set()
    for receipt in receipt_items:
        _strict_fields(receipt, {
            "receipt_sha256", "source", "digest_verified", "status",
            "source_identity_before", "source_identity_after",
        }, "HISTORICAL_RECEIPT_SHAPE")
        key = _receipt_key(receipt)
        receipt_sha = receipt.get("receipt_sha256")
        if not isinstance(receipt_sha, str) or SHA256_RE.fullmatch(receipt_sha) is None:
            raise ReuseContractError("HISTORICAL_RECEIPT_HASH_INVALID")
        if receipt_sha in seen_receipt_shas:
            raise ReuseContractError("HISTORICAL_RECEIPT_DUPLICATE_SHA")
        seen_receipt_shas.add(receipt_sha)
        receipt_groups.setdefault(key, []).append((receipt, receipt_sha))

    observation_items = _collect(current_stat_observations, "CURRENT_STAT_COUNT_INVALID")
    _strict_fields_for_observations = {"repo", "revision", "file", "identity_before", "identity_after"}
    for observation in observation_items:
        _strict_fields(observation, _strict_fields_for_observations, "CURRENT_STAT_SHAPE")
    observations = _build_unique_index(observation_items, _observation_key, "CURRENT_STAT_DUPLICATE_KEY")
    canonical_metadata_sha256({
        "owner_registry": owner_registry,
        "owner_registry_attestation": owner_registry_attestation,
        "requests": request_items,
        "historical_receipts": receipt_items,
        "trusted_receipt_bindings": receipt_bindings,
        "current_stat_observations": observation_items,
    })

    decisions: list[dict[str, Any]] = []
    for key in sorted(request_groups):
        request_group = request_groups[key]
        request_pin = request_group["pin"]
        aliases = sorted(request_group["source_ids"])
        base = {
            "repo": key[0], "revision": key[1], "file": key[2],
            "source_ids": aliases,
            "expected_bytes": request_pin[0] if not request_group.get("conflict") else None,
            "expected_sha256": request_pin[1] if not request_group.get("conflict") else None,
            "payload_read_performed": False,
            "network_performed": False,
            "delete_or_write_performed": False,
            "training_release": "NOT_ISSUED",
        }
        if request_group.get("conflict"):
            decisions.append({**base, "decision": "REVIEW_CONFLICT", "reason": "same repo/revision/file key has conflicting requested digest or byte count"})
            continue

        registry_entry = registry_index.get(key)
        if owner_registry_attestation["signature_verified"] is not True:
            decisions.append({**base, "decision": "UNVERIFIED_OWNER_REGISTRY", "reason": "caller did not attest the owner registry signature"})
            continue
        if registry_entry is not None:
            registry_pin = _pin(registry_entry, code="OWNER_REGISTRY_PIN_INVALID")
            if registry_pin != request_pin:
                decisions.append({**base, "decision": "REVIEW_CONFLICT", "reason": "request pin conflicts with signed owner registry"})
                continue
        elif not receipt_groups.get(key):
            decisions.append({**base, "decision": "ACQUIRE_UNSEEN_PIN", "reason": "trusted owner registry contains no pin for this key"})
            continue

        receipts_for_key = receipt_groups.get(key, [])
        valid_receipts: list[tuple[dict[str, Any], str, tuple[Any, ...]]] = []
        unverified_receipt_seen = False
        historical_pin_conflict = False
        for receipt, receipt_sha in receipts_for_key:
            try:
                trusted, identity = _trusted_receipt(receipt, receipt_sha, trusted_receipt_map, key, request_pin)
            except ReuseContractError as exc:
                if exc.code == "HISTORICAL_RECEIPT_PIN_CONFLICT":
                    historical_pin_conflict = True
                    continue
                raise
            if trusted and identity is not None:
                valid_receipts.append((receipt, receipt_sha, identity))
            else:
                unverified_receipt_seen = True
        if historical_pin_conflict:
            decisions.append({**base, "decision": "REVIEW_CONFLICT", "reason": "trusted historical receipt pin conflicts with the requested key"})
            continue
        observation = observations.get(key)
        if not valid_receipts:
            if unverified_receipt_seen:
                decisions.append({**base, "decision": "UNVERIFIED_HISTORICAL_EVIDENCE", "reason": "historical receipt was not trusted or did not prove a stable digest identity"})
            elif observation is None:
                decisions.append({**base, "decision": "REVIEW_MISSING", "reason": "no trusted digest receipt or current stat observation is available"})
            else:
                decisions.append({**base, "decision": "VERIFY_OR_RECOVER_CHANGED_IDENTITY", "reason": "no trusted stable historical digest receipt is available"})
            continue

        if observation is None:
            decisions.append({**base, "decision": "REVIEW_MISSING", "reason": "current stat observation is missing"})
            continue
        before = _identity(observation.get("identity_before"))
        after = _identity(observation.get("identity_after"))
        if before is None or after is None:
            decisions.append({**base, "decision": "REVIEW_MISSING", "reason": "current stat observation has invalid identity fields"})
            continue
        if before != after or after[2] != request_pin[0]:
            decisions.append({**base, "decision": "VERIFY_OR_RECOVER_CHANGED_IDENTITY", "reason": "current file identity is unstable or size differs; metadata does not verify current bytes"})
            continue
        matched_history = any(identity == after for _receipt, _sha, identity in valid_receipts)
        if matched_history:
            decisions.append({**base, "decision": "REUSE_INHERITED_VERIFIED_IDENTITY", "reason": "trusted digest receipt and current stable stat identity match", "matched_receipt_sha256s": sorted(sha for _r, sha, identity in valid_receipts if identity == after)})
        else:
            decisions.append({**base, "decision": "VERIFY_OR_RECOVER_CHANGED_IDENTITY", "reason": "current stat differs from every trusted historical identity; current payload SHA is not established"})

    return decisions

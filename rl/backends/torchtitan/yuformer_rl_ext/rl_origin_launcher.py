"""Trusted run-origin records and launch-folder ownership for the RL recipe.

This module does not authenticate a source by itself. Weight-only starts require
an approved, source-pinned verifier callback which checks the complete parent
checkpoint and supplies the expected loaded model digest for each DP rank.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import fcntl
import hashlib
import hmac
import importlib
import inspect
import json
import os
from pathlib import Path
import secrets
import stat
import sys
import time
from typing import Any, Protocol

ORIGIN_SCHEMA = "yuformer-rl-origin-manifest-v1"
PARENT_PROOF_SCHEMA = "yuformer-verified-parent-weight-proof-v1"
_MAX_ORIGIN_BYTES = 65_536
_MAX_SOURCE_BYTES = 16 << 20
_PUBLICATION_MODULE_SHA256 = "78fd3417797078b17127b0164bf6f97ec601a2a989b12843831e76ee303c0052"
_ORIGIN_KEY = secrets.token_bytes(32)
# Only Root-qualified, source-pinned reader closures are registered here.
# Native SFT integrity qualification does not release a model or dataset.
# Caller-created approval records never add entries to this trust root.
APPROVED_PARENT_VERIFIER_RELEASES: tuple[tuple[str, str, str, str], ...] = (
    ('yuformer_rl_ext.native_sft_checkpoint_reader:verify_native_sft_parent', 'fe61a675a3bd648626f374626bf9b7d4a0dbf4e0607a1140763d7da099b4dfdb', '90c7b07dab15c0f3823b7a5091da22183540f8ddf188c838e4ee60e721ee1d67', '8ea9b3842b33bf353f4af7b3818bc929b14264961f2579474035862484176dd9'),
)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_file(path: str | Path) -> str:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_SOURCE_BYTES:
            raise ValueError("origin input must be a bounded regular file")
        digest = hashlib.sha256()
        total = 0
        while True:
            block = os.read(fd, min(1 << 20, _MAX_SOURCE_BYTES + 1 - total))
            if not block:
                break
            total += len(block)
            if total > _MAX_SOURCE_BYTES:
                raise ValueError("origin input grew beyond its byte bound")
            digest.update(block)
        after = os.fstat(fd)
        before_id = (before.st_dev, before.st_ino, before.st_size,
                     before.st_mtime_ns, before.st_ctime_ns)
        after_id = (after.st_dev, after.st_ino, after.st_size,
                    after.st_mtime_ns, after.st_ctime_ns)
        if total != before.st_size or before_id != after_id:
            raise ValueError("origin input changed while hashing")
        return digest.hexdigest()
    finally:
        os.close(fd)


def _selector_identity(selector: str) -> tuple[Any, str]:
    if type(selector) is not str or ":" not in selector or len(selector.encode()) > 256:
        raise ValueError("verifier selector must be bounded module:attribute text")
    module_name, attribute = selector.split(":", 1)
    if not module_name or not attribute:
        raise ValueError("verifier selector is malformed")
    module = importlib.import_module(module_name)
    callback = getattr(module, attribute)
    module_path = getattr(module, "__file__", None)
    source_path = inspect.getsourcefile(callback)
    if not callable(callback) or not isinstance(module_path, str) or not source_path:
        raise ValueError("parent verifier has no stable inspectable source")
    identity = _sha(_canonical({
        "selector": selector,
        "qualname": getattr(callback, "__qualname__", type(callback).__qualname__),
        "module_source_sha256": _sha_file(module_path),
        "callable_source_sha256": _sha_file(source_path),
    }))
    return callback, identity


def _selector_closure_identity(selector: str, dependencies: tuple[str, ...]) -> tuple[Any, str]:
    if (type(dependencies) is not tuple or len(dependencies) > 16
            or any(type(value) is not str for value in dependencies)
            or len(set(dependencies)) != len(dependencies)):
        raise ValueError("verifier dependency closure must be a bounded unique selector tuple")
    callback, selected = _selector_identity(selector)
    deps = []
    for dependency in sorted(dependencies):
        _obj, identity = _selector_identity(dependency)
        deps.append({"selector": dependency, "identity_sha256": identity})
    return callback, _sha(_canonical({"schema": "rl-parent-verifier-closure-v1",
        "selector": selector, "selected_identity_sha256": selected,
        "dependencies": deps}))


@dataclass(frozen=True, slots=True)
class ParentVerifierApproval:
    """Release-gate pin for a parent-checkpoint verifier implementation."""
    schema: str
    status: str
    selector: str
    verifier_identity_sha256: str
    reader_contract_sha256: str
    approval_receipt_sha256: str
    dependency_selectors_json: str

    def validate(self) -> None:
        if (self.schema != "yuformer-parent-weight-verifier-approval-v1"
                or self.status != "PASS_RL_PARENT_WEIGHT_VERIFIER"):
            raise ValueError("weight-only start lacks an admitted parent verifier release receipt")
        for name in ("verifier_identity_sha256", "reader_contract_sha256",
                     "approval_receipt_sha256"):
            value = getattr(self, name)
            if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"{name} must be a lowercase SHA256")
        pin = (self.selector, self.verifier_identity_sha256,
               self.reader_contract_sha256, self.approval_receipt_sha256)
        if pin not in APPROVED_PARENT_VERIFIER_RELEASES:
            raise ValueError("parent verifier release is not pinned by this candidate")
        try:
            dependencies = json.loads(self.dependency_selectors_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("parent verifier dependencies must be canonical JSON") from exc
        if (type(dependencies) is not list or len(dependencies) > 16
                or any(type(item) is not str for item in dependencies)
                or len(set(dependencies)) != len(dependencies)
                or _canonical(dependencies).decode() != self.dependency_selectors_json):
            raise ValueError("parent verifier dependency selectors are invalid")


@dataclass(frozen=True, slots=True)
class ParentWeightProof:
    """Exact proof returned by the approved parent reader.

    Native SFT proofs bind the enrolled descriptor, .metadata marker, source
    model configuration and cold-read weights; SFT has no RL journal. Native
    RL parent readers must additionally bind their durable journal head. Each
    expected rank digest names the same verified generation. The launcher checks
    the proof schema, source path, model config and digest map.
    """
    schema: str
    checkpoint_path: str
    parent_run_identity_sha256: str
    generation_id: str
    parent_step: int
    manifest_sha256: str
    marker_sha256: str
    model_config_sha256: str
    reader_contract_sha256: str
    expected_actor_weight_sha256_by_rank: dict[str, str]

    def validate(self, *, expected_path: Path, expected_model_config_sha256: str,
                 world_size: int, expected_reader_contract_sha256: str) -> None:
        if self.schema != PARENT_PROOF_SCHEMA:
            raise ValueError("parent verifier returned an unsupported proof schema")
        path = Path(self.checkpoint_path)
        if (not path.is_absolute() or os.path.normpath(str(path)) != str(path)
                or path != expected_path):
            raise ValueError("parent verifier proof path differs from the configured initial checkpoint")
        if type(self.parent_step) is not int or self.parent_step < 0:
            raise ValueError("parent proof step must be a nonnegative integer")
        if type(self.generation_id) is not str or not self.generation_id or len(self.generation_id) > 128:
            raise ValueError("parent proof generation id is invalid")
        for name in ("parent_run_identity_sha256", "manifest_sha256", "marker_sha256",
                     "model_config_sha256", "reader_contract_sha256"):
            value = getattr(self, name)
            if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"parent proof {name} must be a lowercase SHA256")
        if self.model_config_sha256 != expected_model_config_sha256:
            raise ValueError("parent checkpoint model config differs from the requested model")
        if self.reader_contract_sha256 != expected_reader_contract_sha256:
            raise ValueError("parent verifier used a different checkpoint reader contract")
        expected_ranks = {str(rank) for rank in range(world_size)}
        if (type(self.expected_actor_weight_sha256_by_rank) is not dict
                or set(self.expected_actor_weight_sha256_by_rank) != expected_ranks
                or any(type(value) is not str or len(value) != 64
                    or any(c not in "0123456789abcdef" for c in value)
                    for value in self.expected_actor_weight_sha256_by_rank.values())):
            raise ValueError("parent verifier must provide one rank-local loaded-weight SHA per DP rank")


class ParentWeightVerifier(Protocol):
    def __call__(self, *, checkpoint_path: Path, model_config_sha256: str,
                 world_size: int, reader_contract_sha256: str) -> ParentWeightProof: ...


@dataclass(frozen=True, slots=True)
class OriginManifest:
    schema: str
    origin_kind: str
    initial_state_identity_sha256: str
    evidence_manifest_sha256: str
    verification_contract_sha256: str
    source_attestation_sha256: str
    model_config_sha256: str
    training_seed: int | None
    parent_proof: dict[str, Any] | None
    parent_verifier_selector: str | None
    parent_verifier_identity_sha256: str | None
    parent_approval_receipt_sha256: str | None
    parent_verifier_dependencies_json: str | None
    config_factory_selector: str | None
    config_factory_identity_sha256: str | None

    def body(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        self.validate()
        return _sha(_canonical(self.body()))

    def validate(self) -> None:
        if self.schema != ORIGIN_SCHEMA:
            raise ValueError("unsupported RL origin manifest schema")
        if self.origin_kind not in {"fresh_initialization", "weight_only_new_run"}:
            raise ValueError("origin manifest must describe fresh or weight-only initialization")
        for name in ("initial_state_identity_sha256", "evidence_manifest_sha256",
                     "verification_contract_sha256", "source_attestation_sha256",
                     "model_config_sha256"):
            value = getattr(self, name)
            if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"origin {name} must be a lowercase SHA256")
        if self.origin_kind == "fresh_initialization":
            if (type(self.training_seed) is not int or self.training_seed < 0
                    or self.parent_proof is not None or self.parent_verifier_selector is not None
                    or self.parent_verifier_identity_sha256 is not None
                    or self.parent_approval_receipt_sha256 is not None
                    or self.parent_verifier_dependencies_json is not None):
                raise ValueError("fresh origin requires an explicit seed and no parent proof")
        else:
            if (self.training_seed is not None or not isinstance(self.parent_proof, dict)
                    or not self.parent_verifier_selector
                    or not isinstance(self.parent_verifier_identity_sha256, str)
                    or len(self.parent_verifier_identity_sha256) != 64
                    or not isinstance(self.parent_approval_receipt_sha256, str)
                    or len(self.parent_approval_receipt_sha256) != 64
                    or any(c not in "0123456789abcdef" for c in self.parent_verifier_identity_sha256)
                    or any(c not in "0123456789abcdef" for c in self.parent_approval_receipt_sha256)):
                raise ValueError("weight-only origin requires a verified parent proof and verifier identity")
            try:
                verifier_dependencies = json.loads(self.parent_verifier_dependencies_json)
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError("weight-only origin verifier dependencies are invalid") from exc
            if (type(verifier_dependencies) is not list or len(verifier_dependencies) > 16
                    or any(type(item) is not str for item in verifier_dependencies)
                    or len(set(verifier_dependencies)) != len(verifier_dependencies)
                    or _canonical(verifier_dependencies).decode() != self.parent_verifier_dependencies_json):
                raise ValueError("weight-only origin verifier dependencies are noncanonical")
        if ((self.config_factory_selector is None) != (self.config_factory_identity_sha256 is None)
                or (self.config_factory_selector is not None
                    and (type(self.config_factory_selector) is not str
                         or not self.config_factory_selector or len(self.config_factory_selector.encode()) > 256))
                or (self.config_factory_identity_sha256 is not None
                    and (type(self.config_factory_identity_sha256) is not str
                         or len(self.config_factory_identity_sha256) != 64
                         or any(c not in "0123456789abcdef" for c in self.config_factory_identity_sha256)))):
            raise ValueError("origin config-factory binding is malformed")

    def serialized(self) -> bytes:
        self.validate()
        body = self.body()
        return _canonical({"body": body, "manifest_sha256": _sha(_canonical(body))})

    def to_attestation(self):
        # Import only at the recipe boundary; source-only / stdlib preflight
        # can parse and validate origin files without TorchTitan imports.
        from yuformer_rl_ext.rl_dcp_recipe import RunOriginAttestation
        return RunOriginAttestation(
            schema="yuformer-rl-run-origin-v1",
            origin_kind=self.origin_kind,
            initial_state_identity_sha256=self.initial_state_identity_sha256,
            evidence_manifest_sha256=self.evidence_manifest_sha256,
            verification_contract_sha256=self.verification_contract_sha256,
        )

    @classmethod
    def parse(cls, raw: bytes) -> "OriginManifest":
        if not raw or len(raw) > _MAX_ORIGIN_BYTES:
            raise ValueError("RL origin manifest is empty or exceeds its byte bound")
        try:
            envelope = json.loads(raw)
            body = envelope["body"]
            digest = envelope["manifest_sha256"]
            record = cls(**body)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("RL origin manifest envelope is invalid") from exc
        record.validate()
        if _canonical(envelope) != raw or digest != _sha(_canonical(record.body())):
            raise ValueError("RL origin manifest is noncanonical or digest-mismatched")
        return record


@dataclass(frozen=True, slots=True)
class VerifiedRunOrigin:
    manifest: OriginManifest
    _seal: str

    def verify(self) -> None:
        raw = self.manifest.serialized()
        expected = hmac.new(_ORIGIN_KEY, raw, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(self._seal, expected):
            raise ValueError("run origin was not resolved by this process's producer")

    def attestation(self):
        self.verify()
        return self.manifest.to_attestation()

    @property
    def expected_parent_weights(self) -> dict[str, str]:
        self.verify()
        if self.manifest.parent_proof is None:
            return {}
        values = self.manifest.parent_proof.get("expected_actor_weight_sha256_by_rank")
        if not isinstance(values, dict):
            raise ValueError("origin parent proof lost its rank weight map")
        return dict(values)


def _issue(record: OriginManifest) -> VerifiedRunOrigin:
    raw = record.serialized()
    return VerifiedRunOrigin(record, hmac.new(_ORIGIN_KEY, raw, hashlib.sha256).hexdigest())


def make_fresh_origin(*, model_config_path: str | Path, source_attestation_sha256: str,
                      training_seed: int, initial_load_path: str | None,
                      model_only: bool, hf_load: bool) -> VerifiedRunOrigin:
    if initial_load_path is not None or model_only or hf_load:
        raise ValueError("fresh initialization cannot declare an external model/checkpoint load")
    if type(training_seed) is not int or training_seed < 0:
        raise ValueError("fresh RL origin requires an explicit nonnegative TorchTitan training seed")
    model_sha = _sha_file(model_config_path)
    for label, value in (("source attestation", source_attestation_sha256),):
        if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{label} identity must be a lowercase SHA256")
    initializer_contract_sha256 = _sha(_canonical({
        "schema": "yuformer-rl-default-initializer-contract-v1",
        "source_attestation_sha256": source_attestation_sha256,
        "model_config_sha256": model_sha,
        "policy": "TorchTitan fresh initialization from the attested RLTitanActor; no external checkpoint",
    }))
    initial = _sha(_canonical({"schema": "rl-fresh-init-state-v1", "seed": training_seed,
        "model_config_sha256": model_sha, "source_attestation_sha256": source_attestation_sha256,
        "initializer_contract_sha256": initializer_contract_sha256}))
    evidence = _sha(_canonical({"schema": "rl-fresh-origin-evidence-v1", "seed": training_seed,
        "model_config_sha256": model_sha, "source_attestation_sha256": source_attestation_sha256,
        "initializer_contract_sha256": initializer_contract_sha256}))
    record = OriginManifest(
        schema=ORIGIN_SCHEMA, origin_kind="fresh_initialization",
        initial_state_identity_sha256=initial, evidence_manifest_sha256=evidence,
        verification_contract_sha256=initializer_contract_sha256,
        source_attestation_sha256=source_attestation_sha256, model_config_sha256=model_sha,
        training_seed=training_seed, parent_proof=None,
        parent_verifier_selector=None, parent_verifier_identity_sha256=None,
        parent_approval_receipt_sha256=None,
        parent_verifier_dependencies_json=None,
        config_factory_selector=None, config_factory_identity_sha256=None,
    )
    return _issue(record)


def make_weight_only_origin(*, checkpoint_path: str | Path, model_config_path: str | Path,
        source_attestation_sha256: str, world_size: int, verifier_selector: str,
        approval: ParentVerifierApproval, initial_load_path: str | None,
        initial_load_model_only: bool, initial_load_in_hf: bool,
        initial_load_in_hf_quantized: bool) -> VerifiedRunOrigin:
    path = Path(checkpoint_path)
    if not path.is_absolute() or os.path.normpath(str(path)) != str(path) or path.is_symlink():
        raise ValueError("parent checkpoint path must be absolute, normalized, and not a symlink")
    if (initial_load_path is None or Path(initial_load_path) != path or not initial_load_model_only
            or initial_load_in_hf or initial_load_in_hf_quantized):
        raise ValueError("verified weight-only origin must match the actual native model-only load path")
    if type(world_size) is not int or world_size < 1 or world_size > 1024:
        raise ValueError("parent verifier world size is invalid")
    model_sha = _sha_file(model_config_path)
    for label, value in (("source attestation", source_attestation_sha256),):
        if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{label} identity must be a lowercase SHA256")
    approval.validate()
    if approval.selector != verifier_selector:
        raise ValueError("parent verifier selector differs from the approved reader")
    dependencies = tuple(json.loads(approval.dependency_selectors_json))
    verifier, verifier_identity = _selector_closure_identity(verifier_selector, dependencies)
    if verifier_identity != approval.verifier_identity_sha256:
        raise ValueError("parent verifier source changed since its release approval")
    proof = verifier(checkpoint_path=path, model_config_sha256=model_sha,
        world_size=world_size, reader_contract_sha256=approval.reader_contract_sha256)
    if type(proof) is not ParentWeightProof:
        raise TypeError("approved parent verifier must return ParentWeightProof")
    proof.validate(expected_path=path, expected_model_config_sha256=model_sha,
        world_size=world_size, expected_reader_contract_sha256=approval.reader_contract_sha256)
    proof_payload = asdict(proof)
    initial = _sha(_canonical({"schema": "rl-parent-initial-state-v1",
        "parent_run_identity_sha256": proof.parent_run_identity_sha256,
        "generation_id": proof.generation_id, "parent_step": proof.parent_step,
        "manifest_sha256": proof.manifest_sha256, "marker_sha256": proof.marker_sha256,
        "model_config_sha256": model_sha,
        "expected_actor_weight_sha256_by_rank": proof.expected_actor_weight_sha256_by_rank}))
    verification = _sha(_canonical({"schema": "rl-parent-verifier-contract-v1",
        "selector": verifier_selector, "verifier_identity_sha256": verifier_identity,
        "reader_contract_sha256": approval.reader_contract_sha256,
        "approval_receipt_sha256": approval.approval_receipt_sha256,
        "proof_schema": PARENT_PROOF_SCHEMA}))
    evidence = _sha(_canonical({"schema": "rl-parent-origin-evidence-v1",
        "proof": proof_payload, "verifier_selector": verifier_selector,
        "verifier_identity_sha256": verifier_identity,
        "approval_receipt_sha256": approval.approval_receipt_sha256,
        "source_attestation_sha256": source_attestation_sha256}))
    record = OriginManifest(
        schema=ORIGIN_SCHEMA, origin_kind="weight_only_new_run",
        initial_state_identity_sha256=initial, evidence_manifest_sha256=evidence,
        verification_contract_sha256=verification,
        source_attestation_sha256=source_attestation_sha256, model_config_sha256=model_sha,
        training_seed=None, parent_proof=proof_payload,
        parent_verifier_selector=verifier_selector,
        parent_verifier_identity_sha256=verifier_identity,
        parent_approval_receipt_sha256=approval.approval_receipt_sha256,
        parent_verifier_dependencies_json=approval.dependency_selectors_json,
        config_factory_selector=None, config_factory_identity_sha256=None,
    )
    return _issue(record)


def revalidate_new_run_origin_for_recipe(record: OriginManifest, *,
        model_config_path: str | Path, source_attestation_sha256: str,
        training_seed: int | None, config_factory_selector: str,
        config_factory_identity_sha256: str) -> VerifiedRunOrigin:
    """Recompute new-run origin from the config actually built by the worker."""
    record.validate()
    if not record.config_factory_identity_sha256:
        raise ValueError("new-run origin is not bound to a config factory")
    if (record.config_factory_selector != config_factory_selector
            or record.config_factory_identity_sha256 != config_factory_identity_sha256):
        raise ValueError("origin config-factory selector/source differs from the worker")
    if record.source_attestation_sha256 != source_attestation_sha256:
        raise ValueError("origin source-attestation digest differs from the built config")
    if record.model_config_sha256 != _sha_file(model_config_path):
        raise ValueError("origin model-config bytes differ from the built config")
    if record.origin_kind == "fresh_initialization":
        expected = make_fresh_origin(
            model_config_path=model_config_path,
            source_attestation_sha256=source_attestation_sha256,
            training_seed=training_seed,
            initial_load_path=None, model_only=False, hf_load=False)
        expected = bind_origin_to_config_factory(expected,
            selector=config_factory_selector,
            identity_sha256=config_factory_identity_sha256)
        if expected.manifest.sha256 != record.sha256:
            raise ValueError("fresh origin manifest does not match the actual model/source/seed config")
        return expected
    proof = record.parent_proof
    if not isinstance(proof, dict):
        raise ValueError("weight-only run origin lost its parent proof")
    selector = record.parent_verifier_selector
    dependencies = tuple(json.loads(record.parent_verifier_dependencies_json))
    callback, actual_identity = _selector_closure_identity(selector, dependencies)
    pin = (selector, actual_identity, proof.get("reader_contract_sha256"),
           record.parent_approval_receipt_sha256)
    if (actual_identity != record.parent_verifier_identity_sha256
            or pin not in APPROVED_PARENT_VERIFIER_RELEASES):
        raise ValueError("weight-only origin verifier is not in the worker release pin set")
    reproduced = callback(
        checkpoint_path=Path(proof["checkpoint_path"]),
        model_config_sha256=record.model_config_sha256,
        world_size=len(proof["expected_actor_weight_sha256_by_rank"]),
        reader_contract_sha256=proof["reader_contract_sha256"])
    if type(reproduced) is not ParentWeightProof or _canonical(asdict(reproduced)) != _canonical(proof):
        raise ValueError("worker verifier did not reproduce the exact approved parent proof")
    reproduced.validate(expected_path=Path(proof["checkpoint_path"]),
        expected_model_config_sha256=record.model_config_sha256,
        world_size=len(proof["expected_actor_weight_sha256_by_rank"]),
        expected_reader_contract_sha256=proof["reader_contract_sha256"])
    return _issue(record)


def validate_origin_for_recipe(record: OriginManifest, *, run_intent: str,
        model_config_path: str | Path, source_attestation_sha256: str,
        training_seed: int | None, config_factory_selector: str,
        config_factory_identity_sha256: str) -> VerifiedRunOrigin:
    """Validate an origin against the typed recipe without re-verifying old parents.

    New runs must reproduce their origin from current inputs. A same-run resume
    binds to the already persisted origin and is authenticated by the selected
    complete DCP generation/journal during manager.load(); it must not need the
    original parent checkpoint or its verifier to remain available.
    """
    if run_intent == "new_run":
        return revalidate_new_run_origin_for_recipe(record,
            model_config_path=model_config_path,
            source_attestation_sha256=source_attestation_sha256,
            training_seed=training_seed,
            config_factory_selector=config_factory_selector,
            config_factory_identity_sha256=config_factory_identity_sha256)
    if run_intent != "same_run_resume":
        raise ValueError("recipe origin validation requires explicit new_run or same_run_resume")
    record.validate()
    if (record.config_factory_selector != config_factory_selector
            or record.config_factory_identity_sha256 != config_factory_identity_sha256):
        raise ValueError("persisted origin config-factory binding differs from the resume recipe")
    if record.source_attestation_sha256 != source_attestation_sha256:
        raise ValueError("persisted origin source attestation differs from the resume recipe")
    if record.model_config_sha256 != _sha_file(model_config_path):
        raise ValueError("persisted origin model config differs from the resume recipe")
    # Do not call the original parent verifier here: the parent is provenance
    # for the run's step-zero origin, not a dependency of later full-state DCP.
    return _issue(record)


def bind_origin_to_config_factory(origin: VerifiedRunOrigin, *, selector: str,
                                  identity_sha256: str) -> VerifiedRunOrigin:
    """Bind the canonical run origin to its actual source-pinned config factory."""
    from dataclasses import replace
    origin.verify()
    if type(selector) is not str or not selector or len(selector.encode()) > 256:
        raise ValueError("config factory selector is invalid")
    if type(identity_sha256) is not str or len(identity_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in identity_sha256):
        raise ValueError("config factory identity must be lowercase SHA256")
    record = replace(origin.manifest, config_factory_selector=selector,
        config_factory_identity_sha256=identity_sha256)
    prior = record.evidence_manifest_sha256
    rebound_evidence = _sha(_canonical({
        "schema": "yuformer-rl-origin-factory-binding-v1",
        "prior_evidence_manifest_sha256": prior,
        "config_factory_selector": selector,
        "config_factory_identity_sha256": identity_sha256,
    }))
    record = replace(record, evidence_manifest_sha256=rebound_evidence)
    return _issue(record)


def write_origin_once(run_root: str | Path, origin: VerifiedRunOrigin) -> str:
    origin.verify()
    if not origin.manifest.config_factory_identity_sha256:
        raise ValueError("persisted run origin must bind the source-pinned config factory")
    root = Path(run_root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("origin root must be an existing real run directory")
    target = root / "rl-origin-manifest.json"
    partial = root / f".rl-origin-manifest.{os.getpid()}.{secrets.token_hex(8)}.partial"
    raw = origin.manifest.serialized()
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        publisher = importlib.import_module("yuformer_sft.publication")
        publisher_path = getattr(publisher, "__file__", None)
        if (not isinstance(publisher_path, str)
                or _sha_file(publisher_path) != _PUBLICATION_MODULE_SHA256):
            raise ValueError("RL origin publication helper source is not the pinned implementation")
        method = publisher.publish_partial_once(partial, target)
        if method not in {"hardlink", "replace_fallback"}:
            raise ValueError("RL origin publication helper returned an unsupported method")
        directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            partial.unlink()
        except FileNotFoundError:
            pass
        raise
    finally:
        os.close(fd)
    return origin.manifest.sha256


def load_same_run_origin(run_root: str | Path, *, source_attestation_sha256: str,
                         model_config_path: str | Path) -> VerifiedRunOrigin:
    root = Path(run_root)
    target = root / "rl-origin-manifest.json"
    if root.is_symlink() or not root.is_dir() or target.is_symlink() or not target.is_file():
        raise ValueError("same-run resume requires an existing canonical origin manifest")
    fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_ORIGIN_BYTES:
            raise ValueError("same-run origin manifest is not a bounded regular file")
        raw = bytearray()
        while len(raw) <= _MAX_ORIGIN_BYTES:
            block = os.read(fd, min(8192, _MAX_ORIGIN_BYTES + 1 - len(raw)))
            if not block:
                break
            raw.extend(block)
        after = os.fstat(fd)
        before_id = (before.st_dev, before.st_ino, before.st_size,
                     before.st_mtime_ns, before.st_ctime_ns)
        after_id = (after.st_dev, after.st_ino, after.st_size,
                    after.st_mtime_ns, after.st_ctime_ns)
        if before_id != after_id or len(raw) != before.st_size or len(raw) > _MAX_ORIGIN_BYTES:
            raise ValueError("same-run origin manifest changed while reading")
    finally:
        os.close(fd)
    record = OriginManifest.parse(bytes(raw))
    if not record.config_factory_identity_sha256:
        raise ValueError("same-run origin lacks its config-factory source binding")
    if (record.source_attestation_sha256 != source_attestation_sha256
            or record.model_config_sha256 != _sha_file(model_config_path)):
        raise ValueError("same-run source/model identity differs from the stored run origin")
    return _issue(record)


class OutputReservation:
    """Persistent per-run flock plus atomic new-run directory reservation."""
    def __init__(self, run_root: str | Path, *, mode: str):
        self.path = Path(run_root)
        self.mode = mode
        self._fd: int | None = None

    def __enter__(self):
        if self.mode not in {"new_run", "same_run_resume"}:
            raise ValueError("unsupported RL output reservation mode")
        if not self.path.is_absolute() or os.path.normpath(str(self.path)) != str(self.path):
            raise ValueError("RL run root must be an absolute normalized path")
        parent = self.path.parent
        if (parent.is_symlink() or not parent.is_dir()
                or parent.resolve(strict=True) != parent):
            raise ValueError("RL run-root parent path must be canonical with no symlink ancestors")
        if self.path.is_symlink():
            raise ValueError("RL run root cannot be a symlink")
        lock_path = parent / f".{self.path.name}.rl-launch.lock"
        self._fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        info = os.fstat(self._fd)
        if not stat.S_ISREG(info.st_mode):
            os.close(self._fd)
            self._fd = None
            raise ValueError("RL launch lock must be a regular file")
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(self._fd)
            self._fd = None
            raise RuntimeError("RL output folder is already reserved by another launcher") from exc
        quarantine = parent / f".{self.path.name}.rl-active-owner.json"
        if quarantine.exists() or quarantine.is_symlink():
            self.__exit__(None, None, None)
            raise RuntimeError("RL output has an active-owner quarantine; external cleanup verification is required")
        if self.mode == "new_run":
            if self.path.exists() or self.path.is_symlink():
                self.__exit__(None, None, None)
                raise FileExistsError("new RL run output directory already exists")
            try:
                self.path.mkdir(mode=0o700)
            except BaseException:
                self.__exit__(None, None, None)
                raise
        elif self.path.is_symlink() or not self.path.is_dir():
            self.__exit__(None, None, None)
            raise ValueError("same-run resume requires an existing real output directory")
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None
        return False


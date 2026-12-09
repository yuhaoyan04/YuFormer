"""Synthetic-only Multi-IF turn journal and result adapter candidate.

This module has no model or grader imports. Production callers must supply a
qualified generator, tokenizer/template renderer, scorer adapter and the
project's existing cooperative write-once publisher.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping


class AdapterError(ValueError):
    """Invalid frozen protocol, input, checkpoint, or result artifact."""


class GenerationInfrastructureError(RuntimeError):
    """A known backend/transport/runtime failure, never a model response."""

    def __init__(self, code: str):
        if not isinstance(code, str) or not code or any(ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for ch in code):
            raise ValueError("infrastructure failure needs a stable uppercase code")
        super().__init__(code)
        self.code = code


SHA_FIELDS = {
    "case_manifest_sha256", "tokenizer_sha256", "chat_template_sha256",
    "renderer_sha256", "decoder_sha256", "grader_bundle_sha256",
    "model_checkpoint_sha256", "token_counter_sha256",
}
GENERATION_OK = "GENERATED"
GENERATION_FAILURE = "GENERATION_INFRA_FAILURE"
GENERATION_INVALID = "INVALID_GENERATOR_RESULT"
GENERATION_BUDGET_FAILURE = "GENERATION_BUDGET_EXCEEDED"
GENERATION_BLOCKED = "BLOCKED_BY_PRIOR_TURN_FAILURE"
SCORE_OK = "SCORED"
SCORE_GENERATION_UNSCORABLE = "NOT_SCORABLE_GENERATION_FAILURE"
SCORE_INFRA_FAILURE = "SCORER_INFRA_FAILURE"
SCORE_INVALID = "INVALID_SCORER_RESULT"
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
MAX_RESPONSE_UTF8_BYTES = 8 * 1024 * 1024


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def _is_sha(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _strict_int(value: Any, *, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _sealed(value: dict[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result.pop("record_sha256", None)
    result["record_sha256"] = sha256_json(result)
    return result


def _validate_seal(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or not _is_sha(value.get("record_sha256")):
        raise AdapterError("E_RECORD_SEAL_MISSING")
    seal = value["record_sha256"]
    unsigned = dict(value)
    unsigned.pop("record_sha256", None)
    if sha256_json(unsigned) != seal:
        raise AdapterError("E_RECORD_SEAL_MISMATCH")
    return value


def _strict_json_loads(raw: bytes) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise AdapterError("E_CHECKPOINT_DUPLICATE_KEY")
            result[key] = value
        return result

    def reject_constant(_value):
        raise AdapterError("E_CHECKPOINT_NONFINITE_NUMBER")

    try:
        text = raw.decode("utf-8", errors="strict")
        return json.loads(text, object_pairs_hook=pairs, parse_constant=reject_constant)
    except UnicodeError:
        raise AdapterError("E_CHECKPOINT_UTF8_INVALID") from None
    except json.JSONDecodeError:
        raise AdapterError("E_CHECKPOINT_JSON_INVALID") from None


def freeze_case_manifest(dataset_revision: str, cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Create a hash-only roster from already loaded turns; never retain prompts or source keys."""
    if not isinstance(dataset_revision, str) or not dataset_revision:
        raise AdapterError("E_DATASET_REVISION")
    if not isinstance(cases, list) or not cases:
        raise AdapterError("E_CASE_ROSTER_EMPTY")
    rows = []
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            raise AdapterError("E_CASE_OBJECT")
        source_key, language = case.get("source_key"), case.get("language")
        turns = case.get("turns")
        if not isinstance(source_key, str) or not source_key or not isinstance(language, str) or not language:
            raise AdapterError("E_CASE_SOURCE_IDENTITY")
        if not isinstance(turns, list) or not 1 <= len(turns) <= 3:
            raise AdapterError("E_CASE_TURNS")
        case_id = sha256_json({"dataset_revision": dataset_revision,
                               "source_key": source_key, "language": language})
        if case_id in seen:
            raise AdapterError("E_DUPLICATE_CASE_ID")
        seen.add(case_id)
        frozen_turns = []
        for expected_turn, turn in enumerate(turns, 1):
            if (not isinstance(turn, dict) or type(turn.get("turn")) is not int
                    or turn.get("turn") != expected_turn):
                raise AdapterError("E_TURN_ORDER")
            prompt = turn.get("prompt")
            instruction_count = turn.get("instruction_count")
            worst_case_tokens = turn.get("worst_case_input_tokens")
            if not isinstance(prompt, str) or not prompt:
                raise AdapterError("E_TURN_PROMPT")
            if not _strict_int(instruction_count, minimum=1) or not _strict_int(worst_case_tokens, minimum=1):
                raise AdapterError("E_TURN_COUNTS")
            frozen_turns.append({
                "turn": expected_turn,
                "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
                "instruction_count": instruction_count,
                "worst_case_input_tokens": worst_case_tokens,
            })
        rows.append({"case_id": case_id, "language": language, "turns": frozen_turns})
    rows.sort(key=lambda row: row["case_id"])
    manifest = {
        "schema_version": 1,
        "status": "FROZEN_CANDIDATE_CASE_ROSTER_NOT_RELEASED",
        "dataset_revision": dataset_revision,
        "case_count": len(rows),
        "cases": rows,
        "roster_sha256": sha256_json(rows),
        "raw_prompts_or_source_keys_stored": False,
    }
    manifest["case_manifest_sha256"] = sha256_json(manifest)
    return manifest


def _validate_decoding(decoding: Any) -> None:
    required = {"method", "do_sample", "temperature", "top_p", "top_k",
                "repetition_penalty", "stop_token_ids"}
    if not isinstance(decoding, dict) or set(decoding) != required:
        raise AdapterError("E_DECODING_FIELDS_EXPLICIT")
    if not isinstance(decoding["method"], str) or not decoding["method"]:
        raise AdapterError("E_DECODING_METHOD")
    if type(decoding["do_sample"]) is not bool:
        raise AdapterError("E_DECODING_SAMPLE_FLAG")
    for key in ("temperature", "top_p", "repetition_penalty"):
        value = decoding[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise AdapterError("E_DECODING_NUMERIC_" + key.upper())
    if type(decoding["top_k"]) is not int or decoding["top_k"] < 0:
        raise AdapterError("E_DECODING_TOP_K")
    stops = decoding["stop_token_ids"]
    if not isinstance(stops, list) or any(not _strict_int(value) for value in stops):
        raise AdapterError("E_DECODING_STOP_IDS")


def create_run_binding(manifest: dict[str, Any], *, cohort_name: str,
                       cohort_language: str | None, required_turn: int,
                       case_ids: list[str], model_checkpoint_sha256: str,
                       tokenizer_sha256: str, chat_template_sha256: str,
                       renderer_sha256: str, decoder_sha256: str,
                       grader_bundle_sha256: str, token_counter_sha256: str,
                       decoding: dict[str, Any],
                       seed_list: list[int], budget: dict[str, Any]) -> dict[str, Any]:
    """Bind a fixed roster, common decoding/template protocol, and one checkpoint role."""
    _validate_case_manifest(manifest)
    for field, value in (("model_checkpoint_sha256", model_checkpoint_sha256),
                         ("tokenizer_sha256", tokenizer_sha256),
                         ("chat_template_sha256", chat_template_sha256),
                         ("renderer_sha256", renderer_sha256),
                         ("decoder_sha256", decoder_sha256),
                         ("grader_bundle_sha256", grader_bundle_sha256),
                         ("token_counter_sha256", token_counter_sha256)):
        if not _is_sha(value):
            raise AdapterError("E_RUN_PIN_" + field.upper())
    _validate_decoding(decoding)
    if (not isinstance(case_ids, list) or not case_ids
            or any(not isinstance(case_id, str) or not case_id for case_id in case_ids)
            or len(case_ids) != len(set(case_ids))):
        raise AdapterError("E_COHORT_CASE_IDS")
    by_id = {row["case_id"]: row for row in manifest["cases"]}
    if any(case_id not in by_id for case_id in case_ids):
        raise AdapterError("E_COHORT_OUTSIDE_MANIFEST")
    # The cohort order is frozen; output-dependent filtering is impossible.
    if case_ids != sorted(case_ids):
        raise AdapterError("E_COHORT_ORDER")
    if not isinstance(cohort_name, str) or not cohort_name:
        raise AdapterError("E_COHORT_NAME")
    if cohort_language is not None and (not isinstance(cohort_language, str) or not cohort_language):
        raise AdapterError("E_COHORT_LANGUAGE")
    if not _strict_int(required_turn, minimum=1) or required_turn > 3:
        raise AdapterError("E_COHORT_REQUIRED_TURN")
    for case_id in case_ids:
        case = by_id[case_id]
        if cohort_language is not None and case["language"] != cohort_language:
            raise AdapterError("E_COHORT_LANGUAGE_MISMATCH")
        if required_turn not in [turn["turn"] for turn in case["turns"]]:
            raise AdapterError("E_COHORT_REQUIRED_TURN_MISSING")
    if not isinstance(seed_list, list) or not seed_list or any(not _strict_int(seed) for seed in seed_list):
        raise AdapterError("E_SEED_LIST")
    if len(seed_list) != len(set(seed_list)):
        raise AdapterError("E_DUPLICATE_SEED")
    required_budget = {"context_tokens", "per_turn_output_tokens", "max_case_output_tokens"}
    if not isinstance(budget, dict) or set(budget) != required_budget:
        raise AdapterError("E_BUDGET_FIELDS_EXPLICIT")
    context = budget["context_tokens"]
    per_turn = budget["per_turn_output_tokens"]
    total = budget["max_case_output_tokens"]
    if not _strict_int(context, minimum=2) or not _strict_int(total, minimum=1):
        raise AdapterError("E_BUDGET_LIMITS")
    if (not isinstance(per_turn, list) or len(per_turn) != 3
            or any(not _strict_int(value, minimum=1) for value in per_turn)
            or sum(per_turn) > total):
        raise AdapterError("E_PER_TURN_BUDGET")
    for case_id in case_ids:
        case = by_id[case_id]
        for turn in case["turns"]:
            reserved = per_turn[turn["turn"] - 1]
            if turn["worst_case_input_tokens"] + reserved > context:
                raise AdapterError("E_FROZEN_WORST_CASE_CONTEXT_BUDGET")
    common = {
        "dataset_revision": manifest["dataset_revision"],
        "case_manifest_sha256": manifest["case_manifest_sha256"],
        "cohort_name": cohort_name,
        "cohort_language": cohort_language,
        "required_turn": required_turn,
        "case_ids": list(case_ids),
        "case_turn_roster": [{"case_id": case_id,
                               "turns": [turn["turn"] for turn in by_id[case_id]["turns"]]}
                              for case_id in case_ids],
        "tokenizer_sha256": tokenizer_sha256,
        "chat_template_sha256": chat_template_sha256,
        "renderer_sha256": renderer_sha256,
        "decoder_sha256": decoder_sha256,
        "grader_bundle_sha256": grader_bundle_sha256,
        "token_counter_sha256": token_counter_sha256,
        "decoding": decoding,
        "seed_list": seed_list,
        "budget": budget,
    }
    common_sha = sha256_json(common)
    role = {"model_checkpoint_sha256": model_checkpoint_sha256}
    binding = {
        "schema_version": 1,
        "status": "FROZEN_CANDIDATE_RUN_BINDING_NOT_RELEASED",
        "common": common,
        "common_contract_sha256": common_sha,
        "model_role": role,
        "run_identity_sha256": sha256_json({"common_contract_sha256": common_sha, "model_role": role}),
    }
    return binding


def assert_paired_bindings(left: dict[str, Any], right: dict[str, Any]) -> None:
    if (not _valid_run_binding(left) or not _valid_run_binding(right)
            or left.get("common_contract_sha256") != right.get("common_contract_sha256")):
        raise AdapterError("E_PAIRED_COMMON_CONTRACT_MISMATCH")


def _valid_run_binding(binding: Any) -> bool:
    if not isinstance(binding, dict) or binding.get("status") != "FROZEN_CANDIDATE_RUN_BINDING_NOT_RELEASED":
        return False
    common, role = binding.get("common"), binding.get("model_role")
    if (not isinstance(common, dict) or not isinstance(role, dict)
            or set(role) != {"model_checkpoint_sha256"}
            or not _is_sha(role.get("model_checkpoint_sha256"))):
        return False
    common_sha = binding.get("common_contract_sha256")
    required = {"dataset_revision", "case_manifest_sha256", "cohort_name", "cohort_language",
                "required_turn", "case_ids", "case_turn_roster", "tokenizer_sha256",
                "chat_template_sha256", "renderer_sha256", "decoder_sha256",
                "grader_bundle_sha256", "token_counter_sha256", "decoding", "seed_list", "budget"}
    if set(common) != required:
        return False
    try:
        _validate_decoding(common["decoding"])
        budget = common["budget"]
        if (not isinstance(budget, dict)
                or set(budget) != {"context_tokens", "per_turn_output_tokens", "max_case_output_tokens"}
                or not _strict_int(budget["context_tokens"], minimum=2)
                or not _strict_int(budget["max_case_output_tokens"], minimum=1)
                or not isinstance(budget["per_turn_output_tokens"], list)
                or len(budget["per_turn_output_tokens"]) != 3
                or any(not _strict_int(item, minimum=1) for item in budget["per_turn_output_tokens"])
                or sum(budget["per_turn_output_tokens"]) > budget["max_case_output_tokens"]):
            return False
        if (not isinstance(common["dataset_revision"], str) or not common["dataset_revision"]
                or not isinstance(common["cohort_name"], str) or not common["cohort_name"]
                or (common["cohort_language"] is not None
                    and (not isinstance(common["cohort_language"], str) or not common["cohort_language"]))
                or not _strict_int(common["required_turn"], minimum=1)
                or common["required_turn"] > 3):
            return False
        if any(not _is_sha(common[field]) for field in (
                "case_manifest_sha256", "tokenizer_sha256", "chat_template_sha256",
                "renderer_sha256", "decoder_sha256", "grader_bundle_sha256",
                "token_counter_sha256")):
            return False
        ids, seeds = common["case_ids"], common["seed_list"]
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(item, str) or not item for item in ids)
                or ids != sorted(ids) or len(ids) != len(set(ids))
                or not isinstance(seeds, list) or not seeds
                or any(not _strict_int(seed) for seed in seeds)
                or len(seeds) != len(set(seeds))):
            return False
        roster = common["case_turn_roster"]
        if not isinstance(roster, list) or len(roster) != len(ids):
            return False
        for index, row in enumerate(roster):
            if (not isinstance(row, dict) or set(row) != {"case_id", "turns"}
                    or row["case_id"] != ids[index] or not isinstance(row["turns"], list)
                    or any(not _strict_int(turn, minimum=1) or turn > 3 for turn in row["turns"])
                    or row["turns"] != list(range(1, len(row["turns"]) + 1))
                    or common["required_turn"] not in row["turns"]):
                return False
    except (AdapterError, KeyError, TypeError, ValueError):
        return False
    return (_is_sha(common_sha) and sha256_json(common) == common_sha
            and binding.get("run_identity_sha256") == sha256_json({
                "common_contract_sha256": common_sha, "model_role": role}))


def _validate_case_manifest(manifest: Any) -> None:
    if (not isinstance(manifest, dict)
            or manifest.get("status") != "FROZEN_CANDIDATE_CASE_ROSTER_NOT_RELEASED"
            or manifest.get("schema_version") != 1
            or not isinstance(manifest.get("dataset_revision"), str)
            or not manifest["dataset_revision"]
            or not isinstance(manifest.get("cases"), list)
            or not _strict_int(manifest.get("case_count"), minimum=1)
            or manifest["case_count"] != len(manifest["cases"])):
        raise AdapterError("E_CASE_MANIFEST_STATUS_OR_SHAPE")
    rows = manifest["cases"]
    if (sha256_json(rows) != manifest.get("roster_sha256")
            or sha256_json({k: v for k, v in manifest.items() if k != "case_manifest_sha256"})
               != manifest.get("case_manifest_sha256")):
        raise AdapterError("E_CASE_MANIFEST_SHA")
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"case_id", "language", "turns"}
                or not _is_sha(row.get("case_id")) or row["case_id"] in seen
                or not isinstance(row.get("language"), str) or not row["language"]
                or not isinstance(row.get("turns"), list) or not 1 <= len(row["turns"]) <= 3):
            raise AdapterError("E_CASE_MANIFEST_ROW")
        seen.add(row["case_id"])
        for expected_turn, turn in enumerate(row["turns"], 1):
            if (not isinstance(turn, dict) or set(turn) != {
                    "turn", "prompt_sha256", "instruction_count", "worst_case_input_tokens"}
                    or not _strict_int(turn["turn"], minimum=1) or turn["turn"] != expected_turn
                    or not _is_sha(turn["prompt_sha256"])
                    or not _strict_int(turn["instruction_count"], minimum=1)
                    or not _strict_int(turn["worst_case_input_tokens"], minimum=1)):
                raise AdapterError("E_CASE_MANIFEST_TURN")
    if rows != sorted(rows, key=lambda row: row["case_id"]):
        raise AdapterError("E_CASE_MANIFEST_ORDER")


def validate_binding_manifest(manifest: dict[str, Any], binding: dict[str, Any]) -> None:
    common = binding.get("common")
    _validate_case_manifest(manifest)
    if (not _valid_run_binding(binding) or not isinstance(common, dict)
            or manifest.get("case_manifest_sha256") != common.get("case_manifest_sha256")
            or sha256_json(common) != binding.get("common_contract_sha256")):
        raise AdapterError("E_RUN_MANIFEST_BINDING")
    entries = _case_by_id(manifest)
    expected = common.get("case_ids")
    if (not isinstance(expected, list) or not expected
            or any(not isinstance(case_id, str) for case_id in expected)
            or len(expected) != len(set(expected)) or expected != sorted(expected)):
        raise AdapterError("E_RUN_EXPECTED_ROSTER")
    roster = common.get("case_turn_roster")
    wanted = [{"case_id": case_id, "turns": [turn["turn"] for turn in entries[case_id]["turns"]]}
              for case_id in expected if case_id in entries]
    if wanted != roster or len(wanted) != len(expected):
        raise AdapterError("E_RUN_CASE_TURN_ROSTER")
    cohort_language = common.get("cohort_language")
    required_turn = common.get("required_turn")
    for case_id in expected:
        case = entries[case_id]
        if cohort_language is not None and case["language"] != cohort_language:
            raise AdapterError("E_RUN_COHORT_LANGUAGE")
        if required_turn not in [turn["turn"] for turn in case["turns"]]:
            raise AdapterError("E_RUN_COHORT_TURN")


def _case_by_id(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["case_id"]: row for row in manifest["cases"]}


def _turns_by_case(binding: Mapping[str, Any]) -> dict[str, frozenset[int]]:
    return {row["case_id"]: frozenset(row["turns"])
            for row in binding["common"]["case_turn_roster"]}


def _case_file_stem(case_id: str, seed: int, turn: int) -> str:
    return f"case-{case_id}-seed-{seed}-turn-{turn:02d}.json"


class TurnStore:
    """Immutable per-turn journal; publisher is the existing cooperative write-once primitive."""

    def __init__(self, root: Path, binding: dict[str, Any], publisher: Callable[[Path, Path], str]):
        # Detach once from caller-owned objects before deriving any store state.
        # canonical JSON also rejects non-JSON values and gives this store a
        # stable snapshot without copying the whole binding on every turn.
        try:
            binding_snapshot = json.loads(canonical_bytes(binding).decode("utf-8"))
        except (TypeError, ValueError, UnicodeError):
            raise AdapterError("E_STORE_BINDING_INVALID") from None
        if not _valid_run_binding(binding_snapshot):
            raise AdapterError("E_STORE_BINDING_INVALID")
        self.root = Path(root)
        self._binding = binding_snapshot
        self.publisher = publisher
        common = binding_snapshot["common"]
        self._allowed_case_ids = frozenset(common.get("case_ids", ()))
        self._allowed_seeds = frozenset(common.get("seed_list", ()))
        self._turns_by_case = {row["case_id"]: frozenset(row["turns"])
                               for row in common.get("case_turn_roster", ())}
        self._prepared_owner_token = None
        if self.root.exists() and (self.root.is_symlink() or not self.root.is_dir()):
            raise AdapterError("E_STORE_ROOT_NOT_DIRECTORY")
        self.root.mkdir(parents=True, exist_ok=True)
        root_info = self.root.lstat()
        if not stat.S_ISDIR(root_info.st_mode):
            raise AdapterError("E_STORE_ROOT_NOT_DIRECTORY")
        self.binding_path = self.root / "run-binding.json"
        self._write_or_check_binding()
        # The persisted binding was written from the owned plain snapshot.
        # Freeze it afterward; public callers can read it but cannot mutate it.
        self._binding = _deep_freeze(binding_snapshot)

    @property
    def binding(self):
        return self._binding

    def _publish_json(self, path: Path, value: dict[str, Any]) -> str:
        payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        partial = path.with_name(path.name + ".partial")
        if partial.exists():
            existing = self._load_file(partial)
            if existing != value:
                raise AdapterError("E_CONFLICTING_PRIVATE_PARTIAL")
            return self.publisher(partial, path)
        with partial.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            return self.publisher(partial, path)
        except FileExistsError:
            # A cooperating concurrent writer may have published the exact same record.
            current = self._load_file(path)
            if current != value:
                raise AdapterError("E_WRITE_ONCE_CONFLICT") from None
            return "already_published_same_record"

    def _load_file(self, path: Path) -> dict[str, Any]:
        try:
            info = path.lstat()
        except FileNotFoundError:
            raise AdapterError("E_CHECKPOINT_MISSING") from None
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise AdapterError("E_CHECKPOINT_NOT_PRIVATE_REGULAR_FILE")
        if info.st_size > MAX_CHECKPOINT_BYTES:
            raise AdapterError("E_CHECKPOINT_TOO_LARGE")
        try:
            with path.open("rb") as handle:
                raw = handle.read(MAX_CHECKPOINT_BYTES + 1)
            if len(raw) > MAX_CHECKPOINT_BYTES:
                raise AdapterError("E_CHECKPOINT_TOO_LARGE")
            value = _strict_json_loads(raw)
        except OSError:
            raise AdapterError("E_CORRUPT_CHECKPOINT_JSON") from None
        return _validate_seal(value)

    def _write_or_check_binding(self) -> None:
        sealed = _sealed(self.binding)
        if self.binding_path.exists():
            current = self._load_file(self.binding_path)
            if current != sealed:
                raise AdapterError("E_RUN_BINDING_CHANGED")
            return
        partial = self.binding_path.with_name(self.binding_path.name + ".partial")
        if partial.exists():
            current = self._load_file(partial)
            if current != sealed:
                raise AdapterError("E_RUN_BINDING_PARTIAL_MISMATCH")
            self.publisher(partial, self.binding_path)
            if self._load_file(self.binding_path) != sealed:
                raise AdapterError("E_RUN_BINDING_RECOVERY_MISMATCH")
            return
        if any(self.root.iterdir()):
            raise AdapterError("E_UNBOUND_NONEMPTY_STORE")
        self._publish_json(self.binding_path, sealed)

    def _turn_path(self, case_id: str, seed: int, turn: int) -> Path:
        return self.root / _case_file_stem(case_id, seed, turn)

    def load_turn(self, case_id: str, seed: int, turn: int) -> dict[str, Any] | None:
        if (not isinstance(case_id, str) or not _strict_int(seed) or not _strict_int(turn, minimum=1)
                or case_id not in self._allowed_case_ids or seed not in self._allowed_seeds
                or turn not in self._turns_by_case.get(case_id, ())):
            raise AdapterError("E_CHECKPOINT_OUTSIDE_RUN_ROSTER")
        path = self._turn_path(case_id, seed, turn)
        if path.exists():
            record = self._load_file(path)
        else:
            partial = path.with_name(path.name + ".partial")
            if not partial.exists():
                return None
            record = self._load_file(partial)
            if (record.get("run_identity_sha256") != self.binding["run_identity_sha256"]
                    or record.get("case_id") != case_id or record.get("seed") != seed
                    or record.get("turn") != turn):
                raise AdapterError("E_PARTIAL_CHECKPOINT_IDENTITY")
            self.publisher(partial, path)
            record = self._load_file(path)
        if (record.get("run_identity_sha256") != self.binding["run_identity_sha256"]
                or record.get("case_id") != case_id or record.get("seed") != seed
                or record.get("turn") != turn):
            raise AdapterError("E_CHECKPOINT_IDENTITY")
        return record

    def commit_turn(self, value: dict[str, Any]) -> tuple[dict[str, Any], str]:
        record = _sealed(value)
        if (record.get("run_identity_sha256") != self.binding.get("run_identity_sha256")
                or record.get("common_contract_sha256") != self.binding.get("common_contract_sha256")):
            raise AdapterError("E_CHECKPOINT_WRONG_RUN_BINDING")
        path = self._turn_path(record["case_id"], record["seed"], record["turn"])
        existing = self.load_turn(record["case_id"], record["seed"], record["turn"])
        if existing is not None:
            if existing != record:
                raise AdapterError("E_TURN_CHECKPOINT_CONFLICT")
            return existing, "already_published_same_record"
        method = self._publish_json(path, record)
        loaded = self._load_file(path)
        if loaded != record:
            raise AdapterError("E_TURN_CHECKPOINT_POST_PUBLISH_MISMATCH")
        return loaded, method


def _messages_for_turn(prompts: list[str], prior_records: list[dict[str, Any]], turn: int) -> list[dict[str, str]]:
    if len(prior_records) != turn - 1 or len(prompts) < turn:
        raise AdapterError("E_HISTORY_NOT_CONTIGUOUS")
    messages = []
    for idx in range(turn - 1):
        record = prior_records[idx]
        if record.get("status") != GENERATION_OK or not isinstance(record.get("response_text"), str):
            raise AdapterError("E_HISTORY_NOT_MODEL_GENERATED")
        messages.append({"role": "user", "content": prompts[idx]})
        messages.append({"role": "assistant", "content": record["response_text"]})
    messages.append({"role": "user", "content": prompts[turn - 1]})
    return messages


def run_case(manifest: dict[str, Any], case_prompts: dict[str, list[str]], binding: dict[str, Any],
             store: TurnStore, seed: int, generator: Callable[[dict[str, Any]], dict[str, Any]],
             token_counter: Callable[[list[dict[str, str]]], int], *,
             token_counter_sha256: str) -> list[dict[str, Any]]:
    validate_binding_manifest(manifest, binding)
    if (not isinstance(store, TurnStore)
            or store.binding.get("run_identity_sha256") != binding.get("run_identity_sha256")
            or store.binding.get("common_contract_sha256") != binding.get("common_contract_sha256")):
        raise AdapterError("E_RUN_STORE_BINDING_MISMATCH")
    return _run_case_core(manifest, case_prompts, binding, store, seed, generator,
                          token_counter, token_counter_sha256=token_counter_sha256,
                          case_map=_case_by_id(manifest), allowed_case_ids=frozenset(binding["common"]["case_ids"]),
                          allowed_seeds=frozenset(binding["common"]["seed_list"]))


def _run_case_core(manifest: Mapping[str, Any], case_prompts: Mapping[str, list[str]], binding: Mapping[str, Any],
                   store: TurnStore, seed: int, generator: Callable[[dict[str, Any]], dict[str, Any]],
                   token_counter: Callable[[list[dict[str, str]]], int], *, token_counter_sha256: str,
                   case_map: Mapping[str, Mapping[str, Any]], allowed_case_ids: frozenset[str],
                   allowed_seeds: frozenset[int],
                   selected_case_id: str | None = None,
                   prevalidated_case: Mapping[str, Any] | None = None,
                   prepared_owner_token: object | None = None) -> list[dict[str, Any]]:
    if (not _is_sha(token_counter_sha256)
            or token_counter_sha256 != binding["common"]["token_counter_sha256"]):
        raise AdapterError("E_TOKEN_COUNTER_SOURCE_BINDING")
    if not _strict_int(seed) or seed not in allowed_seeds:
        raise AdapterError("E_SEED_OUTSIDE_BINDING")
    if prepared_owner_token is not None and store._prepared_owner_token is not prepared_owner_token:
        raise AdapterError("E_PREPARED_STORE_MISMATCH")
    expected_ids = binding["common"]["case_ids"]
    if prevalidated_case is not None:
        case_id = selected_case_id
        if (case_id is None or case_map.get(case_id) is not prevalidated_case
                or case_id not in allowed_case_ids):
            raise AdapterError("E_PREPARED_CASE_MISMATCH")
    else:
        if any(case_id not in case_map for case_id in expected_ids):
            raise AdapterError("E_CASE_ROSTER_MISMATCH")
        case_id = next((candidate for candidate in expected_ids if candidate in case_prompts), None)
    # This entry point intentionally processes exactly one declared case.
    if case_id is None or len(case_prompts) != 1:
        raise AdapterError("E_RUN_CASE_INPUT_SCOPE")
    if case_id not in allowed_case_ids:
        raise AdapterError("E_CASE_OUTSIDE_BOUND_ROSTER")
    if prepared_owner_token is not None and case_id not in case_prompts:
        raise AdapterError("E_PREPARED_CASE_PROMPTS_MISSING")
    case = case_map[case_id]
    prompts = case_prompts[case_id]
    turns = case["turns"]
    if (not isinstance(prompts, list) or len(prompts) != len(turns)
            or any(not isinstance(prompt, str) for prompt in prompts)):
        raise AdapterError("E_CASE_PROMPTS_SHAPE")
    if prevalidated_case is None:
        if any(sha256_bytes(prompt.encode("utf-8")) != turn["prompt_sha256"]
               for prompt, turn in zip(prompts, turns)):
            raise AdapterError("E_CASE_PROMPT_HASH")
    budget = binding["common"]["budget"]
    records: list[dict[str, Any]] = []
    failure_seen = False
    for idx, turn in enumerate(turns):
        turn_no = turn["turn"]
        existing = store.load_turn(case_id, seed, turn_no)
        messages = _messages_for_turn(prompts, records, turn_no) if turn_no > 1 and not failure_seen else (
            [{"role": "user", "content": prompts[0]}] if turn_no == 1 else None)
        if existing is not None:
            expected_prior_hashes = [row["record_sha256"] for row in records]
            if (existing.get("prompt_sha256") != turn["prompt_sha256"]
                    or existing.get("common_contract_sha256") != binding["common_contract_sha256"]
                    or existing.get("run_identity_sha256") != binding["run_identity_sha256"]
                    or existing.get("case_id") != case_id
                    or existing.get("language") != case["language"]
                    or existing.get("seed") != seed
                    or existing.get("turn") != turn_no
                    or existing.get("instruction_count") != turn["instruction_count"]
                    or existing.get("prior_turn_record_sha256") != expected_prior_hashes):
                raise AdapterError("E_RESUME_PROTOCOL_MISMATCH")
            if (not failure_seen and existing.get("input_context_sha256") != sha256_json(messages)):
                raise AdapterError("E_RESUME_HISTORY_MISMATCH")
            if not failure_seen:
                recounted = token_counter(messages)
                reserved = budget["per_turn_output_tokens"][turn_no - 1]
                used_before = sum(row.get("output_token_count", 0) for row in records)
                if (not _strict_int(recounted)
                        or existing.get("input_token_count") != recounted
                        or existing.get("reserved_output_tokens") != reserved):
                    raise AdapterError("E_RESUME_TOKEN_COUNT_MISMATCH")
                should_be_budget_failure = (
                    recounted + reserved > budget["context_tokens"]
                    or used_before + reserved > budget["max_case_output_tokens"])
                if should_be_budget_failure != (existing.get("status") == GENERATION_BUDGET_FAILURE):
                    raise AdapterError("E_RESUME_BUDGET_STATE_MISMATCH")
            if existing.get("history_source") != "same_run_same_model_same_case_same_seed_prior_generated_turns":
                if not (failure_seen and existing.get("history_source") == "blocked_no_prior_model_response"):
                    raise AdapterError("E_RESUME_HISTORY_SOURCE")
            if not failure_seen and existing.get("status") == GENERATION_BLOCKED:
                raise AdapterError("E_RESUME_BLOCKED_WITHOUT_PRIOR_FAILURE")
            if failure_seen and (existing.get("status") != GENERATION_BLOCKED
                                 or existing.get("input_context_sha256") is not None):
                raise AdapterError("E_RESUME_BLOCKED_TURN_MISMATCH")
            if existing.get("status") not in {GENERATION_OK, GENERATION_FAILURE,
                                                GENERATION_INVALID, GENERATION_BUDGET_FAILURE,
                                                GENERATION_BLOCKED}:
                raise AdapterError("E_RESUME_STATUS_INVALID")
            if existing.get("status") == GENERATION_OK:
                valid_status, _ = _validate_generation_result({
                    "text": existing.get("response_text"),
                    "token_ids": existing.get("token_ids"),
                    "token_count": existing.get("output_token_count"),
                    "finish_reason": existing.get("finish_reason"),
                }, budget["per_turn_output_tokens"][turn_no - 1])
                if valid_status != GENERATION_OK:
                    raise AdapterError("E_RESUME_SUCCESS_RECORD_INVALID")
            elif existing.get("response_text") is not None or existing.get("token_ids") is not None:
                raise AdapterError("E_RESUME_FAILURE_HAS_RESPONSE")
            elif existing.get("output_token_count") != 0 or existing.get("finish_reason") is not None:
                raise AdapterError("E_RESUME_FAILURE_METADATA_INVALID")
            if existing.get("status") in {GENERATION_FAILURE, GENERATION_INVALID,
                                           GENERATION_BUDGET_FAILURE}:
                failure_code = existing.get("failure_code")
                if not isinstance(failure_code, str) or not failure_code:
                    raise AdapterError("E_RESUME_FAILURE_CODE_MISSING")
            elif existing.get("status") == GENERATION_BLOCKED and existing.get("failure_code") != "PRIOR_TURN_NOT_GENERATED":
                raise AdapterError("E_RESUME_BLOCKED_CODE_INVALID")
            records.append(existing)
            if existing.get("status") != GENERATION_OK:
                failure_seen = True
            continue
        if failure_seen:
            base = {
                "schema_version": 1, "run_identity_sha256": binding["run_identity_sha256"],
                "common_contract_sha256": binding["common_contract_sha256"], "case_id": case_id,
                "language": case["language"], "seed": seed, "turn": turn_no,
                "prompt_sha256": turn["prompt_sha256"], "instruction_count": turn["instruction_count"],
                "input_context_sha256": None,
                "history_source": "blocked_no_prior_model_response",
                "prior_turn_record_sha256": [record["record_sha256"] for record in records],
                "status": GENERATION_BLOCKED, "response_text": None, "token_ids": None,
                "output_token_count": 0, "finish_reason": None,
                "failure_code": "PRIOR_TURN_NOT_GENERATED",
            }
            record, _ = store.commit_turn(base)
            records.append(record)
            continue
        input_count = token_counter(messages)
        if not _strict_int(input_count):
            raise AdapterError("E_TOKEN_COUNTER_RESULT")
        worst_case = turn["worst_case_input_tokens"]
        if input_count > worst_case:
            raise AdapterError("E_WORST_CASE_CONTEXT_BOUND_UNDERESTIMATED")
        turn_budget = budget["per_turn_output_tokens"][turn_no - 1]
        used_output_tokens = sum(record.get("output_token_count", 0) for record in records)
        if (input_count + turn_budget > budget["context_tokens"]
                or used_output_tokens + turn_budget > budget["max_case_output_tokens"]):
            status = GENERATION_BUDGET_FAILURE
            generation_result = None
            failure_code = ("ACTUAL_CONTEXT_PLUS_RESERVED_OUTPUT_EXCEEDS_LIMIT"
                            if input_count + turn_budget > budget["context_tokens"]
                            else "REMAINING_CASE_OUTPUT_RESERVATION_EXCEEDS_LIMIT")
        else:
            request = {
                "case_id": case_id, "language": case["language"], "turn": turn_no,
                "seed": seed, "messages": messages, "input_token_count": input_count,
                "max_new_tokens": turn_budget,
                "decoding": _deep_thaw(binding["common"]["decoding"]),
        "history_source": "same_run_same_model_same_case_same_seed_prior_generated_turns",
            }
            try:
                generation_result = generator(request)
                status, failure_code = _validate_generation_result(generation_result, turn_budget)
            except GenerationInfrastructureError as exc:
                generation_result = None
                status, failure_code = GENERATION_FAILURE, exc.code
        base = {
            "schema_version": 1, "run_identity_sha256": binding["run_identity_sha256"],
            "common_contract_sha256": binding["common_contract_sha256"], "case_id": case_id,
            "language": case["language"], "seed": seed, "turn": turn_no,
            "prompt_sha256": turn["prompt_sha256"], "instruction_count": turn["instruction_count"],
            "input_context_sha256": sha256_json(messages),
            "history_source": "same_run_same_model_same_case_same_seed_prior_generated_turns",
            "prior_turn_record_sha256": [record["record_sha256"] for record in records],
            "input_token_count": input_count,
            "reserved_output_tokens": turn_budget,
            "status": status,
        }
        if status == GENERATION_OK:
            base.update(response_text=generation_result["text"], token_ids=generation_result["token_ids"],
                        output_token_count=generation_result["token_count"],
                        finish_reason=generation_result["finish_reason"], failure_code=None)
        else:
            base.update(response_text=None, token_ids=None, output_token_count=0,
                        finish_reason=None, failure_code=failure_code)
            failure_seen = True
        record, _ = store.commit_turn(base)
        records.append(record)
    return records


def _validate_generation_result(result: Any, max_new_tokens: int) -> tuple[str, str | None]:
    if not isinstance(result, dict) or set(result) != {"text", "token_ids", "token_count", "finish_reason"}:
        return GENERATION_INVALID, "GENERATOR_RESULT_SCHEMA_INVALID"
    text, ids, count, finish = result["text"], result["token_ids"], result["token_count"], result["finish_reason"]
    if (not isinstance(text, str) or len(text.encode("utf-8")) > MAX_RESPONSE_UTF8_BYTES
            or not isinstance(ids, list) or not ids
            or any(not _strict_int(token) for token in ids)
            or not _strict_int(count, minimum=1) or count != len(ids) or count > max_new_tokens
            or not isinstance(finish, str) or finish not in {"eos", "length", "stop_sequence"}):
        return GENERATION_INVALID, "GENERATOR_RESULT_VALUES_INVALID"
    return GENERATION_OK, None


def response_sha256(turn_record: dict[str, Any]) -> str | None:
    """Hash the exact normalized generated payload used as scorer input."""
    if turn_record.get("status") != GENERATION_OK:
        return None
    payload = {"response_text": turn_record.get("response_text"),
               "token_ids": turn_record.get("token_ids"),
               "output_token_count": turn_record.get("output_token_count"),
               "finish_reason": turn_record.get("finish_reason")}
    return sha256_json(payload)


def adapt_grader_result(turn_record: dict[str, Any], grader_result: Any, *, manifest: dict[str, Any],
                        binding: dict[str, Any],
                        grader_sha256: str) -> dict[str, Any]:
    validate_binding_manifest(manifest, binding)
    return _adapt_grader_result_core(turn_record, grader_result, binding=binding,
                                     grader_sha256=grader_sha256,
                                     case_lookup=_case_by_id(manifest),
                                     allowed_case_ids=frozenset(binding["common"]["case_ids"]),
                                     allowed_turns_by_case=_turns_by_case(binding))


def _adapt_grader_result_core(turn_record: dict[str, Any], grader_result: Any, *,
                              binding: Mapping[str, Any], grader_sha256: str,
                              case_lookup: Mapping[str, Mapping[str, Any]],
                              allowed_case_ids: frozenset[str],
                              allowed_turns_by_case: Mapping[str, frozenset[int]]) -> dict[str, Any]:
    if not _is_sha(grader_sha256):
        raise AdapterError("E_GRADER_PIN")
    _validate_seal(turn_record)
    common = binding.get("common", {})
    if (turn_record.get("run_identity_sha256") != binding.get("run_identity_sha256")
            or turn_record.get("common_contract_sha256") != binding.get("common_contract_sha256")
            or common.get("grader_bundle_sha256") != grader_sha256
            or turn_record.get("case_id") not in allowed_case_ids):
        raise AdapterError("E_GRADER_RUN_BINDING")
    if turn_record.get("status") not in {GENERATION_OK, GENERATION_FAILURE,
                                          GENERATION_INVALID, GENERATION_BUDGET_FAILURE,
                                          GENERATION_BLOCKED}:
        raise AdapterError("E_GRADER_GENERATION_STATUS")
    turn_no = turn_record.get("turn")
    if (not _strict_int(turn_no, minimum=1)
            or turn_no not in allowed_turns_by_case.get(turn_record.get("case_id"), frozenset())):
        raise AdapterError("E_GRADER_TURN_OUTSIDE_ROSTER")
    case = case_lookup.get(turn_record["case_id"])
    if case is None:
        raise AdapterError("E_GRADER_CASE_UNKNOWN")
    turn_spec = next(row for row in case["turns"] if row["turn"] == turn_no)
    if (turn_record.get("language") != case["language"]
            or turn_record.get("prompt_sha256") != turn_spec["prompt_sha256"]
            or turn_record.get("instruction_count") != turn_spec["instruction_count"]):
        raise AdapterError("E_GRADER_TURN_METADATA_MISMATCH")
    generation_status = turn_record.get("status")
    expected_response_sha256 = response_sha256(turn_record)
    base = {key: turn_record.get(key) for key in
            ("run_identity_sha256", "case_id", "language", "seed", "turn", "prompt_sha256",
             "instruction_count")}
    base.update(common_contract_sha256=binding["common_contract_sha256"],
                grader_sha256=grader_sha256,
                response_sha256=expected_response_sha256,
                generation_record_sha256=turn_record["record_sha256"])
    def seal_score(fields: dict[str, Any]) -> dict[str, Any]:
        return _sealed({**base, **fields})
    if generation_status != GENERATION_OK:
        return seal_score({"status": SCORE_GENERATION_UNSCORABLE,
                           "unscorable_reason": generation_status, "instruction_results": None,
                           "prompt_level_strict": None})
    if (not isinstance(grader_result, dict)
            or not isinstance(grader_result.get("status"), str)
            or grader_result.get("status") not in {"OK", "INFRA_FAILURE"}):
        return seal_score({"status": SCORE_INVALID, "unscorable_reason": "GRADER_RESULT_SCHEMA_INVALID",
                           "instruction_results": None, "prompt_level_strict": None})
    if (grader_result.get("turn_record_sha256") != turn_record["record_sha256"]
            or grader_result.get("response_sha256") != expected_response_sha256):
        raise AdapterError("E_GRADER_INPUT_BINDING_MISMATCH")
    if grader_result["status"] == "INFRA_FAILURE":
        code = grader_result.get("error_code")
        if (set(grader_result) != {"status", "error_code", "turn_record_sha256", "response_sha256"}
                or not isinstance(code, str) or not code
                or any(ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for ch in code)):
            return seal_score({"status": SCORE_INVALID, "unscorable_reason": "GRADER_FAILURE_CODE_MISSING",
                               "instruction_results": None, "prompt_level_strict": None})
        return seal_score({"status": SCORE_INFRA_FAILURE, "unscorable_reason": code,
                           "instruction_results": None, "prompt_level_strict": None})
    results = grader_result.get("instruction_results")
    prompt_pass = grader_result.get("prompt_level_strict")
    if (set(grader_result) != {"status", "instruction_results", "prompt_level_strict",
                               "turn_record_sha256", "response_sha256"}
            or not isinstance(results, list) or len(results) != turn_record.get("instruction_count")
            or any(type(value) is not bool for value in results) or type(prompt_pass) is not bool
            or prompt_pass != all(results)):
        return seal_score({"status": SCORE_INVALID,
                           "unscorable_reason": "GRADER_RESULT_CARDINALITY_OR_LOGIC_INVALID",
                           "instruction_results": None, "prompt_level_strict": None})
    return seal_score({"status": SCORE_OK, "unscorable_reason": None,
                       "instruction_results": results, "prompt_level_strict": prompt_pass})


def aggregate_fixed_endpoint(expected: list[tuple[str, int, int]], score_records: list[dict[str, Any]], *,
                             manifest: dict[str, Any], binding: dict[str, Any],
                             grader_sha256: str) -> dict[str, Any]:
    """Validate exact expected (case, seed, turn) roster and report coverage beside conditional accuracy."""
    validate_binding_manifest(manifest, binding)
    return _aggregate_fixed_endpoint_core(expected, score_records, manifest=manifest, binding=binding,
                                          grader_sha256=grader_sha256,
                                          case_lookup=_case_by_id(manifest))


def _aggregate_fixed_endpoint_core(expected: list[tuple[str, int, int]], score_records: list[dict[str, Any]], *,
                                   manifest: Mapping[str, Any], binding: Mapping[str, Any],
                                   grader_sha256: str,
                                   case_lookup: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    if (not _is_sha(grader_sha256)
            or grader_sha256 != binding["common"]["grader_bundle_sha256"]):
        raise AdapterError("E_ENDPOINT_GRADER_BINDING")
    if not isinstance(expected, list) or not expected:
        raise AdapterError("E_ENDPOINT_EXPECTED_ROSTER")
    if any(not isinstance(row, tuple) or len(row) != 3 for row in expected):
        raise AdapterError("E_ENDPOINT_EXPECTED_KEY_SHAPE")
    keys = [(case_id, seed, turn) for case_id, seed, turn in expected]
    if any(not isinstance(case_id, str) or not case_id or not _strict_int(seed)
           or not _strict_int(turn, minimum=1) for case_id, seed, turn in keys):
        raise AdapterError("E_ENDPOINT_EXPECTED_KEY_VALUES")
    if len(keys) != len(set(keys)):
        raise AdapterError("E_ENDPOINT_DUPLICATE_EXPECTED")
    common = binding["common"]
    exact_roster = {(case_id, seed, common["required_turn"])
                    for case_id in common["case_ids"] for seed in common["seed_list"]}
    if set(keys) != exact_roster:
        raise AdapterError("E_ENDPOINT_DOES_NOT_MATCH_BOUND_COHORT")
    observed = {}
    for record in score_records:
        if (not isinstance(record, dict) or not isinstance(record.get("status"), str)
                or record.get("status") not in {
            SCORE_OK, SCORE_GENERATION_UNSCORABLE, SCORE_INFRA_FAILURE, SCORE_INVALID
        }):
            raise AdapterError("E_ENDPOINT_SCORE_RECORD_INVALID")
        _validate_seal(record)
        key = (record.get("case_id"), record.get("seed"), record.get("turn"))
        if (not isinstance(key[0], str) or not key[0] or not _strict_int(key[1])
                or not _strict_int(key[2], minimum=1)):
            raise AdapterError("E_ENDPOINT_SCORE_KEY_INVALID")
        case = case_lookup.get(key[0])
        if case is None:
            raise AdapterError("E_ENDPOINT_SCORE_CASE_UNKNOWN")
        expected_turn = next((row for row in case["turns"] if row["turn"] == key[2]), None)
        if expected_turn is None:
            raise AdapterError("E_ENDPOINT_SCORE_TURN_UNKNOWN")
        if (record.get("run_identity_sha256") != binding["run_identity_sha256"]
                or record.get("common_contract_sha256") != binding["common_contract_sha256"]
                or record.get("grader_sha256") != grader_sha256
                or record.get("language") != case["language"]
                or record.get("prompt_sha256") != expected_turn["prompt_sha256"]
                or record.get("instruction_count") != expected_turn["instruction_count"]
                or not _is_sha(record.get("generation_record_sha256"))):
            raise AdapterError("E_ENDPOINT_RUN_OR_GRADER_MIXTURE")
        if record["status"] == SCORE_GENERATION_UNSCORABLE:
            if record.get("response_sha256") is not None:
                raise AdapterError("E_ENDPOINT_FAILURE_HAS_RESPONSE_HASH")
        elif not _is_sha(record.get("response_sha256")):
            raise AdapterError("E_ENDPOINT_RESPONSE_HASH_MISSING")
        if key in observed:
            raise AdapterError("E_ENDPOINT_DUPLICATE_SCORE")
        observed[key] = record
    if set(observed) != set(keys):
        raise AdapterError("E_ENDPOINT_ROSTER_MISMATCH")
    statuses = Counter(record["status"] for record in observed.values())
    scorable = [record for record in observed.values() if record["status"] == SCORE_OK]
    for record in observed.values():
        if record["status"] == SCORE_OK:
            values = record.get("instruction_results")
            if (not isinstance(values, list) or len(values) != record.get("instruction_count")
                    or not values or any(type(value) is not bool for value in values)
                    or type(record.get("prompt_level_strict")) is not bool
                    or record["prompt_level_strict"] != all(values)):
                raise AdapterError("E_ENDPOINT_SCORED_RESULT_INVALID")
        elif record.get("prompt_level_strict") is not None:
            raise AdapterError("E_ENDPOINT_UNSCORABLE_HAS_SCORE")
    passes = sum(record["prompt_level_strict"] is True for record in scorable)
    expected_n = len(expected)
    scoreable_n = len(scorable)
    return {
        "status": "COMPLETE_FIXED_ROSTER_WITH_EXPLICIT_COVERAGE",
        "expected_n": expected_n,
        "scoreable_n": scoreable_n,
        "coverage": scoreable_n / expected_n,
        "prompt_passes": passes,
        "prompt_level_accuracy_on_scorable": passes / scoreable_n if scoreable_n else None,
        "generation_or_grader_unscorable_n": expected_n - scoreable_n,
        "status_counts": dict(sorted(statuses.items())),
        "denominator_policy": "expected roster retained; coverage and conditional accuracy reported separately",
    }


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _deep_freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_deep_freeze(item) for item in value)
    return value


def _deep_thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _deep_thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_deep_thaw(item) for item in value]
    return value


class PreparedRun:
    """Owned, immutable validated snapshot for per-case operations on one run.

    Construct through ``prepare_run``. This object is an API convenience and
    performance boundary, not a security boundary against deliberate Python
    introspection or a malicious process in the same interpreter.
    """

    __slots__ = ("_manifest", "_binding", "_case_index", "_case_ids", "_seeds",
                 "_turns_by_case", "_token", "_manifest_sha256", "_binding_sha256")

    def __init__(self, manifest: Any, binding: Any):
        raise TypeError("use prepare_run(manifest, binding)")

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("PreparedRun is immutable")

    @property
    def manifest_sha256(self) -> str:
        return self._manifest_sha256

    @property
    def run_identity_sha256(self) -> str:
        return self._binding_sha256

    def new_store(self, root: Path, publisher: Callable[[Path, Path], str]) -> TurnStore:
        """Create a store permanently associated with this prepared snapshot."""
        initial_binding = _deep_thaw(self._binding)
        store = TurnStore(root, initial_binding, publisher)
        store._binding = self._binding
        store._allowed_case_ids = self._case_ids
        store._allowed_seeds = self._seeds
        store._turns_by_case = {case_id: frozenset(turn["turn"] for turn in row["turns"])
                                for case_id, row in self._case_index.items()}
        store._prepared_owner_token = self._token
        return store

    def _validated_case_input(self, case_id: str, prompts: list[str], seed: int):
        if not isinstance(case_id, str) or case_id not in self._case_ids:
            raise AdapterError("E_CASE_OUTSIDE_BOUND_ROSTER")
        if not _strict_int(seed) or seed not in self._seeds:
            raise AdapterError("E_SEED_OUTSIDE_BINDING")
        if not isinstance(prompts, list):
            raise AdapterError("E_CASE_PROMPTS_SHAPE")
        prompt_snapshot = tuple(prompts)
        case = self._case_index[case_id]
        turns = case["turns"]
        if (len(prompt_snapshot) != len(turns)
                or any(not isinstance(prompt, str) for prompt in prompt_snapshot)):
            raise AdapterError("E_CASE_PROMPTS_SHAPE")
        for prompt, turn in zip(prompt_snapshot, turns):
            if sha256_bytes(prompt.encode("utf-8")) != turn["prompt_sha256"]:
                raise AdapterError("E_CASE_PROMPT_HASH")
        return case, prompt_snapshot

    def validate_case_inputs(self, case_id: str, prompts: list[str], seed: int) -> dict[str, Any]:
        """Validate one case without revalidating the full roster; returns only metadata."""
        case, _ = self._validated_case_input(case_id, prompts, seed)
        return {"case_id": case_id, "seed": seed, "turn_count": len(case["turns"]),
                "prompt_sha256": [turn["prompt_sha256"] for turn in case["turns"]],
                "run_identity_sha256": self._binding_sha256}

    def run_case(self, case_id: str, prompts: list[str], store: TurnStore, seed: int,
                 generator: Callable[[dict[str, Any]], dict[str, Any]],
                 token_counter: Callable[[list[dict[str, str]]], int], *,
                 token_counter_sha256: str) -> list[dict[str, Any]]:
        case, prompt_snapshot = self._validated_case_input(case_id, prompts, seed)
        if (not isinstance(store, TurnStore)
                or store._prepared_owner_token is not self._token
                or store.binding is not self._binding):
            raise AdapterError("E_PREPARED_STORE_MISMATCH")
        return _run_case_core(
            self._manifest, {case_id: list(prompt_snapshot)}, self._binding, store, seed,
            generator, token_counter, token_counter_sha256=token_counter_sha256,
            case_map=self._case_index, allowed_case_ids=self._case_ids, allowed_seeds=self._seeds,
            selected_case_id=case_id, prevalidated_case=case,
            prepared_owner_token=self._token)

    def adapt_grader_result(self, turn_record: dict[str, Any], grader_result: Any) -> dict[str, Any]:
        return _adapt_grader_result_core(
            turn_record, grader_result, binding=self._binding,
            grader_sha256=self._binding["common"]["grader_bundle_sha256"],
            case_lookup=self._case_index, allowed_case_ids=self._case_ids,
            allowed_turns_by_case=self._turns_by_case)

    def aggregate_fixed_endpoint(self, expected: list[tuple[str, int, int]],
                                 score_records: list[dict[str, Any]]) -> dict[str, Any]:
        return _aggregate_fixed_endpoint_core(
            expected, score_records, manifest=self._manifest, binding=self._binding,
            grader_sha256=self._binding["common"]["grader_bundle_sha256"],
            case_lookup=self._case_index)


def prepare_run(manifest: dict[str, Any], binding: dict[str, Any]) -> PreparedRun:
    """Take an owned JSON snapshot and fully validate it once before preparation."""
    try:
        manifest_snapshot = json.loads(canonical_bytes(manifest).decode("utf-8"))
        binding_snapshot = json.loads(canonical_bytes(binding).decode("utf-8"))
    except (TypeError, ValueError, UnicodeError):
        raise AdapterError("E_PREPARED_INPUT_NOT_CANONICAL_JSON") from None
    validate_binding_manifest(manifest_snapshot, binding_snapshot)
    obj = object.__new__(PreparedRun)
    frozen_manifest = _deep_freeze(manifest_snapshot)
    frozen_binding = _deep_freeze(binding_snapshot)
    case_index = MappingProxyType({row["case_id"]: row for row in frozen_manifest["cases"]})
    object.__setattr__(obj, "_manifest", frozen_manifest)
    object.__setattr__(obj, "_binding", frozen_binding)
    object.__setattr__(obj, "_case_index", case_index)
    object.__setattr__(obj, "_case_ids", frozenset(frozen_binding["common"]["case_ids"]))
    object.__setattr__(obj, "_seeds", frozenset(frozen_binding["common"]["seed_list"]))
    object.__setattr__(obj, "_turns_by_case", MappingProxyType({
        row["case_id"]: frozenset(row["turns"])
        for row in frozen_binding["common"]["case_turn_roster"]}))
    object.__setattr__(obj, "_token", object())
    object.__setattr__(obj, "_manifest_sha256", frozen_manifest["case_manifest_sha256"])
    object.__setattr__(obj, "_binding_sha256", frozen_binding["run_identity_sha256"])
    return obj

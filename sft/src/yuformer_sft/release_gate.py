"""Standard-library fail-closed bridge from exact review blockers to SFT release.

This checks evidence bindings; an external release authority issues PASS and
remains responsible for the semantic/content judgments in referenced receipts.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
import math
import os
from pathlib import Path
import re
import stat
from .source_lineage import validate_binding_current, validate_materialized_recipe
from .tool_context import RECIPE_BINDING

HEX64 = re.compile(r"^[0-9a-f]{64}$")
REGISTRY_STATUS = "REVIEW_BLOCKER_ANNOTATIONS_NOT_TRAINING_RELEASE"
REGISTRY_SCHEMA = 1
REGISTRY_SCHEMA_SOURCEBYTE = 2
SOURCEBYTE_SELECTOR = "source_byte_v1"
SOURCEBYTE_ROW_KEYS = frozenset({
    "selector_kind", "sample_id_sha256", "decision", "positive_supervision",
    "source_file_sha256", "source_asset_sha256", "source_file_bytes", "source_byte_offset",
    "source_line_bytes", "source_line_sha256", "messages_sha256",
    "root_review_evidence_sha256",
})
SOURCEBYTE_TOP_KEYS = frozenset({
    "schema_version", "status", "registry_id", "source_output_sha256",
    "selector_kind", "source_recipe_sha256", "source_implementation_sha256",
    "root_review_inventory_sha256", "records",
})
MAX_SOURCE_FILE_BYTES = 1 << 40
RELEASE_SCHEMA = "yuformer-sft-data-release-v2"
GATE_EVIDENCE_SCHEMA = "yuformer-sft-release-gate-evidence-v1"
SOURCE_EVIDENCE_SCHEMA = "yuformer-sft-gate-source-evidence-v1"
REQUIRED_RELEASE_GATES = frozenset({
    "review", "quarantine", "teacher", "history_supervision",
    "split_contamination", "use_rights", "label_correctness",
    "instruction_adherence",
})
SEMANTIC_RELEASE_GATES = frozenset({"label_correctness", "instruction_adherence"})
SEMANTIC_COVERAGE_SCHEMA = "yuformer-sft-semantic-turn-coverage-v1"
SEMANTIC_COVERAGE_SCOPE = "ALL_ASSISTANT_TURNS_INCLUDING_HISTORY"
SFT_TRAINING_USES = frozenset({"sft", "sft_math", "sft_code", "sft_bilingual"})
REQUIRED_POLICIES = {
    "review": "no_unresolved_review_rows",
    "quarantine": "review_and_quarantine_rows_excluded",
    "teacher": "all_positive_teacher_targets_reviewed",
    "history_supervision": "all_supervised_assistant_turns_reviewed",
    "split_contamination": "all_input_split_and_component_review_passed",
    "use_rights": "all_selected_uses_and_licenses_cleared",
    "label_correctness": "every_selected_assistant_turn_correct_or_excluded",
    "instruction_adherence": "every_selected_assistant_turn_adheres_to_constraints_or_excluded",
}
MAX_REGISTRY_BYTES = 4 << 20
MAX_RELEASE_BYTES = 1 << 20
MAX_EVIDENCE_BYTES = 1 << 20
MAX_EVIDENCE_ARTIFACT_BYTES = 64 << 20
MAX_JSON_DEPTH = 64
MAX_JSON_NODES = 65_000
MAX_SOURCE_RECEIPTS = 16
MAX_EVIDENCE_PATH_BYTES = 512
MAX_PACK_MANIFEST_BYTES = 1 << 20
MAX_PACK_ROSTER_BYTES = 8 << 30
MAX_REGISTRY_ROWS = 4_000
MAX_LINE_BYTES = 8 << 20


def _validate_semantic_turn_coverage(coverage, *, record_count, assistant_turn_count, gate_name):
    """Require explicit complete all-turn evidence for semantic release gates.

    This validates the receipt shape and claimed counts. It does not run or
    certify the referenced verifier; that remains an issuer responsibility.
    """
    summary = coverage.get("semantic_turn_coverage") if isinstance(coverage, dict) else None
    expected_keys = {
        "schema_version", "scope", "selection", "records_covered",
        "assistant_turns_total", "assistant_turns_covered",
        "assistant_turns_unverified", "incorrect_assistant_turns",
        "constraint_violating_assistant_turns", "sampled_records",
    }
    if not isinstance(summary, dict) or set(summary) != expected_keys:
        raise ValueError("semantic gate lacks exact all-assistant-turn coverage: " + gate_name)
    if (summary.get("schema_version") != SEMANTIC_COVERAGE_SCHEMA
            or summary.get("scope") != SEMANTIC_COVERAGE_SCOPE
            or summary.get("selection") != "FULL_POPULATION_NO_SAMPLING"):
        raise ValueError("semantic gate coverage is sampled or excludes assistant history: " + gate_name)
    records = summary.get("records_covered")
    total = summary.get("assistant_turns_total")
    covered = summary.get("assistant_turns_covered")
    unverified = summary.get("assistant_turns_unverified")
    incorrect = summary.get("incorrect_assistant_turns")
    violations = summary.get("constraint_violating_assistant_turns")
    sampled = summary.get("sampled_records")
    values = (records, total, covered, unverified, incorrect, violations, sampled)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("semantic gate counts must be nonnegative exact integers: " + gate_name)
    if (records != record_count or total != assistant_turn_count or total <= 0
            or covered != assistant_turn_count or unverified != 0
            or incorrect != 0 or violations != 0 or sampled != 0):
        raise ValueError("semantic gate has incomplete, incorrect, violating, or sampled targets: " + gate_name)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(_value):
    raise ValueError("non-finite JSON number is forbidden")


def _check_finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite JSON number is forbidden")
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            _check_finite(child)
    elif isinstance(value, list):
        for child in value:
            _check_finite(child)


def _check_json_shape(data):
    """Bound JSON nesting and lexical node count before allocating Python objects.

    The count includes object keys as well as values, so it is deliberately a
    conservative syntax-atom budget rather than an exact semantic node count.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("bounded JSON input must be bytes")
    depth = 0
    nodes = 0
    in_string = False
    escaped = False
    i = 0
    length = len(data)
    while i < length:
        byte = data[i]
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:
                escaped = True
            elif byte == 0x22:
                in_string = False
            i += 1
            continue
        if byte == 0x22:
            in_string = True
            nodes += 1
            i += 1
        elif byte in (0x7B, 0x5B):  # { [
            depth += 1
            nodes += 1
            if depth > MAX_JSON_DEPTH:
                raise ValueError("JSON nesting exceeds bounded depth")
            i += 1
        elif byte in (0x7D, 0x5D):  # } ]
            depth -= 1
            if depth < 0:
                raise ValueError("invalid JSON nesting")
            i += 1
        elif byte in (0x20, 0x09, 0x0A, 0x0D, 0x2C, 0x3A):
            i += 1
        else:
            # One unquoted JSON primitive starts here. Skip its bytes; json.loads
            # remains the authority for whether that primitive is valid JSON.
            nodes += 1
            while i < length and data[i] not in (0x20, 0x09, 0x0A, 0x0D,
                                                  0x2C, 0x3A, 0x5D, 0x7D):
                i += 1
        if nodes > MAX_JSON_NODES:
            raise ValueError("JSON syntax-node budget exceeded")
    if in_string or depth != 0:
        raise ValueError("unterminated JSON string/container")


def _loads(data):
    _check_json_shape(data)
    value = json.loads(data, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    _check_finite(value)  # parse_constant does not catch overflow such as 1e999.
    return value


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _stat_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns, info.st_mode, info.st_nlink)


@contextmanager
def _open_stable(path, *, max_bytes):
    """Open no-follow; caller must use as context manager and read to EOF."""
    path = Path(path)
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("platform lacks no-follow file open")
    flags |= os.O_NOFOLLOW
    fd = os.open(path, flags)
    stream = os.fdopen(fd, "rb")
    try:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size < 0 or before.st_size > max_bytes:
            raise ValueError("release artifact is not a bounded regular file")
        path_before = path.stat(follow_symlinks=False)
        if _stat_identity(path_before) != _stat_identity(before):
            raise ValueError("release path changed while opening")
        yield stream, before
    finally:
        try:
            after = os.fstat(stream.fileno())
            path_after = path.stat(follow_symlinks=False)
            if (_stat_identity(after) != _stat_identity(before)
                    or _stat_identity(path_after) != _stat_identity(before)):
                raise ValueError("release artifact identity changed while reading")
        finally:
            stream.close()


class _StableOpen:
    def __init__(self, path, max_bytes):
        self.path = path
        self.max_bytes = max_bytes
        self.manager = None

    def __enter__(self):
        self.manager = _open_stable(self.path, max_bytes=self.max_bytes)
        return self.manager.__enter__()

    def __exit__(self, exc_type, exc, tb):
        return self.manager.__exit__(exc_type, exc, tb)


def _read_stable(path, *, max_bytes):
    with _StableOpen(path, max_bytes) as (stream, before):
        data = bytearray()
        while True:
            block = stream.read(min(1 << 20, max_bytes + 1 - len(data)))
            if not block:
                break
            data.extend(block)
            if len(data) > max_bytes:
                raise ValueError("release artifact grew beyond its bounded size")
        if len(data) != before.st_size:
            raise ValueError("release artifact byte count changed while reading")
        raw = bytes(data)
    return raw, _sha256_bytes(raw)


def _read_json(path, *, max_bytes, expected_sha256=None, expected_sha_error="release artifact digest mismatch"):
    """Parse only retained bytes and bind the digest to those same bytes.

    Stat identity catches observable path/metadata changes. The digest is the
    identity of the bytes actually read; this does not promise to detect every
    concurrent write that preserves size and observable stat attributes.
    """
    raw, digest = _read_stable(path, max_bytes=max_bytes)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(expected_sha_error)
    return _loads(raw), digest


def _identity_sha256(value):
    return _sha256_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":"), allow_nan=False).encode("utf-8"))


def _resolved_evidence_path(path_text, base):
    path = Path(path_text)
    if not path.is_absolute():
        path = base / path
    return path


def _hash_stable(path, *, max_bytes):
    digest = hashlib.sha256()
    total = 0
    with _StableOpen(path, max_bytes) as (stream, before):
        while True:
            block = stream.read(min(1 << 20, max_bytes + 1 - total))
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise ValueError("release evidence grew beyond its bounded size")
            digest.update(block)
        if total != before.st_size:
            raise ValueError("release evidence byte count changed while reading")
    return digest.hexdigest(), total


class BlockerRegistry:
    """Bounded exact-ID view of legacy and source-byte review registries.

    The source-byte locator is annotation evidence only. Loading it never opens
    or hashes the curated file or upstream asset; exact upstream-asset and
    candidate-message binding is checked only by matches_source_record().
    """
    SOURCEBYTE_IDENTITY_FIELDS = {
        "selector_kind": "release_blocker_selector_kind",
        "source_output_sha256": "release_blocker_source_output_sha256",
        "source_recipe_sha256": "release_blocker_source_recipe_sha256",
        "source_implementation_sha256": "release_blocker_source_implementation_sha256",
        "root_review_inventory_sha256": "release_blocker_root_review_inventory_sha256",
    }

    def __init__(self, *, path, sha256, registry_id, source_output_sha256,
                 entries, schema_version=REGISTRY_SCHEMA, selector_kind="normalized_line_v1",
                 source_recipe_sha256=None, source_implementation_sha256=None,
                 root_review_inventory_sha256=None):
        self.path = Path(path)
        self.sha256 = sha256
        self.registry_id = registry_id
        self.source_output_sha256 = source_output_sha256
        self.entries = entries
        self.schema_version = schema_version
        self.selector_kind = selector_kind
        self.source_recipe_sha256 = source_recipe_sha256
        self.source_implementation_sha256 = source_implementation_sha256
        self.root_review_inventory_sha256 = root_review_inventory_sha256
        self.checked_records = 0

    @classmethod
    def load(cls, path, expected_sha256, *, expected_source_output_sha256=None,
             expected_source_recipe_sha256=None, expected_source_implementation_sha256=None,
             expected_root_review_inventory_sha256=None):
        if not isinstance(expected_sha256, str) or not HEX64.fullmatch(expected_sha256):
            raise ValueError("blocker registry SHA-256 is required")
        registry, digest = _read_json(path, max_bytes=MAX_REGISTRY_BYTES,
                                     expected_sha256=expected_sha256,
                                     expected_sha_error="blocker registry identity mismatch")
        if digest != expected_sha256:
            raise ValueError("blocker registry identity mismatch")
        if (not isinstance(registry, dict) or type(registry.get("schema_version")) is not int
                or registry.get("status") != REGISTRY_STATUS
                or not isinstance(registry.get("registry_id"), str) or not registry["registry_id"]
                or not isinstance(registry.get("records"), list)
                or len(registry["records"]) > MAX_REGISTRY_ROWS
                or not isinstance(registry.get("source_output_sha256"), str)
                or not HEX64.fullmatch(registry["source_output_sha256"])):
            raise ValueError("unsupported or incomplete blocker registry")

        version = registry["schema_version"]
        entries = {}
        if version == REGISTRY_SCHEMA:
            # Keep schema 1 locator validation intact. Only reject fields that
            # would mix the newly defined source-byte selector into this branch.
            source_top = SOURCEBYTE_TOP_KEYS - {"schema_version", "status", "registry_id", "source_output_sha256", "records"}
            source_locator = SOURCEBYTE_ROW_KEYS - {"sample_id_sha256", "decision", "positive_supervision"}
            if set(registry) & source_top:
                raise ValueError("schema-1 registry mixes source-byte fields")
            for item in registry["records"]:
                if not isinstance(item, dict):
                    raise ValueError("invalid blocker registry row")
                sample_hash = item.get("sample_id_sha256")
                if (set(item) & source_locator
                        or not isinstance(sample_hash, str) or not HEX64.fullmatch(sample_hash)
                        or sample_hash in entries or item.get("decision") != "review"
                        or item.get("positive_supervision") != "EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED"
                        or type(item.get("normalized_line_ordinal_1based")) is not int
                        or item["normalized_line_ordinal_1based"] < 1
                        or type(item.get("normalized_byte_offset")) is not int
                        or item["normalized_byte_offset"] < 0
                        or type(item.get("normalized_line_bytes")) is not int
                        or item["normalized_line_bytes"] < 1
                        or not isinstance(item.get("normalized_line_sha256"), str)
                        or not HEX64.fullmatch(item["normalized_line_sha256"])):
                    raise ValueError("invalid or duplicate exact blocker selector")
                entries[sample_hash] = item
            selector_kind = "normalized_line_v1"
            source_recipe_sha256 = source_implementation_sha256 = root_review_inventory_sha256 = None
        elif version == REGISTRY_SCHEMA_SOURCEBYTE:
            if set(registry) != SOURCEBYTE_TOP_KEYS or registry.get("selector_kind") != SOURCEBYTE_SELECTOR:
                raise ValueError("invalid source-byte registry fields or selector kind")
            source_recipe_sha256 = registry.get("source_recipe_sha256")
            source_implementation_sha256 = registry.get("source_implementation_sha256")
            root_review_inventory_sha256 = registry.get("root_review_inventory_sha256")
            for name, value in (("source recipe", source_recipe_sha256),
                                ("source implementation", source_implementation_sha256),
                                ("root review inventory", root_review_inventory_sha256)):
                if not isinstance(value, str) or not HEX64.fullmatch(value):
                    raise ValueError("source-byte registry lacks a valid " + name + " SHA-256")
            for field, expected in (("source_output_sha256", expected_source_output_sha256),
                                    ("source_recipe_sha256", expected_source_recipe_sha256),
                                    ("source_implementation_sha256", expected_source_implementation_sha256),
                                    ("root_review_inventory_sha256", expected_root_review_inventory_sha256)):
                if expected is not None and (not isinstance(expected, str) or not HEX64.fullmatch(expected)
                                             or registry.get(field) != expected):
                    raise ValueError("source-byte registry external pin mismatch: " + field)
            expected_values = (expected_source_output_sha256, expected_source_recipe_sha256,
                               expected_source_implementation_sha256, expected_root_review_inventory_sha256)
            if any(x is not None for x in expected_values) and not all(x is not None for x in expected_values):
                raise ValueError("source-byte registry external pins must be supplied as a complete set")
            selector_kind = SOURCEBYTE_SELECTOR
            locator_keys = {"normalized_line_ordinal_1based", "normalized_byte_offset",
                            "normalized_line_bytes", "normalized_line_sha256"}
            for item in registry["records"]:
                if not isinstance(item, dict) or set(item) != SOURCEBYTE_ROW_KEYS:
                    raise ValueError("source-byte selector has missing or unknown fields")
                if set(item) & locator_keys:
                    raise ValueError("source-byte selector mixes legacy locator fields")
                sample_hash = item.get("sample_id_sha256")
                file_size = item.get("source_file_bytes")
                offset = item.get("source_byte_offset")
                line_size = item.get("source_line_bytes")
                hashes = (item.get("source_file_sha256"), item.get("source_asset_sha256"),
                          item.get("source_line_sha256"), item.get("messages_sha256"),
                          item.get("root_review_evidence_sha256"))
                if (item.get("selector_kind") != SOURCEBYTE_SELECTOR
                        or not isinstance(sample_hash, str) or not HEX64.fullmatch(sample_hash)
                        or sample_hash in entries
                        or item.get("decision") != "review"
                        or item.get("positive_supervision") != "EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED"
                        or type(file_size) is not int or not 1 <= file_size <= MAX_SOURCE_FILE_BYTES
                        or type(offset) is not int or not 0 <= offset < file_size
                        or type(line_size) is not int or not 1 <= line_size <= MAX_LINE_BYTES
                        or offset + line_size > file_size
                        or any(not isinstance(value, str) or not HEX64.fullmatch(value) for value in hashes)):
                    raise ValueError("invalid or duplicate source-byte blocker selector")
                entries[sample_hash] = item
        else:
            raise ValueError("unsupported blocker registry schema version")
        return cls(path=path, sha256=expected_sha256, registry_id=registry["registry_id"],
                   source_output_sha256=registry["source_output_sha256"], entries=entries,
                   schema_version=version, selector_kind=selector_kind,
                   source_recipe_sha256=source_recipe_sha256,
                   source_implementation_sha256=source_implementation_sha256,
                   root_review_inventory_sha256=root_review_inventory_sha256)

    def _sample_selector(self, sample_id):
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("record lacks canonical sample_id")
        if self.selector_kind == SOURCEBYTE_SELECTOR and not HEX64.fullmatch(sample_id):
            raise ValueError("source-byte registry requires canonical 64-hex sample_id")
        # canonical sample_id is itself a lineage digest; the registry key is
        # deliberately SHA256(sample_id UTF-8), not the raw lineage hex string.
        return _sha256_bytes(sample_id.encode("utf-8"))

    def check_record(self, record):
        selector = self._sample_selector(record.get("sample_id"))
        self.checked_records += 1
        if selector in self.entries:
            raise ValueError("exact sample is blocked by the bound review registry")

    def matches_source_record(self, record):
        """Producer-only exact filter plus upstream-asset and message binding.

        Does not reread curated source bytes. The locator file SHA remains a
        byte-proof annotation; this checks the normalized record's upstream
        asset digest and canonical messages against the review annotation.
        """
        selector = self._sample_selector(record.get("sample_id"))
        item = self.entries.get(selector)
        if item is None:
            return False
        metadata = record.get("metadata")
        # source_file_sha256 describes the curated JSONL file containing the
        # byte locator. source_asset_sha256 is the upstream asset identity on
        # the normalized record; these values are intentionally independent.
        if not isinstance(metadata, dict) or metadata.get("source_asset_sha256") != item["source_asset_sha256"]:
            raise ValueError("source-byte blocker matched ID but upstream asset binding differs")
        messages = record.get("messages")
        if not isinstance(messages, list) or _identity_sha256(messages) != item["messages_sha256"]:
            raise ValueError("source-byte blocker matched ID but messages digest differs")
        return True

    def manifest_binding(self):
        result = {
            "schema_version": self.schema_version,
            "registry_id": self.registry_id,
            "sha256": self.sha256,
            "source_output_sha256": self.source_output_sha256,
            "checked_records": self.checked_records,
            "blocked_matches": 0,
            "status": "PASS_NO_EXACT_BLOCKER_MATCH",
        }
        if self.selector_kind == SOURCEBYTE_SELECTOR:
            result.update({"selector_kind": self.selector_kind,
                           "source_recipe_sha256": self.source_recipe_sha256,
                           "source_implementation_sha256": self.source_implementation_sha256,
                           "root_review_inventory_sha256": self.root_review_inventory_sha256})
        return result


def verify_sft_release(packed_manifest_path, release_path, *, expected_packed_sha256=None):
    """Validate the production data-loader release boundary and its exact roster."""
    packed_manifest_path = Path(packed_manifest_path)
    packed_manifest, packed_sha = _read_json(packed_manifest_path, max_bytes=MAX_PACK_MANIFEST_BYTES,
                                             expected_sha256=expected_packed_sha256,
                                             expected_sha_error="packed manifest identity mismatch")
    if expected_packed_sha256 is not None and packed_sha != expected_packed_sha256:
        raise ValueError("packed manifest identity mismatch")
    manifest = packed_manifest
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != "yuformer-sft-packs-v1"
            or manifest.get("status") != "PACKED_CANDIDATE_NOT_TRAINING_RELEASE"):
        raise ValueError("unsupported packed manifest")

    release_path = Path(release_path)
    release, _release_sha = _read_json(release_path, max_bytes=MAX_RELEASE_BYTES)
    if (not isinstance(release, dict) or release.get("schema_version") != RELEASE_SCHEMA
            or release.get("status") != "PASS"
            or release.get("packed_manifest_sha256") != packed_sha
            or release.get("split") != manifest.get("split")):
        raise ValueError("SFT release receipt is missing, stale, or bound to another pack")

    input_identity = manifest.get("input_identity")
    if not isinstance(input_identity, dict):
        raise ValueError("packed manifest lacks the frozen input identity")
    identity_sha = _identity_sha256(input_identity)
    posttrain_lineage = input_identity.get("posttrain_lineage")
    if input_identity.get("posttrain_lineage_status") == "UNBOUND_SYNTHETIC_CANDIDATE" or not isinstance(posttrain_lineage, dict):
        raise ValueError("formal SFT release rejects unbound synthetic/legacy pack identity")
    repo_root = Path(__file__).resolve().parents[3]
    validate_binding_current(repo_root, posttrain_lineage, expected_stage="materialize")
    validate_materialized_recipe(input_identity, posttrain_lineage, RECIPE_BINDING)
    counts = manifest.get("counts")
    audit_files = manifest.get("audit_files")
    record_entry = audit_files.get("pack_records.jsonl") if isinstance(audit_files, dict) else None
    if (not isinstance(counts, dict) or type(counts.get("records")) is not int
            or counts["records"] < 0 or not isinstance(record_entry, dict)
            or record_entry.get("path", "pack_records.jsonl") != "pack_records.jsonl"
            or type(record_entry.get("bytes")) is not int
            or not isinstance(record_entry.get("sha256"), str)
            or not HEX64.fullmatch(record_entry["sha256"])):
        raise ValueError("packed record roster/count metadata is missing")
    assistant_turn_total = counts.get("assistant_turns")
    if (type(assistant_turn_total) is not int or assistant_turn_total < 0
            or (counts["records"] > 0 and assistant_turn_total <= 0)):
        raise ValueError("packed manifest lacks an exact assistant-turn total")
    scope = {
        "input_identity_sha256": identity_sha,
        "split": manifest.get("split"),
        "stage": input_identity.get("stage"),
        "packed_record_count": counts["records"],
        "source_asset_sha256s": manifest.get("source_asset_sha256s"),
        "training_uses": manifest.get("training_uses"),
    }
    if (manifest.get("source_asset_sha256s_complete") is not True
            or not isinstance(scope["source_asset_sha256s"], list) or not scope["source_asset_sha256s"]
            or any(not isinstance(value, str) or not HEX64.fullmatch(value)
                   for value in scope["source_asset_sha256s"])
            or scope["source_asset_sha256s"] != sorted(set(scope["source_asset_sha256s"]))
            or scope["stage"] not in ("8k", "32k")
            or not isinstance(scope["training_uses"], list) or not scope["training_uses"]
            or any(not isinstance(value, str) for value in scope["training_uses"])
            or scope["training_uses"] != sorted(set(scope["training_uses"]))
            or any(value not in SFT_TRAINING_USES for value in scope["training_uses"])):
        raise ValueError("packed source/use scope is missing or malformed")
    coverage = {
        "status": "COMPLETE_PACKED_ROSTER",
        "packed_record_count": counts["records"],
        "pack_records_sha256": record_entry["sha256"],
    }
    if release.get("scope") != scope or release.get("coverage") != coverage:
        raise ValueError("release scope/coverage differs from the exact packed manifest")

    gates = release.get("gates")
    if not isinstance(gates, dict) or set(gates) != REQUIRED_RELEASE_GATES:
        raise ValueError("SFT release requires the complete exact gate set")
    for name in sorted(REQUIRED_RELEASE_GATES):
        gate = gates[name]
        if (not isinstance(gate, dict) or gate.get("status") != "PASS"
                or gate.get("policy") != REQUIRED_POLICIES[name]
                or gate.get("input_identity_sha256") != identity_sha):
            raise ValueError("SFT release gate is absent, non-PASS, or bound to other inputs: " + name)
        ref = gate.get("evidence")
        if (not isinstance(ref, dict) or not isinstance(ref.get("path"), str)
                or len(ref["path"].encode("utf-8")) > MAX_EVIDENCE_PATH_BYTES
                or not isinstance(ref.get("sha256"), str) or not HEX64.fullmatch(ref["sha256"])):
            raise ValueError("SFT release gate lacks content-addressed evidence: " + name)
        evidence_path = _resolved_evidence_path(ref["path"], release_path.parent)
        evidence, evidence_sha = _read_json(evidence_path, max_bytes=MAX_EVIDENCE_BYTES,
                                           expected_sha256=ref["sha256"],
                                           expected_sha_error="SFT release gate evidence digest mismatch: " + name)
        if evidence_sha != ref["sha256"]:
            raise ValueError("SFT release gate evidence digest mismatch: " + name)
        if (not isinstance(evidence, dict)
                or evidence.get("schema_version") != GATE_EVIDENCE_SCHEMA
                or evidence.get("gate") != name or evidence.get("status") != "PASS"
                or evidence.get("policy") != REQUIRED_POLICIES[name]
                or evidence.get("input_identity_sha256") != identity_sha
                or evidence.get("selected_scope") != scope):
            raise ValueError("typed gate evidence is incomplete or out of scope: " + name)
        method = evidence.get("method")
        if (not isinstance(method, dict) or method.get("kind") not in {
                "full_population_deterministic", "full_population_source_verifier",
                "full_population_human_review"}
                or not isinstance(method.get("description"), str) or not method["description"].strip()
                or not isinstance(method.get("method_sha256"), str)
                or not HEX64.fullmatch(method["method_sha256"])):
            raise ValueError("gate evidence must declare a full-population method; sampling is not release evidence")
        population = evidence.get("population")
        if (not isinstance(population, dict)
                or population.get("input_identity_sha256") != identity_sha
                or type(population.get("record_count")) is not int
                or population["record_count"] != counts["records"]
                or population.get("population_sha256") != record_entry["sha256"]):
            raise ValueError("gate evidence population is not the exact packed selected scope: " + name)
        gate_coverage = evidence.get("coverage")
        if (not isinstance(gate_coverage, dict)
                or gate_coverage.get("status") != "COMPLETE_SELECTED_SCOPE"
                or type(gate_coverage.get("records_covered")) is not int
                or gate_coverage["records_covered"] != counts["records"]
                or gate_coverage.get("population_sha256") != record_entry["sha256"]
                or type(gate_coverage.get("unresolved_selected")) is not int
                or gate_coverage["unresolved_selected"] != 0
                or type(gate_coverage.get("held_out_unresolved")) is not int
                or gate_coverage["held_out_unresolved"] < 0
                or not isinstance(gate_coverage.get("held_out_scope_sha256"), str)
                or not HEX64.fullmatch(gate_coverage["held_out_scope_sha256"])):
            raise ValueError("gate evidence lacks complete selected-scope coverage or held-out accounting: " + name)
        if name in SEMANTIC_RELEASE_GATES:
            _validate_semantic_turn_coverage(
                gate_coverage, record_count=counts["records"],
                assistant_turn_count=assistant_turn_total, gate_name=name,
            )
            if method["kind"] not in {
                    "full_population_source_verifier", "full_population_human_review"}:
                raise ValueError("semantic gate requires a source verifier or full-population review: " + name)
        limitations = evidence.get("remaining_limitations")
        if (not isinstance(limitations, list) or not limitations
                or any(not isinstance(value, str) or not value.strip() for value in limitations)):
            raise ValueError("gate evidence must state remaining limitations: " + name)
        source_receipts = evidence.get("source_receipts")
        if not isinstance(source_receipts, list) or not source_receipts:
            raise ValueError("typed gate evidence lacks source receipts: " + name)
        if len(source_receipts) > MAX_SOURCE_RECEIPTS:
            raise ValueError("typed gate evidence exceeds source-receipt count budget: " + name)
        seen_sources = set()
        method_bound = False
        for source in source_receipts:
            if (not isinstance(source, dict) or not isinstance(source.get("path"), str)
                    or not isinstance(source.get("sha256"), str)
                    or len(source["path"].encode("utf-8")) > MAX_EVIDENCE_PATH_BYTES
                    or not HEX64.fullmatch(source["sha256"]) or source["path"] in seen_sources):
                raise ValueError("invalid/duplicate typed source receipt: " + name)
            seen_sources.add(source["path"])
            source_path = _resolved_evidence_path(source["path"], release_path.parent)
            source_evidence, source_digest = _read_json(source_path, max_bytes=MAX_EVIDENCE_BYTES,
                                                     expected_sha256=source["sha256"],
                                                     expected_sha_error="typed source receipt digest mismatch: " + name)
            if source_digest != source["sha256"]:
                raise ValueError("typed source receipt digest mismatch: " + name)
            if (not isinstance(source_evidence, dict)
                    or source_evidence.get("schema_version") != SOURCE_EVIDENCE_SCHEMA
                    or source_evidence.get("gate") != name
                    or source_evidence.get("status") != "PASS"
                    or source_evidence.get("policy") != REQUIRED_POLICIES[name]
                    or source_evidence.get("input_identity_sha256") != identity_sha
                    or source_evidence.get("selected_scope") != scope
                    or source_evidence.get("population_sha256") != record_entry["sha256"]
                    or source_evidence.get("coverage") != gate_coverage
                    or source_evidence.get("method") != method):
                raise ValueError("source receipt is not a typed, in-scope gate result: " + name)
            artifact = source_evidence.get("source_artifact")
            if (not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str)
                    or len(artifact["path"].encode("utf-8")) > MAX_EVIDENCE_PATH_BYTES
                    or not isinstance(artifact.get("sha256"), str)
                    or not HEX64.fullmatch(artifact["sha256"])):
                raise ValueError("typed source receipt lacks a source artifact: " + name)
            artifact_path = _resolved_evidence_path(artifact["path"], release_path.parent)
            if _hash_stable(artifact_path, max_bytes=MAX_EVIDENCE_ARTIFACT_BYTES)[0] != artifact["sha256"]:
                raise ValueError("underlying source artifact digest mismatch: " + name)
            method_bound = method_bound or method["method_sha256"] == artifact["sha256"]
        if not method_bound:
            raise ValueError("declared gate method is not bound to a typed source artifact: " + name)

    binding = release.get("blocker_registry")
    packed_binding = manifest.get("release_blocker_registry")
    if (not isinstance(binding, dict) or not isinstance(packed_binding, dict)
            or not isinstance(binding.get("path"), str)
            or len(binding["path"].encode("utf-8")) > MAX_EVIDENCE_PATH_BYTES
            or binding.get("sha256") != packed_binding.get("sha256")
            or not isinstance(binding.get("sha256"), str)
            or not HEX64.fullmatch(binding["sha256"])
            or binding.get("registry_id") != packed_binding.get("registry_id")
            or binding.get("source_output_sha256") != packed_binding.get("source_output_sha256")
            or packed_binding.get("status") != "PASS_NO_EXACT_BLOCKER_MATCH"
            or type(packed_binding.get("blocked_matches")) is not int
            or packed_binding["blocked_matches"] != 0
            or type(packed_binding.get("checked_records")) is not int
            or packed_binding["checked_records"] < counts["records"]):
        raise ValueError("SFT release is not bound to a clean blocker-registry packing pass")
    registry_path = _resolved_evidence_path(binding["path"], release_path.parent)
    registry = BlockerRegistry.load(registry_path, binding["sha256"])
    if (registry.registry_id != packed_binding.get("registry_id")
            or registry.source_output_sha256 != packed_binding.get("source_output_sha256")
            or input_identity.get("release_blocker_registry_sha256") != registry.sha256):
        raise ValueError("release registry identity differs from the pack-time frozen input")
    if registry.selector_kind == SOURCEBYTE_SELECTOR:
        if (binding.get("schema_version") != REGISTRY_SCHEMA_SOURCEBYTE
                or packed_binding.get("schema_version") != REGISTRY_SCHEMA_SOURCEBYTE):
            raise ValueError("source-byte blocker binding has the wrong schema version")
        for registry_field, identity_field in BlockerRegistry.SOURCEBYTE_IDENTITY_FIELDS.items():
            expected = getattr(registry, registry_field)
            if (packed_binding.get(registry_field) != expected
                    or binding.get(registry_field) != expected
                    or input_identity.get(identity_field) != expected):
                raise ValueError("source-byte blocker pins differ from the pack-time frozen input")
    else:
        v2_fields = set(BlockerRegistry.SOURCEBYTE_IDENTITY_FIELDS.values())
        # source_output_sha256 is shared with schema 1; only the additional
        # selector/recipe/implementation/review fields are schema-2-only here.
        v2_binding_fields = set(BlockerRegistry.SOURCEBYTE_IDENTITY_FIELDS) - {"source_output_sha256"}
        if (any(field in input_identity for field in v2_fields)
                or any(field in binding for field in v2_binding_fields)
                or any(field in packed_binding for field in v2_binding_fields)):
            raise ValueError("legacy blocker binding mixes source-byte fields")

    record_path = packed_manifest_path.parent / record_entry.get("path", "pack_records.jsonl")
    roster_digest = hashlib.sha256()
    roster_bytes = packed_count = packed_assistant_turns = 0
    with _StableOpen(record_path, MAX_PACK_ROSTER_BYTES) as (stream, before):
        while True:
            raw_line = stream.readline(MAX_LINE_BYTES + 1)
            if not raw_line:
                break
            if len(raw_line) > MAX_LINE_BYTES:
                raise ValueError("packed record roster line exceeds bounded size")
            roster_bytes += len(raw_line)
            if roster_bytes > MAX_PACK_ROSTER_BYTES:
                raise ValueError("packed record roster exceeds bounded size")
            roster_digest.update(raw_line)
            row = _loads(raw_line)
            ids = row.get("sample_ids") if isinstance(row, dict) else None
            turn_counts = row.get("assistant_turn_counts") if isinstance(row, dict) else None
            padding_only = row.get("padding_only") if isinstance(row, dict) else None
            if (not isinstance(ids, list) or not isinstance(turn_counts, list)
                    or len(ids) != len(turn_counts) or type(padding_only) is not bool):
                raise ValueError("invalid packed record roster row")
            if padding_only and (ids or turn_counts):
                raise ValueError("padding-only roster row carries sample targets")
            if not padding_only and not ids:
                raise ValueError("real packed roster row has no sample IDs")
            for sample_id, turn_count in zip(ids, turn_counts):
                if type(turn_count) is not int or turn_count <= 0:
                    raise ValueError("packed roster assistant-turn count is not a positive integer")
                registry.check_record({"sample_id": sample_id})
                packed_count += 1
                packed_assistant_turns += turn_count
        if (roster_bytes != before.st_size or roster_bytes != record_entry["bytes"]
                or roster_digest.hexdigest() != record_entry["sha256"]):
            raise ValueError("packed record roster changed or has a different digest")
    if packed_count != counts["records"]:
        raise ValueError("packed roster count differs from pack manifest")
    if packed_assistant_turns != assistant_turn_total:
        raise ValueError("packed roster assistant-turn sum differs from pack manifest")
    return {"status": "PASS", "packed_manifest_sha256": packed_sha,
            "registry_sha256": registry.sha256, "packed_records_rechecked": packed_count,
            "release_gates": sorted(REQUIRED_RELEASE_GATES)}

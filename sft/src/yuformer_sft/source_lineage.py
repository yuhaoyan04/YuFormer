"""Candidate exact source/policy lineage helper; stdlib-only, NOT_RUN."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat

SCHEMA = "yuformer-posttrain-lineage-v1"
MAX_SOURCE_FILE_BYTES = 2 << 20
MAX_SOURCE_TOTAL_BYTES = 32 << 20
HEX = frozenset("0123456789abcdef")

# Local Python implementation closure only. Runtime dependencies, binaries,
# tokenizer/source assets, and their versions stay as separately hashed inputs.
STAGE_FILES = {
    "source_prepare": (
        "sft/scripts/prepare_posttrain_corpus.py",
        "sft/src/yuformer_sft/asset_shards.py",
        "sft/src/yuformer_sft/global_corpus.py",
        "sft/src/yuformer_sft/__init__.py",
        "sft/src/yuformer_sft/governance.py",
        "sft/src/yuformer_sft/missing_context.py",
        "sft/src/yuformer_sft/data_contract.py",
        "sft/src/yuformer_sft/packing.py",
    ),
    "rl_source_prepare": (
        "rl/scripts/prepare_code_rewards.py",
        "sft/src/yuformer_sft/global_corpus.py",
        "rl/src/yuformer_rl/__init__.py",
        "rl/src/yuformer_rl/diagnostics.py",
        "rl/src/yuformer_rl/objectives.py",
        "rl/src/yuformer_rl/verifiers.py",
        "rl/src/yuformer_rl/python_sandbox.py",
        "sft/scripts/prepare_posttrain_corpus.py",
        "sft/src/yuformer_sft/__init__.py",
        "sft/src/yuformer_sft/governance.py",
        "sft/src/yuformer_sft/missing_context.py",
        "sft/src/yuformer_sft/data_contract.py",
        "sft/src/yuformer_sft/packing.py",
    ),
    "question_reservation": (
        "sft/scripts/build_question_reservations.py",
        "sft/src/yuformer_sft/__init__.py",
        "sft/src/yuformer_sft/question_reservation.py",
        "sft/src/yuformer_sft/governance.py",
        "sft/src/yuformer_sft/missing_context.py",
        "sft/src/yuformer_sft/data_contract.py",
        "sft/src/yuformer_sft/packing.py",
    ),
    "global_merge": (
        "sft/scripts/merge_posttrain_corpus.py",
        "sft/src/yuformer_sft/__init__.py",
        "sft/src/yuformer_sft/global_corpus.py",
        "sft/src/yuformer_sft/governance.py",
        "sft/src/yuformer_sft/missing_context.py",
        "sft/src/yuformer_sft/data_contract.py",
        "sft/src/yuformer_sft/packing.py",
        "sft/src/yuformer_sft/decontamination.py",
    ),
    "curation": (
        "sft/scripts/curate_posttrain_dataset.py",
        "sft/src/yuformer_sft/__init__.py",
        "sft/src/yuformer_sft/curation.py",
        "sft/src/yuformer_sft/governance.py",
        "sft/src/yuformer_sft/missing_context.py",
        "sft/src/yuformer_sft/data_contract.py",
        "sft/src/yuformer_sft/packing.py",
        "sft/src/yuformer_sft/question_reservation.py",
        "sft/src/yuformer_sft/decontamination.py",
        "sft/src/yuformer_sft/canonical_benchmarks.py",
        "sft/src/yuformer_sft/generation.py",
        "sft/src/yuformer_sft/tool_context.py",
        "sft/src/yuformer_sft/reward_sources.py",
    ),
    "candidate_audit": (
        "sft/scripts/audit_curated_candidates.py",
        "sft/src/yuformer_sft/__init__.py",
        "sft/src/yuformer_sft/curation.py",
        "sft/src/yuformer_sft/governance.py",
        "sft/src/yuformer_sft/missing_context.py",
        "sft/src/yuformer_sft/data_contract.py",
        "sft/src/yuformer_sft/packing.py",
        "sft/src/yuformer_sft/question_reservation.py",
        "sft/src/yuformer_sft/generation.py",
        "sft/src/yuformer_sft/tool_context.py",
        "sft/src/yuformer_sft/reward_sources.py",
    ),
    "scoped_candidate": (
        "sft/scripts/prepare_scoped_sft_candidate.py",
        "sft/src/yuformer_sft/__init__.py",
        "sft/src/yuformer_sft/release_gate.py",
        "sft/src/yuformer_sft/tool_context.py",
        "sft/src/yuformer_sft/data_contract.py",
        "sft/src/yuformer_sft/packing.py",
    ),
    "materialize": (
        "sft/scripts/materialize_curated_packs.py",
        "sft/src/yuformer_sft/__init__.py",
        "sft/src/yuformer_sft/curated_reader.py",
        "sft/src/yuformer_sft/offline_dataset.py",
        "sft/src/yuformer_sft/packing.py",
        "sft/src/yuformer_sft/data_contract.py",
        "sft/src/yuformer_sft/missing_context.py",
        "sft/src/yuformer_sft/release_gate.py",
        "sft/src/yuformer_sft/tool_context.py",
    ),
}
# Conservative invalidation: every data artifact binds the complete local
# pipeline implementation, so an ancestor producer change stales downstream
# candidates even when their direct consumer code is unchanged. This binds
# source identity only; trusted execution/input authority remains external.
PIPELINE_FILES = tuple(sorted(set().union(*STAGE_FILES.values())))
STAGE_FILES = {stage: PIPELINE_FILES for stage in STAGE_FILES}
# Infinity uses the same base adapter plus its dedicated variant wrapper.
# Keep this extra wrapper out of the legacy pipeline union so legacy stages do
# not acquire an unrelated source file. The SELF_PATH digest still changes, so
# old receipts must be rebuilt under the updated lineage implementation.
STAGE_FILES["infinity_source_prepare"] = tuple(sorted(set(STAGE_FILES["source_prepare"]) | {
    "sft/scripts/prepare_infinity_addon.py",
}))

STAGE_FILES["family_curation"] = tuple(sorted(set(PIPELINE_FILES) | {
    "tools/curate_posttrain_with_family_policy.py",
    "tools/posttrain_family_policy.py",
    "tools/manual_family_overlay.py",
    "tools/audit_all_posttrain_benchmarks.py",
    "tools/audit_science_benchmark_overlaps.py",
    "tools/review_posttrain_components.py",
    "tools/stream_jsonl_questions.py",
    "tools/prepare_science_benchmark_catalog.py",
    "sft/scripts/orchestrate_posttrain_cpu_pipeline.py",
}))
# A materialized family candidate retains its own policy stage. Its consumer
# closure includes the actual family implementation as well as the reader and
# packer; the legacy curation/scoped_candidate selectors stay explicit.
STAGE_FILES["materialize"] = tuple(sorted(set(STAGE_FILES["materialize"]) |
                                           set(STAGE_FILES["family_curation"])))

POLICY_IDS = {
    "source_prepare": "yuformer-source-adaptation-and-context-review-v1",
    "infinity_source_prepare": "yuformer-infinity-source-adaptation-v1",
    "rl_source_prepare": "yuformer-code-reward-review-and-literal-block-v1",
    "question_reservation": "yuformer-global-rl-task-reservation-v1",
    "global_merge": "yuformer-cross-source-split-dedup-quarantine-v1",
    "curation": "yuformer-candidate-scope-and-tool-recipe-v5",
    "family_curation": "yuformer-current-full-family-holds-candidate-v1",
    "candidate_audit": "yuformer-full-selected-pool-contract-audit-v1",
    "materialize": "yuformer-offline-pack-and-recipe-v5-v1",
    "scoped_candidate": "yuformer-explicit-scoped-subset-v2-v1",
}
SELF_PATH = "sft/src/yuformer_sft/source_lineage.py"
TOOL_CONTEXT_PATH = "sft/src/yuformer_sft/tool_context.py"
BINDING_KEYS = frozenset({
    "schema_version", "stage", "policy_id", "policy_sha256",
    "implementation_files", "implementation_sha256", "input_bindings",
    "upstream_statuses", "binding_sha256",
})


class LineageError(ValueError):
    pass


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _hex64(value):
    return (isinstance(value, str) and len(value) == 64
            and all(char in HEX for char in value))


def _stat_key(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _same_stat(left, right):
    return _stat_key(left) == _stat_key(right)


def _directory_key(info):
    # Unrelated sibling entries can change directory times/link counts.
    # Pin the directory inode/type; retain complete stat checks for source leaves.
    return (info.st_dev, info.st_ino, info.st_mode)


def _open_directory_chain(directory: Path):
    """Open every absolute path component with O_NOFOLLOW|O_DIRECTORY."""
    directory = Path(directory)
    if not directory.is_absolute() or ".." in directory.parts:
        raise LineageError("source directory must be normalized and absolute")
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise LineageError("source traversal requires O_DIRECTORY and O_NOFOLLOW")
    fds = [os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)]
    links = []
    try:
        for part in directory.parts[1:]:
            fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                         dir_fd=fds[-1])
            info = os.fstat(fd)
            named = os.stat(part, dir_fd=fds[-1], follow_symlinks=False)
            if (not stat.S_ISDIR(info.st_mode) or not stat.S_ISDIR(named.st_mode)
                    or _directory_key(info) != _directory_key(named)):
                os.close(fd)
                raise LineageError("source parent directory changed or is not a directory")
            fds.append(fd)
            links.append((len(fds) - 2, part, len(fds) - 1, _directory_key(info)))
        return fds, links
    except BaseException:
        for fd in reversed(fds):
            try:
                os.close(fd)
            except OSError:
                pass
        raise


def _verify_directory_chain(fds, links):
    for parent_index, name, child_index, identity in links:
        named = os.stat(name, dir_fd=fds[parent_index], follow_symlinks=False)
        opened = os.fstat(fds[child_index])
        if (not stat.S_ISDIR(named.st_mode) or not stat.S_ISDIR(opened.st_mode)
                or _directory_key(named) != identity
                or _directory_key(opened) != identity):
            raise LineageError("source parent directory identity changed")


def _read_exact_source(root: Path, relative: str, *, max_bytes: int) -> bytes:
    if (not isinstance(relative, str) or relative.startswith("/")
            or ".." in Path(relative).parts or str(Path(relative)) != relative
            or not relative or relative == "."):
        raise LineageError("invalid relative source path")
    parts = Path(relative).parts
    if any(part in ("", ".", "..") for part in parts):
        raise LineageError("invalid source path component")
    parent = Path(root)
    for part in parts[:-1]:
        parent /= part
    fds, links = _open_directory_chain(parent)
    leaf_fd = None
    try:
        parent_fd = fds[-1]
        leaf = parts[-1]
        before_path = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
        if (not stat.S_ISREG(before_path.st_mode) or before_path.st_size < 0
                or before_path.st_size > min(MAX_SOURCE_FILE_BYTES, max_bytes)):
            raise LineageError("source extent exceeds per-file or remaining aggregate cap")
        fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
                     dir_fd=parent_fd)
        leaf_fd = fd
        before_fd = os.fstat(fd)
        if not stat.S_ISREG(before_fd.st_mode) or not _same_stat(before_fd, before_path):
            raise LineageError("source changed between lstat and open")
        admitted_size = before_fd.st_size
        parts_out = []
        left = admitted_size
        while left:
            block = os.read(fd, min(left, 65536))
            if not block:
                raise LineageError("short source read")
            parts_out.append(block)
            left -= len(block)
        after_fd = os.fstat(fd)
        after_path = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
        _verify_directory_chain(fds, links)
        if not _same_stat(after_fd, before_fd) or not _same_stat(after_path, before_fd):
            raise LineageError("source changed while reading")
        return b"".join(parts_out)
    finally:
        if leaf_fd is not None:
            os.close(leaf_fd)
        for fd in reversed(fds):
            os.close(fd)


def implementation_closure(root, stage):
    """Hash the fixed full local pipeline source set once per stage run."""
    if stage not in STAGE_FILES:
        raise LineageError("unknown lineage stage")
    root = Path(root)
    if not root.is_absolute():
        raise LineageError("repository root must be absolute")
    paths = tuple(sorted(set(STAGE_FILES[stage]) | {SELF_PATH}))
    files = {}
    total = 0
    for relative in paths:
        # Pass the remaining budget into the stable reader: its admitted lstat
        # extent must fit before the first content byte is read.
        remaining = MAX_SOURCE_TOTAL_BYTES - total
        raw = _read_exact_source(root, relative, max_bytes=remaining)
        total += len(raw)
        files[relative] = hashlib.sha256(raw).hexdigest()
    policy_id = POLICY_IDS[stage]
    policy_sha = _digest({"schema_version": SCHEMA, "stage": stage,
                          "policy_id": policy_id})
    implementation_sha = _digest({"schema_version": SCHEMA, "stage": stage,
                                  "policy_sha256": policy_sha, "files": files})
    return {"policy_id": policy_id, "policy_sha256": policy_sha,
            "implementation_files": files,
            "implementation_sha256": implementation_sha}


def _normalize_refs(refs, *, upstream):
    if not isinstance(refs, (list, tuple)):
        raise LineageError("lineage references must be a list")
    expected = ({"stage", "artifact_id", "path", "status_sha256", "lineage_sha256"} if upstream
                else {"name", "sha256"})
    rows = []
    for row in refs:
        if not isinstance(row, dict) or set(row) != expected:
            raise LineageError("lineage reference has missing or unknown fields")
        if upstream:
            if (not isinstance(row["stage"], str) or not row["stage"]
                    or not isinstance(row["artifact_id"], str) or not row["artifact_id"]
                    or not isinstance(row["path"], str) or not row["path"]
                    or row["path"] == "." or row["path"].startswith("/")
                    or ".." in Path(row["path"]).parts
                    or str(Path(row["path"])) != row["path"]
                    or not _hex64(row["status_sha256"])
                    or not _hex64(row["lineage_sha256"])):
                raise LineageError("invalid upstream status binding")
        elif (not isinstance(row["name"], str) or not row["name"]
              or not _hex64(row["sha256"])):
            raise LineageError("invalid external input binding")
        rows.append(dict(row))
    key = "stage" if upstream else "name"
    rows.sort(key=lambda item: (item[key], item.get("artifact_id", ""), item.get("path", ""),
                               item.get("status_sha256", item.get("sha256", ""))))
    uniqueness = ({(row["stage"], row["artifact_id"]) for row in rows} if upstream
                  else {row[key] for row in rows})
    if len(uniqueness) != len(rows):
        raise LineageError("duplicate lineage reference")
    return rows


def make_binding(root, stage, *, input_bindings=(), upstream_statuses=()):
    closure = implementation_closure(root, stage)
    return make_binding_from_closure(stage, closure,
                                     input_bindings=input_bindings,
                                     upstream_statuses=upstream_statuses)


def make_binding_from_closure(stage, closure, *, input_bindings=(), upstream_statuses=()):
    """Create a receipt from the already captured start/end-checked closure."""
    if stage not in STAGE_FILES or not isinstance(closure, dict):
        raise LineageError("invalid stage closure")
    expected_fields = {"policy_id", "policy_sha256", "implementation_files", "implementation_sha256"}
    if set(closure) != expected_fields:
        raise LineageError("invalid closure shape")
    if (closure.get("policy_id") != POLICY_IDS[stage]
            or not _hex64(closure.get("policy_sha256"))
            or not isinstance(closure.get("implementation_files"), dict)
            or not _hex64(closure.get("implementation_sha256"))):
        raise LineageError("invalid closure fields")
    if set(closure["implementation_files"]) != (set(STAGE_FILES[stage]) | {SELF_PATH}):
        raise LineageError("implementation closure has incomplete/extra source paths")
    if any(not _hex64(value) for value in closure["implementation_files"].values()):
        raise LineageError("implementation source map has an invalid file hash")
    expected_policy = _digest({"schema_version": SCHEMA, "stage": stage,
                               "policy_id": POLICY_IDS[stage]})
    expected_implementation = _digest({"schema_version": SCHEMA, "stage": stage,
                                       "policy_sha256": expected_policy,
                                       "files": closure["implementation_files"]})
    if (closure["policy_sha256"] != expected_policy
            or closure["implementation_sha256"] != expected_implementation):
        raise LineageError("supplied source closure digest is not canonical")
    binding = {
        "schema_version": SCHEMA,
        "stage": stage,
        **closure,
        "input_bindings": _normalize_refs(input_bindings, upstream=False),
        "upstream_statuses": _normalize_refs(upstream_statuses, upstream=True),
    }
    binding["binding_sha256"] = _digest(binding)
    return binding


def validate_binding(root, binding, *, expected_stage,
                     expected_inputs, expected_upstream):
    """Consumer check: source map is recomputed locally, never caller-trusted."""
    if not isinstance(binding, dict) or set(binding) != BINDING_KEYS:
        raise LineageError("missing, legacy, or unknown lineage fields")
    if binding.get("schema_version") != SCHEMA or binding.get("stage") != expected_stage:
        raise LineageError("lineage schema/stage mismatch")
    if not _hex64(binding.get("binding_sha256")):
        raise LineageError("lineage digest is missing")
    unsigned = {key: value for key, value in binding.items() if key != "binding_sha256"}
    if _digest(unsigned) != binding["binding_sha256"]:
        raise LineageError("lineage digest mismatch")
    current = implementation_closure(root, expected_stage)
    if any(binding.get(key) != value for key, value in current.items()):
        raise LineageError("source implementation/policy closure mismatch")
    if binding["input_bindings"] != _normalize_refs(expected_inputs, upstream=False):
        raise LineageError("external input pins are incomplete or differ")
    if binding["upstream_statuses"] != _normalize_refs(expected_upstream, upstream=True):
        raise LineageError("upstream lineage is incomplete or differs")
    return binding["binding_sha256"]


def assert_unchanged(root, stage, before):
    """Run once at receipt publication; do not call from a record loop."""
    current = implementation_closure(root, stage)
    if current != before:
        raise LineageError("source closure changed during stage execution")
    return current


def validate_materialized_recipe(input_identity, current_binding, expected_recipe_binding):
    """Keep canonical recipe-spec identity separate from implementation SHA."""
    if (not isinstance(input_identity, dict)
            or not isinstance(current_binding, dict)
            or not isinstance(expected_recipe_binding, dict)):
        raise LineageError("packed identity lacks a typed tool recipe")
    if input_identity.get("record_to_messages_recipe") != expected_recipe_binding:
        raise LineageError("packed manifest has a stale or unknown recipe specification")
    tool_sha = current_binding.get("implementation_files", {}).get(TOOL_CONTEXT_PATH)
    if (not _hex64(tool_sha)
            or input_identity.get("record_to_messages_recipe_implementation_sha256") != tool_sha):
        raise LineageError("tool recipe implementation SHA is absent or differs from the current source closure")


def add_lineage(root, stage, status, start_closure, *, input_bindings=(), upstream_statuses=()):
    """Attach a stage receipt only after a matching end-of-stage source scan."""
    end = assert_unchanged(root, stage, start_closure)
    status["lineage"] = make_binding_from_closure(
        stage, end, input_bindings=input_bindings, upstream_statuses=upstream_statuses)
    return status


def validate_embedded(root, status, *, expected_stage):
    """Validate a current source closure and canonical receipt digest.

    This detects stale code/receipt edits; it is a hash binding, not a signature
    or independent proof that a producer's claims are true.
    """
    if not isinstance(status, dict) or not isinstance(status.get("lineage"), dict):
        raise LineageError("legacy status lacks required source lineage")
    binding = status["lineage"]
    validate_binding_current(root, binding, expected_stage=expected_stage)
    return binding


def status_upstream_digest(stage, artifact_id, path, status_sha256, status):
    """Bind a parent status digest computed from the exact parsed bytes."""
    binding = status.get("lineage") if isinstance(status, dict) else None
    if (not isinstance(binding, dict) or not _hex64(binding.get("binding_sha256"))
            or not _hex64(status_sha256)):
        raise LineageError("parent status lacks a stable raw digest/current lineage")
    return {"stage": stage, "artifact_id": artifact_id, "path": path,
            "status_sha256": status_sha256,
            "lineage_sha256": binding["binding_sha256"]}


def status_upstream(stage, artifact_id, path, status_bytes, status):
    """Make a direct parent ref from bytes actually read by this consumer."""
    return status_upstream_digest(stage, artifact_id, path,
                                  hashlib.sha256(status_bytes).hexdigest(), status)


def validate_binding_current(root, binding, *, expected_stage):
    """Recheck current local code and binding digest where original inputs are unavailable."""
    if not isinstance(binding, dict) or set(binding) != BINDING_KEYS:
        raise LineageError("missing, legacy, or unknown lineage fields")
    if binding.get("schema_version") != SCHEMA or binding.get("stage") != expected_stage:
        raise LineageError("lineage schema/stage mismatch")
    unsigned = {key:value for key,value in binding.items() if key != "binding_sha256"}
    if not _hex64(binding.get("binding_sha256")) or _digest(unsigned) != binding["binding_sha256"]:
        raise LineageError("lineage digest mismatch")
    current=implementation_closure(root, expected_stage)
    if any(binding.get(key) != value for key,value in current.items()):
        raise LineageError("source implementation/policy closure mismatch")
    if binding["input_bindings"] != _normalize_refs(binding.get("input_bindings"), upstream=False):
        raise LineageError("noncanonical external input references")
    if binding["upstream_statuses"] != _normalize_refs(binding.get("upstream_statuses"), upstream=True):
        raise LineageError("noncanonical upstream references")
    return binding["binding_sha256"]


def validate_candidate_audit(root, audit, *, candidate, candidate_status_sha256,
                             candidate_stage, tokenizer_sha256,
                             reservation=None, reservation_status_sha256=None):
    """Check audit qualification and exact parsed input bindings at a consumer.

    This validates hash/contract consistency, not independent execution or
    source/license authority. Actual inputs still require root-owned locks.
    """
    if candidate_stage not in ("curation", "scoped_candidate", "family_curation"):
        raise LineageError("candidate audit stage selector is unsupported")
    if not _hex64(candidate_status_sha256) or not _hex64(tokenizer_sha256):
        raise LineageError("candidate audit input digest is invalid")
    if not isinstance(audit, dict) or audit.get("status") != "PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE":
        raise LineageError("candidate audit status is not PASS")
    if audit.get("candidate_lineage_stage") != candidate_stage:
        raise LineageError("candidate audit stage differs from invocation pin")
    candidate_binding = validate_embedded(root, candidate, expected_stage=candidate_stage)
    binding = validate_embedded(root, audit, expected_stage="candidate_audit")
    if audit.get("curation_status_sha256") != candidate_status_sha256:
        raise LineageError("candidate audit status digest differs from supplied candidate")
    if (candidate.get("tokenizer_sha256") != tokenizer_sha256
            or audit.get("tokenizer_sha256") != tokenizer_sha256
            or not any(row["name"] == "tokenizer" and row["sha256"] == tokenizer_sha256
                       for row in binding["input_bindings"])):
        raise LineageError("candidate audit tokenizer differs from supplied candidate")

    def exact_parent(artifact_id, stage, status_sha, parent_binding):
        refs = [row for row in binding["upstream_statuses"] if row["artifact_id"] == artifact_id]
        if (len(refs) != 1 or refs[0]["stage"] != stage
                or refs[0]["status_sha256"] != status_sha
                or refs[0]["lineage_sha256"] != parent_binding["binding_sha256"]):
            raise LineageError("candidate audit upstream binding differs: " + artifact_id)

    exact_parent("candidate", candidate_stage, candidate_status_sha256, candidate_binding)
    if (reservation is None) != (reservation_status_sha256 is None):
        raise LineageError("reservation status and digest must be supplied together")
    if reservation is not None:
        if not _hex64(reservation_status_sha256):
            raise LineageError("reservation status digest is invalid")
        roster_binding = validate_embedded(root, reservation, expected_stage="question_reservation")
        if (reservation.get("status") != "PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE"
                or audit.get("reservation_roster_status_sha256") != reservation_status_sha256):
            raise LineageError("candidate audit reservation status differs from supplied roster")
        exact_parent("reservation", "question_reservation", reservation_status_sha256, roster_binding)
    return binding

"""Portable synthetic regressions for source-lineage and audit contracts.

These fixtures bind temporary synthetic source trees. They do not issue or
imply data, semantic-review, or training-release approval.
"""
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from yuformer_sft import source_lineage as lineage


def _synthetic_root(tmp_path, *stages):
    root = tmp_path / "repo"
    root.mkdir()
    relative_paths = {lineage.SELF_PATH}
    for stage in stages:
        relative_paths.update(lineage.STAGE_FILES[stage])
    helper_bytes = Path(lineage.__file__).read_bytes()
    for relative in sorted(relative_paths):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(helper_bytes if relative == lineage.SELF_PATH
                         else ("synthetic implementation: " + relative).encode())
    return root


def _bind(root, stage, status, *, inputs=(), parents=()):
    lineage.add_lineage(root, stage, status, lineage.implementation_closure(root, stage),
                        input_bindings=inputs, upstream_statuses=parents)
    return status, lineage._canonical(status)


def _audit_fixture(tmp_path):
    root = _synthetic_root(tmp_path, "curation", "candidate_audit", "question_reservation")
    token_sha = "a" * 64
    candidate, candidate_raw = _bind(root, "curation", {
        "status": "CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE",
        "tokenizer_sha256": token_sha,
    })
    roster, roster_raw = _bind(root, "question_reservation", {
        "status": "PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE",
    })
    candidate_sha = hashlib.sha256(candidate_raw).hexdigest()
    roster_sha = hashlib.sha256(roster_raw).hexdigest()
    parents = [
        lineage.status_upstream("curation", "candidate", "synthetic/candidate.json",
                                candidate_raw, candidate),
        lineage.status_upstream("question_reservation", "reservation", "synthetic/roster.json",
                                roster_raw, roster),
    ]
    audit, _ = _bind(root, "candidate_audit", {
        "status": "PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE",
        "candidate_lineage_stage": "curation",
        "curation_status_sha256": candidate_sha,
        "reservation_roster_status_sha256": roster_sha,
        "tokenizer_sha256": token_sha,
    }, inputs=[{"name": "schema", "sha256": "b" * 64},
               {"name": "tokenizer", "sha256": token_sha}], parents=parents)
    kwargs = {
        "candidate": candidate,
        "candidate_status_sha256": candidate_sha,
        "candidate_stage": "curation",
        "tokenizer_sha256": token_sha,
        "reservation": roster,
        "reservation_status_sha256": roster_sha,
    }
    return root, audit, kwargs


def _rehash_binding(status):
    binding = status["lineage"]
    binding["binding_sha256"] = lineage._digest(
        {key: value for key, value in binding.items() if key != "binding_sha256"})


def test_materialize_binding_stales_after_ancestor_implementation_changes(tmp_path):
    root = _synthetic_root(tmp_path, "materialize")
    binding = lineage.make_binding(root, "materialize")
    ancestor = root / "sft/scripts/prepare_posttrain_corpus.py"
    ancestor.write_bytes(b"synthetic changed ancestor")
    with pytest.raises(lineage.LineageError):
        lineage.validate_binding_current(root, binding, expected_stage="materialize")


def test_sibling_addition_and_directory_mtime_do_not_change_leaf_identity(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    leaf = root / "pkg/source.py"
    leaf.write_bytes(b"stable synthetic source\\n")
    real_read = os.read
    mutated = False

    def add_siblings(fd, size):
        nonlocal mutated
        if not mutated:
            mutated = True
            (root / "unrelated").write_bytes(b"x")
            (root / "pkg/unrelated").write_bytes(b"y")
            info = (root / "pkg").stat()
            os.utime(root / "pkg", ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
        return real_read(fd, size)

    with patch.object(lineage.os, "read", side_effect=add_siblings):
        assert lineage._read_exact_source(root, "pkg/source.py", max_bytes=128) == b"stable synthetic source\\n"


def test_leaf_change_during_source_read_is_rejected(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    leaf = root / "source.py"
    leaf.write_bytes(b"before")
    real_read = os.read
    changed = False

    def mutate_after_read(fd, size):
        nonlocal changed
        data = real_read(fd, size)
        if not changed:
            changed = True
            leaf.write_bytes(b"after")
        return data

    with patch.object(lineage.os, "read", side_effect=mutate_after_read):
        with pytest.raises(lineage.LineageError):
            lineage._read_exact_source(root, "source.py", max_bytes=128)


def test_forged_closure_digest_is_rejected_before_binding(tmp_path):
    root = _synthetic_root(tmp_path, "curation")
    closure = lineage.implementation_closure(root, "curation")
    forged = dict(closure)
    forged["implementation_sha256"] = "0" * 64
    with pytest.raises(lineage.LineageError):
        lineage.make_binding_from_closure("curation", forged)


def test_intermediate_directory_symlink_is_rejected(tmp_path):
    root = tmp_path / "repo"
    real = root / "real"
    real.mkdir(parents=True)
    (real / "source.py").write_bytes(b"synthetic source\\n")
    (root / "pkg").mkdir()
    (root / "pkg/source.py").write_bytes(b"original\\n")
    (root / "pkg/source.py").unlink()
    (root / "pkg").rmdir()
    (root / "pkg").symlink_to(real, target_is_directory=True)
    with pytest.raises((OSError, lineage.LineageError)):
        lineage._read_exact_source(root, "pkg/source.py", max_bytes=128)


def test_replaced_ancestor_component_during_read_is_rejected(tmp_path):
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "source.py").write_bytes(b"synthetic source\\n")
    moved = root / "pkg-moved"
    real_read = os.read
    replaced = False

    def replace_component(fd, size):
        nonlocal replaced
        if not replaced:
            replaced = True
            pkg.rename(moved)
            pkg.symlink_to(moved, target_is_directory=True)
        return real_read(fd, size)

    with patch.object(lineage.os, "read", side_effect=replace_component):
        with pytest.raises((OSError, lineage.LineageError)):
            lineage._read_exact_source(root, "pkg/source.py", max_bytes=128)


def test_candidate_audit_accepts_only_pinned_stage_parent_digests_and_tokenizer(tmp_path):
    root, audit, kwargs = _audit_fixture(tmp_path)
    assert lineage.validate_candidate_audit(root, audit, **kwargs) == audit["lineage"]


def test_candidate_audit_rejects_invocation_stage_mismatch(tmp_path):
    root, audit, kwargs = _audit_fixture(tmp_path)
    kwargs["candidate_stage"] = "scoped_candidate"
    with pytest.raises(lineage.LineageError, match="stage differs"):
        lineage.validate_candidate_audit(root, audit, **kwargs)


def test_candidate_audit_rejects_changed_raw_parent_status_digest(tmp_path):
    root, audit, kwargs = _audit_fixture(tmp_path)
    for reference in audit["lineage"]["upstream_statuses"]:
        if reference["artifact_id"] == "candidate":
            reference["status_sha256"] = "f" * 64
    _rehash_binding(audit)
    with pytest.raises(lineage.LineageError, match="upstream binding differs: candidate"):
        lineage.validate_candidate_audit(root, audit, **kwargs)


def test_candidate_audit_rejects_changed_roster_lineage_parent_digest(tmp_path):
    root, audit, kwargs = _audit_fixture(tmp_path)
    for reference in audit["lineage"]["upstream_statuses"]:
        if reference["artifact_id"] == "reservation":
            reference["lineage_sha256"] = "f" * 64
    _rehash_binding(audit)
    with pytest.raises(lineage.LineageError, match="upstream binding differs: reservation"):
        lineage.validate_candidate_audit(root, audit, **kwargs)


def test_candidate_audit_rejects_changed_top_level_roster_digest(tmp_path):
    root, audit, kwargs = _audit_fixture(tmp_path)
    audit["reservation_roster_status_sha256"] = "f" * 64
    with pytest.raises(lineage.LineageError, match="reservation status differs"):
        lineage.validate_candidate_audit(root, audit, **kwargs)


def test_candidate_audit_rejects_tokenizer_binding_mismatch(tmp_path):
    root, audit, kwargs = _audit_fixture(tmp_path)
    for reference in audit["lineage"]["input_bindings"]:
        if reference["name"] == "tokenizer":
            reference["sha256"] = "f" * 64
    _rehash_binding(audit)
    with pytest.raises(lineage.LineageError, match="audit tokenizer"):
        lineage.validate_candidate_audit(root, audit, **kwargs)


def test_candidate_audit_rejects_reordered_noncanonical_parent_references(tmp_path):
    root, audit, kwargs = _audit_fixture(tmp_path)
    audit["lineage"]["input_bindings"].reverse()
    _rehash_binding(audit)
    with pytest.raises(lineage.LineageError, match="noncanonical"):
        lineage.validate_embedded(root, audit, expected_stage="candidate_audit")

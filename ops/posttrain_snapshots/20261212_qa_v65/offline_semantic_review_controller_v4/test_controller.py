"""Synthetic-only tests; intentionally not executed during source preparation."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import controller as c


def _sha(text: bytes) -> str:
    return hashlib.sha256(text).hexdigest()


def _projection_bytes(projection, *, compact=True):
    if compact:
        return json.dumps(projection, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return (json.dumps(projection, ensure_ascii=False, sort_keys=False, indent=2) + "\n").encode()


def _projection(contract, *, index=1, filename="synthetic-1.json", content="A🧪e\u0301 MORE"):
    p = {
        "schema": contract.PROJECTION_SCHEMA,
        "file_index": index,
        "filename": filename,
        "sample_id": f"synthetic-sample-{index}",
        "scope": "synthetic/train",
        "source_id": "synthetic/source",
        "stratum_id": "synthetic/stratum-a",
        "messages": [{"role": "user", "content": content}, {"role": "assistant", "content": "candidate answer"}],
    }
    return p


def _ticket(contract, projection, *, binding=None):
    digest = contract.projection_sha256(projection)
    return {
        "schema": c.TICKET_SCHEMA,
        "ticket_id": "synthetic-ticket-1",
        "projection_root": "/tmp",
        "proposal_path": str(c.OUTPUT_PARENT_ROOT / f"synthetic-proposals-{uuid.uuid4().hex}.json"),
        "proposal_bytes": 128,
        "proposal_sha256": "a" * 64,
        "output_bundle": str(c.OUTPUT_PARENT_ROOT / f"synthetic-bundle-{uuid.uuid4().hex}"),
        "contract_sha256": c.CONTRACT_SHA256,
        "projections": [{
            "file_index": projection["file_index"],
            "filename": projection["filename"],
            "path": f"/tmp/{projection['filename']}",
            "expected_bytes": len(_projection_bytes(projection)),
            "expected_file_sha256": _sha(_projection_bytes(projection)),
            "expected_projection_sha256": digest,
            "identity": {k: projection[k] for k in ("sample_id", "scope", "source_id", "stratum_id")},
            "stratum_binding": binding or {
                "mode": "root_approved_derivation",
                "approval_status": "ROOT_APPROVED",
                "evidence_sha256": "b" * 64,
                "producer_field_path": ["split"],
                "approval_id": "synthetic-approval",
                "derivation_id": "synthetic-split-to-stratum",
            },
        }],
    }


def _proposal(contract, projection, quote="MORE", *, message_index=0, role="user"):
    return {
        "schema": c.PROPOSAL_SCHEMA,
        "ticket_id": "synthetic-ticket-1",
        "reviews": [{
            "schema": c.PROPOSAL_SCHEMA,
            "file_index": projection["file_index"],
            "filename": projection["filename"],
            "projection_sha256": contract.projection_sha256(projection),
            "sample_id": projection["sample_id"],
            "scope": projection["scope"],
            "source_id": projection["source_id"],
            "stratum_id": projection["stratum_id"],
            "label": "candidate_correct",
            "structural_findings": [],
            "semantic_claims": [{
                "code": "synthetic_claim",
                "assessment": "supports_candidate",
                "evidence_quotes": [{"message_index": message_index, "role": role, "quote": quote}],
            }],
        }],
    }


def _prepare(contract, projection, proposal=None, *, ticket_override=None):
    ticket = ticket_override or _ticket(contract, projection)
    ticket_bytes = json.dumps(ticket, sort_keys=True, separators=(",", ":")).encode()
    ticket_sha = _sha(ticket_bytes)
    proposal = proposal or _proposal(contract, projection)
    bundle, reviews = c.prepare_review_bundle(
        ticket=ticket,
        ticket_sha256=ticket_sha,
        expected_ticket_sha256=ticket_sha,
        proposal_value=proposal,
        projection_values=[projection],
        contract=contract,
    )
    return bundle, reviews


def test_review_digest_is_passed_separately_from_canonical_projection():
    contract = c.load_contract(); p = _projection(contract)
    digest = contract.projection_sha256(p)
    proposal = _proposal(contract, p)
    ticket = _ticket(contract, p)
    tb = json.dumps(ticket, sort_keys=True, separators=(",", ":")).encode(); ts = _sha(tb)
    _, reviews = c.prepare_review_bundle(ticket=ticket, ticket_sha256=ts, expected_ticket_sha256=ts,
        proposal_value=proposal, projection_values=[p], contract=contract)
    assert "projection_sha256" not in p
    assert reviews["1"]["projection_sha256"] == digest
    assert reviews["1"]["schema"] == contract.SCHEMA


def test_more_is_ordinary_content_and_unicode_offsets_are_codepoints():
    contract = c.load_contract()
    p = _projection(contract)
    proposal = _proposal(contract, p, quote="🧪e\u0301")
    _, reviews = _prepare(contract, p, proposal)
    span = reviews["1"]["semantic_claims"][0]["evidence_spans"][0]
    assert (span["start_codepoint"], span["end_codepoint"]) == (1, 4)
    assert span["substring_sha256"] == _sha("🧪e\u0301".encode())
    p2 = _projection(contract, index=2, filename="synthetic-more.json", content="MORE")
    _, reviews2 = _prepare(contract, p2, _proposal(contract, p2, quote="MORE"))
    assert reviews2["2"]["semantic_claims"][0]["evidence_spans"][0]["start_codepoint"] == 0


def test_zero_occurrence_requires_human_review():
    contract = c.load_contract(); p = _projection(contract)
    with _expect(c.ReviewRequired, "REVIEW_REQUIRED_QUOTE_NOT_FOUND"):
        _prepare(contract, p, _proposal(contract, p, quote="not present"))


def test_duplicate_quote_requires_human_review_instead_of_occurrence_guess():
    contract = c.load_contract(); p = _projection(contract, content="same; same")
    with _expect(c.ReviewRequired, "REVIEW_REQUIRED_QUOTE_AMBIGUOUS"):
        _prepare(contract, p, _proposal(contract, p, quote="same"))


def test_wrong_role_and_wrong_projection_sha_fail_closed():
    contract = c.load_contract(); p = _projection(contract)
    with _expect(c.ControllerError, "EVIDENCE_ROLE_MISMATCH"):
        _prepare(contract, p, _proposal(contract, p, role="assistant"))
    proposal = _proposal(contract, p); proposal["reviews"][0]["projection_sha256"] = "0" * 64
    with _expect(c.ControllerError, "PROPOSAL_SHA_MISMATCH"):
        _prepare(contract, p, proposal)


def test_missing_or_unapproved_stratum_provenance_is_rejected():
    contract = c.load_contract(); p = _projection(contract); t = _ticket(contract, p)
    t["projections"][0].pop("stratum_binding")
    with _expect(c.ControllerError, "PROJECTION_TICKET_ENTRY_SHAPE"):
        c.validate_ticket(t, expected_ticket_sha256="c" * 64, ticket_sha256="c" * 64)
    t = _ticket(contract, p); t["projections"][0]["stratum_binding"]["approval_status"] = "UNBOUND"
    with _expect(c.ControllerError, "STRATUM_PROVENANCE_NOT_APPROVED"):
        c.validate_ticket(t, expected_ticket_sha256="c" * 64, ticket_sha256="c" * 64)


def test_unapproved_split_derivation_is_not_inferred_from_projection():
    contract = c.load_contract(); p = _projection(contract); t = _ticket(contract, p)
    t["projections"][0]["stratum_binding"] = {
        "mode": "producer_field", "approval_status": "ROOT_APPROVED",
        "evidence_sha256": "b" * 64, "producer_field_path": ["split"],
    }
    with _expect(c.ControllerError, "STRATUM_PROVENANCE_NOT_APPROVED"):
        t["projections"][0]["stratum_binding"]["approval_status"] = "NOT_APPROVED"
        c.validate_ticket(t, expected_ticket_sha256="c" * 64, ticket_sha256="c" * 64)


def test_paths_outside_private_output_root_are_rejected():
    contract = c.load_contract(); p = _projection(contract); ticket = _ticket(contract, p)
    ticket["proposal_path"] = "/tmp/outside-proposals.json"
    with _expect(c.ControllerError, "PRIVATE_OUTPUT_ROOT_REQUIRED"):
        c.validate_ticket(ticket, expected_ticket_sha256="c" * 64, ticket_sha256="c" * 64)
    ticket = _ticket(contract, p)
    ticket["output_bundle"] = "/tmp/outside-bundle"
    with _expect(c.ControllerError, "PRIVATE_OUTPUT_ROOT_REQUIRED"):
        c.validate_ticket(ticket, expected_ticket_sha256="c" * 64, ticket_sha256="c" * 64)


def test_projection_physical_snapshot_name_may_differ_from_logical_filename(monkeypatch, capsys):
    contract = c.load_contract()
    root, ticket_path, ticket_sha, output, failure_path = _cli_fixture(
        contract, disk_filename="row-1.projection.json")
    ticket = json.loads(ticket_path.read_bytes())
    entry = ticket["projections"][0]
    assert entry["filename"] == "synthetic-1.json"
    assert Path(entry["path"]).name == "row-1.projection.json"
    monkeypatch.setattr(c, "apply_guard", lambda: None)
    try:
        assert c.run_cli(["--ticket", str(ticket_path), "--expected-ticket-sha256", ticket_sha,
            "--failure-path", str(failure_path)]) == 0
        summary = json.loads(capsys.readouterr().out.strip())
        assert summary["publication_state"] == "PUBLISHED_DURABLE"
        assert (output / "bundle.json").is_file()
    finally:
        shutil.rmtree(root)


def test_wrong_logical_projection_filename_fails_object_binding():
    contract = c.load_contract(); p = _projection(contract); ticket = _ticket(contract, p)
    entry = ticket["projections"][0]
    entry["filename"] = "wrong-logical-name.json"
    entry["path"] = "/tmp/physical-snapshot.projection.json"
    with _expect(c.ControllerError, "PROJECTION_FILE_BINDING_MISMATCH"):
        _prepare(contract, p, _proposal(contract, p), ticket_override=ticket)


def test_outside_root_projection_rejected_even_with_matching_basename(tmp_path):
    contract = c.load_contract(); p = _projection(contract); ticket = _ticket(contract, p)
    allowed_root = tmp_path / "allowed"
    outside_root = tmp_path / "outside"
    allowed_root.mkdir(); outside_root.mkdir()
    ticket["projection_root"] = str(allowed_root)
    ticket["projections"][0]["path"] = str(outside_root / ticket["projections"][0]["filename"])
    with _expect(c.ControllerError, "PROJECTION_PATH_OUTSIDE_ROOT"):
        c.validate_ticket(ticket, expected_ticket_sha256="c" * 64, ticket_sha256="c" * 64)


def test_duplicate_logical_filename_is_rejected_even_for_distinct_physical_paths():
    contract = c.load_contract(); p = _projection(contract); ticket = _ticket(contract, p)
    duplicate = dict(ticket["projections"][0])
    duplicate.update({
        "file_index": 2,
        "path": "/tmp/second-physical-snapshot.projection.json",
        "identity": {"sample_id": "synthetic-sample-2", "scope": "synthetic/train",
            "source_id": "synthetic/source", "stratum_id": "synthetic/stratum-a"},
    })
    ticket["projections"].append(duplicate)
    with _expect(c.ControllerError, "PROJECTION_FILENAME_INVALID"):
        c.validate_ticket(ticket, expected_ticket_sha256="c" * 64, ticket_sha256="c" * 64)


def test_ticket_identity_and_projection_content_mismatch_is_rejected():
    contract = c.load_contract(); p = _projection(contract); t = _ticket(contract, p)
    t["projections"][0]["identity"]["source_id"] = "other/source"
    tb = json.dumps(t, sort_keys=True, separators=(",", ":")).encode(); ts = _sha(tb)
    with _expect(c.ControllerError, "PROJECTION_IDENTITY_MISMATCH"):
        c.prepare_review_bundle(ticket=t, ticket_sha256=ts, expected_ticket_sha256=ts,
            proposal_value=_proposal(contract, p), projection_values=[p], contract=contract)


def test_duplicate_sample_identity_across_scopes_is_rejected():
    contract = c.load_contract(); p1 = _projection(contract)
    p2 = _projection(contract, index=2, filename="synthetic-2.json")
    p2["sample_id"] = p1["sample_id"]
    p2["scope"] = "synthetic/validation"
    t = _ticket(contract, p1)
    entry = dict(t["projections"][0])
    entry.update({
        "file_index": 2,
        "filename": p2["filename"],
        "path": f"/tmp/{p2['filename']}",
        "expected_bytes": len(_projection_bytes(p2)),
        "expected_file_sha256": _sha(_projection_bytes(p2)),
        "expected_projection_sha256": contract.projection_sha256(p2),
        "identity": {k: p2[k] for k in ("sample_id", "scope", "source_id", "stratum_id")},
    })
    t["projections"].append(entry)
    proposals = _proposal(contract, p1)["reviews"] + _proposal(contract, p2)["reviews"]
    proposal_value = {"schema": c.PROPOSAL_SCHEMA, "ticket_id": t["ticket_id"], "reviews": proposals}
    tb = json.dumps(t, sort_keys=True, separators=(",", ":")).encode(); ts = _sha(tb)
    with _expect(c.ControllerError, "BATCH_SAMPLE_ID_DUPLICATE"):
        c.prepare_review_bundle(ticket=t, ticket_sha256=ts, expected_ticket_sha256=ts,
            proposal_value=proposal_value, projection_values=[p1, p2], contract=contract)


def test_bad_label_and_claim_without_spans_are_rejected_by_contract():
    contract = c.load_contract(); p = _projection(contract)
    proposal = _proposal(contract, p); proposal["reviews"][0]["label"] = "root_adjudicated"
    with _expect(contract.BindingError, "REVIEW_LABEL_INVALID"):
        _prepare(contract, p, proposal)
    proposal = _proposal(contract, p); proposal["reviews"][0]["semantic_claims"][0]["evidence_quotes"] = []
    with _expect(c.ControllerError, "PROPOSAL_CLAIM_QUOTES_REQUIRED"):
        _prepare(contract, p, proposal)


def test_ticket_projection_and_total_byte_budgets_fail_before_reads():
    contract = c.load_contract(); p = _projection(contract); t = _ticket(contract, p)
    t["projections"][0]["expected_bytes"] = c.MAX_PROJECTION_BYTES + 1
    with _expect(c.ControllerError, "PROJECTION_BYTES_INVALID"):
        c.validate_ticket(t, expected_ticket_sha256="c" * 64, ticket_sha256="c" * 64)
    t = _ticket(contract, p)
    template = t["projections"][0]
    t["projections"] = []
    for i in range(3):
        entry = dict(template)
        entry["file_index"] = i
        entry["filename"] = f"synthetic-{i}.json"
        entry["path"] = f"/tmp/synthetic-{i}.json"
        entry["expected_bytes"] = c.MAX_PROJECTION_BYTES
        entry["identity"] = {"sample_id": f"s{i}", "scope": "synthetic/train", "source_id": "src", "stratum_id": "str"}
        t["projections"].append(entry)
    with _expect(c.ControllerError, "PROJECTION_TOTAL_BUDGET_EXCEEDED"):
        c.validate_ticket(t, expected_ticket_sha256="c" * 64, ticket_sha256="c" * 64)


def test_strict_json_rejects_duplicate_keys_nonfinite_and_overflow():
    with _expect(c.ControllerError, "JSON_DUPLICATE_KEY"):
        c._strict_json(b'{"x":1,"x":2}', "synthetic")
    with _expect(c.ControllerError, "JSON_NONFINITE"):
        c._strict_json(b'{"x":NaN}', "synthetic")
    with _expect(c.ControllerError, "JSON_NONFINITE"):
        c._strict_json(b'{"x":1e309}', "synthetic")


def test_failure_capsule_keeps_only_allowlisted_keyerror_field():
    parent = Path(tempfile.mkdtemp(prefix="synthetic-failure-", dir=c.OUTPUT_PARENT_ROOT))
    try:
        safe = parent / "safe-failure.json"
        c._write_failure(safe, "binding_validation", KeyError("projection_sha256"), {"projection_bytes": 10})
        safe_data = json.loads(safe.read_text())
        assert safe_data["key_error_key"] == "projection_sha256"
        private = parent / "private-failure.json"
        c._write_failure(private, "binding_validation", KeyError("sample-secret-value"), {"projection_bytes": 10})
        private_data = json.loads(private.read_text())
        assert private_data["key_error_key"] is None
        assert "sample-secret-value" not in private.read_text()
    finally:
        shutil.rmtree(parent)


def test_output_is_not_published_if_binding_fails():
    contract = c.load_contract(); p = _projection(contract); ticket = _ticket(contract, p)
    proposal = _proposal(contract, p); proposal["reviews"][0]["projection_sha256"] = "d" * 64
    ticket["output_bundle"] = str(c.OUTPUT_PARENT_ROOT / f"synthetic-negative-{uuid.uuid4().hex}")
    output = Path(ticket["output_bundle"])
    tb = json.dumps(ticket, sort_keys=True, separators=(",", ":")).encode(); ts = _sha(tb)
    with _expect(c.ControllerError, "PROPOSAL_SHA_MISMATCH"):
        c.prepare_review_bundle(ticket=ticket, ticket_sha256=ts, expected_ticket_sha256=ts,
            proposal_value=proposal, projection_values=[p], contract=contract)
    assert not output.exists()


def test_raw_file_sha_is_distinct_from_canonical_projection_sha(monkeypatch, capsys):
    contract = c.load_contract()
    root, ticket_path, ticket_sha, output, failure_path = _cli_fixture(contract, compact_projection=False)
    ticket = json.loads(ticket_path.read_bytes())
    raw = Path(ticket["projections"][0]["path"]).read_bytes()
    projection = json.loads(raw)
    raw_sha = _sha(raw)
    canonical_sha = contract.projection_sha256(projection)
    assert raw_sha != canonical_sha
    assert ticket["projections"][0]["expected_file_sha256"] == raw_sha
    assert ticket["projections"][0]["expected_projection_sha256"] == canonical_sha
    monkeypatch.setattr(c, "apply_guard", lambda: None)
    try:
        assert c.run_cli(["--ticket", str(ticket_path), "--expected-ticket-sha256", ticket_sha, "--failure-path", str(failure_path)]) == 0
        result = json.loads(capsys.readouterr().out.strip())
        assert result["publication_state"] == "PUBLISHED_DURABLE"
        assert (output / "bundle.json").is_file()
    finally:
        shutil.rmtree(root)


def test_write_once_bundle_publishes_then_refuses_replacement():
    contract = c.load_contract(); p = _projection(contract); bundle, reviews = _prepare(contract, p)
    parent = Path(tempfile.mkdtemp(prefix="synthetic-publish-", dir=c.OUTPUT_PARENT_ROOT))
    final = parent / "candidate-bundle"
    try:
        method = c.publish_bundle_once(final, bundle, reviews)
        assert method == "rename_under_cooperative_flock"
        assert (final / "bundle.json").is_file()
        with _expect(c.ControllerError, "OUTPUT_ALREADY_EXISTS"):
            c.publish_bundle_once(final, bundle, reviews)
    finally:
        shutil.rmtree(parent)


def test_partial_write_failure_never_creates_final_bundle(monkeypatch):
    contract = c.load_contract(); p = _projection(contract); bundle, reviews = _prepare(contract, p)
    parent = Path(tempfile.mkdtemp(prefix="synthetic-partial-", dir=c.OUTPUT_PARENT_ROOT))
    final = parent / "failed-bundle"
    original = c._write_all
    def fail_after_partial(fd, payload):
        os_write = __import__("os").write
        os_write(fd, memoryview(payload)[:3])
        raise c.ControllerError("SYNTHETIC_PARTIAL_WRITE", "bundle_write")
    monkeypatch.setattr(c, "_write_all", fail_after_partial)
    with _expect(c.ControllerError, "SYNTHETIC_PARTIAL_WRITE"):
        c.publish_bundle_once(final, bundle, reviews)
    assert not final.exists()
    assert list(parent.glob(".failed-bundle.partial-*"))
    monkeypatch.setattr(c, "_write_all", original)
    shutil.rmtree(parent)


def test_parent_fsync_failure_reports_visible_bundle_and_unknown_durability(monkeypatch, capsys):
    contract = c.load_contract()
    root, ticket_path, ticket_sha, output, failure_path = _cli_fixture(contract)
    monkeypatch.setattr(c, "apply_guard", lambda: None)
    parent_st = output.parent.stat()
    original_fsync = c.os.fsync

    def fail_only_final_parent(fd):
        st = c.os.fstat(fd)
        if (st.st_dev, st.st_ino) == (parent_st.st_dev, parent_st.st_ino):
            raise OSError(5, "synthetic parent fsync failure")
        return original_fsync(fd)

    monkeypatch.setattr(c.os, "fsync", fail_only_final_parent)
    try:
        rc = c.run_cli(["--ticket", str(ticket_path), "--expected-ticket-sha256", ticket_sha, "--failure-path", str(failure_path)])
        assert rc == 1
        assert (output / "bundle.json").is_file()
        summary = json.loads(capsys.readouterr().out.strip())
        assert summary["status"] == "PUBLICATION_VISIBLE_DURABILITY_UNKNOWN"
        assert summary["publication_state"] == "PUBLISHED_DURABILITY_UNKNOWN"
        assert summary["final_path_may_be_visible"] is True
        assert summary["durability_confirmed"] is False
        capsule = json.loads(failure_path.read_bytes())
        assert capsule["status"] == "PUBLICATION_VISIBLE_DURABILITY_UNKNOWN"
        assert capsule["publication_state"] == "PUBLISHED_DURABILITY_UNKNOWN"
        assert capsule["final_path_may_be_visible"] is True
        assert capsule["durability_confirmed"] is False
    finally:
        monkeypatch.setattr(c.os, "fsync", original_fsync)
        shutil.rmtree(root)


def test_partial_input_read_failure_keeps_per_read_returned_byte_count(tmp_path, monkeypatch):
    path = tmp_path / "input.json"
    path.write_bytes(b"abcdef")
    real_read = c.os.read
    calls = 0
    def short_then_fail(fd, n):
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_read(fd, 2)
        raise OSError(5, "synthetic read failure")
    monkeypatch.setattr(c.os, "read", short_then_fail)
    counters = {"returned": 0}
    with _expect(c.ControllerError, "INPUT_READ_FAILED"):
        c._read_exact_once(path, 6, 64, "synthetic_read", returned_counter=counters, returned_counter_key="returned")
    assert counters["returned"] == 2


def test_postread_fstat_failure_keeps_all_returned_bytes(tmp_path, monkeypatch):
    path = tmp_path / "input.json"
    path.write_bytes(b"abcdef")
    real_fstat = c.os.fstat
    calls = 0
    def fail_postread_fstat(fd):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(5, "synthetic postread fstat failure")
        return real_fstat(fd)
    monkeypatch.setattr(c.os, "fstat", fail_postread_fstat)
    counters = {"returned": 0}
    with _expect(c.ControllerError, "INPUT_POSTREAD_STAT_FAILED"):
        c._read_exact_once(path, 6, 64, "synthetic_stat", returned_counter=counters, returned_counter_key="returned")
    assert counters["returned"] == 6


def test_ticket_symlink_ancestor_is_rejected_before_read(monkeypatch, capsys):
    outer = Path(tempfile.mkdtemp(prefix="synthetic-ticket-symlink-", dir=c.OUTPUT_PARENT_ROOT))
    target = outer / "target"
    target.mkdir()
    (target / "ticket.json").write_bytes(b"not a ticket")
    link = outer / "link"
    link.symlink_to(target, target_is_directory=True)
    failure = outer / "failure.json"
    monkeypatch.setattr(c, "apply_guard", lambda: None)
    try:
        rc = c.run_cli(["--ticket", str(link / "ticket.json"), "--expected-ticket-sha256", "0" * 64, "--failure-path", str(failure)])
        assert rc == 1
        summary = json.loads(capsys.readouterr().out.strip())
        assert summary["failure_code"] == "PATH_COMPONENT_SYMLINK"
        capsule = json.loads(failure.read_bytes())
        assert capsule["failure_code"] == "PATH_COMPONENT_SYMLINK"
        assert capsule["counters"]["ticket_bytes_returned"] == 0
    finally:
        shutil.rmtree(outer)


def _cli_fixture(contract, *, quote="MORE", compact_projection=True, disk_filename=None):
    root = Path(tempfile.mkdtemp(prefix="offline-semantic-synthetic-", dir=c.OUTPUT_PARENT_ROOT))
    projections_root = root / "projections"
    projections_root.mkdir(mode=0o700)
    projection = _projection(contract, content="MORE only in content")
    projection_bytes = _projection_bytes(projection, compact=compact_projection)
    projection_path = projections_root / (disk_filename or projection["filename"])
    _write_private(projection_path, projection_bytes)
    proposal = _proposal(contract, projection, quote=quote)
    proposal_raw = json.dumps(proposal, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    proposal_path = root / "proposals.json"
    _write_private(proposal_path, proposal_raw)
    ticket = _ticket(contract, projection)
    ticket["projection_root"] = str(projections_root)
    ticket["proposal_path"] = str(proposal_path)
    ticket["proposal_bytes"] = len(proposal_raw)
    ticket["proposal_sha256"] = _sha(proposal_raw)
    ticket["output_bundle"] = str(root / "bundle")
    ticket["projections"][0]["path"] = str(projection_path)
    ticket["projections"][0]["expected_bytes"] = len(projection_bytes)
    ticket["projections"][0]["expected_file_sha256"] = _sha(projection_bytes)
    ticket["projections"][0]["expected_projection_sha256"] = contract.projection_sha256(projection)
    ticket_raw = json.dumps(ticket, sort_keys=True, separators=(",", ":")).encode()
    ticket_path = root / "ticket.json"
    _write_private(ticket_path, ticket_raw)
    return root, ticket_path, _sha(ticket_raw), Path(ticket["output_bundle"]), root / "failure.json"


def _write_private(path, payload):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())


def test_cli_end_to_end_publishes_only_after_contract_pass(monkeypatch, capsys):
    contract = c.load_contract()
    root, ticket_path, ticket_sha, output, failure_path = _cli_fixture(contract)
    monkeypatch.setattr(c, "apply_guard", lambda: None)
    try:
        rc = c.run_cli(["--ticket", str(ticket_path), "--expected-ticket-sha256", ticket_sha, "--failure-path", str(failure_path)])
        assert rc == 0
        assert (output / "bundle.json").is_file()
        assert list(output.glob("review-*.json"))
        assert not failure_path.exists()
        summary = json.loads(capsys.readouterr().out.strip())
        assert summary["formal_release"] is False and summary["root_adjudication"] == "NOT_ISSUED"
    finally:
        shutil.rmtree(root)


def test_cli_quote_failure_writes_only_sanitized_capsule(monkeypatch, capsys):
    contract = c.load_contract()
    root, ticket_path, ticket_sha, output, failure_path = _cli_fixture(contract, quote="absent phrase")
    monkeypatch.setattr(c, "apply_guard", lambda: None)
    try:
        rc = c.run_cli(["--ticket", str(ticket_path), "--expected-ticket-sha256", ticket_sha, "--failure-path", str(failure_path)])
        assert rc == 1
        assert not output.exists()
        failure = json.loads(failure_path.read_text())
        assert failure["failure_code"] == "REVIEW_REQUIRED_QUOTE_NOT_FOUND"
        assert failure["quote_or_projection_content_included"] is False
        assert "absent phrase" not in failure_path.read_text()
        assert "synthetic-sample" not in failure_path.read_text()
        assert "FAILED_NO_BUNDLE" in capsys.readouterr().out
    finally:
        shutil.rmtree(root)


class _expect:
    def __init__(self, error_type, code): self.error_type, self.code = error_type, code
    def __enter__(self): return self
    def __exit__(self, exc_type, exc, tb):
        assert exc_type is not None and issubclass(exc_type, self.error_type)
        assert getattr(exc, "code", None) == self.code
        return True

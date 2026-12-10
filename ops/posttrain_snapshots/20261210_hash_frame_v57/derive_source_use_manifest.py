#!/usr/bin/env python3
"""Derive a source/use aggregate sidecar; never edits the packed manifest or issues gates."""
from __future__ import annotations
import argparse, hashlib, json, os, re, stat
from pathlib import Path

HEX64 = re.compile(r"^[0-9a-f]{64}$")
GATES = {
    "review": "no_unresolved_review_rows",
    "quarantine": "review_and_quarantine_rows_excluded",
    "teacher": "all_positive_teacher_targets_reviewed",
    "history_supervision": "all_supervised_assistant_turns_reviewed",
    "split_contamination": "all_input_split_and_component_review_passed",
    "use_rights": "all_selected_uses_and_licenses_cleared",
}
SCOPE_ORDER = ("8k/train", "8k/validation", "8k/test", "32k/train", "32k/validation", "32k/test")
GATE_REQUIREMENTS = {
    "review": "Full-roster row-level review decisions; unresolved_selected=0 bound to derived manifest and roster SHA.",
    "quarantine": "Full-roster quarantine membership and exclusion proof; every held/quarantined row accounted for.",
    "teacher": "Positive target provenance and teacher/version evidence at a scope sufficient for each selected positive target; source IDs alone do not qualify.",
    "history_supervision": "All supervised assistant turns reviewed against renderer/mask policy, bound to exact packed roster.",
    "split_contamination": "All selected input splits and upstream components checked against exact held-out scope; fuzzy/semantic claims require stated method and coverage.",
    "use_rights": "Exact selected source assets/components and intended use covered by publisher terms/authority evidence; conditional terms do not equal legal clearance.",
}
MAX_SMALL = 1 << 20
MAX_RIGHTS = 2 << 20
MAX_EVIDENCE = 1 << 20
MAX_EVIDENCE_TOTAL = 4 << 20
MAX_METADATA_TOTAL = 4 << 20
MAX_EVIDENCE_SOURCES = 16
SFT_TRAINING_USES = {"sft", "sft_math", "sft_code", "sft_bilingual"}

class AuditError(ValueError):
    pass

def _need(ok, code):
    if not ok:
        raise AuditError(code)

def _sha(b): return hashlib.sha256(b).hexdigest()

def _stable_read(pin, cap):
    _need(type(pin) is dict, "E_PIN_SHAPE")
    p = Path(pin["path"])
    _need(p.is_absolute() and type(pin.get("bytes")) is int and 0 <= pin["bytes"] <= cap, "E_PIN_LIMIT")
    _need(HEX64.fullmatch(str(pin.get("sha256", ""))) is not None, "E_PIN_SHA_SHAPE")
    _need(hasattr(os, "O_NOFOLLOW"), "E_NOFOLLOW_UNAVAILABLE")
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        path_before = os.stat(p, follow_symlinks=False)
        ident = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns, x.st_ctime_ns, x.st_mode, x.st_nlink)
        _need(stat.S_ISREG(before.st_mode) and before.st_size == pin["bytes"] and ident(before) == ident(path_before), "E_INPUT_STAT")
        chunks, n = [], 0
        while True:
            b = os.read(fd, min(1 << 20, cap + 1 - n))
            if not b: break
            n += len(b); _need(n <= cap and n <= pin["bytes"], "E_INPUT_GROWTH")
            chunks.append(b)
        after = os.fstat(fd); current = os.stat(p, follow_symlinks=False)
        _need(ident(before) == ident(after) == ident(current), "E_INPUT_CHANGED")
        raw = b"".join(chunks)
        _need(len(raw) == pin["bytes"] and _sha(raw) == pin["sha256"], "E_INPUT_SHA")
        return raw
    finally:
        os.close(fd)

def _tracked_read(plan, pin, cap):
    raw = _stable_read(pin, cap)
    plan["_metadata_read_bytes"] += len(raw)
    _need(plan["_metadata_read_bytes"] <= MAX_METADATA_TOTAL, "E_TOTAL_METADATA_CAP")
    return raw

def _json(plan, pin, cap):
    raw = _tracked_read(plan, pin, cap)
    return json.loads(raw.decode("utf-8", "strict"))

def _canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")

def _canonical_sha(value):
    return _sha(_canonical_json(value))

def _input_identity_sha(value):
    return _canonical_sha(value)

def _validate_gate_evidence(plan, scope, policy, ref, manifest_sha, scope_doc, roster_sha, records, budget, cache):
    _need(type(ref) is dict and Path(ref.get("path", "")).is_absolute() and type(ref.get("bytes")) is int and 0 < ref["bytes"] <= MAX_EVIDENCE and HEX64.fullmatch(str(ref.get("sha256", ""))), "E_GATE_REF_SHAPE")
    _need(ref.get("packed_manifest_sha256") == manifest_sha, "E_GATE_MANIFEST_BINDING")
    key = (ref["path"], ref["sha256"])
    if key not in cache:
        raw = _tracked_read(plan, ref, MAX_EVIDENCE); budget[0] += len(raw)
        _need(budget[0] <= MAX_EVIDENCE_TOTAL, "E_GATE_EVIDENCE_TOTAL_CAP")
        cache[key] = json.loads(raw.decode("utf-8", "strict"))
    ev = cache[key]
    _need(type(ev) is dict and ev.get("schema_version") == "yuformer-sft-release-gate-evidence-v1" and ev.get("gate") == policy[0] and ev.get("status") == "PASS" and ev.get("policy") == policy[1], "E_GATE_EVIDENCE_SCHEMA")
    _need(ev.get("selected_scope") == scope_doc and ev.get("input_identity_sha256") == scope_doc["input_identity_sha256"], "E_GATE_IDENTITY_BINDING")
    method = ev.get("method"); pop = ev.get("population"); coverage = ev.get("coverage")
    _need(type(method) is dict and method.get("kind") in {"full_population_deterministic", "full_population_source_verifier", "full_population_human_review"} and type(method.get("description")) is str and method["description"].strip() and HEX64.fullmatch(str(method.get("method_sha256", ""))), "E_GATE_METHOD")
    _need(type(pop) is dict and pop.get("input_identity_sha256") == scope_doc["input_identity_sha256"] and type(pop.get("record_count")) is int and pop["record_count"] == records and pop.get("population_sha256") == roster_sha, "E_GATE_POPULATION")
    _need(type(coverage) is dict and coverage.get("status") == "COMPLETE_SELECTED_SCOPE" and type(coverage.get("records_covered")) is int and coverage["records_covered"] == records and coverage.get("population_sha256") == roster_sha and type(coverage.get("unresolved_selected")) is int and coverage["unresolved_selected"] == 0 and type(coverage.get("held_out_unresolved")) is int and coverage["held_out_unresolved"] >= 0 and HEX64.fullmatch(str(coverage.get("held_out_scope_sha256", ""))), "E_GATE_COVERAGE")
    _need(type(ev.get("remaining_limitations")) is list and ev["remaining_limitations"] and all(type(x) is str and x.strip() for x in ev["remaining_limitations"]), "E_GATE_LIMITATIONS")
    sources = ev.get("source_receipts")
    _need(type(sources) is list and 0 < len(sources) <= MAX_EVIDENCE_SOURCES, "E_GATE_SOURCE_COUNT")
    bound_method = False; seen = set()
    for src in sources:
        _need(type(src) is dict and Path(src.get("path", "")).is_absolute() and type(src.get("bytes")) is int and 0 < src["bytes"] <= MAX_EVIDENCE and HEX64.fullmatch(str(src.get("sha256", ""))), "E_GATE_SOURCE_REF")
        skey = (src["path"], src["sha256"]); _need(skey not in seen, "E_GATE_SOURCE_DUPLICATE"); seen.add(skey)
        if skey not in cache:
            raw = _tracked_read(plan, src, MAX_EVIDENCE); budget[0] += len(raw)
            _need(budget[0] <= MAX_EVIDENCE_TOTAL, "E_GATE_EVIDENCE_TOTAL_CAP")
            cache[skey] = json.loads(raw.decode("utf-8", "strict"))
        source = cache[skey]
        _need(type(source) is dict and source.get("schema_version") == "yuformer-sft-gate-source-evidence-v1" and source.get("gate") == policy[0] and source.get("status") == "PASS" and source.get("policy") == policy[1] and source.get("input_identity_sha256") == scope_doc["input_identity_sha256"] and source.get("selected_scope") == scope_doc and source.get("population_sha256") == roster_sha and source.get("coverage") == coverage and source.get("method") == method, "E_GATE_SOURCE_BINDING")
        artifact = source.get("source_artifact")
        _need(type(artifact) is dict and type(artifact.get("path")) is str and artifact["path"] and HEX64.fullmatch(str(artifact.get("sha256", ""))), "E_GATE_SOURCE_ARTIFACT")
        bound_method |= method["method_sha256"] == artifact["sha256"]
    _need(bound_method, "E_GATE_METHOD_ARTIFACT_BINDING")
    return "STRUCTURE_AND_SCOPE_MATCH_REQUIRES_PRODUCTION_VERIFIER_ARTIFACT_HASHES"

def _matrix(card):
    """Publisher-term triage, never legal clearance; card registry is provenance."""
    sid = card["source_id"]
    # Only these two records pin the official README URL to the exact local revision.
    exact = sid == "longwriter" and card.get("card_pin_match", "").startswith("VERIFIED:")
    if exact:
        return "ELIGIBLE_RESEARCH_CONDITIONAL", "Exact-revision publisher declaration exists; local asset/component rights and production clearance remain unissued."
    if sid in {"alpaca_zh", "belle_zh", "infinity", "infinity_core", "infinity_gen"}:
        return "REVIEW", "Card metadata/prose conflict, added restriction, gated term, or research-only condition needs source-specific resolution."
    if sid == "opencoder":
        return "REVIEW", "Repository MIT label does not bind licenses of included upstream components."
    if sid == "smoltalk":
        return "REVIEW", "Apache claim applies to specified generated subsets; selected asset-to-subset mapping is absent."
    if sid == "ultrachat":
        return "REVIEW", "MIT card declaration does not establish original corpus/source rights or exact selected configuration."
    if sid == "openr1_math":
        return "REVIEW", "The exact card is pinned, but the local asset/config is not identified; publisher generation/verifier claims are not row-bound or independently checked."
    if sid in {"open_science_reasoning_2", "openthoughts"}:
        return "REVIEW", "Publisher declaration is not pinned to exact local card revision and/or mixed-source/teacher scope remains unbound."
    return "REVIEW", "Exact source terms or selected asset binding are not established."

def build(plan):
    plan = dict(plan)
    plan["_evidence_budget"] = [0]
    plan["_evidence_cache"] = {}
    plan["_metadata_read_bytes"] = 0
    pins = plan["inputs"]
    root = _json(plan, pins["v54_verification"], MAX_SMALL)
    pack = _json(plan, pins["v56_verification"], MAX_SMALL)
    receipt = _json(plan, pins["v56_pack_receipt"], MAX_SMALL)
    cards = _json(plan, pins["source_cards"], MAX_SMALL)
    rights_raw = _tracked_read(plan, pins["rights_inventory"], MAX_RIGHTS)
    gate_contract = _tracked_read(plan, pins["release_gate_contract"], MAX_SMALL).decode("utf-8", "strict")
    for name, policy in GATES.items():
        _need(name in gate_contract and policy in gate_contract, "E_GATE_CONTRACT_PIN")
    _need(root.get("status") == "ROOT_VERIFIED_SELECTED_SCOPE_MECHANICAL_AUDIT_NOT_TRAINING_RELEASE" and root.get("scope_count") == 6 and root.get("source_asset_sets_complete") is True, "E_V54_SCOPE")
    _need(pack.get("status") == "PASS_ROOT_VERIFIED_FULL_PACK_ACCOUNTING_NOT_TRAINING_RELEASE" and pack.get("scope_count") == 6 and pack.get("formal_training_release") is False and pack.get("claims", {}).get("full_binary_sha256_verified") is True, "E_V56_STATUS")
    _need(receipt.get("formal_training_release") is False and receipt.get("release_gates_issued") is False, "E_PACK_RECEIPT_RELEASE")
    _need(pins["v56_pack_receipt"]["sha256"] == pack.get("worker_receipt_sha256"), "E_V56_RECEIPT_ROOT_BINDING")
    invsha = _sha(rights_raw)
    _need(invsha == root.get("rights_inventory_sha256") == receipt.get("rights_inventory", {}).get("sha256"), "E_RIGHTS_INVENTORY_BINDING")
    lines = rights_raw.decode("utf-8", "strict").splitlines()
    rows = [json.loads(line) for line in lines]
    _need(len(rows) == plan["expected_inventory"]["source_asset_scope_rows"], "E_RIGHTS_ROWCOUNT")
    card_by_id = {x["source_id"]: x for x in cards["sources"]}
    _need(len(card_by_id) == plan["expected_inventory"]["source_ids"], "E_CARD_SOURCE_COUNT")
    for source in card_by_id.values():
        _need(source["source_id"] in root["source_rows"], "E_CARD_NOT_IN_POOL")
    scopes = {s["scope"]: s for s in receipt["scopes"]}
    _need(tuple(scopes) == SCOPE_ORDER, "E_SCOPE_ORDER")
    _need(len(root.get("source_rows", {})) == plan["expected_inventory"]["source_ids"] and root.get("source_rows_read") == root.get("selected_record_counters", {}).get("records"), "E_V54_SOURCE_TOTALS")
    # Identity/use rows are already fully aggregated by (scope, source, asset hash, revision, use).
    grouped = {s: {} for s in SCOPE_ORDER}
    source_totals = {}
    unique_assets = set()
    for row in rows:
        required = {"license_annotation", "rows_in_selected_scope", "scope", "source", "source_asset_sha256", "source_id", "source_revision", "training_use"}
        _need(set(row) == required, "E_RIGHTS_ROW_FIELDS")
        sid, scope, asset, rev, use = (row["source_id"], row["scope"], row["source_asset_sha256"], row["source_revision"], row["training_use"])
        _need(scope in grouped and sid in card_by_id and HEX64.fullmatch(asset or "") and type(row["rows_in_selected_scope"]) is int and row["rows_in_selected_scope"] > 0, "E_RIGHTS_ROW_VALUE")
        card = card_by_id[sid]
        _need(row["source"] == card["source_repository"] and rev == card["pinned_revision_from_local_rights_inventory"] and row["license_annotation"] == card["local_license_annotation"] and use in card["local_training_use_annotations"] and use in SFT_TRAINING_USES, "E_SOURCE_CROSSWALK")
        key = (sid, asset, rev, use, row["license_annotation"])
        _need(key not in grouped[scope], "E_DUPLICATE_AGGREGATE_KEY")
        grouped[scope][key] = row["rows_in_selected_scope"]
        unique_assets.add(asset)
        source_totals[sid] = source_totals.get(sid, 0) + row["rows_in_selected_scope"]
    _need(len(unique_assets) == root["source_files"] == plan["expected_inventory"]["distinct_source_asset_sha256"], "E_ASSET_SET_COUNT")
    _need(source_totals == root["source_rows"], "E_SOURCE_TOTALS")
    for sid, card in card_by_id.items():
        observed_hashes = {row["source_asset_sha256"] for row in rows if row["source_id"] == sid}
        _need(len(observed_hashes) == card.get("source_asset_sha256_count_across_scopes"), "E_SOURCE_ASSET_SET_CROSSWALK")
    out_scopes = []
    for scope in SCOPE_ORDER:
        pack_scope = scopes[scope]
        _need(pack_scope.get("array_hashes_verified") is True and pack_scope.get("manifest_source_asset_binding") is False and pack_scope.get("manifest_training_use_binding") is False, "E_SCOPE_PROOF_FLAGS")
        n = pack_scope["counts"]["records"]
        _need(type(n) is int and n >= 0, "E_SCOPE_COUNT_TYPE")
        groups = grouped[scope]
        _need(sum(groups.values()) == n == plan["expected_inventory"]["records_by_scope"][scope], "E_SCOPE_POPULATION")
        assets = []
        for (sid, ah, rev, use, annotation), count in sorted(groups.items()):
            terms_status, basis = _matrix(card_by_id[sid])
            assets.append({"source_id": sid, "source_repository": card_by_id[sid]["source_repository"], "source_revision": rev, "source_asset_sha256": ah, "training_use": use, "local_license_annotation": annotation, "selected_source_rows": count, "publisher_declared_license": card_by_id[sid]["declared_license"], "license_clearance": card_by_id[sid]["license_clearance"], "publisher_teacher_or_generation_claim": card_by_id[sid]["teacher_or_generation"], "teacher_status_for_local_rows": card_by_id[sid]["teacher_status_for_local_rows"], "review_status": card_by_id[sid]["review_status"], "provenance_risk": card_by_id[sid]["provenance_risk"], "card_pin_match": card_by_id[sid]["card_pin_match"], "publisher_terms_disposition": terms_status, "terms_basis": basis, "official_card_url": card_by_id[sid]["official_card"], "official_card_byte_sha256": None})
        asset_keys = [{"source_id": x["source_id"], "source_revision": x["source_revision"], "source_asset_sha256": x["source_asset_sha256"], "training_use": x["training_use"], "license_annotation": x["local_license_annotation"], "rows": x["selected_source_rows"]} for x in assets]
        scope_arrays = []
        for file_receipt in receipt.get("input_file_receipts", []):
            parts = Path(file_receipt.get("path", "")).parts
            stage, split = scope.split("/")
            if f"{stage}_{split}" in parts:
                if Path(file_receipt["path"]).suffix in {".u64", ".u32", ".i32"}:
                    scope_arrays.append({"path": file_receipt["path"], "bytes": file_receipt["bytes"], "passes": file_receipt.get("passes"), "sha256": file_receipt["sha256"]})
        expected_array_names = {"offsets.u64", "boundaries.u32", "tokens.u32", "targets.i32"}
        _need(len(scope_arrays) == 4 and {Path(x["path"]).name for x in scope_arrays} == expected_array_names and all(type(x.get("bytes")) is int and x["bytes"] > 0 and type(x.get("passes")) is int and x["passes"] == 1 and HEX64.fullmatch(x["sha256"]) for x in scope_arrays), "E_SCOPE_ARRAY_RECEIPTS")
        manifest_ref = pack_scope.get("manifest_evidence")
        _need(type(manifest_ref) is dict and manifest_ref.get("sha256") == pack_scope.get("manifest_sha256"), "E_PACK_MANIFEST_REF")
        base_manifest = _json(plan, manifest_ref, MAX_SMALL)
        _need(base_manifest.get("schema_version") == "yuformer-sft-packs-v1" and base_manifest.get("status") == "PACKED_CANDIDATE_NOT_TRAINING_RELEASE", "E_PACK_MANIFEST_SCHEMA")
        split = scope.split("/", 1)[1]; stage = scope.split("/", 1)[0]
        identity = base_manifest.get("input_identity")
        _need(type(identity) is dict and identity.get("stage") == stage and base_manifest.get("split") == split, "E_PACK_IDENTITY_SCOPE")
        _need(type(base_manifest.get("counts", {}).get("records")) is int and base_manifest["counts"]["records"] == n, "E_PACK_MANIFEST_COUNT")
        roster = base_manifest.get("audit_files", {}).get("pack_records.jsonl", {})
        roster_sha = pack_scope["pack_records"]["pack_records_sha256"]
        _need(roster.get("sha256") == roster_sha and roster.get("path", "pack_records.jsonl") == "pack_records.jsonl" and type(roster.get("bytes")) is int and roster["bytes"] >= 0, "E_PACK_ROSTER_IDENTITY")
        source_assets = sorted({x["source_asset_sha256"] for x in assets})
        uses = sorted({x["training_use"] for x in assets})
        _need(not base_manifest.get("source_asset_sha256s") or base_manifest.get("source_asset_sha256s") == source_assets, "E_EXISTING_ASSET_SET_CONFLICT")
        _need(not base_manifest.get("training_uses") or base_manifest.get("training_uses") == uses, "E_EXISTING_TRAINING_USE_CONFLICT")
        candidate_manifest = dict(base_manifest)
        candidate_manifest["source_asset_sha256s"] = source_assets
        candidate_manifest["source_asset_sha256s_complete"] = True
        candidate_manifest["training_uses"] = uses
        candidate_manifest_bytes = _canonical_json(candidate_manifest) + b"\n"
        candidate_manifest_sha = _sha(candidate_manifest_bytes)
        input_id_sha = _input_identity_sha(identity)
        gate_scope = {"input_identity_sha256": input_id_sha, "split": split, "stage": stage, "packed_record_count": n, "source_asset_sha256s": source_assets, "training_uses": uses}
        gate_coverage = {"status": "COMPLETE_PACKED_ROSTER", "packed_record_count": n, "pack_records_sha256": roster_sha}
        gate_results = _gate_states(plan, scope, (candidate_manifest_sha, gate_scope, gate_coverage, roster_sha, n))
        out_scopes.append({"scope": scope, "array_input_receipts": scope_arrays, "original_packed_manifest_sha256": pack_scope["manifest_sha256"], "derived_packed_manifest_sha256": candidate_manifest_sha, "derived_packed_manifest_bytes": len(candidate_manifest_bytes), "derived_packed_manifest_document": candidate_manifest, "pack_records_sha256": roster_sha, "packed_records": n, "source_use_inventory_rows": len(groups), "source_use_inventory_records_sum": sum(groups.values()), "source_asset_use_set_sha256": _canonical_sha(asset_keys), "source_asset_use_aggregate_binding": "BOUND_TO_V54_INVENTORY_AND_V56_SCOPE_COUNTS", "rowlocator_attribution_to_pack_records": "NOT_BOUND_PACK_ROSTER_CONTENT_NOT_READ", "source_asset_sha256s": source_assets, "training_uses": uses, "source_asset_sets_complete_in_derived_manifest": True, "blocker_registry_binding": "NOT_REBUILT_OR_VERIFIED_BY_THIS_CANDIDATE", "assets": assets, "release_gates": gate_results, "release_scope": gate_scope, "packed_roster_coverage": gate_coverage})
    all_uses = sorted({r["training_use"] for r in rows})
    all_assets = sorted(unique_assets)
    return {"schema": "yuformer-v5-source-use-derived-candidate-v2", "status": "DERIVED_SOURCE_USE_CANDIDATE_NOT_RELEASE", "formal_training_release": False, "release_gates_issued": False, "claims": {"selected_scope_count": 6, "source_ids": len(card_by_id), "source_asset_sha256_count": len(all_assets), "source_use_inventory_rows": len(rows), "selected_records": root["source_rows_read"], "array_file_receipt_count": sum(1 for x in receipt.get("input_file_receipts", []) if Path(x.get("path", "")).suffix in {".u64", ".u32", ".i32"}), "source_asset_sha256s_complete": True, "training_uses": all_uses, "aggregate_asset_and_use_set_bound": True, "per_record_rowlocator_join": False, "semantic_quality_verified": False, "teacher_truth_verified": False, "rights_cleared": False, "cross_split_contamination_verified": False}, "inputs": {k: {"path": v["path"], "bytes": v["bytes"], "sha256": v["sha256"]} for k,v in pins.items() if k not in {"external_gate_evidence", "_evidence_budget", "_evidence_cache", "_metadata_read_bytes"}}, "v54_actual_scope_count": root["scope_count"], "v54_scope_records": root["source_rows"], "v56_actual_scope_count": pack["scope_count"], "v56_pack_records": pack["records"], "v54_rights_inventory_sha256": invsha, "source_asset_sha256s": all_assets, "training_uses": all_uses, "scope_bindings": out_scopes, "gate_policies": GATES, "gate_evidence_requirements": GATE_REQUIREMENTS, "limitations": ["V54 source-use inventory binds aggregate (source, revision, asset hash, use, count) sets to six scopes; it is not a per-record join to V56 pack_records.", "V56 pack audit checked array hashes and structural accounting but explicitly left manifest source/use flags false and did not clear rights or semantic correctness.", "Publisher license/teacher statements are source-level metadata; no row-level teacher truth or legal clearance is inferred.", "No external typed release-gate evidence was supplied; production release_gate.verify_sft_release remains required."], "current_gate_state": "See per-scope gate status; evidence presence never sets production PASS."}

def _gate_states(plan, scope, candidate):
    refs = plan.get("external_gate_evidence") or {}
    scoped = refs.get(scope, {}) if scope is not None else {}
    result = {}
    for name, policy_text in GATES.items():
        ref = scoped.get(name)
        if not ref:
            result[name] = {"policy": policy_text, "status": "NOT_PRESENT"}
            continue
        _need(candidate is not None, "E_GATE_SCOPE_REQUIRED")
        manifest_sha, scope_doc, coverage, roster_sha, records = candidate
        status = _validate_gate_evidence(plan, scope, (name, policy_text), ref, manifest_sha, scope_doc, roster_sha, records, plan["_evidence_budget"], plan["_evidence_cache"])
        result[name] = {"policy": policy_text, "status": status, "evidence_ref": {"path": ref["path"], "bytes": ref["bytes"], "sha256": ref["sha256"]}}
    return result

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)
    if not args.execute:
        raise AuditError("E_EXECUTE_FLAG_REQUIRED")
    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    _need(plan.get("execution_authorized") is True, "E_PLAN_NOT_AUTHORIZED")
    out = build(plan)
    output = Path(args.output)
    _need(str(output.resolve(strict=False)) == plan.get("output_path"), "E_OUTPUT_PATH")
    _need(not output.exists() and not output.is_symlink(), "E_OUTPUT_EXISTS")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".partial")
    _need(not temp.exists(), "E_PARTIAL_EXISTS")
    raw = json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()+b"\n"
    _need(len(raw) <= plan["output_max_bytes"], "E_OUTPUT_CAP")
    with open(temp, "xb") as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    helper_pin = plan["inputs"]["publication_helper"]
    helper_path = Path(helper_pin["path"])
    helper_raw = _stable_read(helper_pin, MAX_SMALL)
    helper = helper_path.parent / "publication.py"
    _need(helper == helper_path, "E_HELPER_PATH")
    import importlib.util
    spec = importlib.util.spec_from_file_location("_candidate_publication", helper)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.publish_partial_once(temp, output)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

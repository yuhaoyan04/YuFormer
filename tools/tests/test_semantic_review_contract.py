"""Synthetic-only contract tests. They do not read external files or samples."""
from __future__ import annotations

import hashlib
import unittest

import importlib.util
from pathlib import Path
_spec = importlib.util.spec_from_file_location("semantic_review_binding_under_test", Path(__file__).resolve().parents[2] / "tools/semantic_review_contract.py")
_contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_contract)
BindingError = _contract.BindingError
PROJECTION_SCHEMA = _contract.PROJECTION_SCHEMA
SCHEMA = _contract.SCHEMA
projection_sha256 = _contract.projection_sha256
validate_batch = _contract.validate_batch


def projection(*, sample_id="s-001", scope="train", source_id="src-001", stratum_id="math", filename="synthetic-a.jsonl", file_index=0, assistant="Answer: 5; cite 🎻 here."):
    return {
        "schema": PROJECTION_SCHEMA,
        "file_index": file_index,
        "filename": filename,
        "sample_id": sample_id,
        "scope": scope,
        "source_id": source_id,
        "stratum_id": stratum_id,
        "messages": [
            {"role": "user", "content": "Compute 2 + 2. Preserve the cited token 🎻."},
            {"role": "assistant", "content": assistant},
        ],
    }


def evidence(p, message_index=1, start=9, end=10):
    text = p["messages"][message_index]["content"][start:end]
    return {
        "message_index": message_index,
        "role": p["messages"][message_index]["role"],
        "start_codepoint": start,
        "end_codepoint": end,
        "substring_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def review(p, *, label="candidate_incorrect", claims=None):
    if claims is None:
        claims = [{
            "code": "answer_mismatch_candidate",
            "assessment": "contradicts_candidate",
            "evidence_spans": [evidence(p)],
        }]
    return {
        "schema": SCHEMA,
        "file_index": p["file_index"],
        "filename": p["filename"],
        "projection_sha256": projection_sha256(p),
        "sample_id": p["sample_id"],
        "scope": p["scope"],
        "source_id": p["source_id"],
        "stratum_id": p["stratum_id"],
        "label": label,
        "structural_findings": [],
        "semantic_claims": claims,
        "assessment_origin": "LLM_ASSISTED_CANDIDATE_REVIEW",
        "root_adjudication": "NOT_ISSUED",
        "formal_release": False,
    }


REGISTRY = [{"file_index": 0, "filename": "synthetic-a.jsonl", "allowed_scopes": ["train"]}]


class BindingContractTests(unittest.TestCase):
    def test_valid_unicode_codepoint_span_and_record_binding(self):
        p = projection()
        # The emoji is one Unicode code point although it occupies four UTF-8 bytes.
        text = p["messages"][1]["content"]
        start = text.index("🎻")
        claim = {
            "code": "citation_token_present",
            "assessment": "contradicts_candidate",
            "evidence_spans": [evidence(p, start=start, end=start + 1)],
        }
        result = validate_batch(
            file_registry=REGISTRY,
            expected_scope="train",
            projections=[p],
            reviews=[review(p, claims=[claim])],
        )
        self.assertEqual(result["status"], "STRUCTURAL_BINDING_VALID_SEMANTIC_TRUTH_UNVERIFIED")
        self.assertFalse(result["formal_release"])
        self.assertEqual(result["label_counts"]["candidate_incorrect"], 1)

    def test_utf8_byte_offsets_are_not_accepted_as_codepoint_spans(self):
        p = projection()
        text = p["messages"][1]["content"]
        codepoint_start = text.index("🎻")
        # This deliberately passes UTF-8 byte offsets, while retaining the hash
        # of the intended emoji span; the contract accepts only code-point offsets.
        byte_start = len(text[:codepoint_start].encode("utf-8"))
        emoji_sha = hashlib.sha256("🎻".encode("utf-8")).hexdigest()
        bad = {
            "message_index": 1,
            "role": "assistant",
            "start_codepoint": byte_start,
            "end_codepoint": byte_start + 4,
            "substring_sha256": emoji_sha,
        }
        with self.assertRaises(BindingError):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[review(p, claims=[{
                "code": "bad_byte_span", "assessment": "contradicts_candidate", "evidence_spans": [bad]
            }])])

    def test_quote_hash_and_role_must_match_exact_projection_span(self):
        p = projection()
        r = review(p)
        r["semantic_claims"][0]["evidence_spans"][0]["substring_sha256"] = "0" * 64
        with self.assertRaisesRegex(BindingError, "EVIDENCE_SPAN_SHA_MISMATCH"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[r])
        r = review(p)
        r["semantic_claims"][0]["evidence_spans"][0]["role"] = "user"
        with self.assertRaisesRegex(BindingError, "EVIDENCE_ROLE_MISMATCH"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[r])

    def test_changed_projection_content_and_identity_break_review_binding(self):
        p = projection()
        r = review(p)
        changed = projection(assistant="Answer: 4; cite 🎻 here.")
        with self.assertRaisesRegex(BindingError, "REVIEW_PROJECTION_BINDING_MISMATCH"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[changed], reviews=[r])
        for key, value in (("filename", "other.jsonl"), ("source_id", "other-src"), ("stratum_id", "code"), ("scope", "val")):
            r = review(p)
            r[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(BindingError, "REVIEW_PROJECTION_BINDING_MISMATCH"):
                validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[r])

    def test_wrong_projection_fingerprint_is_rejected(self):
        p = projection()
        r = review(p)
        r["projection_sha256"] = "f" * 64
        with self.assertRaisesRegex(BindingError, "REVIEW_PROJECTION_BINDING_MISMATCH"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[r])

    def test_incorrect_label_requires_a_claim_and_each_claim_needs_evidence(self):
        p = projection()
        with self.assertRaisesRegex(BindingError, "CANDIDATE_LABEL_REQUIRES_EVIDENCED_CLAIM"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[review(p, claims=[])])
        no_span = [{"code": "bad_answer", "assessment": "contradicts_candidate", "evidence_spans": []}]
        with self.assertRaisesRegex(BindingError, "SEMANTIC_CLAIM_REQUIRES_EVIDENCE_SPAN"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[review(p, claims=no_span)])

    def test_label_assessment_mismatch_and_self_adjudication_fail(self):
        p = projection()
        supports = [{"code": "claim", "assessment": "supports_candidate", "evidence_spans": [evidence(p)]}]
        valid_correct = validate_batch(
            file_registry=REGISTRY,
            expected_scope="train",
            projections=[p],
            reviews=[review(p, label="candidate_correct", claims=supports)],
        )
        self.assertEqual(valid_correct["label_counts"]["candidate_correct"], 1)
        with self.assertRaisesRegex(BindingError, "INCORRECT_LABEL_LACKS_CONTRADICTING_CLAIM"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[review(p, claims=supports)])
        r = review(p)
        r["root_adjudication"] = "ADJUDICATED_CORRECT"
        with self.assertRaisesRegex(BindingError, "REVIEW_CANNOT_SELF_ADJUDICATE_OR_RELEASE"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[r])
        r = review(p)
        r["formal_release"] = True
        with self.assertRaisesRegex(BindingError, "REVIEW_CANNOT_SELF_ADJUDICATE_OR_RELEASE"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[r])

    def test_duplicate_missing_and_mixed_scope_rows_fail_closed(self):
        p = projection()
        with self.assertRaisesRegex(BindingError, "DUPLICATE_SAMPLE_ID"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p, dict(p)], reviews=[review(p), review(p)])
        with self.assertRaisesRegex(BindingError, "BATCH_CARDINALITY_MISMATCH"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[])
        mixed_registry = [
            {"file_index": 0, "filename": "synthetic-a.jsonl", "allowed_scopes": ["train"]},
            {"file_index": 1, "filename": "synthetic-b.jsonl", "allowed_scopes": ["val"]},
        ]
        p2 = projection(sample_id="s-002", scope="val", filename="synthetic-b.jsonl", file_index=1)
        with self.assertRaisesRegex(BindingError, "PROJECTION_SCOPE_MISMATCH"):
            validate_batch(file_registry=mixed_registry, expected_scope="train", projections=[p, p2], reviews=[review(p), review(p2)])

    def test_batch_memory_bound_fails_before_processing_large_bundle(self):
        projections = [projection(sample_id=f"s-{i:03d}") for i in range(65)]
        reviews = [review(p) for p in projections]
        with self.assertRaisesRegex(BindingError, "PROJECTIONS_TOO_MANY"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=projections, reviews=reviews)

    def test_file_index_boolean_and_missing_record_ids_are_rejected(self):
        p = projection()
        bad = dict(p)
        bad["file_index"] = True
        with self.assertRaisesRegex(BindingError, "PROJECTION_FILE_INDEX_UNKNOWN"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[bad], reviews=[review(p)])
        missing = dict(p)
        missing["sample_id"] = ""
        with self.assertRaisesRegex(BindingError, "PROJECTION_ID_INVALID"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[missing], reviews=[review(missing)])

    def test_non_unicode_scalar_content_is_rejected(self):
        p = projection(assistant="bad \ud800 surrogate")
        r = {
            "schema": SCHEMA,
            "file_index": p["file_index"],
            "filename": p["filename"],
            "projection_sha256": "0" * 64,
            "sample_id": p["sample_id"],
            "scope": p["scope"],
            "source_id": p["source_id"],
            "stratum_id": p["stratum_id"],
            "label": "review",
            "structural_findings": [],
            "semantic_claims": [],
            "assessment_origin": "LLM_ASSISTED_CANDIDATE_REVIEW",
            "root_adjudication": "NOT_ISSUED",
            "formal_release": False,
        }
        with self.assertRaisesRegex(BindingError, "PROJECTION_MESSAGE_UNICODE_INVALID"):
            validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[r])

    def test_structural_findings_stay_separate_from_semantic_claims(self):
        p = projection()
        r = review(p, label="review", claims=[])
        r["structural_findings"] = [{"code": "format_boundary_unclear", "message_indices": [1]}]
        result = validate_batch(file_registry=REGISTRY, expected_scope="train", projections=[p], reviews=[r])
        self.assertEqual(result["label_counts"]["review"], 1)


if __name__ == "__main__":
    unittest.main()

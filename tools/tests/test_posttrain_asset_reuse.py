"""Synthetic-only tests for identity-only asset-reuse decisions."""
from __future__ import annotations

import hashlib
import json
import unittest

import importlib.util
from pathlib import Path
_spec = importlib.util.spec_from_file_location("posttrain_asset_reuse_under_test", Path(__file__).resolve().parents[2] / "tools/posttrain_asset_reuse.py")
_contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_contract)
ReuseContractError = _contract.ReuseContractError
canonical_metadata_sha256 = _contract.canonical_metadata_sha256
parse_metadata = _contract.parse_metadata
plan_reuse = _contract.plan_reuse


KEY = {
    "repo": "Salesforce/xlam-function-calling-60k",
    "revision": "26d14ebfe18b1f7b524bd39b404b50af5dc97866",
    "file": "xlam_function_calling_60k.json",
}
SIZE = 96116570
ASSET_SHA = "a" * 64


def pin_entry(key=KEY, *, size=SIZE, sha=ASSET_SHA):
    return {**key, "bytes": size, "sha256": sha}


def identity(*, inode=101, size=SIZE, mtime=1001, ctime=1002):
    return {
        "device": 8,
        "inode": inode,
        "size_bytes": size,
        "mode": 0o600,
        "nlink": 1,
        "mtime_ns": mtime,
        "ctime_ns": ctime,
        "regular": True,
        "symlink": False,
    }


def registry(assets=None):
    body = {"assets": [pin_entry()] if assets is None else assets}
    body_sha = canonical_metadata_sha256(body)
    value = {**body, "registry_sha256": body_sha}
    attestation = {
        "signature_verified": True,
        "registry_sha256": body_sha,
        "canonical_body_sha256": body_sha,
    }
    return value, attestation


def historical_receipt(*, receipt_sha="b" * 64, before=None, after=None, size=SIZE, sha=ASSET_SHA):
    body = {
        "source": pin_entry(size=size, sha=sha),
        "digest_verified": True,
        "status": "PASS_SOURCE_DIGEST_VERIFIED",
        "source_identity_before": identity() if before is None else before,
        "source_identity_after": identity() if after is None else after,
    }
    return {"receipt_sha256": receipt_sha, **body}, {
        "receipt_sha256": receipt_sha,
        "canonical_body_sha256": canonical_metadata_sha256(body),
    }


def request(source_id="old-name", *, size=SIZE, sha=ASSET_SHA, key=KEY):
    return {**key, "bytes": size, "sha256": sha, "source_id": source_id}


def observation(*, before=None, after=None, key=KEY):
    return {
        **key,
        "identity_before": identity() if before is None else before,
        "identity_after": identity() if after is None else after,
    }


def decide(*, requests=None, registry_value=None, attestation=None, receipts=None, bindings=None, observations=None):
    rv, ra = registry() if registry_value is None else (registry_value, attestation)
    return plan_reuse(
        requests=[request()] if requests is None else requests,
        owner_registry=rv,
        owner_registry_attestation=ra,
        historical_receipts=[] if receipts is None else receipts,
        trusted_receipt_bindings=[] if bindings is None else bindings,
        current_stat_observations=[observation()] if observations is None else observations,
    )


class AssetReuseContractTests(unittest.TestCase):
    def test_exact_identity_reuses_only_after_trusted_digest_and_stable_stat(self):
        receipt, binding = historical_receipt()
        result = decide(receipts=[receipt], bindings=[binding])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["decision"], "REUSE_INHERITED_VERIFIED_IDENTITY")
        self.assertEqual(result[0]["matched_receipt_sha256s"], ["b" * 64])
        self.assertFalse(result[0]["payload_read_performed"])
        self.assertFalse(result[0]["network_performed"])
        self.assertFalse(result[0]["delete_or_write_performed"])
        self.assertEqual(result[0]["training_release"], "NOT_ISSUED")

    def test_source_id_rename_with_same_tuple_key_deduplicates_to_one_decision(self):
        receipt, binding = historical_receipt()
        result = decide(
            requests=[request("legacy-alias"), request("new-alias")],
            receipts=[receipt],
            bindings=[binding],
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["decision"], "REUSE_INHERITED_VERIFIED_IDENTITY")
        self.assertEqual(result[0]["source_ids"], ["legacy-alias", "new-alias"])

    def test_same_key_conflicting_requested_pins_never_selects_one(self):
        result = decide(requests=[request("a"), request("b", sha="c" * 64)])
        self.assertEqual(result[0]["decision"], "REVIEW_CONFLICT")
        self.assertIsNone(result[0]["expected_sha256"])
        result = decide(requests=[request("a"), request("b", size=SIZE + 1)])
        self.assertEqual(result[0]["decision"], "REVIEW_CONFLICT")

    def test_signed_registry_pin_conflict_is_review_not_reuse(self):
        rv, ra = registry([pin_entry(sha="c" * 64)])
        result = decide(registry_value=rv, attestation=ra)
        self.assertEqual(result[0]["decision"], "REVIEW_CONFLICT")

    def test_trusted_history_pin_conflict_is_not_selected(self):
        receipt, binding = historical_receipt(sha="c" * 64)
        result = decide(receipts=[receipt], bindings=[binding])
        self.assertEqual(result[0]["decision"], "REVIEW_CONFLICT")

    def test_unsigned_registry_never_authorizes_reuse_or_acquisition(self):
        rv, ra = registry()
        ra["signature_verified"] = False
        receipt, binding = historical_receipt()
        result = decide(registry_value=rv, attestation=ra, receipts=[receipt], bindings=[binding])
        self.assertEqual(result[0]["decision"], "UNVERIFIED_OWNER_REGISTRY")
        ra["signature_verified"] = 1
        with self.assertRaisesRegex(ReuseContractError, "REGISTRY_TRUST_FLAG_NOT_BOOLEAN"):
            decide(registry_value=rv, attestation=ra)

    def test_unseen_key_is_only_an_acquisition_plan_not_network_permission(self):
        unseen = {"repo": "Example/other", "revision": "abc123", "file": "new.json"}
        rv, ra = registry([])
        result = decide(
            requests=[request("new", key=unseen)],
            registry_value=rv,
            attestation=ra,
            observations=[],
        )
        self.assertEqual(result[0]["decision"], "ACQUIRE_UNSEEN_PIN")
        self.assertFalse(result[0]["network_performed"])
        self.assertEqual(result[0]["training_release"], "NOT_ISSUED")

    def test_untrusted_or_unstable_historical_receipt_is_not_sha_verification(self):
        receipt, binding = historical_receipt()
        no_binding = decide(receipts=[receipt])
        self.assertEqual(no_binding[0]["decision"], "UNVERIFIED_HISTORICAL_EVIDENCE")
        unstable_identity = identity(mtime=9999)
        unstable, trusted = historical_receipt(before=identity(), after=unstable_identity)
        result = decide(receipts=[unstable], bindings=[trusted])
        self.assertEqual(result[0]["decision"], "UNVERIFIED_HISTORICAL_EVIDENCE")

    def test_changed_current_identity_requires_rehash_or_recovery(self):
        receipt, binding = historical_receipt()
        changed = identity(inode=202)
        result = decide(
            receipts=[receipt], bindings=[binding],
            observations=[observation(before=changed, after=changed)],
        )
        self.assertEqual(result[0]["decision"], "VERIFY_OR_RECOVER_CHANGED_IDENTITY")

    def test_unstable_or_missing_current_stat_never_inherits_old_digest(self):
        receipt, binding = historical_receipt()
        changed_during_observation = decide(
            receipts=[receipt], bindings=[binding],
            observations=[observation(before=identity(), after=identity(mtime=2000))],
        )
        self.assertEqual(changed_during_observation[0]["decision"], "VERIFY_OR_RECOVER_CHANGED_IDENTITY")
        missing = decide(receipts=[receipt], bindings=[binding], observations=[])
        self.assertEqual(missing[0]["decision"], "REVIEW_MISSING")

    def test_registry_and_receipt_objects_must_match_external_attestations(self):
        rv, ra = registry()
        rv["assets"][0]["sha256"] = "d" * 64
        with self.assertRaisesRegex(ReuseContractError, "OWNER_REGISTRY_CONTENT_BINDING_MISMATCH"):
            decide(registry_value=rv, attestation=ra)
        receipt, binding = historical_receipt()
        receipt["source_identity_after"] = identity(inode=999)
        result = decide(receipts=[receipt], bindings=[binding])
        self.assertEqual(result[0]["decision"], "UNVERIFIED_HISTORICAL_EVIDENCE")

    def test_missing_registry_or_historical_metadata_is_typed_and_non_destructive(self):
        rv, ra = registry()
        result = decide(registry_value=rv, attestation=ra, receipts=[], bindings=[], observations=[])
        self.assertEqual(result[0]["decision"], "REVIEW_MISSING")
        self.assertFalse(result[0]["payload_read_performed"])

    def test_duplicate_keys_nonfinite_and_overflow_metadata_are_rejected(self):
        for raw, code in (
            (b'{"x":1,"x":2}', "METADATA_DUPLICATE_OBJECT_KEY"),
            (b'{"x":NaN}', "METADATA_NONFINITE_CONSTANT"),
            (b'{"x":1e999}', "METADATA_NONFINITE_FLOAT"),
            (b"\xff", "METADATA_JSON_INVALID"),
        ):
            with self.subTest(code=code), self.assertRaisesRegex(ReuseContractError, code):
                parse_metadata(raw)

    def test_bool_size_path_injection_duplicate_observation_and_duplicate_receipt_fail(self):
        with self.assertRaisesRegex(ReuseContractError, "REQUEST_PIN_INVALID"):
            decide(requests=[request(size=True)])
        bad_file = {"repo": "x/y", "revision": "r1", "file": "../secret", "bytes": SIZE, "sha256": ASSET_SHA, "source_id": "id"}
        with self.assertRaisesRegex(ReuseContractError, "ASSET_FILE_NOT_BASENAME"):
            decide(requests=[bad_file])
        with self.assertRaisesRegex(ReuseContractError, "CURRENT_STAT_DUPLICATE_KEY"):
            decide(observations=[observation(), observation()])
        receipt, binding = historical_receipt()
        with self.assertRaisesRegex(ReuseContractError, "HISTORICAL_RECEIPT_DUPLICATE_SHA"):
            decide(receipts=[receipt, dict(receipt)], bindings=[binding])

    def test_distinct_revision_is_a_distinct_key_not_a_alias(self):
        other = {"repo": KEY["repo"], "revision": "another-revision", "file": KEY["file"]}
        rv, ra = registry([pin_entry(), pin_entry(other)])
        result = decide(
            requests=[request("same-name"), request("same-name", key=other)],
            registry_value=rv,
            attestation=ra,
            observations=[observation(), observation(key=other)],
        )
        self.assertEqual(len(result), 2)
        self.assertEqual({r["revision"] for r in result}, {KEY["revision"], "another-revision"})


if __name__ == "__main__":
    unittest.main()

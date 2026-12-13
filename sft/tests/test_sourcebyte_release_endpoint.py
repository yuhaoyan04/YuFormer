"""Independent synthetic schema2 release-verifier endpoint regressions."""
import hashlib,json,unittest
import test_release_gate_stdlib as legacy
import yuformer_sft.release_gate as gate

def sha(b):return hashlib.sha256(b).hexdigest()
class SourceByteReleaseTests(unittest.TestCase):
 def setUp(self):
  self.f=legacy.ReleaseGateTests(methodName="runTest");self.f.setUp();self.addCleanup(self.f.tearDown)
 def sourcebyte(self):
  f=self.f;f.safe_id="cd"*32;f.blocked_id="ab"*32
  f.registry={"schema_version":2,"status":gate.REGISTRY_STATUS,"registry_id":"synthetic-sourcebyte-release-boundary","source_output_sha256":"1"*64,"selector_kind":"source_byte_v1","source_recipe_sha256":"2"*64,"source_implementation_sha256":"3"*64,"root_review_inventory_sha256":"4"*64,"records":[{"selector_kind":"source_byte_v1","sample_id_sha256":sha(f.blocked_id.encode()),"decision":"review","positive_supervision":"EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED","source_file_sha256":"5"*64,"source_asset_sha256":"6"*64,"source_file_bytes":128,"source_byte_offset":32,"source_line_bytes":64,"source_line_sha256":"7"*64,"messages_sha256":"8"*64,"root_review_evidence_sha256":"9"*64}]}
  f.registry_path.write_text(json.dumps(f.registry,sort_keys=True));f.registry_sha=sha(f.registry_path.read_bytes());f._write_bundle([f.safe_id]);return f
 def test_sourcebyte_typed_release_positive_rechecks_registry_and_roster(self):
  f=self.sourcebyte();r=gate.verify_sft_release(f.packed_path,f.release_path);self.assertEqual(r["status"],"PASS");self.assertEqual(r["packed_records_rechecked"],1)
 def test_sourcebyte_typed_release_rejects_bound_exact_id_after_roster_rehash(self):
  f=self.sourcebyte();f._write_bundle([f.blocked_id])
  with self.assertRaisesRegex(ValueError,"exact sample is blocked"):gate.verify_sft_release(f.packed_path,f.release_path)
 def test_sourcebyte_typed_release_rejects_changed_external_implementation_pin(self):
  f=self.sourcebyte();v=json.loads(f.release_path.read_text());v["blocker_registry"]["source_implementation_sha256"]="f"*64;f.release_path.write_text(json.dumps(v,sort_keys=True))
  with self.assertRaisesRegex(ValueError,"source-byte blocker pins differ"):gate.verify_sft_release(f.packed_path,f.release_path)
 def test_legacy_typed_release_still_rejects_new_selector_field(self):
  f=self.f;v=json.loads(f.release_path.read_text());v["blocker_registry"]["selector_kind"]="source_byte_v1";f.release_path.write_text(json.dumps(v,sort_keys=True))
  with self.assertRaisesRegex(ValueError,"legacy blocker binding mixes"):gate.verify_sft_release(f.packed_path,f.release_path)

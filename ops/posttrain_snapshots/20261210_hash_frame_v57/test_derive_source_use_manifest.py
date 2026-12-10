"""Synthetic contract fixtures for the V3 source/use bridge. Not run during preparation."""
from __future__ import annotations
import hashlib, importlib.util, json, tempfile, unittest
from pathlib import Path

SRC = Path(__file__).with_name("derive_source_use_manifest.py")
spec = importlib.util.spec_from_file_location("source_use_candidate_v3", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
SCOPES = ("8k/train", "8k/validation", "8k/test", "32k/train", "32k/validation", "32k/test")


def dump(path, value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode() + b"\n"
    Path(path).write_bytes(raw)
    return raw

def pin(path, raw):
    return {"path": str(Path(path).resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.files = self.root / "inputs"
        self.files.mkdir()
        self.plan = {"expected_inventory": {"source_asset_scope_rows": 6, "source_ids": 1, "distinct_source_asset_sha256": 1, "records_by_scope": {s: 1 for s in SCOPES}}, "external_gate_evidence": {}, "output_path": str(self.root / "out.json"), "output_max_bytes": 1 << 20}
        self.rows = []
        self.scopes = []
        array_receipts = []
        asset = "1" * 64
        for i, scope in enumerate(SCOPES):
            self.rows.append({"license_annotation":"apache-2.0", "rows_in_selected_scope":1, "scope":scope, "source":"zai-org/LongWriter-6k", "source_asset_sha256":asset, "source_id":"longwriter", "source_revision":"r1", "training_use":"sft"})
            stage, split = scope.split("/")
            manifest_path = self.files / f"{stage}_{split}.manifest.json"
            roster_sha = hashlib.sha256(("roster:"+scope).encode()).hexdigest()
            manifest = {"schema_version":"yuformer-sft-packs-v1", "status":"PACKED_CANDIDATE_NOT_TRAINING_RELEASE", "split":split, "input_identity":{"stage":stage, "tokenizer_sha256":"a"*64, "source_recipe":"fixture"}, "counts":{"records":1}, "audit_files":{"pack_records.jsonl":{"path":"pack_records.jsonl", "bytes":5, "sha256":roster_sha}}}
            mraw = dump(manifest_path, manifest)
            arrays=[]
            for name, ext in (("offsets", ".u64"),("boundaries", ".u32"),("tokens", ".u32"),("targets", ".i32")):
                p = f"/synthetic/{stage}_{split}/{name}{ext}"
                arrays.append({"path":p,"bytes":4,"passes":1,"sha256":hashlib.sha256((scope+name).encode()).hexdigest()})
            array_receipts.extend(arrays)
            self.scopes.append({"scope":scope,"counts":{"records":1},"manifest_sha256":hashlib.sha256(mraw).hexdigest(),"manifest_evidence":pin(manifest_path,mraw),"manifest_source_asset_binding":False,"manifest_training_use_binding":False,"array_hashes_verified":True,"pack_records":{"pack_records_sha256":roster_sha,"pack_rows":1,"sample_ids":1}})
        rights_path=self.files/"rights.jsonl"; self._write_rights(rights_path)
        rights_sha=hashlib.sha256(rights_path.read_bytes()).hexdigest()
        cards={"sources":[{"source_id":"longwriter","source_repository":"zai-org/LongWriter-6k","pinned_revision_from_local_rights_inventory":"r1","local_license_annotation":"apache-2.0","local_training_use_annotations":["sft"],"source_asset_sha256_count_across_scopes":1,"declared_license":"Apache-2.0 publisher declaration","license_clearance":"NOT_ISSUED","teacher_or_generation":"UNKNOWN","teacher_status_for_local_rows":"UNKNOWN_OR_NOT_ROW_BOUND","review_status":"DECLARED_LICENSE_ONLY","provenance_risk":"row lineage unknown","card_pin_match":"VERIFIED: synthetic pin","official_card":"https://example.invalid/card"}]}
        card_path=self.files/"cards.json"; craw=dump(card_path,cards)
        contract_path=self.files/"release_gate.py"; contract=b"\n".join((k+" "+v).encode() for k,v in mod.GATES.items()); contract_path.write_bytes(contract)
        helper_path=self.files/"publication.py"; helper= b"# fixture only\n"; helper_path.write_bytes(helper)
        pack_receipt={"formal_training_release":False,"release_gates_issued":False,"rights_inventory":{"sha256":rights_sha},"scopes":self.scopes,"input_file_receipts":array_receipts}
        self.pack_receipt_path=self.files/"pack-receipt.json"; praw=dump(self.pack_receipt_path,pack_receipt)
        root_ver={"status":"ROOT_VERIFIED_SELECTED_SCOPE_MECHANICAL_AUDIT_NOT_TRAINING_RELEASE","scope_count":6,"rights_inventory_sha256":rights_sha,"source_asset_sets_complete":True,"source_files":1,"source_rows":{"longwriter":6},"source_rows_read":6,"selected_record_counters":{"records":6}}
        root_path=self.files/"v54.json"; rraw=dump(root_path,root_ver)
        pack_ver={"status":"PASS_ROOT_VERIFIED_FULL_PACK_ACCOUNTING_NOT_TRAINING_RELEASE","scope_count":6,"records":6,"formal_training_release":False,"claims":{"full_binary_sha256_verified":True},"worker_receipt_sha256":hashlib.sha256(praw).hexdigest()}
        pack_path=self.files/"v56.json"; vraw=dump(pack_path,pack_ver)
        self.plan["inputs"]={"v54_verification":pin(root_path,rraw),"v56_verification":pin(pack_path,vraw),"v56_pack_receipt":pin(self.pack_receipt_path,praw),"rights_inventory":pin(rights_path,rights_path.read_bytes()),"source_cards":pin(card_path,craw),"release_gate_contract":pin(contract_path,contract),"publication_helper":pin(helper_path,helper)}
        self.root_path=root_path; self.pack_path=pack_path

    def _write_rights(self, path):
        Path(path).write_bytes(b"".join(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()+b"\n" for x in self.rows))

    def rebind(self):
        rights_path=Path(self.plan["inputs"]["rights_inventory"]["path"])
        self._write_rights(rights_path)
        rh=hashlib.sha256(rights_path.read_bytes()).hexdigest()
        self.plan["inputs"]["rights_inventory"]=pin(rights_path,rights_path.read_bytes())
        root=json.loads(self.root_path.read_text()); root["rights_inventory_sha256"]=rh; rraw=dump(self.root_path,root); self.plan["inputs"]["v54_verification"]=pin(self.root_path,rraw)
        receipt=json.loads(self.pack_receipt_path.read_text()); receipt["rights_inventory"]["sha256"]=rh; praw=dump(self.pack_receipt_path,receipt); self.plan["inputs"]["v56_pack_receipt"]=pin(self.pack_receipt_path,praw)
        pack=json.loads(self.pack_path.read_text()); pack["worker_receipt_sha256"]=hashlib.sha256(praw).hexdigest(); vraw=dump(self.pack_path,pack); self.plan["inputs"]["v56_verification"]=pin(self.pack_path,vraw)

    def rebind_receipt(self):
        receipt=json.loads(self.pack_receipt_path.read_text()); receipt["scopes"]=self.scopes; praw=dump(self.pack_receipt_path,receipt); self.plan["inputs"]["v56_pack_receipt"]=pin(self.pack_receipt_path,praw)
        pack=json.loads(self.pack_path.read_text()); pack["worker_receipt_sha256"]=hashlib.sha256(praw).hexdigest(); vraw=dump(self.pack_path,pack); self.plan["inputs"]["v56_verification"]=pin(self.pack_path,vraw)

    def gate_evidence(self, base_result):
        refs={}
        for scope_doc in base_result["scope_bindings"]:
            scope=scope_doc["scope"]; refs[scope]={}
            for gate, policy in mod.GATES.items():
                method_sha=hashlib.sha256((scope+gate+"method").encode()).hexdigest()
                method={"kind":"full_population_deterministic","description":"synthetic complete population method","method_sha256":method_sha}
                population={"input_identity_sha256":scope_doc["release_scope"]["input_identity_sha256"],"record_count":1,"population_sha256":scope_doc["pack_records_sha256"]}
                coverage={"status":"COMPLETE_SELECTED_SCOPE","records_covered":1,"population_sha256":scope_doc["pack_records_sha256"],"unresolved_selected":0,"held_out_unresolved":0,"held_out_scope_sha256":"b"*64}
                source={"schema_version":"yuformer-sft-gate-source-evidence-v1","gate":gate,"status":"PASS","policy":policy,"input_identity_sha256":scope_doc["release_scope"]["input_identity_sha256"],"selected_scope":scope_doc["release_scope"],"population_sha256":scope_doc["pack_records_sha256"],"coverage":coverage,"method":method,"source_artifact":{"path":"/synthetic/artifact","sha256":method_sha}}
                sp=self.files/f"source-{scope.replace('/','-')}-{gate}.json"; sr=dump(sp,source)
                ev={"schema_version":"yuformer-sft-release-gate-evidence-v1","gate":gate,"status":"PASS","policy":policy,"input_identity_sha256":scope_doc["release_scope"]["input_identity_sha256"],"selected_scope":scope_doc["release_scope"],"method":method,"population":population,"coverage":coverage,"remaining_limitations":["synthetic only"],"source_receipts":[pin(sp,sr)]}
                ep=self.files/f"gate-{scope.replace('/','-')}-{gate}.json"; er=dump(ep,ev)
                refs[scope][gate]={**pin(ep,er),"packed_manifest_sha256":scope_doc["derived_packed_manifest_sha256"]}
        return refs

class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.fx=Fixture(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()
    def test_six_scope_aggregate_binding_is_not_row_join(self):
        out=mod.build(self.fx.plan)
        self.assertEqual(out["claims"]["selected_scope_count"],6)
        self.assertTrue(out["claims"]["aggregate_asset_and_use_set_bound"])
        self.assertFalse(out["claims"]["per_record_rowlocator_join"])
        self.assertEqual(out["scope_bindings"][0]["source_use_inventory_records_sum"],1)
        self.assertEqual(out["scope_bindings"][0]["release_gates"]["review"]["status"],"NOT_PRESENT")
    def test_source_rowcount_mismatch_rejected(self):
        self.fx.plan["expected_inventory"]["source_asset_scope_rows"]=5
        with self.assertRaisesRegex(mod.AuditError,"E_RIGHTS_ROWCOUNT"): mod.build(self.fx.plan)
    def test_asset_set_mismatch_against_card_crosswalk_rejected(self):
        for row in self.fx.rows: row["source_asset_sha256"]="2"*64 if row["scope"]==SCOPES[0] else "1"*64
        self.fx.plan["expected_inventory"]["distinct_source_asset_sha256"]=2
        self.fx.rebind()
        root=json.loads(self.fx.root_path.read_text()); root["source_files"]=2; rraw=dump(self.fx.root_path,root); self.fx.plan["inputs"]["v54_verification"]=pin(self.fx.root_path,rraw)
        with self.assertRaisesRegex(mod.AuditError,"E_SOURCE_ASSET_SET_CROSSWALK"): mod.build(self.fx.plan)
    def test_training_use_mismatch_rejected(self):
        self.fx.rows[0]["training_use"]="sft_code"; self.fx.rebind()
        with self.assertRaisesRegex(mod.AuditError,"E_SOURCE_CROSSWALK"): mod.build(self.fx.plan)
    def test_wrong_scope_array_receipt_rejected(self):
        receipt=json.loads(self.fx.pack_receipt_path.read_text())
        receipt["input_file_receipts"][0]["path"]="/synthetic/8k_validation/offsets.u64"
        dump(self.fx.pack_receipt_path,receipt); self.fx.rebind_receipt()
        with self.assertRaisesRegex(mod.AuditError,"E_SCOPE_ARRAY_RECEIPTS"): mod.build(self.fx.plan)
    def test_stale_manifest_evidence_rejected(self):
        base=mod.build(self.fx.plan); self.fx.plan["external_gate_evidence"]=self.fx.gate_evidence(base)
        self.fx.plan["external_gate_evidence"][SCOPES[0]]["review"]["packed_manifest_sha256"]="0"*64
        with self.assertRaisesRegex(mod.AuditError,"E_GATE_MANIFEST_BINDING"): mod.build(self.fx.plan)
    def test_wrong_tokenizer_identity_in_gate_ref_rejected(self):
        base=mod.build(self.fx.plan); refs=self.fx.gate_evidence(base)
        self.fx.plan["external_gate_evidence"]=refs
        manifest_path=Path(self.fx.scopes[0]["manifest_evidence"]["path"])
        manifest=json.loads(manifest_path.read_text()); manifest["input_identity"]["tokenizer_sha256"]="c"*64
        raw=dump(manifest_path,manifest); self.fx.scopes[0]["manifest_evidence"]=pin(manifest_path,raw); self.fx.scopes[0]["manifest_sha256"]=hashlib.sha256(raw).hexdigest()
        self.fx.rebind_receipt()
        # Keep the evidence, but update only its outer manifest pointer. Its input identity remains stale.
        newbase=mod.build({**self.fx.plan,"external_gate_evidence":{}})
        self.fx.plan["external_gate_evidence"][SCOPES[0]]["review"]["packed_manifest_sha256"]=newbase["scope_bindings"][0]["derived_packed_manifest_sha256"]
        with self.assertRaisesRegex(mod.AuditError,"E_GATE_IDENTITY_BINDING"): mod.build(self.fx.plan)
    def test_complete_structural_refs_do_not_issue_release(self):
        base=mod.build(self.fx.plan); self.fx.plan["external_gate_evidence"]=self.fx.gate_evidence(base)
        out=mod.build(self.fx.plan)
        self.assertFalse(out["formal_training_release"]); self.assertFalse(out["release_gates_issued"])
        for scope in out["scope_bindings"]:
            for gate in scope["release_gates"].values():
                self.assertEqual(gate["status"],"STRUCTURE_AND_SCOPE_MATCH_REQUIRES_PRODUCTION_VERIFIER_ARTIFACT_HASHES")

if __name__ == "__main__": unittest.main()

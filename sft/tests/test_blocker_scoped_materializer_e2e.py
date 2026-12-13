"""Synthetic producer->schema2 blocker->real materializer CLI draft; NOT RUN."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PRODUCER_TEST = ROOT / "sft/tests/test_scoped_sft_candidate.py"
MATERIALIZER_TEST = ROOT / "sft/tests/test_materializer_cli.py"


def load_helper(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def sha(raw): return hashlib.sha256(raw).hexdigest()


class ScopedBlockerBridgeTests(unittest.TestCase):
    def test_three_synthetic_parent_rows_filter_exact_blocker_then_pack_with_schema2_pins(self):
        scope_test=load_helper(PRODUCER_TEST,"synthetic_scope_fixture")
        mat_test=load_helper(MATERIALIZER_TEST,"synthetic_materializer_fixture")
        producer=scope_test.producer
        with tempfile.TemporaryDirectory() as td:
            td=Path(td)
            blocked=scope_test.row(sample="row-a",family="e"*64)
            safe1=scope_test.row(sample="row-b",family="a"*64)
            safe2=scope_test.row(sample="row-c",family="b"*64)
            safe2["metadata"]["curation"]["shuffle_key"]="3"*64

            # Compute count hints with the same real tokenizer and renderer used
            # by the CLI before hashing/writing any parent proof fixture.
            isolated=mat_test.prepare_project(td/"isolated-repo")
            tokenizer=td/"tokenizer.json"
            tokenizer_sha=mat_test.write_tokenizer(tokenizer)
            from tokenizers import Tokenizer
            from yuformer_sft.packing import encode_chat
            tok=Tokenizer.from_file(str(tokenizer))
            for record in (blocked,safe1,safe2):
                encoded=encode_chat(record["messages"],tok)
                record["metadata"]["token_count"]=len(encoded.input_ids)
                record["metadata"]["assistant_target_tokens"]=sum(x!=-100 for x in encoded.labels[1:])
            args=scope_test.fixture(td,[blocked,safe1,safe2])
            parent=json.loads(args["parent_status_path"].read_text())
            parent["tokenizer_sha256"]=tokenizer_sha
            parent_sha=scope_test.dump(args["parent_status_path"],parent)
            audit=json.loads(args["parent_audit_path"].read_text())
            audit["curation_status_sha256"]=parent_sha
            audit_sha=scope_test.dump(args["parent_audit_path"],audit)
            family=json.loads(args["family_evidence_path"].read_text())
            family["parent_curation_status_sha256"]=parent_sha
            family["parent_audit_sha256"]=audit_sha
            family_sha=scope_test.dump(args["family_evidence_path"],family)
            args.update(parent_status_sha256=parent_sha,parent_audit_sha256=audit_sha,
                        family_evidence_sha256=family_sha)

            policy_sha="2"*64; implementation_sha="3"*64
            inventory_sha="1"*64; evidence_sha="9"*64
            blocked_id=blocked["sample_id"]
            registry={"schema_version":2,
                "status":"REVIEW_BLOCKER_ANNOTATIONS_NOT_TRAINING_RELEASE",
                "registry_id":"synthetic-three-row-review-only",
                "source_output_sha256":inventory_sha,"selector_kind":"source_byte_v1",
                "source_recipe_sha256":policy_sha,"source_implementation_sha256":implementation_sha,
                "root_review_inventory_sha256":inventory_sha,
                "records":[{"selector_kind":"source_byte_v1",
                    "sample_id_sha256":sha(blocked_id.encode()),"decision":"review",
                    "positive_supervision":"EXCLUDE_UNTIL_CORRECTED_AND_REVERIFIED",
                    "source_file_sha256":"5"*64,
                    "source_asset_sha256":blocked["metadata"]["source_asset_sha256"],
                    "source_file_bytes":128,"source_byte_offset":32,"source_line_bytes":64,
                    "source_line_sha256":"6"*64,
                    "messages_sha256":sha(producer.canonical_bytes(blocked["messages"])),
                    "root_review_evidence_sha256":evidence_sha}]}
            registry_path=td/"synthetic-review-registry.json"
            registry_raw=producer.canonical_bytes(registry); registry_path.write_bytes(registry_raw)
            registry_sha=sha(registry_raw)
            scope=json.loads(args["scope_path"].read_text())
            scope.update({"release_blocker_registry_sha256":registry_sha,
                "release_blocker_selector_kind":"source_byte_v1",
                "release_blocker_source_output_sha256":inventory_sha,
                "release_blocker_source_recipe_sha256":policy_sha,
                "release_blocker_source_implementation_sha256":implementation_sha,
                "release_blocker_root_review_inventory_sha256":inventory_sha})
            args["scope_sha256"]=scope_test.dump(args["scope_path"],scope)
            args.update(blocker_registry_path=registry_path,blocker_registry_sha256=registry_sha)

            status=producer.produce(**args)
            self.assertEqual(status["preexcluded_review_rows"],1)
            self.assertTrue(all(value=="OPEN" for value in status["release_gates"].values()))
            selected=[]
            for rel in status["outputs"]:
                selected.extend(json.loads(line) for line in (args["output_dir"]/rel).read_text().splitlines())
            self.assertEqual([r["sample_id"] for r in selected],[safe1["sample_id"],safe2["sample_id"]])
            self.assertNotIn(blocked["sample_id"],[r["sample_id"] for r in selected])

            # Exercise the real materializer CLI and its actual reader/packer on
            # the produced candidate, with the same nonempty registry.
            packs=td/"packs"
            env=os.environ.copy(); env["CUDA_VISIBLE_DEVICES"]=""; env["HF_HUB_OFFLINE"]="1"
            command=[sys.executable,str(isolated/"sft/scripts/materialize_curated_packs.py"),
                "--corpus",str(args["output_dir"]),"--tokenizer",str(tokenizer),
                "--stage","8k","--split","train","--seq-len","8192",
                "--alignment-packs","1","--out",str(packs),
                "--blocker-registry",str(registry_path),"--blocker-registry-sha256",registry_sha]
            result=subprocess.run(command,capture_output=True,text=True,timeout=90,env=env,check=False)
            self.assertEqual(result.returncode,0,result.stderr)
            manifest=json.loads((packs/"manifest.json").read_text())
            binding=manifest["release_blocker_registry"]
            self.assertEqual(binding["schema_version"],2)
            self.assertEqual(binding["status"],"PASS_NO_EXACT_BLOCKER_MATCH")
            self.assertEqual(binding["blocked_matches"],0)
            self.assertGreaterEqual(binding["checked_records"],manifest["counts"]["records"])
            self.assertEqual(manifest["input_identity"]["release_blocker_registry_sha256"],registry_sha)
            self.assertEqual(manifest["counts"]["records"],2)

            # A source-bound candidate cannot silently pack without the registry.
            omitted=td/"packs-omitted-registry"
            command=command[:command.index("--blocker-registry")]
            command[command.index("--out")+1]=str(omitted)
            result2=subprocess.run(command,capture_output=True,text=True,timeout=90,env=env,check=False)
            self.assertNotEqual(result2.returncode,0)
            self.assertIn("source-bound blocker recipe requires CLI registry path and SHA",result2.stderr)
            self.assertFalse((omitted/"manifest.json").exists())
            # Both products remain candidate-only; no release gate is issued.


if __name__=="__main__": unittest.main()

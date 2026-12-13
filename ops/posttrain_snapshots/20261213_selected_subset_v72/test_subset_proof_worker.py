"""Synthetic CLI tests for selected-parent subset proof. NOT_RUN."""
import hashlib
import importlib.util
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

WORKER=Path(__file__).with_name("subset_proof_worker.py").resolve()

def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def snap(path):
    st=os.lstat(path)
    return {"device":st.st_dev,"inode":st.st_ino,"size_bytes":st.st_size,"mtime_ns":st.st_mtime_ns,
            "ctime_ns":st.st_ctime_ns,"mode":st.st_mode,"nlink":st.st_nlink}

def record(i, *, content=None, use="sft_math", split="train", revision="a"*64):
    return {"sample_id":hashlib.sha256(f"synthetic-{i}".encode()).hexdigest(),"split":split,"source_revision":revision,
        "license":"SYNTHETIC","messages":[{"role":"user","content":f"question {i}"},
            {"role":"assistant","content":content or f"answer {i}"}],
        "metadata":{"source_id":"synthetic-source","selected_curriculum":"32k","use":use,"curation":{
            "canonical_question_sha256":hashlib.sha256(f"family-{i}".encode()).hexdigest()}}}

def write_jsonl(path, rows, *, truncate=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=b"".join(canonical(row)+(b"" if truncate and index==len(rows)-1 else b"\n")
                 for index,row in enumerate(rows))
    path.write_bytes(raw)
    return raw

def build_case(base, *, child_rows=None, parent_rows=None, mode="valid", cap_delta=0, scoped=False,
               scoped_audit_binding=None, ticket_time_mode="valid",misplace_child_branch=False,misplace_child_cohort=None):
    parent_rows=parent_rows or [record(i) for i in range(4)]
    child_rows=child_rows if child_rows is not None else parent_rows[:3]
    parent=base/"parent"; child=base/"child"; parent.mkdir();child.mkdir()
    def write_set(root, rows, side):
        grouped={}
        for index,row in enumerate(rows):
            branch="rl" if row["metadata"]["use"].startswith("rl_") else "sft"
            if side=="child" and misplace_child_branch and index==0:
                branch="rl" if branch=="sft" else "sft"
            stage,split,source="32k",row["split"],"synthetic-source"
            if side=="child" and index==0:
                if misplace_child_cohort=="stage": stage="8k"
                elif misplace_child_cohort=="split": split="validation" if split=="train" else "train"
                elif misplace_child_cohort=="source": source="other-source"
            grouped.setdefault((branch,stage,split,source),[]).append(row)
        manifests={}; descriptors=[]; paths=[]; raws=[]
        for (branch,stage,split,source),subset in sorted(grouped.items()):
            rel=f"{branch}/{stage}/{split}/{source}/part-00000.jsonl"
            raw=write_jsonl(root/rel,subset,truncate=(mode=="truncate_"+side))
            path=root/rel
            manifests[rel]={"rows":len(subset),"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
            descriptors.append({"relative_path":rel,"rows":len(subset),"bytes":len(raw),
                "sha256":hashlib.sha256(raw).hexdigest(),"stat":snap(path)})
            paths.append(rel);raws.append(raw)
        return manifests,descriptors,paths,raws
    pmanifest,pinput,parent_paths,parent_raws=write_set(parent,parent_rows,"parent")
    cmanifest,cinput,child_paths,child_raws=write_set(child,child_rows,"child")
    pstatus={"status":"CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE","counts":{"processed":max(5,len(parent_rows)+1)},
             "outputs":pmanifest}
    (parent/"curation_status.json").write_bytes(canonical(pstatus)+b"\n")
    parent_status_sha=hashlib.sha256((parent/"curation_status.json").read_bytes()).hexdigest()
    cohort_rows={}
    for row in parent_rows:
        branch="rl" if row["metadata"]["use"].startswith("rl_") else "sft"
        key=branch+"."+row["split"];cohort_rows[key]=cohort_rows.get(key,0)+1
    audit={"status":"PASS_SELECTED_PAYLOAD_IDENTITY_ALL_INPUT_SPLIT_AND_FAMILY_HOLD_AUDIT_NOT_RELEASE",
        "curation_status_sha256":parent_status_sha,"final_data_release_issued":False,
        "counts":{"input_records":max(5,len(parent_rows)+1),"selected_records":len(parent_rows)},
        "cohort_rows":cohort_rows,"source_and_input_pins":{"synthetic.py":"c"*64},
        "contract_audit_sha256":"d"*64}
    audit_path=base/"parent-family-audit.json";audit_raw=canonical(audit)+b"\n";audit_path.write_bytes(audit_raw)
    cstatus={"status":"CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE","scope":{"generation":"synthetic-global-V5"},
              "outputs":cmanifest}
    if scoped:
        parent_contract=audit["contract_audit_sha256"]
        cstatus["scoped_recipe"]={"parent_status_sha256":parent_status_sha,
            "parent_audit_sha256":scoped_audit_binding or parent_contract,
            "selector":{"branch":"sft"},
            "global_constraints":{"parent_status_sha256":parent_status_sha,
                "parent_audit_sha256":scoped_audit_binding or parent_contract,
                "family_evidence_sha256":"e"*64,
                "family_evidence_schema":"yuformer-sft-global-family-split-evidence-v1"}}
    (child/"curation_status.json").write_bytes(canonical(cstatus)+b"\n")
    worker_stat=snap(WORKER); worker_size=WORKER.stat().st_size
    status_desc=lambda root:{"relative_path":"curation_status.json","sha256":hashlib.sha256((root/"curation_status.json").read_bytes()).hexdigest(),
        "bytes":(root/"curation_status.json").stat().st_size,"stat":snap(root/"curation_status.json")}
    now=datetime.now(timezone.utc).replace(microsecond=0)
    issued=now-timedelta(seconds=1);expires=now+timedelta(minutes=30)
    if ticket_time_mode=="old": issued=now-timedelta(hours=2);expires=now-timedelta(minutes=90)
    elif ticket_time_mode=="expired": issued=now-timedelta(minutes=20);expires=now-timedelta(minutes=1)
    elif ticket_time_mode=="long": expires=now+timedelta(hours=2)
    cap=(32<<30)-(16<<20)
    ticket={"schema":"selected-parent-subset-proof-ticket-v3","issued_at_utc":issued.isoformat(),
        "expires_at_utc":expires.isoformat(),"ticket_id":"synthetic-proof-ticket",
        "all_layer_read_cap_bytes":cap,"expected_removed_rows":len(parent_rows)-len(child_rows),
        "outer_output_read_cap_bytes":1<<20,
        "worker":{"path":str(WORKER),"sha256":hashlib.sha256(WORKER.read_bytes()).hexdigest(),"bytes":worker_size,"stat":worker_stat},
        "parent_family_audit":{"path":str(audit_path.resolve()),"sha256":hashlib.sha256(audit_raw).hexdigest(),
            "bytes":len(audit_raw),"stat":snap(audit_path)},
        "parent":{"path":str(parent.resolve()),"stat":snap(parent),"status":status_desc(parent),"shards":pinput},
        "child":{"path":str(child.resolve()),"stat":snap(child),"status":status_desc(child),"shards":cinput}}
    ticket_path=base/"ticket.json";ticket_raw=canonical(ticket);ticket_path.write_bytes(ticket_raw)
    if cap_delta:
        ticket["all_layer_read_cap_bytes"]=1
        ticket_raw=canonical(ticket)
        ticket_path.write_bytes(ticket_raw)
    out=base/"out";scratch=base/"scratch"
    if mode=="missing_child_shard": (child/child_paths[0]).unlink()
    return ticket_path,hashlib.sha256(ticket_raw).hexdigest(),out,scratch

def run_case(base, **kwargs):
    ticket,digest,out,scratch=build_case(base,**kwargs)
    cap=json.loads(ticket.read_text())["all_layer_read_cap_bytes"]
    proc=subprocess.run([sys.executable,str(WORKER),"--ticket",str(ticket),"--ticket-sha256",digest,
        "--all-layer-read-cap-bytes",str(cap),
        "--out",str(out),"--scratch",str(scratch)],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,timeout=30,close_fds=True)
    return proc,out,scratch

class SubsetProofCLITests(unittest.TestCase):
    def test_exact_proper_subset_positive(self):
        with tempfile.TemporaryDirectory() as td:
            proc,out,scratch=run_case(Path(td))
            self.assertEqual(proc.returncode,0,proc.stderr)
            proof=json.loads((out/"subset_proof.json").read_text())
            self.assertEqual(proof["status"],"PASS_EXACT_CANONICAL_RECORD_PROPER_SUBSET_NOT_RELEASE")
            self.assertEqual((proof["parent_rows_scanned"],proof["child_rows_scanned"],proof["removed_rows"]),(4,3,1))
            self.assertEqual(proof["semantic_release"],"OPEN")
            self.assertLessEqual(proof["pre_reserved_input_upper_bound_total"]+
                                 proof["outer_scope_reservations_total"],32<<30)
            self.assertEqual(proof["all_layer_read_cap_bytes"],(32<<30)-(16<<20))
            self.assertFalse(scratch.exists())
    def test_scoped_child_uses_parent_contract_audit_sha_not_audit_file_sha(self):
        with tempfile.TemporaryDirectory() as td:
            proc,out,_=run_case(Path(td),scoped=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertTrue((out/"subset_proof.json").is_file())
        with tempfile.TemporaryDirectory() as td:
            proc,out,_=run_case(Path(td),scoped=True,scoped_audit_binding="f"*64)
            self.assertEqual(proc.returncode,2)
            self.assertFalse((out/"subset_proof.json").exists())

    def test_mixed_sft_rl_splits_form_a_full_pool_subset(self):
        with tempfile.TemporaryDirectory() as td:
            parent=[record(0,split="train"),record(1,split="validation"),record(2,split="test"),
                    record(3,use="rl_math",split="train"),record(4,use="rl_code",split="validation"),
                    record(5,use="rl_math",split="test")]
            child=[parent[0],parent[1],parent[3],parent[4]]
            proc,out,_=run_case(Path(td),parent_rows=parent,child_rows=child)
            self.assertEqual(proc.returncode,0,proc.stderr)
            proof=json.loads((out/"subset_proof.json").read_text())
            self.assertEqual((proof["parent_rows_scanned"],proof["child_rows_scanned"],proof["removed_rows"]),(6,4,2))
            self.assertEqual(proof["parent_coverage_dimensions"]["branch"]["distinct_values"],2)

    def test_record_branch_must_match_selected_shard_path(self):
        with tempfile.TemporaryDirectory() as td:
            parent=[record(i) for i in range(4)];child=parent[:3]
            proc,out,_=run_case(Path(td),parent_rows=parent,child_rows=child,misplace_child_branch=True)
            self.assertEqual(proc.returncode,2)
            self.assertFalse((out/"subset_proof.json").exists())
    def test_unchanged_records_cannot_be_moved_between_curriculum_split_or_source_paths(self):
        for dimension in ("stage","split","source"):
            with tempfile.TemporaryDirectory() as td:
                proc,out,_=run_case(Path(td),misplace_child_cohort=dimension)
                self.assertEqual(proc.returncode,2)
                self.assertFalse((out/"subset_proof.json").exists())

    def test_changed_full_record_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            parent=[record(i) for i in range(4)]
            child=[record(0,content="tampered"),*parent[1:3]]
            proc,out,_=run_case(Path(td),parent_rows=parent,child_rows=child)
            self.assertEqual(proc.returncode,2);self.assertFalse((out/"subset_proof.json").exists())
    def test_source_revision_use_split_family_and_messages_relabels_rejected(self):
        mutations=[
            lambda r:r.update(split="validation"),
            lambda r:r.update(source_revision="f"*64),
            lambda r:r["metadata"].update(use="rl_math"),
            lambda r:r["metadata"].update(source_id="other-source"),
            lambda r:r["metadata"]["curation"].update(canonical_question_sha256="f"*64),
            lambda r:r["messages"][0].update(content="edited prompt"),
        ]
        for mutate in mutations:
            with tempfile.TemporaryDirectory() as td:
                parent=[record(i) for i in range(4)];changed=record(0);mutate(changed)
                proc,out,_=run_case(Path(td),parent_rows=parent,child_rows=[changed,*parent[1:3]])
                self.assertEqual(proc.returncode,2);self.assertFalse((out/"subset_proof.json").exists())
    def test_unseen_child_sample_rejected_even_when_count_is_a_strict_reduction(self):
        with tempfile.TemporaryDirectory() as td:
            parent=[record(i) for i in range(5)]
            child=[parent[0],parent[1],record(99)]
            proc,out,_=run_case(Path(td),parent_rows=parent,child_rows=child)
            self.assertEqual(proc.returncode,2);self.assertFalse((out/"subset_proof.json").exists())
    def test_duplicate_parent_and_child_ids_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            row=record(0);proc,out,_=run_case(Path(td),parent_rows=[row,row,record(1),record(2)])
            self.assertEqual(proc.returncode,2);self.assertFalse((out/"subset_proof.json").exists())
        with tempfile.TemporaryDirectory() as td:
            rows=[record(0),record(1),record(2),record(3)]
            proc,out,_=run_case(Path(td),parent_rows=rows,child_rows=[rows[0],rows[0],rows[1]])
            self.assertEqual(proc.returncode,2);self.assertFalse((out/"subset_proof.json").exists())
    def test_truncated_line_and_missing_shard_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            proc,out,_=run_case(Path(td),mode="truncate_child")
            self.assertEqual(proc.returncode,2);self.assertFalse((out/"subset_proof.json").exists())
            failure=json.loads((out/"failure_ledger.json").read_text())
            self.assertEqual(failure["phase"],"child_scan")
            self.assertGreater(failure["actual_bytes_read_total"],0)
            self.assertGreaterEqual(failure["reserved_bytes_upper_bound_total"],
                                    failure["actual_bytes_read_total"])
        with tempfile.TemporaryDirectory() as td:
            proc,out,_=run_case(Path(td),mode="missing_child_shard")
            self.assertEqual(proc.returncode,2);self.assertFalse((out/"subset_proof.json").exists())
    def test_all_layer_cap_rejects_before_shard_scan(self):
        with tempfile.TemporaryDirectory() as td:
            proc,out,_=run_case(Path(td),cap_delta=-1)
            self.assertEqual(proc.returncode,2);self.assertFalse((out/"subset_proof.json").exists())
            if out.exists():
                failure=json.loads((out/"failure_ledger.json").read_text())
                self.assertFalse(failure["proof_published"])
                self.assertNotIn("root_ticket",failure["reserved_bytes_upper_bound_by_role"])
    def test_external_ticket_digest_and_changed_manifest_fail(self):
        with tempfile.TemporaryDirectory() as td:
            ticket,digest,out,scratch=build_case(Path(td))
            proc=subprocess.run([sys.executable,str(WORKER),"--ticket",str(ticket),"--ticket-sha256","0"*64,
                "--all-layer-read-cap-bytes",str((32<<30)-(16<<20)),
                "--out",str(out),"--scratch",str(scratch)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
            self.assertEqual(proc.returncode,2);self.assertFalse((out/"subset_proof.json").exists())
            failure=json.loads((out/"failure_ledger.json").read_text())
            self.assertEqual(failure["phase"],"ticket_read")
            self.assertGreater(failure["actual_bytes_read_total"],0)
        with tempfile.TemporaryDirectory() as td:
            ticket,digest,out,scratch=build_case(Path(td))
            raw=ticket.read_bytes().replace(b"expected_removed_rows",b"expected_removed_rows",1)
            raw+=b" "
            ticket.write_bytes(raw)
            proc=subprocess.run([sys.executable,str(WORKER),"--ticket",str(ticket),"--ticket-sha256",digest,
                "--all-layer-read-cap-bytes",str((32<<30)-(16<<20)),
                "--out",str(out),"--scratch",str(scratch)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
            self.assertEqual(proc.returncode,2);self.assertFalse((out/"subset_proof.json").exists())

    def test_memory_guard_raw_and_effective_floors(self):
        spec=importlib.util.spec_from_file_location("subset_worker_for_contract_tests",WORKER)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module._admit_memory({"raw_headroom_bytes":17<<30,"effective_headroom_bytes":32<<30,
                              "under_oom":False})
        for observation in (
            {"raw_headroom_bytes":(17<<30)-1,"effective_headroom_bytes":40<<30,"under_oom":False},
            {"raw_headroom_bytes":20<<30,"effective_headroom_bytes":(32<<30)-1,"under_oom":False},
            {"raw_headroom_bytes":20<<30,"effective_headroom_bytes":40<<30,"under_oom":True},
        ):
            with self.assertRaises(module.ProofError): module._admit_memory(observation)

    def test_source_revision_schema_accepts_40_to_64_hex(self):
        spec=importlib.util.spec_from_file_location("subset_worker_revision_contract_tests",WORKER)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        base=record(22)
        for revision in ("a"*40,"b"*64):
            candidate=json.loads(json.dumps(base));candidate["source_revision"]=revision
            module._record_projection(candidate)
        for revision in ("a"*39,"a"*65,"g"*40):
            candidate=json.loads(json.dumps(base));candidate["source_revision"]=revision
            with self.assertRaises(module.ProofError): module._record_projection(candidate)

    def test_safe_read_closes_file_descriptor_after_sha_rejection(self):
        spec=importlib.util.spec_from_file_location("subset_worker_fd_contract_tests",WORKER)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"synthetic.bin";path.write_bytes(b"synthetic")
            st=snap(path);before=len(os.listdir("/proc/self/fd"))
            desc={"relative_path":"synthetic.bin","bytes":9,"sha256":"0"*64,"stat":st}
            with self.assertRaises(module.ProofError):
                module._safe_read(str(path),desc,module.ReadBudget(1<<20),"synthetic_fd_test",1<<20)
            after=len(os.listdir("/proc/self/fd"))
            self.assertEqual(after,before)

    def test_cap_rejection_writes_private_ledger_before_ticket_read(self):
        with tempfile.TemporaryDirectory() as td:
            ticket,digest,out,scratch=build_case(Path(td))
            proc=subprocess.run([sys.executable,str(WORKER),"--ticket",str(ticket),"--ticket-sha256",digest,
                "--all-layer-read-cap-bytes","1","--out",str(out),"--scratch",str(scratch)],
                stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30,close_fds=True)
            self.assertEqual(proc.returncode,2)
            failure=json.loads((out/"failure_ledger.json").read_text())
            self.assertEqual(failure["phase"],"preflight")
            self.assertFalse(failure["proof_published"])
            self.assertNotIn("root_ticket",failure["reserved_bytes_upper_bound_by_role"])
            self.assertFalse((out/"subset_proof.json").exists())
            self.assertFalse(scratch.exists())

    def test_injected_memory_refusal_writes_ledger_without_ticket_read(self):
        spec=importlib.util.spec_from_file_location("subset_worker_memory_ledger_tests",WORKER)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as td:
            ticket,digest,out,scratch=build_case(Path(td))
            module._preflight=lambda budget:{"raw_headroom_bytes":(17<<30)-1,
                "effective_headroom_bytes":32<<30,"under_oom":False}
            with self.assertRaises(module.ProofError):
                module.prove(str(ticket),digest,(32<<30)-(16<<20),str(out),str(scratch))
            failure=json.loads((out/"failure_ledger.json").read_text())
            self.assertEqual(failure["phase"],"preflight")
            self.assertEqual(failure["actual_bytes_read_total"],0)
            self.assertNotIn("root_ticket",failure["reserved_bytes_upper_bound_by_role"])
            self.assertFalse((out/"subset_proof.json").exists())

    def test_old_expired_and_oversized_ticket_windows_rejected(self):
        for mode in ("old","expired","long"):
            with tempfile.TemporaryDirectory() as td:
                proc,out,_=run_case(Path(td),ticket_time_mode=mode)
                self.assertEqual(proc.returncode,2)
                self.assertFalse((out/"subset_proof.json").exists())
                failure=json.loads((out/"failure_ledger.json").read_text())
                self.assertEqual(failure["phase"],"ticket_validation")

if __name__=="__main__":
    unittest.main()

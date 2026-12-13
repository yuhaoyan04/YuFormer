"""Source-only synthetic tests for V4. NOT_RUN; no runtime fixture is embedded."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import collector_candidate as candidate
import stage_collector_v3 as stage_v3


def _scope(**overrides):
    now = datetime.datetime.now(datetime.timezone.utc)
    obj = {
        "schema": candidate.SCHEMA,
        "issued_at_utc": (now-datetime.timedelta(seconds=2)).isoformat(),
        "expires_at_utc": (now+datetime.timedelta(minutes=5)).isoformat(),
        "plan_path": "/synthetic/plan.json", "plan_sha256": "a"*64,
        "native_ticket_path": "/synthetic/ticket.json", "native_ticket_sha256": "b"*64,
        "builder_authority_path":"/synthetic/builder-authority.json",
        "builder_result_path":"/synthetic/builder-result.json","builder_result_sha256":"f"*64,
        "builder_authority_sha256":"1"*64,"builder_sha256":"2"*64,
        "parent_scope_cap_bytes":64<<20,
        "stage_seq_len": 16384, "stage_run": "/synthetic/training-16384",
        "attempt_id": "attempt-synthetic-1", "step": 7152, "runtime_identity_sha256": "c"*64,
        "resolved_config_sha256": "d"*64,
        "checkpoint_path": "/synthetic/training-16384/checkpoint/step-7152",
        "collector_sha256": "e"*64, "worker_sha256": candidate.WORKER_SHA256,
        "global_read_cap_bytes": 64 << 20, "worker_timeout_seconds": 90,
        "scope_id": "synthetic-ticket-1",
    }
    obj.update(overrides)
    return obj


def _builder_authority(ticket, collector_cap, builder_sha):
    pins={row["role"]:row for row in ticket["file_pins"]}
    checkpoint=Path(ticket["checkpoint_path"])
    run=checkpoint.parent.parent
    now=datetime.datetime.now(datetime.timezone.utc)
    return {
        "schema":"long-native-ticket-authority-v1","authority_id":"synthetic-root-authority",
        "issued_at_utc":now.isoformat(),"expires_at_utc":(now+datetime.timedelta(minutes=10)).isoformat(),
        "scope_cap_bytes":64<<20,"builder_read_cap_bytes":8<<20,
        "worker_all_layer_byte_cap":48<<20,"metadata_byte_cap":8<<20,
        "control_payload_byte_cap":32<<20,"collector_reserved_read_cap_bytes":collector_cap,
        "stage":{"stage_run_path":str(run),"seq_len":ticket["seq_len"],"attempt_id":ticket["attempt_id"],
                 "step":ticket["step"],"micro_batch_size":ticket["micro_batch_size"],
                 "grad_accum":ticket["grad_accum"],"world_size":8},
        "run_identity":{"path":ticket["run_identity_path"],
            "file_sha256":ticket["run_identity_file_sha256"],"identity_sha256":ticket["run_identity_sha256"],
            "stat":pins["identity"]["stat"]},
        "resolved_config":{"path":ticket["resolved_config_path"],
            "sha256":ticket["resolved_config_file_sha256"],"stat":pins["resolved_config"]["stat"]},
        "reference_metadata":{"path":ticket["reference_metadata_path"],
            "sha256":ticket["reference_metadata_sha256"],"stat":pins["reference_metadata"]["stat"]},
        "checkpoint":{"path":ticket["checkpoint_path"],"stat":ticket["checkpoint_dir_stat"],
            "metadata":{"path":ticket["metadata_path"],"sha256":ticket["metadata_sha256"],
                        "stat":pins["checkpoint_metadata"]["stat"]},
            "shards":[{"path":row["path"],"stat":row["stat"]}
                      for row in ticket["file_pins"] if row["role"]=="checkpoint_shard"]},
        "optimizer_roster":{"counter_keys":ticket["counter_keys"],"lr_keys":ticket["lr_keys"],
                            "rng_key":ticket["rng_key"]},
        "source_pins":{"builder_sha256":builder_sha,"worker_sha256":candidate.WORKER_SHA256,
            "decoder_sha256":candidate.DECODER_SHA256}}


def _canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


class HardenedV3ReadExtentTests(unittest.TestCase):
    def test_growth_is_rejected_without_reading_past_fstat_extent(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "bounded.json")
            with open(path, "wb") as handle: handle.write(b"abc")
            real_read = os.read; requests = []; grew = [False]
            def grow_then_read(fd, n):
                requests.append(n)
                if not grew[0]:
                    grew[0] = True
                    with open(path, "ab") as handle: handle.write(b"unadmitted")
                return real_read(fd, n)
            entry = {"id":"sample","path":"bounded.json","kind":"json","max_bytes":32}
            with mock.patch.object(stage_v3.os, "read", side_effect=grow_then_read):
                with self.assertRaises(stage_v3.CollectorError):
                    stage_v3.BoundedReader(root,64).read(entry)
            self.assertEqual(requests, [3])

    def test_plan_growth_is_rejected_without_extra_extent_read(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "plan.json"); raw = b"{}"
            with open(path, "wb") as handle: handle.write(raw)
            real_read = os.read; requests = []; grew = [False]
            def grow_then_read(fd, n):
                requests.append(n)
                if not grew[0]:
                    grew[0] = True
                    with open(path, "ab") as handle: handle.write(b" ")
                return real_read(fd, n)
            with mock.patch.object(stage_v3.os, "read", side_effect=grow_then_read):
                with self.assertRaises(stage_v3.CollectorError):
                    stage_v3._read_plan(path, hashlib.sha256(raw).hexdigest())
            self.assertEqual(requests, [len(raw)])

    def test_short_read_fails_closed_at_admitted_extent(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "short.json")
            with open(path, "wb") as handle: handle.write(b"abcd")
            real_read = os.read; requests = []
            def short_read(fd, n):
                requests.append(n)
                if len(requests) == 1: return b""
                return real_read(fd,n)
            entry = {"id":"sample","path":"short.json","kind":"json","max_bytes":16}
            with mock.patch.object(stage_v3.os, "read", side_effect=short_read):
                with self.assertRaises(stage_v3.CollectorError):
                    stage_v3.BoundedReader(root,64).read(entry)
            self.assertEqual(requests, [4])


class WorkerBoundaryTests(unittest.TestCase):
    def test_nonfinite_json_exponents_rejected(self):
        for raw in (b'{"x":1e999}', b'{"x":-1e999}', b'{"x":NaN}'):
            with self.subTest(raw=raw), self.assertRaises(candidate.AdmissionError):
                candidate._json(raw)

    def test_pass_payload_with_nonzero_child_status_rejected(self):
        payload = b'{"status":"PASS_TICKETED_METADATA_AND_SELECTED_CONTROL_CHECKS"}\n'
        with self.assertRaises(candidate.AdmissionError):
            candidate._completed_worker_json(2, payload, b"")
        result = candidate._completed_worker_json(0, payload, b"")
        self.assertTrue(result["status"].startswith("PASS_"))

    def test_temp_output_cap_checked_before_read(self):
        with tempfile.TemporaryFile() as handle:
            handle.write(b"ok"); handle.flush()
            self.assertEqual(candidate._read_bounded_temp(handle, 16, "synthetic"), b"ok")
        with tempfile.TemporaryFile() as handle:
            handle.write(b"x"*(16+1)); handle.flush()
            with self.assertRaises(candidate.AdmissionError):
                candidate._read_bounded_temp(handle, 16, "synthetic" )


class ScopeTests(unittest.TestCase):
    def test_fresh_scope_and_external_hash(self):
        raw = json.dumps(_scope(), sort_keys=True, separators=(",", ":")).encode()
        got = candidate._scope(raw, hashlib.sha256(raw).hexdigest())
        self.assertEqual(got["attempt_id"], "attempt-synthetic-1")
        with self.assertRaises(candidate.AdmissionError):
            candidate._scope(raw, "0"*64)

    def test_expired_scope_and_checkpoint_escape_fail_closed(self):
        old = datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(hours=2)
        raw = json.dumps(_scope(issued_at_utc=(old-datetime.timedelta(minutes=1)).isoformat(),
            expires_at_utc=old.isoformat()), sort_keys=True).encode()
        with self.assertRaises(candidate.AdmissionError):
            candidate._scope(raw, hashlib.sha256(raw).hexdigest())
        raw = json.dumps(_scope(checkpoint_path="/synthetic/elsewhere/checkpoint/step-7152"),
                         sort_keys=True).encode()
        with self.assertRaises(candidate.AdmissionError):
            candidate._scope(raw, hashlib.sha256(raw).hexdigest())

    def test_measuring_phase_is_not_worker_admissible(self):
        health = {"status":"MEASURING_CANDIDATE_16384", "stage_seq_len":16384}
        selected = stage_v3._chain_selection(health, {"expected_stage_runs":{
            "16384":"/synthetic/training-16384", "65536":"/synthetic/training-65536"}})
        self.assertEqual(selected[2], "measuring_candidate")
        self.assertNotEqual(selected[2], "training")

    def test_native_ticket_attempt_or_identity_mismatch_rejected(self):
        # A root-produced synthetic plan/output and worker ticket are supplied by
        # the end-to-end fixture builder; these tests target the join boundary.
        plan = {"authorized_root":"/synthetic", "allowlist":[
            {"id":"identity","path":"training-16384/run_identity.json"},
            {"id":"config","path":"training-16384/resolved_config.yaml"}],
            "stage_bindings":{"16384":{"identity_id":"identity", "resolved_config_id":"config",
                "expected_updates":7152}}}
        outputs = {"read_accounting":{"files":[
            {"id":"identity","sha256":"e"*64}, {"id":"config","sha256":"f"*64}]}}
        scope = _scope(runtime_identity_sha256="c"*64, resolved_config_sha256="f"*64)
        ticket = {key:None for key in candidate.TICKET_FIELDS}
        ticket.update({"seq_len":16384,"attempt_id":"wrong-attempt",
            "run_identity_sha256":"c"*64,"resolved_config_file_sha256":"f"*64,
            "checkpoint_path":scope["checkpoint_path"],"all_layer_byte_cap":1024,
            "decoder_sha256":candidate.DECODER_SHA256,"step":7152})
        with self.assertRaises(candidate.AdmissionError):
            candidate._bind_ticket(ticket,scope,outputs,plan)

    def test_builder_result_sha_authority_and_ledger_are_required(self):
        scope=_scope()
        read_roles={"authority","builder_source","worker_source","metadata_decoder_source",
            "control_decoder_source","rng_decoder_source","identity","resolved_config",
            "reference_metadata","checkpoint_metadata"}
        source_roles={"builder_source":"2"*64,"worker_source":"3"*64,
            "metadata_decoder_source":"4"*64,"control_decoder_source":"5"*64,
            "rng_decoder_source":"6"*64}
        good={"schema":"long-native-worker-ticket-builder-result-v1",
            "status":"NOT_EXECUTED_TICKET_CANDIDATE","qualification":"NOT_RUN",
            "authority_sha256":scope["builder_authority_sha256"],"authority_id":"synthetic",
            "ticket_candidate":{},"builder_read_bytes":{k:(1 if k=="authority" else 0) for k in read_roles},
            "builder_source_sha256":source_roles,"builder_read_bytes_total":1,
            "collector_budget_reserved_bytes":2,"worker_budget_reserved_bytes":3,
            "scope_budget_reserved_bytes":6,"scope_cap_bytes":64<<20,
            "attempt_provenance_status":"AUTHORITY_ATTEMPT_LABEL_ONLY_CURRENT_ATTEMPT_FILE_NOT_READ",
            "formal_release":False}
        source_roles["builder_source"]=scope["builder_sha256"]
        invoke=lambda value: candidate._bind_builder_result(value,scope,{},b"{}",{}, {}, [])
        with self.assertRaises(candidate.AdmissionError):
            invoke(good)
        bad=dict(good); bad["authority_sha256"]="9"*64
        with self.assertRaises(candidate.AdmissionError): invoke(bad)
        bad=dict(good); bad["builder_read_bytes_total"]=1
        with self.assertRaises(candidate.AdmissionError): invoke(bad)
        bad=dict(good); bad["formal_release"]=True
        with self.assertRaises(candidate.AdmissionError): invoke(bad)

    def test_v3_source_pin_propagates_to_exact_candidate_bytes(self):
        path=Path(stage_v3.__file__)
        self.assertEqual(candidate.V3_SHA256,hashlib.sha256(path.read_bytes()).hexdigest())

    def test_full_cli_synthetic_stage_to_real_worker(self):
        """Full synthetic V3 chain join followed by the actual bounded V5 worker.

        This test imports only the approved synthetic worker fixture builder,
        builds DCP files in a temporary directory, starts a disposable tiny
        controller, then invokes the real candidate CLI and worker subprocess.
        No production runtime path or checkpoint is consulted.
        """
        import importlib.util
        import time
        base = Path(candidate.__file__).resolve().parent
        helper_path = base/"source_closure"/"worker_v5"/"synthetic_worker_fixture_builder_source.py"
        sys.path.insert(0, str(base))
        try:
            spec = importlib.util.spec_from_file_location("_synthetic_worker_fixture_builder", helper_path)
            helper = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = helper
            spec.loader.exec_module(helper)
        finally:
            sys.path.remove(str(base))
        fixture = helper._read_fixture()
        collector_sha = hashlib.sha256(Path(candidate.__file__).read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory(prefix="stage-native-v5-synthetic-") as td:
            case_root = Path(td)
            authorized_root = Path(os.path.commonpath((str(base), str(case_root))))
            output_dir = case_root/"output"; output_dir.mkdir()
            worker_root = case_root/"worker-case"; worker_root.mkdir()
            stage_run = output_dir/"training-16384"
            chain_config = case_root/"chain-config.json"
            config_raw = b'{"synthetic_stage_test":true}\n'
            chain_config.write_bytes(config_raw)
            config_sha = hashlib.sha256(config_raw).hexdigest()
            health_path = case_root/"health.json"
            entry_path = case_root/"tiny_controller.py"
            entry_path.write_text(
                "import datetime,json,os,sys,time\n"
                "args=sys.argv; cfg=args[args.index('--config')+1]; health=args[args.index('--health')+1]; "
                "run=args[args.index('--run')+1]; cfgsha=args[args.index('--cfg-sha')+1]\n"
                "row={'status':'TRAINING_PRODUCTION_16384','stage_seq_len':16384,"
                "'stage_run':run,'config_sha256':cfgsha,'pid':os.getpid(),"
                "'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}\n"
                "with open(health,'w',encoding='utf-8') as f: json.dump(row,f); f.flush(); os.fsync(f.fileno())\n"
                "time.sleep(120)\n", encoding="utf-8")
            controller = subprocess.Popen([sys.executable,str(entry_path),"--config",str(chain_config),
                "--health",str(health_path),"--run",str(stage_run),"--cfg-sha",config_sha],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,close_fds=True)
            try:
                deadline=time.monotonic()+10
                while not health_path.exists() and time.monotonic()<deadline: time.sleep(0.02)
                self.assertTrue(health_path.is_file(), "synthetic controller did not publish health")
                proc_stat=Path("/proc")/str(controller.pid)/"stat"
                proc_cmd=Path("/proc")/str(controller.pid)/"cmdline"
                stat_raw=proc_stat.read_bytes(); close=stat_raw.rfind(b")")
                self.assertGreaterEqual(close,0)
                start_ticks=int(stat_raw[close+2:].split()[19])
                cmdline=proc_cmd.read_bytes()
                cmdline_sha=hashlib.sha256(cmdline).hexdigest()

                worker_ticket, ticket_path, _, _, _ = helper._build_case(worker_root,fixture)
                old_run=worker_root/"run"
                os.replace(old_run,stage_run)
                def move_path(value):
                    prefix=str(old_run)+os.sep
                    return str(stage_run)+value[len(str(old_run)):] if value.startswith(prefix) else value
                for key in ("run_identity_path","resolved_config_path","checkpoint_path","metadata_path"):
                    worker_ticket[key]=move_path(worker_ticket[key])
                for row in worker_ticket["file_pins"]:
                    row["path"]=move_path(row["path"])
                    row["stat"]=helper._snapshot(Path(row["path"]))
                for row in worker_ticket["control_rows"]: row["path"]=move_path(row["path"])
                worker_ticket["checkpoint_dir_stat"]=helper._snapshot(Path(worker_ticket["checkpoint_path"]))
                worker_ticket["attempt_id"]="synthetic-stage-attempt-1"
                ticket_path.write_text(json.dumps(worker_ticket,sort_keys=True,separators=(",",":"),allow_nan=False),
                                       encoding="utf-8")
                ticket_path_s=str(ticket_path.resolve())
                ticket_sha=hashlib.sha256(ticket_path.read_bytes()).hexdigest()

                prep_config=output_dir/"pretrain-final-context-16384.yaml"
                prep_env=output_dir/"pretrain-final-context-16384.env"
                prep_config.write_bytes(b"synthetic: true\n")
                prep_env.write_bytes(b"synthetic: true\n")
                prep={"status":"PASS_PREPARED_PRODUCTION_CONTEXT_STAGE","seq_len":16384,
                    "config":str(prep_config),"env":str(prep_env),
                    "config_sha256":hashlib.sha256(prep_config.read_bytes()).hexdigest(),
                    "env_sha256":hashlib.sha256(prep_env.read_bytes()).hexdigest(),
                    "target_labels":7152*4194304,"source_inputs":{}}
                prep_path=output_dir/"preparation.json"
                prep_path.write_text(json.dumps(prep,sort_keys=True,separators=(",",":")),encoding="utf-8")
                attempt={"status":"RUNNING","attempt_id":worker_ticket["attempt_id"],
                    "identity_sha256":worker_ticket["run_identity_sha256"]}
                attempt_path=stage_run/"current_attempt.json"
                attempt_path.write_text(json.dumps(attempt,sort_keys=True,separators=(",",":")),encoding="utf-8")
                identity_path=Path(worker_ticket["run_identity_path"])
                config_path=Path(worker_ticket["resolved_config_path"])

                entries=[]
                def add(identifier,path,role,kind,max_bytes,expected=None,optional=False):
                    relative=str(Path(path).resolve().relative_to(authorized_root))
                    row={"id":identifier,"path":relative,"role":role,"kind":kind,
                         "max_bytes":max_bytes,"expected_sha256":expected}
                    if optional: row["optional"]=True
                    entries.append(row); return row
                def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
                health= json.loads(health_path.read_text(encoding="utf-8"))
                health_row=add("health",health_path,"chain_health","json",4096,sha(health_path))
                cfg_row=add("chaincfg",chain_config,"opaque_config","opaque_sha256_only",len(config_raw),config_sha)
                entry_row=add("entrysrc",entry_path,"source_bytes","opaque_sha256_only",entry_path.stat().st_size,sha(entry_path))
                pipeline=base/"source_closure"/"context_pipeline.py"
                pipeline_row=add("pipelinesrc",pipeline,"source_bytes","opaque_sha256_only",pipeline.stat().st_size,sha(pipeline))
                collector_file=base/"stage_collector_v3.py"
                collector_row=add("collectorsrc",collector_file,"source_bytes","opaque_sha256_only",collector_file.stat().st_size,sha(collector_file))
                stagecfg_row=add("stagecfg",config_path,"opaque_config","opaque_sha256_only",config_path.stat().st_size,sha(config_path))
                env_row=add("stageenv",prep_env,"opaque_config","opaque_sha256_only",prep_env.stat().st_size,sha(prep_env))
                prep_row=add("preparation",prep_path,"preparation","json",4096,sha(prep_path))
                identity_row=add("identity",identity_path,"run_identity","json",4096,sha(identity_path))
                attempt_row=add("currentattempt",attempt_path,"attempt","json",4096,sha(attempt_path))
                optional_ids=[]
                for identifier,role,name in (
                    ("completion","completion","training_complete.json"),("result","result","result.json"),
                    ("accounting","accounting","training_accounting.json"),("handoff","handoff","checkpoint_handoff.json"),
                    ("audit","audit","checkpoint_audit.json"),("capability","capability_admission","capability.json"),
                    ("parenthandoff","handoff","parent_handoff.json"),("parentidentity","run_identity","parent_identity.json"),
                    ("parentaudit","audit","parent_audit.json"),("longlive","long_observer_live","long_live.json"),
                    ("validationlive","validation_live","validation_live.json")):
                    add(identifier,output_dir/name,role,"json",4096,None,True); optional_ids.append(identifier)
                source_rows={"entrysrc":entry_row,"pipelinesrc":pipeline_row,"collectorsrc":collector_row}
                source_path=lambda row:str((authorized_root/row["path"]).resolve())
                producer_pins={
                    "long_observer_live":{source_path(entry_row):{"sha256":entry_row["expected_sha256"],"file_id":"entrysrc"}},
                    "validation_live":{source_path(pipeline_row):{"sha256":pipeline_row["expected_sha256"],"file_id":"pipelinesrc"}},
                    "native_4k_live":{source_path(collector_row):{"sha256":collector_row["expected_sha256"],"file_id":"collectorsrc"}}
                }
                stage_ids=["preparation","stagecfg","stageenv","identity","currentattempt"]+optional_ids
                plan={"schema":"bounded-stage-collector-plan-v1","authorized_root":str(authorized_root),
                    "max_total_read_bytes":1<<20,"freshness_seconds":300,"observer_freshness_seconds":300,
                    "max_json_depth":48,"max_json_nodes":20000,"allowlist":entries,
                    "controller":{"health_id":"health","config_id":"chaincfg","entry_source_id":"entrysrc",
                        "pipeline_source_id":"pipelinesrc","collector_source_id":"collectorsrc",
                        "entry_script_path":str(entry_path),"config_path":str(chain_config),
                        "pid":controller.pid,"start_ticks":start_ticks,"cmdline_sha256":cmdline_sha,
                        "config_sha256":config_sha},
                    "expected_stage_runs":{"16384":str(stage_run),"65536":str(output_dir/"training-65536")},
                    "read_sets":{"always":["health","chaincfg","entrysrc","pipelinesrc","collectorsrc"],
                        "initializing":[],"formal_wait":[],"stage_16384":stage_ids,"stage_65536":[],
                        "stopped":[],"terminal":[]},
                    "stage_bindings":{"16384":{"seq_len":16384,"authorized_output_dir":str(output_dir),
                        "preparation_id":"preparation","resolved_config_id":"stagecfg","env_id":"stageenv",
                        "identity_id":"identity","attempt_id":"currentattempt","completion_id":"completion",
                        "result_id":"result","accounting_id":"accounting","handoff_id":"handoff","audit_id":"audit",
                        "capability_admission_id":"capability","parent_handoff_id":"parenthandoff",
                        "parent_identity_id":"parentidentity","parent_audit_id":"parentaudit",
                        "long_observer_live_id":"longlive","validation_live_id":"validationlive",
                        "validation_receipt_ids":[],"minimum_validation_receipts":3,
                        "validation_samples_per_domain":1,"handoff_artifact_stat_ids":[],"parent_artifact_stat_ids":[],
                        "expected_updates":7152,"target_labels":7152*4194304,
                        "trusted_source_inputs":{},"validation_source_input_pins":{}}},
                    "formal_4k_bindings":{},"producer_input_pins":producer_pins}
                plan_path=case_root/"plan.json"
                plan_raw=json.dumps(plan,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
                plan_path.write_bytes(plan_raw); plan_sha=hashlib.sha256(plan_raw).hexdigest()
                parsed_plan,plan_bytes=stage_v3._read_plan(str(plan_path),plan_sha)
                prior_v3=stage_v3.collect(parsed_plan,plan_bytes)["read_accounting"]["total_bytes"]
                source_names=("builder.py","collector_candidate.py","stage_collector_v3.py","worker_candidate.py",
                    "dcp_metadata_decoder.py","control_zip_decoder.py","rng_pickle_decoder.py")
                source_total=sum((base/n).stat().st_size for n in source_names)
                builder_path=base/"builder.py"
                builder_sha=sha(builder_path)
                authority_path=case_root/"root-builder-authority.json"
                builder_result_path=case_root/"root-builder-result.json"
                ticket_path=case_root/"root-worker-ticket.json"
                ticket_path_s=str(ticket_path.resolve())
                builder_result_path_s=str(builder_result_path.resolve())
                scope_path=case_root/"root-scope.json"
                parent_cap=64<<20; worker_cap=48<<20; collector_cap=8<<20
                scope={"schema":candidate.SCHEMA,
                    "issued_at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "expires_at_utc":(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(minutes=5)).isoformat(),
                    "plan_path":str(plan_path),"plan_sha256":plan_sha,
                    "native_ticket_path":ticket_path_s,"native_ticket_sha256":"0"*64,
                    "builder_authority_path":str(authority_path.resolve()),
                    "builder_result_path":builder_result_path_s,"builder_result_sha256":"0"*64,
                    "builder_authority_sha256":"0"*64,"builder_sha256":builder_sha,
                    "parent_scope_cap_bytes":parent_cap,
                    "stage_seq_len":16384,"stage_run":str(stage_run),
                    "attempt_id":worker_ticket["attempt_id"],"step":worker_ticket["step"],
                    "runtime_identity_sha256":worker_ticket["run_identity_sha256"],
                    "resolved_config_sha256":worker_ticket["resolved_config_file_sha256"],
                    "checkpoint_path":worker_ticket["checkpoint_path"],"collector_sha256":collector_sha,
                    "worker_sha256":candidate.WORKER_SHA256,"global_read_cap_bytes":collector_cap+worker_cap,
                    "worker_timeout_seconds":90,"scope_id":"synthetic-scope-builder-join"}
                builder_result=None; ticket_raw=None; builder_result_raw=None; scope_raw=None
                for _ in range(12):
                    authority=_builder_authority(worker_ticket,collector_cap,builder_sha)
                    authority_raw=_canonical(authority); authority_path.write_bytes(authority_raw)
                    authority_sha=hashlib.sha256(authority_raw).hexdigest()
                    with tempfile.TemporaryFile() as bout, tempfile.TemporaryFile() as berr:
                        bcp=subprocess.run([sys.executable,str(builder_path),"--authority",str(authority_path),
                            "--authority-sha256",authority_sha,"--scope-cap-bytes",str(parent_cap),
                            "--builder-read-cap-bytes",str(authority["builder_read_cap_bytes"]),
                            "--builder-sha256",builder_sha],stdin=subprocess.DEVNULL,stdout=bout,stderr=berr,
                            cwd="/",timeout=90,close_fds=True,check=False)
                        builder_result_raw=candidate._read_bounded_temp(bout,2<<20,"builder candidate stdout")
                        builder_stderr=candidate._read_bounded_temp(berr,64<<10,"builder candidate stderr")
                    self.assertEqual(bcp.returncode,0,builder_result_raw[-2048:])
                    self.assertFalse(builder_stderr)
                    builder_result=json.loads(builder_result_raw)
                    self.assertEqual(builder_result["status"],"NOT_EXECUTED_TICKET_CANDIDATE")
                    self.assertEqual(builder_result["qualification"],"NOT_RUN")
                    self.assertFalse(builder_result["formal_release"])
                    self.assertEqual(builder_result["authority_sha256"],authority_sha)
                    worker_ticket=builder_result["ticket_candidate"]
                    ticket_raw=_canonical(worker_ticket); ticket_path.write_bytes(ticket_raw)
                    builder_result_path.write_bytes(builder_result_raw)
                    ticket_sha=hashlib.sha256(ticket_raw).hexdigest()
                    builder_result_sha=hashlib.sha256(builder_result_raw).hexdigest()
                    scope.update({"native_ticket_sha256":ticket_sha,
                        "builder_result_sha256":builder_result_sha,
                        "builder_authority_sha256":authority_sha,
                        "global_read_cap_bytes":collector_cap+worker_cap})
                    scope_raw=_canonical(scope)
                    measured_floor=(len(scope_raw)+len(authority_raw)+prior_v3+source_total+
                                    len(builder_result_raw)+len(ticket_raw)+candidate.MAX_WORKER_STREAM_READ_BYTES)
                    preflight_reserve=(len(scope_raw)+source_total+plan["max_total_read_bytes"]+
                        candidate.MAX_BUILDER_AUTHORITY_BYTES+candidate.MAX_BUILDER_RESULT_BYTES+
                        candidate.MAX_TICKET_BYTES+candidate.MAX_WORKER_STREAM_READ_BYTES)
                    exact_collector=max(measured_floor,preflight_reserve)
                    if exact_collector==collector_cap: break
                    collector_cap=exact_collector
                else:
                    self.fail("synthetic B/C/W authority size fixed point did not converge")
                self.assertEqual(builder_result["collector_budget_reserved_bytes"],collector_cap)
                self.assertEqual(builder_result["worker_budget_reserved_bytes"],worker_cap)
                self.assertEqual(builder_result["scope_budget_reserved_bytes"],
                    builder_result["builder_read_bytes_total"]+collector_cap+worker_cap)
                self.assertLessEqual(builder_result["scope_budget_reserved_bytes"],parent_cap)
                self.assertEqual(collector_cap,max(
                    len(scope_raw)+len(authority_raw)+prior_v3+source_total+len(builder_result_raw)+
                        len(ticket_raw)+candidate.MAX_WORKER_STREAM_READ_BYTES,
                    len(scope_raw)+source_total+plan["max_total_read_bytes"]+candidate.MAX_BUILDER_AUTHORITY_BYTES+
                        candidate.MAX_BUILDER_RESULT_BYTES+candidate.MAX_TICKET_BYTES+
                        candidate.MAX_WORKER_STREAM_READ_BYTES))
                scope["global_read_cap_bytes"]=collector_cap+worker_cap
                scope_raw=_canonical(scope); scope_path.write_bytes(scope_raw)
                scope_sha=hashlib.sha256(scope_raw).hexdigest()

                def run_collector(scope_obj):
                    raw_scope=_canonical(scope_obj); scope_path.write_bytes(raw_scope)
                    digest=hashlib.sha256(raw_scope).hexdigest()
                    with tempfile.TemporaryFile() as out_file, tempfile.TemporaryFile() as err_file:
                        child=subprocess.run([sys.executable,candidate.__file__,"--plan",str(plan_path),
                            "--plan-sha256",plan_sha,"--scope",str(scope_path),"--scope-sha256",digest,
                            "--collector-sha256",collector_sha,"--execute-native"],stdin=subprocess.DEVNULL,
                            stdout=out_file,stderr=err_file,timeout=180,close_fds=True,check=False)
                        output=candidate._read_bounded_temp(out_file,2<<20,"outer synthetic CLI stdout")
                        error=candidate._read_bounded_temp(err_file,64<<10,"outer synthetic CLI stderr")
                    return child,output,error

                proc,stdout,stderr=run_collector(scope)
                self.assertEqual(proc.returncode,0,stdout[-2048:])
                self.assertFalse(stderr)
                result=json.loads(stdout)
                self.assertEqual(result["native_evidence"]["status"],
                    "PASS_TICKETED_METADATA_AND_SELECTED_CONTROL_CHECKS")
                self.assertEqual(result["native_evidence"]["stage_run_binding"],
                    "V3_TRAINING_STATUS_MATCHED_FROZEN_EXPECTED_RUN")
                self.assertEqual(result["native_evidence"]["full_checkpoint_tensor_finiteness"],"OPEN")
                self.assertEqual(result["native_evidence"]["adam_moment_tensor_finiteness"],"OPEN")
                self.assertEqual(result["native_evidence"]["rng_engine_restore"],"OPEN")
                self.assertEqual(result["native_evidence"]["stage_provenance"],"OBSERVED_CURRENT_ATTEMPT_ONLY")
                self.assertEqual(result["attempt"]["identity_sha256"],worker_ticket["run_identity_sha256"])
                self.assertLessEqual(result["read_accounting"]["total_bytes"],
                    result["read_accounting"]["global_cap_bytes"])
                join=result["builder_budget_join"]
                self.assertEqual(join["status"],"ROOT_SHA_BOUND_B_C_W_JOIN")
                self.assertEqual((join["builder_bytes_B"],join["collector_bytes_C"],join["worker_cap_W"]),
                    (builder_result["builder_read_bytes_total"],collector_cap,worker_cap))
                self.assertLessEqual(join["measured_collector_actual_bytes"],join["collector_reserved_bytes_C"])
                self.assertEqual(join["parent_cap_P"],parent_cap)
                self.assertLessEqual(join["builder_bytes_B"]+result["read_accounting"]["total_bytes"],parent_cap)

                # One-byte budget mismatch and a result-file digest mismatch both
                # fail before the collector reaches the worker subprocess branch.
                bad_scope=dict(scope); bad_scope["global_read_cap_bytes"]+=1
                bad_proc,bad_stdout,bad_stderr=run_collector(bad_scope)
                self.assertEqual(bad_proc.returncode,2,bad_stdout[-1024:])
                self.assertFalse(bad_stderr)
                self.assertEqual(json.loads(bad_stdout)["status"],"FAIL_CLOSED_NO_QUALIFICATION")
                bad_result=dict(scope); bad_result["builder_result_sha256"]="0"*64
                bad_proc,bad_stdout,bad_stderr=run_collector(bad_result)
                self.assertEqual(bad_proc.returncode,2,bad_stdout[-1024:])
                self.assertFalse(bad_stderr)
                self.assertEqual(json.loads(bad_stdout)["status"],"FAIL_CLOSED_NO_QUALIFICATION")
            finally:
                if controller.poll() is None:
                    controller.terminate()
                    try: controller.wait(timeout=5)
                    except subprocess.TimeoutExpired: controller.kill(); controller.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()

"""Disposable CPU-only candidate-launcher harness; no real nvidia-smi binary."""
from __future__ import annotations

import json
import os
from pathlib import Path

CHAIN_STATUS = "PASS_COMPLETE_4K_WSD_16K_64K_TRAINING_AND_ACTUAL_CAPABILITY_GATES"
IDENTITY = "synthetic-node-fenced-identity"

SITE_CUSTOMIZE = r'''import os, subprocess, sys
from pathlib import Path
_real_check_output = subprocess.check_output
_real_run = subprocess.run

def _mark(name, value="ok"):
    root=Path(os.environ["FAKE_EVENTS_DIR"]); root.mkdir(parents=True, exist_ok=True)
    (root/name).write_text(value, encoding="utf-8")

def _check_output(command, *args, **kwargs):
    if isinstance(command,(list,tuple)) and command and command[0]=="nvidia-smi":
        role=os.environ.get("FAKE_LAUNCH_ROLE","parent")
        _mark("nvidia.query."+role,"simulated-only")
        value="" if role=="parent" else "GPU-FAKE-UUID, 999"
        return value if kwargs.get("text") else value.encode("utf-8")
    return _real_check_output(command,*args,**kwargs)

def _run(command, *, env=None, **kwargs):
    if isinstance(command,(list,tuple)) and "torch.distributed.run" in command:
        child_env=dict(os.environ if env is None else env)
        child_env["FAKE_LAUNCH_ROLE"]="worker"
        script_index=next(i for i,x in enumerate(command) if str(x).endswith("launch_torchtitan_sft.py"))
        child_cmd=[command[0],command[script_index],*command[script_index+1:]]
        child=subprocess.Popen(child_cmd,env=child_env,stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True,close_fds=True)
        try:
            stat_text=Path(f"/proc/{child.pid}/stat").read_text(encoding="ascii")
            tail=stat_text[stat_text.rfind(")")+2:].split()
            start_ticks=int(tail[19])
            _mark("torchrun_worker_identity",f"{child.pid} {start_ticks}")
        except (OSError,ValueError,IndexError):
            _mark("torchrun_worker_identity_unavailable","unknown")
        try:
            rc=child.wait(timeout=15)
            return subprocess.CompletedProcess(command,rc)
        except subprocess.TimeoutExpired:
            try: os.killpg(child.pid,15)
            except ProcessLookupError: pass
            try: child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try: os.killpg(child.pid,9)
                except ProcessLookupError: pass
                child.wait(timeout=2)
            return subprocess.CompletedProcess(command,124)
    return _real_run(command,env=env,**kwargs)

subprocess.check_output=_check_output
subprocess.run=_run
'''

FAKE_CONFIG = r'''import os
from pathlib import Path
from types import SimpleNamespace

def _event(name, value="ok"):
    root=Path(os.environ["FAKE_EVENTS_DIR"]); root.mkdir(parents=True,exist_ok=True)
    (root/(name+"."+os.environ.get("FAKE_LAUNCH_ROLE","parent"))).write_text(value,encoding="utf-8")

class FakeTrainer:
    def train_step(self, data_iterator):
        _event("trainer.train_step")
        return data_iterator
    def train(self):
        self.train_step("synthetic-batch")
        _event("trainer.train")
    def close(self):
        _event("trainer.close")

class FakeConfig:
    def __init__(self):
        self.sft_identity=os.environ.get("FAKE_IDENTITY","synthetic-node-fenced-identity")
        self.training=SimpleNamespace(steps=1,global_batch_size=1,seq_len=16)
        self.checkpoint=SimpleNamespace(require_initial_model_load=False,
            require_full_state_resume=False,initial_load_path=None,
            initial_load_model_only=False)
    def build(self):
        _event("trainer.build")
        return FakeTrainer()

def build_config(contract):
    _event("config.build_config",str(contract["out_dir"]))
    _event("cuda.visible",os.environ.get("CUDA_VISIBLE_DEVICES","<unset>"))
    return FakeConfig()
'''

FAKE_TORCH = """from types import SimpleNamespace
cuda=SimpleNamespace(is_initialized=lambda: False)
"""
FAKE_DISTRIBUTED = """def is_initialized():
    return False

def destroy_process_group():
    return None
"""

def build_fixture(root, candidate_launcher, *, out_dir, event_dir):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    event_dir=Path(event_dir); event_dir.mkdir(parents=True,exist_ok=True)
    candidate_launcher=Path(candidate_launcher)
    launcher=root/"sft"/"scripts"/"launch_torchtitan_sft.py"
    launcher.parent.mkdir(parents=True)
    launcher.write_bytes(candidate_launcher.read_bytes())
    vendor=root/"vendor"; sft_src=root/"sft-src"; model_src=root/"model-src"
    pretrain_src=root/"pretrain-src"; adapter_src=root/"sft-adapter-src"
    harness=root/"harness"; control_src=Path(__file__).resolve().parents[2]/"posttrain-control/src"
    for d in (vendor,sft_src,model_src,pretrain_src,adapter_src,harness): d.mkdir(parents=True,exist_ok=True)
    torch=vendor/"torch"; torch.mkdir()
    (torch/"__init__.py").write_text(FAKE_TORCH,encoding="utf-8")
    (torch/"distributed.py").write_text(FAKE_DISTRIBUTED,encoding="utf-8")
    package=adapter_src/"yuformer_sft_ext"; package.mkdir()
    (package/"__init__.py").write_text("\n",encoding="utf-8")
    (package/"config.py").write_text(FAKE_CONFIG,encoding="utf-8")
    (harness/"sitecustomize.py").write_text(SITE_CUSTOMIZE,encoding="utf-8")
    chain=root/"synthetic_complete_chain.json"
    chain.write_text(json.dumps({"status":CHAIN_STATUS}),encoding="utf-8")
    contract=root/"synthetic_contract.json"
    contract.write_text(json.dumps({"source_roots":[str(vendor),str(sft_src),str(model_src),
        str(pretrain_src),str(adapter_src),str(control_src)],"mode":"qualification",
        "parallel":{"world_size":1},"out_dir":str(out_dir),
        "resource_release_receipt":str(chain)}),encoding="utf-8")
    blocked_bin=root/"empty-bin"; blocked_bin.mkdir()
    env={"PATH":str(blocked_bin),"PYTHONPATH":os.pathsep.join(map(str,
        (harness,vendor,sft_src,model_src,pretrain_src,adapter_src,control_src))),
        "YUFORMER_POSTTRAIN_CONTROL_SRC":str(control_src),
        "YUFORMER_SFT_SRC":str(sft_src),"YUFORMER_MODEL_SRC":str(model_src),
        "YUFORMER_PRETRAIN_ADAPTER_ROOT":str(pretrain_src),
        "YUFORMER_SFT_ADAPTER_ROOT":str(adapter_src),"WORLD_SIZE":"1",
        "CUDA_VISIBLE_DEVICES":"0,1","FAKE_LAUNCH_ROLE":"parent",
        "FAKE_EVENTS_DIR":str(event_dir),"FAKE_IDENTITY":IDENTITY}
    return {"launcher":launcher,"contract":contract,"env":env,
            "events":event_dir,"out_dir":Path(out_dir),"empty_bin":blocked_bin}

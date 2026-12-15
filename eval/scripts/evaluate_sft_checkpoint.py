#!/usr/bin/env python3
"""Measure frozen cases against a verified SFT DCP; no stage-admission claim."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
TITAN_VENDOR=ROOT/"data/posttrain-backends/torchtitan-v0.3.0-sft-padding-v1"
sys.path[:0]=[str(TITAN_VENDOR),str(ROOT/"eval/src"),str(ROOT/"midtrain/src"),str(ROOT/"sft/src"),
    str(ROOT/"model/src"),str(ROOT/"pretrain/backends/torchtitan"),str(ROOT/"pretrain/src"),
    str(ROOT/"sft/backends/torchtitan")]

from yuformer_eval.case_prompt_adapter import RAW_PROTOCOL,SFT_CHAT_PROTOCOL,prompt_ids,protocol_receipt
from yuformer_eval.sft_dcp_bridge import SFT_CHAT_PROTOCOL as TRAINING_CHAT_PROTOCOL,verify_sft_accounting
from yuformer_eval.sft_native_inference import build_sft_native_evaluator
from yuformer_sft.packing import EOS_TOKEN,IM_START,chat_contract_sha256,validate_tokenizer_contract

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _case_roster_function():
    script=ROOT/"eval/scripts/evaluate_native_checkpoint.py"
    spec=importlib.util.spec_from_file_location("_frozen_native_case_roster",script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.case_roster,script

def _case_key(entry,row): return (entry.get("task",entry.get("suite")),row["index"])

def preflight_nll_cases(roster,tokenizer,*,seq_len):
    """Validate the complete frozen NLL token roster before model construction."""
    vocab_size=tokenizer.get_vocab_size(with_added_tokens=True)
    if type(vocab_size) is not int or vocab_size<=0:
        raise ValueError("tokenizer returned an invalid vocabulary size")
    for entry,row in roster:
        case_key=_case_key(entry,row)
        token_ids=row.get("token_ids") if isinstance(row,dict) else None
        if not isinstance(token_ids,(list,tuple)) or not 2<=len(token_ids)<=seq_len+1:
            raise ValueError(f"NLL token IDs must contain 2..S+1 tokens for case {case_key!r}")
        if any(type(token_id) is not int or not 0<=token_id<vocab_size for token_id in token_ids):
            raise ValueError(f"NLL token IDs must be non-boolean integers within tokenizer vocabulary for case {case_key!r}")
        target_mask=row.get("target_mask")
        if target_mask is not None:
            if not isinstance(target_mask,(list,tuple)) or len(target_mask)!=len(token_ids)-1:
                raise ValueError(f"NLL target mask must have len(token_ids)-1 values for case {case_key!r}")
            if any(type(value) not in (bool,int) or value not in (False,True,0,1) for value in target_mask):
                raise ValueError(f"NLL target mask values must be boolean or 0/1 for case {case_key!r}")
            if not any(bool(value) for value in target_mask):
                raise ValueError(f"NLL target mask must score at least one target for case {case_key!r}")


def preflight_generation_prompts(roster,tokenizer,protocol,*,seq_len):
    """Build the complete frozen prompt roster and reject overflow before model construction."""
    if protocol not in {RAW_PROTOCOL,SFT_CHAT_PROTOCOL}: raise ValueError("unknown evaluation prompt protocol")
    header=tokenizer.encode(IM_START+"assistant\n",add_special_tokens=False)
    header_ids=list(header.ids if hasattr(header,"ids") else header)
    planned={};prefixes=[];counts=[];budgets=[];count_rows=[]
    for entry,row in roster:
        prompt=prompt_ids(row,tokenizer,protocol)
        budget=entry["generation_tokens"]
        key=_case_key(entry,row)
        if not prompt:
            raise ValueError(f"generation prompt is empty for case {key!r}")
        if len(prompt)+budget>seq_len:
            raise ValueError(f"prompt plus reserved generation exceeds context for case {key!r}")
        header_count=0
        if protocol==SFT_CHAT_PROTOCOL:
            if not header_ids or prompt[-len(header_ids):]!=header_ids:
                raise ValueError("SFT prompt is missing the exact training assistant-header suffix")
            header_count=len(header_ids)
        planned[key]={"ids":prompt,"prompt_tokens":len(prompt),"assistant_header_tokens":header_count}
        prefixes.append(row.get("answer_prefix",""));counts.append(len(prompt))
        budgets.append({"case":key,"generation_tokens":budget})
        count_rows.append({"case":key,"prompt_tokens":len(prompt),"assistant_header_tokens":header_count})
    return planned,prefixes,counts,budgets,count_rows

def _pin_inputs(paths): return {str(Path(p).resolve()):digest(p) for p in paths}

def evaluate(args,*,case_roster_fn=None,evaluator_factory=build_sft_native_evaluator,torch_module=None,tokenizer_class=None):
    started=time.monotonic()
    if torch_module is None:
        import torch as torch_module
    if tokenizer_class is None:
        from tokenizers import Tokenizer as tokenizer_class
    if torch_module.cuda.device_count()!=1:
        raise ValueError("each SFT evaluation worker must see exactly one explicitly assigned GPU")
    uuid=getattr(torch_module.cuda.get_device_properties(0),"uuid",None)
    if uuid is None: raise ValueError("evaluation worker must record its actual CUDA device UUID")
    if case_roster_fn is None: case_roster_fn,case_script=_case_roster_function()
    else: case_script=ROOT/"eval/scripts/evaluate_native_checkpoint.py"
    if type(args.workers) is not int or args.workers<1 or type(args.worker_index) is not int or not 0<=args.worker_index<args.workers:
        raise ValueError("worker index must belong to an explicit positive roster")
    manifest,kind,all_roster,total,pins=case_roster_fn(args.cases,seq_len=args.seq_len,worker_index=0,workers=1)
    if not all_roster: raise ValueError("frozen case roster is empty")
    declared_seed=manifest.get("roster_seed",manifest.get("seed"))
    if declared_seed is not None and declared_seed!=args.roster_seed:
        raise ValueError("explicit paired roster seed differs from the frozen manifest seed")
    tokenizer_path=args.tokenizer.resolve();model_file=args.model.resolve();account_path=args.accounting.resolve()
    if digest(tokenizer_path)!=manifest["tokenizer_sha256"]:
        raise ValueError("SFT evaluation tokenizer differs from the frozen cases")
    tokenizer=tokenizer_class.from_file(str(tokenizer_path))
    special=validate_tokenizer_contract(tokenizer);eos_id=special[EOS_TOKEN]
    if eos_id!=0: raise ValueError("frozen SFT tokenizer contract requires EOS ID 0")
    prompt_protocol=args.evaluation_prompt_protocol
    if kind=="nll":
        if prompt_protocol!=SFT_CHAT_PROTOCOL:
            raise ValueError("prompt protocol option applies only to generation cases; NLL cases keep token-ID protocol")
        preflight_nll_cases(all_roster,tokenizer,seq_len=args.seq_len)
        eval_protocol="nll_case_token_ids_v1";planned={};prefixes=[];counts=[];budgets=[];count_rows=[]
    else:
        eval_protocol=prompt_protocol
        planned,prefixes,counts,budgets,count_rows=preflight_generation_prompts(
            all_roster,tokenizer,eval_protocol,seq_len=args.seq_len)
    worker_roster=[(entry,row) for offset,(entry,row) in enumerate(all_roster)
        if offset%args.workers==args.worker_index]
    if not worker_roster: raise ValueError("this evaluation shard is empty; reduce the explicit worker count")
    output=args.output.resolve()
    if output.exists(): raise ValueError("preserve existing measurements; select a new output directory")
    accounting=json.loads(account_path.read_bytes())
    payload=accounting.get("sft_eval_binding",{}).get("runtime_identity_payload",{})
    declared_preset=payload.get("contract",{}).get("model",{}).get("preset")
    if not isinstance(declared_preset,str) or args.preset!=declared_preset:
        raise ValueError("requested model preset differs from the SFT runtime identity")
    binding=verify_sft_accounting(account_path,model_config_path=model_file,tokenizer_path=tokenizer_path,
        expected_case_tokenizer_sha256=manifest["tokenizer_sha256"],
        expected_chat_contract_sha256=chat_contract_sha256(),prompt_protocol=TRAINING_CHAT_PROTOCOL)
    source_files=[Path(__file__).resolve(),Path(case_script).resolve(),
        (ROOT/"eval/src/yuformer_eval/__init__.py").resolve(),
        (ROOT/"eval/src/yuformer_eval/native_inference.py").resolve(),
        (ROOT/"sft/src/yuformer_sft/generation.py").resolve(),(ROOT/"sft/src/yuformer_sft/packing.py").resolve(),
        (ROOT/"sft/src/yuformer_sft/tool_context.py").resolve(),(ROOT/"sft/src/yuformer_sft/data_contract.py").resolve(),
        (ROOT/"sft/backends/torchtitan/yuformer_sft_ext/sft_producer_binding.py").resolve(),
        (ROOT/"model/src/yuformer_model/model.py").resolve(),
        (ROOT/"eval/src/yuformer_eval/sft_dcp_bridge.py").resolve(),
        (ROOT/"eval/src/yuformer_eval/case_prompt_adapter.py").resolve(),
        (ROOT/"eval/src/yuformer_eval/sft_native_inference.py").resolve(),
        (ROOT/"sft/backends/torchtitan/yuformer_sft_ext/runtime.py").resolve(),
        (ROOT/"sft/backends/torchtitan/yuformer_sft_ext/config.py").resolve()]
    source_files.extend(Path(p) for p in payload.get("artifact_sha256",{}))
    source_files.extend(Path(p) for p in payload.get("source_sha256",{}))
    source_files.extend(Path(payload_contract_name) for payload_contract_name in
        (payload.get("contract",{}).get("production_gate"),payload.get("contract",{}).get("resource_release_receipt"))
        if isinstance(payload_contract_name,str))
    evaluator=evaluator_factory(binding=binding,model_file=model_file,preset=args.preset,seq_len=args.seq_len,
        device=torch_module.device("cuda:0"),backend=args.backend,eos_token_id=eos_id,accounting_file=account_path,
        tokenizer_file=tokenizer_path,source_files=source_files,compile_model=not args.no_compile,torch_module=torch_module)
    payload_contract=payload["contract"]
    approval_paths=[Path(payload_contract[n]) for n in ("production_gate","resource_release_receipt")]
    expected_identity_files={str(Path(p).resolve()):sha for p,sha in
        {**payload.get("artifact_sha256",{}),**payload.get("source_sha256",{})}.items()}
    expected_identity_files.update({str(Path(payload_contract[name]).resolve()):binding.approval_sha256[name]
        for name in ("production_gate","resource_release_receipt")})
    if any(evaluator.inputs.get(path)!=sha for path,sha in expected_identity_files.items()):
        raise ValueError("SFT identity source/artifact changed between verification and model construction")
    source_inputs={**pins,**_pin_inputs([Path(__file__),case_script,*source_files,tokenizer_path,model_file,account_path,*approval_paths])}
    source_inputs.update(evaluator.inputs)
    def guard():
        if any(digest(name)!=sha for name,sha in source_inputs.items()):
            raise ValueError("SFT evaluation case/source/accounting inputs changed during measurement")
    guard()
    output.mkdir(parents=True)
    measurements=output/"measurements.jsonl"
    prompt_token_rows=[]
    with measurements.open("x") as handle:
        for entry,row in worker_roster:
            record={"index":row["index"],"task":entry.get("task"),"suite":entry.get("suite"),
                "case_file_sha256":entry["sha256"],
                "seq_len":args.seq_len,"training_chat_protocol":TRAINING_CHAT_PROTOCOL,
                "evaluation_prompt_protocol":eval_protocol,"roster_seed":args.roster_seed}
            if kind=="nll":
                record.update(evaluator.nll(row["token_ids"],target_mask=row.get("target_mask")))
                for key in ("domain","doc_id","uncompressed_utf8_bytes"):
                    if key in row:record[key]=row[key]
                record["prompt_tokens"]=None
            else:
                info=planned[_case_key(entry,row)];prompt=info["ids"]
                generated=evaluator.generate(prompt,entry["generation_tokens"])
                record.update(prediction=tokenizer.decode(generated,skip_special_tokens=True),outputs=row["outputs"],
                    generated_token_ids=generated,prompt_tokens=info["prompt_tokens"],
                    assistant_header_tokens=info["assistant_header_tokens"],generation_tokens=entry["generation_tokens"])
                if kind=="repoqa":record.update({key:row[key] for key in ("language","repo","name","path","condition","paired_function_index")})
                prompt_token_rows.append({"case":_case_key(entry,row),"prompt_tokens":info["prompt_tokens"],"assistant_header_tokens":info["assistant_header_tokens"]})
            handle.write(json.dumps(record,sort_keys=True)+'\n');handle.flush()
        os.fsync(handle.fileno())
    guard()
    prefixes_json=json.dumps(prefixes,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    budgets_json=json.dumps(budgets,sort_keys=True,separators=(",",":"),allow_nan=False)
    counts_json=json.dumps(count_rows,sort_keys=True,separators=(",",":"),allow_nan=False)
    # NLL rosters are fixed token-ID inputs and intentionally have no generation budget.
    # Keep the receipt's decode budget at zero for that protocol.
    max_budget=max((entry["generation_tokens"] for entry,_ in all_roster),default=0) if kind!="nll" else 0
    protocol_binding=protocol_receipt(protocol=eval_protocol if kind!="nll" else SFT_CHAT_PROTOCOL,
        case_manifest_sha256=digest(args.cases),roster_seed=args.roster_seed,
        decoding={"method":"greedy_argmax","max_new_tokens":max_budget,"eos_token_id":eos_id},
        answer_prefixes=prefixes if kind!="nll" else [""],
        answer_prefix_policy=("append_case_answer_prefix_as_raw_text" if eval_protocol==RAW_PROTOCOL else "reject_nonempty_case_answer_prefix")) if kind!="nll" else {
            "schema":"posttrain_eval_prompt_protocol_v1","prompt_protocol":"nll_case_token_ids_v1","case_manifest_sha256":digest(args.cases),"roster_seed":args.roster_seed,"decoding":{"method":"frozen_case_token_ids","max_new_tokens":0,"eos_token_id":eos_id},"answer_prefix_policy":"not_applicable_nll_case_token_ids"}
    receipt={"status":"PASS_SFT_NATIVE_CHECKPOINT_MEASUREMENTS","scope":"MEASUREMENTS_ONLY_NOT_STAGE_CAPABILITY_ADMISSION",
        "kind":kind,"case_protocol_scope":manifest.get("scope"),"seq_len":args.seq_len,
        "worker_index":args.worker_index,"workers":args.workers,"cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_uuid":str(uuid),"measured_cases":len(worker_roster),"total_case_roster":total,
        "sft_accounting_file":str(account_path),"sft_accounting_sha256":digest(account_path),
        "sft_identity_sha256":binding.sft_identity_sha256,"sft_checkpoint_kind":"full_state_dcp_loaded_bare_model_only",
        "sft_checkpoint_dir":str(binding.checkpoint_dir),"sft_checkpoint_metadata_sha256":binding.checkpoint_metadata_sha256,
        "sft_approval_sha256":binding.approval_sha256,"training_chat_protocol":TRAINING_CHAT_PROTOCOL,
        "training_chat_contract_sha256":binding.chat_contract_sha256,"evaluation_prompt_protocol":eval_protocol,
        "prompt_protocol_binding":protocol_binding,"roster_seed":args.roster_seed,
        "deterministic_torch_seed":20260926,"decoding":"DETERMINISTIC_GREEDY_ACTUAL_EOS_NO_SAMPLING",
        "generation_budget_roster_sha256":hashlib.sha256(budgets_json.encode()).hexdigest(),
        "prompt_token_roster_sha256":hashlib.sha256(counts_json.encode()).hexdigest(),
        "prompt_token_roster_total":sum(counts),"prompt_tokens_total":sum(r["prompt_tokens"] for r in prompt_token_rows),
        "prompt_tokens_min":min((r["prompt_tokens"] for r in prompt_token_rows),default=None),
        "prompt_tokens_max":max((r["prompt_tokens"] for r in prompt_token_rows),default=None),
        "assistant_header_tokens":len(tokenizer.encode(IM_START+"assistant\n",add_special_tokens=False).ids) if eval_protocol==SFT_CHAT_PROTOCOL and kind!="nll" else 0,
        "wallclock_seconds_including_load":time.monotonic()-started,
        "case_manifest_sha256":digest(args.cases),"case_manifest_file":str(args.cases.resolve()),
        "measurements":str(measurements),"measurements_sha256":digest(measurements),"source_inputs":source_inputs}
    with (output/"receipt.json").open("x") as handle:
        handle.write(json.dumps(receipt,sort_keys=True,indent=2)+'\n');handle.flush();os.fsync(handle.fileno())
    fd=os.open(output,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return receipt

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("cases","accounting","model","tokenizer","output"):parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--preset",required=True);parser.add_argument("--seq-len",type=int,choices=[4096,16384,65536],required=True)
    parser.add_argument("--worker-index",type=int,required=True);parser.add_argument("--workers",type=int,required=True)
    parser.add_argument("--roster-seed",type=int,required=True)
    parser.add_argument("--evaluation-prompt-protocol",choices=[SFT_CHAT_PROTOCOL,RAW_PROTOCOL],default=SFT_CHAT_PROTOCOL)
    parser.add_argument("--backend",default="flash_flex_swa");parser.add_argument("--no-compile",action="store_true")
    result=evaluate(parser.parse_args(argv))
    print(json.dumps({k:result[k] for k in ("status","scope","measured_cases","evaluation_prompt_protocol")},sort_keys=True))
    return result

if __name__=="__main__":main()

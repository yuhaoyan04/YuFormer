"""Unrun CPU/stub tests for the explicit SFT eval route."""
from contextlib import nullcontext
import os
import sys
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

R_ROOT=Path(__file__).resolve().parents[2]
TITAN_VENDOR=R_ROOT/"data/posttrain-backends/torchtitan-v0.3.0-sft-padding-v1"
sys.path[:0]=[str(TITAN_VENDOR),str(R_ROOT/"eval/src"),str(R_ROOT/"eval/scripts"),
    str(R_ROOT/"midtrain/src"),str(R_ROOT/"sft/src"),str(R_ROOT/"model/src"),
    str(R_ROOT/"pretrain/backends/torchtitan"),str(R_ROOT/"pretrain/src"),str(R_ROOT/"sft/backends/torchtitan")]

from yuformer_eval.case_prompt_adapter import RAW_PROTOCOL,SFT_CHAT_PROTOCOL,prompt_ids,protocol_receipt
import evaluate_sft_checkpoint as cli
from evaluate_sft_checkpoint import preflight_generation_prompts
from yuformer_eval.sft_native_inference import build_sft_native_evaluator
from yuformer_sft.packing import EOS_TOKEN,IM_START,REQUIRED_SPECIAL_TOKENS
from yuformer_sft.generation import generation_prompt

def wordlevel():
    words=["[UNK]","user","assistant","system","q","a","question","answer","fewshot","gold","target","secret","body","prefix"]
    vocab={word:i for i,word in enumerate([*REQUIRED_SPECIAL_TOKENS,*words])}
    tok=Tokenizer(models.WordLevel(vocab,unk_token="[UNK]"));tok.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens([AddedToken(x,special=True,normalized=False) for x in REQUIRED_SPECIAL_TOKENS])
    assert tok.token_to_id(EOS_TOKEN)==0
    return tok

class EvalRouteTests(unittest.TestCase):
    def _evaluate_synthetic(self,kind):
        class Tokenizer:
            ids={token:index for index,token in enumerate(REQUIRED_SPECIAL_TOKENS)}
            @classmethod
            def from_file(cls,path):return cls()
            def token_to_id(self,token):return self.ids.get(token)
            def get_vocab_size(self,with_added_tokens=True):return 32
            def encode(self,text,add_special_tokens=False):
                values=[self.ids[text]] if text in self.ids else [17]
                return SimpleNamespace(ids=values)
            def decode(self,ids,skip_special_tokens=True):return "synthetic prediction"
        class Cuda:
            def device_count(self):return 1
            def get_device_properties(self,index):return SimpleNamespace(uuid="synthetic-gpu")
        class Torch:
            cuda=Cuda()
            def device(self,name):return name
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            accounting=root/"accounting.json";model=root/"model.yaml";model.write_text("synthetic model config")
            tokenizer=root/"tokenizer.json";tokenizer.write_text("synthetic tokenizer")
            checkpoint=root/"checkpoint";checkpoint.mkdir();metadata=checkpoint/".metadata";metadata.write_text("synthetic metadata")
            gate=root/"gate.json";gate.write_text("synthetic gate")
            release=root/"release.json";release.write_text("synthetic release")
            row={"index":3,"input":"synthetic question"}
            if kind=="nll":
                row.update(token_ids=[4,5,6],target_mask=[0,1])
                entry={"suite":"short_core"}
                status="PASS_IMMUTABLE_PAIRED_NLL_CASE_MANIFEST"
            else:
                row["answer_prefix"]=""
                row["outputs"]=["synthetic gold"]
                row.update(language="python",repo="synthetic",name="f",path="f.py",condition="context",paired_function_index=0)
                entry={"suite":"long_qa_code","dataset":"repoqa","generation_tokens":2}
                status="PASS_IMMUTABLE_PAIRED_REPOQA_CASE_MANIFEST"
            case_file=root/"synthetic-cases.jsonl";case_file.write_text(json.dumps(row,sort_keys=True)+"\n")
            entry.update(file=str(case_file),sha256=hashlib.sha256(case_file.read_bytes()).hexdigest(),seq_len=32,samples=1)
            cases=root/"cases.json"
            manifest={"status":status,"tokenizer_sha256":hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
                "source_inputs":{str(tokenizer):hashlib.sha256(tokenizer.read_bytes()).hexdigest()},
                "scope":"synthetic-only","roster_seed":41,"files":[entry]}
            cases.write_text(json.dumps(manifest,sort_keys=True))
            payload={"contract":{"model":{"preset":"tiny"},"production_gate":str(gate),"resource_release_receipt":str(release)},"artifact_sha256":{},"source_sha256":{}}
            accounting.write_text(json.dumps({"sft_eval_binding":{"runtime_identity_payload":payload}}))
            approval={"production_gate":hashlib.sha256(gate.read_bytes()).hexdigest(),
                "resource_release_receipt":hashlib.sha256(release.read_bytes()).hexdigest()}
            binding=SimpleNamespace(checkpoint_dir=checkpoint,checkpoint_metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
                sft_identity_sha256="b"*64,chat_contract_sha256="c"*64,approval_sha256=approval,prompt_protocol=SFT_CHAT_PROTOCOL)
            class Evaluator:
                def __init__(self,inputs):self.inputs={str(Path(path).resolve()):hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in [*inputs,metadata]}
                def nll(self,token_ids,*,target_mask=None):
                    if len(token_ids)<2 or (target_mask is not None and len(target_mask)!=len(token_ids)-1):
                        raise ValueError("synthetic NLL input/mask shape mismatch")
                    if target_mask is not None and not any(bool(value) for value in target_mask):
                        raise ValueError("synthetic NLL case has no scored target")
                    return {"nll":1.25,"target_tokens":sum(map(bool,target_mask)) if target_mask is not None else len(token_ids)-1}
                def generate(self,prompt,budget):return [17]
            def factory(**kwargs):return Evaluator([accounting,model,tokenizer,*kwargs["source_files"]])
            args=SimpleNamespace(cases=cases,accounting=accounting,model=model,tokenizer=tokenizer,output=root/"out",
                preset="tiny",seq_len=32,worker_index=0,workers=1,roster_seed=41,
                evaluation_prompt_protocol=SFT_CHAT_PROTOCOL,backend="sdpa",no_compile=True)
            with patch.object(cli,"verify_sft_accounting",return_value=binding) as verification:
                result=cli.evaluate(args,evaluator_factory=factory,
                    torch_module=Torch(),tokenizer_class=Tokenizer)
            verification.assert_called_once()
            self.assertEqual(verification.call_args.kwargs["prompt_protocol"],SFT_CHAT_PROTOCOL)
            self.assertTrue((args.output/"receipt.json").is_file())
            self.assertTrue((args.output/"measurements.jsonl").is_file())
            return result

    def test_raw_chat_protocols_share_case_but_chat_uses_training_prefix_without_gold(self):
        tok=wordlevel();history=[{"role":"system","content":"fewshot answer"},{"role":"user","content":"question"},{"role":"assistant","content":"answer"},{"role":"user","content":"current question"}]
        case={"input":"current question","answer_prefix":"prefix","messages":history,"outputs":["secret gold target"]}
        raw=prompt_ids(case,tok,RAW_PROTOCOL);chat_case={**case,"answer_prefix":""};chat=prompt_ids(chat_case,tok,SFT_CHAT_PROTOCOL)
        self.assertEqual(raw,tok.encode("current questionprefix",add_special_tokens=False).ids)
        self.assertEqual(chat,generation_prompt(history,tok))
        gold=tok.encode("secret gold target",add_special_tokens=False).ids
        self.assertFalse(any(chat[i:i+len(gold)]==gold for i in range(len(chat)-len(gold)+1)))
        header=tok.encode(IM_START+"assistant\n",add_special_tokens=False).ids
        self.assertEqual(chat[-len(header):],header)
        self.assertNotEqual(raw,chat)

    def test_nll_preflight_accepts_valid_shape_and_preserves_case(self):
        tok=wordlevel();ids=[tok.token_to_id("question"),tok.token_to_id("answer"),tok.token_to_id("target")]
        row={"index":9,"token_ids":ids,"target_mask":[False,1]};original={**row,"token_ids":list(ids),"target_mask":list(row["target_mask"])}
        roster=[({"suite":"short_core"},row)]
        cli.preflight_nll_cases(roster,tok,seq_len=32)
        self.assertEqual(row,original)
        self.assertEqual(len(roster),1)
        cli.preflight_nll_cases([({"suite":"short_core"},{"index":11,"token_ids":ids})],tok,seq_len=32)

    def test_nll_preflight_rejects_bad_masks_types_lengths_and_vocabulary(self):
        tok=wordlevel();vocab_size=tok.get_vocab_size(with_added_tokens=True)
        valid=[tok.token_to_id("question"),tok.token_to_id("answer"),tok.token_to_id("target")]
        invalid_cases=[
            ({"token_ids":valid,"target_mask":[1]},r"len\(token_ids\)-1"),
            ({"token_ids":valid,"target_mask":[0,0]},"at least one target"),
            ({"token_ids":valid,"target_mask":[0,1.0]},"boolean or 0/1"),
            ({"token_ids":valid,"target_mask":[0,True,1]},r"len\(token_ids\)-1"),
            ({"token_ids":[*valid[:-1],vocab_size],"target_mask":[0,1]},"within tokenizer vocabulary"),
            ({"token_ids":[True,valid[1]],"target_mask":[1]},"non-boolean integers"),
            ({"token_ids":[valid[0]],"target_mask":None},r"2..S\+1"),
            ({"token_ids":[valid[0]]*34,"target_mask":None},r"2..S\+1"),
        ]
        for case,pattern in invalid_cases:
            with self.subTest(case=case),self.assertRaisesRegex(ValueError,pattern):
                cli.preflight_nll_cases([({"suite":"short_core"},{"index":10,**case})],tok,seq_len=32)

    def test_empty_generation_prompt_is_rejected(self):
        tok=wordlevel();roster=[({"suite":"short_core","generation_tokens":1},{"index":12,"input":"","answer_prefix":"","outputs":["gold"]})]
        with self.assertRaisesRegex(ValueError,"prompt is empty"):
            preflight_generation_prompts(roster,tok,RAW_PROTOCOL,seq_len=8)

    def test_chat_header_is_in_context_count_and_overflow_fails_in_preflight(self):
        tok=wordlevel();roster=[({"suite":"short_core","generation_tokens":2},{"index":1,"input":"question","outputs":["gold"]})]
        planned,_,counts,_,_=preflight_generation_prompts(roster,tok,SFT_CHAT_PROTOCOL,seq_len=32)
        item=planned[("short_core",1)]
        self.assertEqual(item["prompt_tokens"],counts[0])
        self.assertGreater(item["assistant_header_tokens"],0)
        self.assertGreaterEqual(item["prompt_tokens"],item["assistant_header_tokens"])
        with self.assertRaisesRegex(ValueError,"exceeds context"):
            preflight_generation_prompts(roster,tok,SFT_CHAT_PROTOCOL,seq_len=item["prompt_tokens"]+1)


    def test_protocol_receipts_keep_raw_ablation_and_training_chat_distinct(self):
        common={"case_manifest_sha256":"a"*64,"roster_seed":17,
            "decoding":{"method":"greedy_argmax","max_new_tokens":12,"eos_token_id":0}}
        raw=protocol_receipt(protocol=RAW_PROTOCOL,answer_prefixes=[""],
            answer_prefix_policy="append_case_answer_prefix_as_raw_text",**common)
        chat=protocol_receipt(protocol=SFT_CHAT_PROTOCOL,answer_prefixes=[""],
            answer_prefix_policy="reject_nonempty_case_answer_prefix",**common)
        self.assertEqual(raw["roster_seed"],chat["roster_seed"])
        self.assertEqual(raw["case_manifest_sha256"],chat["case_manifest_sha256"])
        self.assertNotEqual(raw["prompt_protocol"],chat["prompt_protocol"])

    def test_factory_wires_verified_sft_loader_without_parent_handoff_constructor(self):
        calls=[]
        class Cuda:
            def set_device(self,d): calls.append(("device",d))
            def manual_seed(self,s): calls.append(("cuda_seed",s))
        class TorchStub:
            bfloat16="bf16"
            cuda=Cuda()
            def manual_seed(self,s): calls.append(("seed",s))
            def use_deterministic_algorithms(self,value): calls.append(("deterministic",value))
            def device(self,name): return nullcontext()
            def compile(self,model,**kwargs): calls.append(("compile",kwargs));return model
        class ModelStub:
            class Config:
                def __init__(self,**kwargs): calls.append(("config",kwargs));self.kwargs=kwargs
            def __init__(self,cfg):
                calls.append(("construct",cfg.kwargs));self.model_config=SimpleNamespace(eos_token_id=0,max_seq_len=64);self.lm_head=object()
            def to_empty(self,**kwargs):calls.append(("to_empty",kwargs))
            def init_states(self,**kwargs):calls.append(("init_states",kwargs))
            def eval(self):calls.append(("eval",))
        fixture=Path(self.enterContext(tempfile.TemporaryDirectory(prefix="sft-eval-factory-",dir=os.environ["TMPDIR"])))
        for filename in ("model.yaml","accounting.json","tokenizer.json"):
            (fixture/filename).write_text("synthetic factory fixture")
        checkpoint=fixture/"step-9";checkpoint.mkdir();(checkpoint/".metadata").write_text("synthetic marker")
        binding=SimpleNamespace(checkpoint_dir=checkpoint,checkpoint_metadata_sha256=hashlib.sha256((checkpoint/".metadata").read_bytes()).hexdigest(),
            sft_identity_sha256="b"*64,chat_contract_sha256="c"*64,approval_sha256={},prompt_protocol=SFT_CHAT_PROTOCOL)
        evaluator=build_sft_native_evaluator(binding=binding,model_file=fixture/"model.yaml",preset="tiny",
            seq_len=32,device="cpu",backend="sdpa",eos_token_id=0,accounting_file=fixture/"accounting.json",
            tokenizer_file=fixture/"tokenizer.json",source_files=[],compile_model=True,torch_module=TorchStub(),
            dcp_api=object(),model_class=ModelStub,loader=lambda b,m,d:calls.append(("loader",b,m,d)))
        self.assertIsNotNone(evaluator)
        self.assertTrue(any(c[0]=="loader" and c[1] is binding for c in calls))
        self.assertFalse(any("NativeCheckpointEvaluator.__init__" in str(c) for c in calls))

    def test_evaluate_nll_roster_without_generation_tokens_completes_receipt(self):
        result=self._evaluate_synthetic("nll")
        self.assertEqual(result["kind"],"nll")
        self.assertEqual(result["prompt_token_roster_total"],0)
        self.assertEqual(result["evaluation_prompt_protocol"],"nll_case_token_ids_v1")

    def test_evaluate_synthetic_generation_writes_chat_prompt_receipt(self):
        result=self._evaluate_synthetic("repoqa")
        self.assertEqual(result["kind"],"repoqa")
        self.assertEqual(result["evaluation_prompt_protocol"],SFT_CHAT_PROTOCOL)
        self.assertEqual(result["prompt_token_roster_total"],4)
        self.assertEqual(result["prompt_tokens_total"],4)

if __name__=="__main__":unittest.main()

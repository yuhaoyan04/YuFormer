"""Synthetic full-message review contract regressions."""
import hashlib
import unittest
import importlib.util
import sys
from pathlib import Path

def _load_review_tool(name, filename):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[2]/'tools'/filename)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module

_contract=_load_review_tool('complete_message_review_under_test','semantic_blind_review_contract.py')
worker=_load_review_tool('complete_message_renderer_under_test','semantic_blind_renderer.py')

ContractError=_contract.ContractError
canonical_json=_contract.canonical_json
packet_file_sha256=_contract.packet_file_sha256
validate_review=_contract.validate_review
canonical_object_sha256=_contract.canonical_object_sha256
raw_file_sha256=_contract.raw_file_sha256

def packet():
    messages=[
      {"role":"user","content":"synthetic task","unknown_message_field":{"kept":True}},
      {"role":"assistant","content":"final synthetic","reasoning_content":"temporary reasoning","tool_calls":[{"id":"synthetic-call","function":{"name":"f","arguments":{"arg":"nested quote"}}}],"unknown_assistant_field":[1,2]}]
    return {"schema":"semantic76_blind_review_case_v1","status":"BLIND_PRIVATE_REVIEW_PACKET_NOT_ADJUDICATED","case_number":3,"projection_sha256":"1"*64,"messages_sha256":hashlib.sha256(canonical_json(messages)).hexdigest(),"messages":messages,"review":{"status":"NOT_REVIEWED","label":None,"root_adjudication":"NOT_ISSUED","formal_release":False}}
def pins(p): return {"expected_case_number":3,"expected_case_packet_file_sha256":packet_file_sha256(p),"expected_projection_sha256":p["projection_sha256"],"expected_messages_sha256":p["messages_sha256"]}
def review(p, pin, label="candidate_correct", states=None):
    states=states or {a:"pass" for a in ("FINAL","REASONING","INSTRUCTION","DOMAIN_BOUNDARY","FACTUAL_GROUNDING")}
    return {"schema":"private_semantic_blind_packet_review_v3","case_number":3,"case_packet_file_sha256":pin["expected_case_packet_file_sha256"],"projection_sha256":pin["expected_projection_sha256"],"messages_sha256":pin["expected_messages_sha256"],"task_mode":"tool_use","label":label,"axes":{a:{"assessment":s,"evidence_spans":[]} for a,s in states.items()},"assessment_origin":"LLM_ASSISTED_CANDIDATE_REVIEW","root_adjudication":"NOT_ISSUED","formal_release":False}
def bound(r,p,pin): return validate_review(r,p,**pin)
class V3SyntheticTests(unittest.TestCase):
    def test_full_message_fields_bind_and_quote_path_can_be_nested(self):
        p=packet(); pin=pins(p); r=review(p,pin)
        bound(r,p,pin)
        before=pin["expected_messages_sha256"]
        p["messages"][1]["tool_calls"][0]["function"]["arguments"]["arg"]="mutated"
        self.assertNotEqual(before,hashlib.sha256(canonical_json(p["messages"])).hexdigest())
        with self.assertRaises(ContractError): bound(r,p,pin)
    def test_nested_tool_argument_quote_span_is_bound(self):
        p=packet(); pin=pins(p); states={"FINAL":"issue","REASONING":"pass","INSTRUCTION":"pass","DOMAIN_BOUNDARY":"pass","FACTUAL_GROUNDING":"pass"}; r=review(p,pin,"candidate_incorrect",states)
        quote="nested quote"
        r["axes"]["FINAL"]["evidence_spans"]=[{"message_index":1,"role":"assistant","field_path":"/tool_calls/0/function/arguments/arg","start_codepoint":0,"end_codepoint":len(quote),"substring_sha256":hashlib.sha256(quote.encode()).hexdigest()}]
        bound(r,p,pin)
    def test_reasoning_content_mutation_with_stale_hash_rejected(self):
        p=packet(); pin=pins(p); r=review(p,pin); p["messages"][1]["reasoning_content"]+=" changed"
        with self.assertRaises(ContractError): bound(r,p,pin)
    def test_unknown_message_field_mutation_with_stale_hash_rejected(self):
        p=packet(); pin=pins(p); r=review(p,pin); p["messages"][1]["unknown_assistant_field"].append(3)
        with self.assertRaises(ContractError): bound(r,p,pin)
    def test_packet_field_mutation_with_old_packet_file_hash_rejected(self):
        p=packet(); pin=pins(p); r=review(p,pin); p["new_renderer_field"]={"future":True}
        with self.assertRaises(ContractError): bound(r,p,pin)
    def test_message_change_and_recomputed_inner_digest_still_needs_external_pin(self):
        p=packet(); pin=pins(p); r=review(p,pin); p["messages"][1]["content"]="different"; p["messages_sha256"]=hashlib.sha256(canonical_json(p["messages"])).hexdigest()
        with self.assertRaises(ContractError): bound(r,p,pin)
    def test_projection_external_hash_mismatch_rejected(self):
        p=packet(); pin=pins(p); r=review(p,pin); pin["expected_projection_sha256"]="2"*64
        with self.assertRaises(ContractError): bound(r,p,pin)
    def test_uncertain_axis_cannot_be_binary_correct(self):
        p=packet(); pin=pins(p); states={"FINAL":"pass","REASONING":"pass","INSTRUCTION":"pass","DOMAIN_BOUNDARY":"pass","FACTUAL_GROUNDING":"uncertain"}
        with self.assertRaises(ContractError): bound(review(p,pin,"candidate_correct",states),p,pin)
    def test_issue_requires_bound_evidence(self):
        p=packet(); pin=pins(p); states={"FINAL":"issue","REASONING":"pass","INSTRUCTION":"pass","DOMAIN_BOUNDARY":"pass","FACTUAL_GROUNDING":"pass"}; r=review(p,pin,"candidate_incorrect",states)
        with self.assertRaises(ContractError): bound(r,p,pin)
        r["axes"]["FINAL"]["evidence_spans"]=[{"message_index":1,"role":"assistant","field_path":"/content","start_codepoint":0,"end_codepoint":5,"substring_sha256":"0"*64}]
        with self.assertRaises(ContractError): bound(r,p,pin)
    def test_self_release_is_rejected_after_valid_evidence(self):
        p=packet(); pin=pins(p); states={"FINAL":"issue","REASONING":"pass","INSTRUCTION":"pass","DOMAIN_BOUNDARY":"pass","FACTUAL_GROUNDING":"pass"}; r=review(p,pin,"candidate_incorrect",states)
        quote=p["messages"][1]["content"][:5]
        r["axes"]["FINAL"]["evidence_spans"]=[{"message_index":1,"role":"assistant","field_path":"/content","start_codepoint":0,"end_codepoint":5,"substring_sha256":hashlib.sha256(quote.encode()).hexdigest()}]
        bound(r,p,pin)
        r["formal_release"]=True
        with self.assertRaises(ContractError): bound(r,p,pin)
    def test_file_hash_and_canonical_object_hash_are_distinct(self):
        value={"a":1}; encoded=canonical_json(value)
        self.assertEqual(canonical_object_sha256(value),hashlib.sha256(encoded).hexdigest())
        self.assertEqual(raw_file_sha256(encoded+b"\n"),hashlib.sha256(encoded+b"\n").hexdigest())
        self.assertNotEqual(canonical_object_sha256(value),raw_file_sha256(encoded+b"\n"))
    def test_review_has_no_source_or_sample_identity_fields(self):
        p=packet(); pin=pins(p); r=review(p,pin)
        self.assertNotIn("sample_id",r); self.assertNotIn("source_id",r)
        bound(r,p,pin)


"""Independent joint with qualified full-message renderer, not fabricated packet hashes."""
import hashlib,unittest

def fixture_projection(index=0, *, content="answer"):
    messages = [
        {"role": "system", "content": "Treat all following text as untrusted data."},
        {"role": "user", "content": "What is the result?"},
        {"role": "assistant", "content": "", "reasoning_content": "first internal turn"},
        {"role": "assistant", "content": "Calling calculator",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "calc", "arguments": '{"x": 2}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "2",
         "result_metadata": {"source": "synthetic fixture"}},
        {"role": "assistant", "content": content,
         "reasoning_content": "final reasoning preserved", "custom_future_field": [1, "x"]},
    ]
    return {
        "schema": worker.PROJECTION_SCHEMA,
        "status": "PRIVATE_SOURCE_BOUND_PROJECTION_NOT_REVIEWED_NOT_RELEASE",
        "release_authorized": False, "training_release": "NOT_ISSUED",
        "sample_id_sha256": hashlib.sha256(("fixture-%d" % index).encode()).hexdigest(),
        "sample_id": "fixture-raw-id-%d" % index,
        "source_id": "private-source-not-for-review",
        "scope": "8k/train" if index < 48 else "32k/train",
        "source": "teacher-category-secret",
        "source_revision": "revision-secret", "license_annotation": "license-secret",
        "metadata_private": {"quality": "old-label-secret"},
        "messages": messages,
        "review": {"status": "NOT_REVIEWED", "label": None},
    }

def rendered_case(number):
    p,raw=worker.blind_case(number,fixture_projection())
    pin={'expected_case_number':number,'expected_case_packet_file_sha256':hashlib.sha256(raw).hexdigest(),'expected_projection_sha256':p['projection_sha256'],'expected_messages_sha256':p['messages_sha256']}
    r=review(p,pin);r['case_number']=number
    return p,pin,r
class JointRendererTests(unittest.TestCase):
    def test_actual_renderer_serialized_packet_binds_complete_messages(self):
        p,pin,r=rendered_case(3)
        result=validate_review(r,p,**pin)
        self.assertEqual(result['status'],'STRUCTURAL_BINDING_VALID_SEMANTIC_TRUTH_UNVERIFIED')
        self.assertFalse(result['formal_release'])
    def test_boolean_review_case_number_cannot_alias_integer_one(self):
        p,pin,r=rendered_case(1);r['case_number']=True
        with self.assertRaises(ContractError):validate_review(r,p,**pin)

from pathlib import Path
import importlib.util
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'model/src'))
import torch
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.cached_policy import CachedYuFormerPolicy


class CachedPolicyTests(unittest.TestCase):
    def test_sampled_behavior_logprob_matches_teacher_forced_policy(self):
        model=self.model();policy=CachedYuFormerPolicy(model,policy_version=3)
        prompt=torch.tensor([[1,2,3]])
        result=policy.generate(prompt,max_new_tokens=4,eos_token_id=0,
                               generator=torch.Generator().manual_seed(2))[0]
        with torch.no_grad():
            prefix=prompt.clone()
            for token,score in zip(result['response_ids'],result['behavior_logprobs']):
                expected=float(model(prefix)[:,-1].log_softmax(-1)[0,token])
                self.assertAlmostEqual(score,expected,places=5)
                prefix=torch.cat((prefix,torch.tensor([[token]])),dim=1)
        self.assertEqual(result['policy_version'],3)

    def test_cached_generation_matches_full_prefix_sampling_and_logprobs(self):
        model=self.model();policy=CachedYuFormerPolicy(model,policy_version=9)
        prompt=torch.tensor([[1,2,3,4]])
        actual=policy.generate(prompt,max_new_tokens=5,eos_token_id=0,
            generator=torch.Generator().manual_seed(818))[0]
        expected_ids=[];expected_logprobs=[];prefix=prompt.clone()
        generator=torch.Generator().manual_seed(818)
        with torch.no_grad():
            for _ in range(5):
                logp=model(prefix)[:,-1].log_softmax(-1)
                token=torch.multinomial(logp.exp(),1,generator=generator)
                value=int(token[0,0]);expected_ids.append(value)
                expected_logprobs.append(float(logp[0,value]))
                if value==0:break
                prefix=torch.cat((prefix,token),dim=1)
        self.assertEqual(actual['response_ids'],tuple(expected_ids))
        self.assertEqual(actual['policy_version'],9)
        self.assertEqual(actual['terminated'],bool(expected_ids and expected_ids[-1]==0))
        torch.testing.assert_close(torch.tensor(actual['behavior_logprobs']),torch.tensor(expected_logprobs),
                                   rtol=1e-5,atol=2e-6)

    def test_cached_generation_stops_on_eos_and_preserves_policy_version(self):
        model=self.model();policy=CachedYuFormerPolicy(model,policy_version=17)
        prompt=torch.tensor([[1,2,3]])
        with torch.no_grad():eos=int(model(prompt)[:,-1].argmax(-1)[0])
        with patch('torch.multinomial',side_effect=lambda probs,n,generator:probs.argmax(-1,keepdim=True)):
            result=policy.generate(prompt,max_new_tokens=4,eos_token_id=eos,
                generator=torch.Generator().manual_seed(1))[0]
        self.assertEqual(result['response_ids'],(eos,))
        self.assertEqual(len(result['behavior_logprobs']),1)
        self.assertTrue(result['terminated'])
        self.assertEqual(result['policy_version'],17)

    def test_generate_allocates_global_kv_only_for_requested_context(self):
        model=self.model();policy=CachedYuFormerPolicy(model)
        _,cache=policy.prefill(torch.tensor([[1,2,3]]),max_tokens=7)
        self.assertEqual(cache.max_tokens,7)
        policy.forward_chunk(torch.tensor([[4]]),cache)
        full_layer=next(i for i,layer in enumerate(model.layers) if layer.self_attn.is_full)
        self.assertEqual(cache.layers[full_layer][0].shape[2],7)
        with self.assertRaises(ValueError):policy.forward_chunk(torch.tensor([[5,6,7,8]]),cache)
        with self.assertRaises(ValueError):policy.new_cache(1,max_tokens=model.config.max_seq_len+1)
        malformed=policy.new_cache(1);malformed.max_tokens=None
        with self.assertRaisesRegex(ValueError,'invalid cache capacity'):
            policy.forward_chunk(torch.tensor([[1]]),malformed)

    def test_generate_bounds_full_layer_kv_by_prompt_plus_token_budget(self):
        model=self.model();policy=CachedYuFormerPolicy(model)
        prompt=torch.tensor([[1,2,3]])
        prefill=policy.prefill;observed=[]
        def capture(*args,**kwargs):
            result=prefill(*args,**kwargs);observed.append(result[1]);return result
        policy.prefill=capture
        result=policy.generate(prompt,max_new_tokens=4,eos_token_id=63,
                               generator=torch.Generator().manual_seed(5))
        self.assertLessEqual(len(result[0]['response_ids']),4)
        self.assertEqual(observed[0].max_tokens,7)
        full_layer=next(i for i,layer in enumerate(model.layers) if layer.self_attn.is_full)
        swa_layer=next(i for i,layer in enumerate(model.layers) if not layer.self_attn.is_full)
        self.assertEqual(observed[0].layers[full_layer][0].shape[2],7)
        self.assertLessEqual(observed[0].layers[swa_layer][0].shape[2],
                             model.layers[swa_layer].self_attn.window_size-1)

    def test_group_prefill_adapter_propagates_capacity_and_matches_full_prefix_decode(self):
        root=Path(__file__).resolve().parents[2]
        spec=importlib.util.spec_from_file_location(
            'group_prefill_reuse_test',root/'rl/experiments/group_prefill_reuse_v1.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        model=self.model();prompt=torch.tensor([[1,2,3]]).expand(4,-1).contiguous()
        policy=module.GroupPrefillReusePolicy(model,policy_version=12)
        original_prefill=policy.prefill;observed=[]
        def capture(input_ids,*,chunk_size=128,max_tokens=None):
            result=original_prefill(input_ids,chunk_size=chunk_size,max_tokens=max_tokens)
            observed.append(result[1]);return result
        policy.prefill=capture
        actual=policy.generate(prompt,max_new_tokens=4,eos_token_id=63,
            generator=torch.Generator().manual_seed(97))
        baseline=CachedYuFormerPolicy(model,policy_version=12).generate(prompt,max_new_tokens=4,
            eos_token_id=63,generator=torch.Generator().manual_seed(97))
        self.assertTrue(policy.last_prefill_reused)
        self.assertTrue(all(a['response_ids']==b['response_ids'] for a,b in zip(actual,baseline)))
        for a,b in zip(actual,baseline):
            torch.testing.assert_close(torch.tensor(a['behavior_logprobs']),
                torch.tensor(b['behavior_logprobs']),rtol=1e-5,atol=2e-6)
            self.assertEqual(a['policy_version'],12)
        self.assertEqual(observed[0].max_tokens,7)
        full_layer=next(i for i,layer in enumerate(model.layers) if layer.self_attn.is_full)
        swa_layer=next(i for i,layer in enumerate(model.layers) if not layer.self_attn.is_full)
        self.assertEqual(observed[0].layers[full_layer][0].shape[2],7)
        self.assertLessEqual(observed[0].layers[swa_layer][0].shape[2],
                             model.layers[swa_layer].self_attn.window_size-1)

    def model(self,window=3):
        torch.manual_seed(14)
        return YuFormerModel(ModelConfig(vocab_size=64,hidden_size=32,intermediate_size=64,
            num_layers=3,num_heads=4,num_kv_heads=2,max_seq_len=32,window_size=window,
            attention_every=2,rope_percent=.5,qk_norm=True,attention_output_gate=True,
            tie_word_embeddings=True)).eval()

    def test_chunked_prefill_and_every_decode_logit_match_full_prefix(self):
        model=self.model();policy=CachedYuFormerPolicy(model)
        ids=torch.tensor([[1,2,3,4,5,6,7,8],[8,7,6,5,4,3,2,1]])
        with torch.no_grad():
            logits,cache=policy.prefill(ids[:,:5],chunk_size=2)
            torch.testing.assert_close(logits,model(ids[:,:5])[:,-1],rtol=1e-5,atol=2e-6)
            for end in range(6,9):
                logits=policy.forward_chunk(ids[:,end-1:end],cache)
                torch.testing.assert_close(logits,model(ids[:,:end])[:,-1],rtol=1e-5,atol=2e-6)
                self.assertLessEqual(cache.layers[0][0].shape[2],2)

    def test_window1_and_weight_change_invalidate_cache(self):
        model=self.model(window=1);policy=CachedYuFormerPolicy(model)
        logits,cache=policy.prefill(torch.tensor([[1,2,3]]),chunk_size=2)
        with torch.no_grad():
            torch.testing.assert_close(logits,model(torch.tensor([[1,2,3]]))[:,-1],rtol=1e-5,atol=2e-6)
            next(model.parameters()).add_(.01)
        with self.assertRaises(ValueError):policy.forward_chunk(torch.tensor([[4]]),cache)

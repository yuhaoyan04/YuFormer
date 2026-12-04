from pathlib import Path
import sys
import unittest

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

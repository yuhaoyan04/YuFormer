"""Tiny CPU batch, EOS, replay and parameter-version correctness checks.
Synthetic sampler identities do not qualify DCP installation or GPU serving.
"""
import unittest
from unittest.mock import patch
import torch
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.tensor_cached_sampler import (
    PolicyHead, SamplerLimits, TensorCachedSampler, WorkerBinding,
    model_config_sha256,
)


def fixture():
    torch.manual_seed(41)
    model=YuFormerModel(ModelConfig(vocab_size=64,hidden_size=16,intermediate_size=32,
        num_layers=2,num_heads=2,num_kv_heads=1,max_seq_len=20,window_size=3,
        attention_every=2,rope_percent=.5,qk_norm=True,attention_output_gate=True,
        tie_word_embeddings=True)).eval()
    binding=WorkerBinding('cpu-fixture','incarnation-0',0)
    limits=SamplerLimits(max_group_size=4,max_prompt_tokens=8,max_new_tokens=4,
        max_group_action_tokens=16,max_estimated_kv_bytes=1<<28,max_output_buffer_bytes=1<<20)
    sampler=TensorCachedSampler(model,binding=binding,limits=limits)
    # Synthetic identity is only a sampler-unit-test fixture, not a DCP weight ACK.
    head=PolicyHead(run_id='synthetic-run',trainer_incarnation='synthetic-trainer',
        journal_epoch=0,policy_revision=0,actor_weight_sha256='a'*64,
        model_config_sha256=model_config_sha256(model))
    sampler.activate_after_install(head,
        worker_binding=WorkerBinding('cpu-fixture','incarnation-0',1),
        observed_weight_sha256='a'*64)
    return model,sampler,head


def full_prefix_reference(model,prompt,k,seed,max_new,eos):
    ids=[[] for _ in range(k)]; scores=[[] for _ in range(k)]
    active=torch.ones(k,dtype=torch.bool); prefix=prompt[None,:].expand(k,-1).contiguous()
    gen=torch.Generator(device='cpu').manual_seed(seed)
    with torch.no_grad():
        for _ in range(max_new):
            logp=model(prefix)[:,-1].float().log_softmax(-1)
            token=torch.multinomial(logp.exp(),1,generator=gen).squeeze(-1)
            was=active.clone()
            for row in range(k):
                if bool(was[row]):
                    value=int(token[row]); ids[row].append(value); scores[row].append(float(logp[row,value]))
            active=was & token.ne(eos)
            if not bool(active.any()): break
            prefix=torch.cat((prefix,token[:,None]),dim=1)
    return ids,scores


class FixedGroupBatchCpuTests(unittest.TestCase):
    def test_group_k_cached_logits_logprobs_match_full_prefix_reference(self):
        model,sampler,head=fixture(); prompt=torch.tensor([1,7,3],dtype=torch.int64)
        k=4; seed=991; cap=4; eos=0
        group=sampler.generate_group(task_id='synthetic-task',prompt_id='synthetic-prompt',
            sampling_seed=seed,prompt_ids=prompt,group_size=k,max_new_tokens=cap,
            eos_token_id=eos,expected_head_sha256=head.digest,prefill_chunk_size=2)
        ids,scores=full_prefix_reference(model,prompt,k,seed,cap,eos)
        for row,member in enumerate(group.members):
            self.assertEqual(list(member.response_ids),ids[row])
            torch.testing.assert_close(torch.tensor(member.behavior_logprobs),torch.tensor(scores[row]),rtol=1e-5,atol=2e-6)
            self.assertEqual(len(member.action_mask),len(ids[row]))
            self.assertTrue(all(member.action_mask))
            self.assertEqual(member.terminated,bool(ids[row] and ids[row][-1]==eos))
            self.assertEqual(member.truncated,not member.terminated and len(ids[row])==cap)

    def test_mixed_eos_rows_count_eos_and_do_not_add_inactive_actions(self):
        _model,sampler,head=fixture(); prompt=torch.tensor([1,2,3],dtype=torch.int64)
        draws=iter([torch.tensor([[0],[5],[0],[6]]),
                    torch.tensor([[7],[0],[8],[9]]),
                    torch.tensor([[3],[4],[2],[0]])])
        def scripted(*args,**kwargs): return next(draws).to(args[0].device)
        with patch('torch.multinomial',side_effect=scripted):
            group=sampler.generate_group(task_id='mixed-eos',prompt_id='same-prompt',
                sampling_seed=12,prompt_ids=prompt,group_size=4,max_new_tokens=4,
                eos_token_id=0,expected_head_sha256=head.digest)
        expected=[(0,),(5,0),(0,),(6,9,0)]
        for member,tokens in zip(group.members,expected):
            self.assertEqual(member.response_ids,tokens)
            self.assertEqual(len(member.behavior_logprobs),len(tokens))
            self.assertEqual(member.action_mask,(True,)*len(tokens))
            self.assertTrue(member.terminated)
            self.assertFalse(member.truncated)

    def test_same_seed_retries_replay_group_and_stale_head_is_rejected(self):
        _model,sampler,head=fixture(); prompt=torch.tensor([4,2,6],dtype=torch.int64)
        kwargs=dict(task_id='retry-task',prompt_id='stable-prompt',sampling_seed=87,
            prompt_ids=prompt,group_size=4,max_new_tokens=4,eos_token_id=0,
            expected_head_sha256=head.digest)
        first=sampler.generate_group(**kwargs); retry=sampler.generate_group(**kwargs)
        self.assertEqual(first.members,retry.members)
        kwargs['expected_head_sha256']='b'*64
        with self.assertRaises(ValueError): sampler.generate_group(**kwargs)

    def test_weight_change_refuses_snapshot_bound_sampler(self):
        model,sampler,head=fixture()
        with torch.no_grad(): next(model.parameters()).add_(0.01)
        with self.assertRaises(RuntimeError):
            sampler.generate_group(task_id='stale-weight',prompt_id='p',sampling_seed=1,
                prompt_ids=torch.tensor([1,2]),group_size=2,max_new_tokens=2,eos_token_id=0,
                expected_head_sha256=head.digest)

if __name__=='__main__': unittest.main()

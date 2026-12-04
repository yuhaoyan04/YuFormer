import asyncio
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'model/src'))
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.online_training import AsyncReferenceGRPO, weight_digest, response_logprobs
from yuformer_rl.policy_queue import Rollout
from yuformer_rl.objectives import grouped_advantages, clipped_policy_loss


def fixture():
    torch.manual_seed(17)
    model=YuFormerModel(ModelConfig(vocab_size=64,hidden_size=16,intermediate_size=32,num_layers=2,
        num_heads=2,num_kv_heads=1,max_seq_len=16,window_size=4,attention_every=2,rope_percent=.5,
        qk_norm=True,attention_output_gate=True,tie_word_embeddings=True))
    prompts=[{'id':str(i),'input_ids':[1+i,8,9],'gold':i%4} for i in range(4)]
    return model,prompts


@pytest.mark.parametrize('capacity',[1,4])
def test_actual_async_native_rollout_grpo_and_all_worker_weight_acknowledgements(capacity):
    model,prompts=fixture();before=weight_digest(model);optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    engine=AsyncReferenceGRPO(model,optimizer,prompts,lambda p,r,t:float(r[0]%4==p['gold']),
        max_new_tokens=3,eos_token_id=63,workers=2,capacity_groups=capacity)
    result=asyncio.run(engine.run(3))
    assert result['optimizer_updates']==3 and result['policy_version']==3
    assert result['all_worker_versions']==[3,3]
    assert result['weight_sha256']==weight_digest(model)!=before
    assert engine.queue.outstanding_tokens==0
    assert result['discarded_stale_groups']==0
    assert all(row['groups']==2 for row in result['trace'] if row['status']=='OPTIMIZER_UPDATED')
    assert all(row['fresh_behavior_logprob_max_delta']<2e-5 for row in result['trace'] if row['status']=='OPTIMIZER_UPDATED')


def test_failed_grader_wakes_waiting_learner_without_model_update():
    model,prompts=fixture();before=weight_digest(model);optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    engine=AsyncReferenceGRPO(model,optimizer,prompts,lambda p,r,t:None,max_new_tokens=2,eos_token_id=63)
    with pytest.raises(ValueError,match='verification failure'):
        asyncio.run(asyncio.wait_for(engine.run(1),timeout=15))
    assert weight_digest(model)==before


@pytest.mark.parametrize('kwargs,message',[
    ({'groups_per_update':1.5},'positive integers'),
    ({'workers':True},'positive integers')])
def test_fractional_geometry_rejected_before_sampling(kwargs,message):
    model,prompts=fixture();before=weight_digest(model)
    with pytest.raises(ValueError,match=message):
        AsyncReferenceGRPO(model,torch.optim.AdamW(model.parameters()),prompts,lambda p,r,t:0.,**kwargs)
    assert weight_digest(model)==before


def test_variable_response_batch_matches_one_direct_global_token_objective():
    import copy
    model,prompts=fixture();reference=copy.deepcopy(model)
    optimizer=torch.optim.SGD(model.parameters(),lr=.01);expected_optimizer=torch.optim.SGD(reference.parameters(),lr=.01)
    engine=AsyncReferenceGRPO(model,optimizer,prompts,lambda p,r,t:0.,group_size=4,kl_beta=0.)
    responses=[[(11,12),(21,22),(31,32),(41,42)],[(12,13,14),(22,23),(32,),(42,43,44)]]
    groups=[]
    for index,values in enumerate(responses):
        with torch.no_grad():old,_=response_logprobs(model,prompts[index]['input_ids'],values)
        groups.append([Rollout(prompts[index]['id'],f'{index}:{i}',0,weight_digest(model),tuple(r),
            tuple(float(x) for x in old[i,:len(r)]),float(i%2),True) for i,r in enumerate(values)])
    engine.update(groups)
    all_responses=[r for group in responses for r in group];width=max(map(len,all_responses));prefix=3
    tokens=torch.zeros((8,prefix+width),dtype=torch.long);valid=torch.zeros_like(tokens,dtype=torch.bool)
    targets=torch.zeros((8,width),dtype=torch.long);mask=torch.zeros_like(targets,dtype=torch.bool);old=torch.zeros_like(targets,dtype=torch.float)
    for index,r in enumerate(all_responses):
        prompt=prompts[index//4]['input_ids'];tokens[index,:prefix]=torch.tensor(prompt)
        tokens[index,prefix:prefix+len(r)]=torch.tensor(r);valid[index,:prefix+len(r)]=True
        targets[index,:len(r)]=torch.tensor(r);mask[index,:len(r)]=True
        old[index,:len(r)]=torch.tensor(groups[index//4][index%4].behavior_logprobs)
    logits=reference(tokens[:,:-1],attention_mask=valid[:,:-1])[:,prefix-1:]
    current=logits.log_softmax(-1).gather(-1,targets[:,:,None]).squeeze(-1)
    advantages,_=grouped_advantages(torch.tensor([float(i%2) for i in range(8)]),group_size=4)
    loss,_=clipped_policy_loss(current,old,advantages,mask,kl_beta=0.)
    expected_optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(reference.parameters(),1.,error_if_nonfinite=True);expected_optimizer.step()
    for a,b in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-7)

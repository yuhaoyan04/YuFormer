import asyncio
import hashlib
import json
import random

import numpy as np
import pytest
import torch

from test_online_training import fixture
from yuformer_rl.online_training import AsyncReferenceGRPO,weight_digest
from yuformer_rl.online_checkpoint import save_quiescent,load_quiescent,file_sha

REWARD=hashlib.sha256(b'unit-test-mod4-reward-contract').hexdigest()
REFERENCE=hashlib.sha256(b'unit-test-frozen-reference-artifact').hexdigest()
KW={'reward_identity':REWARD,'reference_identity':REFERENCE}


def engine(*,seed=71,inverse=False,prompt_delta=0,lr=.001):
    model,prompts=fixture()
    prompts[0]['gold']+=prompt_delta
    return AsyncReferenceGRPO(model,torch.optim.AdamW(model.parameters(),lr=lr),prompts,
        lambda p,r,t:float((r[0]%4==p['gold'])!=inverse),max_new_tokens=3,eos_token_id=63,workers=2,seed=seed)


@pytest.fixture
def saved(tmp_path):
    learner=engine();asyncio.run(learner.run(3));path=tmp_path/'checkpoint';save_quiescent(learner,path,**KW)
    return learner,path


def test_periodic_native_cpu_state_restores_all_rng_cursors_reference_and_next_update(tmp_path):
    original=engine();paths=[]
    def checkpoint(learner):
        path=tmp_path/f'step-{learner.total_optimizer_updates}';save_quiescent(learner,path,**KW);paths.append(path)
    asyncio.run(original.run(3,checkpoint_every=2,checkpoint_callback=checkpoint))
    assert [p.name for p in paths]==['step-2','step-3']
    expected_torch=torch.get_rng_state();expected_python=random.getstate();expected_numpy=np.random.get_state()
    resumed=engine();torch.rand(11);random.random();np.random.random(7)
    load_quiescent(resumed,paths[-1],**KW)
    assert resumed.version==3 and resumed.total_optimizer_updates==3
    assert weight_digest(original.model)==weight_digest(resumed.model)
    assert weight_digest(original.reference)==weight_digest(resumed.reference)
    assert torch.equal(torch.get_rng_state(),expected_torch) and random.getstate()==expected_python
    actual_numpy=np.random.get_state();assert actual_numpy[0]==expected_numpy[0] and np.array_equal(actual_numpy[1],expected_numpy[1]) and actual_numpy[2:]==expected_numpy[2:]
    for a,b in zip(original.workers,resumed.workers):
        assert a.cursor==b.cursor and a.generated_tokens==b.generated_tokens and a.terminated_responses==b.terminated_responses
        assert torch.equal(a.generator.get_state(),b.generator.get_state())
    async def controlled_batch(learner):
        state={k:v.detach().clone() for k,v in learner.model.state_dict().items()};sha=weight_digest(learner.model);groups=[]
        for index,worker in enumerate(learner.workers):
            await worker.install(learner.version,sha,state)
            for _ in range(32):
                prompt=learner.prompts[(index+worker.cursor*len(learner.workers))%len(learner.prompts)]
                group=await worker.generate(prompt,learner.reward_function)
                if len({r.reward for r in group})>1:groups.append(group);break
            else:raise AssertionError('controlled diagnostic could not find an eligible group')
        return groups
    first=asyncio.run(controlled_batch(original));second=asyncio.run(controlled_batch(resumed))
    assert first==second
    a=original.update(first);b=resumed.update(second)
    assert a['loss']==b['loss'] and weight_digest(original.model)==weight_digest(resumed.model)
    for p,q in zip(original.optimizer.state.values(),resumed.optimizer.state.values()):
        for name in p:
            if isinstance(p[name],torch.Tensor):torch.testing.assert_close(p[name],q[name],rtol=0,atol=0)
            else:assert p[name]==q[name]


def journal_binding(version):
    value={'run_sha256':'a'*64,'policy_version_before':version-1,'weight_sha256_before':'b'*64,
        'policy_version_after':version,'tasks':{'c'*64:'d'*64}}
    value['update_id']=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return value


def test_checkpoint_binds_journal_transaction_in_payload_and_requires_explicit_resume(saved,tmp_path):
    learner,_=saved;binding=journal_binding(learner.version);path=tmp_path/'journal-bound'
    manifest=save_quiescent(learner,path,**KW,rollout_journal=binding)
    assert manifest['rollout_journal']==binding
    payload=torch.load(path/'state.pt',weights_only=True)
    assert payload['rollout_journal']==binding
    with pytest.raises(ValueError,match='journal binding mismatch'):
        load_quiescent(engine(),path,**KW)
    resumed=engine();load_quiescent(resumed,path,**KW,rollout_journal=binding)
    assert weight_digest(resumed.model)==weight_digest(learner.model)


def test_marker_cannot_relabel_checkpoint_to_different_rollout_transaction(saved,tmp_path):
    learner,_=saved;binding=journal_binding(learner.version);path=tmp_path/'bound'
    save_quiescent(learner,path,**KW,rollout_journal=binding)
    binding['run_sha256']='e'*64
    binding['update_id']=hashlib.sha256(json.dumps({k:v for k,v in binding.items() if k!='update_id'},
        sort_keys=True,separators=(',',':')).encode()).hexdigest()
    marker=json.loads((path/'checkpoint.json').read_text());marker['rollout_journal']=binding
    (path/'checkpoint.json').write_text(json.dumps(marker))
    with pytest.raises(ValueError,match='payload rollout journal binding mismatch'):
        load_quiescent(engine(),path,**KW,rollout_journal=binding)


def test_invalid_rollout_binding_is_rejected_before_checkpoint_creation(saved,tmp_path):
    learner,_=saved;binding=journal_binding(learner.version);binding['tasks']['c'*64]='f'*64
    path=tmp_path/'invalid'
    with pytest.raises(ValueError,match='checksum mismatch'):
        save_quiescent(learner,path,**KW,rollout_journal=binding)
    assert not path.exists()


def test_real_concurrent_resume_preserves_policy_update_number_and_durable_accounting(saved,tmp_path):
    original,path=saved;resumed=engine();load_quiescent(resumed,path,**KW)
    result=asyncio.run(resumed.run(2))
    assert result['optimizer_updates']==2 and result['total_optimizer_updates']==5 and result['policy_version']==5
    assert result['all_worker_versions']==[5,5] and result['discarded_stale_groups']==0
    assert all(b.cursor>=a.cursor for a,b in zip(original.workers,resumed.workers))
    assert resumed.total_updated_response_tokens>original.total_updated_response_tokens
    manifest=save_quiescent(resumed,tmp_path/'again',**KW)
    assert manifest['total_prompt_groups']==5*resumed.groups_per_update+resumed.total_zero_variance_groups


@pytest.mark.parametrize('change',['prompt','reward','reference','seed','optimizer','callable'])
def test_changed_resume_contract_is_rejected_before_loading_actor(saved,change):
    _,path=saved;target=engine(seed=72 if change=='seed' else 71,inverse=change=='callable',
        prompt_delta=int(change=='prompt'),lr=.002 if change=='optimizer' else .001);kwargs=dict(KW)
    if change in ('reward','reference'):kwargs[change+'_identity']='f'*64
    before=weight_digest(target.model)
    with pytest.raises(ValueError,match='contract mismatch'):load_quiescent(target,path,**kwargs)
    assert weight_digest(target.model)==before and target.version==-1


def test_partial_or_byte_corrupt_checkpoint_is_not_loaded(saved,tmp_path):
    _,path=saved;partial=tmp_path/'partial';partial.mkdir();(partial/'state.pt.partial').write_bytes(b'incomplete')
    with pytest.raises(ValueError,match='not complete'):load_quiescent(engine(),partial,**KW)
    state=path/'state.pt'
    with state.open('r+b') as handle:
        handle.seek(100);byte=handle.read(1);handle.seek(100);handle.write(bytes([byte[0]^1]))
    with pytest.raises(ValueError,match='integrity mismatch'):load_quiescent(engine(),path,**KW)


@pytest.mark.parametrize('change',['counter','cursor','adam','actor'])
def test_logical_corruption_rejected_even_when_transport_hash_is_recomputed(saved,change):
    _,path=saved;state=path/'state.pt';payload=torch.load(state,weights_only=True)
    if change=='counter':payload['total_optimizer_updates']+=1
    if change=='cursor':payload['samplers'][0]['cursor']+=1
    if change=='adam':next(iter(payload['optimizer']['state'].values()))['step']+=1
    if change=='actor':next(iter(payload['actor'].values())).flatten()[0]+=1
    torch.save(payload,state);manifest=json.loads((path/'checkpoint.json').read_text());manifest['state'].update(bytes=state.stat().st_size,sha256=file_sha(state));(path/'checkpoint.json').write_text(json.dumps(manifest))
    target=engine()
    with pytest.raises(ValueError):load_quiescent(target,path,**KW)
    if change=='actor':
        assert target._ran
        with pytest.raises(ValueError,match='immutable run'):asyncio.run(target.run(1))


def test_checkpoint_refuses_inflight_boundary_and_changed_source_without_updating_actor(tmp_path,monkeypatch):
    target=engine();before=weight_digest(target.model)
    with pytest.raises(ValueError,match='quiescent'):save_quiescent(target,tmp_path/'unsafe',**KW)
    import yuformer_rl.online_training as runtime
    monkeypatch.setattr(runtime,'runtime_source_identity',lambda:{'unexpected.py':'f'*64})
    with pytest.raises(ValueError,match='source changed'):asyncio.run(target.run(1))
    assert weight_digest(target.model)==before


def test_manual_publication_cannot_add_an_unaccounted_policy_version_before_run():
    target=engine();asyncio.run(target.publish(generation_budget=0));before=weight_digest(target.model)
    with pytest.raises(ValueError,match='fresh/restored engine'):asyncio.run(target.run(1))
    assert target.total_optimizer_updates==0 and weight_digest(target.model)==before


@pytest.mark.parametrize('budget',[1.5,True])
def test_noninteger_update_budget_does_not_round_up_into_optimizer_steps(budget):
    target=engine();before=weight_digest(target.model)
    with pytest.raises(ValueError,match='positive budget'):asyncio.run(target.run(budget))
    assert target.version==-1 and target.total_optimizer_updates==0 and weight_digest(target.model)==before


def test_reward_closure_mutation_is_fenced_before_any_optimizer_step():
    model,prompts=fixture();state={'inverse':False}
    target=AsyncReferenceGRPO(model,torch.optim.AdamW(model.parameters(),lr=.001),prompts,
        lambda p,r,t:float((r[0]%4==p['gold'])!=state['inverse']),max_new_tokens=3,eos_token_id=63)
    before=weight_digest(model);state['inverse']=True
    with pytest.raises(ValueError,match='reward callable changed'):asyncio.run(target.run(1))
    assert target.version==-1 and target.total_optimizer_updates==0 and weight_digest(model)==before


def test_stateful_bound_reward_is_not_silently_certified_by_the_cpu_checkpoint(tmp_path):
    class Reward:
        def grade(self,p,r,t):return float(r[0]%4==p['gold'])
    model,prompts=fixture();target=AsyncReferenceGRPO(model,torch.optim.AdamW(model.parameters(),lr=.001),prompts,
        Reward().grade,max_new_tokens=3,eos_token_id=63)
    asyncio.run(target.run(2))
    with pytest.raises(ValueError,match='qualified pure Python'):save_quiescent(target,tmp_path/'unsupported',**KW)
    assert not (tmp_path/'unsupported').exists()


def test_checkpoint_io_failure_stops_before_an_extra_update_and_keeps_the_last_complete_boundary(tmp_path):
    target=engine()
    def callback(owner):
        if owner.total_optimizer_updates==2:raise OSError('injected checkpoint I/O failure')
        save_quiescent(owner,tmp_path/f'step-{owner.total_optimizer_updates}',**KW)
    with pytest.raises(OSError,match='injected'):asyncio.run(target.run(5,checkpoint_every=1,checkpoint_callback=callback))
    assert target.total_optimizer_updates==target.version==2 and target.credits==target.queue.outstanding_tokens==0
    restored=engine();load_quiescent(restored,tmp_path/'step-1',**KW)
    result=asyncio.run(restored.run(1));assert result['total_optimizer_updates']==result['policy_version']==2


@pytest.mark.parametrize('change',['lr','kl','rope','eos','group','reference','roster'])
def test_runtime_configuration_or_reference_mutation_is_rejected_before_training(change):
    target=engine();before=weight_digest(target.model)
    if change=='lr':target.optimizer.param_groups[0]['lr']*=2
    if change=='kl':target.kl_beta*=2
    if change=='rope':target.model.config.rope_base*=2
    if change=='eos':target.workers[0].eos=0
    if change=='group':target.workers[0].group_size=4
    if change=='reference':
        with torch.no_grad():next(target.reference.parameters()).flatten()[0]+=1
    if change=='roster':target.prompts=tuple(target.prompts)
    # tuple(existing_tuple) preserves identity, so use an explicitly new roster.
    if change=='roster':target.prompts=tuple(list(target.prompts))
    with pytest.raises(ValueError,match='configuration changed|reference weights changed'):asyncio.run(target.run(1))
    assert target.total_optimizer_updates==0 and target.version==-1 and weight_digest(target.model)==before


def test_original_prompt_mutation_cannot_change_the_frozen_training_roster():
    model,prompts=fixture();target=AsyncReferenceGRPO(model,torch.optim.AdamW(model.parameters(),lr=.001),prompts,
        lambda p,r,t:float(r[0]%4==p['gold']),max_new_tokens=3,eos_token_id=63)
    original=target.prompts[0]['gold'];prompts[0]['gold']+=1;prompts[0]['input_ids'][0]=63
    assert target.prompts[0]['gold']==original and target.prompts[0]['input_ids'][0]!=63
    with pytest.raises(TypeError):target.prompts[0]['gold']=99
    result=asyncio.run(target.run(1));assert result['optimizer_updates']==1


@pytest.mark.parametrize('bad',['fractional_token','over_context'])
def test_all_prompt_token_geometry_is_admitted_before_rollout_starts(bad):
    model,prompts=fixture();before=weight_digest(model)
    if bad=='fractional_token':prompts[-1]['input_ids'][0]=1.5
    else:prompts[-1]['input_ids']=[1]*model.config.max_seq_len
    with pytest.raises(ValueError,match='token/context geometry'):
        AsyncReferenceGRPO(model,torch.optim.AdamW(model.parameters(),lr=.001),prompts,lambda p,r,t:0.,max_new_tokens=3,eos_token_id=63)
    assert weight_digest(model)==before


def test_actual_child_sigkill_before_and_after_durable_completion_marker(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    root=Path(__file__).resolve().parents[2];out=tmp_path/'qualification'
    result=subprocess.run([sys.executable,str(root/'rl/scripts/qualify_cpu_online_recovery.py'),'--out',str(out)],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=100)
    assert result.returncode==0,result.stderr[-4000:]+result.stdout[-3000:]
    report=json.loads((out/'qualification.json').read_text())
    assert report['partial_checkpoint_rejected'] and report['controlled_next_update_max_parameter_delta']==0
    assert report['partial_sigkill']['returncode']==report['complete_sigkill']['returncode']==-9
    assert report['resumed_policy_version']==report['resumed_total_optimizer_updates']==6

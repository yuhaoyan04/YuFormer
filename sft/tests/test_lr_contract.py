import copy
from pathlib import Path
import sys

import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/p) for p in ['sft/backends/torchtitan','model/src','pretrain/backends/torchtitan']]
from yuformer_sft_ext.lr import SFTLRSchedulersContainer


def build(total=7,warmup=2,minimum=.1):
    p=torch.nn.Parameter(torch.zeros(()))
    optimizer=torch.optim.AdamW([p],lr=.02)
    scheduler=SFTLRSchedulersContainer.Config(total_steps=total,warmup_steps=warmup,
        min_lr_factor=minimum).build(optimizers=[optimizer],training_steps=total)
    return p,optimizer,scheduler


def update(p,optimizer,scheduler,gradient):
    used=optimizer.param_groups[0]['lr']
    p.grad=torch.full_like(p,gradient)
    optimizer.step();scheduler.step()
    return used


@pytest.mark.parametrize('warmup',[0,1,2,6])
def test_real_optimizer_updates_reach_declared_peak_and_final_lr(warmup):
    p,opt,sched=build(warmup=warmup)
    used=[update(p,opt,sched,.1+i) for i in range(7)]
    assert used[0]==pytest.approx(.02/warmup if warmup else .02)
    assert used[max(0,warmup-1)]==pytest.approx(.02)
    assert used[-1]==pytest.approx(.002,rel=1e-14)
    assert all(a<=b for a,b in zip(used[:warmup-1],used[1:warmup]))
    assert all(a>=b for a,b in zip(used[max(0,warmup-1):-1],used[max(1,warmup):]))
    assert sched.state_dict()['last_epoch']==7
    assert opt.param_groups[0]['lr']==pytest.approx(.002)


def test_real_optimizer_state_and_next_lr_resume_exactly():
    p,opt,sched=build()
    for i in range(3):update(p,opt,sched,.1+i)
    saved_parameter=p.detach().clone();saved_opt=copy.deepcopy(opt.state_dict());saved_sched=copy.deepcopy(sched.state_dict())
    expected=[update(p,opt,sched,.1+i) for i in range(3,7)]
    restored,opt2,sched2=build();restored.data.copy_(saved_parameter);opt2.load_state_dict(saved_opt)
    opt2.param_groups[0]['lr']=.999
    sched2.load_state_dict(saved_sched)
    assert opt2.param_groups[0]['lr']==expected[0]
    actual=[update(restored,opt2,sched2,.1+i) for i in range(3,7)]
    assert actual==expected and torch.equal(restored,p)
    assert sched2.state_dict()==sched.state_dict()
    for field in opt.state[p]:
        torch.testing.assert_close(opt2.state[restored][field],opt.state[p][field],rtol=0,atol=0)


@pytest.mark.parametrize('total,warmup,minimum',[(0,0,.1),(7,7,.1),(7,True,.1),
    (7,1,float('nan')),(7,1,float('inf')),(7,1,-.1),(7,1,1.1),(7,1,True),(1,0,.1)])
def test_invalid_or_ambiguous_lr_budgets_are_rejected_before_optimizer_use(total,warmup,minimum):
    with pytest.raises(ValueError):build(total,warmup,minimum)


def test_single_constant_update_has_unambiguous_endpoints():
    p,opt,sched=build(1,0,1.)
    assert update(p,opt,sched,.1)==.02 and opt.param_groups[0]['lr']==.02


@pytest.mark.parametrize('field,value',[('total_steps',8),('warmup_steps',1),('min_lr_factor',.2),('warmup_steps',True)])
def test_changed_checkpoint_schedule_is_rejected_without_mutating_optimizer(field,value):
    p,opt,sched=build();state=copy.deepcopy(sched.state_dict());state['sft_lr_schedule'][field]=value
    before=opt.param_groups[0]['lr']
    with pytest.raises(ValueError,match='checkpoint schedule'):
        sched.load_state_dict(state)
    assert opt.param_groups[0]['lr']==before and sched.state_dict()['last_epoch']==0


@pytest.mark.parametrize('counter',[-1,8,True,1.5])
def test_corrupt_checkpoint_update_counter_is_rejected(counter):
    p,opt,sched=build();state=sched.state_dict();state['last_epoch']=counter
    with pytest.raises(ValueError,match='update counter'):
        sched.load_state_dict(state)


def test_old_checkpoint_without_schedule_identity_is_rejected():
    p,opt,sched=build()
    with pytest.raises(ValueError,match='schedule identity'):
        sched.load_state_dict({'last_epoch':0})


def test_hidden_lr_horizon_or_stable_ratio_cannot_override_complete_pack_budget():
    p=torch.nn.Parameter(torch.zeros(()));opt=torch.optim.AdamW([p],lr=.02)
    with pytest.raises(ValueError,match='finite complete-pack'):
        SFTLRSchedulersContainer.Config(total_steps=8,warmup_steps=1).build(optimizers=[opt],training_steps=7)
    with pytest.raises(ValueError,match='implicit stable/virtual'):
        SFTLRSchedulersContainer.Config(total_steps=7,warmup_steps=1,decay_ratio=.5).build(optimizers=[opt],training_steps=7)

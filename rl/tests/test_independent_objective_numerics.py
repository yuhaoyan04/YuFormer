"""Independent scalar finite-difference checks, synthetic CPU only."""
import math
import pytest
import torch
from yuformer_rl.objectives import clipped_policy_loss

def scalar_oracle(new, old, advantage, reference, mask, reduction):
    rows=[]
    for i in range(3):
        values=[]
        for j in range(4):
            if not mask[i][j]: continue
            ratio=math.exp(new[i][j]-old[i][j])
            clipped=max(.8,min(1.28,ratio))
            delta=reference[i][j]-new[i][j]
            values.append(-min(ratio*advantage[i],clipped*advantage[i])+.07*(math.exp(delta)-delta-1))
        rows.append(values)
    if reduction=='sequence_mean': return sum(sum(x)/len(x) for x in rows)/3
    return sum(sum(x) for x in rows)/sum(len(x) for x in rows)

@pytest.mark.parametrize('reduction',['token_mean','sequence_mean'])
def test_clipped_kl_loss_and_gradients_match_independent_scalar_finite_differences(reduction):
    torch.set_num_threads(1)
    old=[[-2.,-2.1,-1.7,-3.],[-2.5,-2.2,-2.8,-1.6],[-1.2,-2.6,-2.,-2.3]]
    delta=[[.04,.6,-.6,.1],[-.6,.6,.1,-.05],[.2,-.1,.03,.05]]
    new=[[a+b for a,b in zip(x,y)] for x,y in zip(old,delta)]
    reference=[[x-.12 for x in r] for r in old]
    mask=[[True,True,False,False],[True,True,True,False],[True,True,True,True]]
    advantages=[1.3,-.7,.4]
    n=torch.tensor(new,dtype=torch.float64,requires_grad=True)
    o=torch.tensor(old,dtype=torch.float64,requires_grad=True)
    a=torch.tensor(advantages,dtype=torch.float64,requires_grad=True)
    r=torch.tensor(reference,dtype=torch.float64,requires_grad=True)
    loss,_=clipped_policy_loss(n,o,a,torch.tensor(mask),reference_logp=r,kl_beta=.07,reduction=reduction)
    assert float(loss)==pytest.approx(scalar_oracle(new,old,advantages,reference,mask,reduction),abs=1e-12)
    loss.backward()
    step=1e-6
    for i in range(3):
        for j in range(4):
            plus=[x[:] for x in new];minus=[x[:] for x in new]
            plus[i][j]+=step;minus[i][j]-=step
            expected=(scalar_oracle(plus,old,advantages,reference,mask,reduction)-scalar_oracle(minus,old,advantages,reference,mask,reduction))/(2*step)
            assert float(n.grad[i,j])==pytest.approx(expected,abs=2e-9)
    assert o.grad is None and a.grad is None and r.grad is None

def test_masked_nonfinite_reference_and_policy_values_have_zero_finite_gradient():
    n=torch.tensor([[-2.,float('nan')],[-2.1,float('inf')]],dtype=torch.float64,requires_grad=True)
    o=torch.tensor([[-2.05,float('nan')],[-2.,float('inf')]],dtype=torch.float64)
    ref=torch.tensor([[-2.2,float('inf')],[-2.3,float('nan')]],dtype=torch.float64)
    mask=torch.tensor([[True,False],[True,False]])
    loss,_=clipped_policy_loss(n,o,torch.tensor([1.,-1.]),mask,reference_logp=ref,kl_beta=.07)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(n.grad).all()
    assert torch.equal(n.grad[:,1],torch.zeros(2,dtype=torch.float64))

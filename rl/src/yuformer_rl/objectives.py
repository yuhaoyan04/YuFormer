"""Explicit GRPO/DAPO-style reference objectives for numerical qualification."""
import math
import torch


def grouped_advantages(rewards, *, group_size, epsilon=1e-8):
    if (not torch.is_tensor(rewards) or rewards.ndim!=1 or rewards.is_complex() or type(group_size) is not int
            or group_size<2 or rewards.numel()%group_size):
        raise ValueError('rewards require complete contiguous prompt groups')
    if (not torch.isfinite(rewards).all() or isinstance(epsilon,bool)
            or not isinstance(epsilon,(int,float)) or not math.isfinite(epsilon) or epsilon<=0):
        raise ValueError('invalid rewards/epsilon')
    groups=rewards.detach().float().reshape(-1,group_size)
    if not torch.isfinite(groups).all():
        raise ValueError('rewards exceed the finite float32 objective range')
    std=groups.std(dim=1,unbiased=False)
    if not torch.isfinite(std).all():
        raise ValueError('reward group scale is not finite in float32')
    eligible=std>epsilon
    adv=(groups-groups.mean(dim=1,keepdim=True))/(std[:,None]+epsilon)
    if not torch.isfinite(adv).all():
        raise ValueError('group-normalized advantages are nonfinite')
    adv[~eligible]=0
    return adv.reshape(-1),eligible.repeat_interleave(group_size)


def clipped_policy_loss(new_logp,behavior_logp,advantages,response_mask,*,
                        clip_low=.2,clip_high=.28,reference_logp=None,kl_beta=0.,reduction='token_mean'):
    if (new_logp.ndim!=2 or behavior_logp.shape!=new_logp.shape or response_mask.shape!=new_logp.shape
            or advantages.shape!=(new_logp.shape[0],) or response_mask.dtype!=torch.bool):
        raise ValueError('response logprobs, advantages and bool masks must align')
    if not all(math.isfinite(v) for v in (clip_low,clip_high,kl_beta)) or not 0<clip_low<1 or clip_high<=0 or kl_beta<0:
        raise ValueError('invalid policy-loss parameters')
    if not response_mask.any():raise ValueError('no scored response tokens')
    if not torch.isfinite(new_logp[response_mask]).all() or not torch.isfinite(behavior_logp[response_mask]).all() or not torch.isfinite(advantages).all():
        raise ValueError('nonfinite scored policy values')
    # Pad values may be NaN; exclude them before any exponentiation/backward.
    delta=torch.where(response_mask,new_logp-behavior_logp.detach(),0.)
    ratio=delta.exp()
    if not torch.isfinite(ratio).all():raise ValueError('importance ratio overflow')
    adv=advantages.detach()[:,None]
    objective=torch.minimum(ratio*adv,ratio.clamp(1-clip_low,1+clip_high)*adv)
    values=-objective
    kl=torch.zeros_like(values)
    if kl_beta:
        if reference_logp is None or reference_logp.shape!=new_logp.shape:raise ValueError('reference policy required for KL')
        diff=torch.where(response_mask,reference_logp.detach()-new_logp,0.)
        kl=diff.exp()-diff-1
        if not torch.isfinite(kl).all():raise ValueError('nonfinite KL estimator')
        values=values+kl_beta*kl
    if reduction=='token_mean':loss=values[response_mask].mean()
    elif reduction=='sequence_mean':
        lengths=response_mask.sum(dim=1)
        if not (lengths>0).all():raise ValueError('empty response in sequence mean')
        loss=((values*response_mask).sum(dim=1)/lengths).mean()
    else:raise ValueError('unknown policy loss normalization')
    return loss,{'mean_importance_ratio':float(ratio[response_mask].detach().mean()),
                 'kl_estimate':float(kl[response_mask].detach().mean()),
                 'scored_tokens':int(response_mask.sum())}

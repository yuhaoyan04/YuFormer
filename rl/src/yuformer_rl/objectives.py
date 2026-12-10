"""Explicit GRPO/DAPO-style reference objectives for numerical qualification."""
import math
import torch

GROUPED_ADVANTAGES_FILTER_CONTRACT = {
    'name': 'yuformer_rl.grouped_advantages',
    'version': 1,
    'reward_dtype': 'float32',
    'population_std': True,
    'epsilon': 1e-8,
    'eligible_comparison': 'strict_std_greater_than_epsilon',
    'invalid_numeric_policy': 'reject_separately_not_zero_reward',
}


def grouped_advantages(rewards, *, group_size,
                       epsilon=GROUPED_ADVANTAGES_FILTER_CONTRACT['epsilon']):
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


def classify_reward_group(rewards, *, epsilon=GROUPED_ADVANTAGES_FILTER_CONTRACT['epsilon']):
    """Classify one complete reward group using the exact training objective.

    Numeric-invalid input is deliberately distinct from a valid low-spread
    group. In particular, finite Python doubles can overflow on the objective's
    float32 cast, and finite float32 values can overflow the population std.
    """
    try:
        values = tuple(rewards)
    except TypeError as exc:
        raise ValueError("reward group must be a finite iterable") from exc
    if len(values) < 2 or any(type(value) not in (int, float) for value in values):
        return {"status": "NUMERIC_INVALID", "reason": "python_reward_not_finite_numeric"}
    try:
        if any(not math.isfinite(float(value)) for value in values):
            return {"status": "NUMERIC_INVALID", "reason": "python_reward_not_finite_numeric"}
    except (OverflowError, TypeError, ValueError):
        return {"status": "NUMERIC_INVALID", "reason": "python_reward_not_finite_numeric"}
    try:
        tensor = torch.tensor(values, dtype=torch.float32)
    except (OverflowError, RuntimeError, TypeError):
        return {"status": "NUMERIC_INVALID", "reason": "float32_reward_conversion_failed"}
    if not bool(torch.isfinite(tensor).all()):
        return {"status": "NUMERIC_INVALID", "reason": "float32_reward_overflow"}
    try:
        spread = tensor.std(unbiased=False)
    except (OverflowError, RuntimeError, ValueError):
        return {"status": "NUMERIC_INVALID", "reason": "float32_population_std_failed"}
    if not bool(torch.isfinite(spread)):
        return {"status": "NUMERIC_INVALID", "reason": "float32_population_std_nonfinite"}
    try:
        advantages, eligible = grouped_advantages(
            tensor, group_size=len(values), epsilon=epsilon
        )
    except (OverflowError, RuntimeError, ValueError) as exc:
        return {"status": "NUMERIC_INVALID", "reason": "grouped_advantages_rejected:" + type(exc).__name__}
    if not bool(torch.isfinite(advantages).all()):
        return {"status": "NUMERIC_INVALID", "reason": "advantages_nonfinite"}
    accepted = bool(eligible.all())
    if accepted and not bool(torch.count_nonzero(advantages)):
        return {"status": "NUMERIC_INVALID", "reason": "eligible_group_has_all_zero_advantages"}
    status = "ELIGIBLE" if accepted else "LOW_SPREAD"
    if status == 'ELIGIBLE':
        bucket = 'eligible_nonconstant'
    elif all(value == 0 for value in values):
        bucket = 'constant_reward_zero'
    elif all(value == 1 for value in values):
        bucket = 'constant_reward_one'
    elif all(value == values[0] for value in values):
        bucket = 'constant_reward_other'
    else:
        bucket = 'nonconstant_low_spread'
    return {
        "status": status,
        "reward_bucket": bucket,
        "spread_float32_population": float(spread.item()),
        "exact_constant_python_reward": all(value == values[0] for value in values),
        "advantages_nonzero": bool(torch.count_nonzero(advantages)),
    }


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

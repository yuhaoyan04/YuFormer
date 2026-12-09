"""Input adapter for flattened trajectories with discontiguous policy actions.

This intentionally bypasses actor.shifted_actions, whose public suffix contract
is appropriate for ordinary single-response rollouts. It does not change the
actor or provide rollout/tool-runtime integration.
"""
import torch


def flattened_action_inputs(tokens, token_keep, generated_action_tokens):
    """Build actor.forward tensors from full tokens and token-level provenance.

    `generated_action_tokens` marks only tokens emitted by the policy. All
    prompt, tool-observation, and deterministic template tokens can remain
    visible in `token_keep` without becoming scored actions.
    """
    if (not isinstance(tokens, torch.Tensor) or tokens.ndim != 2
            or tokens.dtype != torch.long or tokens.shape[0] < 1 or tokens.shape[1] < 2):
        raise ValueError('tokens require nonempty int64 [batch, flattened_sequence] with width >= 2')
    masks = (token_keep, generated_action_tokens)
    if any(not isinstance(mask, torch.Tensor) or mask.shape != tokens.shape
           or mask.dtype != torch.bool or mask.device != tokens.device for mask in masks):
        raise ValueError('token and action masks must be aligned bool tensors on token device')
    if (not token_keep[:, 0].all()
            or (token_keep[:, 1:] & ~token_keep[:, :-1]).any()
            or (generated_action_tokens & ~token_keep).any()
            or generated_action_tokens[:, 0].any()):
        raise ValueError('trajectory must have a visible prefix and actions on kept causal targets')
    # Target token j is predicted at input position j-1. This mask is allowed
    # to be discontiguous; the actor itself accepts it and applies full-softmax.
    return {
        'input_ids': tokens[:, :-1],
        'next_token_ids': tokens[:, 1:].clone(),
        'response_mask': generated_action_tokens[:, 1:],
        'attention_mask': token_keep[:, :-1],
    }

"""Native action scoring with bounded projection and explicit DP reduction.

The scoring contract is full-softmax, temperature-one log probabilities. It is
not valid for temperature/top-k/top-p transformed behavior probabilities without
an independently qualified importance-correction scheme.
"""
from dataclasses import dataclass
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from yuformer_ext.model import YuFormerTitanModel
from yuformer_rl.objectives import clipped_policy_loss


def shifted_actions(tokens, token_keep, response_tokens):
    """Shift a right-padded prompt+response batch; EOS=0 is a real target.

    Masks describe tokens before shifting. Entirely masked dummy responses are
    allowed, but every row has at least one real prompt token. A response is a
    suffix of its real tokens; prompt positions are never scored.
    """
    if tokens.ndim != 2 or tokens.dtype != torch.long or tokens.shape[1] < 2:
        raise ValueError('tokens require int64 [batch, prompt+response] with width >= 2')
    if any(m.shape != tokens.shape or m.dtype != torch.bool or m.device != tokens.device
           for m in (token_keep, response_tokens)):
        raise ValueError('token/response masks must be aligned bool tensors')
    if (not token_keep[:, 0].all() or response_tokens[:, 0].any()
            or (token_keep[:, 1:] & ~token_keep[:, :-1]).any()
            or (response_tokens & ~token_keep).any()
            or (response_tokens[:, :-1] & token_keep[:, 1:] & ~response_tokens[:, 1:]).any()):
        raise ValueError('expected right padding and a nonempty prompt followed by response suffix')
    # Loss-side sentinel/mask edits must never overwrite overlapping input IDs.
    return {'input_ids': tokens[:, :-1], 'next_token_ids': tokens[:, 1:].clone(),
            'response_mask': response_tokens[:, 1:], 'attention_mask': token_keep[:, :-1]}


class RLTitanActor(YuFormerTitanModel):
    """Preserve native core.* weights and return [B,S] selected action logp.

    Projection chunks cover every position, including dummy rows, so ranks with
    equal padded geometry execute the same head-call schedule. Checkpointing
    avoids retaining all chunk logits for backward. No FSDP/GPU claim follows
    from CPU parity; use the existing model sharding policy only after separate
    collective/recomputation qualification.
    """
    _skip_lm_head = True

    @dataclass(kw_only=True, slots=True)
    class Config(YuFormerTitanModel.Config):
        logprob_chunk_tokens: int = 128
        checkpoint_projection: bool = True

    def __init__(self, config):
        if type(config.logprob_chunk_tokens) is not int or not 1 <= config.logprob_chunk_tokens <= 8192:
            raise ValueError('logprob_chunk_tokens must be an integer in [1,8192]')
        if type(config.checkpoint_projection) is not bool:
            raise ValueError('checkpoint_projection must be bool')
        super().__init__(config)

    def forward(self, input_ids, *, next_token_ids, response_mask, attention_mask):
        if input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype != torch.long:
            raise ValueError('input_ids require nonempty int64 [batch, sequence]')
        if any(t.shape != input_ids.shape or t.device != input_ids.device
               for t in (next_token_ids, response_mask, attention_mask)):
            raise ValueError('scoring tensors must share input shape/device')
        if next_token_ids.dtype != torch.long or response_mask.dtype != torch.bool or attention_mask.dtype != torch.bool:
            raise ValueError('targets must be int64 and masks must be bool')
        if (not attention_mask[:, 0].all() or (response_mask & ~attention_mask).any()
                or (attention_mask[:, 1:] & ~attention_mask[:, :-1]).any()):
            raise ValueError('scoring requires right-padded nonempty inputs and visible response predictors')
        vocab = self.model_config.vocab_size
        if (input_ids < 0).any() or (input_ids >= vocab).any():
            raise ValueError('input token outside vocabulary')
        scored = next_token_ids[response_mask]
        if (scored < 0).any() or (scored >= vocab).any():
            raise ValueError('scored target outside vocabulary')
        hidden = super().forward(input_ids, attention_mask=attention_mask).flatten(0, 1)
        targets = torch.where(response_mask, next_token_ids, 0).flatten()

        def project(h, y):
            return -F.cross_entropy(self.core.lm_head(h).float(), y, reduction='none')

        values = []
        chunk = self.titan_config.logprob_chunk_tokens
        for start in range(0, targets.numel(), chunk):
            h, y = hidden[start:start+chunk], targets[start:start+chunk]
            if self.titan_config.checkpoint_projection and torch.is_grad_enabled():
                values.append(checkpoint(project, h, y, use_reentrant=False, preserve_rng_state=False))
            else:
                values.append(project(h, y))
        logp = torch.cat(values).view_as(input_ids)
        return torch.where(response_mask, logp, 0.)


def policy_loss_sum(new_logp, behavior_logp, advantages, response_mask, **kwargs):
    """Unnormalized token objective, including graph-connected zero-local work.

    The caller must count ALL accumulation microbatches before backward and
    skip optimizer/scheduler/version advancement when the global count is zero.
    """
    if kwargs.get('reduction', 'token_mean') != 'token_mean':
        raise ValueError('distributed action objective requires token_mean')
    if (new_logp.ndim != 2 or behavior_logp.shape != new_logp.shape
            or response_mask.shape != new_logp.shape or response_mask.dtype != torch.bool
            or advantages.shape != (new_logp.shape[0],) or not torch.isfinite(advantages).all()):
        raise ValueError('unaligned policy objective')
    count = int(response_mask.sum())
    if count:
        mean, metrics = clipped_policy_loss(new_logp, behavior_logp, advantages, response_mask, **kwargs)
        return mean*count, metrics
    # Reuse parameter/reference validation even for a dummy-only rank. A single
    # synthetic finite token validates options but contributes no real loss.
    dummy = new_logp.new_zeros((1, 1))
    options = dict(kwargs)
    reference = options.pop('reference_logp', None)
    if reference is not None and reference.shape != new_logp.shape:
        raise ValueError('unaligned reference log probabilities')
    clipped_policy_loss(dummy, dummy, dummy[:, 0], torch.ones_like(dummy, dtype=torch.bool),
                        reference_logp=dummy if reference is not None else None, **options)
    zero = torch.where(response_mask, new_logp, 0.).sum()*0.
    return zero, {'scored_tokens': 0, 'mean_importance_ratio': None, 'kl_estimate': None}


def global_token_denominator(local_tokens, *, gradient_reduction, process_group=None):
    """Return (divisor, global_count); collect once per optimizer transaction.

    DDP averages gradients: divisor=N/world. The existing TorchTitan YuFormer
    policy disables FSDP gradient division: divisor=N. The choice is mandatory.
    CUDA collectives use the current CUDA device; CPU qualification uses Gloo.
    """
    if gradient_reduction not in {'mean', 'sum'}:
        raise ValueError('gradient_reduction must explicitly be mean or sum')
    if not isinstance(local_tokens, torch.Tensor) or local_tokens.ndim != 0 or local_tokens.dtype != torch.int64:
        raise ValueError('local_tokens must be a scalar int64 tensor on the collective device')
    if int(local_tokens) < 0:
        raise ValueError('negative scored token count')
    count = local_tokens.detach().clone()
    world = 1
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size(process_group)
        dist.all_reduce(count, group=process_group)
    total = int(count)
    divisor = total/world if gradient_reduction == 'mean' else float(total)
    if not math.isfinite(divisor):
        raise ValueError('nonfinite global token divisor')
    return divisor, total

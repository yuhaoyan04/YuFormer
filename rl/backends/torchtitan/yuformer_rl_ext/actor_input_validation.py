"""Shared pre-forward contract for RLTitanActor and distributed update staging.

This helper is proposed for the actor module and update core to import in the
same patch. Keeping both call sites on one validator prevents rank-local input
errors from being discovered only after peer ranks enter model collectives.
"""
from __future__ import annotations

import torch
from torch import Tensor


def validate_actor_inputs(input_ids: Tensor, *, next_token_ids: Tensor,
                          response_mask: Tensor, attention_mask: Tensor,
                          vocab_size: int, device: torch.device | None = None) -> None:
    if (not isinstance(vocab_size, int) or isinstance(vocab_size, bool)
            or vocab_size <= 0):
        raise ValueError("vocabulary size must be a positive integer")
    if (not isinstance(input_ids, Tensor) or input_ids.ndim != 2
            or not input_ids.numel() or input_ids.dtype != torch.long):
        raise ValueError("input_ids require nonempty int64 [batch, sequence]")
    if device is not None and input_ids.device != device:
        raise ValueError("input_ids are not on the actor device")
    aligned = (next_token_ids, response_mask, attention_mask)
    if any(not isinstance(value, Tensor) or value.shape != input_ids.shape
           or value.device != input_ids.device for value in aligned):
        raise ValueError("scoring tensors must share input shape/device")
    if (next_token_ids.dtype != torch.long or response_mask.dtype != torch.bool
            or attention_mask.dtype != torch.bool):
        raise ValueError("targets must be int64 and masks must be bool")
    if (not bool(attention_mask[:, 0].all())
            or bool((response_mask & ~attention_mask).any())
            or bool((attention_mask[:, 1:] & ~attention_mask[:, :-1]).any())):
        raise ValueError("scoring requires right-padded nonempty inputs and visible response predictors")
    if bool((input_ids < 0).any()) or bool((input_ids >= vocab_size).any()):
        raise ValueError("input token outside vocabulary")
    selected = next_token_ids[response_mask]
    if bool((selected < 0).any()) or bool((selected >= vocab_size).any()):
        raise ValueError("scored target outside vocabulary")

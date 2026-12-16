"""Experimental group prefill compute reuse, outside the qualified runtime tree.

Global KV buffers remain private and fully allocated for each response. This
does not implement paged KV, cross-request caching or production GPU rollout.
"""
import torch

from yuformer_rl.cached_policy import CacheState, CachedYuFormerPolicy


class GroupPrefillReusePolicy(CachedYuFormerPolicy):
    @torch.inference_mode()
    def prefill(self, input_ids, *, chunk_size=128, max_tokens=None):
        if input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            raise ValueError('nonempty rank-two prompt batch required')
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError('positive integer prefill chunk size required')
        count = input_ids.shape[0]
        shared = count > 1 and torch.equal(input_ids, input_ids[:1].expand_as(input_ids))
        self.last_prefill_reused = shared
        if not shared:
            return super().prefill(input_ids, chunk_size=chunk_size, max_tokens=max_tokens)
        logits, original = super().prefill(input_ids[:1], chunk_size=chunk_size,
                                           max_tokens=max_tokens)
        layers = []
        for layer, stored in zip(self.model.layers, original.layers):
            if stored is None:
                layers.append(None)
                continue
            keys, values = stored
            if layer.self_attn.is_full:
                # The parent decoder writes future tokens in-place. Expanding
                # one buffer with zero batch stride would alias responses and
                # is invalid; copy only the initialized prefix to private KV.
                shape = (count, *keys.shape[1:])
                private_keys = torch.empty(shape, dtype=keys.dtype, device=keys.device)
                private_values = torch.empty(shape, dtype=values.dtype, device=values.device)
                private_keys[:, :, :original.cursor].copy_(keys[:, :, :original.cursor].expand(count, -1, -1, -1))
                private_values[:, :, :original.cursor].copy_(values[:, :, :original.cursor].expand(count, -1, -1, -1))
                layers.append((private_keys, private_values))
            else:
                layers.append((keys.expand(count, -1, -1, -1).clone(), values.expand(count, -1, -1, -1).clone()))
        promoted = CacheState(policy_version=original.policy_version,cursor=original.cursor,
            batch_size=count,max_tokens=original.max_tokens,layers=layers,
            owner_token=original.owner_token)
        return logits.expand(count, -1).clone(), promoted

"""Segment-aware YuFormer attention without editing the pretrain model.

The Flex path stores block metadata rather than an S-by-S boolean mask. CPU
parity is a correctness qualification only; GPU kernels/throughput are separate.
"""
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F

from yuformer_model.attention import GQAAttention, apply_rope


@lru_cache(maxsize=1)
def compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention
    return torch.compile(flex_attention, dynamic=False)


@dataclass
class PackedLayout:
    global_mask: object
    window_mask: object
    backend: str


def packed_layout(segments, *, window_size, backend='sdpa'):
    if segments.ndim!=2 or segments.dtype!=torch.int64 or window_size<1:
        raise ValueError('invalid segment geometry/window')
    batch,length=segments.shape
    if not length:raise ValueError('empty packed input')
    if backend=='sdpa':
        pos=torch.arange(length,device=segments.device)
        delta=pos[:,None]-pos[None,:]
        causal=(delta>=0)[None,None] & (segments[:,None,:,None]==segments[:,None,None,:])
        return PackedLayout(causal,causal & (delta<window_size)[None,None],backend)
    if backend!='flex':raise ValueError('unknown packed attention backend')
    from torch.nn.attention.flex_attention import create_block_mask
    def full(b,h,q,k):
        q_safe=q.clamp_max(length-1);k_safe=k.clamp_max(length-1)
        return (q<length)&(k<length)&(q>=k)&(segments[b,q_safe]==segments[b,k_safe])
    def window(b,h,q,k):return full(b,h,q,k)&(q-k<window_size)
    # CPU runs the uncompiled block builder for parity tests. The GPU path must
    # still pass an actual pinned-Torch/Triton/H800 compile and backward canary.
    options={'B':batch,'H':None,'Q_LEN':length,'KV_LEN':length,'device':str(segments.device),
             'BLOCK_SIZE':128,'_compile':segments.device.type=='cuda'}
    return PackedLayout(create_block_mask(full,**options),create_block_mask(window,**options),backend)


class PackedGQAAttention(GQAAttention):
    def forward(self,hidden_states,rope_cos=None,rope_sin=None,attention_mask=None,position_ids=None):
        if not isinstance(attention_mask,PackedLayout):raise ValueError('packed attention requires explicit segment layout')
        batch,length,_=hidden_states.shape
        projected=self.qkv_proj(hidden_states)
        if self.has_gate:
            q,gate,k,v=torch.split(projected,[self.q_width,self.q_width,self.kv_width,self.kv_width],dim=-1)
        else:
            q,k,v=torch.split(projected,[self.q_width,self.kv_width,self.kv_width],dim=-1);gate=None
        q=q.view(batch,length,self.num_heads,self.head_dim).transpose(1,2)
        k=k.view(batch,length,self.num_kv_heads,self.head_dim).transpose(1,2)
        v=v.view(batch,length,self.num_kv_heads,self.head_dim).transpose(1,2)
        if self.config.qk_norm:q,k=self.q_norm(q),self.k_norm(k)
        if self.use_rope:
            q=apply_rope(q,rope_cos,rope_sin,position_ids);k=apply_rope(k,rope_cos,rope_sin,position_ids)
        mask=attention_mask.global_mask if self.is_full else attention_mask.window_mask
        if attention_mask.backend=='flex':
            from torch.nn.attention.flex_attention import flex_attention
            if torch.is_autocast_enabled(hidden_states.device.type):
                dtype=torch.get_autocast_dtype(hidden_states.device.type);q,k,v=q.to(dtype),k.to(dtype),v.to(dtype)
            operation=compiled_flex() if hidden_states.device.type=='cuda' else flex_attention
            out=operation(q,k,v,block_mask=mask,enable_gqa=self.num_heads!=self.num_kv_heads)
        else:
            out=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.,is_causal=False,
                enable_gqa=self.num_heads!=self.num_kv_heads)
        out=out.transpose(1,2).reshape(batch,length,self.q_width)
        if gate is not None:
            value=torch.sigmoid(gate) if self.config.bf16_hygiene else torch.sigmoid(gate.float())
            out=out*value.to(out.dtype)
        return self.o_proj(out)


def install_packed_attention(core):
    """Apply only to a NEW SFT model, retaining identical parameter names/values."""
    for i,layer in enumerate(core.layers):
        old=layer.self_attn
        device=old.qkv_proj.weight.device
        with torch.device(device):
            replacement=PackedGQAAttention(core.config,i)
        replacement.to(dtype=old.qkv_proj.weight.dtype)
        replacement.load_state_dict(old.state_dict(),strict=True)
        replacement.train(old.training)
        layer.self_attn=replacement
    return core

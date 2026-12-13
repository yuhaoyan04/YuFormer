"""Native YuFormer incremental decode, isolated from production pretraining.

Prefill chunks avoid a full S-by-S mask. Global layers retain full KV history;
SWA layers retain only their window. Production GPU performance is unqualified.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class CacheState:
    policy_version: int
    cursor: int
    batch_size: int
    max_tokens: int
    layers: list


class CachedYuFormerPolicy:
    def __init__(self,model,*,policy_version=0):
        self.model=model;self.config=model.config;self.version=policy_version
        self.parameter_versions=tuple(p._version for p in model.parameters())
        self._modules=tuple(model.modules())
        self._assert_eval_mode()
        if self.config.attn_impl!='sdpa':raise ValueError('reference cached path qualifies SDPA model semantics only')

    def _assert_eval_mode(self):
        if any(module.training for module in self._modules):
            raise ValueError('cached policy requires eval mode')

    def new_cache(self,batch_size,*,max_tokens=None):
        capacity=self.config.max_seq_len if max_tokens is None else max_tokens
        if (type(batch_size) is not int or batch_size<1 or type(capacity) is not int
                or not 1<=capacity<=self.config.max_seq_len):
            raise ValueError('invalid cache batch/capacity')
        return CacheState(policy_version=self.version,cursor=0,batch_size=batch_size,
                          max_tokens=capacity,layers=[None]*len(self.model.layers))

    @torch.inference_mode()
    def forward_chunk(self,input_ids,cache):
        self._assert_eval_mode()
        from yuformer_model.attention import apply_rope
        if cache.policy_version!=self.version or tuple(p._version for p in self.model.parameters())!=self.parameter_versions:
            raise ValueError('policy weights changed or cache has a different version')
        if input_ids.ndim!=2 or input_ids.shape[0]!=cache.batch_size or input_ids.shape[1]<1:
            raise ValueError('cache/input batch geometry mismatch')
        batch,length=input_ids.shape;start=cache.cursor;end=start+length
        capacity=cache.max_tokens
        if type(capacity) is not int or not 1<=capacity<=self.config.max_seq_len:
            raise ValueError('invalid cache capacity')
        if end>capacity:raise ValueError('incremental context budget exceeded')
        positions=torch.arange(start,end,device=input_ids.device)[None].expand(batch,-1)
        hidden=self.model.embed_tokens(input_ids)
        for index,layer in enumerate(self.model.layers):
            residual=hidden;normalized=layer.input_layernorm(hidden);attention=layer.self_attn
            projected=attention.qkv_proj(normalized)
            if attention.has_gate:
                q,gate,k,v=torch.split(projected,[attention.q_width,attention.q_width,attention.kv_width,attention.kv_width],dim=-1)
            else:
                q,k,v=torch.split(projected,[attention.q_width,attention.kv_width,attention.kv_width],dim=-1);gate=None
            q=q.view(batch,length,attention.num_heads,attention.head_dim).transpose(1,2)
            k=k.view(batch,length,attention.num_kv_heads,attention.head_dim).transpose(1,2)
            v=v.view(batch,length,attention.num_kv_heads,attention.head_dim).transpose(1,2)
            if self.config.qk_norm:q,k=attention.q_norm(q),attention.k_norm(k)
            if attention.use_rope:
                q=apply_rope(q,self.model.rope_cos,self.model.rope_sin,positions)
                k=apply_rope(k,self.model.rope_cos,self.model.rope_sin,positions)
            if attention.is_full:
                if cache.layers[index] is None:
                    kv_shape=(batch,attention.num_kv_heads,capacity,attention.head_dim)
                    cache.layers[index]=(torch.empty(kv_shape,dtype=k.dtype,device=k.device),
                                         torch.empty(kv_shape,dtype=v.dtype,device=v.device))
                stored_k,stored_v=cache.layers[index]
                stored_k[:,:,start:end]=k;stored_v[:,:,start:end]=v
                keys,values=stored_k[:,:,:end],stored_v[:,:,:end];first_key=0
            else:
                old=cache.layers[index]
                keys=k if old is None else torch.cat((old[0],k),dim=2)
                values=v if old is None else torch.cat((old[1],v),dim=2)
                first_key=end-keys.shape[2]
                keep=min(attention.window_size-1,keys.shape[2])
                if keep:
                    cache.layers[index]=(keys[:,:,-keep:].clone(),values[:,:,-keep:].clone())
                else:cache.layers[index]=None
            key_pos=torch.arange(first_key,end,device=k.device)
            query_pos=positions[0]
            mask=key_pos[None,:]<=query_pos[:,None]
            if not attention.is_full:mask &= query_pos[:,None]-key_pos[None,:]<attention.window_size
            # Explicit absolute-position mask is essential: non-square
            # is_causal=True would align a decode query to the FIRST key.
            out=F.scaled_dot_product_attention(q,keys,values,attn_mask=mask[None,None],
                dropout_p=0.,is_causal=False,enable_gqa=attention.num_heads!=attention.num_kv_heads)
            out=out.transpose(1,2).reshape(batch,length,attention.q_width)
            if gate is not None:
                gating=torch.sigmoid(gate.float()) if not self.config.bf16_hygiene else torch.sigmoid(gate)
                out=out*gating.to(out.dtype)
            hidden=residual+attention.o_proj(out)
            hidden=hidden+layer.mlp(layer.post_attention_layernorm(hidden))
        cache.cursor=end
        hidden=self.model.final_norm(hidden[:,-1:])
        weight=self.model.embed_tokens.weight if self.config.tie_word_embeddings else self.model.lm_head.weight
        return F.linear(hidden,weight).float()[:,0]

    @torch.inference_mode()
    def prefill(self,input_ids,*,chunk_size=128,max_tokens=None):
        if type(chunk_size) is not int or chunk_size<1:raise ValueError('prefill chunk size must be positive')
        capacity=self.config.max_seq_len if max_tokens is None else max_tokens
        if type(capacity) is not int or capacity<input_ids.shape[1]:raise ValueError('cache capacity is shorter than the prefill')
        cache=self.new_cache(input_ids.shape[0],max_tokens=capacity);logits=None
        for offset in range(0,input_ids.shape[1],chunk_size):
            logits=self.forward_chunk(input_ids[:,offset:offset+chunk_size],cache)
        if logits is None:raise ValueError('empty prompt')
        return logits,cache

    @torch.inference_mode()
    def generate(self,prompt_ids,*,max_new_tokens,eos_token_id,generator=None):
        if max_new_tokens<1 or prompt_ids.shape[1]+max_new_tokens>self.config.max_seq_len:
            raise ValueError('prompt/output budget exceeds context')
        capacity=prompt_ids.shape[1]+max_new_tokens
        logits,cache=self.prefill(prompt_ids,max_tokens=capacity)
        if cache.max_tokens!=capacity:
            raise ValueError('prefill cache capacity differs from the requested generation budget')
        active=torch.ones(prompt_ids.shape[0],dtype=torch.bool,device=prompt_ids.device)
        responses=[[] for _ in range(len(active))];scores=[[] for _ in range(len(active))]
        for step in range(max_new_tokens):
            logp=logits.log_softmax(-1)
            if not torch.isfinite(logp).all():raise ValueError('nonfinite rollout distribution')
            token=torch.multinomial(logp.exp(),1,generator=generator)
            for index in range(len(active)):
                if active[index]:
                    value=int(token[index,0]);responses[index].append(value);scores[index].append(float(logp[index,value]))
                    if value==eos_token_id:active[index]=False
            if not active.any() or step+1==max_new_tokens:break
            logits=self.forward_chunk(token,cache)
        return [{'response_ids':tuple(ids),'behavior_logprobs':tuple(lp),
                 'terminated':bool(ids and ids[-1]==eos_token_id),'policy_version':self.version}
                for ids,lp in zip(responses,scores)]


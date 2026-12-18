"""Native YuFormer incremental decode, isolated from production pretraining.

Prefill chunks avoid a full S-by-S mask. Global layers retain full KV history;
SWA layers retain only their window. Production GPU performance is unqualified.
"""
from dataclasses import dataclass
import copy

import torch
from torch import nn
import torch.nn.functional as F


BF16_GPU_CACHED_VIEW_V1 = "BF16_GPU_CACHED_VIEW_V1"
MAX_BF16_GPU_CACHED_VIEW_BYTES = 4 << 30


def build_bf16_compute_view(master, *, max_parameter_bytes):
    """Shallow-copy module metadata and replace FP32 Parameters only.

    Child-module aliases and Parameter aliases are memoized. Buffers are shared
    read-only references, so FP32 RoPE tables stay FP32 and are not duplicated.
    The caller must keep the FP32 master alive and enforce its immutability.
    """
    if type(max_parameter_bytes) is not int or max_parameter_bytes < 1:
        raise ValueError("an explicit positive compute-view byte cap is required")
    unique = {}
    try:
        named = master.named_parameters(remove_duplicate=False)
    except TypeError:
        named = master.named_parameters()
    for _name, parameter in named:
        if parameter is None:
            continue
        if parameter.dtype != torch.float32:
            raise ValueError("BF16 compute view requires FP32 master parameters")
        unique[id(parameter)] = parameter
    required = sum(parameter.numel() * 2 for parameter in unique.values())
    if required < 1 or required > max_parameter_bytes:
        raise ValueError("BF16 compute-view parameter bytes exceed the explicit cap")

    module_memo = {}
    parameter_memo = {}

    def clone_module(source):
        identity = id(source)
        if identity in module_memo:
            return module_memo[identity]
        view = copy.copy(source)
        module_memo[identity] = view
        source_parameters = getattr(source, "_parameters", None) or {}
        view._parameters = {}
        for name, parameter in source_parameters.items():
            if parameter is None:
                view._parameters[name] = None
                continue
            cloned = parameter_memo.get(id(parameter))
            if cloned is None:
                # inference_mode(False) is required because this builder runs
                # inside TensorCachedSampler's inference-mode group call.
                with torch.inference_mode(False), torch.no_grad():
                    tensor = parameter.detach().to(dtype=torch.bfloat16)
                    cloned = nn.Parameter(tensor, requires_grad=False)
                parameter_memo[id(parameter)] = cloned
            view._parameters[name] = cloned
        # Buffers are deliberately shared; cached decode must never mutate them.
        view._buffers = dict(getattr(source, "_buffers", None) or {})
        source_children = getattr(source, "_modules", None) or {}
        view._modules = {}
        for name, child in source_children.items():
            view._modules[name] = None if child is None else clone_module(child)
        return view

    compute_view = clone_module(master)
    if any(parameter.requires_grad for parameter in compute_view.parameters()):
        raise RuntimeError("compute-view Parameters must be non-trainable")
    if sum(p.numel() * p.element_size() for p in compute_view.parameters()) != required:
        raise RuntimeError("compute-view alias census differs from its preflight")
    return compute_view, required


@dataclass
class CacheState:
    policy_version: int
    cursor: int
    batch_size: int
    max_tokens: int
    layers: list
    owner_token: object | None = None


class CachedYuFormerPolicy:
    def __init__(self,model,*,policy_version=0,compute_profile=None,
                 compute_view_max_bytes=None):
        self.model=model;self.config=model.config;self.version=policy_version
        marker=getattr(model,'_yuformer_sampler_compute_profile',None)
        selected=marker if compute_profile is None else compute_profile
        if marker is not None and marker != selected:
            raise ValueError('compute profile differs from the sampler model marker')
        if selected not in (None,BF16_GPU_CACHED_VIEW_V1):
            raise ValueError('unsupported cached compute profile')
        self.compute_profile=selected
        self._compute_profile_guard=selected
        self._model_profile_marker_guard=marker
        self._model_view_cap_marker_guard=getattr(
            model,'_yuformer_sampler_compute_view_max_bytes',None)
        self._compute_view_cap_guard=compute_view_max_bytes
        self._modules=tuple(model.modules())
        if any(module.training for module in self._modules):
            raise ValueError('cached policy requires eval mode')
        self.parameter_versions=tuple(p._version for p in model.parameters())
        self._cache_owner=object()
        if selected is None:
            if compute_view_max_bytes is not None:
                raise ValueError('compute-view cap supplied without an explicit profile')
            self.compute_model=model
            self.compute_view_parameter_bytes=0
        else:
            cap=compute_view_max_bytes
            if cap is None:
                cap=self._model_view_cap_marker_guard
            if type(cap) is not int or cap<1:
                raise ValueError('explicit bounded BF16 compute-view cap is required')
            if (self._model_view_cap_marker_guard is not None
                    and cap>self._model_view_cap_marker_guard):
                raise ValueError('compute-view cap exceeds the sampler model marker')
            self._compute_view_max_bytes=cap
            self._compute_view_cap_guard=cap
            self.compute_model,self.compute_view_parameter_bytes=build_bf16_compute_view(
                model,max_parameter_bytes=cap)
        self._master_parameter_signature=self._parameter_signature()
        self._master_buffer_signature=self._buffer_signature()
        self._master_mode_signature=self._mode_signature()
        self._compute_parameter_signature=self._module_parameter_signature(self.compute_model)
        self._compute_buffer_signature=self._module_buffer_signature(self.compute_model)
        self._assert_eval_mode()
        if self.config.attn_impl!='sdpa':raise ValueError('reference cached path qualifies SDPA model semantics only')

    def _parameter_signature(self):
        try: named=self.model.named_parameters(remove_duplicate=False)
        except TypeError: named=self.model.named_parameters()
        return tuple((name,id(p),p.data_ptr(),p._version,str(p.dtype),str(p.device),tuple(p.shape))
                     for name,p in named)

    def _buffer_signature(self):
        return self._module_buffer_signature(self.model)

    @staticmethod
    def _module_buffer_signature(module):
        try: named=module.named_buffers(remove_duplicate=False)
        except TypeError: named=module.named_buffers()
        return tuple((name,id(b),b.data_ptr(),b._version,str(b.dtype),str(b.device),tuple(b.shape))
                     for name,b in named)

    @staticmethod
    def _module_parameter_signature(module):
        try: named=module.named_parameters(remove_duplicate=False)
        except TypeError: named=module.named_parameters()
        return tuple((name,id(p),p.data_ptr(),p._version,str(p.dtype),str(p.device),tuple(p.shape))
                     for name,p in named)

    def _mode_signature(self):
        return tuple((name,module.training) for name,module in self.model.named_modules())

    def _assert_master_stable(self):
        if (self.compute_profile != self._compute_profile_guard
                or getattr(self.model,'_yuformer_sampler_compute_profile',None)
                   != self._model_profile_marker_guard
                or getattr(self.model,'_yuformer_sampler_compute_view_max_bytes',None)
                   != self._model_view_cap_marker_guard
                or getattr(self,'_compute_view_max_bytes',None)
                   != self._compute_view_cap_guard
                or self._parameter_signature()!=self._master_parameter_signature
                or self._buffer_signature()!=self._master_buffer_signature
                or self._module_parameter_signature(self.compute_model)
                   !=self._compute_parameter_signature
                or self._module_buffer_signature(self.compute_model)
                   !=self._compute_buffer_signature
                or self._mode_signature()!=self._master_mode_signature):
            raise ValueError('FP32 master parameters, buffers, mode, or compute profile changed')

    def _assert_eval_mode(self):
        if any(module.training for module in self._modules):
            raise ValueError('cached policy requires eval mode')
        if any(module.training for module in self.compute_model.modules()):
            raise ValueError('cached compute view requires eval mode')

    def new_cache(self,batch_size,*,max_tokens=None):
        capacity=self.config.max_seq_len if max_tokens is None else max_tokens
        if (type(batch_size) is not int or batch_size<1 or type(capacity) is not int
                or not 1<=capacity<=self.config.max_seq_len):
            raise ValueError('invalid cache batch/capacity')
        self._assert_master_stable()
        return CacheState(policy_version=self.version,cursor=0,batch_size=batch_size,
                          max_tokens=capacity,layers=[None]*len(self.compute_model.layers),
                          owner_token=self._cache_owner)

    @torch.inference_mode()
    def forward_chunk(self,input_ids,cache):
        self._assert_eval_mode()
        self._assert_master_stable()
        from yuformer_model.attention import apply_rope
        if (cache.policy_version!=self.version or cache.owner_token is not self._cache_owner):
            raise ValueError('cache belongs to another policy head or version')
        if input_ids.ndim!=2 or input_ids.shape[0]!=cache.batch_size or input_ids.shape[1]<1:
            raise ValueError('cache/input batch geometry mismatch')
        batch,length=input_ids.shape;start=cache.cursor;end=start+length
        capacity=cache.max_tokens
        if type(capacity) is not int or not 1<=capacity<=self.config.max_seq_len:
            raise ValueError('invalid cache capacity')
        if end>capacity:raise ValueError('incremental context budget exceeded')
        positions=torch.arange(start,end,device=input_ids.device)[None].expand(batch,-1)
        compute=self.compute_model
        hidden=compute.embed_tokens(input_ids)
        for index,layer in enumerate(compute.layers):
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
                q=apply_rope(q,compute.rope_cos,compute.rope_sin,positions)
                k=apply_rope(k,compute.rope_cos,compute.rope_sin,positions)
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
        hidden=compute.final_norm(hidden[:,-1:])
        weight=compute.embed_tokens.weight if self.config.tie_word_embeddings else compute.lm_head.weight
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


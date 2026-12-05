"""Tiny CPU integration of native core.* action scoring and online delivery.

Keep the established queue, cached decoder and durable runner unchanged. This
bridge is deliberately single-process CPU; GPU/FSDP/service admission is separate.
"""
from dataclasses import asdict
import hashlib
import os
from pathlib import Path

import torch
import torch.distributed as dist

from yuformer_rl.objectives import grouped_advantages
from yuformer_rl.online_training import AsyncReferenceGRPO, weight_digest
from .actor import RLTitanActor, shifted_actions, policy_loss_sum


ROOT = Path(__file__).resolve().parents[4]


class NativeOnlineCPUActor(RLTitanActor):
    """Read-only decoder aliases without registering duplicate parameters."""
    @property
    def config(self):
        return self.model_config

    @property
    def embed_tokens(self):
        return self.core.embed_tokens

    @property
    def final_norm(self):
        return self.core.final_norm

    @property
    def rope_cos(self):
        return self.core.rope_cos

    @property
    def rope_sin(self):
        return self.core.rope_sin


def response_actions(model, prompt_ids, responses):
    """Score real response tokens, including EOS=0, with native chunked head."""
    if (not prompt_ids or not responses or any(not r for r in responses)
            or any(type(t) is not int or not 0 <= t < model.config.vocab_size
                   for row in (prompt_ids, *responses) for t in row)):
        raise ValueError('nonempty valid prompt and response token IDs required')
    prefix, width = len(prompt_ids), max(map(len, responses))
    if prefix+width > model.config.max_seq_len:
        raise ValueError('native action context budget exceeded')
    device = next(model.parameters()).device
    tokens = torch.zeros((len(responses), prefix+width), dtype=torch.long, device=device)
    keep = torch.zeros_like(tokens, dtype=torch.bool)
    response = torch.zeros_like(keep)
    for i, row in enumerate(responses):
        end = prefix+len(row)
        tokens[i, :prefix] = torch.tensor(prompt_ids, device=device)
        tokens[i, prefix:end] = torch.tensor(row, device=device)
        keep[i, :end] = True
        response[i, prefix:end] = True
    values = shifted_actions(tokens, keep, response)
    logp = model(**values)
    interval = slice(prefix-1, prefix+width-1)
    return logp[:, interval], values['response_mask'][:, interval]


class NativeCPUOnlineGRPO(AsyncReferenceGRPO):
    """Native actor + existing strict-lag0 queue and CPU checkpoint protocol.

    No distributed collectives or GPU tensors are accepted here. The separate
    native DDP/DCP qualification does not establish distributed online recovery.
    """
    def __init__(self, model, optimizer, prompts, reward_function, **kwargs):
        if (os.environ.get('CUDA_VISIBLE_DEVICES') != ''
                or not isinstance(model, NativeOnlineCPUActor)
                or any(p.device.type != 'cpu' for p in model.parameters())
                or (dist.is_available() and dist.is_initialized())):
            raise ValueError('native online bridge requires isolated single-process CPU actor')
        c = model.config
        if (sum(p.numel() for p in model.parameters()) > 1000000 or c.hidden_size > 128
                or c.num_layers > 4 or c.max_seq_len > 128 or c.vocab_size > 1024
                or model.titan_config.sdpa_backend != 'auto'):
            raise ValueError('tiny CPU native online qualification budget exceeded')
        files = [Path(__file__), Path(__file__).with_name('actor.py'),
                 Path(model.titan_config.config_path).resolve(),
                 *sorted((ROOT/'pretrain/backends/torchtitan/yuformer_ext').rglob('*.py'))]
        self.native_source_pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        super().__init__(model, optimizer, prompts, reward_function, **kwargs)

    def runtime_configuration(self):
        return {**super().runtime_configuration(),
                'native_online_backend': 'TINY_SINGLE_PROCESS_CPU_NATIVE_ACTIONS_V1',
                'native_source_pins': dict(self.native_source_pins),
                'native_actor_configuration': asdict(self.model.titan_config),
                'native_reference_configuration': asdict(self.reference.titan_config),
                'native_worker_configurations': [asdict(w.model.titan_config) for w in self.workers],
                'probability_contract': 'FULL_SOFTMAX_TEMPERATURE_ONE_NO_TOP_K_OR_TOP_P'}

    def check_runtime(self, context):
        replicas = [self.model, self.reference, *(w.model for w in self.workers)]
        if (os.environ.get('CUDA_VISIBLE_DEVICES') != ''
                or any(p.device.type != 'cpu' for m in replicas for p in m.parameters())
                or (dist.is_available() and dist.is_initialized())):
            raise ValueError('native online CPU isolation changed '+context)
        super().check_runtime(context)
        if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != h
               for p, h in self.native_source_pins.items()):
            raise ValueError('native online backend/source/model configuration changed '+context)

    def update(self, groups):
        self._checkpoint_safe = False
        self.check_runtime('before native optimizer update')
        sha = weight_digest(self.model)
        identifiers = [r.rollout_id for g in groups for r in g]
        if (len(groups) != self.groups_per_update or len(set(identifiers)) != len(identifiers)
                or any(len(g) != self.queue.group_size or not g
                       or g[0].prompt_id not in self.by_id
                       or any(r.prompt_id != g[0].prompt_id or r.policy_version != self.version
                              or r.weight_sha256 != sha or len(r.response_ids) != len(r.behavior_logprobs)
                              for r in g) for g in groups)):
            raise ValueError('native optimizer requires complete unique current-policy groups')
        total = sum(len(r.response_ids) for g in groups for r in g)
        if not total:
            raise ValueError('no real native response actions; optimizer must not step')
        self.optimizer.zero_grad(set_to_none=True)
        delta = loss_value = reward_sum = 0.
        metrics = {'mean_importance_ratio': 0., 'kl_estimate': 0.}
        for group in groups:
            rewards = torch.tensor([r.reward for r in group])
            advantage, eligible = grouped_advantages(rewards, group_size=len(group))
            if not bool(eligible.all()):
                raise ValueError('zero-variance group entered native optimizer batch')
            prompt = self.by_id[group[0].prompt_id]['input_ids']
            responses = [r.response_ids for r in group]
            current, mask = response_actions(self.model, prompt, responses)
            old = torch.zeros_like(current)
            for i, row in enumerate(group):
                old[i, :len(row.behavior_logprobs)] = torch.tensor(row.behavior_logprobs)
            delta = max(delta, float((current.detach()[mask]-old[mask]).abs().max()))
            if delta > 2e-5:
                raise ValueError('fresh native actor/rollout logprob mismatch; refuse update')
            with torch.no_grad():
                reference, _ = response_actions(self.reference, prompt, responses)
            loss, part = policy_loss_sum(current, old, advantage, mask,
                reference_logp=reference, kl_beta=self.kl_beta, clip_low=.2, clip_high=.28)
            (loss/total).backward()
            fraction = int(mask.sum())/total
            loss_value += float(loss.detach())/total
            for name in metrics:
                metrics[name] += part[name]*fraction
            reward_sum += float(rewards.mean())
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.check_runtime('during native optimizer batch')
        self.optimizer.step()
        return {'status': 'OPTIMIZER_UPDATED', 'backend': 'NATIVE_CPU_ACTIONS',
                'reward': reward_sum/len(groups), 'loss': loss_value,
                'fresh_behavior_logprob_max_delta': delta, 'preclip_gradient_norm': float(norm),
                'response_tokens': total, 'prompt_ids': [g[0].prompt_id for g in groups],
                'groups': len(groups), **metrics}

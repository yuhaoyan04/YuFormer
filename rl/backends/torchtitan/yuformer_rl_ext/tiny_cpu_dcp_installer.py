"""Real native-DCP installer for bounded tiny CPU qualification only.

This deliberately does not qualify the service/RPC or large-model sharded
worker path. It reads a DCP generation into separate in-process worker model
objects and computes a local tiny-model digest before issuing structured ACKs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp

from yuformer_rl.durable_rollouts import canonical


class TinyCPUQualificationDCPInstaller:
    scope = 'TINY_CPU_QUALIFICATION_ONLY_NOT_1_52B_TRANSPORT'

    def __init__(self, *, journal, worker_models: dict, max_parameter_bytes: int = 64 << 20):
        if not isinstance(worker_models, dict) or not worker_models or len(worker_models) > 16:
            raise ValueError('tiny CPU DCP installer requires a bounded named worker-model mapping')
        if type(max_parameter_bytes) is not int or not 1 <= max_parameter_bytes <= 64 << 20:
            raise ValueError('tiny CPU model byte cap must be explicit and at most 64 MiB')
        self.journal = journal
        self.worker_models = dict(worker_models)
        self.max_parameter_bytes = max_parameter_bytes
        self._validate_models()

    def _validate_models(self):
        if set(self.worker_models) != set(self.journal.config['workers']):
            raise ValueError('CPU fixture worker models must match the journal roster exactly')
        for name, model in self.worker_models.items():
            if not isinstance(name, str) or not hasattr(model, 'state_dict'):
                raise TypeError('worker model entry is malformed')
            if any(p.device.type != 'cpu' for p in model.parameters()):
                raise ValueError('tiny CPU qualification installer refuses non-CPU worker parameters')
            size = sum(p.numel() * p.element_size() for p in model.parameters())
            if size > self.max_parameter_bytes:
                raise ValueError('model exceeds the explicit tiny CPU installer byte cap')

    @staticmethod
    def _local_digest(model) -> str:
        state = model.state_dict()
        h = hashlib.sha256()
        for name in sorted(state):
            value = state[name]
            if not isinstance(value, torch.Tensor) or value.device.type != 'cpu':
                raise ValueError('tiny CPU worker state contains non-CPU/non-tensor entry')
            tensor = value.detach().contiguous()
            h.update(canonical({'name': name, 'dtype': str(tensor.dtype), 'shape': list(tensor.shape)}))
            h.update(tensor.view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def __call__(self, *, transaction_id, generation_path, manifest,
            checkpoint_manifest_sha256):
        if not isinstance(manifest, dict) or manifest.get('manifest_sha256') != checkpoint_manifest_sha256:
            raise ValueError('installer requires the verified DCP manifest and its exact digest')
        path = Path(generation_path)
        if path.is_symlink() or not (path / '.metadata').is_file():
            raise ValueError('native DCP generation is not a regular completed checkpoint')
        acks = {}
        head = self.journal.sampler_policy_head()
        for worker, model in self.worker_models.items():
            # Actual PyTorch DCP reader mutates only the independent tiny worker
            # model's tensors. No actor state_dict is passed through JSON or copied
            # as a checkpoint transport payload.
            # The coordinator invokes this local in-process qualification
            # installer on rank zero only. The training WORLD must not be
            # entered here while its peer ranks wait for the manager's ACK
            # broadcast. This mode is limited to regular tiny CPU tensors;
            # distributed production shard loading needs its own worker group.
            dcp.load(model.state_dict(), checkpoint_id=str(path), no_dist=True)
            observed = self._local_digest(model)
            binding = self.journal.worker_binding(worker)
            acks[worker] = {
                'worker_id': worker,
                'worker_incarnation': binding['incarnation'],
                'sync_epoch': binding['sync_epoch'],
                'policy_head_sha256': head['policy_head_sha256'],
                'checkpoint_manifest_sha256': checkpoint_manifest_sha256,
                'observed_weight_sha256': observed,
                'sampler_contract_sha256': head['sampler_contract_sha256'],
            }
        return acks

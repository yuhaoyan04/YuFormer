from dataclasses import dataclass
import json
import pickle
import math
import random
import numpy as np

import torch
import torch.distributed as dist
from torchtitan.trainer import Trainer
from yuformer_ext.runtime import capture_rng, restore_rng


def _validate_rank_rng_state(state):
    """Validate using private engines; never mutate any global RNG here."""
    if type(state) is not dict or set(state) != {'python','numpy','torch_cpu','torch_cuda'}:
        raise ValueError('SFT rank RNG structure differs')
    py = state['python']
    if (type(py) is not tuple or len(py) != 3 or type(py[0]) is not int or py[0] != 3
            or type(py[1]) is not tuple or len(py[1]) != 625
            or any(type(value) is not int or not 0 <= value < 2**32 for value in py[1][:-1])
            or type(py[1][-1]) is not int or not 0 <= py[1][-1] <= 624
            or (py[2] is not None and (type(py[2]) not in (int,float) or not math.isfinite(py[2])))):
        raise ValueError('SFT Python RNG state is malformed')
    random.Random(0).setstate(py)
    value = state['numpy']
    if (type(value) is not tuple or len(value) != 5 or type(value[0]) is not str or value[0] != 'MT19937'
            or type(value[1]) is not np.ndarray or value[1].dtype != np.dtype('uint32')
            or value[1].shape != (624,) or not value[1].flags.c_contiguous
            or type(value[2]) is not int or not 0 <= value[2] <= 624
            or type(value[3]) is not int or value[3] not in (0,1)
            or type(value[4]) not in (int,float) or not math.isfinite(value[4])):
        raise ValueError('SFT NumPy RNG state is malformed')
    np.random.RandomState(0).set_state(value)
    cpu = state['torch_cpu']
    if (type(cpu) is not torch.Tensor or cpu.device.type != 'cpu' or cpu.dtype != torch.uint8
            or cpu.ndim != 1 or not cpu.is_contiguous() or cpu.numel() == 0):
        raise ValueError('SFT CPU RNG state is malformed')
    torch.Generator(device='cpu').set_state(cpu)
    cuda = state['torch_cuda']
    if not torch.cuda.is_available():
        if cuda is not None:raise ValueError('SFT CUDA RNG state cannot restore in a CPU-only process')
    else:
        if (type(cuda) is not torch.Tensor or cuda.device.type != 'cpu' or cuda.dtype != torch.uint8
                or cuda.ndim != 1 or not cuda.is_contiguous() or cuda.numel() == 0):
            raise ValueError('SFT CUDA RNG state is malformed')
        torch.Generator(device=torch.device('cuda',torch.cuda.current_device())).set_state(cuda)


class SFTTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        sft_identity: str = ''

    def train_step(self, data_iterator):
        local_error = None
        if (getattr(self, "_sft_terminal", False)
                or getattr(self, "_sft_checkpoint_poisoned", False)):
            local_error = RuntimeError("SFT Trainer is terminal after a failed update/restore")
        try:
            if local_error is not None:
                raise local_error
            # TT increments self.step before this method. The schedule epoch is
            # the prior completed update; this gate is O(number of groups), not
            # a per-parameter Adam-state scan.
            epoch = self.lr_schedulers.state_dict().get("last_epoch")
            if type(epoch) is not int or self.step != epoch + 1:
                raise RuntimeError("SFT Trainer and schedule are not aligned before the next update")
            self.optimizers.validate_sft_lrs(epoch, self.lr_schedulers)
        except Exception as exc:
            local_error = exc
        valid = torch.tensor(int(local_error is None), dtype=torch.int32, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
        if not bool(valid.item()):
            self._sft_terminal = True
            raise RuntimeError("SFT pre-update LR/clock gate rejected on at least one rank") from local_error
        try:
            self._sft_global_target_guard_checked = False
            return super().train_step(data_iterator)
        except BaseException:
            # Preserve the original exception (including DCP CheckpointException,
            # KeyboardInterrupt, and SystemExit) while preventing Trainer reuse.
            self._sft_terminal = True
            raise

    def forward_backward_step(self, *, input_dict, labels, global_valid_tokens):
        if getattr(self, "_sft_terminal", False) or getattr(self, "_sft_checkpoint_poisoned", False):
            raise RuntimeError("SFT Trainer is terminal after a failed update/restore")
        # TT has already SUM-reduced targets across ranks and accumulation.
        # Check once per optimizer update, before any forward/backward work.
        # Finite gradients alone do not prevent an empty AdamW decay/LR step.
        if not getattr(self, '_sft_global_target_guard_checked', False):
            if (global_valid_tokens.ndim != 0
                    or global_valid_tokens.dtype not in (torch.int32, torch.int64)
                    or int(global_valid_tokens.item()) <= 0):
                raise RuntimeError('SFT update requires positive global assistant targets')
            self._sft_global_target_guard_checked = True
        return super().forward_backward_step(
            input_dict=input_dict, labels=labels,
            global_valid_tokens=global_valid_tokens,
        )

    def state_dict(self):
        if getattr(self, "_sft_terminal", False) or getattr(self, "_sft_checkpoint_poisoned", False):
            raise RuntimeError("refusing to checkpoint a terminal SFT Trainer")
        rank_states=[None]*dist.get_world_size()
        dist.all_gather_object(rank_states,{'rng':capture_rng(),'assistant_targets':getattr(self,'_assistant_targets',0)})
        return {'step':self.step,'global_input_positions':self.ntokens_seen*dist.get_world_size(),
            'global_pack_cursor':self.dataloader.state_dict()['consumed_global_packs'],
            'identity':self.config.sft_identity,'rank_states':pickle.dumps(rank_states)}

    def load_state_dict(self,state):
        # Reject source/data/model/optimizer evolution before unpickling or
        # consuming any saved counters/RNG. This is a method-local guarantee;
        # native DCP may already have loaded model/Adam tensors elsewhere.
        if (type(state) is not dict or type(state.get('identity')) is not str
                or state['identity'] != self.config.sft_identity):
            raise ValueError('SFT model/data/source/optimizer identity differs')
        if set(state) != {'identity','step','global_input_positions','global_pack_cursor','rank_states'}:
            raise ValueError('SFT train-state fields differ')
        step, total, cursor = (state['step'],state['global_input_positions'],state['global_pack_cursor'])
        horizon = self.config.training.steps
        batch = self.config.training.global_batch_size
        if (type(horizon) is not int or horizon < 0 or type(batch) is not int or batch <= 0
                or type(step) is not int or not 0 <= step <= horizon
                or type(total) is not int or total < 0
                or type(cursor) is not int or cursor < 0 or cursor != step*batch):
            raise ValueError('SFT step/input/pack counters are malformed or inconsistent')
        world, rank = dist.get_world_size(),dist.get_rank()
        if (type(world) is not int or world <= 0 or type(rank) is not int or not 0 <= rank < world
                or total % world):
            raise ValueError('SFT topology/input-position counter is unaligned')
        if type(state['rank_states']) is not bytes:
            raise ValueError('SFT rank-state serialization must be exact bytes')
        ranks = pickle.loads(state['rank_states'])
        if type(ranks) is not list or len(ranks) != world:
            raise ValueError('SFT topology reshard not yet qualified')
        local_positions = total//world
        for entry in ranks:
            if (type(entry) is not dict or set(entry) != {'rng','assistant_targets'}
                    or type(entry['assistant_targets']) is not int
                    or not 0 <= entry['assistant_targets'] <= local_positions):
                raise ValueError('SFT rank assistant-target accounting is malformed')
            _validate_rank_rng_state(entry['rng'])
        # Every rank's structure, scalar values and RNG format passed before
        # mutating the local global RNG or any Trainer counters. Runtime RNG
        # restore failure still poisons/discards the Trainer via the manager.
        local = ranks[rank]
        restore_rng(local['rng'])
        self.step = step
        self.ntokens_seen = local_positions
        self._restored_cursor = cursor
        self._assistant_targets = local['assistant_targets']

    def batch_generator(self,dataloader):
        if getattr(self, "_sft_terminal", False) or getattr(self, "_sft_checkpoint_poisoned", False):
            raise RuntimeError("SFT Trainer is terminal after a failed update/restore")
        cursor=dataloader.state_dict()['consumed_global_packs']
        expected=self.step*self.config.training.global_batch_size
        if cursor!=expected or cursor!=getattr(self,'_restored_cursor',cursor):raise ValueError('SFT trainer/data cursor mismatch')
        if self.lr_schedulers.state_dict()['last_epoch']!=self.step:raise ValueError('SFT scheduler/trainer step mismatch')
        self._resumed_final=self.step==self.config.training.steps
        return super().batch_generator(dataloader)

    def post_dataloading_process(self,input_dict,labels):
        self._assistant_targets=getattr(self,'_assistant_targets',0)+int((labels!=-100).sum())
        return super().post_dataloading_process(input_dict,labels)

    def train(self):
        super().train()
        cursor=self.dataloader.state_dict()['consumed_global_packs']
        if self.step!=self.config.training.steps or cursor!=self.step*self.config.training.global_batch_size:
            raise RuntimeError('SFT ended before its complete offline pack budget')
        # TT's last-step save is synchronous, but this all-rank finalizer makes
        # the orderly lifecycle contract explicit if a future TT path leaves an
        # async completion outstanding. Never run it from exception cleanup or close.
        self.checkpointer.finalize_async()
        if getattr(self,'_resumed_final',False) and self.config.validator.enable:self.validator.validate(self.model_parts,self.step)
        local=[None]*dist.get_world_size();dist.all_gather_object(local,getattr(self,'_assistant_targets',0))
        if dist.get_rank()==0:
            from pathlib import Path
            import os
            path=Path(self.config.dump_folder)/'sft_training_accounting.json';temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps({'status':'PASS_ACCOUNTING_NOT_CAPABILITY','identity':self.config.sft_identity,
                'step':self.step,'global_pack_cursor':cursor,'global_assistant_targets':sum(local)},sort_keys=True)+'\n');os.replace(temp,path)

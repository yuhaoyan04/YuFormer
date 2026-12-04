from dataclasses import dataclass
import json
import pickle

import torch.distributed as dist
from torchtitan.trainer import Trainer
from yuformer_ext.runtime import capture_rng, restore_rng


class SFTTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        sft_identity: str = ''

    def state_dict(self):
        rank_states=[None]*dist.get_world_size()
        dist.all_gather_object(rank_states,{'rng':capture_rng(),'assistant_targets':getattr(self,'_assistant_targets',0)})
        return {'step':self.step,'global_input_positions':self.ntokens_seen*dist.get_world_size(),
            'global_pack_cursor':self.dataloader.state_dict()['consumed_global_packs'],
            'identity':self.config.sft_identity,'rank_states':pickle.dumps(rank_states)}

    def load_state_dict(self,state):
        if state['identity']!=self.config.sft_identity:raise ValueError('SFT model/data/source/optimizer identity differs')
        ranks=pickle.loads(state['rank_states'])
        if len(ranks)!=dist.get_world_size():raise ValueError('SFT topology reshard not yet qualified')
        self.step=int(state['step']);total=int(state['global_input_positions'])
        if total%dist.get_world_size():raise ValueError('unaligned input-position counter')
        self.ntokens_seen=total//dist.get_world_size();self._restored_cursor=state['global_pack_cursor']
        local=ranks[dist.get_rank()];self._assistant_targets=local['assistant_targets'];restore_rng(local['rng'])

    def batch_generator(self,dataloader):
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
        if getattr(self,'_resumed_final',False) and self.config.validator.enable:self.validator.validate(self.model_parts,self.step)
        local=[None]*dist.get_world_size();dist.all_gather_object(local,getattr(self,'_assistant_targets',0))
        if dist.get_rank()==0:
            from pathlib import Path
            import os
            path=Path(self.config.dump_folder)/'sft_training_accounting.json';temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps({'status':'PASS_ACCOUNTING_NOT_CAPABILITY','identity':self.config.sft_identity,
                'step':self.step,'global_pack_cursor':cursor,'global_assistant_targets':sum(local)},sort_keys=True)+'\n');os.replace(temp,path)

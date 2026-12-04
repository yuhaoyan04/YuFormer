from dataclasses import dataclass, field
import math

import torch
import torch.distributed as dist
from torchtitan.components.validate import Validator
from yuformer_ext.metrics import isolated_validation_metrics
from yuformer_sft.offline_dataset import PackedDataset, PackedCursor


class SFTValidator(Validator):
    @dataclass(kw_only=True, slots=True)
    class Config(Validator.Config):
        manifests: list[str] = field(default_factory=list)
        cohort_names: list[str] = field(default_factory=list)
        final_step: int = 0

    def should_validate(self,step):return step==1 or step%self.config.freq==0 or step==self.config.final_step

    @isolated_validation_metrics
    @torch.no_grad()
    def validate(self,model_parts,step):
        if len(model_parts)!=1 or self.parallel_dims.pp_enabled or self.parallel_dims.cp_enabled:raise ValueError('SFT validator qualifies DP/FSDP only')
        if len(self.config.manifests)!=len(self.config.cohort_names) or not self.config.manifests:raise ValueError('missing validation cohort roster')
        model=model_parts[0];was_training=model.training;model.eval();extra={};total_loss=0.;total_count=0
        try:
            device=next(model.parameters()).device
            for name,manifest in zip(self.config.cohort_names,self.config.manifests,strict=True):
                dataset=PackedDataset(manifest)
                if dataset.manifest['split']=='train':raise ValueError('training split cannot be used as heldout SFT validation')
                loader=PackedCursor(dataset,rank=self.dp_rank,world_size=self.dp_world_size,local_batch_size=self.local_batch_size)
                loss_sum=torch.zeros((),dtype=torch.float64,device=device);count=torch.zeros((),dtype=torch.int64,device=device)
                for values,labels in loader:
                    values={k:v.to(device) for k,v in values.items()};labels=labels.to(device)
                    with self.validation_context():
                        predictions=model(values.pop('input'),**values);loss,_=self.loss_fn(predictions,labels)
                    loss_sum+=loss.detach().double();count+=(labels!=-100).sum()
                if dist.is_initialized():dist.all_reduce(loss_sum);dist.all_reduce(count)
                if int(count)<=0 or not bool(torch.isfinite(loss_sum)):raise RuntimeError('empty/nonfinite SFT validation cohort')
                nll=float(loss_sum/count);extra[f'validation_metrics/cohort/{name}/loss']=nll
                extra[f'validation_metrics/cohort/{name}/perplexity']=math.exp(nll)
                extra[f'validation_metrics/cohort/{name}/assistant_targets']=int(count)
                total_loss+=float(loss_sum);total_count+=int(count)
            self.metrics_processor.log_validation(loss=total_loss/total_count,step=step,extra_metrics=extra)
        finally:model.train(was_training)

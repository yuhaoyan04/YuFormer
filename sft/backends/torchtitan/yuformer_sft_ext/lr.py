"""LR values used by actual finite SFT updates, with explicit resume identity."""
from dataclasses import dataclass
from functools import partial
import math

from torchtitan.components.optimizer import LRSchedulersContainer


SCHEDULE = 'sft-actual-update-warmup-cosine-v1'


def schedule_contract(total_steps, warmup_steps, min_lr_factor):
    if (type(total_steps) is not int or total_steps < 1 or type(warmup_steps) is not int
            or not 0 <= warmup_steps < total_steps):
        raise ValueError('invalid actual-update SFT LR horizon/warmup')
    if (isinstance(min_lr_factor, bool) or not isinstance(min_lr_factor, (int, float))
            or not math.isfinite(min_lr_factor) or not 0 <= min_lr_factor <= 1):
        raise ValueError('SFT minimum LR factor must be finite and within [0,1]')
    if total_steps == 1 and min_lr_factor != 1:
        raise ValueError('one SFT update cannot express distinct peak and final LR; use a constant or more updates')
    return {'schedule': SCHEDULE, 'total_steps': total_steps, 'warmup_steps': warmup_steps,
            'min_lr_factor': float(min_lr_factor)}


def actual_update_factor(index, *, contract):
    if type(index) is not int or index < 0:
        raise ValueError('SFT scheduler counter must be a nonnegative integer')
    total, warmup, minimum = (contract[k] for k in ('total_steps', 'warmup_steps', 'min_lr_factor'))
    if index >= total:
        return minimum
    if warmup and index < warmup:
        return (index + 1) / warmup
    if total == 1:
        return 1.0
    progress = ((index + 1 - warmup) / (total - warmup) if warmup
                else index / (total - 1))
    return minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * progress))


class SFTLRSchedulersContainer(LRSchedulersContainer):
    @dataclass(kw_only=True, slots=True)
    class Config(LRSchedulersContainer.Config):
        decay_type: str = 'cosine'

        def build(self, *, optimizers, training_steps):
            total = training_steps if self.total_steps is None else self.total_steps
            if type(training_steps) is not int or total != training_steps:
                raise ValueError('SFT LR horizon must equal the finite complete-pack update budget')
            if self.decay_type != 'cosine' or self.decay_ratio is not None:
                raise ValueError('SFT actual-update policy is warmup then cosine without an implicit stable/virtual step')
            contract = schedule_contract(total, self.warmup_steps, self.min_lr_factor)
            return SFTLRSchedulersContainer(optimizers, contract)

    def __init__(self, optimizers, contract):
        self._sft_lr_contract = dict(contract)
        super().__init__(optimizers, partial(actual_update_factor, contract=self._sft_lr_contract))

    def state_dict(self):
        return {**super().state_dict(), 'sft_lr_schedule': dict(self._sft_lr_contract)}

    def load_state_dict(self, state_dict):
        if set(state_dict) != {'last_epoch', 'sft_lr_schedule'}:
            raise ValueError('SFT LR checkpoint lacks the explicit actual-update schedule identity')
        actual = state_dict['sft_lr_schedule']
        expected = self._sft_lr_contract
        if (not isinstance(actual, dict) or set(actual) != set(expected)
                or any(type(actual[k]) is not type(v) or actual[k] != v for k, v in expected.items())):
            raise ValueError('SFT LR checkpoint schedule/horizon/warmup/final factor differs')
        index = state_dict['last_epoch']
        if type(index) is not int or not 0 <= index <= expected['total_steps']:
            raise ValueError('invalid restored SFT LR update counter')
        super().load_state_dict({'last_epoch': index})
        for scheduler in self.schedulers:
            for group, lr in zip(scheduler.optimizer.param_groups, scheduler.get_last_lr(), strict=True):
                group['lr'] = lr

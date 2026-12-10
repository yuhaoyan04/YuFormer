"""SFT checkpoint clock fence around the pinned YuFormer DCP manager."""
from dataclasses import dataclass

import torch.distributed as dist
from torch.distributed.checkpoint.api import CheckpointException

from torchtitan.components.checkpointer.dcp import LR_SCHEDULER, OPTIMIZER
from yuformer_ext.checkpoint import YuFormerCheckpointManager


class SFTCheckpointManager(YuFormerCheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(YuFormerCheckpointManager.Config):
        pass

    def __init__(self, config, *, states, **kwargs):
        super().__init__(config=config, states=states, **kwargs)
        self._sft_poisoned = False
        trainer = self.states.get("train_state")
        if trainer is not None and not hasattr(trainer, "_sft_checkpoint_poisoned"):
            trainer._sft_checkpoint_poisoned = False

    def _validate_sft_clock(self, *, checkpoint_step: int | None = None) -> None:
        trainer = self.states.get("train_state")
        optimizers = self.states.get(OPTIMIZER)
        schedulers = self.states.get(LR_SCHEDULER)
        if trainer is None or optimizers is None or schedulers is None:
            raise RuntimeError("SFT checkpoint manager is missing a live trainer/optimizer/scheduler")
        step = trainer.step
        if type(step) is not int or step < 0 or (checkpoint_step is not None and step != checkpoint_step):
            raise ValueError("SFT checkpoint step differs from the live Trainer step")
        optimizers.validate_sft_clock(step, schedulers)

    def _poison(self) -> None:
        self._sft_poisoned = True
        trainer = self.states.get("train_state")
        if trainer is not None:
            trainer._sft_checkpoint_poisoned = True
            trainer._sft_terminal = True

    def _collective_check(self, phase: str, *, checkpoint_step: int | None = None) -> None:
        local_error = None
        try:
            self._validate_sft_clock(checkpoint_step=checkpoint_step)
        except Exception as exc:
            local_error = type(exc).__name__
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        errors = [None] * world
        if world == 1:
            errors[0] = local_error
        else:
            dist.all_gather_object(errors, local_error)
        if any(error is not None for error in errors):
            self._poison()
            raise RuntimeError(f"SFT {phase} clock validation failed on at least one rank")

    def _save(self, curr_step: int, last_step: bool = False) -> bool:
        trainer = self.states.get("train_state")
        if (self._sft_poisoned or getattr(trainer, "_sft_terminal", False)
                or getattr(trainer, "_sft_checkpoint_poisoned", False)):
            raise RuntimeError("SFT checkpoint manager is poisoned; discard this Trainer")
        should_save = self._should_save(curr_step, last_step)
        if not should_save:
            return super()._save(curr_step, last_step=last_step)
        # This method is called by TT each step. Do the full clock scan only on
        # an actual checkpoint boundary, not on every non-saving optimizer update.
        self._collective_check("save", checkpoint_step=curr_step)
        local_error = None
        result = False
        local_exception = None
        try:
            result = super()._save(curr_step, last_step=last_step)
        except (KeyboardInterrupt, SystemExit):
            # These are supervisor/control-flow signals. Poison locally and
            # preserve the signal; do not wait in another collective.
            self._poison()
            raise
        except BaseException as exc:
            local_exception = exc
            local_error = type(exc).__name__
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        outcomes = [None] * world
        local_outcome = (local_error, result)
        if world == 1:
            outcomes[0] = local_outcome
        else:
            dist.all_gather_object(outcomes, local_outcome)
        if any(item[0] is not None for item in outcomes) or any(item[1] != outcomes[0][1] for item in outcomes):
            self._poison()
            if isinstance(local_exception, CheckpointException):
                raise local_exception
            raise RuntimeError("SFT DCP save failed or differed across ranks")
        return result

    def _load(self, step: int = -1) -> bool:
        trainer = self.states.get("train_state")
        if (self._sft_poisoned or getattr(trainer, "_sft_terminal", False)
                or getattr(trainer, "_sft_checkpoint_poisoned", False)):
            raise RuntimeError("SFT checkpoint manager/Trainer is terminal; construct a fresh Trainer")
        local_error = None
        loaded = False
        local_exception = None
        try:
            schedulers = self.states.get(LR_SCHEDULER)
            defer_target = schedulers if hasattr(schedulers, "_sft_defer_optimizer_lr_restore") else None
            if defer_target is not None:
                defer_target._sft_defer_optimizer_lr_restore = True
            try:
                loaded = super()._load(step)
            finally:
                if defer_target is not None:
                    defer_target._sft_defer_optimizer_lr_restore = False
            if loaded:
                self._validate_sft_clock()
        except (KeyboardInterrupt, SystemExit):
            # A control signal is handled by the supervisor, not converted into
            # a DCP error fence that could delay shutdown.
            self._poison()
            raise
        except BaseException as exc:
            local_exception = exc
            local_error = type(exc).__name__
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        outcomes = [None] * world
        local_outcome = (local_error, loaded)
        if world == 1:
            outcomes[0] = local_outcome
        else:
            dist.all_gather_object(outcomes, local_outcome)
        if any(item[0] is not None for item in outcomes) or any(item[1] != outcomes[0][1] for item in outcomes):
            self._poison()
            if isinstance(local_exception, CheckpointException):
                raise local_exception
            raise RuntimeError("SFT DCP restore failed or differed across ranks")
        return loaded

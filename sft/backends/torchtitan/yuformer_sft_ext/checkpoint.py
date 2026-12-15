"""SFT checkpoint clock fence around the pinned YuFormer DCP manager."""
from dataclasses import dataclass

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.api import CheckpointException

from torchtitan.components.checkpointer.dcp import AsyncMode, LR_SCHEDULER, OPTIMIZER
from torchtitan.tools.utils import GarbageCollection
from yuformer_ext.checkpoint import DurableFileSystemWriter, YuFormerCheckpointManager


class SFTCheckpointManager(YuFormerCheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(YuFormerCheckpointManager.Config):
        require_initial_model_load: bool = False
        require_full_state_resume: bool = False

    def dcp_save(self, state_dict, checkpoint_id, async_mode,
                 enable_garbage_collection=False, to_hf=False):
        if to_hf or async_mode != AsyncMode.DISABLED:
            return super().dcp_save(
                state_dict, checkpoint_id, async_mode,
                enable_garbage_collection=enable_garbage_collection, to_hf=to_hf,
            )
        # The serial DCP writer retains staged CPU tensors until each output
        # file closes. One item per file avoids retaining an entire rank's
        # model/Adam state in host memory while preserving standard DCP metadata.
        writer = DurableFileSystemWriter(checkpoint_id, single_file_per_rank=False)
        result = dcp.save(state_dict, checkpoint_id=checkpoint_id, storage_writer=writer)
        if enable_garbage_collection:
            GarbageCollection.collect("GC collection invoked by checkpointer.")
        return result

    def __init__(self, config, *, states, **kwargs):
        require_initial = getattr(config, "require_initial_model_load", False)
        require_resume = getattr(config, "require_full_state_resume", False)
        if type(require_initial) is not bool or type(require_resume) is not bool:
            raise TypeError("SFT load requirement flags must be explicit bools")
        initial_path = getattr(config, "initial_load_path", None)
        initial_model_only = getattr(config, "initial_load_model_only", False)
        if require_resume and (initial_path is not None or initial_model_only is not False):
            raise ValueError("full-state resume cannot use an initial-model fallback")
        super().__init__(config=config, states=states, **kwargs)
        self._sft_requires_initial_model_load = (
            require_initial or require_resume or initial_path is not None
        )
        self._sft_requires_full_state_resume = require_resume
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

    def _all_gather(self, value):
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        gathered = [None] * world
        if world == 1:
            gathered[0] = value
        else:
            try:
                dist.all_gather_object(gathered, value)
            except BaseException:
                self._poison()
                raise
        return gathered

    def _collective_check(self, phase: str, *, checkpoint_step: int | None = None) -> None:
        local_error = None
        try:
            self._validate_sft_clock(checkpoint_step=checkpoint_step)
        except Exception as exc:
            local_error = type(exc).__name__
        errors = self._all_gather(local_error)
        if any(error is not None for error in errors):
            self._poison()
            raise RuntimeError(f"SFT {phase} clock validation failed on at least one rank")

    def _collective_future_state(self, phase: str, attr: str) -> bool:
        local = (
            not self._sft_poisoned
            and not getattr(self.states.get("train_state"), "_sft_terminal", False)
            and not getattr(self.states.get("train_state"), "_sft_checkpoint_poisoned", False),
            getattr(getattr(self, "async_mode", None), "value", getattr(self, "async_mode", None)),
            getattr(self, attr, None) is not None,
        )
        states = self._all_gather(local)
        if any(not isinstance(item, tuple) or len(item) != 3 for item in states):
            self._poison()
            raise RuntimeError(f"SFT {phase} future state was malformed across ranks")
        if (not all(item[0] for item in states)
                or any(item[1:] != states[0][1:] for item in states)):
            self._poison()
            raise RuntimeError(f"SFT {phase} future/configuration differs across ranks or Trainer is terminal")
        return bool(states[0][2])

    def _collective_wait(self, phase: str, wait) -> None:
        local_exception = None
        try:
            wait()
        except (KeyboardInterrupt, SystemExit):
            # Control signals are not an in-process distributed failure protocol.
            # Preserve them; the supervisor must terminate/reap the rank group.
            self._poison()
            raise
        except BaseException as exc:
            local_exception = exc
        errors = self._all_gather(
            type(local_exception).__name__ if local_exception is not None else None
        )
        if any(error is not None for error in errors):
            self._poison()
            raise RuntimeError(f"SFT async {phase} failed on at least one rank; discard this Trainer") from local_exception

    def _maybe_wait_for_staging(self) -> None:
        # TorchTitan calls this from every rank immediately before optimizer.step.
        # Agree future presence/configuration before any rank waits or steps.
        self._collective_future_state("pre-optimizer staging", "staging_future")
        self._collective_wait("staging", super()._maybe_wait_for_staging)

    def _wait_for_saving(self) -> None:
        # Called by DCP's next-save path after _save has agreed save_future presence.
        self._collective_wait("upload", super()._wait_for_saving)

    def maybe_wait_for_saving(self) -> None:
        # DCP calls this from _save; explicit callers must also enter on every rank.
        # Base's conditional future check would otherwise let ranks diverge before
        # the shared wait protocol.
        if not getattr(self, "enable", False):
            return
        has_future = self._collective_future_state("upload wait", "save_future")
        if has_future:
            self._wait_for_saving()

    def finalize_async(self) -> None:
        """Collectively await stage/upload completion on an orderly success path.

        Do not call from close(), __del__(), or an exception/failure handler.
        Those paths are not safe distributed rendezvous points.
        """
        if not getattr(self, "enable", False):
            return
        self._maybe_wait_for_staging()
        self.maybe_wait_for_saving()

    def _collective_save_preflight(self, curr_step: int, last_step: bool) -> bool:
        trainer = self.states.get("train_state")
        healthy = not (
            self._sft_poisoned
            or getattr(trainer, "_sft_terminal", False)
            or getattr(trainer, "_sft_checkpoint_poisoned", False)
        )
        should_save = bool(self._should_save(curr_step, last_step))
        mode = getattr(getattr(self, "async_mode", None), "value", getattr(self, "async_mode", None))
        local = (healthy, should_save, mode, getattr(self, "save_future", None) is not None)
        rows = self._all_gather(local)
        if any(not isinstance(item, tuple) or len(item) != 4 for item in rows):
            self._poison()
            raise RuntimeError("SFT save preflight payload is malformed across ranks")
        if not all(item[0] for item in rows):
            self._poison()
            raise RuntimeError("SFT save refused because a rank is terminal or checkpoint-poisoned")
        if any(item[1] != rows[0][1] for item in rows):
            self._poison()
            raise RuntimeError("SFT save decision differs across ranks")
        if rows[0][1] and any(item[2:] != rows[0][2:] for item in rows):
            self._poison()
            raise RuntimeError("SFT upload future/configuration differs across ranks before save")
        return bool(rows[0][1])

    def _save(self, curr_step: int, last_step: bool = False) -> bool:
        should_save = self._collective_save_preflight(curr_step, last_step)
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
            raise RuntimeError("SFT DCP save failed or differed across ranks") from local_exception
        return result

    def _load(self, step: int = -1) -> bool:
        trainer = self.states.get("train_state")
        terminal = bool(self._sft_poisoned or getattr(trainer, "_sft_terminal", False)
                        or getattr(trainer, "_sft_checkpoint_poisoned", False))
        policy = (terminal, self._sft_requires_initial_model_load,
                  self._sft_requires_full_state_resume, self.initial_load_path,
                  self.initial_load_model_only, step)
        policies = self._all_gather(policy)
        if any(row[0] for row in policies):
            self._poison()
            raise RuntimeError("SFT checkpoint manager/Trainer is terminal; construct a fresh Trainer")
        if any(row[1:] != policies[0][1:] for row in policies):
            self._poison()
            raise RuntimeError("SFT checkpoint load policy differs across ranks before DCP")
        local_error = None
        loaded = False
        local_exception = None
        if self._sft_requires_full_state_resume:
            # Resolve the native local checkpoint on every rank before DCP is
            # entered. Step zero is model-only in TorchTitan's DCP loader.
            selected_step = -1
            resume_checkpoint_step = None
            try:
                if self.initial_load_path is not None or self.initial_load_model_only is not False:
                    raise ValueError("full-state resume fallback flags are invalid")
                selected_step = self._find_load_step() if step == -1 else step
                if type(selected_step) is not int or selected_step <= 0:
                    raise FileNotFoundError("full-state resume requires an existing checkpoint step > 0")
                resume_checkpoint_step = selected_step
            except (KeyboardInterrupt, SystemExit):
                self._poison()
                raise
            except BaseException as exc:
                local_exception = exc
                local_error = type(exc).__name__
            preflight = (local_error, selected_step, self.folder, self.initial_load_path,
                         self.initial_load_model_only, self._sft_requires_full_state_resume)
            rows = self._all_gather(preflight)
            if (any(row[0] is not None for row in rows)
                    or any(row[1:] != rows[0][1:] for row in rows)):
                self._poison()
                raise RuntimeError("SFT full-state resume preflight failed or differed across ranks") from local_exception
            step = selected_step
            local_error = None
            local_exception = None
        else:
            resume_checkpoint_step = None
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
            if type(loaded) is not bool:
                raise TypeError("base checkpoint manager returned a non-bool load result")
            if not loaded and (self._sft_requires_initial_model_load or step >= 0):
                raise FileNotFoundError("required SFT checkpoint was not loaded")
            if loaded:
                self._validate_sft_clock(checkpoint_step=resume_checkpoint_step)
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
            raise RuntimeError("SFT DCP restore failed or differed across ranks") from local_exception
        return loaded

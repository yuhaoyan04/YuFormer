"""Narrow TorchTitan train-loop seam for fixed-window native RL updates.

This module supplies an actual Trainer subclass and typed window contract. It
intentionally leaves rollout generation, durable policy-version commits, and
online ACK/replay to their own coordinator.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
import hashlib
import math
import re
import time
from typing import Protocol, runtime_checkable

import torch
import torch.distributed as dist
from torchtitan.components.dataloader import BaseDataLoader, DataloaderExhaustedError
from torchtitan.trainer import Trainer

from yuformer_rl_ext.native_distributed_update import ActionMicrobatch
from yuformer_rl_ext.native_runtime import (
    ActionObjectiveConfig,
    NativeActionUpdateRuntime,
    _scheduler_epoch,
    _validate_adamw_clock,
    _validate_scheduler_group_lrs,
)
from yuformer_rl_ext.rl_config_seal import verify_builder_entry_seal

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ACTION_COUNTER_SCHEMA = "rl-action-count-global-total-v1"


@dataclass(frozen=True, slots=True)
class ActionUpdateWindow:
    """One complete per-rank optimizer window from a resumable source.

    ``update_index`` is a zero-based global update ordinal and must match on all
    data-parallel ranks. Rank-local source cursors belong to the dataloader's
    own state_dict/load_state_dict contract and are saved by TorchTitan's
    checkpointer. The source identity is an upstream digest, not a quality or
    policy-truth claim.
    """

    source_identity: str
    update_index: int
    microbatches: tuple[ActionMicrobatch, ...]
    dispatch_window_id: str
    dispatch_manifest_sha256: str


@dataclass(frozen=True, slots=True)
class _FetchedActionWindow:
    value: object
    source_wait_seconds: float


@runtime_checkable
class ActionWindowDataLoader(Protocol):
    """Required stateful source with a durable pre-step reservation seam."""

    def __iter__(self) -> Iterator[ActionUpdateWindow]: ...

    def state_dict(self) -> Mapping: ...

    def load_state_dict(self, state_dict: Mapping) -> None: ...

    def prepare_window_before_step(self, update_index: int) -> ActionUpdateWindow | None: ...

    def abort_prepared_window(self, dispatch_window_id: str, *, reason: str) -> None: ...

    def mark_window_step_started(self, dispatch_window_id: str, *, update_index: int) -> None: ...

    def mark_window_step_executed(self, dispatch_window_id: str, *, update_index: int) -> None: ...


class RLWindowContractError(RuntimeError):
    """A rank-agreed action-window/source contract refusal."""


class RLGlobalZeroWindowError(RuntimeError):
    """Terminal refusal after TT has tentatively incremented its in-memory step."""


def _validate_no_rl_config_overrides(config) -> None:
    # Config dataclasses are mutable; recheck immediately before TorchTitan
    # applies imports, so appending an override after builder validation fails.
    if config.override.imports:
        raise ValueError("RLActionTrainer does not admit post-builder TorchTitan overrides")


class RLActionTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        rl_identity: str = ""
        window_source_identity: str = ""
        run_origin_identity_sha256: str
        # Empty is allowed for config-only and method-shell fixtures. The real
        # Trainer constructor rejects it; only the full recipe builder issues
        # a seal over the complete assembled Config.
        entry_config_seal_sha256: str = ""
        action_objective: ActionObjectiveConfig = field(default_factory=ActionObjectiveConfig)

        def __post_init__(self):
            # Explicit base call avoids zero-argument-super issues when
            # dataclass(slots=True) replaces the nested Config class object.
            Trainer.Config.__post_init__(self)
            if not _SHA256.fullmatch(self.rl_identity):
                raise ValueError("RL config requires a lowercase 64-hex source-bound rl_identity")
            if not _SHA256.fullmatch(self.window_source_identity):
                raise ValueError("RL config requires a lowercase 64-hex action-window source identity")
            if not _SHA256.fullmatch(self.run_origin_identity_sha256):
                raise ValueError("RL config requires a lowercase 64-hex stable run-origin identity")
            if (self.entry_config_seal_sha256
                    and not _SHA256.fullmatch(self.entry_config_seal_sha256)):
                raise ValueError("entry_config_seal_sha256 must be empty or a lowercase 64-hex seal")
            _validate_no_rl_config_overrides(self)
            if not isinstance(self.action_objective, ActionObjectiveConfig):
                raise TypeError("RL action_objective must be ActionObjectiveConfig")
            dims = self.parallelism
            if any(getattr(dims, name, 1) != 1 for name in (
                "tensor_parallel_degree", "context_parallel_degree",
                "pipeline_parallel_degree", "expert_parallel_degree",
            )):
                raise ValueError("RL action update currently supports DP/FSDP2 only")

    def __init__(self, config: Config):
        # Check before the TorchTitan constructor can initialize distributed
        # components, create the model, or open checkpoint/dataloader state.
        # This catches any mutable-field drift after the trusted recipe builder
        # returned, including nested optimizer/model/tokenizer configs.
        if (not isinstance(config, self.Config)
                or not verify_builder_entry_seal(config)):
            raise ValueError("RLActionTrainer requires an intact builder-issued full-config seal")
        _validate_no_rl_config_overrides(config)
        self._rl_terminal = False
        self._rl_action_tokens_seen_global = 0
        self._rl_prefetched_fetched = None
        super().__init__(config)
        if (not isinstance(self.dataloader, BaseDataLoader)
                or not isinstance(self.dataloader, ActionWindowDataLoader)
                or not callable(getattr(self.dataloader, 'prepare_window_before_step', None))
                or not callable(getattr(self.dataloader, 'abort_prepared_window', None))
                or not callable(getattr(self.dataloader, 'mark_window_step_started', None))
                or not callable(getattr(self.dataloader, 'mark_window_step_executed', None))):
            raise TypeError("RLActionTrainer requires a stateful ActionWindowDataLoader")
        # The factory owns optimizer/scheduler/reduction derivation. Avoid
        # constructing this binding in __init__, before all ranks finish setup.

    def should_continue_training(self) -> bool:
        """Prepare and collectively admit a positive window before TT step++.

        TorchTitan calls this in the while condition before incrementing
        ``self.step``. A failed/empty window therefore cannot advance the
        outer step, optimizer, or scheduler.
        """
        if self.step >= self.config.training.steps:
            return False
        if self._rl_terminal:
            raise RLWindowContractError('RL trainer is terminal; restore the last complete checkpoint')
        bind_error = None
        try:
            bind = getattr(self.dataloader, 'bind_after_restore', None)
            if callable(bind) and getattr(self.dataloader, 'journal', None) is None:
                bind(self)
        except Exception as exc:
            bind_error = exc
        bind_vote = torch.tensor(int(bind_error is None), dtype=torch.int32, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(bind_vote, op=dist.ReduceOp.MIN)
        if not bool(bind_vote.item()):
            self._rl_terminal = True
            raise RLWindowContractError('post-restore journal binding failed on a rank') from bind_error
        local_error = None
        exhausted = False
        fetched = None
        started = time.perf_counter()
        try:
            window = self.dataloader.prepare_window_before_step(self.step)
            if window is None:
                exhausted = True
            else:
                fetched = _FetchedActionWindow(
                    value=window, source_wait_seconds=time.perf_counter()-started
                )
        except DataloaderExhaustedError:
            exhausted = True
        except Exception as exc:
            local_error = exc
        votes = torch.tensor(
            [int(fetched is not None), int(exhausted), int(local_error is not None)],
            dtype=torch.int32, device=self.device,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(votes, op=dist.ReduceOp.SUM)
            world = dist.get_world_size()
        else:
            world = 1
        ready, exhausted_count, error_count = (int(value) for value in votes.tolist())
        if ready == 0 and exhausted_count == world and error_count == 0:
            return False
        if ready != world or exhausted_count or error_count:
            self._rl_terminal = True
            if fetched is not None:
                try:
                    self.dataloader.abort_prepared_window(
                        fetched.value.dispatch_window_id,
                        reason='rank_prepare_disagreement',
                    )
                except Exception:
                    pass
            raise RLWindowContractError(
                'pre-step journal/window preparation failed or disagreed across ranks'
            ) from local_error
        try:
            window = self._validate_window_collectively(fetched, expected_update_index=self.step)
        except Exception:
            self._rl_terminal = True
            try:
                self.dataloader.abort_prepared_window(
                    fetched.value.dispatch_window_id, reason='window_contract_rejected'
                )
            except Exception:
                pass
            raise

        # Count masks before step++ so a globally empty window is never
        # presented to the TorchTitan optimizer/scheduler loop.
        local_valid = True
        local_actions = torch.zeros((), dtype=torch.int64, device=self.device)
        local_nonzero_target_rows = torch.zeros((), dtype=torch.int64, device=self.device)
        try:
            if len(window.microbatches) != self.gradient_accumulation_steps:
                raise ValueError('incomplete accumulation window')
            for batch in window.microbatches:
                mask = batch.actor_inputs.get('response_mask')
                if (not isinstance(mask, torch.Tensor) or mask.dtype is not torch.bool
                        or mask.ndim != 2 or mask.device != self.device):
                    raise ValueError('pre-step response mask must be a rank-2 bool tensor on the trainer device')
                advantages = batch.advantages
                if (not isinstance(advantages, torch.Tensor) or not advantages.is_floating_point()
                        or advantages.shape != (mask.shape[0],)
                        or advantages.device != self.device
                        or not bool(torch.isfinite(advantages).all())):
                    raise ValueError('pre-step advantages must be finite floating values per response row')
                local_actions += mask.sum(dtype=torch.int64).to(device=self.device)
                active_rows = mask.any(dim=1)
                local_nonzero_target_rows += (active_rows & (advantages != 0)).sum(dtype=torch.int64).to(
                    device=self.device
                )
        except Exception:
            local_valid = False
        local_vote = torch.tensor(int(local_valid), dtype=torch.int32, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(local_vote, op=dist.ReduceOp.MIN)
            dist.all_reduce(local_actions, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_nonzero_target_rows, op=dist.ReduceOp.SUM)
        if (not bool(local_vote.item()) or int(local_actions.item()) <= 0
                or int(local_nonzero_target_rows.item()) <= 0):
            self._rl_terminal = True
            try:
                self.dataloader.abort_prepared_window(
                    window.dispatch_window_id,
                    reason='invalid_or_global_zero_target',
                )
            except Exception:
                pass
            raise RLWindowContractError(
                'pre-step action mask/advantages invalid or globally zero-target; TT step was not advanced'
            )
        # Record the exact pre-optimizer intent before TT increments the step
        # and before any optimizer mutation. Rank zero owns the SQLite commit;
        # all ranks fence on its result before returning True to the TT loop.
        intent_error = None
        try:
            self.dataloader.mark_window_step_started(
                window.dispatch_window_id, update_index=window.update_index
            )
        except Exception as exc:
            intent_error = exc
        intent_vote = torch.tensor(int(intent_error is None), dtype=torch.int32, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(intent_vote, op=dist.ReduceOp.MIN)
        if not bool(intent_vote.item()):
            self._rl_terminal = True
            try:
                self.dataloader.abort_prepared_window(
                    window.dispatch_window_id, reason='pre_optimizer_intent_failed'
                )
            except Exception:
                pass
            raise RLWindowContractError(
                'pre-optimizer durable transaction intent failed; no optimizer step was admitted'
            ) from intent_error
        self._rl_prefetched_fetched = fetched
        return True

    def batch_generator(self, data_iterable):
        # Defer protocol validation and iterator construction into the
        # generator. Trainer.train() creates this iterator before its loop;
        # any rank-local source error must be caught by train_step's collective
        # fetch gate rather than escaping before peer ranks enter it.
        def generate():
            if (not isinstance(data_iterable, BaseDataLoader)
                    or not isinstance(data_iterable, ActionWindowDataLoader)):
                raise TypeError("RL batch source must implement the stateful window protocol")
            try:
                source = iter(data_iterable)
            except StopIteration:
                return
            while True:
                started = time.perf_counter()
                try:
                    value = next(source)
                except StopIteration:
                    return
                elapsed = time.perf_counter() - started
                yield _FetchedActionWindow(value=value, source_wait_seconds=elapsed)

        return generate()

    def _window_fetch_agreement(self, data_iterator):
        fetched = None
        fetch_error = None
        exhausted = False
        try:
            fetched = next(data_iterator)
            if not isinstance(fetched, _FetchedActionWindow):
                fetch_error = TypeError("RL batch generator did not produce its timing envelope")
        except (StopIteration, DataloaderExhaustedError) as exc:
            fetch_error = exc
            exhausted = True
        except Exception as exc:  # rank-local source failures must be agreed before runtime binding
            fetch_error = exc

        counts = torch.tensor(
            [int(fetch_error is None), int(exhausted)],
            dtype=torch.int32,
            device=self.device,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            world = dist.get_world_size()
        else:
            world = 1
        ready, exhausted_count = (int(counts[0].item()), int(counts[1].item()))
        if ready != world:
            if exhausted_count == world:
                self._rl_terminal = True
                raise RLWindowContractError(
                    "all RL windows exhausted before Trainer completed; step was already incremented"
                ) from fetch_error
            self._rl_terminal = True
            raise RLWindowContractError(
                "RL window fetch failed or exhausted on only a subset of ranks; restore prior checkpoint"
            ) from fetch_error
        # A successful iterator fetch can still yield None or a malformed
        # object; pass that value into the collective validator instead of a
        # rank-local assert that could strand peers.
        return fetched

    def _validate_window_collectively(self, fetched: _FetchedActionWindow, *,
            expected_update_index: int | None = None) -> ActionUpdateWindow:
        error = None
        window = fetched.value
        try:
            if not isinstance(window, ActionUpdateWindow):
                raise TypeError("dataloader item must be ActionUpdateWindow")
            if window.source_identity != self.config.window_source_identity:
                raise ValueError("window source identity differs from the configured checkpoint identity")
            expected_index = self.step-1 if expected_update_index is None else expected_update_index
            if type(window.update_index) is not int or window.update_index != expected_index:
                raise ValueError("window update_index differs from the pre-step Trainer cursor")
            if (not _SHA256.fullmatch(window.dispatch_window_id)
                    or not _SHA256.fullmatch(window.dispatch_manifest_sha256)):
                raise ValueError("window requires journal dispatch ID and immutable manifest SHA")
            action_total = getattr(self, "_rl_action_tokens_seen_global", None)
            if type(action_total) is not int or action_total < 0:
                raise ValueError("replicated global action-token counter is invalid")
            if not isinstance(window.microbatches, tuple):
                raise TypeError("window microbatches must be an immutable tuple")
            if len(window.microbatches) != self.gradient_accumulation_steps:
                raise ValueError("window must contain exactly one complete Trainer accumulation window")
            if (isinstance(fetched.source_wait_seconds, bool)
                    or not isinstance(fetched.source_wait_seconds, (int, float))
                    or not math.isfinite(float(fetched.source_wait_seconds))
                    or float(fetched.source_wait_seconds) < 0):
                raise ValueError("source wait time must be finite and nonnegative")
            if any(not isinstance(batch, ActionMicrobatch) for batch in window.microbatches):
                raise TypeError("window items must be native ActionMicrobatch values")
        except Exception as exc:
            error = exc

        valid = torch.tensor(int(error is None), dtype=torch.int32, device=self.device)
        digest_value = window.source_identity if isinstance(window, ActionUpdateWindow) else ""
        update_value = window.update_index if isinstance(window, ActionUpdateWindow) else None
        if not isinstance(digest_value, str):
            digest_value = ""
        update_text = str(update_value) if type(update_value) is int else "<invalid-update-index>"
        action_total = getattr(self, "_rl_action_tokens_seen_global", None)
        action_total_text = str(action_total) if type(action_total) is int and action_total >= 0 else "<invalid-action-total>"
        manifest_value = window.dispatch_manifest_sha256 if isinstance(window, ActionUpdateWindow) else ''
        digest = hashlib.sha256((digest_value + "\0" + update_text + "\0" + action_total_text
            + "\0" + manifest_value).encode()).digest()
        words = [int.from_bytes(digest[i:i + 4], "big") for i in range(0, 32, 4)]
        contract = torch.tensor(words, dtype=torch.int64, device=self.device)
        low, high = contract.clone(), contract.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            dist.all_reduce(low, op=dist.ReduceOp.MIN)
            dist.all_reduce(high, op=dist.ReduceOp.MAX)
        if not bool(valid.item()) or not torch.equal(low, high):
            self._rl_terminal = True
            detail = f": {error}" if error is not None else ""
            raise RLWindowContractError(
                "RL action-window contract differs across ranks or was invalid" + detail
            ) from error
        return window

    def train_step(self, data_iterator):
        if self._rl_terminal:
            raise RLWindowContractError("RL trainer is terminal; restore the last completed checkpoint")

        # TorchTitan Trainer.train() increments self.step before calling this
        # method. Any exception below prevents its subsequent checkpointer.save.
        if self._rl_prefetched_fetched is not None:
            fetched = self._rl_prefetched_fetched
            self._rl_prefetched_fetched = None
        else:
            fetched = self._window_fetch_agreement(data_iterator)
        window = self._validate_window_collectively(fetched)

        try:
            runtime = NativeActionUpdateRuntime.from_trainer(
                self, objective=self.config.action_objective
            )
            metric_setup_error = None
            should_log, lr_metrics = False, {}
            try:
                should_log = self.metrics_processor.should_log(self.step)
                lr_metrics = self.lr_schedulers.get_metrics()
            except Exception as exc:
                metric_setup_error = exc
            # A conditional logging branch contains several DP collectives.
            # Even though the configured Trainer step/log_freq should be common,
            # collectively agree the decision before any rank takes that branch.
            metric_votes = torch.tensor(
                [int(metric_setup_error is None), int(should_log)],
                dtype=torch.int32,
                device=self.device,
            )
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(metric_votes, op=dist.ReduceOp.SUM, group=runtime.process_group)
                dp_world_size = dist.get_world_size(runtime.process_group)
            else:
                dp_world_size = 1
            setup_votes, should_log_votes = (int(item) for item in metric_votes.tolist())
            if setup_votes != dp_world_size:
                raise RLWindowContractError("Trainer metric/LR snapshot failed on a DP rank") from metric_setup_error
            if should_log_votes not in (0, dp_world_size):
                raise RLWindowContractError("Trainer should_log decision differs across DP ranks")

            def phase_hook(phase: str) -> None:
                # Match TorchTitan's checkpoint staging barrier immediately
                # before the live optimizer mutation. Runtime v3 owns the DP
                # collective-success fence around this local call; propagate
                # any local I/O error so every rank refuses before optimizer.step.
                if phase == "BEFORE_OPTIMIZER_STEP":
                    self.checkpointer.maybe_wait_for_staging()

            result = runtime.update(window.microbatches, phase_hook=phase_hook)
        except Exception:
            self._rl_terminal = True
            raise

        if result.get("status") == "SKIPPED_GLOBAL_ZERO_ACTIONS":
            # The core correctly leaves model/optimizer/scheduler unchanged,
            # but TT's outer loop has already incremented self.step. Fatal exit
            # prevents checkpointing or reusing that inconsistent in-memory
            # Trainer. Recovery must load the previous completed checkpoint.
            self._rl_terminal = True
            raise RLGlobalZeroWindowError(
                "global-zero action window; no update was committed; restore prior checkpoint"
            )

        # Validate the result payload collectively before any metric reduction.
        metric_error = None
        try:
            if (result.get("status") != "UPDATED" or not result.get("optimizer_stepped")
                    or not result.get("scheduler_stepped")):
                raise ValueError("native update returned an incomplete update result")
            loss_sum = result.get("local_loss_token_sum")
            local_actions = result.get("local_action_tokens")
            global_actions = result.get("global_action_tokens")
            grad_norm = result.get("preclip_grad_norm")
            if not isinstance(loss_sum, torch.Tensor) or loss_sum.ndim != 0 or not loss_sum.is_floating_point():
                raise TypeError("native update omitted a scalar local loss sum")
            if not bool(torch.isfinite(loss_sum.detach())):
                raise ValueError("native update local loss sum is nonfinite")
            if not isinstance(local_actions, torch.Tensor) or local_actions.ndim != 0 or local_actions.dtype not in (torch.int32, torch.int64):
                raise TypeError("native update omitted a scalar local action count")
            if int(local_actions.item()) < 0:
                raise ValueError("native update local action count is negative")
            if type(global_actions) is not int or global_actions <= 0:
                raise TypeError("native update omitted a positive scalar global action count")
            if type(grad_norm) not in (int, float) or not math.isfinite(float(grad_norm)):
                raise ValueError("native update omitted a finite clipping norm")
            global_action_int = global_actions
            local_loss_sum = loss_sum.detach().to(dtype=torch.float64)
            grad_norm_value = float(grad_norm)
        except Exception as exc:
            metric_error = exc
        metric_valid = torch.tensor(int(metric_error is None), dtype=torch.int32, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(metric_valid, op=dist.ReduceOp.MIN, group=runtime.process_group)
        if not bool(metric_valid.item()):
            self._rl_terminal = True
            raise RLWindowContractError("native metric payload invalid on at least one rank") from metric_error

        # Match TT's ntokens_seen definition: local input target positions
        # processed, including padding positions. Track valid action targets
        # separately; tool observations/context are inputs, never action labels.
        local_input_positions = sum(
            batch.actor_inputs["next_token_ids"].numel() for batch in window.microbatches
        )
        self.ntokens_seen += local_input_positions
        self.metrics_processor.ntokens_since_last_log += local_input_positions
        self.metrics_processor.data_loading_times.append(float(fetched.source_wait_seconds))
        local_actions = result["local_action_tokens"]
        self._rl_action_tokens_seen_global += global_action_int

        if should_log:
            loss_sum = local_loss_sum
            action_count = local_actions.detach().to(dtype=torch.int64)
            global_loss_sum = loss_sum.clone()
            global_action_count = action_count.clone()
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(global_loss_sum, op=dist.ReduceOp.SUM, group=runtime.process_group)
                dist.all_reduce(global_action_count, op=dist.ReduceOp.SUM, group=runtime.process_group)
            global_tokens = int(global_action_count.item())
            if global_tokens != result.get("global_action_tokens") or global_tokens <= 0:
                self._rl_terminal = True
                raise RLWindowContractError("metric denominator differs from the updated global action count")
            global_avg_loss = float((global_loss_sum / global_action_count).item())
            if not math.isfinite(global_avg_loss):
                self._rl_terminal = True
                raise RLWindowContractError("global action loss metric is nonfinite")
            local_count = int(action_count.item())
            local_loss_avg = (loss_sum / action_count if local_count else loss_sum.new_tensor(float("-inf")))
            global_max_loss = local_loss_avg.clone()
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(global_max_loss, op=dist.ReduceOp.MAX, group=runtime.process_group)
            global_positions = torch.tensor(self.ntokens_seen, dtype=torch.int64, device=self.device)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(global_positions, op=dist.ReduceOp.SUM, group=runtime.process_group)
            extra_metrics = {
                "n_tokens_seen": int(global_positions.item()),
                "n_action_tokens_seen": self._rl_action_tokens_seen_global,
                "global_action_tokens_this_update": global_tokens,
                **lr_metrics,
            }
            log_error = None
            try:
                self.metrics_processor.log(
                    self.step,
                    global_avg_loss,
                    float(global_max_loss.item()),
                    grad_norm_value,
                    extra_metrics=extra_metrics,
                )
            except Exception as exc:
                log_error = exc
            log_valid = torch.tensor(int(log_error is None), dtype=torch.int32, device=self.device)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(log_valid, op=dist.ReduceOp.MIN, group=runtime.process_group)
            if not bool(log_valid.item()):
                self._rl_terminal = True
                raise RLWindowContractError("Trainer metrics logging failed on a DP rank") from log_error

        dispatch_error = None
        try:
            self.dataloader.mark_window_step_executed(
                window.dispatch_window_id, update_index=window.update_index
            )
        except Exception as exc:
            dispatch_error = exc
        dispatch_valid = torch.tensor(int(dispatch_error is None), dtype=torch.int32, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(dispatch_valid, op=dist.ReduceOp.MIN, group=runtime.process_group)
        if not bool(dispatch_valid.item()):
            # The optimizer already changed. Refuse further use; supervisor
            # must restore the last complete durable checkpoint.
            self._rl_terminal = True
            raise RLWindowContractError(
                'journal could not mark executed window pending durable commit'
            ) from dispatch_error

    def state_dict(self):
        if self._rl_terminal:
            raise RLWindowContractError(
                "refusing to checkpoint after a failed/empty RL update; restore prior checkpoint"
            )
        epoch = _scheduler_epoch(self.lr_schedulers)
        if self.step != epoch:
            raise RLWindowContractError("Trainer step differs from completed optimizer/scheduler clock")
        _validate_adamw_clock(self.optimizers, self.model_parts, epoch)
        _validate_scheduler_group_lrs(self.lr_schedulers, self.optimizers, epoch)
        state = super().state_dict()
        state.update(
            rl_identity=self.config.rl_identity,
            window_source_identity=self.config.window_source_identity,
            run_origin_identity_sha256=self.config.run_origin_identity_sha256,
            action_tokens_seen_schema=_ACTION_COUNTER_SCHEMA,
            action_tokens_seen_global=self._rl_action_tokens_seen_global,
        )
        return state

    def load_state_dict(self, state_dict):
        if state_dict.get("rl_identity") != self.config.rl_identity:
            raise ValueError("RL checkpoint identity differs from actor/objective/window source")
        if state_dict.get("window_source_identity") != self.config.window_source_identity:
            raise ValueError("RL checkpoint action-window source identity differs")
        if state_dict.get("run_origin_identity_sha256") != self.config.run_origin_identity_sha256:
            raise ValueError("RL checkpoint stable run-origin identity differs")
        if state_dict.get("action_tokens_seen_schema") != _ACTION_COUNTER_SCHEMA:
            raise ValueError("RL checkpoint action-token counter schema is not replicated-global v1")
        action_tokens = state_dict.get("action_tokens_seen_global")
        if type(action_tokens) is not int or action_tokens < 0:
            raise ValueError("RL checkpoint global action-token counter is invalid")
        try:
            super().load_state_dict(state_dict)
            epoch = _scheduler_epoch(self.lr_schedulers)
            if self.step != epoch:
                raise ValueError("restored Trainer step differs from optimizer/scheduler update clock")
            _validate_adamw_clock(self.optimizers, self.model_parts, epoch)
            _validate_scheduler_group_lrs(self.lr_schedulers, self.optimizers, epoch)
        except Exception:
            # Base DCP restore may already have mutated model/optimizer state.
            # Refuse all reuse/save after any post-load integrity failure.
            self._rl_terminal = True
            raise
        self._rl_action_tokens_seen_global = action_tokens
        self._rl_terminal = False

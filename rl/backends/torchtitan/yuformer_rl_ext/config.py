"""Construct an RLActionTrainer.Config from an existing typed TT recipe."""
from dataclasses import fields, replace
from typing import Any

from torchtitan.components.dataloader import BaseDataLoader
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from yuformer_ext.optim import GuardedOptimizers
from yuformer_ext.checkpoint import YuFormerCheckpointManager
from yuformer_rl_ext.native_runtime import ActionObjectiveConfig
from yuformer_rl_ext.trainer import ActionWindowDataLoader, RLActionTrainer
from yuformer_rl_ext.model_registry import model_registry
from yuformer_rl_ext.rl_clocked_optim import RLClockedGuardedOptimizers
from yuformer_rl_ext.rl_rng_checkpoint import RLActionCheckpointManager
from yuformer_rl_ext.rl_tokenizer_assets import BoundRLTokenizer


def build_rl_trainer_config(
    base: Trainer.Config,
    *,
    preset: str,
    config_path: str,
    rl_identity: str,
    window_source_identity: str,
    run_origin_identity_sha256: str,
    action_objective: ActionObjectiveConfig | None = None,
    logprob_chunk_tokens: int = 128,
    checkpoint_projection: bool = True,
) -> RLActionTrainer.Config:
    """Turn an already reviewed TT recipe into the narrow RL trainer config.

    The caller supplies the DP/FSDP2 data, optimizer, scheduler, checkpoint,
    metric, and hardware recipe. This helper swaps the model spec and trainer
    class only; it does not build or certify a rollout source. The required
    run-origin digest is persisted by RLActionTrainer, but this helper does not
    authenticate its producer or establish full-recipe identity.
    """
    if not isinstance(base, Trainer.Config):
        raise TypeError("base must be an actual TorchTitan Trainer.Config")
    if not isinstance(base.tokenizer, BoundRLTokenizer.Config):
        raise TypeError("RL Trainer config requires a recipe-bound tokenizer asset manifest")
    owner = getattr(base.dataloader, "_owner", None)
    if (owner is None or not issubclass(owner, BaseDataLoader)
            or not issubclass(owner, ActionWindowDataLoader)):
        raise TypeError("base dataloader config must build a TorchTitan BaseDataLoader implementing ActionWindowDataLoader")
    if getattr(base.optimizer, "_owner", None) is not GuardedOptimizers:
        raise TypeError("base optimizer config must build YuFormer GuardedOptimizers")
    # Keep the reviewed recipe values and exact parameter partition, while
    # routing RL checkpoints through the RL-only virgin-state adapter.
    optimizer_values = {
        item.name: getattr(base.optimizer, item.name)
        for item in fields(GuardedOptimizers.Config)
        if item.init
    }
    rl_optimizer_config = RLClockedGuardedOptimizers.Config(**optimizer_values)
    if not base.checkpoint.enable or base.checkpoint.last_save_model_only or base.checkpoint.load_only:
        raise ValueError("RL training requires enabled full-state checkpoints and restore capability")
    if getattr(base.checkpoint, "_owner", None) is not YuFormerCheckpointManager:
        raise TypeError("RL requires the durable YuFormer checkpoint manager")
    checkpoint_values = {
        item.name: getattr(base.checkpoint, item.name)
        for item in fields(YuFormerCheckpointManager.Config)
        if item.init
    }
    rl_checkpoint_config = RLActionCheckpointManager.Config(**checkpoint_values)
    objective = action_objective or ActionObjectiveConfig()
    if not isinstance(objective, ActionObjectiveConfig):
        raise TypeError("action_objective must be ActionObjectiveConfig")
    model_spec: ModelSpec = model_registry(
        preset,
        config_path,
        logprob_chunk_tokens=logprob_chunk_tokens,
        checkpoint_projection=checkpoint_projection,
    )
    # The action actor returns selected log probabilities, not vocabulary
    # logits. Trainer.train_step never calls this loss; use plain CE only to
    # satisfy TT's ordinary component construction without tying ChunkedLoss
    # to the actor's lm_head.
    values: dict[str, Any] = {item.name: getattr(base, item.name) for item in fields(Trainer.Config)}
    values.update(
        model_spec=model_spec,
        optimizer=rl_optimizer_config,
        loss=CrossEntropyLoss.Config(),
        validator=replace(base.validator, enable=False),
        training=replace(base.training, disable_cuda_graphs=True),
        checkpoint=rl_checkpoint_config,
    )
    return RLActionTrainer.Config(
        **values,
        rl_identity=rl_identity,
        window_source_identity=window_source_identity,
        run_origin_identity_sha256=run_origin_identity_sha256,
        action_objective=objective,
    )

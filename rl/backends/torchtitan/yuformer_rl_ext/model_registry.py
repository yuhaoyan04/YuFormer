"""Explicit TorchTitan model registration for the native RL action actor."""
from torchtitan.protocols.model_spec import ModelSpec

from yuformer_ext.parallelize import parallelize_yuformer
from yuformer_rl_ext.actor import RLTitanActor


def model_registry(
    preset: str,
    config_path: str,
    *,
    sdpa_backend: str = "auto",
    logprob_chunk_tokens: int = 128,
    checkpoint_projection: bool = True,
) -> ModelSpec:
    """Return the actual actor model spec used by RLActionTrainer.

    This is intentionally separate from the frozen pretraining model registry.
    The only admitted parallelizer is the checked-in YuFormer DP/FSDP2 path.
    """
    model = RLTitanActor.Config(
        preset=preset,
        config_path=config_path,
        sdpa_backend=sdpa_backend,
        logprob_chunk_tokens=logprob_chunk_tokens,
        checkpoint_projection=checkpoint_projection,
    )
    return ModelSpec(
        name="yuformer_rl_action",
        flavor=preset,
        model=model,
        parallelize_fn=parallelize_yuformer,
        pipelining_fn=None,
        post_optimizer_build_fn=None,
        state_dict_adapter=None,
    )

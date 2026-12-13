"""Synthetic CPU test draft: sealed tiny config + actual RL DCP manager ctor.

NOT RUN. This proves manager construction and the loader's fail-closed load
boundary only. It deliberately does not call RLActionTrainer.__init__,
config.build(), Trainer.train(), or a checkpoint save, and is not a full-train
qualification test.
"""
from pathlib import Path

import test_rl_gpu_public_factory_cpu as factory_fx
from test_tiny_actual_grpo_trainstep_dcp import _finish, _make_context
from yuformer_rl_ext.rl_config_seal import verify_builder_entry_seal
from yuformer_rl_ext.rl_dcp_checkpoint import RLActionDurableCheckpointManager
from yuformer_rl_ext.rl_gpu_tiny_canary import SyntheticOneStepWindowDataLoader


def test_sealed_factory_config_constructs_real_manager_but_load_fails_closed(tmp_path):
    factory_fixture = factory_fx.TinyTypedFactoryCpuTests()
    factory_fixture.setUp()
    diagnostic_manager = None
    source_manager = source_loader = None
    try:
        config, _origin, _attestation = factory_fixture._fresh_config(1)
        assert verify_builder_entry_seal(config)
        assert getattr(config.dataloader, "_owner", None) is SyntheticOneStepWindowDataLoader

        shell_root = tmp_path / "existing-synthetic-manager-fixture"
        shell_root.mkdir()
        trainer, actor, _worker_actor, optimizers, schedulers, source_loader, source_manager = (
            _make_context(shell_root, run_intent="new_run")
        )
        # The shell is used only to satisfy the checkpointer's constructor state
        # interface. The manager receives the real source-sealed factory config;
        # this test never calls a Trainer method or reads checkpoint state.
        trainer.config = config
        loader = config.dataloader.build(
            dp_world_size=1, dp_rank=0, seq_len=3, local_batch_size=2,
        )
        diagnostic_manager = RLActionDurableCheckpointManager(
            config=config.checkpoint,
            dataloader=loader,
            model_parts=[actor],
            optimizers=optimizers,
            lr_schedulers=schedulers,
            states={"train_state": trainer},
            sd_adapter=None,
            base_folder="",
        )
        assert diagnostic_manager._rl_dataloader is loader
        assert loader.checkpoint_root == diagnostic_manager.folder
        assert loader.checkpoint_save_allowed() is False
        try:
            diagnostic_manager.load()
        except RuntimeError as exc:
            assert "no schema-v4 journal; full Trainer.train is unsupported" in str(exc)
        else:
            raise AssertionError("journal-less synthetic loader unexpectedly allowed DCP load")
        assert diagnostic_manager._poisoned is True
    finally:
        if diagnostic_manager is not None:
            diagnostic_manager.close()
        if source_manager is not None:
            _finish(source_manager, source_loader, [])
        factory_fixture.doCleanups()

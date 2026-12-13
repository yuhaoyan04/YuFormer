"""CLI candidate for the independent fresh tiny GPU Trainer-step diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

from .gpu_handoff import (HandoffError, _json_object, _read_regular, _verify_idle_and_resource_policy,
                          acquired_run_lease, verify_handoff)

REPO = Path(os.environ.get("YUFORMER_ROOT", Path(__file__).resolve().parents[4])).resolve()
FACTORY = "yuformer_rl_ext.rl_gpu_tiny_config:build_config"
FACTORY_DEPS = (
    "yuformer_rl_ext.rl_dcp_recipe:build_rl_dcp_trainer_config",
    "yuformer_rl_ext.rl_production_launcher:build_verified_trainer_config",
    "yuformer_rl_ext.rl_config_seal:issue_builder_entry_seal",
    "yuformer_rl_ext.rl_gpu_tiny_canary:run_full_trainer_one_update",
)
PLAN_FIELDS = {"schema", "scope", "run_root", "context_config_path",
    "context_config_sha256", "context_state_path", "context_controller_exit_code",
    "context_controller_pid", "context_controller_start_ticks",
    "world_size", "training_seed", "timeout_seconds"}


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _write_fixture_file(path: Path, raw: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def make_synthetic_tokenizer(directory: Path) -> Path:
    """Create a private bounded WordLevel tokenizer; no real tokenizer is read."""
    directory.mkdir(mode=0o700)
    vocab = {"[EOS]": 0, "[BOS]": 1, "[UNK]": 2}
    vocab["tok3"] = 3
    vocab.update({f"tok{i}": i for i in range(4, 32768)})
    token_json = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [
            {"id": 0, "content": "[EOS]", "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "[BOS]", "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "[UNK]", "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
    }
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]",
              "pad_token": "[EOS]", "bos_token": "[BOS]", "eos_token": "[EOS]",
              "add_bos_token": False, "add_eos_token": False}
    _write_fixture_file(directory / "tokenizer.json", _canonical(token_json))
    _write_fixture_file(directory / "tokenizer_config.json", _canonical(config))
    return directory


def validate_plan(plan: dict) -> None:
    if set(plan) != PLAN_FIELDS or plan.get("schema") != "gpu_qualification_plan_v3":
        raise ValueError("plan schema or fields are not the exact v2 allowlist")
    if plan.get("scope") != "tiny_fresh":
        raise ValueError("V4 currently supports only fresh synthetic tiny diagnostics")
    if type(plan.get("world_size")) is not int or plan["world_size"] not in (1, 2, 8):
        raise ValueError("world_size must be exactly 1, 2, or 8")
    if type(plan.get("training_seed")) is not int or plan["training_seed"] < 0:
        raise ValueError("training_seed must be a nonnegative integer")
    if type(plan.get("timeout_seconds")) is not int or not 1 <= plan["timeout_seconds"] <= 1800:
        raise ValueError("timeout_seconds is outside the bounded range")
    for key in ("run_root", "context_config_path", "context_state_path"):
        value = plan.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute() or os.path.normpath(value) != value:
            raise ValueError(f"{key} must be absolute and normalized")
    digest = plan.get("context_config_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("context_config_sha256 must be lowercase SHA-256")
    if type(plan.get("context_controller_exit_code")) is not int or plan["context_controller_exit_code"] != 0:
        raise ValueError("context controller must have exited normally with code zero")
    if (type(plan.get("context_controller_pid")) is not int or plan["context_controller_pid"] <= 0
            or type(plan.get("context_controller_start_ticks")) is not int
            or plan["context_controller_start_ticks"] <= 0):
        raise ValueError("context controller PID/start-tick identity must be supervisor-observed")


def _read_plan(path: str, expected_sha256: str) -> dict:
    raw = _read_regular(path, cap=64 * 1024)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("launch plan bytes differ from the command-pinned SHA")
    plan = _json_object(raw)
    validate_plan(plan)
    return plan


def run_plan(plan: dict) -> int:
    validate_plan(plan)
    # The Root node reservation is scoped to this RL run root, not the prior
    # context pipeline's output directory. Admit it before opening PT context
    # metadata or running the first H0 inventory check.
    run_root = Path(plan["run_root"])
    from yuformer_rl_ext.rl_production_launcher import _require_common_node_context
    node_control_root, node_control_identity, _node_context = _require_common_node_context(
        str(run_root))
    handoff_identity, gpu_indices, context_output = verify_handoff(plan)
    model_config_path = str(REPO / "model/configs/model_configs.yaml")

    import sys
    pretrain_src = str(REPO / "pretrain/src")
    if pretrain_src not in sys.path:
        sys.path.insert(0, pretrain_src)
    from yuformer_pretrain.lease import RunLease

    # The source RunLease uses atomic generations and fences heartbeats. An
    # infinite stale bound disables age-based takeover, including for a remote
    # owner with an old heartbeat. The existing API's same-host dead-PID
    # recovery remains unchanged. Normally released controller generations
    # remain acquirable through the same API.
    with acquired_run_lease(RunLease, context_output) as lease:
        lease.assert_owner()
        # Revalidate every frozen record and admission after the shared lease
        # is held; reject if any identity, output, or roster changed since the
        # initial H0 check.
        confirmed_handoff, confirmed_devices, confirmed_output = verify_handoff(plan)
        if (confirmed_handoff != handoff_identity or confirmed_devices != gpu_indices
                or confirmed_output != context_output):
            raise HandoffError("context handoff changed while acquiring its lifecycle lease")
        # Close the idle-check-to-lease gap before creating tokenizer files or
        # starting torchrun. A live GPU owner makes the check fail closed.
        _verify_idle_and_resource_policy(REPO, plan["world_size"])
        from yuformer_rl_ext.rl_gpu_tiny_config import source_attestation
        from yuformer_rl_ext.rl_origin_launcher import make_fresh_origin
        from yuformer_rl_ext.rl_production_launcher import _factory_identity, launch

        with tempfile.TemporaryDirectory(prefix="yuformer-gpu-synthetic-tokenizer-") as temp:
            tokenizer_path = str(make_synthetic_tokenizer(Path(temp) / "tokenizer"))
            attestation = source_attestation(tokenizer_path=tokenizer_path,
                model_config_path=model_config_path,
                context_handoff_sha256=handoff_identity)
            origin = make_fresh_origin(
                model_config_path=model_config_path,
                source_attestation_sha256=attestation.sha256,
                training_seed=plan["training_seed"],
                initial_load_path=None, model_only=False, hf_load=False,
            )
            factory_identity = _factory_identity(FACTORY, FACTORY_DEPS)
            kwargs = {
                "model_config_path": model_config_path,
                "tokenizer_path": tokenizer_path,
                "training_seed": plan["training_seed"],
                "source_attestation_sha256": attestation.sha256,
                "world_size": plan["world_size"],
                "context_handoff_sha256": handoff_identity,
                "selected_gpu_indices": list(gpu_indices),
            }
            code = launch(
                run_root=run_root, run_intent="new_run", origin=origin,
                config_factory_selector=FACTORY,
                config_factory_dependencies=FACTORY_DEPS,
                factory_kwargs=kwargs,
                nproc_per_node=plan["world_size"], timeout_seconds=plan["timeout_seconds"],
                mode="gpu_qualification", gpu_indices=gpu_indices,
                node_control_source_root=node_control_root,
                node_control_identity_sha256=node_control_identity,
                node_output_dir=str(run_root),
            )
            if code != 0:
                raise RuntimeError("torchrun GPU diagnostic returned nonzero")
            result_raw = _read_regular(str(run_root / "gpu-step-diagnostic.json"), cap=64 * 1024)
            result = _json_object(result_raw)
            if (result.get("status") != "GPU_TINY_RL_TRAINER_STEP_DIAGNOSTIC_COMPLETE_NOT_QUALIFICATION"
                    or result.get("world_size") != plan["world_size"]
                    or result.get("context_handoff_identity_sha256") != handoff_identity
                    or result.get("formal_release") is not False):
                raise RuntimeError("worker result does not prove the requested one-step diagnostic")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args(argv)
    if len(args.plan_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.plan_sha256):
        raise SystemExit("--plan-sha256 must be lowercase SHA-256")
    return run_plan(_read_plan(args.plan, args.plan_sha256))


if __name__ == "__main__":
    raise SystemExit(main())

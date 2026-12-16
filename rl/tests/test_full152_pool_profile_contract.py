import json

import pytest

from yuformer_rl.schema4_shadow_dcp_stage import (
    MAX_CUDA_FILES, MAX_FILES, _manifest_rows,
)
from yuformer_rl.schema4_sampler_pool import (
    Schema4SamplerPoolConfig, WorkerFactoryPin, _decode_worker_bootstrap,
    _encode_worker_bootstrap, build_schema4_sampler_pool,
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _full152_config(tmp_path, *, trainer_dp=8, topology="hsdp2x4_cuda_child_v1",
                    model_cap=8 << 30, shadow_cap=None):
    out = tmp_path.resolve()
    staging = out / "sampler-stage"
    cap = model_cap if shadow_cap is None else shadow_cap
    spec = {
        "schema": "full152-gpu-sampler-factory-spec-v1",
        "model_config": {"vocab_size": 65536},
        "semantic_sha256": "1" * 64,
        "initial_actor_sha256": "2" * 64,
        "parent_checkpoint_path": str(out / "parent-dcp"),
        "preset": "supported-16k",
        "model_config_path": str(out / "model.yaml"),
    }
    cuda = {
        "schema": "schema4-cuda-full152-profile-v1",
        "factory_spec": spec,
        "node_context_contract": {"out_dir": str(out)},
        "staging_root": str(staging),
        "max_model_state_bytes": model_cap,
        "max_two_actor_resident_bytes": 16 << 30,
        "max_generation_bytes": 64 << 30,
        "chunk_bytes": 8 << 20,
        "lock_timeout_seconds": 300.0,
    }
    pin = WorkerFactoryPin("example.callbacks:factory", "a" * 64)
    return Schema4SamplerPoolConfig(
        worker_ids=("worker",), journal_factory=pin, model_factory=pin,
        prompt_resolver=pin, reward_function=pin,
        worker_journal_config_json=_canonical({"directory": str(out / "journal"),
            "workers": ["worker"]}),
        model_config_json=_canonical({"vocab_size": 65536}),
        group_size=2, max_new_tokens=8, eos_token_id=0,
        sampler_max_group_size=2, sampler_max_prompt_tokens=8,
        sampler_max_new_tokens=8, sampler_max_group_action_tokens=16,
        sampler_max_estimated_kv_bytes=64 << 20,
        sampler_max_output_buffer_bytes=64 << 20,
        trainer_dp_world_size=trainer_dp, trainer_topology_variant=topology,
        lease_seconds=120, rpc_timeout_seconds=300.0,
        child_start_timeout_seconds=300.0, child_stop_timeout_seconds=30.0,
        max_install_state_bytes=64 << 20, install_mode="cuda_full152_v1",
        shadow_staging_root=str(staging), shadow_max_model_state_bytes=cap,
        shadow_max_two_actor_resident_bytes=16 << 30,
        shadow_max_generation_bytes=64 << 30, shadow_chunk_bytes=8 << 20,
        shadow_lock_timeout_seconds=300.0,
        cuda_full152_profile_json=_canonical(cuda),
    )


def test_cuda_full152_typed_recipe_roundtrips_bootstrap_and_exact_topology(tmp_path):
    config = _full152_config(tmp_path)
    identity = config.identity_dict()
    parsed = build_schema4_sampler_pool(_canonical(identity))
    assert parsed.config.trainer_dp_world_size == 8
    assert parsed.config.trainer_topology_variant == "hsdp2x4_cuda_child_v1"
    assert parsed.config.install_mode == "cuda_full152_v1"
    raw = _encode_worker_bootstrap(parsed.config,
        expected_journal_config={"workers": ["worker"]}, worker_id="worker",
        worker_incarnation="incarnation-1")
    decoded = _decode_worker_bootstrap(raw)
    assert decoded["cuda_full152_profile"]["max_model_state_bytes"] == 8 << 30
    assert decoded["cuda_full152_profile"]["node_context_contract"] == {
        "out_dir": str(tmp_path.resolve())}


def test_cuda_profile_rejects_default_or_mismatched_topology_and_caps(tmp_path):
    with pytest.raises(ValueError):
        _full152_config(tmp_path, trainer_dp=1, topology="single_rank_v1")
    with pytest.raises(ValueError):
        _full152_config(tmp_path, shadow_cap=7 << 30)


def test_cuda_stage_file_limit_is_bounded_and_keeps_cpu_default(tmp_path):
    files = [{"path": ".metadata", "size_bytes": 1, "sha256": "a" * 64}]
    files.extend({"path": f"chunk-{i:04d}", "size_bytes": 1, "sha256": "b" * 64}
                 for i in range(4096))
    body = {"schema": "rl-native-dcp-manifest-v1", "generation_id": "c" * 64,
            "trainer_step": 0, "files": sorted(files, key=lambda row: row["path"])}
    body["manifest_sha256"] = __import__("hashlib").sha256(_canonical(body).encode()).hexdigest()
    with pytest.raises(ValueError):
        _manifest_rows(body, max_total_bytes=64 << 30, max_files=MAX_FILES)
    rows, total = _manifest_rows(body, max_total_bytes=64 << 30, max_files=MAX_CUDA_FILES)
    assert len(rows) == 4097 and total == 4097


def test_matching_smaller_caps_are_valid_but_mismatched_caps_are_not(tmp_path):
    config = _full152_config(tmp_path, model_cap=7 << 30)
    assert config.shadow_max_model_state_bytes == 7 << 30
    with pytest.raises(ValueError):
        _full152_config(tmp_path, model_cap=8 << 30, shadow_cap=7 << 30)

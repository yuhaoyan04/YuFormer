"""Worker byte parity, memory bounds and collective metadata refusal contracts."""
import tempfile

import pytest
import torch

from yuformer_rl.schema4_sampler_worker import _prefixed_weight_digest
from yuformer_rl_ext import actor_weight_digest as digest_module
from yuformer_rl_ext.actor_weight_digest import streaming_actor_weight_digest


def test_fp32_bf16_noncontiguous_and_chunks_match_worker_reference():
    fp32 = torch.arange(35, dtype=torch.float32).reshape(5, 7).t()
    bf16 = torch.arange(24, dtype=torch.float32).to(torch.bfloat16).reshape(2, 3, 4)
    state = {"core.fp32_view": fp32, "core.bf16": bf16}
    expected = _prefixed_weight_digest(state)
    for block in (4, 8, 16, 64, 4096, 16 << 20):
        assert streaming_actor_weight_digest(state, max_block_bytes=block) == expected


def test_alias_values_with_distinct_names_match_worker_reference():
    shared = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    state = {"core.left": shared, "core.right": shared}
    assert streaming_actor_weight_digest(state) == _prefixed_weight_digest(state)


def test_scalar_and_empty_tensor_parity():
    state = {"core.scalar": torch.tensor(2.0, dtype=torch.float32),
             "core.empty": torch.empty((0,), dtype=torch.bfloat16)}
    assert streaming_actor_weight_digest(state) == _prefixed_weight_digest(state)


def test_invalid_state_cause_is_a_real_exception_with_original_message(monkeypatch):
    def fail_metadata(*_args, **_kwargs):
        raise ValueError("cause-marker")
    monkeypatch.setattr(digest_module, "_state_metadata", fail_metadata)
    with pytest.raises(ValueError, match="cause-marker") as caught:
        streaming_actor_weight_digest({"core.x": torch.ones(1)})
    assert isinstance(caught.value.__cause__, ValueError)
    assert str(caught.value.__cause__) == "cause-marker"


def test_remote_preflight_failure_has_no_invalid_string_cause(monkeypatch):
    monkeypatch.setattr(digest_module, "_collective_packet",
        lambda packet, **_kw: [packet, {"error": "ValueError:remote-marker", "metadata": None}])
    with pytest.raises(ValueError, match="remote-marker") as caught:
        streaming_actor_weight_digest({"core.x": torch.ones(1)})
    assert caught.value.__cause__ is None


def test_canonical_collision_non_tensor_and_bad_name_reject():
    tensor = torch.ones(2)
    for state in ({"core.bad": object()}, {"": tensor}):
        with pytest.raises((TypeError, ValueError)):
            streaming_actor_weight_digest(state)
    with pytest.raises(ValueError, match="collide"):
        streaming_actor_weight_digest({"first": tensor, "second": tensor.clone()},
                                      canonicalize_name=lambda _name: "core.same")


def test_block_and_logical_caps_are_strict_and_reported(monkeypatch):
    value = {"core.weight": torch.ones(2, dtype=torch.float32)}
    for invalid in (0, -1, (16 << 20) + 1, True, 1.5, 3):
        with pytest.raises(ValueError):
            streaming_actor_weight_digest(value, max_block_bytes=invalid)
    monkeypatch.setattr(digest_module, "MAX_LOGICAL_TENSOR_BYTES", 8)
    with pytest.raises(ValueError) as caught:
        streaming_actor_weight_digest({"core.large": torch.ones(3, dtype=torch.float32)})
    assert isinstance(caught.value.__cause__, ValueError)
    assert "1 GiB" in str(caught.value.__cause__)
    monkeypatch.setattr(digest_module, "MAX_LOGICAL_STATE_BYTES", 12)
    with pytest.raises(ValueError) as caught:
        streaming_actor_weight_digest({"core.a": torch.ones(2), "core.b": torch.ones(2)})
    assert "8 GiB" in str(caught.value.__cause__)


def test_meta_and_sparse_tensors_reject_before_digest():
    meta = torch.empty((2,), device="meta")
    sparse = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (2,))
    for value in (meta, sparse):
        with pytest.raises(ValueError):
            streaming_actor_weight_digest({"core.invalid": value})


def test_tensor_dtensor_mesh_and_placement_mismatch_reject_before_full_gather(monkeypatch):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, distribute_tensor
    from torch.distributed.tensor.placement_types import Replicate, Shard

    with tempfile.TemporaryDirectory() as td:
        dist.init_process_group("gloo", rank=0, world_size=1,
                                init_method="file://" + td + "/store")
        try:
            module = digest_module
            plain = torch.arange(8, dtype=torch.float32).reshape(2, 4)
            mesh_a = DeviceMesh("cpu", [0], mesh_dim_names=("replica",))
            mesh_b = DeviceMesh("cpu", [0], mesh_dim_names=("replica_alias",))
            replicated = distribute_tensor(plain.clone(), mesh_a, [Replicate()])
            sharded = distribute_tensor(plain.clone(), mesh_a, [Shard(0)])
            other_mesh = distribute_tensor(plain.clone(), mesh_b, [Replicate()])
            canonicalize = lambda name: name
            plain_meta = module._state_metadata({"core.w": plain}, canonicalize)[1]
            replica_meta = module._state_metadata({"core.w": replicated}, canonicalize)[1]
            shard_meta = module._state_metadata({"core.w": sharded}, canonicalize)[1]
            mesh_meta = module._state_metadata({"core.w": other_mesh}, canonicalize)[1]
            assert plain_meta != replica_meta
            assert replica_meta != shard_meta
            assert replica_meta != mesh_meta
            monkeypatch.setattr(DTensor, "full_tensor",
                                lambda *_a, **_k: pytest.fail("full gather ran before metadata agreement"))
            for remote in (replica_meta, shard_meta, mesh_meta):
                monkeypatch.setattr(module, "_collective_packet", lambda packet, **_kw:
                    [packet, {"error": None, "metadata": remote}])
                with pytest.raises(ValueError, match="layouts differ"):
                    streaming_actor_weight_digest({"core.w": plain}, canonicalize_name=canonicalize)
        finally:
            dist.destroy_process_group()

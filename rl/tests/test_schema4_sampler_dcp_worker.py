"""Unrun C8 contract fixtures for schema-v4 sampler DCP installation.

These fixtures are source only. They do not establish manager integration,
independent-process service behavior, two-rank GRPO, or 1.52B shard transport.
"""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from pathlib import Path
import hashlib
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "rl/src"), str(ROOT / "model/src")]

import torch
import torch.distributed.checkpoint as dcp
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_rl.durable_rollouts import RolloutAdmissionFenced
from yuformer_rl.online_training import StaleLease, weight_digest
from yuformer_rl.schema4_sampler_worker import (
    _ADMISSION_FENCED,
    DCPInstallRefused, DCPInstallRequest, MAX_INSTALL_MESSAGE_BYTES,
    _decode_install_response,
    _prefixed_weight_digest, _refusal_response, _state_prefix,
    _process_once_or_wait_for_install, _raise_if_refused, _worker_service_mode,
    _verify_journal_pinned_marker,
)


def _tiny_model():
    torch.manual_seed(73)
    return YuFormerModel(ModelConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=24,
        window_size=3,
        attention_every=2,
        rope_percent=0.5,
        qk_norm=True,
        attention_output_gate=True,
        tie_word_embeddings=True,
    )).eval()


def test_schema4_dcp_install_packet_is_exact_canonical_and_bounded():
    request = DCPInstallRequest(
        transaction_id="1" * 64,
        generation_id="2" * 64,
        generation_path="/tmp/rl-run/generation-" + "2" * 64,
        checkpoint_manifest_sha256="3" * 64,
        worker_id="sampler-0",
        worker_incarnation="worker-incarnation-1",
        sync_epoch=4,
        policy_head_sha256="4" * 64,
    )
    raw = request.encode()
    assert len(raw) <= MAX_INSTALL_MESSAGE_BYTES
    assert DCPInstallRequest.decode(raw) == request
    with pytest.raises(ValueError, match="schema/canonical"):
        DCPInstallRequest.decode(raw + b" ")
    with pytest.raises(ValueError, match="not JSON"):
        DCPInstallRequest.decode(raw[:-1])
    with pytest.raises(ValueError, match="sync epoch|generation path"):
        DCPInstallRequest(
            transaction_id="1" * 64, generation_id="2" * 64,
            generation_path="relative/generation", checkpoint_manifest_sha256="3" * 64,
            worker_id="sampler-0", worker_incarnation="worker-incarnation-1",
            sync_epoch=0, policy_head_sha256="4" * 64,
        )


def test_pipe_install_positive_ack_and_bound_refusal_packets_are_strict():
    from yuformer_rl.durable_rollouts import canonical

    request = DCPInstallRequest(
        transaction_id="1" * 64, generation_id="2" * 64,
        generation_path="/tmp/rl-run/generation-" + "2" * 64,
        checkpoint_manifest_sha256="3" * 64, worker_id="sampler-0",
        worker_incarnation="worker-incarnation-1", sync_epoch=4,
        policy_head_sha256="4" * 64,
    )
    ack = {
        "schema": "yuformer-rl-sampler-dcp-install-v1", "status": "ACK",
        "worker_id": request.worker_id, "worker_incarnation": request.worker_incarnation,
        "sync_epoch": request.sync_epoch, "policy_head_sha256": request.policy_head_sha256,
        "checkpoint_manifest_sha256": request.checkpoint_manifest_sha256,
        "observed_weight_sha256": "5" * 64, "sampler_contract_sha256": "6" * 64,
    }
    assert _decode_install_response(canonical(ack), request) == ack

    refusal = _refusal_response(request.encode(), worker_id=request.worker_id,
        worker_incarnation=request.worker_incarnation, stage="dcp_load",
        exc=RuntimeError("private path and exception details must not be serialized"))
    raw_refusal = canonical(refusal)
    assert len(raw_refusal) <= MAX_INSTALL_MESSAGE_BYTES
    assert b"private path" not in raw_refusal
    decoded_refusal = _decode_install_response(raw_refusal, request)
    assert decoded_refusal == refusal
    with pytest.raises(DCPInstallRefused, match="dcp_load.*dcp_load_failed; RuntimeError"):
        _raise_if_refused(decoded_refusal)

    tampered = dict(refusal, request_sha256="0" * 64)
    with pytest.raises(ValueError, match="does not bind the exact install request"):
        _decode_install_response(canonical(tampered), request)
    stale_ack = dict(ack, sync_epoch=request.sync_epoch + 1)
    with pytest.raises(StaleLease, match="ACK does not bind"):
        _decode_install_response(canonical(stale_ack), request)


def test_worker_service_retries_only_the_typed_admission_fence():
    assert issubclass(RolloutAdmissionFenced, ValueError)

    class Raises:
        def __init__(self, error):
            self.error = error

        async def process_journal_once(self, *args, **kwargs):
            raise self.error

    async def call(worker):
        return await _process_once_or_wait_for_install(worker, object(),
            prompt_resolver=lambda _: (1,), reward_function=lambda *_: 1.0,
            lease_seconds=30)

    assert asyncio.run(call(Raises(RolloutAdmissionFenced("window is not durable yet")))) is _ADMISSION_FENCED
    with pytest.raises(StaleLease, match="bad worker head"):
        asyncio.run(call(Raises(StaleLease("bad worker head"))))
    with pytest.raises(ValueError, match="invalid task contract"):
        asyncio.run(call(Raises(ValueError("invalid task contract"))))


def test_worker_service_waits_only_in_named_dcp_transitions_and_fails_closed_on_active_drift():
    digest = "a" * 64
    binding = SimpleNamespace(worker_id="sampler-0", worker_incarnation="inc-A", sync_epoch=3)

    class Journal:
        def __init__(self, state):
            self.state = state

        def read_snapshot(self):
            return nullcontext()

        def meta(self, key):
            return {
                "dcp_bridge_state": self.state,
                "dcp_durable_generation_id": "g" * 64,
                "dcp_durable_manifest_sha256": "m" * 64,
                "dcp_durable_step": 0,
                "policy_head_sha256": digest,
                "epoch": 5,
            }[key]

        def worker_binding(self, worker_id):
            assert worker_id == "sampler-0"
            return {"incarnation": "inc-A", "sync_epoch": 3,
                "policy_head_sha": digest, "acknowledged_epoch": 5}

        def dcp_checkpoint_transaction(self, transaction_id):
            assert transaction_id == "t" * 64
            return {"state": "ACTIVE", "generation_id": "g" * 64,
                "manifest_sha": "m" * 64,
                "actor_weight_sha": digest,
                "expected_post_step": 0}

    worker = SimpleNamespace(name="sampler-0",
        journal_head=SimpleNamespace(digest=digest, actor_weight_sha256=digest),
        journal_binding=binding, journal_dcp_transaction_id="t" * 64,
        journal_dcp_generation_id="g" * 64, journal_dcp_manifest_sha256="m" * 64)
    assert _worker_service_mode(Journal("DCP_SAVING"), worker) == "WAIT"
    assert _worker_service_mode(Journal("ACTIVE"), worker) == "ACTIVE"

    wrong_head = SimpleNamespace(**vars(worker))
    wrong_head.journal_head = SimpleNamespace(digest="b" * 64)
    with pytest.raises(StaleLease, match="active durable head"):
        _worker_service_mode(Journal("ACTIVE"), wrong_head)
    wrong_binding = SimpleNamespace(**vars(worker))
    wrong_binding.journal_binding = SimpleNamespace(worker_id="sampler-0",
        worker_incarnation="old-incarnation", sync_epoch=2)
    with pytest.raises(StaleLease, match="active worker registration/ACK"):
        _worker_service_mode(Journal("ACTIVE"), wrong_binding)

    class WrongTransaction(Journal):
        def dcp_checkpoint_transaction(self, transaction_id):
            result = super().dcp_checkpoint_transaction(transaction_id)
            result["actor_weight_sha"] = "c" * 64
            return result

    with pytest.raises(StaleLease, match="active worker transaction"):
        _worker_service_mode(WrongTransaction("ACTIVE"), worker)
    with pytest.raises(ValueError, match="unknown durable bridge state"):
        _worker_service_mode(Journal("CORRUPT"), worker)
    # Recovery must have a complete journal-selected head. A missing recovery
    # context remains stale even though exact active/pending restores are supported.
    class MissingRecoveringHead(Journal):
        def active_dcp_resume_context(self):
            return None

    with pytest.raises(StaleLease, match="recovering journal has no complete durable generation"):
        _worker_service_mode(MissingRecoveringHead("RECOVERING"), worker)


def test_dcp_model_state_prefix_is_selected_by_real_metadata_before_load(tmp_path):
    model = _tiny_model()
    generation = tmp_path / "generation-fixture"
    target = {"core." + name: value.detach().clone()
              for name, value in model.state_dict().items()}
    dcp.save(target, checkpoint_id=str(generation), no_dist=True)

    prefix, mapped = _state_prefix(model, generation)
    assert prefix == "core."
    assert set(mapped) == set(target)
    for name, tensor in mapped.items():
        assert tuple(tensor.shape) == tuple(target[name].shape)
        assert tensor.dtype == target[name].dtype


def test_unknown_dcp_model_prefix_fails_before_any_worker_load(tmp_path):
    model = _tiny_model()
    generation = tmp_path / "generation-unknown-prefix"
    target = {"unexpected." + name: value.detach().clone()
              for name, value in model.state_dict().items()}
    dcp.save(target, checkpoint_id=str(generation), no_dist=True)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}

    with pytest.raises(ValueError, match="exactly one supported YuFormer prefix"):
        _state_prefix(model, generation)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_worker_rechecks_exact_journal_pinned_marker_bytes(tmp_path):
    from yuformer_rl.durable_rollouts import canonical

    request = DCPInstallRequest(
        transaction_id="1" * 64, generation_id="2" * 64,
        generation_path=str(tmp_path / ("generation-" + "2" * 64)),
        checkpoint_manifest_sha256="3" * 64, worker_id="sampler-0",
        worker_incarnation="worker-incarnation-1", sync_epoch=4,
        policy_head_sha256="4" * 64,
    )
    generation = Path(request.generation_path)
    generation.mkdir()
    marker = {
        "schema": "rl-native-dcp-complete-v1",
        "generation_id": request.generation_id,
        "trainer_step": 2,
        "manifest_sha256": request.checkpoint_manifest_sha256,
    }
    raw = canonical(marker)
    marker_path = generation / "rl-dcp-complete.json"
    marker_path.write_bytes(raw)
    transaction = {"expected_post_step": 2, "marker_sha": hashlib.sha256(raw).hexdigest()}
    assert _verify_journal_pinned_marker(generation, transaction, request) == transaction["marker_sha"]

    # Reordered JSON with the same semantic fields is still a different marker
    # byte identity and must not pass the committed journal marker pin.
    marker_path.write_text('{"schema":"rl-native-dcp-complete-v1","generation_id":"'
        + request.generation_id + '","manifest_sha256":"'
        + request.checkpoint_manifest_sha256 + '","trainer_step":2}')
    with pytest.raises(ValueError, match="canonical|journal-pinned"):
        _verify_journal_pinned_marker(generation, transaction, request)


def test_actor_wrapper_checkpoint_prefix_keeps_core_key_names(tmp_path):
    class ActorShell(torch.nn.Module):
        def __init__(self, core):
            super().__init__()
            self.core = core

    actor = ActorShell(_tiny_model())
    generation = tmp_path / "generation-actor-shell"
    target = {name: value.detach().clone() for name, value in actor.state_dict().items()}
    dcp.save(target, checkpoint_id=str(generation), no_dist=True)

    prefix, mapped = _state_prefix(actor, generation)
    assert prefix == ""
    assert set(mapped) == set(target)
    assert all(name.startswith("core.") for name in mapped)


def test_dcp_container_prefix_normalizes_to_stable_actor_weight_digest(tmp_path):
    core = _tiny_model()
    class ActorShell(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.core = module

    actor = ActorShell(core)
    generation = tmp_path / "generation-ddp-container-prefix"
    saved = {"module.core." + name: value.detach().clone()
             for name, value in core.state_dict().items()}
    dcp.save(saved, checkpoint_id=str(generation), no_dist=True)

    prefix, mapped = _state_prefix(core, generation)
    assert prefix == "module.core."
    assert _prefixed_weight_digest(mapped) == weight_digest(actor)


def test_cached_sampler_digest_uses_production_names_and_tensor_bytes():
    from yuformer_rl.durable_rollouts import canonical

    class ActorShell(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = torch.nn.Linear(2, 2, bias=False)

    actor = ActorShell()
    expected = weight_digest(actor)
    state = actor.state_dict()
    assert _prefixed_weight_digest(state) == expected
    for wrapper in ("module.", "model.", "model_parts.0.module."):
        wrapped = {wrapper + name: value.detach().clone() for name, value in state.items()}
        assert _prefixed_weight_digest(wrapped) == expected

    legacy_metadata_encoding = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().contiguous()
        legacy_metadata_encoding.update(canonical({
            "name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)}))
        legacy_metadata_encoding.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    assert legacy_metadata_encoding.hexdigest() != expected

    changed = {name: value.detach().clone() for name, value in state.items()}
    changed["core.weight"][0, 0] += 1.0
    assert _prefixed_weight_digest(changed) != expected

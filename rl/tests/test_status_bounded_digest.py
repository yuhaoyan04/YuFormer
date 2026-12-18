"""CPU status and runtime-closure regression contracts; no CUDA allocation."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from yuformer_rl import schema4_sampler_worker as worker_mod
from yuformer_rl_ext import actor_weight_digest, full152_gpu_sampler, rl_dcp_recipe


def _status_worker(model):
    return SimpleNamespace(
        name="synthetic-worker",
        worker_incarnation="incarnation-1",
        sha="b" * 64,
        model=model,
        journal_sampler=None,
        generator=SimpleNamespace(get_state=lambda: torch.tensor([1, 2], dtype=torch.uint8)),
        journal_head=None,
        journal_binding=None,
        journal_dcp_transaction_id=None,
        journal_dcp_generation_id=None,
        journal_dcp_manifest_sha256=None,
        _shadow_sampler_generation=0,
        _journal_install_terminal="IDLE",
        cursor=0,
        generated_tokens=0,
        terminated_responses=0,
    )


def _status_packet():
    return {
        "schema": worker_mod._SHADOW_CONTROL_SCHEMA,
        "operation": "STATUS",
        "worker_id": "synthetic-worker",
        "worker_incarnation": "incarnation-1",
        "nonce": "a" * 32,
    }


def test_cpu_status_keeps_legacy_digest_path(monkeypatch):
    model = torch.nn.Linear(7, 5, bias=True)
    legacy = worker_mod._prefixed_weight_digest(
        {"core." + name: value for name, value in model.state_dict().items()}
    )
    monkeypatch.setattr(
        full152_gpu_sampler, "_worker_compatible_local_digest",
        lambda *a, **k: pytest.fail("CPU status must not switch digest path"),
    )
    reply = worker_mod._shadow_status_response(_status_packet(), _status_worker(model))
    assert reply["observed_actual_weight_sha256"] == legacy






def test_mixed_device_status_fails_closed():
    model = SimpleNamespace(state_dict=lambda: {
        "core.a": torch.ones(2),
        "core.b": torch.ones(2, device="meta"),
    })
    with pytest.raises(ValueError, match="entirely CPU or CUDA"):
        worker_mod._live_actor_weight_digest(model)


def test_recipe_runtime_closure_names_shadow_code():
    names = set(rl_dcp_recipe._RUNTIME_SOURCE_MODULES)
    assert "yuformer_rl.schema4_shadow_dcp_installer" in names
    assert "yuformer_rl.schema4_shadow_dcp_stage" in names
    assert "yuformer_rl.cached_policy" in names


@pytest.mark.parametrize("module", ["yuformer_rl.schema4_shadow_dcp_installer", "yuformer_rl.schema4_shadow_dcp_stage", "yuformer_rl.cached_policy"])
def test_recipe_closure_digest_changes_when_shadow_source_changes(tmp_path, monkeypatch, module):
    modules = (module,)
    source = tmp_path / "shadow_installer.py"
    source.write_text("value = 1\n")
    monkeypatch.setattr(rl_dcp_recipe, "_RUNTIME_SOURCE_MODULES", modules)
    monkeypatch.setattr(
        rl_dcp_recipe.importlib, "import_module",
        lambda _name: SimpleNamespace(__file__=str(source)),
    )
    first = rl_dcp_recipe._runtime_source_closure_sha256()
    source.write_text("value = 2\n")
    second = rl_dcp_recipe._runtime_source_closure_sha256()
    assert first != second

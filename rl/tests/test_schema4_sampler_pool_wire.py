"""Pure config/bootstrap wire fixtures; prepared but never executed for C4."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "rl/src"), str(ROOT / "model/src")]

from yuformer_rl.schema4_sampler_pool import (  # noqa: E402
    Schema4SamplerPoolConfig, WorkerFactoryPin, _decode_worker_bootstrap,
    _encode_worker_bootstrap, build_schema4_sampler_pool,
)
from yuformer_rl.durable_rollouts import canonical  # noqa: E402

FACTORY_SHA256 = "3cb948ebc4517716de0ed1022cf3a52c72608450af36997801c11e2ecd110026"


def _typed_config():
    pins = {
        "journal_factory": WorkerFactoryPin("schema4_sampler_test_factories:worker_journal_factory", FACTORY_SHA256),
        "model_factory": WorkerFactoryPin("schema4_sampler_test_factories:worker_model_factory", FACTORY_SHA256),
        "prompt_resolver": WorkerFactoryPin("schema4_sampler_test_factories:prompt_resolver", FACTORY_SHA256),
        "reward_function": WorkerFactoryPin("schema4_sampler_test_factories:reward_function", FACTORY_SHA256),
    }
    journal_open = {"directory": "/tmp/schema4-pool-fixture/journal",
        "run_sha256": "1" * 64, "checkpoint_contract_sha256": "2" * 64,
        "workers": ["worker-0"]}
    model = {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_layers": 1, "num_heads": 4, "num_kv_heads": 2, "max_seq_len": 16,
        "window_size": 4, "attention_every": 1, "rope_percent": 0.5,
        "qk_norm": True, "attention_output_gate": True, "tie_word_embeddings": True}
    return Schema4SamplerPoolConfig(
        worker_ids=("worker-0",), journal_factory=pins["journal_factory"],
        model_factory=pins["model_factory"], prompt_resolver=pins["prompt_resolver"],
        reward_function=pins["reward_function"],
        worker_journal_config_json=canonical(journal_open).decode(),
        model_config_json=canonical(model).decode(),
        group_size=2, max_new_tokens=2, eos_token_id=0,
        sampler_max_group_size=2, sampler_max_prompt_tokens=8,
        sampler_max_new_tokens=2, sampler_max_group_action_tokens=8,
        sampler_max_estimated_kv_bytes=1 << 20,
        sampler_max_output_buffer_bytes=1 << 20,
    )


def test_typed_pool_config_factory_round_trip_preserves_nested_configs():
    config = _typed_config()
    encoded = canonical(config.identity_dict()).decode()
    rebuilt = build_schema4_sampler_pool(encoded)
    assert rebuilt.config.identity_dict() == config.identity_dict()
    assert rebuilt.config.sha256 == config.sha256
    assert rebuilt._processes == {}  # parse/build is lazy and starts no child


def test_spawn_bootstrap_round_trip_keeps_journal_and_model_shapes_exact():
    config = _typed_config()
    expected_journal = {
        "schema_version": 4, "workers": ["worker-0"],
        "model_config_sha256": "4" * 64,
    }
    raw = _encode_worker_bootstrap(config, expected_journal_config=expected_journal,
        worker_id="worker-0", worker_incarnation="incarnation-A")
    decoded = _decode_worker_bootstrap(raw)
    assert decoded["worker_journal_config"] == json.loads(config.worker_journal_config_json)
    assert decoded["model_config"] == json.loads(config.model_config_json)
    assert decoded["expected_journal_config"] == expected_journal
    assert decoded["recipe_sha256"] == config.sha256
    assert _encode_worker_bootstrap(config, expected_journal_config=expected_journal,
        worker_id="worker-0", worker_incarnation="incarnation-A") == raw


@pytest.mark.parametrize("mutation", ["extra", "wrong-worker", "digest"])
def test_spawn_bootstrap_rejects_schema_or_identity_mutation(mutation):
    config = _typed_config()
    raw = _encode_worker_bootstrap(config, expected_journal_config={"schema_version": 4},
        worker_id="worker-0", worker_incarnation="incarnation-A")
    body = json.loads(raw)
    if mutation == "extra":
        body["unbound"] = "x"
    elif mutation == "wrong-worker":
        body["worker_id"] = "worker-1"
    else:
        body["recipe_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="schema|digest|typed field"):
        _decode_worker_bootstrap(canonical(body))

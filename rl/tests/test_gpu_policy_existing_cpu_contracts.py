"""Unrun synthetic contract tests for the isolated full-profile sampler factory."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from yuformer_rl_ext.full152_gpu_sampler import _model_namespace, _validate_factory_spec, _worker_compatible_local_digest, bf16_generation_callable, gpu_worker_model_factory
from yuformer_rl.schema4_sampler_worker import _prefixed_weight_digest


class _Properties:
    def __init__(self, dtype):
        self.dtype = dtype


class _Entry:
    def __init__(self, shape, dtype=torch.float32):
        self.size = shape
        self.properties = _Properties(dtype)


class _Metadata:
    def __init__(self, entries):
        self.state_dict_metadata = entries


class GpuSamplerContractTests(unittest.TestCase):
    def setUp(self):
        self.target = {
            "embed_tokens.weight": torch.zeros((3, 4), dtype=torch.float32),
            "layers.0.weight": torch.zeros((4, 4), dtype=torch.float32),
        }
        self.entries = {
            "core." + name: _Entry(tuple(value.shape))
            for name, value in self.target.items()
        }
        self.entries["optimizer.state.step"] = _Entry(())

    def test_complete_model_namespace_accepts_typed_optimizer_side_root(self):
        target = _model_namespace(self.target, _Metadata(self.entries), "core.")
        self.assertEqual(set(target), set(self.entries) - {"optimizer.state.step"})

    def test_missing_model_key_refused(self):
        bad = dict(self.entries)
        bad.pop("core.layers.0.weight")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            _model_namespace(self.target, _Metadata(bad), "core.")

    def test_wrong_shape_and_dtype_refused(self):
        for item in (_Entry((4, 3)), _Entry((4, 4), torch.bfloat16)):
            bad = dict(self.entries)
            bad["core.layers.0.weight"] = item
            with self.assertRaisesRegex(ValueError, "geometry/dtype"):
                _model_namespace(self.target, _Metadata(bad), "core.")

    def test_extra_actor_tensor_and_unknown_root_refused(self):
        bad_actor = dict(self.entries)
        bad_actor["core.layers.1.weight"] = _Entry((4, 4))
        with self.assertRaisesRegex(ValueError, "extra actor"):
            _model_namespace(self.target, _Metadata(bad_actor), "core.")
        bad_root = dict(self.entries)
        bad_root["unreviewed.extra"] = _Entry(())
        with self.assertRaisesRegex(ValueError, "unknown root"):
            _model_namespace(self.target, _Metadata(bad_root), "core.")

    def test_serialized_spawn_spec_is_explicit_and_exact(self):
        import yuformer_rl.tensor_cached_sampler as cached
        import yuformer_rl_ext.rl_dcp_recipe as recipe
        semantic = "a" * 64
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg = root / "model.yaml"
            cfg.write_text("fixture", encoding="utf-8")
            parent = root / "parent-dcp"
            parent.mkdir()
            spec = {
                "schema": "full152-gpu-sampler-factory-spec-v1",
                "model_config": {"hidden_size": 16},
                "semantic_sha256": semantic,
                "initial_actor_sha256": "b" * 64,
                "parent_checkpoint_path": str(parent),
                "preset": "supported-16k",
                "model_config_path": str(cfg),
            }
            with patch.object(recipe, "ModelConfig", side_effect=lambda **kw: kw), \
                 patch.object(cached, "model_config_sha256", return_value=semantic):
                observed = _validate_factory_spec(spec)
                self.assertEqual(observed[0], spec["model_config"])
                self.assertEqual(observed[1], semantic)
                bad = dict(spec, unexpected="must reject")
                with self.assertRaisesRegex(ValueError, "exact full-profile"):
                    _validate_factory_spec(bad)

    def test_worker_digest_parity_is_bounded_and_rank_local(self):
        state = {
            "embed_tokens.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "layers.0.weight": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)[:, ::2],
        }
        expected = _prefixed_weight_digest({"core." + key: value for key, value in state.items()})
        # The helper wrapper must not join the 8-rank world from rank zero.
        with patch("torch.distributed.all_gather_object", side_effect=AssertionError("collective forbidden")):
            observed = _worker_compatible_local_digest(state, max_block_bytes=8)
        self.assertEqual(observed, expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA numeric parity draft")
    def test_cached_sampler_sample_logprobs_match_native_rl_actor(self):
        """Compare the real cached sampler against the native actor on tiny SDPA weights."""
        import yaml
        from yuformer_model.config import ModelConfig
        from yuformer_model.model import YuFormerModel
        from yuformer_rl_ext.actor import RLTitanActor
        from yuformer_rl.tensor_cached_sampler import (
            PolicyHead, SamplerLimits, TensorCachedSampler, WorkerBinding, model_config_sha256,
        )
        from yuformer_rl_ext.full152_gpu_sampler import generate_group_with_bf16_autocast

        tiny = {
            "vocab_size": 64, "hidden_size": 64, "intermediate_size": 128,
            "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
            "max_seq_len": 16, "window_size": 4, "attention_every": 2,
            "rope_every": 1, "qk_norm": True, "attention_output_gate": True,
            "tie_word_embeddings": True, "attn_impl": "sdpa",
        }
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "tiny.yaml"
            config_path.write_text(yaml.safe_dump({"presets": {"tiny": tiny}}), encoding="utf-8")
            config = ModelConfig.from_preset("tiny", config_path)
            raw = YuFormerModel(config).to("cuda:0").eval()
            actor = RLTitanActor(RLTitanActor.Config(
                preset="tiny", config_path=str(config_path), sdpa_backend="auto",
                logprob_chunk_tokens=16, checkpoint_projection=False,
            )).to("cuda:0").eval()
            actor.core.load_state_dict(raw.state_dict(), strict=True)
            actor.eval()
            actor_state = {"core." + key: value for key, value in raw.state_dict().items()}
            actor_sha = _prefixed_weight_digest(actor_state)
            config_sha = model_config_sha256(raw)
            binding = WorkerBinding("gpu-test", "incarnation-test", 0)
            sampler = TensorCachedSampler(raw, binding=binding, limits=SamplerLimits(
                max_group_size=2, max_prompt_tokens=8, max_new_tokens=2,
                max_group_action_tokens=4, max_estimated_kv_bytes=1 << 20,
                max_output_buffer_bytes=1 << 20,
            ))
            head = PolicyHead("run-test", "trainer-test", 0, 0, actor_sha, config_sha)
            sampler.activate_after_install(
                head, worker_binding=WorkerBinding("gpu-test", "incarnation-test", 1),
                observed_weight_sha256=actor_sha,
            )
            prompt = torch.tensor([1, 2, 3], dtype=torch.int64)
            original_generate = sampler.generate_group
            guard_calls = []
            wrapped_generate = bf16_generation_callable(
                sampler, original_generate, context_guard=lambda: guard_calls.append("checked"),
            )
            group = wrapped_generate(
                task_id="task-test", prompt_id="prompt-test", sampling_seed=91,
                prompt_ids=prompt, group_size=2, max_new_tokens=2, eos_token_id=0,
                expected_head_sha256=head.digest,
            )
            self.assertEqual(guard_calls, ["checked", "checked"])
            errors = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for member in group.members:
                    full = torch.tensor([[*prompt.tolist(), *member.response_ids]],
                                        dtype=torch.long, device="cuda:0")
                    inputs = full[:, :-1]
                    targets = full[:, 1:].clone()
                    response_mask = torch.tensor(
                        [[False] * (prompt.numel() - 1) + [True] * len(member.response_ids)],
                        dtype=torch.bool, device="cuda:0")
                    actual = actor(
                        inputs, next_token_ids=targets, response_mask=response_mask,
                        attention_mask=torch.ones_like(inputs, dtype=torch.bool),
                    )[response_mask].float().cpu().tolist()
                    errors.extend(abs(a - b) for a, b in zip(member.behavior_logprobs, actual, strict=True))
            self.assertTrue(errors)
            max_abs = max(errors)
            mean_abs = sum(errors) / len(errors)
            print(json.dumps({"synthetic": True, "tokens": len(errors),
                              "max_abs_logp_error": max_abs, "mean_abs_logp_error": mean_abs}))
            # Numeric bound is predeclared; Root must run this before using the sampler.
            self.assertLessEqual(max_abs, 0.05)
            self.assertLessEqual(mean_abs, 0.01)


if __name__ == "__main__":
    unittest.main()

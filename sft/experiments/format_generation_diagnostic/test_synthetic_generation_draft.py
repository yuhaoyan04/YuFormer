"""Source-only stdlib tests; Root must run them in its authorized environment."""
import unittest

from run_sft_synthetic_generation_arm import (
    EXPECTED_PARAMS,
    SCHEMA,
    grade,
    local_rank_from_env,
    make_cases,
    model_only_checkpoint_state,
    validate_plan,
)


class SyntheticRosterTests(unittest.TestCase):
    def test_seed_zero_is_stable_and_covers_four_formats(self):
        first = make_cases(0)
        second = make_cases(0)
        self.assertEqual(first, second)
        self.assertEqual(len(first["cases"]), 64)
        self.assertEqual({c["style"] for c in first["cases"]},
                         {"integer", "result_line", "json", "tagged"})
        self.assertTrue(all(len(c["messages"]) == 2 and c["messages"][-1]["role"] == "user"
                            for c in first["cases"]))

    def test_grader_exactness_and_malformed_outputs(self):
        self.assertEqual(grade("integer", "42"), (True, "42"))
        self.assertEqual(grade("result_line", "Result: -7"), (True, "-7"))
        self.assertEqual(grade("json", '{"answer":12}'), (True, "12"))
        self.assertEqual(grade("tagged", "<answer>0</answer>"), (True, "0"))
        self.assertEqual(grade("integer", "The answer is 42"), (False, None))
        self.assertEqual(grade("result_line", "Result: 42."), (False, None))
        self.assertEqual(grade("json", '{"answer":12,"extra":0}'), (False, None))
        self.assertEqual(grade("tagged", "<answer>2</answer> trailing"), (False, None))
        self.assertEqual(grade("json", '{"answer":1,"answer":12}'), (False, None))
        with self.assertRaises(ValueError):
            grade("unknown", "42")

    def test_plan_is_single_arm_and_fixed_horizon(self):
        plan = {
            "schema": SCHEMA, "arm": "baseline", "pair_id": "pair-placeholder",
            "out_parent": "/root-node-output", "run_name": "fresh-baseline",
            "preset": "pinned", "model_config": "/model.yaml", "model_config_sha256": "a" * 64,
            "tokenizer": "/tokenizer.json", "tokenizer_sha256": "b" * 64,
            "checkpoint": "/base-dcp", "checkpoint_metadata_sha256": "c" * 64,
            "base_model_metadata_sha256": "c" * 64,
            "checkpoint_kind": "base_model_only", "worker_sha256": "d" * 64,
            "seed": 0, "case_count": 64, "max_new_tokens": 64,
            "seq_len": 4096, "parameter_count": EXPECTED_PARAMS,
        }
        validate_plan(plan)
        for update in (
            {"arm": "sft"}, {"checkpoint_kind": "sft_model_weights_only"},
            {"seed": 1}, {"seed": False}, {"seq_len": 4096.0}, {"max_new_tokens": 256}, {"parameter_count": 1},
        ):
            bad = dict(plan); bad.update(update)
            with self.assertRaises(ValueError):
                validate_plan(bad)

    def test_torchrun_rank_contract_uses_all_visible_devices(self):
        self.assertEqual(local_rank_from_env({"LOCAL_RANK": "5", "RANK": "5", "WORLD_SIZE": "8"}),
                         (5, 5, 8))
        for env in ({}, {"LOCAL_RANK": "8", "RANK": "0", "WORLD_SIZE": "8"},
                    {"LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "1"}):
            with self.assertRaises(ValueError):
                local_rank_from_env(env)

    def test_model_only_checkpoint_view_is_flat(self):
        class Model:
            def state_dict(self):
                return {"core.embed_tokens.weight": object()}

        state = model_only_checkpoint_state(Model())
        self.assertEqual(set(state), {"core.embed_tokens.weight"})


if __name__ == "__main__":
    unittest.main()

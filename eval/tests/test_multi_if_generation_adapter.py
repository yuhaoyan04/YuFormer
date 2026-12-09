"""Synthetic-only tests. No CSV, model, API, or official grader is used."""
import os
import tempfile
import unittest
from pathlib import Path

from yuformer_eval import multi_if_generation_adapter as adapter


def pin(ch):
    return ch * 64


def publish_once(partial: Path, destination: Path) -> str:
    """Serial fixture publisher only; production integration must use project protocol."""
    if destination.exists():
        raise FileExistsError(destination)
    os.link(partial, destination, follow_symlinks=False)
    partial.unlink()
    return "hardlink"


def fixture_case():
    prompts = ["synthetic prompt one", "synthetic prompt two", "synthetic prompt three"]
    case = {"source_key": "fixture-01", "language": "zh", "turns": [
        {"turn": i, "prompt": prompt, "instruction_count": 1, "worst_case_input_tokens": 20}
        for i, prompt in enumerate(prompts, 1)
    ]}
    manifest = adapter.freeze_case_manifest("fixture-revision", [case])
    case_id = manifest["cases"][0]["case_id"]
    decoding = {"method": "greedy", "do_sample": False, "temperature": 0,
                "top_p": 1, "top_k": 0, "repetition_penalty": 1,
                "stop_token_ids": [2]}
    budget = {"context_tokens": 40, "per_turn_output_tokens": [8, 8, 8],
              "max_case_output_tokens": 24}
    binding = adapter.create_run_binding(
        manifest, cohort_name="fixture-zh-turn3", cohort_language="zh", required_turn=3,
        case_ids=[case_id], model_checkpoint_sha256=pin("a"), tokenizer_sha256=pin("b"),
        chat_template_sha256=pin("c"), renderer_sha256=pin("d"), decoder_sha256=pin("e"),
        grader_bundle_sha256=pin("f"), token_counter_sha256=pin("7"),
        decoding=decoding, seed_list=[7], budget=budget)
    return manifest, case_id, prompts, binding


class AdapterSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.manifest, self.case_id, self.prompts, self.binding = fixture_case()

    def store(self, binding=None, subdir="journal"):
        return adapter.TurnStore(Path(self.tmp.name) / subdir, binding or self.binding, publish_once)

    @staticmethod
    def generator(request):
        return {"text": f"synthetic answer {request['turn']}", "token_ids": [10],
                "token_count": 1, "finish_reason": "eos"}

    @staticmethod
    def token_counter(messages):
        return 12 + len(messages)

    def run_case(self, store, generator=None, token_counter=None, binding=None, seed=7):
        return adapter.run_case(
            self.manifest, {self.case_id: self.prompts}, binding or self.binding,
            store, seed, generator or self.generator, token_counter or self.token_counter,
            token_counter_sha256=pin("7"))

    def grader_result(self, record, *, passed=True):
        return {"status": "OK", "turn_record_sha256": record["record_sha256"],
                "response_sha256": adapter.response_sha256(record),
                "instruction_results": [passed], "prompt_level_strict": passed}

    def score(self, record, binding=None, result=None):
        selected = binding or self.binding
        return adapter.adapt_grader_result(
            record, result if result is not None else self.grader_result(record),
            manifest=self.manifest, binding=selected, grader_sha256=pin("f"))

    def endpoint(self, score, binding=None):
        selected = binding or self.binding
        expected = [(self.case_id, seed, 3) for seed in selected["common"]["seed_list"]]
        return adapter.aggregate_fixed_endpoint(
            expected, score if isinstance(score, list) else [score], manifest=self.manifest,
            binding=selected, grader_sha256=pin("f"))

    def test_own_history_and_idempotent_resume(self):
        store = self.store()
        seen = []
        def generate(request):
            seen.append(request)
            return self.generator(request)
        first = self.run_case(store, generate)
        self.assertEqual([row["status"] for row in first], [adapter.GENERATION_OK] * 3)
        self.assertEqual(seen[1]["messages"], [
            {"role": "user", "content": self.prompts[0]},
            {"role": "assistant", "content": "synthetic answer 1"},
            {"role": "user", "content": self.prompts[1]},
        ])
        second = self.run_case(store, generate)
        self.assertEqual(first, second)
        self.assertEqual(len(seen), 3)
        endpoint = self.endpoint(self.score(first[2]))
        self.assertEqual((endpoint["expected_n"], endpoint["scoreable_n"], endpoint["prompt_passes"]), (1, 1, 1))

    def test_turn_store_owns_immutable_binding_snapshot(self):
        store = self.store()
        original_store_binding = adapter._deep_thaw(store.binding)
        original_store_identity = store.binding["run_identity_sha256"]
        original_file = store.binding_path.read_bytes()
        original_persisted = store._load_file(store.binding_path)

        # Mutate and re-seal the caller-owned dictionary as a different run.
        self.binding["model_role"]["model_checkpoint_sha256"] = pin("9")
        self.binding["run_identity_sha256"] = adapter.sha256_json({
            "common_contract_sha256": self.binding["common_contract_sha256"],
            "model_role": self.binding["model_role"],
        })

        self.assertNotEqual(self.binding["run_identity_sha256"], original_store_identity)
        self.assertEqual(store.binding["run_identity_sha256"], original_store_identity)
        self.assertEqual(adapter._deep_thaw(store.binding), original_store_binding)
        self.assertEqual(store._load_file(store.binding_path), original_persisted)
        self.assertEqual(store.binding_path.read_bytes(), original_file)
        with self.assertRaises(TypeError):
            store.binding["model_role"]["model_checkpoint_sha256"] = pin("8")

    def test_generic_run_rejects_wrong_run_store_before_generator(self):
        wrong_binding = adapter._deep_thaw(self.binding)
        wrong_binding["model_role"]["model_checkpoint_sha256"] = pin("9")
        wrong_binding["run_identity_sha256"] = adapter.sha256_json({
            "common_contract_sha256": wrong_binding["common_contract_sha256"],
            "model_role": wrong_binding["model_role"],
        })
        self.assertTrue(adapter._valid_run_binding(wrong_binding))
        wrong_store = self.store(wrong_binding, subdir="wrong-run")
        calls = []

        def generate(request):
            calls.append(request)
            return self.generator(request)

        with self.assertRaisesRegex(adapter.AdapterError, "E_RUN_STORE_BINDING_MISMATCH"):
            self.run_case(wrong_store, generate)
        self.assertEqual(calls, [])

    def test_infrastructure_failure_is_never_answer_text(self):
        calls = []
        def generate(request):
            calls.append(request)
            raise adapter.GenerationInfrastructureError("E_BACKEND_DOWN")
        records = self.run_case(self.store(), generate)
        self.assertEqual(len(calls), 1)
        self.assertEqual(records[0]["status"], adapter.GENERATION_FAILURE)
        self.assertIsNone(records[0]["response_text"])
        self.assertEqual(records[1]["status"], adapter.GENERATION_BLOCKED)
        scores = [self.score(record) for record in records]
        # Only the bound target endpoint is expected; failures do not reduce its denominator.
        endpoint = self.endpoint(scores[2])
        self.assertEqual((endpoint["expected_n"], endpoint["scoreable_n"]), (1, 0))

    def test_changed_recovered_turn_cannot_satisfy_later_checkpoint(self):
        store = self.store()
        self.run_case(store)
        store._turn_path(self.case_id, 7, 2).unlink()
        def changed(request):
            return {"text": "another synthetic answer", "token_ids": [11],
                    "token_count": 1, "finish_reason": "eos"}
        with self.assertRaises(adapter.AdapterError):
            self.run_case(store, changed)

    def test_resume_recounts_tokens_and_requires_counter_source_pin(self):
        store = self.store()
        self.run_case(store)
        with self.assertRaises(adapter.AdapterError):
            adapter.run_case(self.manifest, {self.case_id: self.prompts}, self.binding,
                             store, 7, self.generator, lambda messages: self.token_counter(messages) + 1,
                             token_counter_sha256=pin("7"))
        with self.assertRaises(adapter.AdapterError):
            adapter.run_case(self.manifest, {self.case_id: self.prompts}, self.binding,
                             store, 7, self.generator, self.token_counter,
                             token_counter_sha256=pin("8"))

    def test_pairing_keeps_checkpoint_role_separate_but_pins_counter(self):
        common = self.binding["common"]
        other = adapter.create_run_binding(
            self.manifest, cohort_name=common["cohort_name"],
            cohort_language=common["cohort_language"], required_turn=common["required_turn"],
            case_ids=common["case_ids"], model_checkpoint_sha256=pin("9"),
            tokenizer_sha256=common["tokenizer_sha256"],
            chat_template_sha256=common["chat_template_sha256"],
            renderer_sha256=common["renderer_sha256"], decoder_sha256=common["decoder_sha256"],
            grader_bundle_sha256=common["grader_bundle_sha256"],
            token_counter_sha256=common["token_counter_sha256"], decoding=common["decoding"],
            seed_list=common["seed_list"], budget=common["budget"])
        adapter.assert_paired_bindings(self.binding, other)
        changed = adapter.create_run_binding(
            self.manifest, cohort_name=common["cohort_name"],
            cohort_language=common["cohort_language"], required_turn=common["required_turn"],
            case_ids=common["case_ids"], model_checkpoint_sha256=pin("9"),
            tokenizer_sha256=common["tokenizer_sha256"],
            chat_template_sha256=common["chat_template_sha256"],
            renderer_sha256=common["renderer_sha256"], decoder_sha256=common["decoder_sha256"],
            grader_bundle_sha256=common["grader_bundle_sha256"],
            token_counter_sha256=pin("8"), decoding=common["decoding"],
            seed_list=common["seed_list"], budget=common["budget"])
        with self.assertRaises(adapter.AdapterError):
            adapter.assert_paired_bindings(self.binding, changed)

    def test_scorer_cannot_be_reassociated_with_another_response(self):
        record = self.run_case(self.store())[2]
        swapped = dict(record)
        swapped.update(response_text="different synthetic response", token_ids=[99], output_token_count=1)
        swapped = adapter._sealed(swapped)
        grader = self.grader_result(swapped)
        with self.assertRaises(adapter.AdapterError):
            self.score(record, result=grader)
        good = self.score(record)
        self.assertEqual(good["response_sha256"], adapter.response_sha256(record))
        self.assertEqual(good["generation_record_sha256"], record["record_sha256"])

    def test_endpoint_rejects_other_run_or_grader_mixture(self):
        record = self.run_case(self.store())[2]
        score = self.score(record)
        altered = adapter._sealed(dict(score, run_identity_sha256=pin("9")))
        with self.assertRaises(adapter.AdapterError):
            self.endpoint(altered)
        with self.assertRaises(adapter.AdapterError):
            adapter.aggregate_fixed_endpoint(
                [(self.case_id, 7, 3)], [score], manifest=self.manifest,
                binding=self.binding, grader_sha256=pin("9"))

    def test_endpoint_binds_scored_cardinality_to_frozen_manifest(self):
        record = self.run_case(self.store())[2]
        score = self.score(record)
        score = adapter._sealed({**score, "instruction_results": [True, False],
                                  "prompt_level_strict": False})
        with self.assertRaises(adapter.AdapterError):
            self.endpoint(score)

    def test_score_tampering_and_self_consistent_wrong_manifest_metadata_are_rejected(self):
        record = self.run_case(self.store())[2]
        score = self.score(record)
        for field, value in (("prompt_level_strict", False),
                             ("prompt_sha256", pin("8")),
                             ("language", "en")):
            tampered = dict(score, **{field: value})
            with self.subTest(field=field, resealed=False):
                with self.assertRaises(adapter.AdapterError):
                    self.endpoint(tampered)
            resealed = adapter._sealed(tampered)
            with self.subTest(field=field, resealed=True):
                with self.assertRaises(adapter.AdapterError):
                    self.endpoint(resealed)

    def test_prior_chain_mutation_and_symlink_store_are_rejected(self):
        store = self.store()
        self.run_case(store)
        turn2 = store._turn_path(self.case_id, 7, 2)
        value = store._load_file(turn2)
        value["prior_turn_record_sha256"] = [pin("0")]
        turn2.write_bytes(adapter.canonical_bytes(adapter._sealed(value)))
        with self.assertRaises(adapter.AdapterError):
            self.run_case(store)
        real = Path(self.tmp.name) / "real-directory"
        real.mkdir()
        symlink = Path(self.tmp.name) / "journal-link"
        symlink.symlink_to(real, target_is_directory=True)
        with self.assertRaises(adapter.AdapterError):
            adapter.TurnStore(symlink, self.binding, publish_once)

    def test_missing_or_extra_endpoint_rows_fail_closed(self):
        record = self.run_case(self.store())[2]
        score = self.score(record)
        with self.assertRaises(adapter.AdapterError):
            self.endpoint([])
        with self.assertRaises(adapter.AdapterError):
            adapter.aggregate_fixed_endpoint(
                [(self.case_id, 7, 3), (self.case_id, 8, 3)], [score],
                manifest=self.manifest, binding=self.binding, grader_sha256=pin("f"))

    def test_invalid_scorer_cardinality_is_unscorable_not_success(self):
        record = self.run_case(self.store())[2]
        bad = self.grader_result(record)
        bad["instruction_results"] = []
        score = self.score(record, result=bad)
        self.assertEqual(score["status"], adapter.SCORE_INVALID)
        self.assertIsNone(score["prompt_level_strict"])
        endpoint = self.endpoint(score)
        self.assertEqual((endpoint["expected_n"], endpoint["scoreable_n"]), (1, 0))

    def test_prepared_run_matches_generic_records_scores_and_endpoint_hashes(self):
        generic_records = self.run_case(self.store(subdir="generic"))
        generic_scores = [self.score(generic_records[2])]
        generic_endpoint = self.endpoint(generic_scores)

        prepared = adapter.prepare_run(self.manifest, self.binding)
        prepared_store = prepared.new_store(Path(self.tmp.name) / "prepared", publish_once)
        prepared_records = prepared.run_case(
            self.case_id, self.prompts, prepared_store, 7, self.generator, self.token_counter,
            token_counter_sha256=pin("7"))
        prepared_scores = [prepared.adapt_grader_result(
            prepared_records[2], self.grader_result(prepared_records[2]))]
        prepared_endpoint = prepared.aggregate_fixed_endpoint(
            [(self.case_id, 7, 3)], prepared_scores)
        self.assertEqual(generic_records, prepared_records)
        self.assertEqual(generic_scores, prepared_scores)
        self.assertEqual(generic_endpoint, prepared_endpoint)

    def test_prepared_snapshot_is_owned_and_wrong_case_seed_or_store_rejected(self):
        prepared = adapter.prepare_run(self.manifest, self.binding)
        other = adapter.prepare_run(self.manifest, self.binding)
        store = prepared.new_store(Path(self.tmp.name) / "prepared-store", publish_once)
        other_store = other.new_store(Path(self.tmp.name) / "other-store", publish_once)
        old_manifest_sha = prepared.manifest_sha256
        old_run_id = prepared.run_identity_sha256

        # Mutate the caller-owned originals after preparation; prepared semantics stay frozen.
        self.manifest["cases"][0]["language"] = "en"
        self.binding["common"]["case_ids"].clear()
        self.binding["model_role"]["model_checkpoint_sha256"] = pin("9")
        self.assertEqual(prepared.manifest_sha256, old_manifest_sha)
        self.assertEqual(prepared.run_identity_sha256, old_run_id)
        records = prepared.run_case(self.case_id, self.prompts, store, 7,
                                    self.generator, self.token_counter,
                                    token_counter_sha256=pin("7"))
        self.assertEqual(len(records), 3)
        with self.assertRaises(adapter.AdapterError):
            prepared.run_case(pin("8"), self.prompts, store, 7,
                              self.generator, self.token_counter, token_counter_sha256=pin("7"))
        with self.assertRaises(adapter.AdapterError):
            prepared.run_case(self.case_id, self.prompts, store, 8,
                              self.generator, self.token_counter, token_counter_sha256=pin("7"))
        with self.assertRaises(adapter.AdapterError):
            prepared.run_case(self.case_id, self.prompts, other_store, 7,
                              self.generator, self.token_counter, token_counter_sha256=pin("7"))
        with self.assertRaises(adapter.AdapterError):
            prepared.run_case(self.case_id, ["wrong prompt", *self.prompts[1:]], store, 7,
                              self.generator, self.token_counter, token_counter_sha256=pin("7"))


if __name__ == "__main__":
    unittest.main()

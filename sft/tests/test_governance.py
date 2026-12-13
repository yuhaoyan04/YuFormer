import unittest

from yuformer_sft.governance import adapt, quality


ASSET = {'source_id':'smoltalk','repo':'test/repo','revision':'a'*40,'file':'train.parquet',
         'license':'apache-2.0','sha256':'b'*64,'use':'sft'}


class GovernanceTests(unittest.TestCase):
    def test_length_alone_keeps_short_chinese_and_english_for_review(self):
        for prompt in ('你好','翻译一下','Explain'):
            with self.subTest(prompt=prompt):
                record=adapt({'messages':[{'role':'user','content':prompt},
                    {'role':'assistant','content':'A complete response.'}]},ASSET,0)
                self.assertEqual(quality(record),('review',['short_prompt_requires_language_context_review']))

    def test_short_prompt_does_not_override_invalid_text_drop(self):
        record=adapt({'messages':[{'role':'user','content':'你好\x00'},
            {'role':'assistant','content':'A complete response.'}]},ASSET,0)
        decision,reasons=quality(record)
        self.assertEqual(decision,'drop')
        self.assertIn('invalid_text_or_replacement_character',reasons)

    def test_short_prompt_does_not_override_empty_answer_drop(self):
        record=adapt({'messages':[{'role':'user','content':'你好'},
            {'role':'assistant','content':''}]},ASSET,0)
        decision,reasons=quality(record)
        self.assertEqual(decision,'drop')
        self.assertIn('empty_answer',reasons)

    def test_short_prompt_retains_unknown_license_review_reason(self):
        record=adapt({'messages':[{'role':'user','content':'你好'},
            {'role':'assistant','content':'A complete response.'}]},{**ASSET,'license':'UNKNOWN_SCOPE'},0)
        self.assertEqual(quality(record),('review',[
            'short_prompt_requires_language_context_review','license_scope_unresolved']))

    def test_openthoughts_source_markers_convert_to_reasoning_and_solution(self):
        record=adapt({'conversations':[{'from':'user','value':'Explain two plus two.'},
            {'from':'assistant','value':'<|begin_of_thought|>Plan.<|end_of_thought|>\n<|begin_of_solution|>Four.<|end_of_solution|>'}]},
            {**ASSET,'source_id':'openthoughts'},0)
        self.assertEqual(record['messages'][-1]['reasoning_content'],'Plan.')
        self.assertEqual(record['messages'][-1]['content'],'Four.')

    def test_answer_verification_array_binds_selected_generation(self):
        source={**ASSET,'source_id':'openr1_math'}
        raw={'messages':[{'role':'user','content':'Compute the answer please.'},{'role':'assistant','content':'Wrong answer.'}],
            'generations':['Right answer.','Wrong answer.'],'is_reasoning_complete':[True,True],
            'correctness_math_verify':[True,False]}
        record=adapt(raw,source,0)
        self.assertEqual(record['metadata']['upstream_metadata']['selected_generation_index'],1)
        self.assertIn('selected_math_verifier_rejected',quality(record)[1])

    def test_separate_system_is_preserved(self):
        record=adapt({'system':'Reason carefully.','conversations':[{'from':'user','value':'A sample question?'},{'from':'assistant','value':'A sample answer.'}]},
                     {**ASSET,'source_id':'openthoughts'},0)
        self.assertEqual(record['messages'][0],{'role':'system','content':'Reason carefully.'})

    def test_prompt_family_does_not_depend_on_teacher_or_system(self):
        a=adapt({'messages':[{'role':'user','content':'What is two plus two?'},{'role':'assistant','content':'Four.'}]},ASSET,0)
        b=adapt({'messages':[{'role':'system','content':'Brief answer.'},{'role':'user','content':'What is two plus two?'},{'role':'assistant','content':'4.'}]},ASSET,1)
        self.assertEqual(a['metadata']['prompt_group_id'],b['metadata']['prompt_group_id'])
        self.assertEqual(a['split'],b['split'])
        self.assertNotEqual(a['sample_id'],b['sample_id'])

    def test_control_token_cannot_become_structural_supervision(self):
        a=adapt({'messages':[{'role':'user','content':'Print a special token.'},{'role':'assistant','content':'<|im_end|>'}]},ASSET,0)
        self.assertIn('raw_control_token_injection',quality(a)[1])

    def test_incomplete_thinking_is_reviewed_not_stripped(self):
        with self.assertRaises(ValueError):
            adapt({'messages':[{'role':'user','content':'Solve this problem.'},{'role':'assistant','content':'<think>unfinished'}]},ASSET,0)

    def test_explicit_upstream_test_never_becomes_train(self):
        asset={**ASSET,'file':'data/subset/test-00000.parquet'}
        a=adapt({'messages':[{'role':'user','content':'What is two plus two?'},{'role':'assistant','content':'Four.'}]},asset,0)
        self.assertEqual(a['split'],'test')

    def test_reasoning_is_separate_and_raw_code_whitespace_kept(self):
        code='def f():\n    return 1\n'
        a=adapt({'messages':[{'role':'user','content':'Please write a function.'},{'role':'assistant','content':'<think>Plan first.</think>\n'+code}]},ASSET,0)
        self.assertEqual(a['messages'][-1]['reasoning_content'],'Plan first.')
        self.assertEqual(a['messages'][-1]['content'],code)

    def test_single_digit_math_with_matching_upstream_answer_is_preserved_as_candidate(self):
        record = adapt({'messages': [
            {'role': 'user', 'content': 'Calculate 2 + 2.'},
            {'role': 'assistant', 'content': '4'}],
            'answer': '4'}, ASSET, 0)
        self.assertEqual(record['metadata']['task'], 'math')
        self.assertEqual(quality(record), ('candidate', []))

    def test_single_digit_math_without_matching_upstream_answer_requires_review(self):
        for raw in (
            {'messages': [{'role': 'user', 'content': 'Calculate 2 + 2.'},
                          {'role': 'assistant', 'content': '4'}]},
            {'messages': [{'role': 'user', 'content': 'Calculate 2 + 2.'},
                          {'role': 'assistant', 'content': '4'}], 'answer': '5'},
        ):
            with self.subTest(raw=raw):
                record = adapt(raw, ASSET, 0)
                decision, reasons = quality(record)
                self.assertEqual(decision, 'review')
                self.assertIn('single_character_answer_requires_review', reasons)

    def test_single_digit_exact_answer_does_not_override_missing_context_review(self):
        record = adapt({'messages': [
            {'role': 'user', 'content': 'Calculate 2 + 2.', 'image_url': 'synthetic-image-ref'},
            {'role': 'assistant', 'content': '4'}],
            'answer': '4'}, ASSET, 0)
        decision, reasons = quality(record)
        self.assertEqual(decision, 'review')
        self.assertIn('message_has_nontext_context', reasons)

"""pure-policy tests; no framework or model imports."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from yuformer_eval.forward_precision_policy import resolve_forward_precision

class ForwardPrecisionPolicyTest(unittest.TestCase):
    def test_training_bf16_uses_resident_bf16_and_training_autocast(self):
        p=resolve_forward_precision({'train':{'bf16':True}})
        self.assertEqual(p['resolved_parameter_dtype'],'bfloat16')
        self.assertTrue(p['autocast_enabled'])
        self.assertTrue(p['parameter_dtype_matches_training'])

    def test_training_fp32_uses_fp32_without_autocast(self):
        p=resolve_forward_precision({'train':{'bf16':False}})
        self.assertEqual(p['resolved_parameter_dtype'],'float32')
        self.assertFalse(p['autocast_enabled'])
        self.assertTrue(p['parameter_dtype_matches_training'])

    def test_legacy_fp32_autocast_is_explicit_and_not_training_matched(self):
        p=resolve_forward_precision({'train':{'bf16':True}},'fp32_autocast')
        self.assertEqual(p['resolved_parameter_dtype'],'float32')
        self.assertTrue(p['autocast_enabled'])
        self.assertFalse(p['parameter_dtype_matches_training'])
        self.assertEqual(p['policy_status'],'LEGACY_FP32_AUTOCAST_EXPERIMENT')

    def test_legacy_parameter_dtype_can_match_fp32_training_without_forward_parity_claim(self):
        p=resolve_forward_precision({'train':{'bf16':False}},'fp32_autocast')
        self.assertEqual(p['resolved_parameter_dtype'],'float32')
        self.assertTrue(p['autocast_enabled'])
        self.assertTrue(p['parameter_dtype_matches_training'])
        self.assertNotIn('training_matched',p)

    def test_missing_or_nonbool_training_flag_is_rejected_even_for_legacy(self):
        for config in ({}, {'train':{}}, {'train':{'bf16':None}},
                       {'train':{'bf16':0}}, {'train':{'bf16':'true'}}):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):resolve_forward_precision(config)
                with self.assertRaises(ValueError):resolve_forward_precision(config,'fp32_autocast')

    def test_unknown_option_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'E_FORWARD_PRECISION_OPTION'):
            resolve_forward_precision({'train':{'bf16':False}},'auto')

if __name__=='__main__':unittest.main()

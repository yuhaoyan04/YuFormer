import unittest
import torch
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from yuformer_eval import forward_precision as c

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.a=torch.nn.Linear(3,3,bias=False);self.b=torch.nn.Linear(3,3,bias=False)
        self.b.weight=self.a.weight;self.register_buffer('rope',torch.tensor([0.17,0.37,0.73]),persistent=False)

class TestConversion(unittest.TestCase):
    def test_exact_rounding_alias_and_buffer_unchanged(self):
        m=Toy().eval();weights=torch.tensor([[1.003,0.997,1.013],[0.1234,-0.4321,0.3753],[2.01,-1.012,0.0091]])
        with torch.no_grad(): m.a.weight.copy_(weights)
        self.assertTrue(torch.any(weights != weights.to(torch.bfloat16).float()))
        expected=weights.to(torch.bfloat16);buffer=m.rope.clone();pointer=m.rope.data_ptr()
        proof=c.convert(torch,m,test_only_cpu=True)
        self.assertIs(m.a.weight,m.b.weight);self.assertTrue(torch.equal(m.a.weight,expected))
        self.assertEqual(m.rope.dtype,torch.float32);self.assertEqual(m.rope.data_ptr(),pointer)
        self.assertTrue(torch.equal(m.rope,buffer));self.assertTrue(proof['buffer_identity_unchanged'])
        self.assertEqual(proof['unique_parameter_elements'],9);self.assertEqual(proof['alias_groups'],[['a.weight','b.weight']])
    def test_cpu_refused_in_production(self):
        with self.assertRaisesRegex(ValueError,'DEVICE'):c.convert(torch,Toy().eval())
    def test_training_refused(self):
        with self.assertRaisesRegex(ValueError,'EVAL'):c.convert(torch,Toy(),test_only_cpu=True)
    def test_non_fp32_refused(self):
        with self.assertRaisesRegex(ValueError,'LAYOUT_DTYPE'):c.convert(torch,Toy().eval().bfloat16(),test_only_cpu=True)
    def test_separate_parameter_shared_storage_refused(self):
        m=Toy().eval();m.b.weight=torch.nn.Parameter(m.a.weight.detach())
        with self.assertRaisesRegex(ValueError,'SHARED_STORAGE'):c.convert(torch,m,test_only_cpu=True)

    def test_nan_and_infinity_source_refused(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            m=Toy().eval()
            with torch.no_grad(): m.a.weight[0,0]=value
            with self.assertRaisesRegex(ValueError,'NONFINITE_SOURCE'):
                c.convert(torch,m,test_only_cpu=True)
    def test_finite_float32_that_overflows_bf16_refused(self):
        m=Toy().eval()
        with torch.no_grad(): m.a.weight[0,0]=torch.finfo(torch.float32).max
        self.assertTrue(torch.isfinite(m.a.weight).all())
        with self.assertRaisesRegex(ValueError,'NONFINITE_CONVERTED'):
            c.convert(torch,m,test_only_cpu=True)

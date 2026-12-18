"""AST-only CLI/receipt contract checks; no evaluator is imported."""
import ast
import unittest
from pathlib import Path

SOURCE=Path(__file__).resolve().parents[1]/'scripts'/'evaluate_native_checkpoint.py'

class NativePrecisionCliContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tree=ast.parse(SOURCE.read_text(encoding='utf-8'))

    def test_precision_cli_option_is_explicit_and_forwarded(self):
        args=[n for n in ast.walk(self.tree) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument'
            and n.args and isinstance(n.args[0],ast.Constant)
            and n.args[0].value=='--forward-precision']
        self.assertEqual(len(args),1)
        self.assertEqual(ast.literal_eval(next(k.value for k in args[0].keywords if k.arg=='choices')),
            ['training','fp32_autocast'])
        evaluate=next(n for n in self.tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
        calls=[n for n in ast.walk(evaluate) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Name) and n.func.id=='NativeCheckpointEvaluator']
        self.assertEqual(len(calls),1)
        self.assertTrue(any(k.arg=='forward_precision' and ast.unparse(k.value)=='args.forward_precision'
                            for k in calls[0].keywords))

    def test_receipt_records_evaluator_precision_proof(self):
        evaluate=next(n for n in self.tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
        receipts=[n.value for n in ast.walk(evaluate) if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='receipt' for t in n.targets)
            and isinstance(n.value,ast.Dict)]
        self.assertEqual(len(receipts),1)
        fields={ast.literal_eval(k):v for k,v in zip(receipts[0].keys,receipts[0].values)
                if isinstance(k,ast.Constant) and isinstance(k.value,str)}
        self.assertIn('forward_precision_proof',fields)
        self.assertEqual(ast.unparse(fields['forward_precision_proof']),
            'evaluator.forward_precision_proof')

    def test_helper_and_policy_are_added_to_source_pins(self):
        constants={n.value for n in ast.walk(self.tree) if isinstance(n,ast.Constant)
            and isinstance(n.value,str)}
        source_names={Path(value).name for value in constants}
        self.assertIn('forward_precision.py',source_names)
        self.assertIn('forward_precision_policy.py',source_names)
        evaluate=next(n for n in self.tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
        pin_loops=[n for n in ast.walk(evaluate) if isinstance(n,ast.For)
            and isinstance(n.target,ast.Name) and n.target.id=='path'
            and any(isinstance(x,ast.Name) and x.id=='precision_sources' for x in ast.walk(n.iter))]
        native_imports=[n for n in ast.walk(evaluate) if isinstance(n,ast.ImportFrom)
            and n.module=='yuformer_eval.native_inference']
        self.assertTrue(pin_loops and native_imports)
        self.assertLess(pin_loops[0].lineno,native_imports[0].lineno)

if __name__=='__main__':unittest.main()

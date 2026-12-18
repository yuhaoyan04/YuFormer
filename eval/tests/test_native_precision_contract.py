"""AST-only source-contract checks; does not import native evaluator."""
import ast
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'eval'/'src'/'yuformer_eval'/'native_inference.py'

def method(tree,name):
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NativeCheckpointEvaluator')
    return next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)

def calls_named(node,name):
    out=[]
    for n in ast.walk(node):
        if isinstance(n,ast.Call):
            f=n.func
            if isinstance(f,ast.Name) and f.id==name:out.append(n)
            elif isinstance(f,ast.Attribute) and f.attr==name:out.append(n)
    return out

class NativePrecisionContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tree=ast.parse(SOURCE.read_text(encoding='utf-8'))

    def test_policy_after_resolved_config_before_model_or_dcp_load(self):
        init=method(self.tree,'__init__')
        policy=calls_named(init,'resolve_forward_precision')
        self.assertEqual(len(policy),1)
        config_loads=[n for n in ast.walk(init) if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='config' for t in n.targets)
            and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute)
            and n.value.func.attr=='safe_load']
        model_calls=[n for n in ast.walk(init) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Name) and n.func.id=='YuFormerTitanModel']
        dcp_loads=[n for n in ast.walk(init) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Attribute) and n.func.attr=='load']
        self.assertTrue(config_loads and model_calls and dcp_loads)
        self.assertLess(config_loads[0].lineno,policy[0].lineno)
        self.assertLess(policy[0].lineno,min(n.lineno for n in model_calls+dcp_loads))

    def test_conversion_after_eval_and_before_compile(self):
        init=method(self.tree,'__init__')
        eval_calls=[n for n in calls_named(init,'eval') if isinstance(n.func,ast.Attribute) and n.func.attr=='eval']
        convert_calls=calls_named(init,'convert_forward_parameters_to_bf16')
        compile_calls=[n for n in calls_named(init,'compile') if isinstance(n.func,ast.Attribute) and n.func.attr=='compile']
        self.assertTrue(eval_calls and convert_calls and compile_calls)
        self.assertLess(eval_calls[0].lineno,convert_calls[0].lineno)
        self.assertLess(convert_calls[0].lineno,compile_calls[0].lineno)

    def test_precision_policy_and_helper_are_guarded_inputs(self):
        init=method(self.tree,'__init__')
        constants={n.value for n in ast.walk(init) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
        self.assertIn('forward_precision.py',constants)
        self.assertIn('forward_precision_policy.py',constants)

    def test_generate_and_nll_share_policy_autocast_flag(self):
        for name in ('generate','nll'):
            calls=calls_named(method(self.tree,name),'autocast')
            self.assertTrue(calls)
            self.assertTrue(any(ast.unparse(k.value)=="self.forward_precision_proof['autocast_enabled']"
                                for call in calls for k in call.keywords if k.arg=='enabled'))

if __name__=='__main__':unittest.main()

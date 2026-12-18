"""mocked constructor wiring tests; never perform real DCP/GPU work."""
import hashlib
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'eval'/'src'))

class DeviceContext:
    def __enter__(self):return self
    def __exit__(self,*args):return False

class FakeModel:
    def __init__(self,events,torch):
        events.append('model_init');self.events=events;self.torch=torch
        self.lm_head=object();self.model_config=types.SimpleNamespace(eos_token_id=0)
    def to_empty(self,**kwargs):self.events.append('to_empty')
    def init_states(self,**kwargs):self.events.append('init_states')
    def state_dict(self):return {'weight':object()}
    def load_state_dict(self,*args,**kwargs):self.events.append('load_state')
    def eval(self):self.events.append('eval');return self
    def named_parameters(self,remove_duplicate=False):return []

def make_runtime(tmp,events,bf16_value):
    torch=types.ModuleType('torch');torch.__path__=[];torch.float32='float32'
    torch.device=lambda value:DeviceContext()
    torch.manual_seed=lambda seed:None;torch.use_deterministic_algorithms=lambda value:None
    cuda=types.SimpleNamespace(set_device=lambda device:None,manual_seed=lambda seed:None)
    torch.cuda=cuda
    distributed=types.ModuleType('torch.distributed');distributed.__path__=[]
    dcp=types.ModuleType('torch.distributed.checkpoint')
    dcp.load=lambda state,checkpoint_id,no_dist:events.append('dcp_load')
    distributed.checkpoint=dcp;torch.distributed=distributed
    yaml=types.ModuleType('yaml')
    def safe_load(raw):
        if raw==b'run-config':
            train={} if bf16_value=='missing' else {'bf16':bf16_value}
            return {'train':train,'model':{'preset':'base'}}
        return {'presets':{'base':{'max_seq_len':4096,'hidden_size':8}}}
    yaml.safe_load=safe_load

    midtrain=types.ModuleType('yuformer_midtrain');midtrain.__path__=[]
    contract=types.ModuleType('yuformer_midtrain.checkpoint_contract')
    contract.verify_parent_handoff=lambda parent:events.append('verify_handoff')
    midtrain.checkpoint_contract=contract
    ext=types.ModuleType('yuformer_ext');ext.__path__=[]
    model_module=types.ModuleType('yuformer_ext.model')
    class YuFormerTitanModel:
        @staticmethod
        def Config(**kwargs):return object()
        def __new__(cls,*args,**kwargs):return FakeModel(events,torch)
    model_module.YuFormerTitanModel=YuFormerTitanModel;ext.model=model_module
    modules={'torch':torch,'torch.distributed':distributed,
        'torch.distributed.checkpoint':dcp,'yaml':yaml,
        'yuformer_midtrain':midtrain,'yuformer_midtrain.checkpoint_contract':contract,
        'yuformer_ext':ext,'yuformer_ext.model':model_module}
    with patch.dict(sys.modules,modules):
        sys.modules.pop('yuformer_eval.native_inference',None)
        module=importlib.import_module('yuformer_eval.native_inference')
    module.torch=torch;module.dcp=dcp;module.yaml=yaml
    return module,modules

def controls(tmp,bf16_value):
    checkpoint=tmp/'checkpoint'/'step';checkpoint.parent.mkdir()
    config=tmp/'resolved_config.yaml';config.write_bytes(b'run-config')
    model_configs=tmp/'model-configs.yaml';model_configs.write_bytes(b'model-config')
    model_file=tmp/'eval-model.yaml';model_file.write_bytes(b'model-config')
    unsigned={'resolved_config_sha256':hashlib.sha256(config.read_bytes()).hexdigest(),
        'model_configs':str(model_configs),'model_configs_sha256':hashlib.sha256(model_configs.read_bytes()).hexdigest()}
    identity={**unsigned,'identity_sha256':hashlib.sha256(json.dumps(unsigned,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
    identity_path=tmp/'run_identity.json';identity_path.write_text(json.dumps(identity))
    handoff={'checkpoint':str(checkpoint),'metadata_sha256':'0'*64,
        'run_identity_sha256':hashlib.sha256(identity_path.read_bytes()).hexdigest()}
    handoff_file=tmp/'handoff.json';handoff_file.write_text(json.dumps(handoff))
    return {'handoff_file':handoff_file,'model_file':model_file,'preset':'base',
        'seq_len':4096,'device':'cuda:0','compile_model':True}

class MockNativePrecisionWiringTest(unittest.TestCase):
    def setUp(self):
        import yuformer_eval
        sentinel=object()
        previous=getattr(yuformer_eval,'native_inference',sentinel)
        def restore_package_attribute():
            if previous is sentinel:
                if hasattr(yuformer_eval,'native_inference'):
                    delattr(yuformer_eval,'native_inference')
            else:
                yuformer_eval.native_inference=previous
        self.addCleanup(restore_package_attribute)
    def test_bad_config_rejected_before_model_or_dcp(self):
        events=[]
        with tempfile.TemporaryDirectory() as td:
            args=controls(Path(td),'missing');module,modules=make_runtime(Path(td),events,'missing')
            with patch.dict(sys.modules,modules):
                with self.assertRaisesRegex(ValueError,'E_TRAINING_BF16_MISSING'):
                    module.NativeCheckpointEvaluator(**args)
        self.assertNotIn('model_init',events);self.assertNotIn('dcp_load',events)

    def test_valid_bf16_wiring_policy_then_load_eval_conversion_compile(self):
        events=[]
        with tempfile.TemporaryDirectory() as td:
            args=controls(Path(td),True);module,modules=make_runtime(Path(td),events,True)
            original=module.resolve_forward_precision
            def policy(*a,**k):events.append('policy');return original(*a,**k)
            module.resolve_forward_precision=policy
            def convert(torch,model):events.append('convert');return {'status':'MOCKED_CONVERSION_ONLY'}
            module.convert_forward_parameters_to_bf16=convert
            module.torch.compile=lambda model,**kwargs:(events.append('compile') or model)
            with patch.dict(sys.modules,modules):
                evaluator=module.NativeCheckpointEvaluator(**args)
        self.assertLess(events.index('policy'),events.index('model_init'))
        self.assertLess(events.index('dcp_load'),events.index('eval'))
        self.assertLess(events.index('eval'),events.index('convert'))
        self.assertLess(events.index('convert'),events.index('compile'))
        self.assertTrue(evaluator.forward_precision_proof['autocast_enabled'])
        self.assertTrue(evaluator.forward_precision_proof['parameter_dtype_matches_training'])
        self.assertFalse(evaluator.forward_precision_proof.get('full_forward_parity_proven',False))

    def test_conversion_failure_does_not_compile(self):
        events=[]
        with tempfile.TemporaryDirectory() as td:
            args=controls(Path(td),True);module,modules=make_runtime(Path(td),events,True)
            module.convert_forward_parameters_to_bf16=lambda *a,**k:(_ for _ in ()).throw(ValueError('mock conversion fail'))
            module.torch.compile=lambda model,**kwargs:(events.append('compile') or model)
            with patch.dict(sys.modules,modules):
                with self.assertRaisesRegex(ValueError,'mock conversion fail'):
                    module.NativeCheckpointEvaluator(**args)
        self.assertNotIn('compile',events)

if __name__=='__main__':unittest.main()

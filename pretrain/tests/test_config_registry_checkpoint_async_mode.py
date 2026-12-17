"""Production checkpoint-mode configuration tests using the real factory.

Imports actual project/vendor typed classes, actual model_registry/adamw_config,
actual _load_contract and current yuformer_from_yaml; none are mocked. Owned
backend-lock/tokenizer-hash/nine-domain files are actual inputs. This builds
configuration only: it does NOT build a model/Trainer, allocate a stager, issue
a Node, validate a corpus or establish distributed/GPU qualification.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import uuid
import yaml
from tokenizers import Tokenizer, models
import yuformer_ext

OMIT=object()


class ActualFactoryAsyncModeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='owned-actual-config-factory-')
        self.root=Path(self.tmp.name)
        source=Path(__file__).resolve().parents[1]/'backends/torchtitan/yuformer_ext/config_registry.py'
        raw=source.read_bytes()
        package=self.root/'backend/yuformer_ext';package.mkdir(parents=True)
        target=package/'config_registry.py';target.write_bytes(raw)
        (package.parent/'backend.lock.json').write_text(json.dumps({'hardware':{
            'bf16_dense_peak_flops_per_device':1e12,'gpu_name':'OWNED_CPU_FACTORY_NO_GPU'}}))
        self.name='yuformer_ext._owned_async_leaf_'+uuid.uuid4().hex
        spec=importlib.util.spec_from_file_location(self.name,target)
        self.module=importlib.util.module_from_spec(spec);sys.modules[self.name]=self.module
        try:spec.loader.exec_module(self.module)
        except BaseException:
            sys.modules.pop(self.name,None);self.tmp.cleanup();raise
        self.tokenizer_path=self.root/'tokenizer/tokenizer.json';self.tokenizer_path.parent.mkdir()
        tokenizer=Tokenizer(models.WordLevel({f'token{i}':i for i in range(16)},unk_token='token1'))
        tokenizer.save(str(self.tokenizer_path))
        gate=self.root/'gate.json';gate.write_text(json.dumps({'status':'PASS',
            'tokenizer_path':str(self.tokenizer_path),
            'tokenizer_sha256':hashlib.sha256(self.tokenizer_path.read_bytes()).hexdigest(),
            'vocab_size':16}))
        val=self.root/'val';val.mkdir()
        domains=('web','code','math','chinese','academic','books','encyclopedia','qa','multilingual')
        for name in domains:
            (val/f'val_{name}.tokens.bin').write_bytes(bytes(range(32)))
            (val/f'val_{name}.meta.json').write_text(json.dumps({'owned_fixture':True}))
        model=self.root/'model.yaml';model.write_text(yaml.safe_dump({'presets':{'owned-tiny':{
            'vocab_size':16,'hidden_size':32,'intermediate_size':64,'num_layers':2,
            'num_heads':4,'num_kv_heads':2,'max_seq_len':64,'window_size':8,
            'attention_every':2,'rope_every':1,'rope_percent':.5,'rope_base':10000.}}}))
        train=self.root/'train.tokens.bin';train.write_bytes(bytes(range(32)))
        meta=self.root/'train.meta.json';meta.write_text(json.dumps({'owned_fixture':True}))
        release=self.root/'release.json';release.write_text(json.dumps({'owned_fixture':True}))
        self.config={'backend':'torchtitan-v0.3.0','experiment_status':'owned_cpu_factory_fixture',
            'seed':17,'run_name':'owned-factory','out_dir':str(self.root/'unused-output'),
            'model':{'preset':'owned-tiny','configs':str(model)},'attention':{'sdpa_backend':'auto'},
            'data':{'tokenizer_gate':str(gate),'val_dir':str(val),'val_samples_per_domain':1,
                'stages':[str(train)],'meta':[str(meta)],'release_manifest':str(release),'seq_len':16},
            'train':{'micro_batch_size':1,'grad_accum':1,'expected_iters':16,'bf16':False,
                'deterministic':True,'save_every':8,'keep_last_n':2,'eval_every':8},
            'optim':{'optimizer':'adamw','lr':1e-4,'lr_schedule':'cosine','warmup_steps':2,
                'min_lr_ratio':.1,'adam_betas':[.9,.95],'adam_eps':1e-8,'weight_decay':.1},
            'parallel':{'world_size':1,'replicate_degree':1,'shard_degree':1},
            'compile':{'enable':False,'components':['model','loss'],'backend':'inductor'},
            'loss':{'num_chunks':2}}
        self.config_path=self.root/'factory.yaml'
        self.env_keys=('YUFORMER_CONFIG','YUFORMER_REPO_ROOT','WORLD_SIZE','YUFORMER_ALLOW_TOPOLOGY_RESHARD')
        self.saved={k:os.environ.get(k) for k in self.env_keys}
        os.environ.update(YUFORMER_CONFIG=str(self.config_path),YUFORMER_REPO_ROOT=str(self.root),
                          WORLD_SIZE='1',YUFORMER_ALLOW_TOPOLOGY_RESHARD='0')

    def tearDown(self):
        for key,value in self.saved.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
        sys.modules.pop(self.name,None)
        self.tmp.cleanup()

    def write(self, checkpoint=OMIT):
        cfg=dict(self.config)
        if checkpoint is not OMIT:cfg['checkpoint']=checkpoint
        self.config_path.write_text(yaml.safe_dump(cfg,sort_keys=True))

    def actual_factory(self):
        self.assertEqual(self.module.yuformer_from_yaml.__code__.co_filename,self.module.__file__)
        self.assertIs(self.module.yuformer_from_yaml.__globals__,self.module.__dict__)
        self.assertIs(self.module._load_contract.__globals__,self.module.__dict__)
        return self.module.yuformer_from_yaml()

    def test_missing_mapping_and_missing_field_keep_historical_pinned_default(self):
        for checkpoint in (OMIT,{}):
            with self.subTest(checkpoint=repr(checkpoint)):
                self.write(checkpoint)
                self.assertEqual(self.actual_factory().checkpoint.async_mode,'async_with_pinned_mem')

    def test_each_legal_raw_mode_reaches_actual_typed_config(self):
        for mode in ('disabled','async','async_with_pinned_mem'):
            with self.subTest(mode=mode):
                self.write({'async_mode':mode})
                actual=self.actual_factory()
                self.assertIs(type(actual.checkpoint.async_mode),str)
                self.assertEqual(actual.checkpoint.async_mode,mode)
                self.assertEqual(actual.training.steps,16)
                self.assertEqual(actual.training.seq_len,16)
                self.assertEqual(set(actual.validator.domain_names),set(self.module.EXPECTED_VALIDATION_DOMAINS))

    def test_nonmapping_checkpoint_refused_before_existing_asset_reads(self):
        self.tokenizer_path.unlink()
        for checkpoint in (None,True,False,0,1.,'disabled',[]):
            with self.subTest(checkpoint=repr(checkpoint)):
                self.write(checkpoint)
                with self.assertRaisesRegex(ValueError,'checkpoint must be a mapping'):
                    self.actual_factory()

    def test_nonstring_or_unknown_mode_refused_before_existing_asset_reads(self):
        self.tokenizer_path.unlink()
        for mode in (None,True,False,0,1.,{},[], '', 'DISABLED','unknown'):
            with self.subTest(mode=repr(mode)):
                self.write({'async_mode':mode})
                with self.assertRaisesRegex(ValueError,'checkpoint.async_mode must be'):
                    self.actual_factory()


if __name__=='__main__':unittest.main()

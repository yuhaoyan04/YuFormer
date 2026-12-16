"""Real SFT state-method and CPU RNG contracts; native GPU qualification is separate."""
import copy
import importlib.util
import pickle
from pathlib import Path
import random
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
import torch.distributed as dist

from yuformer_sft_ext import config as sft_config
from yuformer_sft_ext import runtime as rt

assert Path(rt.__file__).resolve() == Path(__file__).resolve().parents[1] / 'backends/torchtitan/yuformer_sft_ext/runtime.py'
assert sft_config.SFTTrainer is rt.SFTTrainer


@pytest.fixture
def cpu_group(tmp_path):
    assert not torch.cuda.is_available(), 'this is real CPU RNG coverage; hide CUDA'
    assert not dist.is_initialized()
    dist.init_process_group('gloo',init_method=f'file://{tmp_path / "gloo"}',rank=0,world_size=1)
    try:yield
    finally:dist.destroy_process_group()


class ModelStateConsumptionTrap:
    def state_dict(self):raise AssertionError('train-state method consumed model state')
    def load_state_dict(self,*args,**kwargs):raise AssertionError('train-state method consumed model state')


def trainer(identity='a'*64):
    result=object.__new__(rt.SFTTrainer)
    result.config=SimpleNamespace(sft_identity=identity,
        training=SimpleNamespace(steps=4,global_batch_size=4))
    result.step=0;result.ntokens_seen=0;result._restored_cursor=0;result._assistant_targets=0
    result.model_parts=[ModelStateConsumptionTrap()]
    return result


def payload(result, *, step=2, total=16, cursor=8, targets=7, ranks=None):
    if ranks is None:ranks=[{'rng':rt.capture_rng(),'assistant_targets':targets}]
    return {'identity':result.config.sft_identity,'step':step,
        'global_input_positions':total,'global_pack_cursor':cursor,
        'rank_states':pickle.dumps(ranks)}


def counters(result):return (result.step,result.ntokens_seen,result._restored_cursor,result._assistant_targets)


def models(result):return tuple(result.model_parts)


def assert_models_same(result,before):
    assert len(result.model_parts)==len(before)
    assert all(actual is expected for actual,expected in zip(result.model_parts,before,strict=True))


def assert_rng_same(left,right):
    assert left['python']==right['python']
    assert left['numpy'][0]==right['numpy'][0]
    assert np.array_equal(left['numpy'][1],right['numpy'][1])
    assert left['numpy'][2:]==right['numpy'][2:]
    assert torch.equal(left['torch_cpu'],right['torch_cpu'])
    assert left['torch_cuda'] is None and right['torch_cuda'] is None


def test_old_identity_rejects_before_pickle_topology_rng_counters_or_model_method_consumption():
    assert not torch.cuda.is_available()
    result=trainer();before_counters=counters(result);before_models=models(result);before_rng=rt.capture_rng()
    # A real unpickle of this blob fails. Do not replace the method or insert
    # an earlier mocked failure: the actual identity guard must reject it first.
    bad={'identity':'b'*64,'rank_states':b'invalid pickle bytes'}
    real_unpickle=pickle.loads;real_restore=rt.restore_rng;real_world=dist.get_world_size
    with mock.patch.object(rt.pickle,'loads',wraps=real_unpickle) as unpickle, \
         mock.patch.object(rt,'restore_rng',wraps=real_restore) as restore, \
         mock.patch.object(rt.dist,'get_world_size',wraps=real_world) as world:
        with pytest.raises(ValueError,match='identity differs'):rt.SFTTrainer.load_state_dict(result,bad)
        unpickle.assert_not_called();restore.assert_not_called();world.assert_not_called()
    assert counters(result)==before_counters
    assert_models_same(result,before_models);assert_rng_same(rt.capture_rng(),before_rng)


@pytest.mark.parametrize('step,total,cursor,targets',[(0,0,0,0),(2,16,8,7)])
def test_matching_identity_uses_real_pickle_and_cpu_rng_restore(cpu_group,step,total,cursor,targets):
    result=trainer();state=payload(result,step=step,total=total,cursor=cursor,targets=targets)
    saved=pickle.loads(state['rank_states'])[0]['rng'];before_models=models(result)
    random.random();np.random.random(4);torch.rand(4)
    real_unpickle=pickle.loads;real_restore=rt.restore_rng
    with mock.patch.object(rt.pickle,'loads',wraps=real_unpickle) as unpickle, \
         mock.patch.object(rt,'restore_rng',wraps=real_restore) as restore:
        rt.SFTTrainer.load_state_dict(result,state)
        assert unpickle.call_count==1 and restore.call_count==1
    assert counters(result)==(step,total,cursor,targets)
    assert_rng_same(rt.capture_rng(),saved);assert_models_same(result,before_models)


@pytest.mark.parametrize('key,value',[
    ('step',True),('step',1.5),('step',-1),('step',5),
    ('global_input_positions',True),('global_input_positions',16.0),('global_input_positions',-1),
    ('global_pack_cursor',True),('global_pack_cursor',8.0),('global_pack_cursor',7),
])
def test_actual_scalar_guards_precede_pickle_and_rng(cpu_group,key,value):
    result=trainer();state=payload(result);state[key]=value
    before_rng=rt.capture_rng();before_counters=counters(result);before_models=models(result)
    real_unpickle=pickle.loads;real_restore=rt.restore_rng
    with mock.patch.object(rt.pickle,'loads',wraps=real_unpickle) as unpickle, \
         mock.patch.object(rt,'restore_rng',wraps=real_restore) as restore:
        with pytest.raises(ValueError):rt.SFTTrainer.load_state_dict(result,state)
        unpickle.assert_not_called();restore.assert_not_called()
    assert counters(result)==before_counters
    assert_rng_same(rt.capture_rng(),before_rng);assert_models_same(result,before_models)


@pytest.mark.parametrize('damage',['targets_bool','targets_negative','targets_exceed_input',
                                   'rank_keys','python_rng','numpy_rng','torch_rng','cpu_has_cuda_rng'])
def test_every_rank_is_validated_before_local_rng_or_counter_write(damage):
    assert not torch.cuda.is_available()
    result=trainer();ranks=[{'rng':rt.capture_rng(),'assistant_targets':3} for _ in range(2)]
    if damage=='targets_bool':ranks[1]['assistant_targets']=True
    elif damage=='targets_negative':ranks[1]['assistant_targets']=-1
    elif damage=='targets_exceed_input':ranks[1]['assistant_targets']=9
    elif damage=='rank_keys':ranks[1]['extra']='not a serialized rank record'
    elif damage=='python_rng':ranks[1]['rng']['python']=(3,(0,)*3,None)
    elif damage=='numpy_rng':ranks[1]['rng']['numpy']=('MT19937',np.zeros(3,dtype=np.uint32),0,0,0.)
    elif damage=='torch_rng':ranks[1]['rng']['torch_cpu']=torch.zeros(1,dtype=torch.float32)
    else:ranks[1]['rng']['torch_cuda']=torch.zeros(16,dtype=torch.uint8)
    state=payload(result,total=16,ranks=ranks);before_rng=rt.capture_rng();before_counters=counters(result)
    real_restore=rt.restore_rng
    # This tests multi-rank serialized metadata against a real world/rank API
    # seam. It is explicitly not a distributed/two-rank execution claim.
    with mock.patch.object(rt.dist,'get_world_size',return_value=2), \
         mock.patch.object(rt.dist,'get_rank',return_value=0), \
         mock.patch.object(rt,'restore_rng',wraps=real_restore) as restore:
        with pytest.raises((ValueError,RuntimeError)):rt.SFTTrainer.load_state_dict(result,state)
        restore.assert_not_called()
    assert counters(result)==before_counters;assert_rng_same(rt.capture_rng(),before_rng)


def test_unaligned_total_rejects_before_pickle_and_rng():
    assert not torch.cuda.is_available()
    result=trainer();state=payload(result,total=15)
    with mock.patch.object(rt.dist,'get_world_size',return_value=2), \
         mock.patch.object(rt.dist,'get_rank',return_value=0), \
         mock.patch.object(rt.pickle,'loads',wraps=pickle.loads) as unpickle:
        with pytest.raises(ValueError,match='unaligned'):rt.SFTTrainer.load_state_dict(result,state)
        unpickle.assert_not_called()


def identity_contract(tmp_path):
    source=tmp_path/'sources';source.mkdir()
    for name in ('curated_reader.py','source_lineage.py'):(source/name).write_text('# synthetic source v1\n')
    titan=tmp_path/'titan'/'torchtitan';titan.mkdir(parents=True)
    origin=titan/'__init__.py';origin.write_text('# synthetic Titan source for hash-only contract seam\n')
    assets=[]
    for name in ('train.json','validation.json','tokenizer.json','model.json'):
        path=tmp_path/name;path.write_text('{}\n');assets.append(str(path))
    contract={'data':{'train_manifest':assets[0],'validation_manifests':[assets[1]],'tokenizer':assets[2]},
              'model':{'configs':assets[3]},'source_roots':[str(source)],'out_dir':str(tmp_path/'output')}
    return contract,source,origin


@pytest.mark.parametrize('module',['curated_reader.py','source_lineage.py'])
def test_each_data_module_change_rekeys_runtime_identity(tmp_path,module):
    contract,source,origin=identity_contract(tmp_path)
    real_sha=sft_config.file_sha
    with mock.patch.object(sft_config.importlib.util,'find_spec',return_value=SimpleNamespace(origin=str(origin))), \
         mock.patch.object(sft_config,'file_sha',wraps=real_sha) as hashed:
        before=sft_config.runtime_identity(contract)
        assert str(source/module) in [str(call.args[0]) for call in hashed.call_args_list]
        (source/module).write_text('# synthetic source v2\n')
        assert sft_config.runtime_identity(contract)!=before


def test_copying_equal_source_bytes_to_different_absolute_root_rekeys_identity(tmp_path):
    contract,source,origin=identity_contract(tmp_path);other=tmp_path/'other-sources';other.mkdir()
    for path in source.iterdir():(other/path.name).write_bytes(path.read_bytes())
    second=copy.deepcopy(contract);second['source_roots']=[str(other)]
    with mock.patch.object(sft_config.importlib.util,'find_spec',return_value=SimpleNamespace(origin=str(origin))):
        assert sft_config.runtime_identity(contract)!=sft_config.runtime_identity(second)

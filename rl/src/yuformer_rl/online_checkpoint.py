"""Durable, bounded CPU reference checkpoints at acknowledged idle boundaries.

This is not a GPU/native-sharded or in-flight asynchronous queue checkpoint.
Only tensor/primitive payloads are loaded, with weights_only=True.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from datetime import datetime,timezone

import numpy as np
import torch

from .online_training import weight_digest, runtime_source_identity

ROOT=Path(__file__).resolve().parents[3]
STATUS='COMPLETE_CPU_REFERENCE_QUIESCENT_RL_CHECKPOINT'


def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block:=handle.read(1<<20):digest.update(block)
    return digest.hexdigest()


def source_identity():
    return runtime_source_identity()


def identity(value):
    if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('reward/reference identity must be an explicit SHA256')
    return value


def contract(engine,reward_identity,reference_identity):
    engine.check_runtime('before checkpoint contract')
    if engine.reward_signature is None:raise ValueError('CPU checkpoint requires a qualified pure Python reward callable with JSON-only captured state')
    value={'schema_version':1,**engine.runtime_configuration(),
        'reward_identity':identity(reward_identity),'reference_identity':identity(reference_identity),
        'reward_callable_sha256':engine.reward_signature,
        'source_pins':engine.source_pins,'torch_version':torch.__version__,'torch_git_version':torch.version.git_version,
        'numpy_version':np.__version__,'python_version':list(sys.version_info[:3]),
        'torch_threads':torch.get_num_threads(),'mkldnn_enabled':torch.backends.mkldnn.enabled}
    # JSON canonicalization also normalizes tuples to lists for comparisons.
    return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))


def check_idle(engine):
    q=engine.queue
    if (not engine._checkpoint_safe or engine.credits!=0 or q.updating_group is not None or q.accepted_groups
            or q.leased_groups or not q.queue.empty() or q.outstanding_tokens or any(w.lock.locked() for w in engine.workers)):
        raise ValueError('checkpoint requires a quiescent acknowledged boundary, not in-flight rollout')
    if engine.version!=engine.total_optimizer_updates or engine.version<1 or q.version!=engine.version:
        raise ValueError('policy/optimizer update counters differ')
    sha=weight_digest(engine.model)
    if q.weight_sha!=sha or q.history!={engine.version:sha} or q.seen:
        raise ValueError('queue policy identity is not the complete publication boundary')
    if any(w.version!=engine.version or w.sha!=sha or weight_digest(w.model)!=sha for w in engine.workers):
        raise ValueError('every sampler must hold the exact acknowledged actor weights')
    expected=engine.total_optimizer_updates*engine.groups_per_update+engine.total_zero_variance_groups+q.discarded_stale
    if sum(w.cursor for w in engine.workers)!=expected:raise ValueError('prompt groups do not reconcile with updates/zero-variance/discards')
    generated=sum(w.generated_tokens for w in engine.workers)
    if not engine.total_optimizer_updates*q.group_size*engine.groups_per_update<=engine.total_updated_response_tokens<=generated:
        raise ValueError('updated/generated response-token counters do not reconcile')
    return sha


def rollout_binding(value, version):
    if value is None:
        return None
    keys={'run_sha256','policy_version_before','weight_sha256_before','policy_version_after','tasks','update_id'}
    if (not isinstance(value,dict) or set(value)!=keys or type(value['policy_version_before']) is not int
            or type(value['policy_version_after']) is not int or value['policy_version_after']!=version
            or value['policy_version_before']!=version-1 or not isinstance(value['tasks'],dict)
            or not 1<=len(value['tasks'])<=4096):
        raise ValueError('invalid rollout journal transaction binding')
    for name in ['run_sha256','weight_sha256_before','update_id']:identity(value[name])
    for task,digest in value['tasks'].items():identity(task);identity(digest)
    content={k:v for k,v in value.items() if k!='update_id'}
    digest=hashlib.sha256(json.dumps(content,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    if digest!=value['update_id']:raise ValueError('rollout journal transaction checksum mismatch')
    return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))


def tensors(value):
    if isinstance(value,torch.Tensor):yield value
    elif isinstance(value,dict):
        for item in value.values():yield from tensors(item)
    elif isinstance(value,(tuple,list)):
        for item in value:yield from tensors(item)


def save_quiescent(engine,out,*,reward_identity,reference_identity,maximum_bytes=256<<20,rollout_journal=None):
    actor_sha=check_idle(engine);out=Path(out)
    journal_binding=rollout_binding(rollout_journal,engine.version)
    if out.exists():raise ValueError('immutable checkpoint attempt already exists')
    bound=contract(engine,reward_identity,reference_identity);numpy=np.random.get_state()
    payload={'actor':engine.model.state_dict(),'actor_training':engine.model.training,'optimizer':engine.optimizer.state_dict(),
        'reference':engine.reference.state_dict(),'policy_version':engine.version,'total_optimizer_updates':engine.total_optimizer_updates,
        'total_updated_response_tokens':engine.total_updated_response_tokens,'total_zero_variance_groups':engine.total_zero_variance_groups,
        'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),
        'numpy_rng':[numpy[0],numpy[1].tolist(),int(numpy[2]),int(numpy[3]),float(numpy[4])],
        'samplers':[{'name':w.name,'cursor':w.cursor,'generated_tokens':w.generated_tokens,
            'terminated_responses':w.terminated_responses,'generator_state':w.generator.get_state()} for w in engine.workers],
        'discarded_stale_groups':engine.queue.discarded_stale,'rollout_journal':journal_binding}
    arrays=list(tensors(payload))
    if sum(t.numel()*t.element_size() for t in arrays)>maximum_bytes:raise ValueError('CPU reference checkpoint exceeds explicit byte budget')
    if any(t.device.type!='cpu' for t in arrays):raise ValueError('this checkpoint path qualifies CPU tensors only')
    if any(not bool(torch.isfinite(t).all()) for t in arrays if t.is_floating_point() or t.is_complex()):
        raise ValueError('nonfinite actor/reference/optimizer checkpoint state')
    for value in payload['optimizer']['state'].values():
        if 'step' in value and float(value['step'])!=engine.total_optimizer_updates:raise ValueError('Adam step differs from durable optimizer counter')
    out.mkdir(parents=True);temp=out/'state.pt.partial';path=out/'state.pt'
    try:
        with temp.open('xb') as handle:torch.save(payload,handle);handle.flush();os.fsync(handle.fileno())
        if temp.stat().st_size>maximum_bytes:raise ValueError('serialized checkpoint exceeds explicit byte budget')
        os.replace(temp,path)
        manifest={'status':STATUS,'checked_at':datetime.now(timezone.utc).isoformat(),'contract':bound,
            'rollout_journal':journal_binding,
            'actor_sha256':actor_sha,'reference_sha256':weight_digest(engine.reference),
            'policy_version':engine.version,'total_optimizer_updates':engine.total_optimizer_updates,
            'total_updated_response_tokens':engine.total_updated_response_tokens,
            'total_generated_response_tokens':sum(w.generated_tokens for w in engine.workers),
            'total_prompt_groups':sum(w.cursor for w in engine.workers),'total_zero_variance_groups':engine.total_zero_variance_groups,
            'state':{'file':path.name,'bytes':path.stat().st_size,'sha256':file_sha(path)},
            'scope':'CPU actor+Adam/optimizer+frozen reference+prompt contract+per-worker sampler/RNG cursors+all CPU RNG; empty queue and exact weight ACK barrier. No GPU/native DCP or in-flight queue replay qualification.'}
        if source_identity()!=engine.source_pins:raise ValueError('runtime source changed during checkpoint serialization')
        temporary_manifest=out/'checkpoint.json.partial'
        with temporary_manifest.open('x') as handle:
            handle.write(json.dumps(manifest,sort_keys=True,indent=2)+'\n');handle.flush();os.fsync(handle.fileno())
        os.replace(temporary_manifest,out/'checkpoint.json')
        fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    except BaseException as exc:
        (out/'incomplete.json').write_text(json.dumps({'status':'INCOMPLETE_NEVER_LOAD','error_type':type(exc).__name__})+'\n')
        raise
    return manifest


def load_quiescent(engine,directory,*,reward_identity,reference_identity,maximum_bytes=256<<20,rollout_journal=None):
    directory=Path(directory)
    if engine._ran or engine.version!=-1:raise ValueError('restore requires a fresh reference engine')
    if not (directory/'checkpoint.json').is_file() or (directory/'incomplete.json').exists():raise ValueError('checkpoint is not complete')
    manifest=json.loads((directory/'checkpoint.json').read_text())
    journal_binding=rollout_binding(rollout_journal,manifest['policy_version'])
    if manifest.get('rollout_journal')!=journal_binding:raise ValueError('checkpoint rollout journal binding mismatch')
    if manifest.get('status')!=STATUS or manifest['contract']!=contract(engine,reward_identity,reference_identity):
        raise ValueError('checkpoint model/prompt/reward/reference/source/optimizer contract mismatch')
    entry=manifest['state'];path=directory/'state.pt'
    if (entry['file']!='state.pt' or path.is_symlink() or not 0<entry['bytes']<=maximum_bytes
            or path.stat().st_size!=entry['bytes'] or file_sha(path)!=entry['sha256']):raise ValueError('checkpoint state integrity mismatch')
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('rollout_journal')!=journal_binding:raise ValueError('checkpoint payload rollout journal binding mismatch')
    version=payload['policy_version'];updates=payload['total_optimizer_updates']
    if (type(version) is not int or type(updates) is not int or version<1 or version!=updates
            or version!=manifest['policy_version'] or updates!=manifest['total_optimizer_updates']):
        raise ValueError('checkpoint policy/update counters are invalid')
    if [w.name for w in engine.workers]!=[w['name'] for w in payload['samplers']]:raise ValueError('sampler topology mismatch')
    for value in payload['optimizer']['state'].values():
        if 'step' in value and float(value['step'])!=updates:raise ValueError('Adam step differs from durable optimizer counter')
    if any(not bool(torch.isfinite(t).all()) for t in tensors(payload) if t.is_floating_point() or t.is_complex()):raise ValueError('nonfinite checkpoint payload')
    for saved in payload['samplers']:
        if type(saved['cursor']) is not int or saved['cursor']<0:raise ValueError('invalid sampler prompt/rollout cursor')
        if (type(saved['generated_tokens']) is not int or saved['generated_tokens']<saved['cursor']*engine.queue.group_size
                or type(saved['terminated_responses']) is not int or not 0<=saved['terminated_responses']<=saved['cursor']*engine.queue.group_size):
            raise ValueError('invalid sampler generated-token/termination counters')
        torch.Generator(device='cpu').set_state(saved['generator_state'])
    torch.Generator(device='cpu').set_state(payload['torch_rng']);random.Random(0).setstate(payload['python_rng'])
    rng=payload['numpy_rng'];np.random.RandomState(0).set_state((rng[0],np.asarray(rng[1],dtype=np.uint32),rng[2],rng[3],rng[4]))
    if type(payload['discarded_stale_groups']) is not int or payload['discarded_stale_groups']<0:raise ValueError('invalid stale-group accounting')
    for name in ['total_updated_response_tokens','total_zero_variance_groups']:
        if type(payload[name]) is not int or payload[name]<0:raise ValueError('invalid cumulative training counters')
    expected=updates*engine.groups_per_update+payload['total_zero_variance_groups']+payload['discarded_stale_groups']
    if sum(w['cursor'] for w in payload['samplers'])!=expected:raise ValueError('checkpoint prompt-group accounting differs')
    for name in ['total_updated_response_tokens','total_zero_variance_groups']:
        if payload[name]!=manifest[name]:raise ValueError('checkpoint manifest/control counter mismatch')
    generated=sum(w['generated_tokens'] for w in payload['samplers'])
    if (generated!=manifest['total_generated_response_tokens'] or sum(w['cursor'] for w in payload['samplers'])!=manifest['total_prompt_groups']
            or not updates*engine.queue.group_size*engine.groups_per_update<=payload['total_updated_response_tokens']<=generated):
        raise ValueError('checkpoint generated/prompt/updated counters do not reconcile')
    try:_restore_payload(engine,payload,manifest)
    except BaseException:
        engine._ran=True;engine._restored=False;engine._checkpoint_safe=False
        raise
    return manifest


def _restore_payload(engine,payload,manifest):
    version=payload['policy_version'];updates=payload['total_optimizer_updates']
    engine.model.load_state_dict(payload['actor'],strict=True);engine.model.train(payload['actor_training'])
    engine.reference.load_state_dict(payload['reference'],strict=True);engine.reference.eval().requires_grad_(False)
    if weight_digest(engine.model)!=manifest['actor_sha256'] or weight_digest(engine.reference)!=manifest['reference_sha256']:
        raise ValueError('actor/frozen reference weights differ from the checkpoint identity')
    engine._reference_sha=manifest['reference_sha256']
    engine.optimizer.load_state_dict(payload['optimizer']);engine.version=version;engine.total_optimizer_updates=updates
    engine.total_updated_response_tokens=payload['total_updated_response_tokens'];engine.total_zero_variance_groups=payload['total_zero_variance_groups']
    for worker,saved in zip(engine.workers,payload['samplers']):
        if type(saved['cursor']) is not int or saved['cursor']<0:raise ValueError('invalid sampler prompt/rollout cursor')
        worker.cursor=saved['cursor'];worker.generator.set_state(saved['generator_state'])
        worker.generated_tokens=saved['generated_tokens'];worker.terminated_responses=saved['terminated_responses']
    # No sampler is active until run() reinstalls and ACKs version N. Restoring
    # this fence must not create a fictitious policy N+1 without an update.
    q=engine.queue;q.version=version;q.weight_sha=manifest['actor_sha256'];q.history={version:q.weight_sha}
    q.discarded_stale=int(payload['discarded_stale_groups']);engine._restored=True;engine._checkpoint_safe=False
    torch.set_rng_state(payload['torch_rng']);random.setstate(payload['python_rng'])
    rng=payload['numpy_rng'];np.random.set_state((rng[0],np.asarray(rng[1],dtype=np.uint32),rng[2],rng[3],rng[4]))

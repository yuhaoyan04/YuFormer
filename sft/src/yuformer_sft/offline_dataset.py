"""Bounded offline packing and deterministic, topology-aware sample cursors."""
import hashlib
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sqlite3
from collections import Counter

import numpy as np
import torch

from .packing import chat_contract_sha256, encode_chat, validate_tokenizer_contract
from .data_contract import validate_messages
from .missing_context import inspect_message_fields
from .release_gate import BlockerRegistry
from .source_lineage import validate_binding_current, implementation_closure, assert_unchanged
from .tool_context import prepare_record


# The curated-record schemas distinguish these four training uses from RL and
# review-only rows. LongWriter's adapter maps its source label to sft_bilingual.
SFT_TRAINING_USES = frozenset({'sft', 'sft_math', 'sft_code', 'sft_bilingual'})
_REVIEW_METADATA_FIELDS = frozenset({
    'candidate_status',
    'training_release_status',
    'diagnostic_packing_status',
    'review_status',
    'review_registry',
})


_PENDING_CONTEXT_CODES = frozenset({
    'message_has_nontext_context', 'message_context_inspection_over_limit',
    'message_context_text_over_limit', 'explicit_external_context_reference',
    'structured_tool_calls_without_bound_schema', 'context_review_state_malformed',
})


def validate_pack_candidate(record):
    """Fail closed on SFT review signals and malformed message conversations."""
    if not isinstance(record, dict):
        raise ValueError('packing requires a record object')
    meta = record.get('metadata')
    if not isinstance(meta, dict):
        raise ValueError('packing requires explicitly selected SFT candidates with metadata')
    use = meta.get('use')
    quality = meta.get('quality')
    if (not isinstance(use, str) or use not in SFT_TRAINING_USES or not isinstance(quality, dict)
            or quality.get('decision') != 'candidate'):
        raise ValueError('packing requires explicitly selected SFT candidates with an allowed training use')
    reasons = quality.get('reasons', [])
    if not isinstance(reasons, list) or any(not isinstance(reason, str) for reason in reasons):
        raise ValueError('packing requires a list of string quality reason codes')
    if any(isinstance(reason, str) and reason in _PENDING_CONTEXT_CODES for reason in reasons):
        raise ValueError('packing rejects pending missing-context review')
    context = inspect_message_fields(record.get('messages'))
    if context:
        raise ValueError('packing rejects structured message context requiring review')
    message_errors = validate_messages(record.get('messages'))
    if message_errors:
        raise ValueError('packing requires a complete valid SFT conversation: ' + '; '.join(message_errors))
    review_fields = sorted(_REVIEW_METADATA_FIELDS.intersection(meta))
    if meta.get('canonical_task_reference_only') is True or review_fields:
        raise ValueError('packing rejects explicit review/reference metadata: ' + ','.join(review_fields))


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block:=handle.read(1<<20):h.update(block)
    return h.hexdigest()


def _close_pack_resources_preserving_primary(stack, primary):
    try:
        stack.close()
    except BaseException as cleanup_error:
        primary.add_note(
            'pack resource cleanup also failed: '
            + type(cleanup_error).__name__ + ': ' + str(cleanup_error))


def build_packs(records, out, *, tokenizer, tokenizer_sha256, input_identity,
                seq_len, alignment_packs, split='train', blocker_registry_path=None,
                blocker_registry_sha256=None):
    """Consume one iterator and close owned resources on success or failure.

    A failed pack keeps its partial output for diagnosis but never writes a
    manifest/release. The caller remains responsible for deleting that partial.
    """
    if seq_len<2 or alignment_packs<1 or split not in ('train','validation','test'):
        raise ValueError('invalid packing geometry/split')
    if (blocker_registry_path is None) != (blocker_registry_sha256 is None):
        raise ValueError('blocker registry path and SHA-256 must be supplied together')
    blockers = (BlockerRegistry.load(blocker_registry_path, blocker_registry_sha256)
                if blocker_registry_path is not None else None)
    if blockers is not None:
        if (not isinstance(input_identity, dict)
                or input_identity.get('release_blocker_registry_sha256') != blockers.sha256):
            raise ValueError('input identity must bind the exact blocker registry SHA-256')
        if blockers.selector_kind == 'source_byte_v1':
            registry_pins = {
                'release_blocker_selector_kind': blockers.selector_kind,
                'release_blocker_source_output_sha256': blockers.source_output_sha256,
                'release_blocker_source_recipe_sha256': blockers.source_recipe_sha256,
                'release_blocker_source_implementation_sha256': blockers.source_implementation_sha256,
                'release_blocker_root_review_inventory_sha256': blockers.root_review_inventory_sha256,
            }
            if any(input_identity.get(key) != value for key, value in registry_pins.items()):
                raise ValueError('input identity must bind every source-byte blocker pin')
        elif any(key in input_identity for key in (
                'release_blocker_selector_kind', 'release_blocker_source_output_sha256',
                'release_blocker_source_recipe_sha256', 'release_blocker_source_implementation_sha256',
                'release_blocker_root_review_inventory_sha256')):
            raise ValueError('legacy blocker identity mixes source-byte fields')
    elif isinstance(input_identity, dict) and (
            input_identity.get('release_blocker_registry_sha256')
            or any(key in input_identity for key in (
                'release_blocker_selector_kind', 'release_blocker_source_output_sha256',
                'release_blocker_source_recipe_sha256', 'release_blocker_source_implementation_sha256',
                'release_blocker_root_review_inventory_sha256'))):
        raise ValueError('input identity claims a blocker registry that was not consumed')
    manifest_identity=input_identity
    materialize_root=Path(__file__).resolve().parents[3]
    materialize_start=None
    if isinstance(manifest_identity, dict):
        bound=manifest_identity.get('posttrain_lineage')
        if bound is None:
            manifest_identity={**manifest_identity,'posttrain_lineage_status':'UNBOUND_SYNTHETIC_CANDIDATE'}
        else:
            validate_binding_current(materialize_root,bound,expected_stage='materialize')
            materialize_start=implementation_closure(materialize_root,'materialize')
            if manifest_identity.get('record_to_messages_recipe_implementation_sha256') != bound.get('implementation_files',{}).get('sft/src/yuformer_sft/tool_context.py'):
                raise ValueError('pack identity tool-context implementation differs from lineage')
    out=Path(out)
    if out.exists():raise ValueError('immutable packed output already exists')
    special=validate_tokenizer_contract(tokenizer);eos=special['<|endoftext|>']
    out.mkdir(parents=True)
    resources=ExitStack()
    record_iterator=None
    iterator_closed=[False]
    def close_record_iterator():
        if iterator_closed[0] or record_iterator is None:return
        close=getattr(record_iterator,'close',None)
        if callable(close):close()
        iterator_closed[0]=True
    try:
        ids=sqlite3.connect(out/'sample_ids.sqlite');resources.callback(ids.close)
        ids.execute('CREATE TABLE ids(id TEXT PRIMARY KEY)')
        names={'tokens':'tokens.u32','targets':'targets.i32','boundaries':'boundaries.u32','offsets':'offsets.u64'}
        handles={k:resources.enter_context((out/v).open('xb')) for k,v in names.items()}
        counts={'real_packs':0,'padding_packs':0,'records':0,'overlength_records':0,'assistant_targets':0,'assistant_turns':0,'real_tokens':0}
        maximum_token=eos
        offset=0;roster_assistant_turns=0;handles['offsets'].write(np.asarray([0],dtype='<u8').tobytes())
        tokens=[];targets=[];boundaries=[0];sample_ids=[];assistant_turn_counts=[]
        mapping=resources.enter_context((out/'pack_records.jsonl').open('x'))
        overflow=resources.enter_context((out/'overlength.jsonl').open('x'))
        mixture=resources.enter_context((out/'assistant_target_mix_windows.jsonl').open('x'))
        source_tokens=Counter();source_targets=Counter();window_sources=Counter();window_used=0;window_index=0;window_size=1048576
        source_asset_sha256s=set();source_asset_sha256s_complete=True;training_uses=set()
        record_iterator=iter(records);resources.callback(close_record_iterator)
    except BaseException as primary:
        _close_pack_resources_preserving_primary(resources,primary)
        raise
    def finish_window(partial=False):
        nonlocal window_sources,window_used,window_index
        if not window_used:return
        mixture.write(json.dumps({'window':window_index,'assistant_targets':window_used,
            'source_targets':dict(window_sources),'partial':partial},sort_keys=True)+'\n')
        window_index+=1;window_sources=Counter();window_used=0
    def flush(dummy=False):
        nonlocal tokens,targets,boundaries,sample_ids,assistant_turn_counts,offset,roster_assistant_turns
        if not tokens and not dummy:return
        n=len(tokens);width=seq_len+1
        if len(sample_ids)!=len(assistant_turn_counts):raise ValueError('packed sample IDs/assistant-turn counts differ')
        if dummy:
            if sample_ids or assistant_turn_counts:raise ValueError('padding-only pack contains samples or assistant turns')
        elif not sample_ids or any(type(value) is not int or value<=0 for value in assistant_turn_counts):
            raise ValueError('real pack lacks a positive assistant-turn count for every sample')
        if n<width:
            if n and boundaries[-1]!=n:raise ValueError('invalid real pack boundaries')
            tokens.extend([eos]*(width-n));targets.extend([-100]*(width-n));boundaries.append(width)
        handles['tokens'].write(np.asarray(tokens,dtype='<u4').tobytes())
        handles['targets'].write(np.asarray(targets,dtype='<i4').tobytes())
        handles['boundaries'].write(np.asarray(boundaries,dtype='<u4').tobytes())
        offset+=len(boundaries);handles['offsets'].write(np.asarray([offset],dtype='<u8').tobytes())
        mapping.write(json.dumps({'pack':counts['real_packs']+counts['padding_packs'],'sample_ids':sample_ids,'assistant_turn_counts':assistant_turn_counts,'padding_only':dummy},sort_keys=True)+'\n')
        roster_assistant_turns+=sum(assistant_turn_counts)
        counts['padding_packs' if dummy else 'real_packs']+=1
        counts['assistant_targets']+=sum(t!=-100 for t in targets[1:])
        counts['real_tokens']+=n
        tokens=[];targets=[];boundaries=[0];sample_ids=[];assistant_turn_counts=[]
    try:
        for record in record_iterator:
            record,manifest_identity=prepare_record(record,manifest_identity)
            if blockers is not None:
                blockers.check_record(record)
            try:ids.execute('INSERT INTO ids VALUES(?)',(record['sample_id'],))
            except sqlite3.IntegrityError:raise ValueError('duplicate SFT sample ID') from None
            meta=record['metadata']
            if record['split']!=split:
                raise ValueError('packing requires explicitly selected SFT candidates in one split')
            validate_pack_candidate(record)
            encoded=encode_chat(record['messages'],tokenizer);length=len(encoded.input_ids)
            maximum_token=max(maximum_token,max(encoded.input_ids))
            target_count=sum(t!=-100 for t in encoded.labels[1:])
            if 'token_count' in meta and meta['token_count']!=length:raise ValueError('curated token count differs from actual final tokenizer encoding')
            if 'assistant_target_tokens' in meta and meta['assistant_target_tokens']!=target_count:raise ValueError('curated assistant target count differs from actual encoding')
            if length>seq_len+1:
                overflow.write(json.dumps({'sample_id':record['sample_id'],'tokens':length,'reason':'WHOLE_CONVERSATION_EXCEEDS_PACK_NO_TRUNCATION'},sort_keys=True)+'\n')
                counts['overlength_records']+=1;continue
            if length<2 or not any(t!=-100 for t in encoded.labels[1:]):raise ValueError('empty/no-target SFT sample')
            if tokens and len(tokens)+length>seq_len+1:flush()
            source=meta.get('source_id','fixture_unknown');source_tokens[source]+=length;source_targets[source]+=target_count
            asset_sha=meta.get('source_asset_sha256')
            if (not isinstance(asset_sha,str) or len(asset_sha)!=64
                    or any(c not in '0123456789abcdef' for c in asset_sha)):
                source_asset_sha256s_complete=False
            else:source_asset_sha256s.add(asset_sha)
            training_uses.add(meta['use'])
            remaining=target_count
            while remaining:
                take=min(remaining,window_size-window_used);window_sources[source]+=take;window_used+=take;remaining-=take
                if window_used==window_size:finish_window()
            assistant_turn_count=sum(1 for message in record['messages'] if message.get('role')=='assistant')
            if type(assistant_turn_count) is not int or assistant_turn_count<=0:
                raise ValueError('selected SFT record lacks an assistant turn')
            tokens.extend(encoded.input_ids);targets.extend(encoded.labels);boundaries.append(len(tokens));sample_ids.append(record['sample_id']);assistant_turn_counts.append(assistant_turn_count);counts['records']+=1;counts['assistant_turns']+=assistant_turn_count
            if counts['records']%1000==0:ids.commit()
    except BaseException as primary:
        _close_pack_resources_preserving_primary(resources,primary)
        raise
    else:
        try:close_record_iterator()
        except BaseException as primary:
            _close_pack_resources_preserving_primary(resources,primary)
            raise
    try:
        flush()
        finish_window(partial=True)
        if not counts['real_packs']:raise ValueError('no real packs produced')
        while (counts['real_packs']+counts['padding_packs'])%alignment_packs:flush(dummy=True)
        for handle in [*handles.values(),mapping,overflow,mixture]:handle.flush();os.fsync(handle.fileno())
        if sum(source_targets.values())!=counts['assistant_targets']:raise ValueError('packed source target accounting differs from actual loss targets')
        if roster_assistant_turns!=counts['assistant_turns']:raise ValueError('packed roster assistant-turn sum differs from manifest counter')
        ids.commit()
        resources.close()
        if materialize_start is not None:
            assert_unchanged(materialize_root,'materialize',materialize_start)
        manifest={'schema_version':'yuformer-sft-packs-v1','status':'PACKED_CANDIDATE_NOT_TRAINING_RELEASE',
            'seq_len':seq_len,'stored_width':seq_len+1,'split':split,'alignment_packs':alignment_packs,
            'num_packs':counts['real_packs']+counts['padding_packs'],'counts':counts,
            'max_token_id':maximum_token,
            'source_serialized_tokens':dict(source_tokens),'source_assistant_targets':dict(source_targets),
            'source_mix_window_assistant_targets':window_size,'source_mix_windows':window_index,
            'tokenizer_sha256':tokenizer_sha256,'chat_contract_sha256':chat_contract_sha256(),
            'input_identity':manifest_identity,'padding_id':eos,'shift':'reader_once_S_plus_1',
            'source_asset_sha256s':sorted(source_asset_sha256s),'source_asset_sha256s_complete':source_asset_sha256s_complete,
            'training_uses':sorted(training_uses),
            'release_blocker_registry':None if blockers is None else blockers.manifest_binding(),
            'files':{k:{'path':v,'bytes':(out/v).stat().st_size,'sha256':file_sha(out/v)} for k,v in names.items()},
            'audit_files':{v:{'bytes':(out/v).stat().st_size,'sha256':file_sha(out/v)} for v in ['pack_records.jsonl','overlength.jsonl','sample_ids.sqlite','assistant_target_mix_windows.jsonl']},
            'remaining_gates':['independent quality and release review','full-size GPU forward/backward/throughput','native distributed checkpoint and fault recovery']}
        with (out/'manifest.json').open('x') as handle:
            handle.write(json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2)+'\n');handle.flush();os.fsync(handle.fileno())
        return manifest
    except BaseException as primary:
        _close_pack_resources_preserving_primary(resources,primary)
        raise


class PackedDataset:
    def __init__(self,manifest_path):
        self.path=Path(manifest_path);raw=self.path.read_bytes();self.identity=hashlib.sha256(raw).hexdigest();self.manifest=json.loads(raw)
        m=self.manifest
        if m.get('schema_version')!='yuformer-sft-packs-v1' or m.get('shift')!='reader_once_S_plus_1':raise ValueError('unsupported packed data schema/shift')
        if m['num_packs']<1 or m['seq_len']<2 or m['stored_width']!=m['seq_len']+1:raise ValueError('invalid packed metadata')
        arrays={}
        for name,dtype in [('tokens','<u4'),('targets','<i4'),('boundaries','<u4'),('offsets','<u8')]:
            entry=m['files'][name];path=self.path.parent/entry['path']
            if path.resolve().parent!=self.path.parent.resolve() or path.is_symlink():raise ValueError('packed file must be a direct regular asset')
            if path.stat().st_size!=entry['bytes'] or file_sha(path)!=entry['sha256']:raise ValueError('packed asset identity mismatch')
            arrays[name]=np.memmap(path,dtype=dtype,mode='r')
        width=m['stored_width'];count=m['num_packs']
        if len(arrays['tokens'])!=count*width or len(arrays['targets'])!=count*width or len(arrays['offsets'])!=count+1:raise ValueError('packed file geometry mismatch')
        self.tokens=arrays['tokens'].reshape(count,width);self.targets=arrays['targets'].reshape(count,width)
        self.boundaries=arrays['boundaries'];self.offsets=arrays['offsets']
        if self.offsets[0]!=0 or self.offsets[-1]!=len(self.boundaries) or np.any(self.offsets[1:]<=self.offsets[:-1]):raise ValueError('invalid packed boundary index')

    def __len__(self):return self.manifest['num_packs']

    def item(self,index):
        if not 0<=index<len(self):raise IndexError('packed sample out of range')
        width=self.manifest['stored_width'];length=width-1
        bounds=self.boundaries[int(self.offsets[index]):int(self.offsets[index+1])].astype(np.int64)
        if len(bounds)<2 or bounds[0]!=0 or bounds[-1]!=width or np.any(bounds[1:]<=bounds[:-1]):raise ValueError('invalid packed conversation boundaries')
        tokens=torch.from_numpy(self.tokens[index,:-1].astype(np.int64))
        targets=torch.from_numpy(self.targets[index,1:].astype(np.int64))
        segments=torch.empty(width,dtype=torch.int64);positions=torch.empty_like(segments)
        for i,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
            segments[a:b]=i;positions[a:b]=torch.arange(b-a)
        targets[segments[:-1]!=segments[1:]]=-100
        return {'input':tokens,'segment_ids':segments[:length],'position_ids':positions[:length]},targets


class PackedCursor:
    def __init__(self,dataset,*,rank,world_size,local_batch_size):
        if world_size<1 or not 0<=rank<world_size or local_batch_size<1:raise ValueError('invalid DP geometry')
        if len(dataset)%(world_size*local_batch_size):raise ValueError('dataset tail would be silently omitted under this topology')
        self.dataset=dataset;self.rank=rank;self.world=world_size;self.batch=local_batch_size;self.consumed=0

    def __iter__(self):return self

    def __next__(self):
        if self.consumed+self.world*self.batch>len(self.dataset):raise StopIteration
        start=self.consumed+self.rank*self.batch
        values=[self.dataset.item(i) for i in range(start,start+self.batch)]
        self.consumed+=self.world*self.batch
        return {key:torch.stack([v[0][key] for v in values]) for key in values[0][0]},torch.stack([v[1] for v in values])

    def state_dict(self):return {'manifest_sha256':self.dataset.identity,'consumed_global_packs':self.consumed,'world_size':self.world,'local_batch_size':self.batch}

    def load_state_dict(self,state,*,allow_reshard=False):
        if state['manifest_sha256']!=self.dataset.identity:raise ValueError('resume dataset identity mismatch')
        if not allow_reshard and (state['world_size'],state['local_batch_size'])!=(self.world,self.batch):raise ValueError('topology changed without recorded reshard qualification')
        cursor=state['consumed_global_packs']
        if type(cursor)is not int or cursor<0 or cursor>len(self.dataset) or cursor%(self.world*self.batch):raise ValueError('unaligned or invalid global pack cursor')
        self.consumed=cursor

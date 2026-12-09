from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
from typing import Any

BASE=Path('/opt/yuformer-build/xlam_call_completion_classification_v3')
ROOT=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer')
DEFAULT_PLAN=BASE/'classification-plan.json'
INPUT=ROOT/'data/raw/posttrain_research_20261209/review/xlam_call_completion_review_v2/attempt-census-20261209-v10/review.jsonl'
CONVERSION_RECEIPT=INPUT.parent/'receipt.json'
CONVERSION_STATUS=Path('/opt/yuformer-build/xlam_call_completion_census_v10/controller_real_attempt_v10/status.json')
ROOT_RESULT=Path('/opt/yuformer-build/xlam_census_v47_root_result.json')
PUBLISHER=ROOT/'sft/src/yuformer_sft/publication.py'
GUARD=ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
GUARD_CONFIG=ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json'
OBSERVER=Path('/opt/yuformer-build/qualify_postintegration_rl_cpu_20261209_v46_1.py')
SOURCE_REPO='Salesforce/xlam-function-calling-60k'
SOURCE_REVISION='26d14ebfe18b1f7b524bd39b404b50af5dc97866'
SOURCE_FILE='xlam_function_calling_60k.json'
SOURCE_LICENSE='CC-BY-4.0'
ADAPTER_VERSION='xlam-call-completion-review-v2'
SOURCE_BYTES=96_116_570
SOURCE_SHA256='4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6'
INPUT_BYTES=144_862_986
INPUT_SHA256='a9631cb1934ad820bf24ebc497a195b35b4af866933b3bd423d1a9e0ecd72c2d'
INPUT_ROWS=60_000
EXPECTED_DUPLICATE_TOOLNAME_ROWS=260
EXPECTED_AMBIGUOUS_CALL_ROWS=147
MAX_SMALL=1<<20
MAX_LINE_BYTES=1<<20
MAX_CLASSIFICATION_BYTES=64<<20
MAX_INDEX_BYTES=64<<20
MAX_RECEIPT_BYTES=1<<20
MAX_SQLITE_PAGES=MAX_INDEX_BYTES//4096

class ReviewIntegrityError(RuntimeError):
    def __init__(self,code:str):super().__init__(code);self.code=code

def _identity(st:os.stat_result)->dict[str,Any]:
    return {'device':st.st_dev,'inode':st.st_ino,'size_bytes':st.st_size,
      'mode':stat.S_IMODE(st.st_mode),'nlink':st.st_nlink,'mtime_ns':st.st_mtime_ns,
      'ctime_ns':st.st_ctime_ns,'regular':stat.S_ISREG(st.st_mode),'symlink':stat.S_ISLNK(st.st_mode)}

def _read_small(path:Path,expected_sha:str,cap:int=MAX_SMALL)->bytes:
    before=path.lstat()
    if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode) or before.st_size>cap:
        raise ReviewIntegrityError('E_SMALL_PIN_IDENTITY_OR_SIZE')
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0))
    try:
        if _identity(os.fstat(fd))!=_identity(before):raise ReviewIntegrityError('E_SMALL_PIN_FD_PATH')
        h=hashlib.sha256();chunks=[];total=0
        while total<before.st_size:
            block=os.read(fd,min(65536,before.st_size-total))
            if not block:break
            total+=len(block);h.update(block);chunks.append(block)
        after=os.fstat(fd)
    finally:os.close(fd)
    if total!=before.st_size or _identity(after)!=_identity(before) or _identity(path.lstat())!=_identity(before):
        raise ReviewIntegrityError('E_SMALL_PIN_CHANGED')
    if h.hexdigest()!=expected_sha:raise ReviewIntegrityError('E_SMALL_PIN_SHA')
    return b''.join(chunks)

def _load_module(path:Path,raw:bytes,name:str):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None:raise ReviewIntegrityError('E_MODULE_SPEC')
    module=importlib.util.module_from_spec(spec);exec(compile(raw,str(path),'exec'),module.__dict__);return module

def _pairs(pairs):
    out={}
    for key,value in pairs:
        if key in out:raise ReviewIntegrityError('E_INPUT_DUPLICATE_JSON_KEY')
        out[key]=value
    return out

def _bad_constant(_token):raise ReviewIntegrityError('E_INPUT_NONFINITE_JSON_CONSTANT')
def _finite_float(token:str)->float:
    value=float(token)
    if not math.isfinite(value):raise ReviewIntegrityError('E_INPUT_NONFINITE_JSON_FLOAT')
    return value

def _parse_document(raw:bytes)->Any:
    try:text=raw.decode('utf-8','strict')
    except UnicodeDecodeError:raise ReviewIntegrityError('E_INPUT_INVALID_UTF8') from None
    try:return json.loads(text,object_pairs_hook=_pairs,parse_constant=_bad_constant,parse_float=_finite_float)
    except json.JSONDecodeError:raise ReviewIntegrityError('E_INPUT_INVALID_JSON') from None

def _parse_record(raw:bytes)->dict[str,Any]:
    if not raw.endswith(b'\n') or raw==b'\n':raise ReviewIntegrityError('E_INPUT_JSONL_LINE_TERMINATOR')
    value=_parse_document(raw[:-1])
    if not isinstance(value,dict):raise ReviewIntegrityError('E_INPUT_ROW_NOT_OBJECT')
    return value

def _iter_exact_jsonl(fd:int,expected_bytes:int,row_cap:int,stream_sha):
    """Frame LF-terminated JSONL without buffered read-ahead beyond expected_bytes."""
    remaining=expected_bytes;buffer=bytearray();offset=0
    while remaining:
        block=os.read(fd,min(64<<10,remaining))
        if not block:raise ReviewIntegrityError('E_INPUT_TRUNCATED')
        remaining-=len(block);buffer.extend(block)
        while True:
            end=buffer.find(b'\n')
            if end<0:break
            line_len=end+1
            if line_len>row_cap:raise ReviewIntegrityError('E_INPUT_RECORD_BYTE_CAP')
            raw=bytes(buffer[:line_len]);del buffer[:line_len]
            stream_sha.update(raw);yield offset,raw;offset+=line_len
        if len(buffer)>row_cap:raise ReviewIntegrityError('E_INPUT_RECORD_BYTE_CAP')
    if buffer:raise ReviewIntegrityError('E_INPUT_FINAL_LINE_NOT_TERMINATED')
    if offset!=expected_bytes:raise ReviewIntegrityError('E_INPUT_FRAMED_BYTE_COUNT')

def _canonical_definition(tool:dict[str,Any])->str:
    try:return json.dumps(tool,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    except (TypeError,ValueError):raise ReviewIntegrityError('E_TOOL_DEFINITION_NOT_CANONICAL_JSON') from None

def _classify(record:dict[str,Any],expected_ordinal:int)->dict[str,Any]:
    source=record.get('source');input_block=record.get('input');target=record.get('target')
    if record.get('candidate_kind')!='tool_call_completion' or record.get('training_release') is not False:
        raise ReviewIntegrityError('E_CONVERSION_ROW_KIND_OR_RELEASE')
    if (record.get('adapter_version')!=ADAPTER_VERSION or record.get('release_status')!='REVIEW_ONLY_NOT_TRAINING_RELEASE' or
        record.get('observations_present') is not False or record.get('final_assistant_answer_present') is not False or
        record.get('tool_execution_performed') is not False):
        raise ReviewIntegrityError('E_CONVERSION_RELEASE_OR_TRAJECTORY_FLAGS')
    if not isinstance(source,dict) or not isinstance(input_block,dict) or not isinstance(target,dict):
        raise ReviewIntegrityError('E_CONVERSION_TYPED_SHAPE')
    ordinal=source.get('source_ordinal');raw_sha=source.get('source_record_sha256')
    if isinstance(ordinal,bool) or not isinstance(ordinal,int) or ordinal!=expected_ordinal:
        raise ReviewIntegrityError('E_CONVERSION_ORDINAL_SEQUENCE')
    if not isinstance(raw_sha,str) or len(raw_sha)!=64 or any(c not in '0123456789abcdef' for c in raw_sha):
        raise ReviewIntegrityError('E_CONVERSION_SOURCE_ROW_SHA')
    if (source.get('repo')!=SOURCE_REPO or source.get('revision')!=SOURCE_REVISION or source.get('file')!=SOURCE_FILE or
        source.get('license')!=SOURCE_LICENSE or source.get('source_split')!='not_declared_in_row'):
        raise ReviewIntegrityError('E_CONVERSION_SOURCE_PROVENANCE')
    if not isinstance(input_block.get('query'),str):raise ReviewIntegrityError('E_CONVERSION_QUERY_SHAPE')
    tools=input_block.get('available_tools');calls=target.get('calls')
    if not isinstance(tools,list) or not isinstance(calls,list):raise ReviewIntegrityError('E_CONVERSION_ARRAY_SHAPE')
    definitions:dict[str,list[str]]={};unclassified_tools=0;unclassified_calls=0
    for tool in tools:
        if not isinstance(tool,dict) or not isinstance(tool.get('name'),str) or not tool.get('name'):
            unclassified_tools+=1;continue
        name=tool['name']
        definitions.setdefault(name,[]).append(_canonical_definition(tool))
    duplicate_groups={name:encodings for name,encodings in definitions.items() if len(encodings)>1}
    identical_groups=sum(1 for encodings in duplicate_groups.values() if len(set(encodings))==1)
    conflicting_groups=len(duplicate_groups)-identical_groups
    referenced_names=set();ambiguous_calls=0;adapter_compatible_ambiguous_calls=0
    for call in calls:
        if not isinstance(call,dict) or not isinstance(call.get('name'),str) or not call.get('name'):
            unclassified_calls+=1;continue
        name=call['name'];referenced_names.add(name)
        if name in duplicate_groups:
            ambiguous_calls+=1
            if isinstance(call.get('arguments'),dict):adapter_compatible_ambiguous_calls+=1
    referenced_duplicate_groups={name for name in duplicate_groups if name in referenced_names}
    referenced_identical=sum(1 for name in referenced_duplicate_groups if len(set(duplicate_groups[name]))==1)
    referenced_conflicting=len(referenced_duplicate_groups)-referenced_identical
    unused_identical=identical_groups-referenced_identical
    unused_conflicting=conflicting_groups-referenced_conflicting
    codes=[]
    if identical_groups:codes.append('DUPLICATE_NAME_IDENTICAL_COMPLETE_DEFINITION')
    if conflicting_groups:codes.append('DUPLICATE_NAME_CONFLICTING_COMPLETE_DEFINITION')
    if ambiguous_calls:codes.append('CALL_REFERENCES_DUPLICATE_NAME')
    if adapter_compatible_ambiguous_calls:codes.append('CALL_WITH_OBJECT_ARGUMENTS_REFERENCES_DUPLICATE_NAME')
    if duplicate_groups and not referenced_duplicate_groups:codes.append('DUPLICATE_NAMES_ONLY_UNUSED_IN_ANSWERS')
    if unclassified_tools:codes.append('UNCLASSIFIABLE_TOOL_ENTRIES_PRESENT')
    if unclassified_calls:codes.append('UNCLASSIFIABLE_CALL_ENTRIES_PRESENT')
    return {'source_ordinal':ordinal,'source_record_sha256':raw_sha,
      'tool_entry_count':len(tools),'call_entry_count':len(calls),
      'duplicate_name_group_count':len(duplicate_groups),
      'identical_complete_definition_group_count':identical_groups,
      'conflicting_complete_definition_group_count':conflicting_groups,
      'referenced_duplicate_name_group_count':len(referenced_duplicate_groups),
      'referenced_identical_definition_group_count':referenced_identical,
      'referenced_conflicting_definition_group_count':referenced_conflicting,
      'unused_identical_definition_group_count':unused_identical,
      'unused_conflicting_definition_group_count':unused_conflicting,
      'ambiguous_call_entry_count':ambiguous_calls,
      'adapter_compatible_ambiguous_call_entry_count':adapter_compatible_ambiguous_calls,
      'unclassified_tool_entry_count':unclassified_tools,
      'unclassified_call_entry_count':unclassified_calls,
      'classification_codes':codes}

def _classification_summary_row(summary:dict[str,Any])->dict[str,Any]:
    """Per-row count projection only; excludes prompt/arguments/names/row digests."""
    keys=('source_ordinal','tool_entry_count','call_entry_count','duplicate_name_group_count',
      'identical_complete_definition_group_count','conflicting_complete_definition_group_count',
      'referenced_duplicate_name_group_count','referenced_identical_definition_group_count',
      'referenced_conflicting_definition_group_count','unused_identical_definition_group_count',
      'unused_conflicting_definition_group_count','ambiguous_call_entry_count',
      'adapter_compatible_ambiguous_call_entry_count',
      'unclassified_tool_entry_count','unclassified_call_entry_count','classification_codes')
    return {'schema_version':1,**{key:summary[key] for key in keys}}

def _write_all(fd:int,data:bytes,digest,sofar:int,cap:int)->int:
    if sofar+len(data)>cap:raise ReviewIntegrityError('E_OUTPUT_BYTE_CAP')
    view=memoryview(data);total=sofar
    while view:
        n=os.write(fd,view)
        if n<=0:raise OSError('short write')
        digest.update(view[:n]);total+=n;view=view[n:]
    return total

def _strict_stat(path:Path)->dict[str,Any]:
    st=path.lstat()
    if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode) or st.st_nlink!=1:
        raise ReviewIntegrityError('E_INPUT_PATH_NOT_PRIVATE_REGULAR_FILE')
    return _identity(st)

def _hash_created_file(path:Path,cap:int)->tuple[int,str,dict[str,Any]]:
    before=_strict_stat(path)
    if before['size_bytes']>cap:raise ReviewIntegrityError('E_INDEX_BYTE_CAP')
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0))
    try:
        if _identity(os.fstat(fd))!=before:raise ReviewIntegrityError('E_OUTPUT_FD_PATH_MISMATCH')
        digest=hashlib.sha256();total=0
        while total<before['size_bytes']:
            block=os.read(fd,min(1<<20,before['size_bytes']-total))
            if not block:break
            total+=len(block);digest.update(block)
        after_fd=_identity(os.fstat(fd))
    finally:os.close(fd)
    after_path=_strict_stat(path)
    if total!=before['size_bytes'] or after_fd!=before or after_path!=before:
        raise ReviewIntegrityError('E_OUTPUT_CHANGED_WHILE_HASHING')
    return total,digest.hexdigest(),after_path

def _fsync_regular(path:Path)->None:
    before=_strict_stat(path);fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0))
    try:
        if _identity(os.fstat(fd))!=before:raise ReviewIntegrityError('E_FSYNC_FD_PATH_MISMATCH')
        os.fsync(fd)
        if _identity(os.fstat(fd))!=before or _strict_stat(path)!=before:raise ReviewIntegrityError('E_FSYNC_FILE_CHANGED')
    finally:os.close(fd)

def _open_census_descriptors(input_path:Path,class_part:Path,index_part:Path,before:dict[str,Any],*,opener=os.open,closer=os.close):
    """Open census files under one rollback stack, including failures during initialization."""
    resources=ExitStack();owned=set()
    def close_tracked(fd:int)->None:
        if fd in owned:
            owned.remove(fd);closer(fd)
    def open_tracked(path:Path,flags:int,mode:int=0o600)->int:
        fd=opener(path,flags,mode);owned.add(fd);resources.callback(close_tracked,fd);return fd
    try:
        input_fd=open_tracked(input_path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0))
        if _identity(os.fstat(input_fd))!=before:raise ReviewIntegrityError('E_INPUT_FD_PATH')
        class_fd=open_tracked(class_part,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
        index_fd=open_tracked(index_part,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
        close_tracked(index_fd)
        return resources,input_fd,class_fd,close_tracked
    except BaseException:
        resources.close()
        raise

def _validate_conversion_metadata(plan:dict[str,Any],plan_bytes:bytes,plan_sha256:str)->dict[str,Any]:
    if hashlib.sha256(plan_bytes).hexdigest()!=plan_sha256:raise ReviewIntegrityError('E_PLAN_SHA')
    if plan.get('schema_version')!=1 or not isinstance(plan.get('execution_authorized'),bool):raise ReviewIntegrityError('E_PLAN_STATE')
    if (plan.get('execution_authorized') is False and plan.get('status')!='PREPARED_NOT_RUN') or (
        plan.get('execution_authorized') is True and plan.get('status')!='AUTHORIZED_ONE_PASS_NOT_RUN'):
        raise ReviewIntegrityError('E_PLAN_STATE')
    if plan.get('source')!={'repo':SOURCE_REPO,'revision':SOURCE_REVISION,'file':SOURCE_FILE,'license':SOURCE_LICENSE,
      'bytes':SOURCE_BYTES,'sha256':SOURCE_SHA256,'rows':INPUT_ROWS,'split':'not_declared_in_row'}:
        raise ReviewIntegrityError('E_SOURCE_BINDING')
    expected_input={'path':str(INPUT),'bytes':INPUT_BYTES,'sha256':INPUT_SHA256,'rows':INPUT_ROWS}
    if plan.get('normalized_input')!=expected_input:raise ReviewIntegrityError('E_INPUT_BINDING')
    limits=plan.get('limits');expected_limits={'input_bytes':INPUT_BYTES,'input_rows':INPUT_ROWS,'record_bytes':MAX_LINE_BYTES,
      'classification_output_bytes':MAX_CLASSIFICATION_BYTES,'sqlite_index_bytes':MAX_INDEX_BYTES,
      'receipt_bytes':MAX_RECEIPT_BYTES,'address_space_bytes':128<<20,'process_tree_rss_bytes':128<<20,
      'raw_headroom_bytes_minimum':17<<30,'effective_headroom_bytes_minimum':32<<30,
      'cpu_nice':15,'cuda_visible_devices':'','thread_count':1,'wall_seconds':600,
      'root_free_bytes_minimum':1<<30,'output_filesystem_margin_bytes':1<<30}
    if not isinstance(limits,dict) or set(limits)!=set(expected_limits):raise ReviewIntegrityError('E_LIMIT_CONTRACT')
    for key,value in expected_limits.items():
        if type(limits.get(key)) is not type(value) or limits.get(key)!=value:
            raise ReviewIntegrityError('E_LIMIT_CONTRACT_'+key.upper())
    if plan.get('conversion_evidence')!={
       'root_result':{'path':str(ROOT_RESULT),'sha256':'d0fec260426d966a39203d0a29b8dcda31216d6f7ca629d3aa66f3f1f38c613a'},
       'conversion_receipt':{'path':str(CONVERSION_RECEIPT),'sha256':'368453d15b6ca27ac673e9b9467bde95465de49b79a0d5e938406f5e328c046c'},
       'conversion_status':{'path':str(CONVERSION_STATUS),'sha256':'1e3a33a968141fba4123cca8c40ba6485eb1f68ecc53563d8c154765aa2fc4a7'}}:
        raise ReviewIntegrityError('E_CONVERSION_EVIDENCE_BINDING')
    paths=plan.get('paths');pins=plan.get('source_pins')
    expected_paths={'plan':str(DEFAULT_PLAN),'worker':str(BASE/'worker.py'),'controller':str(BASE/'controller.py'),
      'tests':str(BASE/'test_classifier.py'),'publisher':str(PUBLISHER),'guard':str(GUARD),
      'guard_config':str(GUARD_CONFIG),'observer':str(OBSERVER),
      'output_directory':str(ROOT/'data/raw/posttrain_research_20261209/review/xlam_call_completion_review_v2/attempt-duplicate-toolname-classification-v3')}
    if paths!=expected_paths:raise ReviewIntegrityError('E_PATH_CONTRACT')
    if not isinstance(pins,dict) or set(pins)!={'worker_sha256','controller_sha256','tests_sha256','publisher_sha256','guard_sha256','guard_config_sha256','observer_sha256'}:
        raise ReviewIntegrityError('E_PIN_CONTRACT')
    for value in pins.values():
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ReviewIntegrityError('E_PIN_FORMAT')
    profile=plan.get('prior_classification_projection')
    if profile!={'duplicate_tool_schema_name_rows':EXPECTED_DUPLICATE_TOOLNAME_ROWS,
                 'answer_tool_name_ambiguous_rows':EXPECTED_AMBIGUOUS_CALL_ROWS,
                 'ambiguity_compatibility':'name duplicated and call arguments is an object, matching the pinned adapter flag predicate'}:
        raise ReviewIntegrityError('E_BASELINE_CLASSIFICATION_HINTS')
    output=Path(paths['output_directory'])
    if output.exists() or output.is_symlink() or output==INPUT.parent:
        raise ReviewIntegrityError('E_OUTPUT_PATH_CONFLICT')
    if plan.get('release_status')!='REVIEW_ONLY_NOT_TRAINING_RELEASE':raise ReviewIntegrityError('E_RELEASE_STATUS')
    delta=plan.get('authorization_delta')
    if plan.get('execution_authorized') is False:
        if delta is not None:raise ReviewIntegrityError('E_UNEXPECTED_AUTHORIZATION')
    else:
        required={'base_plan_path','from_plan_sha256','ticket_id','authorized_at','ticket_sha256',
          'fixture_sha256','fixture_receipt_path','fixture_receipt_sha256'}
        if not isinstance(delta,dict) or set(delta)!=required or delta.get('base_plan_path')!=str(DEFAULT_PLAN):
            raise ReviewIntegrityError('E_AUTHORIZATION_DELTA_SCHEMA')
        if (not isinstance(delta.get('ticket_id'),str) or not delta['ticket_id'] or
            not isinstance(delta.get('authorized_at'),str) or not re.fullmatch(r'[0-9a-f]{64}',str(delta.get('ticket_sha256'))) or
            delta.get('fixture_sha256')!=pins.get('tests_sha256')):
            raise ReviewIntegrityError('E_AUTHORIZATION_DELTA_FIELDS')
        base_bytes=_read_small(DEFAULT_PLAN,delta['from_plan_sha256'])
        base_plan=_parse_document(base_bytes)
        for key in ('source','normalized_input','limits','paths','source_pins','conversion_evidence','prior_classification_projection'):
            if base_plan.get(key)!=plan.get(key):raise ReviewIntegrityError('E_AUTHORIZATION_BASE_DRIFT')
        fixture_path=Path(delta['fixture_receipt_path'])
        fixture=_parse_document(_read_small(fixture_path,delta['fixture_receipt_sha256']))
        test_path=str(BASE/'test_classifier.py')
        pin=fixture.get('pins_after',{}).get(test_path,{})
        if (fixture.get('status')!='PASS_FIXTURES_ONLY' or fixture.get('controller_returncode')!=0 or
            fixture.get('child_returncode')!=0 or fixture.get('no_descendants') is not True or
            fixture.get('pins_stable') is not True or pin.get('sha256')!=pins.get('tests_sha256')):
            raise ReviewIntegrityError('E_AUTHORIZATION_FIXTURE_NOT_QUALIFIED')
    # Verify only explicitly pinned small metadata; the normalized JSONL is never opened here.
    root_result_raw=_read_small(ROOT_RESULT,plan['conversion_evidence']['root_result']['sha256'])
    conversion_raw=_read_small(CONVERSION_RECEIPT,plan['conversion_evidence']['conversion_receipt']['sha256'])
    status_raw=_read_small(CONVERSION_STATUS,plan['conversion_evidence']['conversion_status']['sha256'])
    root_result=_parse_document(root_result_raw);receipt=_parse_document(conversion_raw);status=_parse_document(status_raw)
    if (root_result.get('status')!='ACTUAL_60000_REVIEW_CONVERSION_COMPLETE_NOT_TRAINING_RELEASE' or
        root_result.get('outer_actual_returncode')!=0 or root_result.get('controller_returncode')!=0 or
        root_result.get('child_returncode')!=0 or root_result.get('training_release') is not False or
        root_result.get('source_full_passes_in_this_attempt')!=1 or root_result.get('rows',{}).get('source')!=INPUT_ROWS or
        root_result.get('review_output',{}).get('review_bytes')!=INPUT_BYTES or
        root_result.get('review_output',{}).get('review_sha256')!=INPUT_SHA256):
        raise ReviewIntegrityError('E_ROOT_CONVERSION_RESULT')
    if (receipt.get('status')!='REVIEW_CANDIDATE_NOT_TRAINING_RELEASE' or receipt.get('training_release') is not False or
        receipt.get('rows',{}).get('source')!=INPUT_ROWS or receipt.get('rows',{}).get('review')!=INPUT_ROWS or
        receipt.get('rows',{}).get('quarantine')!=0 or receipt.get('outputs',{}).get('review_bytes')!=INPUT_BYTES or
        receipt.get('outputs',{}).get('review_sha256')!=INPUT_SHA256 or receipt.get('source',{}).get('sha256')!=SOURCE_SHA256 or
        receipt.get('source',{}).get('bytes')!=SOURCE_BYTES or receipt.get('source',{}).get('repo')!=SOURCE_REPO or
        receipt.get('source',{}).get('revision')!=SOURCE_REVISION or receipt.get('source',{}).get('file')!=SOURCE_FILE or
        receipt.get('source',{}).get('license')!=SOURCE_LICENSE or
        receipt.get('adapter_sha256')!='16549bb16adc3829d0c8a2ef44e81d2fa9a63dea722dae2c4258cfc5f472bb06'):
        raise ReviewIntegrityError('E_CONVERSION_RECEIPT')
    quality=root_result.get('aggregate_projection',{}).get('quality_flag_counts',{})
    if (quality.get('DUPLICATE_TOOL_SCHEMA_NAME')!=EXPECTED_DUPLICATE_TOOLNAME_ROWS or
        quality.get('ANSWER_TOOL_NAME_AMBIGUOUS')!=EXPECTED_AMBIGUOUS_CALL_ROWS):
        raise ReviewIntegrityError('E_ROOT_BASELINE_FLAGS')
    if (status.get('status')!='PASS_REVIEW_CANDIDATE_NOT_TRAINING_RELEASE' or status.get('controller_returncode')!=0 or
        status.get('child_returncode')!=0 or status.get('training_release') is not False or
        status.get('no_descendants') is not True or status.get('cleanup_complete') is not True or
        status.get('pins_stable') is not True or status.get('plan_stable') is not True or
        status.get('census_receipt_sha256')!=plan['conversion_evidence']['conversion_receipt']['sha256']):
        raise ReviewIntegrityError('E_CONVERSION_CONTROLLER_STATUS')
    evidence_inputs=root_result.get('evidence_inputs',[])
    evidence={item.get('path'):item.get('sha256') for item in evidence_inputs if isinstance(item,dict)}
    if evidence.get(str(CONVERSION_RECEIPT))!=plan['conversion_evidence']['conversion_receipt']['sha256'] or evidence.get(str(CONVERSION_STATUS))!=plan['conversion_evidence']['conversion_status']['sha256']:
        raise ReviewIntegrityError('E_ROOT_RESULT_EVIDENCE_LINK')
    return {'root_result':root_result,'receipt':receipt,'status':status,
      'root_result_sha256':plan['conversion_evidence']['root_result']['sha256'],
      'conversion_receipt_sha256':plan['conversion_evidence']['conversion_receipt']['sha256'],
      'conversion_status_sha256':plan['conversion_evidence']['conversion_status']['sha256']}

def classify_once(plan:dict[str,Any],plan_sha256:str,publish_partial_once)->dict[str,Any]:
    input_path=Path(plan['normalized_input']['path']);output_dir=Path(plan['paths']['output_directory'])
    if output_dir.exists() or output_dir.is_symlink():raise ReviewIntegrityError('E_OUTPUT_EXISTS')
    before_st=input_path.lstat();before=_identity(before_st)
    if not before['regular'] or before['symlink'] or before['nlink']!=1 or before['size_bytes']!=INPUT_BYTES:
        raise ReviewIntegrityError('E_INPUT_IDENTITY')
    output_dir.mkdir(mode=0o700,parents=True,exist_ok=False)
    class_part=output_dir/'.classification.jsonl.partial'
    index_part=output_dir/'.identity-index.sqlite.partial'
    resources=None;input_fd=-1;class_fd=-1;close_tracked=None;conn=None
    try:
        resources,input_fd,class_fd,close_tracked=_open_census_descriptors(input_path,class_part,index_part,before)
        conn=sqlite3.connect(f'file:{index_part}?mode=rw',uri=True)
        conn.execute('PRAGMA journal_mode=DELETE');conn.execute('PRAGMA synchronous=FULL')
        conn.execute('PRAGMA temp_store=FILE');conn.execute('PRAGMA cache_size=-4096')
        conn.execute('PRAGMA page_size=4096');conn.execute(f'PRAGMA max_page_count={MAX_SQLITE_PAGES}')
        conn.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL) WITHOUT ROWID')
        conn.execute('''CREATE TABLE classified_rows(
          source_ordinal INTEGER PRIMARY KEY,normalized_byte_offset INTEGER NOT NULL,normalized_record_bytes INTEGER NOT NULL,
          normalized_line_sha256 TEXT NOT NULL,source_record_sha256 TEXT NOT NULL,
          duplicate_name_group_count INTEGER NOT NULL,identical_definition_group_count INTEGER NOT NULL,
          conflicting_definition_group_count INTEGER NOT NULL,referenced_duplicate_group_count INTEGER NOT NULL,
          referenced_identical_group_count INTEGER NOT NULL,referenced_conflicting_group_count INTEGER NOT NULL,
          unused_identical_group_count INTEGER NOT NULL,unused_conflicting_group_count INTEGER NOT NULL,
          ambiguous_call_entry_count INTEGER NOT NULL,adapter_compatible_ambiguous_call_entry_count INTEGER NOT NULL,
          unclassified_tool_entry_count INTEGER NOT NULL,
          unclassified_call_entry_count INTEGER NOT NULL)''')
        conn.execute('CREATE INDEX idx_conflicting_duplicate_rows ON classified_rows(conflicting_definition_group_count) WHERE conflicting_definition_group_count>0')
        conn.execute('CREATE INDEX idx_ambiguous_call_rows ON classified_rows(ambiguous_call_entry_count) WHERE ambiguous_call_entry_count>0')
        conn.execute('CREATE INDEX idx_unused_duplicate_rows ON classified_rows(unused_identical_group_count,unused_conflicting_group_count) WHERE unused_identical_group_count>0 OR unused_conflicting_group_count>0')
        source_hash=hashlib.sha256();class_hash=hashlib.sha256();input_bytes=class_bytes=rows=0
        counts={'rows_with_duplicate_name_groups':0,'rows_with_identical_definition_groups':0,
          'rows_with_conflicting_definition_groups':0,'rows_with_ambiguous_calls':0,
          'rows_with_adapter_compatible_ambiguity':0,
          'rows_with_only_unused_duplicate_groups':0,'duplicate_name_groups':0,
          'identical_complete_definition_groups':0,'conflicting_complete_definition_groups':0,
          'referenced_duplicate_groups':0,'referenced_identical_definition_groups':0,
          'referenced_conflicting_definition_groups':0,'unused_identical_definition_groups':0,
          'unused_conflicting_definition_groups':0,'ambiguous_call_entries':0,'adapter_compatible_ambiguous_call_entries':0,
          'unclassified_tool_entries':0,'unclassified_call_entries':0}
        for line_offset,raw in _iter_exact_jsonl(input_fd,INPUT_BYTES,MAX_LINE_BYTES,source_hash):
            input_bytes+=len(raw);rows+=1
            if rows>INPUT_ROWS:raise ReviewIntegrityError('E_INPUT_ROWS_OVER')
            record=_parse_record(raw);summary=_classify(record,rows)
            codes=set(summary['classification_codes'])
            counts['rows_with_duplicate_name_groups']+=int(summary['duplicate_name_group_count']>0)
            counts['rows_with_identical_definition_groups']+=int(summary['identical_complete_definition_group_count']>0)
            counts['rows_with_conflicting_definition_groups']+=int(summary['conflicting_complete_definition_group_count']>0)
            counts['rows_with_ambiguous_calls']+=int(summary['ambiguous_call_entry_count']>0)
            counts['rows_with_adapter_compatible_ambiguity']+=int(summary['adapter_compatible_ambiguous_call_entry_count']>0)
            counts['rows_with_only_unused_duplicate_groups']+=int('DUPLICATE_NAMES_ONLY_UNUSED_IN_ANSWERS' in codes)
            counts['duplicate_name_groups']+=summary['duplicate_name_group_count']
            counts['identical_complete_definition_groups']+=summary['identical_complete_definition_group_count']
            counts['conflicting_complete_definition_groups']+=summary['conflicting_complete_definition_group_count']
            counts['referenced_duplicate_groups']+=summary['referenced_duplicate_name_group_count']
            counts['referenced_identical_definition_groups']+=summary['referenced_identical_definition_group_count']
            counts['referenced_conflicting_definition_groups']+=summary['referenced_conflicting_definition_group_count']
            counts['unused_identical_definition_groups']+=summary['unused_identical_definition_group_count']
            counts['unused_conflicting_definition_groups']+=summary['unused_conflicting_definition_group_count']
            counts['ambiguous_call_entries']+=summary['ambiguous_call_entry_count']
            counts['adapter_compatible_ambiguous_call_entries']+=summary['adapter_compatible_ambiguous_call_entry_count']
            counts['unclassified_tool_entries']+=summary['unclassified_tool_entry_count']
            counts['unclassified_call_entries']+=summary['unclassified_call_entry_count']
            output=_classification_summary_row(summary)
            encoded=(json.dumps(output,sort_keys=True,separators=(',',':'))+'\n').encode('utf-8')
            class_bytes=_write_all(class_fd,encoded,class_hash,class_bytes,MAX_CLASSIFICATION_BYTES)
            normalized_line_hash=hashlib.sha256(raw).hexdigest()
            conn.execute('INSERT INTO classified_rows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(
              rows,line_offset,len(raw),normalized_line_hash,summary['source_record_sha256'],
              summary['duplicate_name_group_count'],summary['identical_complete_definition_group_count'],
              summary['conflicting_complete_definition_group_count'],summary['referenced_duplicate_name_group_count'],
              summary['referenced_identical_definition_group_count'],summary['referenced_conflicting_definition_group_count'],
              summary['unused_identical_definition_group_count'],summary['unused_conflicting_definition_group_count'],
              summary['ambiguous_call_entry_count'],summary['adapter_compatible_ambiguous_call_entry_count'],
              summary['unclassified_tool_entry_count'],summary['unclassified_call_entry_count']))
            if rows%500==0:conn.commit()
        if input_bytes!=INPUT_BYTES or rows!=INPUT_ROWS or source_hash.hexdigest()!=INPUT_SHA256:
            raise ReviewIntegrityError('E_INPUT_SIZE_ROW_OR_SHA_MISMATCH')
        if counts['rows_with_duplicate_name_groups']!=EXPECTED_DUPLICATE_TOOLNAME_ROWS:
            raise ReviewIntegrityError('E_DUPLICATE_GROUP_ROW_BASELINE_MISMATCH')
        if counts['rows_with_adapter_compatible_ambiguity']!=EXPECTED_AMBIGUOUS_CALL_ROWS:
            raise ReviewIntegrityError('E_AMBIGUOUS_CALL_ROW_BASELINE_MISMATCH')
        conn.execute('INSERT INTO metadata VALUES (?,?)',('schema_version','1'))
        conn.execute('INSERT INTO metadata VALUES (?,?)',('classification_version','xlam-duplicate-toolname-classification-v3'))
        conn.execute('INSERT INTO metadata VALUES (?,?)',('source_split','not_declared_in_row'))
        conn.execute('INSERT INTO metadata VALUES (?,?)',('input_path',str(input_path)))
        conn.execute('INSERT INTO metadata VALUES (?,?)',('input_sha256',INPUT_SHA256))
        conn.execute('INSERT INTO metadata VALUES (?,?)',('conversion_receipt_sha256',plan['conversion_evidence']['conversion_receipt']['sha256']))
        conn.execute('INSERT INTO metadata VALUES (?,?)',('plan_sha256',plan_sha256))
        conn.commit();conn.close();conn=None
        os.fsync(class_fd);close_tracked(class_fd);class_fd=-1
        _fsync_regular(index_part)
        after_fd=os.fstat(input_fd)
        after_stat=input_path.lstat();after=_identity(after_stat)
        if _identity(after_fd)!=before or after!=before:raise ReviewIntegrityError('E_INPUT_CHANGED_DURING_CENSUS')
        class_method=publish_partial_once(class_part,output_dir/'classification.jsonl')
        index_method=publish_partial_once(index_part,output_dir/'identity-index.sqlite')
        index_size,index_sha,index_identity=_hash_created_file(output_dir/'identity-index.sqlite',MAX_INDEX_BYTES)
        receipt={'schema_version':1,'status':'CLASSIFICATION_REVIEW_ONLY_NOT_TRAINING_RELEASE','training_release':False,
          'classification_version':'xlam-duplicate-toolname-classification-v3',
          'source':{'repo':SOURCE_REPO,'revision':SOURCE_REVISION,'file':SOURCE_FILE,'license':SOURCE_LICENSE,
            'split':'not_declared_in_row','original_source_bytes':SOURCE_BYTES,'original_source_sha256':SOURCE_SHA256},
          'conversion_input':{'path':str(input_path),'bytes':input_bytes,'sha256':source_hash.hexdigest(),
            'rows':rows,'identity_before':before,'identity_after':after,
            'conversion_receipt_sha256':plan['conversion_evidence']['conversion_receipt']['sha256'],
            'conversion_status_sha256':plan['conversion_evidence']['conversion_status']['sha256'],
            'root_result_sha256':plan['conversion_evidence']['root_result']['sha256']},
          'classification':{'source_rows':rows,'conserved':True,'counts':counts,
            'prior_adapter_flag_baseline':{'duplicate_tool_schema_name_rows':EXPECTED_DUPLICATE_TOOLNAME_ROWS,
              'answer_tool_name_ambiguous_rows':EXPECTED_AMBIGUOUS_CALL_ROWS,'matched':True},
            'definition_equality':'Exact canonical JSON equality of the full tool object; object keys sorted; array order retained.',
            'ambiguous_reference':'An answer call references a tool name occurring more than once, regardless of definition equality.',
            'semantic_execution_validation':False,'tool_calls_executed':False,'answers_verified':False},
          'outputs':{'classification_jsonl_bytes':class_bytes,'classification_jsonl_sha256':class_hash.hexdigest(),
            'classification_publication_method':class_method,'private_sqlite_index_bytes':index_size,
            'private_sqlite_index_sha256':index_sha,'private_sqlite_index_identity':index_identity,
            'private_sqlite_index_identity_phase':'published_final',
            'private_sqlite_index_publication_method':index_method},
          'limits':{'input_bytes':INPUT_BYTES,'input_rows':INPUT_ROWS,'record_bytes':MAX_LINE_BYTES,
            'classification_output_bytes':MAX_CLASSIFICATION_BYTES,'sqlite_index_bytes':MAX_INDEX_BYTES,
            'sqlite_cache_bytes':4<<20,'address_space_bytes':128<<20},
          'privacy':'No prompts, answer arguments, tool names, row identifiers, or per-row hashes appear in the public receipt; per-row byte offsets and hashes are private in the SQLite index.',
          'release_status':'NOT_ISSUED','not_established':['tool execution correctness','answer correctness','contamination clearance','train/eval split','training release']}
        receipt_bytes=(json.dumps(receipt,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
        if len(receipt_bytes)>MAX_RECEIPT_BYTES:raise ReviewIntegrityError('E_RECEIPT_CAP')
        receipt_part=output_dir/'.receipt.json.partial';rfd=os.open(receipt_part,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
        try:
            view=memoryview(receipt_bytes)
            while view:
                n=os.write(rfd,view)
                if n<=0:raise OSError('short receipt write')
                view=view[n:]
            os.fsync(rfd)
        finally:os.close(rfd)
        publish_partial_once(receipt_part,output_dir/'receipt.json')
        return receipt
    finally:
        if conn is not None:
            try:conn.close()
            except sqlite3.Error:pass
        if resources is not None:resources.close()

def main(argv=None)->int:
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,default=DEFAULT_PLAN)
    parser.add_argument('--expected-plan-sha256',required=True)
    mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--preflight-only',action='store_true');mode.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv)
    try:
        plan_raw=_read_small(args.plan,args.expected_plan_sha256)
        plan=_parse_document(plan_raw)
        _validate_conversion_metadata(plan,plan_raw,args.expected_plan_sha256)
        if args.preflight_only:
            print(json.dumps({'status':'METADATA_PREFLIGHT_PASS_NO_REVIEW_INPUT_OPEN','input_read_started':False},sort_keys=True));return 0
        if plan.get('execution_authorized') is not True:raise ReviewIntegrityError('E_CLASSIFICATION_NOT_AUTHORIZED')
        if os.environ.get('XLAM_CLASSIFICATION_CONTROLLER_PLAN_SHA256')!=args.expected_plan_sha256:
            raise ReviewIntegrityError('E_CLASSIFICATION_CONTROLLER_ATTESTATION')
        raw=_read_small(PUBLISHER,plan['source_pins']['publisher_sha256'])
        publisher=_load_module(PUBLISHER,raw,'xlam_classification_write_once_publisher')
        result=classify_once(plan,args.expected_plan_sha256,publisher.publish_partial_once)
        print(json.dumps({'status':result['status'],'source_rows':result['classification']['source_rows'],
          'classification_sha256':result['outputs']['classification_jsonl_sha256'],
          'private_index_sha256':result['outputs']['private_sqlite_index_sha256']},sort_keys=True));return 0
    except BaseException as exc:
        code=getattr(exc,'code','E_UNEXPECTED_'+type(exc).__name__.upper())
        print(str(code),file=sys.stderr);return 1

if __name__=='__main__':raise SystemExit(main())

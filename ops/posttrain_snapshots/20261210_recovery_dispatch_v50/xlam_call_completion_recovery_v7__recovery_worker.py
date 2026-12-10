from __future__ import annotations
import argparse, errno, hashlib, importlib.util, json, math, os, re, sqlite3, stat, sys
from pathlib import Path
from urllib.parse import quote
from typing import Any

BASE=Path('/opt/yuformer-build/xlam_call_completion_recovery_v7')
ROOT=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer')
DEFAULT_PLAN=BASE/'recovery-plan.json'
V3_BASE=Path('/opt/yuformer-build/xlam_call_completion_classification_v3')
CLASSIFIER_PLAN=V3_BASE/'classification-plan.json'
CLASSIFIER_EXECUTED_PLAN=V3_BASE/'root-actual-v3-authorized-plan.json'
CLASSIFIER_TICKET=V3_BASE/'root-actual-v3-one-pass-ticket.json'
CLASSIFIER_FIXTURE=V3_BASE/'fixture_attempt_v3/status.json'
CLASSIFIER_WORKER=V3_BASE/'worker.py'
CLASSIFIER_STATUS=V3_BASE/'controller_real_attempt_v3/status.json'
ROOT_RESULT=Path('/opt/yuformer-build/xlam_census_v47_root_result.json')
NORMALIZED_INPUT_PATH=ROOT/'data/raw/posttrain_research_20261209/review/xlam_call_completion_review_v2/attempt-census-20261209-v10/review.jsonl'
CLASSIFIER_OUTPUT=ROOT/'data/raw/posttrain_research_20261209/review/xlam_call_completion_review_v2/attempt-duplicate-toolname-classification-v3/classification.jsonl'
PARTIAL_INDEX=ROOT/'data/raw/posttrain_research_20261209/review/xlam_call_completion_review_v2/attempt-duplicate-toolname-classification-v3/.identity-index.sqlite.partial'
CLASSIFIER_FINAL_INDEX=CLASSIFIER_OUTPUT.parent/'identity-index.sqlite'
CLASSIFIER_OUTPUT_RECEIPT=CLASSIFIER_OUTPUT.parent/'receipt.json'
PUBLISHER=ROOT/'sft/src/yuformer_sft/publication.py'
SOURCE_REPO='Salesforce/xlam-function-calling-60k';SOURCE_REVISION='26d14ebfe18b1f7b524bd39b404b50af5dc97866'
SOURCE_FILE='xlam_function_calling_60k.json';SOURCE_LICENSE='CC-BY-4.0'
SOURCE_BYTES=96_116_570;SOURCE_SHA256='4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6'
NORMALIZED_BYTES=144_862_986;NORMALIZED_SHA256='a9631cb1934ad820bf24ebc497a195b35b4af866933b3bd423d1a9e0ecd72c2d'
ROWS=60_000;CLASS_BYTES=36_978_980;PARTIAL_INDEX_BYTES=9_879_552
MAX_SMALL=1<<20;MAX_LINE=1<<20;MAX_INDEX=64<<20;MAX_RECEIPT=1<<20
MAX_ROW_FIELD=999_999;TOOLS_SUM=168_870;CALLS_SUM=100_011;DUPLICATE_ROWS=260;AMBIGUOUS_ROWS=147
CLASSIFIER_DB_COLUMNS=['source_ordinal','normalized_byte_offset','normalized_record_bytes','normalized_line_sha256','source_record_sha256',
 'duplicate_name_group_count','identical_definition_group_count','conflicting_definition_group_count','referenced_duplicate_group_count',
 'referenced_identical_group_count','referenced_conflicting_group_count','unused_identical_group_count','unused_conflicting_group_count',
 'ambiguous_call_entry_count','adapter_compatible_ambiguous_call_entry_count','unclassified_tool_entry_count','unclassified_call_entry_count']
V3_PLAN_SHA256='c1898fae1db77109e180666b06244faa9107d5c7fe63d67910a74c5ab30e5904'
V3_EXECUTED_PLAN_SHA256='c4f9f9649eae6ac0a68ec7b56d6947681f2478b40bddb58de2b2ef48d3615703'
V3_TICKET_SHA256='d0662246c7e61ef298310bbd270076a04267a0717979de12047ed8536abe8002'
V3_FIXTURE_SHA256='2d57fd978321dbc22887da225cdde70244f5e44486ca7e2ccffc2db644f9a5cb'
V3_WORKER_SHA256='ef5cfae179b71e934e4b7a9961556502c42420d5935d73a938b10af16bbc0aa3'
V3_STATUS_SHA256='c59dfeb16cfa0e6d0fdcc9c8f6574d30b20aea8e69b3970067f4f37d3518b55b'
ROOT_RESULT_SHA256='d0fec260426d966a39203d0a29b8dcda31216d6f7ca629d3aa66f3f1f38c613a'
PUBLISHER_SHA256='78fd3417797078b17127b0164bf6f97ec601a2a989b12843831e76ee303c0052'

class RecoveryFailure(RuntimeError):
    def __init__(self,code:str):super().__init__(code);self.code=code

def _identity(st:os.stat_result)->dict[str,Any]:
    return {'device':st.st_dev,'inode':st.st_ino,'size_bytes':st.st_size,'mode':stat.S_IMODE(st.st_mode),
      'nlink':st.st_nlink,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns,
      'regular':stat.S_ISREG(st.st_mode),'symlink':stat.S_ISLNK(st.st_mode)}
def _pairs(pairs):
    out={}
    for key,value in pairs:
        if key in out:raise RecoveryFailure('E_JSON_DUPLICATE_KEY')
        out[key]=value
    return out
def _bad_constant(_value):raise RecoveryFailure('E_JSON_NONFINITE_CONSTANT')
def _finite_float(value:str)->float:
    number=float(value)
    if not math.isfinite(number):raise RecoveryFailure('E_JSON_NONFINITE_FLOAT')
    return number
def _strict_json(raw:bytes):
    try:text=raw.decode('utf-8','strict')
    except UnicodeDecodeError:raise RecoveryFailure('E_JSON_UTF8') from None
    try:return json.loads(text,object_pairs_hook=_pairs,parse_constant=_bad_constant,parse_float=_finite_float)
    except json.JSONDecodeError:raise RecoveryFailure('E_JSON_SYNTAX') from None
def _read_small(path:Path,expected_sha:str,cap:int=MAX_SMALL)->bytes:
    before=path.lstat()
    if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode) or before.st_size>cap:raise RecoveryFailure('E_METADATA_IDENTITY_OR_CAP')
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0));parts=[];count=0;digest=hashlib.sha256()
    try:
        if _identity(os.fstat(fd))!=_identity(before):raise RecoveryFailure('E_METADATA_FD_PATH')
        while count<before.st_size:
            block=os.read(fd,min(65536,before.st_size-count))
            if not block:break
            count+=len(block);digest.update(block);parts.append(block)
        after=os.fstat(fd)
    finally:os.close(fd)
    if count!=before.st_size or _identity(after)!=_identity(before) or _identity(path.lstat())!=_identity(before):raise RecoveryFailure('E_METADATA_CHANGED')
    if digest.hexdigest()!=expected_sha:raise RecoveryFailure('E_METADATA_SHA')
    return b''.join(parts)
def _module(path:Path,raw:bytes,name:str):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None:raise RecoveryFailure('E_PUBLISHER_MODULE')
    module=importlib.util.module_from_spec(spec);exec(compile(raw,str(path),'exec'),module.__dict__);return module
def _safe_capsule(exc:BaseException,context:dict[str,Any])->dict[str,Any]:
    err=getattr(exc,'errno',None) if isinstance(exc,OSError) else None
    return {'status':'RECOVERY_FAILED_CLOSED','phase':context.get('phase','unknown'),
      'exception_type':type(exc).__name__,'errno':err if type(err) is int else None,
      'errno_name':errno.errorcode.get(err,'UNKNOWN') if type(err) is int else None,
      'rows_processed':int(context.get('rows_processed',0)),
      'classification_bytes_read':int(context.get('classification_bytes_read',0)),
      'partial_index_bytes_read':int(context.get('partial_index_bytes_read',0)),
      'index_copy_bytes_written':int(context.get('index_copy_bytes_written',0)),
      'source_content_in_capsule':False}
def _require_private_regular(path:Path,expected_bytes:int|None=None)->dict[str,Any]:
    st=path.lstat();ident=_identity(st)
    if not ident['regular'] or ident['symlink'] or ident['nlink']!=1:raise RecoveryFailure('E_ARTIFACT_NOT_PRIVATE_REGULAR')
    if expected_bytes is not None and ident['size_bytes']!=expected_bytes:raise RecoveryFailure('E_ARTIFACT_SIZE')
    return ident
def _decode_mount_path(value:str)->str:return re.sub(r'\\([0-7]{3})',lambda m:chr(int(m.group(1),8)),value)
def _mount_type_for(path:Path,mountinfo:bytes)->str:
    try:text=mountinfo.decode('utf-8','strict')
    except UnicodeDecodeError:raise RecoveryFailure('E_MOUNTINFO_UTF8') from None
    target=Path(os.path.realpath(path));candidates=[]
    for line in text.splitlines():
        fields=line.split()
        if '-' not in fields or len(fields)>128:continue
        sep=fields.index('-')
        if sep<6 or sep+1>=len(fields):continue
        mountpoint=Path(_decode_mount_path(fields[4]))
        try:target.relative_to(mountpoint)
        except ValueError:continue
        candidates.append((len(str(mountpoint)),fields[sep+1]))
    if not candidates:raise RecoveryFailure('E_MOUNT_NOT_FOUND')
    return max(candidates)[1]
def _require_local_filesystem(path:Path,mountinfo:bytes|None=None)->str:
    if mountinfo is None:
        fd=os.open('/proc/self/mountinfo',os.O_RDONLY|getattr(os,'O_NOFOLLOW',0));parts=[];total=0
        try:
            while total<1<<20:
                block=os.read(fd,min(65536,(1<<20)-total))
                if not block:break
                total+=len(block);parts.append(block)
            if total>=1<<20:raise RecoveryFailure('E_MOUNTINFO_CAP')
        finally:os.close(fd)
        mountinfo=b''.join(parts)
    fs_type=_mount_type_for(path,mountinfo)
    if fs_type not in {'ext2','ext3','ext4','xfs','btrfs','tmpfs','overlay','zfs','f2fs','ramfs'}:
        raise RecoveryFailure('E_OUTPUT_FILESYSTEM_NOT_LOCAL')
    return fs_type
def _copy_partial_once(source:Path,destination:Path,expected_bytes:int,context:dict[str,Any])->dict[str,Any]:
    before=_require_private_regular(source,expected_bytes);sfd=os.open(source,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0))
    dfd=-1;source_hash=hashlib.sha256();copy_hash=hashlib.sha256();read_total=written_total=0
    try:
        if _identity(os.fstat(sfd))!=before:raise RecoveryFailure('E_PARTIAL_SOURCE_FD_PATH')
        dfd=os.open(destination,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0),0o600)
        while read_total<expected_bytes:
            block=os.read(sfd,min(1<<20,expected_bytes-read_total))
            if not block:raise RecoveryFailure('E_PARTIAL_SOURCE_TRUNCATED')
            read_total+=len(block);context['partial_index_bytes_read']=read_total;source_hash.update(block)
            view=memoryview(block)
            while view:
                amount=os.write(dfd,view)
                if amount<=0:raise OSError('short write')
                copy_hash.update(view[:amount]);written_total+=amount;context['index_copy_bytes_written']=written_total;view=view[amount:]
        os.fsync(dfd);after_fd=_identity(os.fstat(sfd));after_path=_require_private_regular(source,expected_bytes)
        dest_fd=_identity(os.fstat(dfd));dest_path=_require_private_regular(destination,expected_bytes)
        if after_fd!=before or after_path!=before:raise RecoveryFailure('E_PARTIAL_SOURCE_CHANGED')
        if dest_fd!=dest_path or dest_path['size_bytes']!=written_total or source_hash.hexdigest()!=copy_hash.hexdigest():raise RecoveryFailure('E_PARTIAL_COPY_MISMATCH')
        return {'source_identity_before':before,'source_identity_after':after_path,'source_sha256':source_hash.hexdigest(),
          'bytes_read':read_total,'copy_identity_before_publish':dest_path,'copy_sha256':copy_hash.hexdigest(),'bytes_written':written_total}
    finally:
        if dfd>=0:os.close(dfd)
        os.close(sfd)
def _hash_final_file(path:Path,cap:int)->tuple[int,str,dict[str,Any]]:
    before=_require_private_regular(path)
    if before['size_bytes']>cap:raise RecoveryFailure('E_FINAL_INDEX_CAP')
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0));digest=hashlib.sha256();count=0
    try:
        if _identity(os.fstat(fd))!=before:raise RecoveryFailure('E_FINAL_INDEX_FD_PATH')
        while count<before['size_bytes']:
            block=os.read(fd,min(1<<20,before['size_bytes']-count))
            if not block:break
            count+=len(block);digest.update(block)
        after_fd=_identity(os.fstat(fd))
    finally:os.close(fd)
    after_path=_require_private_regular(path)
    if count!=before['size_bytes'] or after_fd!=before or after_path!=before:raise RecoveryFailure('E_FINAL_INDEX_CHANGED')
    return count,digest.hexdigest(),after_path
def _iter_exact_lines(fd:int,expected_bytes:int,row_cap:int,context:dict[str,Any],digest):
    remaining=expected_bytes;buffer=bytearray();count=0
    while remaining:
        block=os.read(fd,min(1<<16,remaining))
        if not block:raise RecoveryFailure('E_CLASSIFICATION_TRUNCATED')
        remaining-=len(block);count+=len(block);context['classification_bytes_read']=count;digest.update(block);buffer.extend(block)
        while True:
            end=buffer.find(b'\n')
            if end<0:break
            size=end+1
            if size>row_cap:raise RecoveryFailure('E_CLASSIFICATION_ROW_CAP')
            raw=bytes(buffer[:size]);del buffer[:size];yield raw
        if len(buffer)>row_cap:raise RecoveryFailure('E_CLASSIFICATION_ROW_CAP')
    if buffer:raise RecoveryFailure('E_CLASSIFICATION_FINAL_NEWLINE')
    if count!=expected_bytes:raise RecoveryFailure('E_CLASSIFICATION_BYTE_COUNT')
def _expected_codes(row:dict[str,Any])->list[str]:
    codes=[]
    if row['identical_definition_group_count']>0:codes.append('DUPLICATE_NAME_IDENTICAL_COMPLETE_DEFINITION')
    if row['conflicting_definition_group_count']>0:codes.append('DUPLICATE_NAME_CONFLICTING_COMPLETE_DEFINITION')
    if row['ambiguous_call_entry_count']>0:codes.append('CALL_REFERENCES_DUPLICATE_NAME')
    if row['adapter_compatible_ambiguous_call_entry_count']>0:codes.append('CALL_WITH_OBJECT_ARGUMENTS_REFERENCES_DUPLICATE_NAME')
    if row['duplicate_name_group_count']>0 and row['referenced_duplicate_group_count']==0:codes.append('DUPLICATE_NAMES_ONLY_UNUSED_IN_ANSWERS')
    if row['unclassified_tool_entry_count']>0:codes.append('UNCLASSIFIABLE_TOOL_ENTRIES_PRESENT')
    if row['unclassified_call_entry_count']>0:codes.append('UNCLASSIFIABLE_CALL_ENTRIES_PRESENT')
    return codes
def _projection_from_db(row:tuple)->dict[str,Any]:
    (ordinal,_offset,_rowbytes,_line_sha,_source_sha,duplicate,identical,conflicting,referenced,ref_identical,
     ref_conflicting,unused_identical,unused_conflicting,ambiguous,adapter_ambiguous,unclassified_tools,unclassified_calls)=row
    decision={'duplicate_name_group_count':duplicate,'identical_definition_group_count':identical,
      'conflicting_definition_group_count':conflicting,'referenced_duplicate_group_count':referenced,
      'referenced_identical_group_count':ref_identical,'referenced_conflicting_group_count':ref_conflicting,
      'ambiguous_call_entry_count':ambiguous,'adapter_compatible_ambiguous_call_entry_count':adapter_ambiguous,
      'unclassified_tool_entry_count':unclassified_tools,'unclassified_call_entry_count':unclassified_calls}
    codes=_expected_codes(decision)
    return {'schema_version':1,'source_ordinal':ordinal,'duplicate_name_group_count':duplicate,
      'identical_complete_definition_group_count':identical,'conflicting_complete_definition_group_count':conflicting,
      'referenced_duplicate_name_group_count':referenced,'referenced_identical_definition_group_count':ref_identical,
      'referenced_conflicting_definition_group_count':ref_conflicting,'unused_identical_definition_group_count':unused_identical,
      'unused_conflicting_definition_group_count':unused_conflicting,'ambiguous_call_entry_count':ambiguous,
      'adapter_compatible_ambiguous_call_entry_count':adapter_ambiguous,'unclassified_tool_entry_count':unclassified_tools,
      'unclassified_call_entry_count':unclassified_calls,'classification_codes':codes}
def _valid_hex64(value:Any)->bool:return isinstance(value,str) and re.fullmatch(r'[0-9a-f]{64}',value) is not None
def _validate_authorized_classifier_pair(base_plan:dict,executed_plan:dict,base_sha:str,executed_sha:str)->str:
    if not _valid_hex64(base_sha) or not _valid_hex64(executed_sha) or base_sha==executed_sha:
        raise RecoveryFailure('E_CLASSIFIER_PLAN_SHA_DISTINCTION')
    if base_plan.get('status')!='PREPARED_NOT_RUN' or base_plan.get('execution_authorized') is not False or base_plan.get('authorization_delta') is not None:
        raise RecoveryFailure('E_CLASSIFIER_BASE_PLAN_STATE')
    if executed_plan.get('status')!='AUTHORIZED_ONE_PASS_NOT_RUN' or executed_plan.get('execution_authorized') is not True:
        raise RecoveryFailure('E_CLASSIFIER_EXECUTED_PLAN_STATE')
    delta=executed_plan.get('authorization_delta')
    allowed={'authorization_delta','execution_authorized','status'}
    if {k:v for k,v in executed_plan.items() if k not in allowed}!={k:v for k,v in base_plan.items() if k not in allowed}:
        raise RecoveryFailure('E_CLASSIFIER_AUTHORIZATION_DRIFT')
    required={'base_plan_path','from_plan_sha256','ticket_id','authorized_at','ticket_sha256','fixture_sha256','fixture_receipt_path','fixture_receipt_sha256'}
    if not isinstance(delta,dict) or set(delta)!=required or delta.get('base_plan_path')!=str(CLASSIFIER_PLAN) or delta.get('from_plan_sha256')!=base_sha:
        raise RecoveryFailure('E_CLASSIFIER_AUTHORIZATION_DELTA')
    if (delta.get('ticket_id')!='ROOT-XLAM-CLASSIFICATION-20261209-V3-ONE-PASS' or delta.get('ticket_sha256')!=V3_TICKET_SHA256 or
        delta.get('fixture_sha256')!='36b83323b9408383cced310e8eec299faa80c4df2492812474d041109c6c8e91' or
        delta.get('fixture_receipt_path')!=str(CLASSIFIER_FIXTURE) or delta.get('fixture_receipt_sha256')!=V3_FIXTURE_SHA256):
        raise RecoveryFailure('E_CLASSIFIER_AUTHORIZATION_DELTA_BINDING')
    return executed_sha

def _validate_classifier_execution_evidence(plan:dict)->dict[str,Any]:
    prior=plan['prior_evidence']
    base_raw=_read_small(CLASSIFIER_PLAN,V3_PLAN_SHA256);executed_raw=_read_small(CLASSIFIER_EXECUTED_PLAN,V3_EXECUTED_PLAN_SHA256)
    ticket_raw=_read_small(CLASSIFIER_TICKET,V3_TICKET_SHA256);fixture_raw=_read_small(CLASSIFIER_FIXTURE,V3_FIXTURE_SHA256)
    base_plan=_strict_json(base_raw);executed_plan=_strict_json(executed_raw);ticket=_strict_json(ticket_raw);fixture=_strict_json(fixture_raw)
    executed_sha=_validate_authorized_classifier_pair(base_plan,executed_plan,hashlib.sha256(base_raw).hexdigest(),hashlib.sha256(executed_raw).hexdigest())
    if executed_sha!=prior['classifier_executed_plan_sha256']:raise RecoveryFailure('E_CLASSIFIER_EXECUTED_PLAN_BINDING')
    if set(ticket)!= {'authority','authorized_at','classification_jsonl_cap_bytes','input','input_full_passes_maximum','input_payload_bytes_maximum',
        'new_index_final_hash_passes_maximum','new_index_hash_bytes_maximum','old_raw_or_index_reads','output_directory','private_index_cap_bytes',
        'resource_contract','schema_version','source_identity_method','ticket_id','tool_execution','training_release'}:
        raise RecoveryFailure('E_CLASSIFIER_TICKET_SCHEMA')
    if (ticket.get('ticket_id')!=executed_plan['authorization_delta']['ticket_id'] or ticket.get('authorized_at')!=executed_plan['authorization_delta']['authorized_at'] or
        ticket.get('input')!={'bytes':NORMALIZED_BYTES,'path':str(NORMALIZED_INPUT_PATH),'rows':ROWS,'sha256':NORMALIZED_SHA256} or
        ticket.get('training_release') is not False or ticket.get('tool_execution') is not False or ticket.get('old_raw_or_index_reads') is not False):
        raise RecoveryFailure('E_CLASSIFIER_TICKET_BINDING')
    fixture_test_path=str(V3_BASE/'test_classifier.py')
    if (fixture.get('status')!='PASS_FIXTURES_ONLY' or fixture.get('controller_returncode')!=0 or fixture.get('child_returncode')!=0 or
        fixture.get('no_descendants') is not True or fixture.get('pins_stable') is not True or
        fixture.get('pins_after',{}).get(fixture_test_path,{}).get('sha256')!=executed_plan['source_pins']['tests_sha256']):
        raise RecoveryFailure('E_CLASSIFIER_FIXTURE_BINDING')
    return {'base_plan':base_plan,'executed_plan':executed_plan,'executed_plan_sha256':executed_sha}

def _validate_db_metadata(connection,plan:dict)->None:
    if connection.execute('PRAGMA quick_check').fetchone()!=('ok',):raise RecoveryFailure('E_SQLITE_QUICK_CHECK')
    page_count=connection.execute('PRAGMA page_count').fetchone()[0]
    page_size=connection.execute('PRAGMA page_size').fetchone()[0]
    if type(page_count) is not int or type(page_size) is not int or page_count*page_size>MAX_INDEX:
        raise RecoveryFailure('E_SQLITE_PAGE_CAP')
    cols=[row[1] for row in connection.execute('PRAGMA table_info(classified_rows)')]
    if cols!=CLASSIFIER_DB_COLUMNS:raise RecoveryFailure('E_SQLITE_SCHEMA')
    metadata=dict(connection.execute('SELECT key,value FROM metadata'))
    required={'schema_version':'1','classification_version':'xlam-duplicate-toolname-classification-v3',
      'source_split':'not_declared_in_row','input_path':str(plan['normalized_input']['path']),
      'input_sha256':plan['normalized_input']['sha256'],'conversion_receipt_sha256':plan['prior_evidence']['v3_receipt_sha256'],
      'plan_sha256':plan['prior_evidence']['classifier_executed_plan_sha256']}
    if set(metadata)!=set(required) or any(metadata.get(k)!=v for k,v in required.items()):raise RecoveryFailure('E_SQLITE_METADATA')
def _write_bytes_once(path:Path,publisher,blob:bytes)->str:
    partial=path.with_name('.'+path.name+'.partial')
    fd=os.open(partial,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    try:
        view=memoryview(blob)
        while view:
            amount=os.write(fd,view)
            if amount<=0:raise OSError('short write')
            view=view[amount:]
        os.fsync(fd)
    finally:os.close(fd)
    return publisher(partial,path)
def _validate_prior_status(plan:dict)->dict[str,Any]:
    path=Path(plan['prior_evidence']['v3_status_path']);raw=_read_small(path,plan['prior_evidence']['v3_status_sha256']);status=_strict_json(raw)
    expected_command=['/opt/yuformer-cpu-tests/bin/python',str(CLASSIFIER_WORKER),'--execute','--plan',str(CLASSIFIER_EXECUTED_PLAN),
      '--expected-plan-sha256',V3_EXECUTED_PLAN_SHA256]
    if (status.get('status')!='FAIL_CLOSED' or type(status.get('controller_returncode')) is not int or status.get('controller_returncode')!=1 or
        type(status.get('child_returncode')) is not int or status.get('child_returncode')!=1 or status.get('command')!=expected_command or
        status.get('input_read_started')!='UNKNOWN' or status.get('training_release') is not False):
        raise RecoveryFailure('E_PRIOR_FAILURE_STATUS_BINDING')
    return status
def _validate_contract(plan:dict,plan_raw:bytes,plan_sha:str,*,allow_unauthorized:bool)->dict[str,Any]:
    if hashlib.sha256(plan_raw).hexdigest()!=plan_sha:raise RecoveryFailure('E_PLAN_SHA')
    if plan.get('schema_version')!=1:raise RecoveryFailure('E_PLAN_SCHEMA')
    authorized=plan.get('execution_authorized') is True
    if not authorized and (not allow_unauthorized or plan.get('status')!='PREPARED_NOT_RUN'):raise RecoveryFailure('E_RECOVERY_NOT_AUTHORIZED')
    if authorized and plan.get('status')!='AUTHORIZED_ONE_PASS_RECOVERY_NOT_RUN':raise RecoveryFailure('E_PLAN_STATE')
    if not authorized and plan.get('authorization_delta') is not None:raise RecoveryFailure('E_UNEXPECTED_AUTHORIZATION_DELTA')
    expected_source={'repo':SOURCE_REPO,'revision':SOURCE_REVISION,'file':SOURCE_FILE,'license':SOURCE_LICENSE,
      'bytes':SOURCE_BYTES,'sha256':SOURCE_SHA256,'rows':ROWS,'split':'not_declared_in_row'}
    if plan.get('source')!=expected_source:raise RecoveryFailure('E_SOURCE_BINDING')
    if plan.get('normalized_input')!={'path':str(NORMALIZED_INPUT_PATH),'bytes':NORMALIZED_BYTES,'sha256':NORMALIZED_SHA256,'rows':ROWS}:
        raise RecoveryFailure('E_NORMALIZED_INPUT_BINDING')
    prior=plan.get('prior_evidence',{})
    expected_prior={'classifier_plan_path':str(CLASSIFIER_PLAN),'classifier_plan_sha256':V3_PLAN_SHA256,
      'classifier_executed_plan_path':str(CLASSIFIER_EXECUTED_PLAN),'classifier_executed_plan_sha256':V3_EXECUTED_PLAN_SHA256,
      'classifier_ticket_path':str(CLASSIFIER_TICKET),'classifier_ticket_sha256':V3_TICKET_SHA256,
      'classifier_fixture_receipt_path':str(CLASSIFIER_FIXTURE),'classifier_fixture_receipt_sha256':V3_FIXTURE_SHA256,
      'classifier_worker_path':str(CLASSIFIER_WORKER),'classifier_worker_sha256':V3_WORKER_SHA256,
      'v3_status_path':str(CLASSIFIER_STATUS),'v3_status_sha256':V3_STATUS_SHA256,
      'v10_root_result_path':str(ROOT_RESULT),'v10_root_result_sha256':ROOT_RESULT_SHA256,
      'classifier_output_path':str(CLASSIFIER_OUTPUT),'classifier_output_bytes':CLASS_BYTES,
      'partial_index_path':str(PARTIAL_INDEX),'partial_index_bytes':PARTIAL_INDEX_BYTES,
      'v3_final_index_path':str(CLASSIFIER_FINAL_INDEX),'v3_output_receipt_path':str(CLASSIFIER_OUTPUT_RECEIPT),
      'v3_receipt_sha256':'368453d15b6ca27ac673e9b9467bde95465de49b79a0d5e938406f5e328c046c',
      'v3_output_receipt_published':False,'original_controller_returncode':1,'original_child_returncode':1,
      'original_read_state':'UNKNOWN','original_error_cause':'UNKNOWN'}
    if prior!=expected_prior:raise RecoveryFailure('E_PRIOR_ARTIFACT_BINDING')
    if (CLASSIFIER_FINAL_INDEX.exists() or CLASSIFIER_FINAL_INDEX.is_symlink() or
        CLASSIFIER_OUTPUT_RECEIPT.exists() or CLASSIFIER_OUTPUT_RECEIPT.is_symlink()):
        raise RecoveryFailure('E_PRIOR_ATTEMPT_HAS_FINAL_INDEX_OR_RECEIPT')
    root_result=_strict_json(_read_small(ROOT_RESULT,ROOT_RESULT_SHA256))
    quality=root_result.get('aggregate_projection',{}).get('quality_flag_counts',{})
    if (root_result.get('status')!='ACTUAL_60000_REVIEW_CONVERSION_COMPLETE_NOT_TRAINING_RELEASE' or
        root_result.get('outer_actual_returncode')!=0 or root_result.get('controller_returncode')!=0 or root_result.get('child_returncode')!=0 or
        root_result.get('training_release') is not False or root_result.get('official_source_sha256')!=SOURCE_SHA256 or
        root_result.get('source_bytes')!=SOURCE_BYTES or root_result.get('source_full_passes_in_this_attempt')!=1 or
        root_result.get('rows',{}).get('source')!=ROWS or root_result.get('rows',{}).get('review')!=ROWS or
        root_result.get('rows',{}).get('quarantine')!=0 or root_result.get('rows',{}).get('conserved') is not True or
        root_result.get('review_output',{}).get('review_bytes')!=NORMALIZED_BYTES or
        root_result.get('review_output',{}).get('review_sha256')!=NORMALIZED_SHA256 or
        root_result.get('aggregate_projection',{}).get('available_tool_entries')!=TOOLS_SUM or
        root_result.get('aggregate_projection',{}).get('call_entries')!=CALLS_SUM or
        root_result.get('aggregate_projection',{}).get('release_rows')!=0 or
        root_result.get('aggregate_projection',{}).get('tool_execution_claim_rows')!=0 or
        root_result.get('aggregate_projection',{}).get('quality_flag_counts',{}).get('DUPLICATE_TOOL_SCHEMA_NAME')!=DUPLICATE_ROWS or
        quality.get('ANSWER_TOOL_NAME_AMBIGUOUS')!=AMBIGUOUS_ROWS):
        raise RecoveryFailure('E_V10_AGGREGATE_EVIDENCE')
    expected_aggregates={'tool_entry_count_sum':TOOLS_SUM,'call_entry_count_sum':CALLS_SUM,
      'rows_with_duplicate_name_groups':DUPLICATE_ROWS,'rows_with_adapter_compatible_ambiguity':AMBIGUOUS_ROWS,
      'available_projection_rows_exactly_bound':ROWS,'unbound_entry_count_rows':ROWS}
    if plan.get('expected_aggregates')!=expected_aggregates:raise RecoveryFailure('E_AGGREGATE_PLAN_BINDING')
    limits=plan.get('limits',{})
    expected_limits={'classification_bytes':CLASS_BYTES,'partial_index_bytes':PARTIAL_INDEX_BYTES,'source_copy_cap_bytes':MAX_INDEX,
      'index_page_cap_bytes':MAX_INDEX,'classification_line_bytes':MAX_LINE,'rows':ROWS,'address_space_bytes':128<<20,
      'process_tree_rss_bytes':128<<20,'raw_headroom_bytes_minimum':17<<30,'effective_headroom_bytes_minimum':32<<30,
      'nice':15,'cuda_visible_devices':'','thread_count':1,'wall_seconds':600,'root_free_bytes_minimum':1<<30,
      'output_filesystem_margin_bytes':1<<30,'sqlite_cache_bytes':4<<20,'partial_index_source_read_cap_bytes':MAX_INDEX,
      'local_sqlite_quick_check_logical_cap_bytes':MAX_INDEX,'local_sqlite_row_scan_logical_cap_bytes':MAX_INDEX,
      'published_index_hash_read_cap_bytes':MAX_INDEX}
    if limits!=expected_limits:raise RecoveryFailure('E_LIMIT_CONTRACT')
    _validate_recovery_path_contract(plan)
    pins=plan.get('source_pins',{})
    expected_pin_names={'recovery_worker_sha256','recovery_controller_sha256','tests_sha256','publisher_sha256',
      'guard_sha256','guard_config_sha256','observer_sha256','supervisor_sha256'}
    if set(pins)!=expected_pin_names or any(not _valid_hex64(v) for v in pins.values()):
        raise RecoveryFailure('E_PIN_CONTRACT')
    if plan.get('recovery_status')!='RECOVERY_VALIDATED_REVIEW_ONLY_NOT_TRAINING_RELEASE' or plan.get('training_release') is not False:
        raise RecoveryFailure('E_RECOVERY_RELEASE_STATUS')
    classifier_evidence=_validate_classifier_execution_evidence(plan)
    status=_validate_prior_status(plan)
    return {'prior_status':status,'authorized':authorized,'classifier_evidence':classifier_evidence}

def _validate_recovery_path_contract(plan:dict[str,Any])->None:
    paths=plan.get('paths',{})
    expected={'recovery_worker':str(BASE/'recovery_worker.py'),'recovery_controller':str(BASE/'recovery_controller.py'),
      'tests':str(BASE/'test_recovery.py'),'output_directory':str(BASE/'attempt_recovered_v7')}
    if any(paths.get(key)!=value for key,value in expected.items()):raise RecoveryFailure('E_PATH_CONTRACT')
    attempts=plan.get('controller_attempts',{})
    expected_attempts={'fixtures':str(BASE/'fixture_attempt_v7'),'preflight':str(BASE/'preflight_attempt_v7'),
      'real':str(BASE/'controller_real_attempt_v7')}
    if attempts!=expected_attempts:raise RecoveryFailure('E_CONTROLLER_ATTEMPT_PATH_CONTRACT')

def _validate_authorization_delta(plan:dict)->None:
    delta=plan.get('authorization_delta')
    expected_fields={'base_plan_path','base_plan_sha256','ticket_id','ticket_sha256','authorized_at'}
    if not isinstance(delta,dict) or set(delta)!=expected_fields or delta.get('base_plan_path')!=str(DEFAULT_PLAN):
        raise RecoveryFailure('E_AUTHORIZATION_DELTA')
    base_raw=_read_small(DEFAULT_PLAN,delta['base_plan_sha256']);base_plan=_strict_json(base_raw)
    if base_plan.get('status')!='PREPARED_NOT_RUN' or base_plan.get('execution_authorized') is not False:
        raise RecoveryFailure('E_AUTHORIZATION_BASE_STATE')
    for key in ('source','normalized_input','prior_evidence','expected_aggregates','limits','paths','source_pins','recovery_status','training_release'):
        if base_plan.get(key)!=plan.get(key):raise RecoveryFailure('E_AUTHORIZATION_BASE_DRIFT')
    if not isinstance(delta.get('ticket_id'),str) or not delta['ticket_id'] or not _valid_hex64(delta.get('ticket_sha256')) or not isinstance(delta.get('authorized_at'),str):
        raise RecoveryFailure('E_AUTHORIZATION_FIELDS')
def _fsync_file(path:Path)->None:
    before=_require_private_regular(path);fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
    try:
        if _identity(os.fstat(fd))!=before:raise RecoveryFailure('E_COPY_FSYNC_IDENTITY')
        os.fsync(fd)
        if _identity(os.fstat(fd))!=before:raise RecoveryFailure('E_COPY_FSYNC_CHANGED')
    finally:os.close(fd)
def recover_once(plan:dict,plan_sha:str,publisher,context:dict[str,Any])->dict[str,Any]:
    class_path=Path(plan['prior_evidence']['classifier_output_path']);partial_source=Path(plan['prior_evidence']['partial_index_path'])
    class_bytes=plan['prior_evidence']['classifier_output_bytes'];partial_bytes=plan['prior_evidence']['partial_index_bytes']
    expected_rows=plan['normalized_input']['rows'];normalized_bytes=plan['normalized_input']['bytes']
    expected_aggregates=plan['expected_aggregates']
    output_dir=Path(plan['paths']['output_directory'])
    if output_dir.exists() or output_dir.is_symlink():raise RecoveryFailure('E_OUTPUT_EXISTS')
    class_before=_require_private_regular(class_path,class_bytes);_require_private_regular(partial_source,partial_bytes)
    output_dir.mkdir(mode=0o700,parents=True,exist_ok=False);local_fs=_require_local_filesystem(output_dir)
    copied_partial=output_dir/'.identity-index.sqlite.partial';context['phase']='copy_partial_index'
    copy_receipt=_copy_partial_once(partial_source,copied_partial,partial_bytes,context)
    context['phase']='validate_local_sqlite_and_classification'
    conn=sqlite3.connect(f'file:{quote(str(copied_partial),safe="/")}?mode=ro',uri=True)
    try:
        conn.execute('PRAGMA query_only=ON');conn.execute('PRAGMA cache_size=-4096');conn.execute('PRAGMA temp_store=FILE')
        _validate_db_metadata(conn,plan)
        class_fd=os.open(class_path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_CLOEXEC',0));class_digest=hashlib.sha256();rows=0;offset=0
        aggregate={'tool_entry_count_sum':0,'call_entry_count_sum':0,'rows_with_duplicate_name_groups':0,
          'rows_with_adapter_compatible_ambiguity':0,'available_projection_rows_exactly_bound':0,'unbound_entry_count_rows':0}
        try:
            if _identity(os.fstat(class_fd))!=class_before:raise RecoveryFailure('E_CLASS_FD_PATH')
            cursor=conn.execute('''SELECT source_ordinal,normalized_byte_offset,normalized_record_bytes,normalized_line_sha256,source_record_sha256,
                duplicate_name_group_count,identical_definition_group_count,conflicting_definition_group_count,referenced_duplicate_group_count,
                referenced_identical_group_count,referenced_conflicting_group_count,unused_identical_group_count,
                unused_conflicting_group_count,ambiguous_call_entry_count,adapter_compatible_ambiguous_call_entry_count,
                unclassified_tool_entry_count,unclassified_call_entry_count FROM classified_rows ORDER BY source_ordinal''')
            for raw in _iter_exact_lines(class_fd,class_bytes,MAX_LINE,context,class_digest):
                rows+=1;context['rows_processed']=rows
                if rows>expected_rows:raise RecoveryFailure('E_CLASS_ROW_COUNT_OVER')
                record=_strict_json(raw[:-1]);row=cursor.fetchone()
                if not isinstance(record,dict):raise RecoveryFailure('E_CLASS_ROW_SHAPE')
                if row is None:raise RecoveryFailure('E_INDEX_ROW_COUNT_UNDER')
                ordinal,normalized_offset,record_bytes,line_sha,source_sha=row[:5]
                if ordinal!=rows or normalized_offset!=offset or type(record_bytes) is not int or not 1<=record_bytes<=MAX_LINE:
                    raise RecoveryFailure('E_INDEX_ORDINAL_OFFSET_CONSERVATION')
                if not _valid_hex64(line_sha) or not _valid_hex64(source_sha):raise RecoveryFailure('E_INDEX_ROW_HASH_FORMAT')
                if offset+record_bytes>normalized_bytes:raise RecoveryFailure('E_INDEX_OFFSET_OVERFLOW')
                offset+=record_bytes;expected_projection=_projection_from_db(row)
                projection_keys=set(expected_projection)|{'tool_entry_count','call_entry_count'}
                if set(record)!=projection_keys:raise RecoveryFailure('E_CLASS_PROJECTION_KEYS')
                if type(record.get('schema_version')) is not int or type(record.get('source_ordinal')) is not int:
                    raise RecoveryFailure('E_CLASS_IDENTITY_SHAPE')
                numeric_keys=set(expected_projection)-{'schema_version','source_ordinal','classification_codes'}|{'tool_entry_count','call_entry_count'}
                if any(type(record.get(key)) is not int or not 0<=record[key]<=MAX_ROW_FIELD for key in numeric_keys):
                    raise RecoveryFailure('E_CLASS_BOUND_OR_UNBOUND_COUNT_SHAPE')
                codes=record.get('classification_codes')
                if not isinstance(codes,list) or any(not isinstance(code,str) for code in codes):raise RecoveryFailure('E_CLASS_CODES_SHAPE')
                if any(record.get(key)!=value for key,value in expected_projection.items()):raise RecoveryFailure('E_CLASS_DB_PROJECTION_MISMATCH')
                aggregate['tool_entry_count_sum']+=record['tool_entry_count'];aggregate['call_entry_count_sum']+=record['call_entry_count']
                aggregate['rows_with_duplicate_name_groups']+=int(row[5]>0)
                aggregate['rows_with_adapter_compatible_ambiguity']+=int(row[14]>0)
                aggregate['available_projection_rows_exactly_bound']+=1;aggregate['unbound_entry_count_rows']+=1
            if cursor.fetchone() is not None:raise RecoveryFailure('E_INDEX_ROW_COUNT_OVER')
            if rows!=expected_rows or offset!=normalized_bytes:raise RecoveryFailure('E_INDEX_COVERAGE')
            if aggregate!=expected_aggregates:raise RecoveryFailure('E_AGGREGATE_BINDING')
            class_after_fd=_identity(os.fstat(class_fd));class_after_path=_require_private_regular(class_path,class_bytes)
            if class_after_fd!=class_before or class_after_path!=class_before:raise RecoveryFailure('E_CLASS_CHANGED_DURING_RECOVERY')
        finally:os.close(class_fd)
    finally:conn.close()
    context['rows_processed']=rows;context['phase']='publish_recovered_index';_fsync_file(copied_partial)
    output_index=output_dir/'identity-index.sqlite';publish_method=publisher(copied_partial,output_index)
    context['phase']='hash_published_index';final_bytes,final_sha,final_identity=_hash_final_file(output_index,MAX_INDEX)
    if final_bytes!=partial_bytes or final_sha!=copy_receipt['copy_sha256']:raise RecoveryFailure('E_PUBLISHED_INDEX_HASH_MISMATCH')
    class_after=_require_private_regular(class_path,class_bytes)
    receipt={'schema_version':1,'status':'RECOVERY_VALIDATED_REVIEW_ONLY_NOT_TRAINING_RELEASE','training_release':False,
      'recovery_kind':'partial_local_binding_recovery','original_failed_attempt':{'status_path':plan['prior_evidence']['v3_status_path'],
        'status_sha256':plan['prior_evidence']['v3_status_sha256'],'original_controller_returncode':1,'original_child_returncode':1,
        'original_read_state':'UNKNOWN','original_error_cause':'UNKNOWN','original_receipt_published':False},
      'classification_artifact':{'path':str(class_path),'bytes':class_bytes,'sha256':class_digest.hexdigest(),
        'identity_before':class_before,'identity_after':class_after,'read_passes':1},
      'partial_index_source':copy_receipt,'recovered_index':{'path':str(output_index),'bytes':final_bytes,
        'sha256':final_sha,'identity':final_identity,'identity_phase':'published_final','publication_method':publish_method},
      'binding':{'rows':rows,'normalized_input_bytes':normalized_bytes,'normalized_input_sha256':plan['normalized_input']['sha256'],
        'ordinal_offset_coverage_exact':True,'sqlite_quick_check':'ok','available_index_projection_rows_exactly_bound':expected_rows,
        'unbound_per_row_fields':['tool_entry_count','call_entry_count'],'unbound_count_row_total':expected_rows,
        'entry_count_aggregate_sums_match_v10':True,'calls_sum':aggregate['call_entry_count_sum'],'tools_sum':aggregate['tool_entry_count_sum'],
        'rows_with_duplicate_name_groups':aggregate['rows_with_duplicate_name_groups'],
        'rows_with_adapter_compatible_ambiguity':aggregate['rows_with_adapter_compatible_ambiguity'],
        'classification_diagnostic_counts_match_v10':True,
        'full_projection_equal':False,
        'definition':'Only pre-existing SQLite row columns and codes derived from them were compared row by row. Entry-count values are checked as whole-file sums only; their individual row values are not bound to SQLite.'},
      'source':{'repo':SOURCE_REPO,'revision':SOURCE_REVISION,'file':SOURCE_FILE,'license':SOURCE_LICENSE,
        'original_source_bytes':SOURCE_BYTES,'original_source_sha256':SOURCE_SHA256,'split':'not_declared_in_row'},
      'evidence_pins':{'v10_root_result_sha256':plan['prior_evidence']['v10_root_result_sha256'],
        'v3_classifier_base_plan_sha256':plan['prior_evidence']['classifier_plan_sha256'],
        'v3_classifier_executed_plan_sha256':plan['prior_evidence']['classifier_executed_plan_sha256'],
        'v3_classifier_ticket_sha256':plan['prior_evidence']['classifier_ticket_sha256'],
        'v3_classifier_worker_sha256':plan['prior_evidence']['classifier_worker_sha256'],
        'v3_failed_status_sha256':plan['prior_evidence']['v3_status_sha256'],
        'v10_conversion_receipt_sha256':plan['prior_evidence']['v3_receipt_sha256']},
      'recovery_plan_sha256':plan_sha,'output_filesystem_type':local_fs,'release_status':'NOT_ISSUED',
      'not_established':['per-row binding for tool_entry_count or call_entry_count','original classifier PASS','tool correctness',
        'answer correctness','contamination clearance','train/eval assignment','training release']}
    encoded=(json.dumps(receipt,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    if len(encoded)>MAX_RECEIPT:raise RecoveryFailure('E_RECOVERY_RECEIPT_CAP')
    context['phase']='publish_recovery_receipt'
    _write_bytes_once(output_dir/'recovery-receipt.json',publisher,encoded)
    return receipt

def main(argv=None)->int:
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,default=DEFAULT_PLAN);parser.add_argument('--expected-plan-sha256',required=True)
    group=parser.add_mutually_exclusive_group(required=True);group.add_argument('--preflight-only',action='store_true');group.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv);context={'phase':'plan_preflight','rows_processed':0,'classification_bytes_read':0,'partial_index_bytes_read':0,'index_copy_bytes_written':0}
    try:
        plan_raw=_read_small(args.plan,args.expected_plan_sha256);plan=_strict_json(plan_raw)
        contract=_validate_contract(plan,plan_raw,args.expected_plan_sha256,allow_unauthorized=args.preflight_only)
        if args.preflight_only:
            print(json.dumps({'status':'METADATA_PREFLIGHT_PASS_NO_CLASSIFICATION_OR_INDEX_READ','recovery_authorized':contract['authorized']},sort_keys=True));return 0
        if not contract['authorized']:raise RecoveryFailure('E_RECOVERY_NOT_AUTHORIZED')
        _validate_authorization_delta(plan)
        if os.environ.get('XLAM_RECOVERY_CONTROLLER_PLAN_SHA256')!=args.expected_plan_sha256:raise RecoveryFailure('E_RECOVERY_CONTROLLER_ATTESTATION')
        pub_raw=_read_small(PUBLISHER,plan['source_pins']['publisher_sha256']);publisher=_module(PUBLISHER,pub_raw,'xlam_recovery_publisher')
        context['phase']='recovery_start';result=recover_once(plan,args.expected_plan_sha256,publisher.publish_partial_once,context)
        print(json.dumps({'status':result['status'],'rows':result['binding']['rows'],'class_sha256':result['classification_artifact']['sha256'],
          'index_sha256':result['recovered_index']['sha256'],'training_release':False},sort_keys=True));return 0
    except BaseException as exc:
        print(json.dumps(_safe_capsule(exc,context),sort_keys=True),file=sys.stderr);return 1
if __name__=='__main__':raise SystemExit(main())

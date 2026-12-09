"""Recheck exact existing ToolACE v2 bytes and its successful conversion provenance."""
import argparse, hashlib, json, os
from pathlib import Path
from datetime import datetime, timezone

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def identity(p):
    x=p.stat();return {k:getattr(x,k) for k in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns')}
def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args()
    r=args.root.resolve(strict=True);out=args.out
    assert not out.exists() and not out.with_suffix('.partial').exists()
    origin=r/'data/posttrain/qualifications/parallel-data-recovery-20261209-v34/controller_status.json'
    old=read(origin);stage=old['stages']['TOOLACE_V2_STREAMED_REVIEW']
    assert old['status']=='FAIL_RECOVERY_PRESERVE_ACTUAL_STAGES_AND_ORIGINAL_CORE'
    assert stage['status']=='PASS_ACTUAL_CHILD_EXIT0' and stage['returncode']==0 and stage['lingering_owned_descendants']==[]
    assert sha(stage['log'])==stage['log_sha256']
    receipt=r/'data/raw/posttrain_research_20261209/review/toolace/toolace-review-v2.status.json'
    assert sha(receipt)==old['toolace_v2_receipt']['sha256']
    value=read(receipt);c=value['conversion'];assert value['receipt_schema_version']==2
    assert value['release_status']=='REVIEW_CANDIDATE_NOT_RELEASED'
    assert c['rows']==11300 and c['source_bytes']==37154735
    assert c['source_sha256']=='ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e'
    deps={}
    for p in ['sft/src/yuformer_sft/toolace_research.py','sft/src/yuformer_sft/publication.py','sft/src/yuformer_sft/data_contract.py']:
        h=sha(r/p);assert old['source_pins'][p]==h;deps[p]=h
    assert c['adapter_source_sha256']==value['adapter_source_sha256']==deps['sft/src/yuformer_sft/toolace_research.py']
    path=Path(c['output_path']);expected=r/'data/raw/posttrain_research_20261209/review/toolace/toolace-review-v2.jsonl'
    assert path==expected and path.is_file() and not path.is_symlink()
    assert '--output' in stage['command'] and stage['command'][stage['command'].index('--output')+1]==str(path)
    before=identity(path);assert before['st_size']==c['output_bytes']==58782683
    digest=hashlib.sha256();count=0
    with path.open('rb') as f:
        while count<58782683:
            block=f.read(min(1<<20,58782683-count));assert block
            digest.update(block);count+=len(block)
    after=identity(path);assert before==after and count==58782683
    assert digest.hexdigest()==c['output_sha256']=='47780eb8dd89f7c0c99d893164c0f701323cad4060f554fce8e357666468ef26'
    result={'status':'PASS_EXISTING_TOOLACE_V2_BYTES_AND_NARROW_DEPS_NOT_FRESH_CONVERSION',
      'checked_at':datetime.now(timezone.utc).isoformat(),'execution_kind':'FRESH_CHECKSUM_AND_DEPENDENCY_RECHECK_OF_PRIOR_CONVERSION',
      'source_pins':deps,'original_conversion':{'controller_path':str(origin.relative_to(r)),'controller_sha256':sha(origin),
        'controller_status':old['status'],'controller_updated_at':old['updated_at'],'stage_name':'TOOLACE_V2_STREAMED_REVIEW','stage':stage,
        'receipt_path':str(receipt.relative_to(r)),'receipt_sha256':sha(receipt)},
      'output':{'path':str(path),'bytes':count,'sha256':digest.hexdigest(),'rows_inherited_from_conversion_receipt':c['rows'],
        'stat_before':before,'stat_after':after,'input_read_budget_bytes':58782683},
      'not_established':['fresh_conversion','tool_execution_truth','semantic_quality','training_release'],
      'recheck_source':{'path':str(Path(__file__).resolve()),'sha256':sha(__file__)}}
    with out.open('x') as f:json.dump(result,f,sort_keys=True,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    print(json.dumps({'status':result['status'],'bytes':count}))
if __name__=='__main__':main()

"""K-way merge independently shuffled cohort shards before offline packing."""
from collections import defaultdict
import hashlib
import heapq
import json
import re
from pathlib import Path
from .source_lineage import validate_embedded


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        while block:=handle.read(1<<20):digest.update(block)
    return digest.hexdigest()


def family_policy_identity(status,expected_lineage_stage):
    if expected_lineage_stage!='family_curation':return {}
    digest=status.get('family_review_ledger_status_sha256')
    if type(digest) is not str or re.fullmatch(r'[0-9a-f]{64}',digest) is None:
        raise ValueError('family candidate lacks a bound review-ledger status digest')
    return {'family_review_ledger_status_sha256':digest}


def _validate_family_candidate(record,policy_identity):
    metadata=record['metadata'];curation=metadata.get('curation',{})
    family=curation.get('canonical_question_sha256')
    if type(family) is not str or re.fullmatch(r'[0-9a-f]{64}',family) is None:
        raise ValueError('family candidate has no reservable canonical family')
    proof=curation.get('family_review_policy')
    if (not isinstance(proof,dict) or set(proof)!={'ledger_status_sha256','status','reason_codes'}
            or proof.get('ledger_status_sha256')!=policy_identity['family_review_ledger_status_sha256']
            or proof.get('status')!='NO_HOLD_UNDER_BOUND_POLICY_NOT_RELEASE'
            or type(proof.get('reason_codes')) is not list or proof['reason_codes']):
        raise ValueError('held, unbound or unreviewed family cannot enter packing')
    reasons=metadata['quality'].get('reasons',[])
    if type(reasons) is not list or any(not isinstance(reason,str)or reason.startswith('family_policy:') for reason in reasons):
        raise ValueError('held family quality reason cannot enter packing')


def curated_records(directory,*,branch,stage,split,expected_lineage_stage):
    directory=Path(directory);path=directory/'curation_status.json';raw=path.read_bytes();status=json.loads(raw)
    if status['status']!='CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE':raise ValueError('curated candidate pool is incomplete')
    if expected_lineage_stage not in ('curation','scoped_candidate','family_curation'):
        raise ValueError('reader requires an invocation-pinned lineage stage')
    if status.get('lineage',{}).get('stage')!=expected_lineage_stage:
        raise ValueError('candidate lineage stage differs from invocation pin')
    validate_embedded(Path(__file__).resolve().parents[3],status,expected_stage=expected_lineage_stage)
    policy_identity=family_policy_identity(status,expected_lineage_stage)
    prefix=f'{branch}/{stage}/{split}/';streams=defaultdict(list)
    for relative,entry in status['outputs'].items():
        if not relative.startswith(prefix):continue
        target=directory/relative
        if not target.resolve().is_relative_to(directory.resolve()) or target.is_symlink():raise ValueError('unsafe curated shard path')
        if target.stat().st_size!=entry['bytes'] or sha(target)!=entry['sha256']:raise ValueError('curated shard identity changed')
        streams[str(Path(relative).parent)].append((target,entry))
    if not streams:raise ValueError('requested curated cohort contains no records')
    def stream(files):
        previous=None
        for target,entry in sorted(files):
            rows=0
            with target.open() as handle:
                for line in handle:
                    if len(line.encode())>8<<20:raise ValueError('curated record exceeds8MiB byte budget')
                    record=json.loads(line);rows+=1
                    key=record['metadata']['curation']['shuffle_key']
                    if previous is not None and key<=previous:raise ValueError('cohort is not strictly sorted by independent shuffle hash')
                    if record['split']!=split or record['metadata']['quality']['decision']!='candidate':raise ValueError('curated shard contains wrong split/noncandidate')
                    if (record['metadata']['use'].startswith('rl_'))!=(branch=='rl'):raise ValueError('curated branch metadata mismatch')
                    if expected_lineage_stage=='family_curation':_validate_family_candidate(record,policy_identity)
                    previous=key;yield key,record
            if rows!=entry['rows']:raise ValueError('curated shard row count mismatch')
    iterators=[iter(stream(files)) for _,files in sorted(streams.items())];heap=[]
    for index,iterator in enumerate(iterators):
        try:key,record=next(iterator);heapq.heappush(heap,(key,index,record))
        except StopIteration:pass
    previous=None
    while heap:
        key,index,record=heapq.heappop(heap)
        if previous is not None and key<=previous:raise ValueError('duplicate/out-of-order global shuffle hash')
        previous=key;yield record
        try:key,record=next(iterators[index]);heapq.heappush(heap,(key,index,record))
        except StopIteration:pass

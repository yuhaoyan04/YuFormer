import hashlib
import json

import pytest
from pathlib import Path
from lineage_test_fixtures import write_bound_status
from yuformer_sft.curated_reader import curated_records


def test_sorted_cohorts_are_globally_merged_and_modified_assets_rejected(tmp_path):
    outputs={}
    for source,keys in [('a',['1','7']),('b',['2','5'])]:
        path=tmp_path/f'sft/8k/train/{source}/part-00000.jsonl';path.parent.mkdir(parents=True)
        rows=[{'sample_id':source+key,'split':'train','metadata':{'use':'sft','quality':{'decision':'candidate'},'curation':{'shuffle_key':key*64}}} for key in keys]
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows));outputs[str(path.relative_to(tmp_path))]={'rows':2,'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    status={'status':'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE','outputs':outputs}
    inputs={name:path.read_bytes() for name in outputs for path in [tmp_path/name]}
    write_bound_status(tmp_path/'curation_status.json',Path(__file__).resolve().parents[2],
                       status,'curation',inputs=inputs)
    records=list(curated_records(tmp_path,branch='sft',stage='8k',split='train',expected_lineage_stage='curation'))
    assert [r['sample_id'] for r in records]==['a1','b2','b5','a7']
    path.write_text(path.read_text()+'x')
    with pytest.raises(ValueError,match='identity'):list(curated_records(tmp_path,branch='sft',stage='8k',split='train',expected_lineage_stage='curation'))

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from test_offline_dataset import records
from test_packing import FixtureTokenizer
from yuformer_sft.offline_dataset import build_packs, file_sha

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('pack_audit', ROOT/'tools/audit_posttrain_packs.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path):
    values = records(3)
    for record in values:
        record['sample_id'] = hashlib.sha256(record['sample_id'].encode()).hexdigest()
    build_packs(values, tmp_path/'packs', tokenizer=FixtureTokenizer(), tokenizer_sha256='a'*64,
        input_identity={'source': 'fixture'}, seq_len=49, alignment_packs=4)
    return tmp_path/'packs/manifest.json'


def test_independent_full_pack_labels_ids_and_mix_audit(tmp_path):
    result = module.audit(fixture(tmp_path))
    assert result['counts']['records'] == 3 and result['counts']['padding_packs'] == 1
    assert result['counts']['assistant_targets'] == sum(result['source_assistant_targets'].values())


@pytest.mark.parametrize('fault', ['wrong_count', 'cross_boundary', 'duplicate_mapping'])
def test_rehashed_but_internally_wrong_pack_is_rejected(tmp_path, fault):
    path = fixture(tmp_path)
    manifest = json.loads(path.read_text())
    if fault == 'wrong_count':
        manifest['counts']['records'] += 1
    elif fault == 'cross_boundary':
        tokens = np.fromfile(path.parent/'tokens.u32', dtype='<u4')
        labels = np.fromfile(path.parent/'targets.i32', dtype='<i4')
        labels[0] = tokens[0]
        labels.tofile(path.parent/'targets.i32')
        manifest['files']['targets']['sha256'] = file_sha(path.parent/'targets.i32')
    else:
        asset = path.parent/'pack_records.jsonl'
        rows = [json.loads(line) for line in asset.read_text().splitlines()]
        rows[1]['sample_ids'] = rows[0]['sample_ids']
        asset.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        manifest['audit_files'][asset.name] = {'bytes': asset.stat().st_size, 'sha256': file_sha(asset)}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        module.audit(path)

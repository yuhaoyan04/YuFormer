import csv
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('science_catalog', ROOT/'tools/prepare_science_benchmark_catalog.py')
m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def write(path, value):path.write_text(json.dumps(value, sort_keys=True))


def fixture(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    base = tmp_path/'acquisition';base.mkdir();assets = []
    def asset(source, file, kind):
        repo, revision, license = m.SOURCES[source];path = base/'raw'/source/revision/file
        path.parent.mkdir(parents=True, exist_ok=True)
        return path, dict(source_id=source, repo=repo, revision=revision, license=license,
                         file=file, use='benchmark_reference', kind=kind)
    for file in sorted(m.GPQA_FILES):
        path, a = asset('gpqa_eval', file, 'data')
        row = {'Record ID': 'q1', 'Question': 'Final scientific question with complete text?',
            'Pre-Revision Question': 'Earlier scientific question with complete text?',
            'Extra Revised Question': '', 'Canary String': 'Synthetic GPQA canary sentinel.',
            'Correct Answer': 'NEVER_INCLUDE_GOLD_TEXT'}
        with path.open('w',newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row));writer.writeheader();writer.writerow(row)
        assets.append(a)
    path, a = asset('gpqa_eval', 'gpqa_experts.csv', 'data')
    path.write_text('Name,Domain,Qualifications\nPRIVATE_PERSON_NAME,science,PRIVATE_PERSON_CREDENTIALS\n');assets.append(a)
    path, a = asset('hle_eval', 'data/test-00000-of-00001.parquet', 'data')
    pq.write_table(pa.Table.from_pylist([
        dict(id='h1',question='A complete text-only heldout question?',image=None,answer_type='exactMatch',canary='Synthetic HLE canary sentinel.',answer='NEVER_INCLUDE_GOLD_TEXT',author_name='PRIVATE_PERSON_NAME'),
        dict(id='h2',question='A complete question requiring the supplied image?',image='https://invalid.example/never-fetch.png',answer_type='multipleChoice',canary='Synthetic HLE canary sentinel.',answer='NEVER_INCLUDE_GOLD_TEXT',author_name='PRIVATE_PERSON_NAME')]),path)
    assets.append(a)
    for source in m.SOURCES:
        path, a = asset(source, 'README.md', 'provenance')
        path.write_text('---\nlicense: '+m.SOURCES[source][2]+'\n---\nSynthetic fixture card.\n');assets.append(a)
    for a in assets:
        path = base/'raw'/a['source_id']/a['revision']/a['file']
        a.update(bytes=path.stat().st_size, sha256=m.io.sha(path))
        write(path.with_name(path.name+'.receipt.json'), {**a, 'status': 'VERIFIED_DOWNLOAD', 'actual_sha256': a['sha256']})
    write(base/'source_assets.lock.json', {'assets': assets})
    write(base/'download_status.json', {'status': 'VERIFIED_ALL_DOWNLOADS','completed': 7,'total': 7,'errors': []})
    return base, assets


def run(tmp_path, base):return m.prepare(base,tmp_path/'out',tmp_path/'scratch')


def test_complete_reference_catalog_variants_canaries_modality_and_no_training_gold_or_personnel(tmp_path):
    base, assets = fixture(tmp_path)
    before = {str(p):m.io.sha(p) for p in base.rglob('*') if p.is_file()}
    result = run(tmp_path, base)
    assert result['status'] == 'PREPARED_SCIENCE_BENCHMARK_REFERENCE_CATALOG_NEVER_TRAIN'
    assert result['counts']['source_rows'] == 5 and result['counts']['reference_variants'] == 13
    assert result['counts']['question_variants'] == 8 and result['counts']['canary_variants'] == 5
    assert result['counts']['unique_references'] == 6 and result['counts']['duplicate_references'] == 7
    assert result['counts']['metadata_only_assets'] == 1
    assert result['unique_upstream_item_ids'] == {'gpqa_eval':1,'hle_eval':2}
    assert result['source_row_modality']['hle_eval/image_present'] == 1
    raw = (tmp_path/'out/text.references-only.jsonl').read_text()
    assert 'NEVER_INCLUDE_GOLD_TEXT' not in raw and 'PRIVATE_PERSON' not in raw and 'never-fetch' not in raw
    refs = [json.loads(s) for s in raw.splitlines()]
    assert all(r['use'] == 'benchmark_reference' and r['training_allowed'] is False for r in refs)
    assert {r['reference_kind'] for r in refs} == {'question','canary'}
    assert all(m.io.sha(Path(p)) == h for p,h in before.items())


@pytest.mark.parametrize('field', ['Record ID','Question'])
@pytest.mark.parametrize('bad', ['', None, 7])
def test_required_gpqa_identity_and_primary_question_are_never_silently_skipped(field, bad):
    row = {'Record ID':'q','Question':'Complete question?'};row[field] = bad
    with pytest.raises(ValueError):m.gpqa_questions(row)


def test_empty_optional_revision_cells_are_countable_not_invented_text():
    row = {'Record ID':'q','Question':'Complete question?', 'Pre-Revision Question':'nan','Extra Revised Question':' '}
    assert m.gpqa_questions(row)[1] == [('Question','Complete question?')]


@pytest.mark.parametrize('damage', ['empty_question','invalid_image','invalid_id','missing_type'])
def test_hle_reference_types_and_main_text_fail_closed(damage):
    row = dict(id='h',question='Full question?',image=None,answer_type='exactMatch')
    if damage == 'empty_question':row['question'] = ''
    if damage == 'invalid_image':row['image'] = {'bytes':b'never interpreted as text'}
    if damage == 'invalid_id':row['id'] = 1
    if damage == 'missing_type':row.pop('answer_type')
    with pytest.raises(ValueError):m.hle_question(row)


@pytest.mark.parametrize('damage', ['incomplete','training_use','revision','missing_asset','bytes','receipt','license_card'])
def test_unbound_or_incomplete_source_cannot_produce_reference_catalog(tmp_path, damage):
    base, assets = fixture(tmp_path);a = assets[0]
    if damage == 'incomplete':write(base/'download_status.json', {'status':'DOWNLOADING'})
    if damage == 'training_use':a['use'] = 'sft'
    if damage == 'revision':a['revision'] = '0'*40
    if damage == 'missing_asset':assets.pop();write(base/'download_status.json', {'status':'VERIFIED_ALL_DOWNLOADS','completed':6,'total':6,'errors':[]})
    if damage == 'bytes':a['bytes'] += 1
    if damage == 'receipt':
        p = base/'raw'/a['source_id']/a['revision']/a['file'];v=json.loads(p.with_name(p.name+'.receipt.json').read_text());v['actual_sha256']='0'*64;write(p.with_name(p.name+'.receipt.json'),v)
    if damage == 'license_card':
        card = next(a for a in assets if a['file']=='README.md');p = base/'raw'/card['source_id']/card['revision']/card['file'];p.write_text('---\nlicense: unknown\n---\n')
        card.update(bytes=p.stat().st_size,sha256=m.io.sha(p));write(p.with_name(p.name+'.receipt.json'),{**card,'status':'VERIFIED_DOWNLOAD','actual_sha256':card['sha256']})
    write(base/'source_assets.lock.json',{'assets':assets})
    with pytest.raises((ValueError,KeyError)):run(tmp_path,base)


@pytest.mark.parametrize('damage', ['duplicate_item','empty_canary','expert_schema'])
def test_row_metadata_and_canary_gaps_fail_with_recorded_attempt(tmp_path, damage):
    base, assets = fixture(tmp_path)
    a = next(a for a in assets if a['file']==('gpqa_experts.csv' if damage=='expert_schema' else 'gpqa_main.csv'))
    p = base/'raw'/a['source_id']/a['revision']/a['file']
    if damage == 'expert_schema':p.write_text('Question\nMetadata must not masquerade as a question\n')
    else:
        with p.open(newline='') as handle:reader=csv.DictReader(handle);rows=list(reader);fields=reader.fieldnames
        if damage == 'duplicate_item':rows += rows
        if damage == 'empty_canary':rows[0]['Canary String'] = ''
        with p.open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    a.update(bytes=p.stat().st_size,sha256=m.io.sha(p));write(p.with_name(p.name+'.receipt.json'),{**a,'status':'VERIFIED_DOWNLOAD','actual_sha256':a['sha256']})
    write(base/'source_assets.lock.json',{'assets':assets})
    with pytest.raises((ValueError,sqlite3.IntegrityError)):run(tmp_path,base)
    assert json.loads((tmp_path/'out/catalog_status.json').read_text())['status'].startswith('FAIL_')


def test_network_scratch_and_input_overlap_are_refused(tmp_path, monkeypatch):
    base, assets = fixture(tmp_path)
    with pytest.raises(ValueError,match='disjoint'):m.prepare(base,base/'out',tmp_path/'scratch')
    monkeypatch.setattr(m.subprocess,'check_output',lambda *a,**kw:'nfs\n')
    with pytest.raises(ValueError,match='local scratch'):run(tmp_path,base)


def test_reference_count_budget_leaves_failure_marker(tmp_path, monkeypatch):
    base, assets = fixture(tmp_path);monkeypatch.setattr(m,'MAX_REFERENCES',1)
    with pytest.raises(MemoryError):run(tmp_path,base)
    assert json.loads((tmp_path/'out/catalog_status.json').read_text())['error_type']=='MemoryError'


def test_interruption_leaves_failure_marker(tmp_path, monkeypatch):
    base, assets = fixture(tmp_path)
    def interrupt(*args):raise KeyboardInterrupt('synthetic reference stop')
    monkeypatch.setattr(m,'source_rows',interrupt)
    with pytest.raises(KeyboardInterrupt):run(tmp_path,base)
    assert json.loads((tmp_path/'out/catalog_status.json').read_text())['error_type']=='KeyboardInterrupt'

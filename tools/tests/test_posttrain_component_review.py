import importlib.util
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('component_review', ROOT/'tools/review_posttrain_components.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.mark.parametrize('unresolved', [False, True])
def test_real_near_zero_edge_graph_completes_component_review(tmp_path, unresolved):
    spec=importlib.util.spec_from_file_location('zero_edge_near_graph_fixture',ROOT/'tools/review_posttrain_near_duplicates.py')
    near=importlib.util.module_from_spec(spec);sys.modules[spec.name]=near;spec.loader.exec_module(near)
    corpus=tmp_path/'clean-corpus';relative='sft/8k/train/source/part-00000.jsonl';p=corpus/relative;p.parent.mkdir(parents=True)
    prompts=['abcdefghijklmnopqrstuvwxyz','0123456789']
    rows=[{'sample_id':sid(i+1),'schema_version':'yuformer-posttrain-v2','split':'train','messages':[{'role':'user','content':body}],
           'metadata':{'selected_curriculum':'8k','source_id':'source','use':'sft','quality':{'decision':'candidate'}}} for i,body in enumerate(prompts)]
    p.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    marker=corpus/'curation_status.json';marker.write_text(json.dumps({'status':'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE','tokenizer_sha256':'a'*64,
        'outputs':{relative:{'rows':2,'bytes':p.stat().st_size,'sha256':m.sha(p)}},'counts':{'selected_sft_train':2}}))
    audit=tmp_path/'clean-contract.json';audit.write_text(json.dumps({'status':'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE',
        'curation_status_sha256':m.sha(marker),'tokenizer_sha256':'a'*64,'counts':{'rows':2,'sft.train':2}}))
    config=tmp_path/'near.json';config.write_text(json.dumps(asdict(near.Config(max_body_bytes=16 if unresolved else 65536))))
    graph=tmp_path/'actual-near';near.main(argparse.Namespace(corpus=corpus,config=config,out=graph,scratch=tmp_path/'near-scratch'))
    result=m.review(corpus,audit,graph,tmp_path/'clean-components')
    assert result['status']=='COMPONENT_REVIEW_FENCES_COMPUTED_NOT_TRAINING_RELEASE'
    assert result['counts']['review_edges']==0 and result['counts']['review_member_rows']==int(unresolved)
    assert result['counts']['components']==int(unresolved) and result['counts']['rows_scanned']==2


def sid(n):
    return f'{n:064x}'


def fixture(tmp_path):
    corpus, graph = tmp_path/'corpus', tmp_path/'graph'
    corpus.mkdir()
    graph.mkdir()
    rows = [(1, 'sft', 'train'), (2, 'sft', 'validation'), (3, 'rl', 'train'),
        (4, 'sft', 'test'), (5, 'sft', 'train')]
    shards = {}
    counts = {'rows': 5}
    for n, branch, split in rows:
        stage = '8k' if branch == 'sft' else 'initial8k'
        name = f'{branch}/{stage}/{split}/source/part.jsonl'
        row = {'sample_id': sid(n), 'schema_version': 'yuformer-posttrain-v2', 'split': split,
            'metadata': {'selected_curriculum': stage, 'source_id': 'source',
                'use': 'rl_math' if branch == 'rl' else 'sft', 'quality': {'decision': 'candidate'}}}
        shards.setdefault(name, []).append(row)
        counts[branch+'.'+split] = counts.get(branch+'.'+split, 0)+1
    parent = {'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE', 'outputs': {},
        'tokenizer_sha256': 'a'*64, 'counts': {'selected_'+k.replace('.', '_'): v for k, v in counts.items() if '.' in k}}
    for name, values in shards.items():
        path = corpus/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(r)+'\n' for r in values))
        parent['outputs'][name] = {'rows': len(values), 'bytes': path.stat().st_size, 'sha256': m.sha(path)}
    (corpus/'curation_status.json').write_text(json.dumps(parent))
    audit = {'status': 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE',
        'curation_status_sha256': m.sha(corpus/'curation_status.json'), 'tokenizer_sha256': 'a'*64, 'counts': counts}
    audit_path = tmp_path/'audit.json'
    audit_path.write_text(json.dumps(audit))
    edges = [dict(left=sid(1), right=sid(2), jaccard=.9, cross_split=True, cross_branch=False, decision=m.EDGE_DECISION),
        dict(left=sid(2), right=sid(3), jaccard=.86, cross_split=True, cross_branch=True, decision=m.EDGE_DECISION)]
    (graph/'near_edges.review-only.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in edges))
    (graph/'unresolved.review-only.jsonl').write_text(json.dumps({'sample_id': sid(4), 'reason': 'BODY_BYTE_BUDGET_REVIEW'})+'\n')
    near = {'status': 'LEXICAL_REVIEW_GRAPH_COMPUTED_NOT_TRAINING_RELEASE',
        'corpus_status_sha256': m.sha(corpus/'curation_status.json'), 'source_pins': {}, 'config': {'threshold': .85},
        'counts': {'records': 5, 'review_edges': 2, 'cross_split_edges': 2, 'cross_branch_edges': 1},
        'unresolved_reason_rows': 1}
    seal_graph(graph, near)
    return corpus, audit_path, graph, near


def seal_graph(graph, near):
    near['outputs'] = {name: {'bytes': (graph/name).stat().st_size, 'sha256': m.sha(graph/name)}
        for name in ('near_edges.review-only.jsonl', 'unresolved.review-only.jsonl')}
    (graph/'near_review_status.json').write_text(json.dumps(near))


def test_transitive_component_and_unresolved_fence_do_not_change_original(tmp_path):
    corpus, audit, graph, near = fixture(tmp_path)
    before = {str(p): m.sha(p) for p in (*corpus.rglob('*.jsonl'), audit, graph/'near_edges.review-only.jsonl')}
    state = m.review(corpus, audit, graph, tmp_path/'out')
    assert state['status'] == 'COMPONENT_REVIEW_FENCES_COMPUTED_NOT_TRAINING_RELEASE'
    assert state['counts']['review_member_rows'] == 4 and state['counts']['rows_scanned'] == 5
    groups = [json.loads(v) for v in (tmp_path/'out/components.review-only.jsonl').read_text().splitlines()]
    linked = next(v for v in groups if v['rows'] == 3)
    assert linked['splits'] == ['train', 'validation'] and linked['branches'] == ['rl', 'sft']
    assert linked['reasons'] == ['LEXICAL_COMPONENT_REVIEW', 'CROSS_SPLIT_FENCE_REVIEW', 'SFT_RL_FENCE_REVIEW']
    members = [json.loads(v) for v in (tmp_path/'out/component_members.review-only.jsonl').read_text().splitlines()]
    assert {v['component_id'] for v in members if v['sample_id'] in {sid(1), sid(2), sid(3)}} == {linked['component_id']}
    assert sid(5) not in {v['sample_id'] for v in members}
    assert state['unflagged_cohort_rows_not_training_release']['sft/8k/train/source'] == 1
    assert all(m.sha(Path(path)) == value for path, value in before.items())
    with pytest.raises(ValueError, match='immutable'):
        m.review(corpus, audit, graph, tmp_path/'out')


def test_component_id_independent_of_union_order():
    a, b = m.Components(), m.Components()
    a.union(sid(1), sid(2)); a.union(sid(2), sid(3))
    b.union(sid(3), sid(2)); b.union(sid(2), sid(1))
    catalog = {sid(i): {'split': 'train', 'branch': 'sft'} for i in range(1, 4)}
    assert a.summarize(catalog) == b.summarize(catalog)


@pytest.mark.parametrize('target', ['audit', 'graph'])
def test_incomplete_or_wrong_parent_refused(tmp_path, target):
    corpus, audit, graph, near = fixture(tmp_path)
    p = audit if target == 'audit' else graph/'near_review_status.json'
    d = json.loads(p.read_text());d['status'] = 'RUNNING';p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match='requires complete'):
        m.review(corpus, audit, graph, tmp_path/'out')


@pytest.mark.parametrize('field,value', [('cross_split', False), ('cross_branch', True),
    ('jaccard', float('nan')), ('jaccard', .84), ('left', sid(99)), ('right', sid(1)),
    ('decision', 'KEEP'), ('cross_split', 1)])
def test_invalid_or_forged_edge_fails_closed(tmp_path, field, value):
    corpus, audit, graph, near = fixture(tmp_path)
    p = graph/'near_edges.review-only.jsonl'
    rows = [json.loads(v) for v in p.read_text().splitlines()];rows[0][field] = value
    p.write_text(''.join(json.dumps(v)+'\n' for v in rows));seal_graph(graph, near)
    with pytest.raises(ValueError):
        m.review(corpus, audit, graph, tmp_path/'out')
    assert json.loads((tmp_path/'out/component_review_status.json').read_text())['status'] == 'FAIL_COMPONENT_REVIEW_NO_RELEASE'


@pytest.mark.parametrize('artifact', ['near_edges.review-only.jsonl', 'unresolved.review-only.jsonl'])
def test_graph_bytes_changed_refused(tmp_path, artifact):
    corpus, audit, graph, near = fixture(tmp_path)
    with (graph/artifact).open('a') as f:f.write('\n')
    with pytest.raises(ValueError, match='byte count'):
        m.review(corpus, audit, graph, tmp_path/'out')


@pytest.mark.parametrize('kind', ['duplicate_edge', 'unknown_unresolved', 'duplicate_unresolved', 'wrong_counts', 'missing_unresolved'])
def test_graph_aggregate_and_unresolved_provenance_fail_closed(tmp_path, kind):
    corpus, audit, graph, near = fixture(tmp_path)
    e, u = graph/'near_edges.review-only.jsonl', graph/'unresolved.review-only.jsonl'
    if kind == 'duplicate_edge':
        e.write_text(e.read_text()+e.read_text().splitlines()[0]+'\n');near['counts']['review_edges'] += 1
    elif kind == 'unknown_unresolved':u.write_text(json.dumps({'sample_id': sid(4), 'reason': 'UNRECOGNIZED'})+'\n')
    elif kind == 'duplicate_unresolved':u.write_text(u.read_text()*2);near['unresolved_reason_rows'] = 2
    elif kind == 'missing_unresolved':u.write_text(json.dumps({'sample_id': sid(99), 'reason': 'HOT_BUCKET_REVIEW'})+'\n')
    else:near['counts']['cross_branch_edges'] = 0
    seal_graph(graph, near)
    with pytest.raises(ValueError):m.review(corpus, audit, graph, tmp_path/'out')


def test_changed_corpus_and_audit_aggregate_refused(tmp_path):
    corpus, audit, graph, near = fixture(tmp_path)
    d = json.loads(audit.read_text());d['counts']['sft.train'] += 1;audit.write_text(json.dumps(d))
    with pytest.raises(ValueError, match='aggregate mismatch'):m.review(corpus, audit, graph, tmp_path/'out')


def test_resource_and_path_limits(tmp_path):
    c = m.Components(max_nodes=2);c.union(sid(1), sid(2))
    with pytest.raises(MemoryError):c.add(sid(3))
    with pytest.raises(ValueError):m.safe_file(tmp_path, '../outside')
    outside = tmp_path/'outside';outside.mkdir();(tmp_path/'link').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):m.safe_file(tmp_path, 'link/record.jsonl')


def test_changed_source_pin_refused_before_output(tmp_path):
    corpus, audit, graph, near = fixture(tmp_path)
    near['source_pins'][str(audit.resolve())] = 'f'*64;seal_graph(graph, near)
    with pytest.raises(ValueError, match='conflicting'):m.review(corpus, audit, graph, tmp_path/'out')
    assert not (tmp_path/'out').exists()

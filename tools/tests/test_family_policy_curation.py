import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


m = module('family_curation_tests', 'tools/curate_posttrain_with_family_policy.py')
f = module('family_curation_parents', 'tools/tests/test_posttrain_family_review_ledger.py')
g = module('family_curation_global_fixture', 'sft/tests/test_global_corpus.py')
from yuformer_sft.governance import stable_hash
from yuformer_sft.question_reservation import normalized_question
from yuformer_sft.packing import encode_chat
import hashlib
import sqlite3


def family(text):return hashlib.sha256(normalized_question(text).encode()).hexdigest()


def fixture(tmp_path, monkeypatch):
    args = f.fixture(tmp_path);science, canonical, benchmark, curated, audit, components = args
    tokenizer_path = ROOT/'tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tokenizer_path));tokenizer_sha = m.sha(tokenizer_path)
    held_prompt = 'Explain the specific mechanism of the scientific example and derive the result.'
    good_science = 'Describe a distinct scientific process with clearly stated assumptions and evidence.'
    rl_prompt = 'A boat travels34 kilometers upstream and21 kilometers downstream. Determine its mean speed.'

    def record(prompt, source='smoltalk', use='sft'):
        r = g.record(prompt, source=source, use=use);r['schema_version'] = 'yuformer-posttrain-v1'
        r['metadata'].update(source_asset_sha256='a'*64,upstream_split='train')
        r['metadata']['quality']['classification'] = 'SOURCE_OR_RULE_NOT_LEARNED_CLASSIFIER'
        r['metadata']['quality']['answer_verification'] = 'NOT_LOCALLY_VERIFIED'
        if use == 'sft':
            encoded = encode_chat(r['messages'], tokenizer)
            r['metadata'].update(token_count=len(encoded.input_ids), assistant_target_tokens=sum(t != -100 for t in encoded.labels[1:]))
        else:
            r['metadata']['task'] = 'math';r['metadata']['reward_contract'] = {'grader': 'strict_integer_final_v1', 'ground_truth': '34'}
        return r

    rl = record(rl_prompt, source='rl_pool', use='rl_math')
    global_rows = [rl, record(rl_prompt), record('Explain binary search in a sorted array.'), record(held_prompt)]
    pool = tmp_path/'global';pool.mkdir();entry = f.artifact(pool/'rows.jsonl', global_rows)
    global_marker = pool/'merge_status.json';f.write(global_marker, {
        'status': 'GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE', 'tokenizer_sha256': tokenizer_sha, 'outputs': {'all': entry}})
    roster = tmp_path/'roster';roster.mkdir();entry = f.artifact(roster/'references.jsonl', [rl])
    f.write(roster/'reservation_status.json', {'status': 'PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE', 'output': entry})
    source_rows = [record(held_prompt, source='open_science_reasoning_2'), record(good_science, source='open_science_reasoning_2')]
    for n, row in enumerate(source_rows):row['sample_id'] = f'{n+1:064x}'
    entry = f.artifact(science/'sft.train.candidate.jsonl', source_rows)
    p = science/'preparation_status.json';s = json.loads(p.read_text());s.update(tokenizer_sha256=tokenizer_sha, outputs={'sft.train.candidate': entry});f.write(p, s)
    p = canonical/'reference_index_status.json';s = json.loads(p.read_text());db = sqlite3.connect(s['database']['path'])
    db.execute('UPDATE raw SET family=?,strict_group=? WHERE source_row=0', (family(held_prompt), '000000000100'+'0'*52))
    db.execute('UPDATE raw SET family=?,strict_group=? WHERE source_row=1', (family(good_science), '000000000100'+'0'*52))
    db.execute('UPDATE raw SET family=?,strict_group=? WHERE source_row=2', (family(good_science), '000000000006'+'0'*52))
    db.execute('UPDATE canonical_holds SET family=?', (family(held_prompt),));db.commit();db.close()
    s['database']['sha256'] = m.sha(Path(s['database']['path']));s['database']['bytes'] = Path(s['database']['path']).stat().st_size
    s['source_and_input_pins'][str(science/'preparation_status.json')] = m.sha(science/'preparation_status.json');f.write(p, s)
    f.write(canonical.with_suffix('.controller.json'), {'status': 'PASS_COMPLETE_CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_NOT_TRAINING_RELEASE', 'result_sha256': m.sha(p)})
    p = benchmark/'all_reference_status.json';s = json.loads(p.read_text());s['source_and_input_pins'][str(science/'preparation_status.json')] = m.sha(science/'preparation_status.json');f.write(p, s)
    f.write(benchmark.with_suffix('.controller.json'), {'status': 'PASS_ALL15_REFERENCE_SCIENCE_REVIEW_NOT_TRAINING_RELEASE', 'result_sha256': m.sha(p)})
    p = curated/'curation_status.json';s = json.loads(p.read_text());s.update(tokenizer_sha256=tokenizer_sha, global_pool_status_sha256=m.sha(global_marker));f.write(p, s)
    s = json.loads(audit.read_text());s.update(tokenizer_sha256=tokenizer_sha, curation_status_sha256=m.sha(p));f.write(audit, s)
    p = components/'component_review_status.json';s = json.loads(p.read_text());s['source_and_input_pins'] = {
        str(curated/'curation_status.json'): m.sha(curated/'curation_status.json'), str(audit): m.sha(audit)};f.write(p, s)
    ledger = tmp_path/'ledger';f.m.build(*args, ledger, tmp_path/'ledger-index')
    f.write(ledger.with_suffix('.controller.json'), {'status': 'PASS_COMPLETE_FAMILY_REVIEW_LEDGER_NOT_TRAINING_RELEASE', 'result_sha256': m.sha(ledger/'family_review_status.json')})
    config = {'seed': 17, 'global_pool': 'global', 'reservation_roster': 'roster', 'all_benchmarks': [],
        'code_reward_sources': [], 'family_review_ledger': 'ledger', 'canonical_science_references': 'canonical',
        'science_reference_catalog': 'benchmark', 'science_sources': ['science'], 'tokenizer': str(tokenizer_path),
        'source_priority': {'smoltalk': 1, 'open_science_reasoning_2': 2},
        'sft_train_source_caps': {'smoltalk': 10, 'open_science_reasoning_2': 10}, 'rl_prompt_token_cap': 4096,
        'max_sft_context_tokens': 32768, 'short_sft_context_tokens': 8192,
        'heldout_max_per_source_stage_split': 10, 'rows_per_shard': 2, 'scope': 'Synthetic full-family curation fixture, not a release.'}
    config_path = tmp_path/'config.json';f.write(config_path, config)
    monkeypatch.setenv('YUFORMER_ROOT', str(tmp_path));monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setattr(m, 'cpu_admission', lambda: {'admitted': True, 'scope': 'fixture; actual qualification launcher enforces original guard'})
    from yuformer_sft.canonical_benchmarks import CanonicalBenchmarkIndex
    reference = CanonicalBenchmarkIndex([('synthetic_unmatched_reference', 'fixture', 'A separate unmatched benchmark task that is never present in a fixture answer.')])
    monkeypatch.setattr(m, 'build_reference_index', lambda root, config: (reference, {}))
    return SimpleNamespace(config=config_path, out=tmp_path/'out', scratch=tmp_path/'selection'), held_prompt, good_science


def test_complete_recuration_consumes_holds_preserves_rl_and_raw_dropped_heldout_alias(tmp_path, monkeypatch):
    args, held, science = fixture(tmp_path, monkeypatch);m.run(args)
    state = json.loads((args.out/'curation_status.json').read_text())
    assert state['status'] == 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'
    assert state['counts']['selected_sft_train'] == 1 and state['counts']['selected_rl_train'] == 1
    assert state['counts']['selected_sft_test'] == 1
    assert state['raw_science_split_fences']['raw_reference_rows'] == 3
    selected = [json.loads(line) for path in args.out.rglob('part-*.jsonl') for line in path.read_text().splitlines()]
    assert len(selected) == 3 and all(row['messages'][0]['content'] != held for row in selected)
    import jsonschema
    validator=jsonschema.Draft202012Validator(json.loads((ROOT/'sft/schemas/posttrain_curated.schema.json').read_text()))
    for row in selected:
        validator.validate(row)
        if row['metadata']['use']=='sft':
            encoded=encode_chat(row['messages'],Tokenizer.from_file(str(ROOT/'tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json')))
            assert len(encoded.input_ids)==row['metadata']['token_count']
            assert sum(t!=-100 for t in encoded.labels[1:])==row['metadata']['assistant_target_tokens']
    assert next(row for row in selected if row['messages'][0]['content'] == science)['split'] == 'test'
    assert all(row['metadata']['curation']['family_review_policy']['status'] == 'NO_HOLD_UNDER_BOUND_POLICY_NOT_RELEASE' for row in selected)
    decisions = [json.loads(line) for line in (args.out/'curation_decisions.jsonl').read_text().splitlines()]
    assert sum(any(reason.startswith('family_policy:') for reason in row['reasons']) for row in decisions) == 2
    assert state['family_policy_applied']['rows'] == 6


def test_final_config_mutation_fails_closed_before_candidate_terminal(tmp_path, monkeypatch):
    args, _, _ = fixture(tmp_path, monkeypatch);original = m.Shards.write;changed = False
    def mutate(shards, cohort, row):
        nonlocal changed
        original(shards, cohort, row)
        if not changed:args.config.write_text(args.config.read_text()+' ');changed = True
    monkeypatch.setattr(m.Shards, 'write', mutate)
    with pytest.raises(ValueError):m.run(args)
    assert json.loads((args.out/'curation_status.json').read_text())['status'] == 'FAIL_FAMILY_POLICY_CURATION_NO_RELEASE'


def test_incomplete_science_source_rejected_before_output_creation(tmp_path, monkeypatch):
    args, _, _ = fixture(tmp_path, monkeypatch)
    original = m.load_science_sources
    def reject(root, config, policy, tokenizer_sha):
        p = root/'science/preparation_status.json';s = json.loads(p.read_text());s['phase'] = 'running';f.write(p, s)
        return original(root, config, policy, tokenizer_sha)
    monkeypatch.setattr(m, 'load_science_sources', reject)
    with pytest.raises(ValueError):m.run(args)
    assert not args.out.exists()

"""A valid source-hash back-reference must also bind output text/attribution."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from yuformer_sft.packing import encode_chat

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('selected_fidelity_fixture', ROOT/'tools/tests/test_selected_family_policy_audit.py')
f = importlib.util.module_from_spec(spec);spec.loader.exec_module(f)


@pytest.mark.parametrize('tamper', ['assistant_text', 'license', 'license_cohort'])
def test_fresh_schema_token_contract_and_real_source_hash_cannot_hide_output_tampering(tmp_path, monkeypatch, tamper):
    selection, original_contract, _, _ = f.fixture(tmp_path, monkeypatch)
    status_path = selection.out/'curation_status.json';state = json.loads(status_path.read_text())
    for relative in state['outputs']:
        if relative.startswith('sft/8k/train/'):
            path = selection.out/relative;rows = [json.loads(line) for line in path.read_text().splitlines()]
            row = rows[0]
            if tamper == 'assistant_text':
                row['messages'][-1]['content'] = 'Another valid answer.'
                tokenizer = Tokenizer.from_file(str(ROOT/'tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json'))
                encoded = encode_chat(row['messages'], tokenizer)
                row['metadata'].update(token_count=len(encoded.input_ids), assistant_target_tokens=sum(t != -100 for t in encoded.labels[1:]))
            elif tamper == 'license':
                row['license'] = 'Apache-2.0';row['metadata']['curation']['license_cohort'] = 'Apache-2.0'
            else:
                row['metadata']['curation']['license_cohort'] = 'Apache-2.0'
            path.write_text(''.join(json.dumps(value)+'\n' for value in rows));break
    f.rebind_parents(selection, original_contract)
    # Run the actual independent legacy contract again. Schema, loss targets,
    # reservations and counts still pass; the new checker must supply fidelity.
    fresh = tmp_path/'fresh-after-tamper-contract.json'
    f.contract_tool.main(SimpleNamespace(corpus=selection.out, roster=tmp_path/'roster',
        schema=ROOT/'sft/schemas/posttrain_curated.schema.json',
        tokenizer=ROOT/'tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json',
        scratch=tmp_path/'fresh-contract-index', out=fresh))
    assert json.loads(fresh.read_text())['status'] == 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
    with pytest.raises(ValueError):f.run(tmp_path, selection, fresh)


def payload_fixture(tmp_path, use):
    import sqlite3
    raw = {'sample_id': '8'*64, 'schema_version': 'yuformer-posttrain-v1', 'split': 'train',
        'source': 'fixture', 'source_revision': 'a'*40, 'license': 'MIT',
        'messages': [{'role': 'user', 'content': 'A sufficiently complete source task?'}],
        'metadata': {'source_id': 'fixture', 'use': use, 'upstream_metadata': {}, 'quality': {'decision': 'candidate'}}}
    if use == 'sft':raw['messages'].append({'role': 'assistant', 'content': '<think>Complete reasoning.</think> A final answer.'})
    else:raw['messages'][0]['content'] += '\r\nKeep the actor prompt exactly.'
    db = f.m.local_index(tmp_path/'payload/index.sqlite');f.m.index_input(db, raw, {})
    import copy
    selected = copy.deepcopy(raw);selected['schema_version'] = 'yuformer-posttrain-v2'
    selected['metadata']['curation'] = {'canonical_question_sha256': f.m.canonical(raw, {}),
        'source_record_sha256': f.m.stable_hash(raw), 'license_cohort': 'MIT',
        'family_review_policy': {'ledger_status_sha256': 'a'*64, 'status': 'NO_HOLD_UNDER_BOUND_POLICY_NOT_RELEASE', 'reason_codes': []}}
    holds = sqlite3.connect(':memory:');holds.execute('CREATE TABLE holds(family TEXT,reason TEXT)')
    return db, holds, raw, selected


def test_exact_production_canonical_thinking_transformation_is_allowed(tmp_path):
    db, holds, raw, selected = payload_fixture(tmp_path, 'sft')
    selected['messages'] = f.m.canonical_messages(raw['messages'])
    assert f.m.check_selected(db, holds, selected, {}, 'a'*64) == ('sft', 'train')
    db.close();holds.close()


def test_rl_messages_cannot_be_silently_canonicalized_like_sft(tmp_path):
    db, holds, raw, selected = payload_fixture(tmp_path, 'rl_math')
    selected['messages'][0]['content'] = raw['messages'][0]['content'].replace('\r\n', '\n')
    with pytest.raises(ValueError, match='messages differ'):f.m.check_selected(db, holds, selected, {}, 'a'*64)
    db.close();holds.close()

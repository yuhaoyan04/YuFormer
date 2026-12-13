"""Fail closed on raw-only code sources and inconsistent reward provenance."""
import hashlib
import json
from pathlib import Path
import sqlite3

from .question_reservation import normalized_question, task_body


def raw_task_reference_map(path):
    result = {}
    with Path(path).open() as handle:
        for line in handle:
            record = json.loads(line)
            if record['metadata']['source_id'] in ('apps_train', 'mbpp_train', 'taco_train'):
                result[record['sample_id']] = record['messages'][0]['content']
    return result


def reward_family(record, raw_task_reference=None):
    body = task_body(record) if raw_task_reference is None else raw_task_reference
    return hashlib.sha256(normalized_question(body).encode()).hexdigest()


class RewardFamilyContracts:
    def __init__(self):
        self.first = {}
        self.blocked = set()

    def observe(self, family, record):
        m = record['metadata']
        provenance = m.get('reward_source_variants', {})
        if family not in self.first and len(self.first) >= 100000:
            raise MemoryError('code reward family index exceeds100000 families')
        self.first.setdefault(family, None)
        if provenance.get('status') == 'CONFLICT_REVIEW_ONLY':
            self.blocked.add(family)
        elif m['quality']['decision'] == 'candidate':
            variants = provenance.get('variants', [])
            effective = {v['effective_tests_sha256'] for v in variants}
            if (provenance.get('status') != 'CONSISTENT_UNDER_DECLARED_POLICY' or len(effective) != 1
                    or any(v['decision'] != 'candidate' for v in variants)):
                raise ValueError('candidate source has unresolved reward variants')
            value = next(iter(effective))
            previous = self.first[family]
            if previous is not None and previous != value:
                self.blocked.add(family)
            if previous is None:
                self.first[family] = value
        return family in self.blocked


def load_reward_families(root, inputs, *, raw_task_references=None):
    index = RewardFamilyContracts()
    for entry in inputs:
        if 'source' not in entry:
            continue
        directory = Path(root)/entry['source']
        if (not directory.resolve().is_relative_to(Path(root).resolve())
                or sha(directory/'preparation_status.json') != entry['status_sha256']
                or sha(directory/'candidate_index.sqlite') != entry['database_sha256']):
            raise ValueError('audited code source no longer matches curation inputs')
        state = json.loads((directory/'preparation_status.json').read_text())
        validate_reward_source(directory, state)
        db = sqlite3.connect((directory/'candidate_index.sqlite').resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
        try:
            for payload, in db.execute('SELECT record FROM records'):
                record = json.loads(payload)
                try:
                    family = reward_family(record, (raw_task_references or {}).get(record['sample_id']))
                except (ValueError, StopIteration):
                    continue
                index.observe(family, record)
        finally:
            db.close()
    return index


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1 << 20):
            value.update(block)
    return value.hexdigest()


def effective_tests_sha256(bundle):
    kind = bundle['kind']
    if kind == 'isolated_python_stdio_whitespace_v1':
        effective = {'kind': kind, 'tests': bundle['tests']}
    elif kind in ('isolated_python_literal_calls_v1', 'isolated_python_literal_calls_v2'):
        effective = {'kind': kind, 'assertions': bundle['assertions'], 'setup': bundle.get('setup', '')}
    else:
        raise ValueError('unsupported effective code reward contract kind')
    raw = json.dumps(effective,
        ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def validate_reward_source(directory, state):
    directory = Path(directory)
    if (state.get('status') != 'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE'
            or state.get('variant_reconciliation_status') != 'PASS_VARIANT_ACCOUNTING_CONFLICTS_QUARANTINED_NOT_TRAINING_RELEASE'):
        raise ValueError('raw code events require reward-variant reconciliation before curation')
    counts = state['counts']
    if (counts['unique_dialogues'] <= 0 or counts['raw_input_rows'] != counts['unique_dialogues']+counts['duplicate_rows']
            or sum(v['rows'] for v in state['outputs'].values()) != counts['unique_dialogues']):
        raise ValueError('reconciled raw/unique/output accounting mismatch')
    for entry in state['outputs'].values():
        relative = Path(entry['file'])
        target = directory/relative
        if (relative.is_absolute() or '..' in relative.parts or target.is_symlink()
                or not target.resolve().is_relative_to(directory.resolve()) or sha(target) != entry['sha256']):
            raise ValueError('reconciled reward output identity mismatch')
    database = directory/'candidate_index.sqlite'
    wal = database.with_name(database.name+'-wal')
    if (database.is_symlink() or not database.resolve().is_relative_to(directory.resolve())
            or (wal.exists() and wal.stat().st_size) or sha(database) != state['database_sha256']):
        raise ValueError('reconciled reward database changed or uncheckpointed')
    db = sqlite3.connect(database.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
    try:
        decisions = dict(db.execute('SELECT decision,count(*) FROM records GROUP BY decision'))
    finally:
        db.close()
    if (sum(decisions.values()) != counts['unique_dialogues'] or set(decisions)-{'candidate', 'review'}
            or any(decisions.get(d, 0) != counts.get('emitted_'+d, 0) for d in ('candidate', 'review'))):
        raise ValueError('reconciled reward database decisions/counts mismatch')


def validate_candidate_reward_variants(record, bundle):
    if bundle.get('kind') in ('isolated_python_literal_calls_v1', 'isolated_python_literal_calls_v2'):
        raise ValueError('literal-call reward is blocked pending a trusted completion evaluator')
    m = record['metadata']
    provenance = m.get('reward_source_variants', {})
    variants = provenance.get('variants', [])
    if (provenance.get('status') != 'CONSISTENT_UNDER_DECLARED_POLICY' or not variants
            or provenance.get('retained_sample_id') != record['sample_id']
            or len({v['sample_id'] for v in variants}) != len(variants)):
        raise ValueError('selected code candidate lacks consistent reward variants')
    effective = effective_tests_sha256(bundle)
    if (any(v['decision'] != 'candidate' or v['effective_tests_sha256'] != effective for v in variants)
            or len({v['split'] for v in variants}) != 1
            or len({v['upstream_split'] for v in variants}) != 1):
        raise ValueError('selected code candidate has conflicting reward tests/decision/split')
    retained = next(v for v in variants if v['sample_id'] == record['sample_id'])
    if (retained['source_file'] != m['source_file'] or retained['source_row'] != m['source_row']
            or retained['source_revision'] != record['source_revision']
            or retained['asset']['sha256'] != m['reward_contract']['asset']['sha256']
            or (retained['upstream_split'] == 'test' and record['split'] != 'test')):
        raise ValueError('selected reward variant source/asset identity mismatch')
    return effective

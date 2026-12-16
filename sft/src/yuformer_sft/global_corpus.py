"""Cross-source split fencing, provenance-preserving dedup and risk quarantine."""
import hashlib
import json
import re
import unicodedata

from .governance import stable_hash


def family_id(messages):
    prompt = next(m['content'] for m in messages if m['role'] == 'user')
    # This is a conservative split fence, not a text rewrite or semantic dedup.
    value = ''.join(unicodedata.normalize('NFKC', prompt).split())
    return hashlib.sha256(value.encode()).hexdigest()


def inspect_record(record, benchmark_index):
    record = json.loads(json.dumps(record, ensure_ascii=False, allow_nan=False))
    meta = record['metadata']
    changes = []
    if meta['source_id'] == 'openthoughts':
        for message in record['messages']:
            if message['role'] == 'system' and '<|begin_of_thought|>' in message['content']:
                meta['original_source_system_prompt'] = message['content']
                message['content'] = 'Solve the problem carefully and provide a clear final answer.'
                changes.append('legacy_reasoning_format_system_migrated_to_canonical_chat')
    overlap = benchmark_index.scan(record['messages'])
    reasons = list(meta['quality']['reasons'])
    if overlap['status'] != 'NO_MATCH_UNDER_DECLARED_POLICY':
        reasons.append('benchmark_overlap_quarantine')
    text = '\n'.join(str(m.get(k,'')) for m in record['messages'] for k in ('content','reasoning_content'))
    if re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}', text):
        reasons.append('possible_secret_material_quarantine')
    if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', text):
        reasons.append('email_requires_privacy_context_review')
    upstream = meta['upstream_metadata']
    if meta['use'] == 'rl_math':
        ground = upstream.get('reward_model',{}).get('ground_truth')
        if not isinstance(ground,str) or not re.fullmatch(r'[+-]?\d{1,12}', ground.strip()):
            reasons.append('integer_grader_cannot_verify_ground_truth')
        else:
            meta['reward_contract'] = {'grader':'strict_integer_final_v1','ground_truth':str(int(ground)),
                'scope':'Final integer equality only; not proof or reasoning verification'}
    if meta['use'] == 'rl_code':
        if upstream.get('official_tests_complete') is not True:
            reasons.append('incomplete_official_code_tests')
        if upstream.get('input_mode') != 'stdio' or upstream.get('interaction_format'):
            reasons.append('unsupported_or_interactive_code_problem')
        if upstream.get('generated_checker'):
            reasons.append('custom_checker_requires_separate_qualification')
        meta['reward_contract'] = {'grader':'UNQUALIFIED_CODEFORCES_OFFICIAL_TESTS',
            'scope':'Source candidate only; do not award a reward from examples or generated test counts'}
        reasons.append('code_reward_gold_calibration_pending')
    decision = 'review' if reasons or meta['quality']['decision'] != 'candidate' else 'candidate'
    meta['quality'].update(decision=decision,reasons=sorted(set(reasons)))
    meta['global_governance'] = {'version':'cross-source-v1', 'prompt_family_id':family_id(record['messages']),
        'benchmark_overlap':overlap,'transformations':changes,
        'near_duplicate_scope':'NFKC whitespace-variant prompt families only; no semantic/paraphrase guarantee'}
    return record


SOURCE_FAMILY_FENCE_SCHEMA = 'yuformer-source-family-fences-v1'


def record_family_fence(record):
    """Keys only, from every adapted row before answer/quality suppression."""
    meta = record['metadata']
    split = record['split']
    if split not in ('train', 'validation', 'test'):
        raise ValueError('invalid source family split')
    split = 2 if meta['upstream_split'] == 'test' else ('train', 'validation', 'test').index(split)
    return family_id(record['messages']), split, int(meta['use'].startswith('rl_'))


def ingest_family_fences(db, rows):
    """Import source-wide holdout/RL fences before record ingest; no QA text."""
    for family, split, reserved_rl in rows:
        if (type(family) is not str or len(family) != 64
                or any(char not in '0123456789abcdef' for char in family)
                or type(split) is not int or split not in (0, 1, 2)
                or type(reserved_rl) is not int or reserved_rl not in (0, 1)):
            raise ValueError('invalid source family fence row')
        db.execute('INSERT INTO families VALUES(?,?,?,0) ON CONFLICT(id) DO UPDATE SET '
                   'split=max(split,excluded.split),rl=max(rl,excluded.rl)',
                   (family, split, reserved_rl))


def initialize(db):
    db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA cache_size=-65536;
        CREATE TABLE families(id TEXT PRIMARY KEY, split INTEGER NOT NULL, rl INTEGER NOT NULL, risk INTEGER NOT NULL);
        CREATE TABLE records(dialogue TEXT PRIMARY KEY, sample_id TEXT, family TEXT, decision TEXT,
          branch TEXT, task TEXT, language TEXT, tokens INTEGER, record TEXT);
        CREATE INDEX record_family ON records(family);
        CREATE TABLE provenance(dialogue TEXT, sample_id TEXT, source TEXT, revision TEXT,
          source_file TEXT, source_row INTEGER, license TEXT, PRIMARY KEY(dialogue,sample_id));
        CREATE TABLE groups(id TEXT PRIMARY KEY, holdout INTEGER NOT NULL, rl INTEGER NOT NULL);
    ''')


def ingest(db, record, *, holdout=False, reserved_rl=False):
    meta = record['metadata']
    group = meta['prompt_group_id']
    db.execute('INSERT INTO groups VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET holdout=max(holdout,excluded.holdout),rl=max(rl,excluded.rl)',
               (group,int(holdout),int(reserved_rl)))
    family = meta['global_governance']['prompt_family_id']
    split = 2 if holdout or record['split']=='test' else (1 if record['split']=='validation' else 0)
    branch = 'rl' if meta['use'].startswith('rl_') else 'sft'
    risk = int(meta['global_governance']['benchmark_overlap']['status'] != 'NO_MATCH_UNDER_DECLARED_POLICY')
    db.execute('INSERT INTO families VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET split=max(split,excluded.split),rl=max(rl,excluded.rl),risk=max(risk,excluded.risk)',
               (family,split,int(reserved_rl or branch=='rl'),risk))
    dialogue = stable_hash(record['messages'])
    prior = db.execute('SELECT decision FROM records WHERE dialogue=?',(dialogue,)).fetchone()
    decision = meta['quality']['decision']
    # A review-only license must never displace an independently licensed,
    # structurally eligible copy. All distinct source provenance is retained.
    if prior is None or (prior[0] != 'candidate' and decision == 'candidate'):
        db.execute('INSERT OR REPLACE INTO records VALUES(?,?,?,?,?,?,?,?,?)',
                   (dialogue,record['sample_id'],family,decision,branch,meta['task'],meta['language'],
                    meta.get('token_count',0),json.dumps(record,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)))
    db.execute('INSERT OR IGNORE INTO provenance VALUES(?,?,?,?,?,?,?)',
               (dialogue,record['sample_id'],record['source'],record['source_revision'],meta['source_file'],meta['source_row'],record['license']))
    return prior is not None


def emit(db):
    query = '''SELECT r.dialogue,r.record,f.split,f.rl,f.risk,g.holdout,g.rl
        FROM records r JOIN families f ON r.family=f.id
        JOIN groups g ON json_extract(r.record,'$.metadata.prompt_group_id')=g.id ORDER BY r.dialogue'''
    for dialogue, serialized, split, family_rl, risk, holdout, group_rl in db.execute(query):
        record = json.loads(serialized)
        meta = record['metadata']
        # Group flags include dropped source records, not just surviving rows.
        record['split'] = 'test' if holdout else ('train','validation','test')[split]
        reasons = meta['quality']['reasons']
        if risk and 'benchmark_overlap_quarantine' not in reasons:
            reasons.append('same_prompt_family_benchmark_quarantine')
        if (family_rl or group_rl) and not meta['use'].startswith('rl_') and record['split']=='train':
            reasons.append('prompt_reserved_for_rl_across_sources')
        if reasons:
            meta['quality']['decision'] = 'review'
        meta['global_governance']['provenance'] = [dict(zip(
            ('sample_id','source','source_revision','source_file','source_row','license'), row))
            for row in db.execute('SELECT sample_id,source,revision,source_file,source_row,license FROM provenance WHERE dialogue=? ORDER BY source,sample_id',(dialogue,))]
        yield record

#!/usr/bin/env python3
"""Byte-preserving review exclusion and independent exact-subset audit.

Never refills source caps, promotes review records, changes splits/messages, or
declares the remaining complement semantically eligible for training.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MAX_ROWS, MAX_LINE = 2000000, 8 << 20
POLICY = 'EXCLUDE_ALL_COMPONENT_REVIEW_MEMBERS_NO_REFILL'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(1 << 20):h.update(block)
    return h.hexdigest()


def stamp(path):
    s = path.stat();return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def safe(base, relative):
    p = Path(relative)
    if (p.is_absolute() or '..' in p.parts or not p.parts
            or any(x.is_symlink() for x in (base/p, *(base/p).parents))
            or not (base/p).resolve().is_relative_to(base.resolve())):
        raise ValueError('unsafe candidate artifact path')
    return base/p


def read(path):
    if path.stat().st_size > 16 << 20:raise ValueError('oversized metadata')
    return json.loads(path.read_text())


def integer(value):
    if type(value) is not int or value < 0:raise ValueError('invalid nonnegative count')
    return value


def identity(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('invalid selected sample identity')
    return value


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('x') as f:
        f.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n');f.flush();os.fsync(f.fileno())
    os.replace(temporary, path)


def rss_guard():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:') and int(line.split()[1]) > 1024**2:
            raise MemoryError('subset worker exceeds1GiB RSS')


def raw_rows(path, entry, stamps):
    before, h, count = stamp(path), hashlib.sha256(), 0
    if before[2] != integer(entry['bytes']):raise ValueError('input byte count differs')
    with path.open('rb') as f:
        while raw := f.readline(MAX_LINE+1):
            if len(raw) > MAX_LINE or not raw.endswith(b'\n'):raise ValueError('oversized or unterminated JSONL row')
            h.update(raw);count += 1
            if count > MAX_ROWS:raise MemoryError('input row budget exceeded')
            if 'rows' in entry and count > integer(entry['rows']):raise ValueError('input exceeds declared row count')
            yield raw, json.loads(raw)
            if count % 10000 == 0:rss_guard()
    if h.hexdigest() != entry['sha256'] or stamp(path) != before or ('rows' in entry and count != integer(entry['rows'])):
        raise ValueError('input SHA/stat/count changed')
    stamps[str(path)] = before


def context(config_path, root):
    config = read(config_path)
    if config['review_policy'] != POLICY:raise ValueError('only explicit whole-review exclusion is allowed')
    integer(config['expected_parent_rows'])
    paths = {k: safe(root, config[k]) for k in ['parent_corpus', 'parent_contract', 'parent_family', 'parent_all15', 'components', 'component_owner']}
    marker = paths['parent_corpus']/'curation_status.json'
    parent = read(marker);contract = read(paths['parent_contract']);family = read(paths['parent_family'])
    all15 = read(paths['parent_all15']);components = read(paths['components']);owner = read(paths['component_owner'])
    marker_sha, contract_sha = sha(marker), sha(paths['parent_contract'])
    count = sum(integer(e['rows']) for e in parent['outputs'].values())
    if (parent['status'] != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'
            or not 0 < count <= MAX_ROWS or count != config['expected_parent_rows']
            or contract['status'] != 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
            or contract['curation_status_sha256'] != marker_sha or contract['counts']['rows'] != count
            or family['status'] != 'PASS_SELECTED_PAYLOAD_IDENTITY_ALL_INPUT_SPLIT_AND_FAMILY_HOLD_AUDIT_NOT_RELEASE'
            or family['curation_status_sha256'] != marker_sha or family['contract_audit_sha256'] != contract_sha
            or family['counts']['selected_records'] != count or family['counts']['input_records'] != parent['counts']['processed']
            or all15['status'] != 'ALL_DECLARED_BENCHMARK_SELECTED_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE'
            or all15['counts']['records'] != count
            or any(all15['counts'][k] != 0 for k in ['matched_records', 'review_required', 'budget_review_records'])
            or components['status'] != 'COMPONENT_REVIEW_FENCES_COMPUTED_NOT_TRAINING_RELEASE'
            or owner['status'] != 'PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE'):
        raise ValueError('requires actual matching complete parent audits and component controller')
    for evidence in [all15, components]:
        if (evidence['source_and_input_pins'].get(str(marker.resolve())) != marker_sha
                or evidence['source_and_input_pins'].get(str(paths['parent_contract'].resolve())) != contract_sha):
            raise ValueError('review/benchmark evidence refers to another parent')
    required = {str(paths[k].resolve()):sha(paths[k]) for k in ['parent_contract','parent_family','parent_all15']}
    if not any(s.get('status') == 'PASS_CANDIDATE_STAGE' and s.get('returncode') == 0
               and s.get('artifact_sha256') == sha(paths['components'])
               and all(s.get('dependency_sha256',{}).get(p)==h for p,h in required.items()) for s in owner['stages'].values()):
        raise ValueError('component artifact has no actual completed stage')
    pins = {str(p.resolve()): sha(p) for p in [config_path, marker, *[v for k,v in paths.items() if k != 'parent_corpus'], Path(__file__)]}
    members = safe(paths['components'].parent, 'component_members.review-only.jsonl')
    entry = components['outputs'][members.name]
    return config, paths, parent, components, members, entry, pins


def new_work(out, scratch, root, source, paths=None):
    for p in [out, scratch]:
        if p.exists() or any(x.is_symlink() for x in (p, *p.parents)):
            raise ValueError('requires new nonsymlink immutable output/scratch')
        if p.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(p.resolve()):
            raise ValueError('output/scratch overlaps parent corpus')
    if not out.resolve().is_relative_to((root/'data/posttrain').resolve()):
        raise ValueError('candidate output must stay in data/posttrain')
    for key in ['components','parent_family','parent_all15'] if paths else []:
        origin=paths[key].parent.resolve()
        if origin==(root/'data/posttrain').resolve():continue
        if any(p.resolve().is_relative_to(origin) or origin.is_relative_to(p.resolve()) for p in [out,scratch]):
            raise ValueError('output/scratch overlaps immutable evidence directory')
    if out.resolve().is_relative_to(scratch.resolve()) or scratch.resolve().is_relative_to(out.resolve()):
        raise ValueError('output and scratch overlap')
    scratch.mkdir(parents=True)
    filesystem = subprocess.check_output(['stat', '-f', '-c', '%T', str(scratch)], text=True).strip()
    if filesystem in ['nfs', 'nfs4', 'cifs', 'smb2']:raise ValueError('subset scratch must be local')
    out.mkdir(parents=True)
    db = sqlite3.connect(scratch/'subset_index.sqlite')
    db.executescript('PRAGMA journal_mode=DELETE;PRAGMA synchronous=FULL;PRAGMA cache_size=-32768;PRAGMA temp_store=FILE; CREATE TABLE mask(id TEXT PRIMARY KEY);')
    return db


def mask_rows(db, members, entry, expected, stamps):
    n = 0
    for _, row in raw_rows(members, entry, stamps):
        if row['decision'] != 'REVIEW_ONLY_NO_AUTOMATIC_DROP_OR_RELEASE' or not row['reasons']:
            raise ValueError('invalid whole-component review member')
        db.execute('INSERT INTO mask VALUES(?)', (identity(row['sample_id']),));n += 1
    if n != integer(expected):raise ValueError('component review member count differs')
    db.commit();return n


def account(record, relative, totals):
    parts = Path(relative).parts
    if len(parts) != 5:raise ValueError('invalid cohort geometry')
    branch, stage, split, source = parts[:4];m = record['metadata']
    if (branch not in ['sft','rl'] or split not in ['train','validation','test']
            or record['split'] != split or m['source_id'] != source or m['selected_curriculum'] != stage
            or m['quality']['decision'] != 'candidate' or (m['use'].startswith('rl_')) != (branch == 'rl')):
        raise ValueError('candidate cohort identity differs')
    cohort = '/'.join(parts[:4]);totals['selected'][f'selected_{branch}_{split}'] += 1
    totals['cohorts'][f'{cohort}/{m["task"]}/{m["language"]}'] += 1
    totals['serialized_tokens'][cohort] += integer(m['token_count'])
    totals['assistant_targets'][cohort] += integer(m['assistant_target_tokens'])
    if branch == 'sft' and split == 'train':totals['source_train_counts']['sft_train/'+source] += 1


def counters():return {k: Counter() for k in ['selected','cohorts','serialized_tokens','assistant_targets','source_train_counts']}


def unchanged(pins, stamps):
    if any(sha(Path(p)) != h for p,h in pins.items()) or any(stamp(Path(p)) != s for p,s in stamps.items()):
        raise ValueError('bound implementation/metadata/input changed')


def materialize(config_path, out, scratch, *, root=ROOT, admission=None):
    config, paths, parent, components, members, entry, pins = context(config_path, root)
    db = new_work(out, scratch, root, paths['parent_corpus'],paths);stamps = {};totals = counters();outputs = {}
    status = {'status':'MATERIALIZING_REVIEW_EXCLUDED_CANDIDATES_NOT_RELEASED','started_at':datetime.now(timezone.utc).isoformat(),'memory_admission':admission}
    count = kept = excluded = 0
    try:
        mask = mask_rows(db, members, entry, components['counts']['review_member_rows'], stamps)
        db.execute('CREATE TABLE seen(id TEXT PRIMARY KEY)')
        for relative, expected in sorted(parent['outputs'].items()):
            handle = None;h = hashlib.sha256();n = size = 0
            try:
                for raw, record in raw_rows(safe(paths['parent_corpus'], relative), expected, stamps):
                    identifier = identity(record['sample_id']);db.execute('INSERT INTO seen VALUES(?)',(identifier,));count += 1
                    if db.execute('SELECT 1 FROM mask WHERE id=?',(identifier,)).fetchone():excluded += 1;continue
                    if handle is None:
                        dest = safe(out, relative);dest.parent.mkdir(parents=True,exist_ok=True);handle = dest.open('xb')
                    handle.write(raw);h.update(raw);size += len(raw);n += 1;kept += 1;account(record, relative, totals)
                    if count % 10000 == 0:db.commit();rss_guard()
            finally:
                if handle is not None:handle.flush();os.fsync(handle.fileno());handle.close()
            if n:outputs[relative] = {'rows':n,'bytes':size,'sha256':h.hexdigest()}
        if count != config['expected_parent_rows'] or excluded != mask or not kept:
            raise ValueError('parent/mask/kept counts disagree or subset empty')
        if db.execute('SELECT mask.id FROM mask LEFT JOIN seen USING(id) WHERE seen.id IS NULL LIMIT 1').fetchone():
            raise ValueError('review references missing parent identity')
        db.commit();db.close();db = None;unchanged(pins, stamps)
        result = dict(parent)
        result.update(status='CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE',updated_at=datetime.now(timezone.utc).isoformat(),
            config_sha256=sha(config_path),parent_curation_config_sha256=parent['config_sha256'],outputs=outputs,
            source_pins={**parent['source_pins'],str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))},
            derivation={'kind':'BYTE_IDENTICAL_DROP_ONLY_REVIEW_EXCLUSION','policy':POLICY,'parent_rows':count,
                'kept_rows':kept,'excluded_rows':excluded,'parent_curation_status_sha256':sha(paths['parent_corpus']/'curation_status.json'),
                'component_status_sha256':sha(paths['components']),'proof_input_pins':pins},
            scope='Byte-preserving candidate subset: exclude every component review member, no refill/review promotion/split or payload changes. Remaining complement is NOT semantically admitted or training-released.')
        result['counts'] = {**parent['counts'],'review_excluded_rows':excluded}
        for branch in ['sft','rl']:
            for split in ['train','validation','test']:
                key=f'selected_{branch}_{split}';result['counts'][key]=totals['selected'][key]
        for key in ['cohorts','serialized_tokens','assistant_targets','source_train_counts']:result[key]=dict(totals[key])
        atomic(out/'curation_status.json',result)
        status.update(status='PASS_REVIEW_EXCLUDED_BYTE_CANDIDATES_NOT_INDEPENDENT_AUDIT_OR_RELEASE',parent_rows=count,kept_rows=kept,excluded_rows=excluded,curation_status_sha256=sha(out/'curation_status.json'),proof_input_pins=pins)
    except BaseException as error:
        status.update(status='FAIL_REVIEW_EXCLUDED_CANDIDATES_NO_RELEASE',error_type=type(error).__name__,error=str(error)[:500]);raise
    finally:
        if db is not None:db.close()
        status['updated_at']=datetime.now(timezone.utc).isoformat();atomic(out/'refinement_status.json',status)
    return status


def audit(config_path, corpus, out, scratch, *, root=ROOT, admission=None):
    config, paths, parent, components, members, entry, pins = context(config_path, root)
    for target in [out, scratch]:
        if target.resolve().is_relative_to(corpus.resolve()) or corpus.resolve().is_relative_to(target.resolve()):
            raise ValueError('audit output/scratch overlaps derived corpus')
    db = new_work(out, scratch, root, paths['parent_corpus'],paths);stamps = {};totals = counters()
    status={'status':'AUDITING_EXACT_REVIEW_PRUNED_SUBSET_NOT_RELEASED','started_at':datetime.now(timezone.utc).isoformat(),'memory_admission':admission}
    try:
        marker=corpus/'curation_status.json';subset=read(marker);pins[str(marker.resolve())]=sha(marker)
        if subset['status']!='CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE' or subset['config_sha256']!=sha(config_path):
            raise ValueError('subset not complete or config differs')
        allowed={'status','updated_at','config_sha256','parent_curation_config_sha256','outputs','source_pins','derivation','scope','counts','cohorts','serialized_tokens','assistant_targets','source_train_counts'}
        if (any(subset.get(k)!=v for k,v in parent.items() if k not in allowed)
                or set(subset)-set(parent)-allowed
                or subset.get('parent_curation_config_sha256')!=parent['config_sha256']
                or subset['source_pins']!={**parent['source_pins'],str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
                or not set(subset['outputs']).issubset(parent['outputs'])):
            raise ValueError('subset changed immutable parent manifest fields')
        selected_keys={f'selected_{b}_{s}' for b in ['sft','rl'] for s in ['train','validation','test']}
        if any(subset['counts'].get(k)!=v for k,v in parent['counts'].items() if k not in selected_keys):
            raise ValueError('subset changed original input census')
        mask = mask_rows(db,members,entry,components['counts']['review_member_rows'],stamps)
        db.executescript('CREATE TABLE expected(id TEXT PRIMARY KEY,digest TEXT,relative TEXT,ordinal INTEGER); CREATE TABLE emitted(id TEXT PRIMARY KEY);')
        n=0
        for relative, expected in sorted(parent['outputs'].items()):
            for raw, record in raw_rows(safe(paths['parent_corpus'],relative),expected,stamps):
                n+=1;db.execute('INSERT INTO expected VALUES(?,?,?,?)',(identity(record['sample_id']),hashlib.sha256(raw).hexdigest(),relative,n))
                if n%10000==0:db.commit();rss_guard()
        if n!=config['expected_parent_rows']:raise ValueError('parent scan incomplete')
        if db.execute('SELECT mask.id FROM mask LEFT JOIN expected USING(id) WHERE expected.id IS NULL LIMIT 1').fetchone():
            raise ValueError('mask identity absent from parent')
        last=count=0
        for relative, expected in sorted(subset['outputs'].items()):
            if integer(expected['rows'])==0:raise ValueError('empty artifact must not enter subset manifest')
            for raw, record in raw_rows(safe(corpus,relative),expected,stamps):
                identifier=identity(record['sample_id'])
                row=db.execute('SELECT digest,relative,ordinal FROM expected WHERE id=?',(identifier,)).fetchone()
                if (row is None or row[0]!=hashlib.sha256(raw).hexdigest() or row[1]!=relative or row[2]<=last
                        or db.execute('SELECT 1 FROM mask WHERE id=?',(identifier,)).fetchone()):
                    raise ValueError('subset has mutated/new/reviewed/reordered/moved record')
                db.execute('INSERT INTO emitted VALUES(?)',(identifier,));last=row[2];count+=1;account(record,relative,totals)
        missing=db.execute('SELECT expected.id FROM expected LEFT JOIN mask USING(id) LEFT JOIN emitted USING(id) WHERE mask.id IS NULL AND emitted.id IS NULL LIMIT 1').fetchone()
        if missing or not count or count!=n-mask:raise ValueError('subset is not exact parent minus ALL review members')
        for key in ['cohorts','serialized_tokens','assistant_targets','source_train_counts']:
            if Counter(subset[key])!=totals[key]:raise ValueError('derived aggregate differs')
        if subset['counts'].get('review_excluded_rows')!=mask or set(subset['counts'])-set(parent['counts'])-{'review_excluded_rows'}:
            raise ValueError('derived review count or unknown census field differs')
        for branch in ['sft','rl']:
            for split in ['train','validation','test']:
                key=f'selected_{branch}_{split}'
                if subset['counts'].get(key,0)!=totals['selected'][key]:raise ValueError('derived split count differs')
        derivation=subset['derivation']
        if (derivation['kind']!='BYTE_IDENTICAL_DROP_ONLY_REVIEW_EXCLUSION'
                or derivation['proof_input_pins']!={p:h for p,h in pins.items() if p!=str(marker.resolve())}
                or derivation['policy']!=POLICY or derivation['parent_rows']!=n or derivation['kept_rows']!=count
                or derivation['excluded_rows']!=mask or derivation['parent_curation_status_sha256']!=sha(paths['parent_corpus']/'curation_status.json')
                or derivation['component_status_sha256']!=sha(paths['components'])):raise ValueError('derivation identity/count differs')
        db.commit();db.close();db=None;unchanged(pins,stamps)
        status.update(status='PASS_EXACT_BYTE_SUBSET_AND_WHOLE_REVIEW_EXCLUSION_NOT_TRAINING_RELEASE',
            parent_rows=n,kept_rows=count,excluded_rows=mask,curation_status_sha256=sha(marker),proof_input_pins=pins,
            scope='Every output raw JSONL line identical to same immutable parent ID/path/order; exact set difference against all component review members. Parent message/source/split/family/all15 evidence inherits only by this byte inclusion. No semantic eligibility, new token recipe, full encoding/pack or GPU release.')
    except BaseException as error:
        status.update(status='FAIL_EXACT_BYTE_SUBSET_AUDIT_NO_RELEASE',error_type=type(error).__name__,error=str(error)[:500]);raise
    finally:
        if db is not None:db.close()
        status['updated_at']=datetime.now(timezone.utc).isoformat();atomic(out/'subset_audit_status.json',status)
    return status


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['materialize','audit'])
    for flag in ['config','out','scratch']:p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--corpus',type=Path);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or any(os.environ.get(k)!='1' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']):
        raise RuntimeError('CPU isolation environment required')
    os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
    spec=importlib.util.spec_from_file_location('review_subset_memory',ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');memory=importlib.util.module_from_spec(spec);spec.loader.exec_module(memory)
    admission=memory.headroom(read(ROOT/'sft/configs/posttrain_cpu_pipeline_v2.json'))
    if not admission['admitted']:raise RuntimeError('original memory admission refused before allocation')
    scratch_base=Path(os.environ['YUFORMER_POSTTRAIN_SCRATCH']).resolve()
    if a.scratch.resolve()==scratch_base or not a.scratch.resolve().is_relative_to(scratch_base):
        raise ValueError('scratch must be a new child of declared posttrain scratch root')
    signal.signal(signal.SIGTERM,lambda signum,frame:(_ for _ in ()).throw(KeyboardInterrupt('subset SIGTERM')))
    if a.mode=='audit':
        if a.corpus is None:p.error('--corpus required for audit')
        result=audit(a.config,a.corpus,a.out,a.scratch,admission=admission)
    else:result=materialize(a.config,a.out,a.scratch,admission=admission)
    print(json.dumps({'status':result['status'],'kept_rows':result['kept_rows'],'excluded_rows':result['excluded_rows']}),flush=True)

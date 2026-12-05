"""Qualify and clone a FAILED raw-stage SQLite prefix without trusting telemetry.

Original failed files are never edited. The reader's complete real-source and
committed raw-hash qualification is required before prefix reuse.
"""
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3

from yuformer_sft.governance import stable_hash

POLICY_FUNCTIONS = ('validate_asset','boxed_values','normalized_reference','final_agreement','adapt_science',
    'load_review_ledger','source_quality','create_index','index_reference','index_reference_binding','index_record','reconcile')
POLICY_CONSTANTS = ('SOURCE','REPO','REVISION','FILE','ASSET_SHA','EXPECTED_ROWS','MAX_TEXT_BYTES','MAX_LINE_BYTES')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block:=handle.read(1<<20):h.update(block)
    return h.hexdigest()


def stamp(path):
    s=Path(path).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def policy(path):
    tree=ast.parse(Path(path).read_text());functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    constants={target.id:n.value for n in tree.body if isinstance(n,ast.Assign) for target in n.targets if isinstance(target,ast.Name)}
    if not set(POLICY_FUNCTIONS)<=functions.keys() or not set(POLICY_CONSTANTS)<=constants.keys() or 'main' not in functions:
        raise ValueError('source policy declarations missing')
    loops=[n for n in ast.walk(functions['main']) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='raw']
    if len(loops)!=1:raise ValueError('ambiguous raw-record loop')
    return ({name:ast.dump(functions[name],include_attributes=False) for name in POLICY_FUNCTIONS},
        {name:ast.dump(constants[name],include_attributes=False) for name in POLICY_CONSTANTS},loops[0].body,
        {name:ast.literal_eval(constants[name]) for name in ('SOURCE','REPO','REVISION','FILE','ASSET_SHA','EXPECTED_ROWS')})


def unchanged_policy(old,new):
    a,b=policy(old),policy(new)
    if a[:2]!=b[:2] or len(b[2])<len(a[2]):raise ValueError('adapter/reference/schema policy changed across resume')
    encode=lambda nodes:ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False)
    if encode(a[2])!=encode(b[2][:len(a[2])]):raise ValueError('per-record transformation/counting changed across resume')
    return stable_hash([a[0],a[1],encode(a[2])]),a[3]


def closed_index(path):
    path=Path(path)
    if (not path.is_file() or path.is_symlink() or path.stat().st_nlink!=1
            or any(p.is_symlink() for p in path.parents)
            or any(Path(str(path)+s).exists() for s in ('-wal','-shm','-journal'))):
        raise ValueError('original partial SQLite must be closed with no sidecar or alias')


def producer_exited(owner):
    pid=owner['child_pid'];ticks=owner['child_start_ticks'];p=Path('/proc')/str(pid)/'stat'
    if p.exists():
        fields=p.read_text().rsplit(')',1)[1].split()
        if fields[0]!='Z' and int(fields[19])==ticks:raise ValueError('original source producer still live')


def no_open_readers(path):
    identity=tuple(stamp(path)[:2]);resolved=str(Path(path).resolve())
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            for fd in (proc/'fd').iterdir():
                try:
                    s=fd.stat()
                    if (s.st_dev,s.st_ino)==identity:raise ValueError('partial index has an active reader/writer')
                except FileNotFoundError:pass
            if resolved in (proc/'maps').read_text():raise ValueError('partial index still mapped')
        except (FileNotFoundError,ProcessLookupError):pass


def prepare_receipt(*,failed_status,owner_status,index,decisions,old_source,current_source,reader_qualification,out):
    failed_status,owner_status,index,decisions,old_source,current_source,reader_qualification,out=map(Path,
        (failed_status,owner_status,index,decisions,old_source,current_source,reader_qualification,out))
    if out.exists():raise ValueError('new immutable prefix receipt directory required')
    status=json.loads(failed_status.read_text());owner=json.loads(owner_status.read_text())
    if (status['status']!='FAIL_SCIENCE_SOURCE_PREPARATION_NO_RELEASE' or status['phase']!='raw_rows'
            or status['error_type']!='MemoryError' or owner['status']!='FAIL_SCIENCE_PREPARATION_CONTROLLER_NO_RELEASE'
            or owner['returncode']==0):raise ValueError('only terminal failed raw-stage prefixes are qualified')
    producer_exited(owner);closed_index(index);no_open_readers(index)
    declared=Path(owner['command'][owner['command'].index('--scratch')+1])/'candidate_index.sqlite'
    if declared.resolve()!=index.resolve():raise ValueError('original index does not match failed producer scratch')
    old_pin=status['source_pins'].get(str(current_source.resolve()))
    if old_pin is None or sha(old_source)!=old_pin:raise ValueError('original producer code is not source-bound')
    for name,h in status['source_pins'].items():
        if Path(name).resolve()!=current_source.resolve() and sha(name)!=h:raise ValueError('original source/tokenizer/dependency changed')
    signature,constants=unchanged_policy(old_source,current_source)
    before=stamp(index);db=sqlite3.connect(index.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    db.execute('PRAGMA cache_size=-16384');db.execute('PRAGMA temp_store=FILE')
    try:
        if db.execute('PRAGMA quick_check').fetchone()!=('ok',):raise ValueError('partial SQLite integrity failure')
        n,minimum,maximum=db.execute('SELECT count(*),min(source_row),max(source_row) FROM source_reference_contracts').fetchone()
        if not 0<n<=constants['EXPECTED_ROWS'] or minimum!=0 or maximum!=n-1 or n>status['counts']['source_rows']:
            raise ValueError('durable raw prefix is not contiguous or exceeds observed source')
        if db.execute('SELECT count(*) FROM completed_assets').fetchone()[0] or db.execute("SELECT count(*) FROM sqlite_master WHERE name='source_expected_conflicts'").fetchone()[0]:
            raise ValueError('already reconciled/completed prefixes require another recovery protocol')
        if db.execute('SELECT count(*) FROM (SELECT source_row FROM source_variants GROUP BY source_row HAVING count(*)!=1)').fetchone()[0]:
            raise ValueError('duplicate raw variant source row')
        variants=db.execute('SELECT count(*) FROM source_variants').fetchone()[0]
        failures=db.execute('SELECT count(*) FROM source_failures').fetchone()[0]
        if failures:raise ValueError('this raw-hash qualification requires a variant-complete prefix')
        if variants+failures!=n:raise ValueError('durable variant/failure count mismatch')
        if db.execute('''SELECT count(*) FROM source_reference_contracts r
            LEFT JOIN source_variants v ON v.source_row=r.source_row
            LEFT JOIN source_failures f ON f.source_row=r.source_row
            WHERE (v.id IS NULL AND f.source_row IS NULL) OR (v.id IS NOT NULL AND f.source_row IS NOT NULL)''').fetchone()[0]:
            raise ValueError('raw prefix has missing or doubly classified rows')
        if db.execute('''SELECT count(*) FROM source_variants v JOIN source_reference_contracts r USING(source_row)
            WHERE r.reservable IS NOT 1 OR r.group_id IS NULL OR r.expected_sha IS NULL
                OR v.group_id IS NOT r.group_id OR v.expected_sha IS NOT r.expected_sha''').fetchone()[0]:
            raise ValueError('raw reference/variant binding mismatch')
        stats=Counter(source_rows=n,adapter_review=failures,exact_dialogue_duplicate=0,
            decision_candidate=0,decision_review=0,decision_drop=0)
        for decision,count in db.execute('SELECT decision,count(*) FROM source_variants GROUP BY decision'):
            if decision not in ('candidate','review','drop'):raise ValueError('invalid durable decision')
            stats['decision_'+decision]=count
        non_drop=variants-stats['decision_drop'];retained=db.execute('SELECT count(*) FROM records').fetchone()[0]
        if retained>non_drop:raise ValueError('retained record count exceeds source variants')
        stats['exact_dialogue_duplicate']=non_drop-retained
        for source_row,identifier in db.execute('SELECT source_row,id FROM source_variants'):
            if identifier!=stable_hash([constants['REPO'],constants['REVISION'],constants['FILE'],source_row]):
                raise ValueError('variant ID not bound to the original source row')
        q=json.loads(reader_qualification.read_text())
        if (q['status']!='PASS_FIXED_REAL_FULL_SCIENCE_READER_AND_ALL_DURABLE_RAW_HASHES'
                or q['rows']!=constants['EXPECTED_ROWS'] or q['committed_prefix_rows_compared']!=n
                or q['raw_asset_sha256']!=constants['ASSET_SHA']):raise ValueError('actual complete reader/raw-hash qualification missing')
        for name,h in q['source_pins'].items():
            if sha(name)!=h:raise ValueError('qualified reader source/input changed')
        out.mkdir(parents=True);target=out/'decisions.prefix.jsonl';reasons=Counter();seen=set();previous=-1
        with decisions.open('rb') as source,target.open('xb') as dest:
            while raw:=source.readline((8<<20)+1):
                if len(raw)>8<<20:raise ValueError('decision event exceeds8MiB')
                event=json.loads(raw);row=event['source_row']
                if type(row) is not int or row<=previous or event['source_file']!=constants['FILE']:
                    raise ValueError('decision prefix order/source mismatch')
                previous=row
                if row>=n:continue  # telemetry can include uncommitted trailing events
                if row in seen:raise ValueError('duplicate decision audit event')
                seen.add(row)
                if 'reasons' in event:
                    identifier=stable_hash([constants['REPO'],constants['REVISION'],constants['FILE'],row])
                    expected=db.execute('SELECT decision FROM source_variants WHERE id=?',(identifier,)).fetchone()
                    if expected!=(event['decision'],) or not isinstance(event['reasons'],list) or not all(isinstance(x,str) for x in event['reasons']):
                        raise ValueError('decision audit differs from durable SQLite')
                    reasons.update(event['reasons'])
                else:
                    if event['decision']!='review' or db.execute('SELECT 1 FROM source_failures WHERE source_row=?',(row,)).fetchone() is None:
                        raise ValueError('failure audit differs from durable SQLite')
                    reasons['adapter_requires_external_review']+=1
                dest.write(raw)
            dest.flush();os.fsync(dest.fileno())
    finally:db.close()
    if stamp(index)!=before:raise ValueError('original SQLite changed during prefix audit')
    fingerprint=sha(index)
    if stamp(index)!=before:raise ValueError('original SQLite changed while hashing')
    inputs={str(p.resolve()):sha(p) for p in (failed_status,owner_status,decisions,old_source,current_source,reader_qualification,Path(__file__))}
    for name,h in status['source_pins'].items():
        if Path(name).resolve()!=current_source.resolve():inputs[name]=h
    inputs.update({str(Path(p).resolve()):h for p,h in q['source_pins'].items()})
    memory_config=Path(owner['command'][owner['command'].index('--memory-config')+1]).resolve()
    schema_pins=[h for p,h in status['source_pins'].items() if p.endswith('/sft/schemas/posttrain.schema.json')]
    if len(schema_pins)!=1 or str(memory_config) not in status['source_pins']:
        raise ValueError('original schema/memory contract missing')
    contract={'tokenizer_sha256':status['tokenizer_sha256'],'source_lock_sha256':status['source_lock_sha256'],
        'review_ledger_sha256':status['content_review_ledger']['sha256'],
        'memory_config_sha256':status['source_pins'][str(memory_config)],'schema_sha256':schema_pins[0],
        'expected_rows':constants['EXPECTED_ROWS'],'raw_asset_sha256':constants['ASSET_SHA'],
        'quality_policy':status['quality_policy']}
    result={'status':'QUALIFIED_FAILED_SCIENCE_DURABLE_PREFIX_NOT_TRAINING_RELEASE',
        'input_pins':inputs,'old_index':str(index.resolve()),'old_index_sha256':fingerprint,'old_index_stat':before,
        'worker_source':str(current_source.resolve()),'worker_source_sha256':sha(current_source),
        'core_policy_signature':signature,'durable_rows':n,'observed_failed_rows_not_cursor':status['counts']['source_rows'],
        'resume_contract':contract,
        'uncommitted_observed_rows_to_replay':status['counts']['source_rows']-n,
        'stats':dict(stats),'reasons':dict(reasons),'prefix_decisions':str(target.resolve()),
        'prefix_decisions_sha256':sha(target),'prefix_decision_events':len(seen),
        'scope':'Contiguous committed SQLite prefix, actual all-prefix raw hashes, unchanged adapter/constants/per-record AST and original source/tokenizer pins. Failed originals retained. Whole final schema/reference reconciliation still required; no dataset or GPU release.'}
    path=out/'resume_receipt.json';temporary=out/'resume_receipt.tmp'
    with temporary.open('x') as handle:
        handle.write(json.dumps(result,sort_keys=True,indent=2)+'\n');handle.flush();os.fsync(handle.fileno())
    os.replace(temporary,path)
    fd=os.open(out,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return result


def clone_receipt(receipt_path,scratch,worker_source,*,protected_inodes,active_contract):
    receipt_path,scratch,worker_source=map(Path,(receipt_path,scratch,worker_source))
    result=json.loads(receipt_path.read_text())
    if (result['status']!='QUALIFIED_FAILED_SCIENCE_DURABLE_PREFIX_NOT_TRAINING_RELEASE'
            or str(worker_source.resolve())!=result['worker_source'] or sha(worker_source)!=result['worker_source_sha256']):
        raise ValueError('resume receipt/worker source mismatch')
    if active_contract!=result['resume_contract']:raise ValueError('active tokenizer/source/review/memory/schema resume contract mismatch')
    if any(sha(p)!=h for p,h in result['input_pins'].items()):raise ValueError('resume source/input changed')
    original=Path(result['old_index']);closed_index(original);no_open_readers(original)
    if tuple(stamp(original)[:2]) in protected_inodes:raise ValueError('resume source aliases protected production input')
    if stamp(original)!=result['old_index_stat'] or sha(original)!=result['old_index_sha256']:
        raise ValueError('original failed SQLite changed')
    source_decisions=Path(result['prefix_decisions'])
    if sha(source_decisions)!=result['prefix_decisions_sha256']:raise ValueError('qualified decision prefix changed')
    target=scratch/'candidate_index.sqlite';audit=scratch/'decisions.jsonl'
    if target.exists() or audit.exists():raise ValueError('new scratch clone required')
    shutil.copyfile(original,target);shutil.copyfile(source_decisions,audit)
    if sha(target)!=result['old_index_sha256'] or stamp(original)!=result['old_index_stat']:
        raise ValueError('SQLite resume clone differs or original changed')
    # Both files are terminal/private or brand new, with only this controlled
    # clone operation using them. Release copy/hash cache before allocating a
    # new reader; never advise any production/pretrain input.
    for p in (original,target):
        no_open_readers(p)
        if tuple(stamp(p)[:2]) in protected_inodes:raise ValueError('cache advice would touch protected production input')
        fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
        try:os.fsync(fd);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
        finally:os.close(fd)
    db=sqlite3.connect(target)
    db.executescript('PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA cache_size=-32768; PRAGMA temp_store=FILE; PRAGMA wal_autocheckpoint=1000;')
    return db,Counter(result['stats']),Counter(result['reasons']),result

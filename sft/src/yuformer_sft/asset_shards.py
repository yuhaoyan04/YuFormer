"""Whole-asset shard contracts; structural evidence only, never release authority.

Merge independently re-reads the frozen lock/receipts and actual raw assets,
checks the actual completed-assets DB and exhausts each real Parquet stream.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sqlite3
from urllib.parse import quote
from .global_corpus import SOURCE_FAMILY_FENCE_SCHEMA

SHARD_STATUS = 'STRUCTURAL_ASSET_SHARD_PREPARED_NOT_FULL_SOURCE_NOT_TRAINING_RELEASE'
SCHEMA = 'yuformer-whole-asset-shard-v1'


class AssetShardError(RuntimeError):
    pass


def need(value, code):
    if not value: raise AssetShardError(code)


def integer(value, minimum=0):
    need(type(value) is int and value >= minimum,'E_ASSET_SHARD_INTEGER')
    return value


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(value): return hashlib.sha256(value).hexdigest()


def hex64(value):
    need(type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value),
         'E_ASSET_SHARD_SHA256')
    return value


def relative(value):
    need(type(value) is str and 0<len(value.encode())<=4096 and not Path(value).is_absolute()
         and '..' not in Path(value).parts and str(Path(value))==value and value!='.',
         'E_ASSET_SHARD_RELATIVE_PATH')
    return value


def exact_member(path):
    path=Path(path)
    need(path.is_absolute() and os.path.normpath(str(path))==str(path),'E_ASSET_SHARD_EXACT_PATH')
    for member in (path,*path.parents):
        need(not stat.S_ISLNK(os.lstat(member).st_mode),'E_ASSET_SHARD_SYMLINK')
    info=path.lstat()
    need(stat.S_ISREG(info.st_mode) and info.st_nlink==1,'E_ASSET_SHARD_REGULAR_MEMBER')
    return info


def read_json(path, maximum=2<<20):
    def unique(pairs):
        result={}
        for key,value in pairs:
            need(key not in result,'E_ASSET_SHARD_DUPLICATE_JSON')
            result[key]=value
        return result
    before=exact_member(path)
    with Path(path).open('rb') as handle: raw=handle.read(maximum+1)
    after=exact_member(path)
    need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)
         ==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),
         'E_ASSET_SHARD_JSON_CHANGED')
    need(len(raw)<=maximum,'E_ASSET_SHARD_JSON_SIZE')
    value=json.loads(raw,object_pairs_hook=unique,
        parse_constant=lambda _value: (_ for _ in ()).throw(AssetShardError('E_ASSET_SHARD_NONFINITE_JSON')))
    return raw,value


def data_roster(raw,source_id):
    need(type(source_id) is str and re.fullmatch('[a-z][a-z0-9_]*',source_id) and type(raw) is dict and type(raw.get('assets')) is list,
         'E_ASSET_SHARD_LOCK_SCHEMA')
    need(all(type(asset) is dict for asset in raw['assets']),'E_ASSET_SHARD_LOCK_ASSET_TYPE')
    assets=[dict(asset) for asset in raw['assets'] if asset.get('source_id')==source_id and asset.get('kind')=='data']
    need(bool(assets),'E_ASSET_SHARD_NO_DATA')
    seen=set()
    for asset in assets:
        name=relative(asset.get('file'))
        need(name.endswith('.parquet') and name not in seen,'E_ASSET_SHARD_UNIQUE_PARQUET_FILES')
        seen.add(name)
        for key in ('repo','revision','license','use'):
            need(type(asset.get(key)) is str and 0<len(asset[key].encode())<=8192,
                 'E_ASSET_SHARD_ASSET_METADATA')
        relative(asset['revision']);integer(asset.get('bytes'),1)
        if asset.get('sha256'): hex64(asset['sha256'])
    return assets


def select_assets(raw,source_id,names):
    """Return original-lock order, never CLI order; no row-prefix selector."""
    need(type(names) is list and names and source_id,'E_ASSET_SHARD_EXPLICIT_SOURCE_AND_FILES')
    need(all(type(name) is str for name in names),'E_ASSET_SHARD_SELECTION_TYPE')
    need(len(names)==len(set(names)),'E_ASSET_SHARD_DUPLICATE_SELECTION')
    for name in names: relative(name)
    full=data_roster(raw,source_id)
    known={asset['file'] for asset in full}
    need(set(names)<=known,'E_ASSET_SHARD_UNKNOWN_OR_NONDATA_SELECTION')
    return full,[asset for asset in full if asset['file'] in set(names)]


DATABASE_SEAL_SCHEMA='yuformer-prepared-candidate-database-seal-v1'
DATABASE_SIDECAR_POLICY='ABSENT_WAL_SHM_JOURNAL'


class DatabaseReadBudget:
    """Output-DB hashing only, separate from source/tokenizer/control budgets."""
    def __init__(self,cap):
        self.cap=integer(cap,1)
        self.requested=self.returned=0
        self.poisoned=False

    def reserve(self,count):
        integer(count)
        if self.poisoned or self.requested+count>self.cap:
            self.poisoned=True
            raise AssetShardError('E_ASSET_DATABASE_SEAL_READ_CAP_BEFORE_ACCESS')
        self.requested+=count

    def snapshot(self):
        return dict(cap=self.cap,requested=self.requested,returned=self.returned,
                    poisoned=self.poisoned,scope='OUTPUT_DATABASE_HASH_READS_ONLY',
                    sqlite_native_reads_observed_bytes=None)


def database_identity(info):
    return [info.st_dev,info.st_ino,info.st_mode,info.st_size,
            info.st_mtime_ns,info.st_ctime_ns,info.st_nlink]


def _no_database_sidecars(path):
    for suffix in ('-wal','-shm','-journal'):
        try:os.lstat(str(path)+suffix)
        except FileNotFoundError:continue
        raise AssetShardError('E_ASSET_DATABASE_SEAL_SIDECAR_PRESENT')


def _hash_closed_database(path,budget,expected_identity=None):
    path=Path(path)
    need(path.name=='candidate_index.sqlite','E_ASSET_DATABASE_SEAL_EXACT_BASENAME')
    before=exact_member(path);ident=database_identity(before)
    need(0<before.st_size<=4<<30,'E_ASSET_DATABASE_SEAL_EXISTING_FILE_CAP')
    if expected_identity is not None:
        need(ident==expected_identity,'E_ASSET_DATABASE_SEAL_IDENTITY')
    _no_database_sidecars(path)
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    primary=None
    try:
        need(database_identity(os.fstat(fd))==ident,'E_ASSET_DATABASE_SEAL_OPEN_IDENTITY')
        h=hashlib.sha256();remaining=before.st_size
        while remaining:
            count=min(1<<20,remaining);budget.reserve(count)
            block=os.read(fd,count);budget.returned+=len(block)
            need(len(block)==count,'E_ASSET_DATABASE_SEAL_SHORT_READ')
            h.update(block);remaining-=len(block)
        need(database_identity(os.fstat(fd))==ident,'E_ASSET_DATABASE_SEAL_FD_CHANGED')
    except BaseException as error:
        primary=error;budget.poisoned=True
        error.database_read_ledger=budget.snapshot()
        raise
    finally:
        try:os.close(fd)
        except BaseException as cleanup:
            budget.poisoned=True
            if primary is None:raise
            primary.add_note('database seal FD close failed: '+type(cleanup).__name__)
    try:
        need(database_identity(exact_member(path))==ident,'E_ASSET_DATABASE_SEAL_NAMED_CHANGED')
        _no_database_sidecars(path)
    except BaseException as error:
        budget.poisoned=True;error.database_read_ledger=budget.snapshot();raise
    return dict(path=str(path),bytes=before.st_size,sha256=h.hexdigest(),identity=ident)


def seal_candidate_database(path,*,read_cap):
    budget=DatabaseReadBudget(read_cap)
    result=_hash_closed_database(path,budget)
    return dict(schema=DATABASE_SEAL_SCHEMA,**result,sidecar_policy=DATABASE_SIDECAR_POLICY,
                read_ledger=budget.snapshot())


def verify_candidate_database(path,seal,budget):
    need(type(seal) is dict and set(seal)=={'schema','path','bytes','sha256','identity',
         'sidecar_policy','read_ledger'} and seal['schema']==DATABASE_SEAL_SCHEMA
         and seal['path']==str(path) and seal['sidecar_policy']==DATABASE_SIDECAR_POLICY,
         'E_ASSET_DATABASE_SEAL_REQUIRED')
    hex64(seal['sha256']);integer(seal['bytes'],1)
    ident=seal['identity'];ledger=seal['read_ledger']
    need(type(ident) is list and len(ident)==7 and all(type(x) is int for x in ident)
         and ident[3]==seal['bytes'] and type(ledger) is dict
         and type(ledger.get('requested')) is int and type(ledger.get('returned')) is int
         and ledger['requested']==ledger['returned']==seal['bytes']
         and ledger.get('poisoned') is False,'E_ASSET_DATABASE_SEAL_FIELDS')
    try:
        actual=_hash_closed_database(path,budget,expected_identity=ident)
        need(actual['bytes']==seal['bytes'] and actual['sha256']==seal['sha256'],
             'E_ASSET_DATABASE_SEAL_SHA256')
        return actual
    except BaseException as error:
        budget.poisoned=True;error.database_read_ledger=budget.snapshot();raise


def parquet_footer_rows(path):
    import pyarrow.parquet as pq
    parquet=pq.ParquetFile(path)
    try: return integer(parquet.metadata.num_rows,1)
    finally: parquet.close(force=True)


def exhausted_parquet_rows(path):
    import pyarrow.parquet as pq
    parquet=pq.ParquetFile(path)
    try:
        footer=integer(parquet.metadata.num_rows,1);rows=0
        for batch in parquet.iter_batches(batch_size=16,use_threads=False): rows+=batch.num_rows
        need(rows==footer,'E_ASSET_SHARD_ACTUAL_EXHAUSTION_FOOTER')
        return rows
    finally: parquet.close(force=True)


def shard_observation(source_id,full,selected,verified):
    by_file={row['file']:row for row in verified}
    need(len(by_file)==len(selected) and set(by_file)=={asset['file'] for asset in selected},
         'E_ASSET_SHARD_OBSERVED_ROSTER')
    rows=[]
    for asset in selected:
        observed=by_file[asset['file']]
        need(observed.get('stream_exhausted') is True and type(observed.get('rows')) is int
             and observed['rows']==observed.get('footer_rows') and observed['rows']>0,
             'E_ASSET_SHARD_UNEXHAUSTED_ASSET')
        rows.append(dict(file=asset['file'],repo=asset['repo'],revision=asset['revision'],
            bytes=asset['bytes'],sha256=hex64(observed['sha256']),rows=observed['rows'],
            footer_rows=observed['footer_rows'],stream_exhausted=True))
    return dict(schema=SCHEMA,scope='SHARD_NOT_FULL_SOURCE',source_id=source_id,
        full_source_roster_sha256=digest(canonical(full)),full_asset_count=len(full),
        selected_asset_files=[asset['file'] for asset in selected],assets=rows)


def _completed(directory,maximum):
    path=directory/'candidate_index.sqlite';before=exact_member(path)
    connection=sqlite3.connect('file:'+quote(str(path),safe='/')+'?mode=ro&immutable=1',uri=True,timeout=0.0)
    try: rows=connection.execute('SELECT path,sha,rows FROM completed_assets ORDER BY path LIMIT ?',
                                 (maximum+1,)).fetchall()
    finally: connection.close()
    after=exact_member(path)
    need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)
         ==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),
         'E_ASSET_SHARD_COMPLETED_DB_CHANGED')
    need(len(rows)==maximum,'E_ASSET_SHARD_COMPLETED_DB_COUNT')
    actual={}
    for path,sha,count in rows:
        need(type(path) is str and len(path.encode())<=16384 and path not in actual,
             'E_ASSET_SHARD_COMPLETED_PATH')
        hex64(sha);integer(count,1);actual[path]=(sha,count)
    return actual


@dataclass(frozen=True)
class VerifiedShardSource:
    entry: dict
    parts: tuple
    full: tuple
    independent: dict
    status_hashes: tuple
    database_budgets: tuple


def resolve_sharded_source(entry,root,tokenizer_sha,*,validate_status,upstream_ref,
                            sha_file,footer_reader=parquet_footer_rows,row_counter=exhausted_parquet_rows):
    """Actual independent source audit BEFORE unchanged global ingest/emit.

    Root config independently pins full source lock + actual receipt/raw SHA +
    footer roster. Self-claimed shard status is insufficient and never unioned
    as a substitute for the independent lock roster or real asset re-reads.
    """
    need(type(entry) is dict and set(entry)=={'id','source_id','lineage_stage','asset_shards'},
         'E_ASSET_SHARD_MERGE_ENTRY')
    spec=entry['asset_shards']
    need(type(spec) is dict and set(spec)=={'acquisition','source_lock_sha256','roster','parts'},
         'E_ASSET_SHARD_MERGE_SCOPE')
    stage=entry['lineage_stage']
    need(stage in ('source_prepare','infinity_source_prepare'),'E_ASSET_SHARD_LINEAGE_STAGE')
    acquisition=Path(root)/relative(spec['acquisition'])
    lock_raw,lock=read_json(acquisition/'source_assets.lock.json',1<<20)
    need(digest(lock_raw)==hex64(spec['source_lock_sha256']),'E_ASSET_SHARD_FROZEN_LOCK_SHA')
    full=data_roster(lock,entry['source_id']);full_map={asset['file']:asset for asset in full}
    roster=spec['roster'];need(type(roster) is list and len(roster)==len(full),'E_ASSET_SHARD_FROZEN_ROSTER_SIZE')
    independent={}
    for row in roster:
        need(type(row) is dict and set(row)=={'file','sha256','receipt_sha256','footer_rows'},
             'E_ASSET_SHARD_FROZEN_ROSTER_ROW')
        name=relative(row['file']);need(name in full_map and name not in independent,
                                      'E_ASSET_SHARD_FROZEN_ROSTER_MEMBERS')
        hex64(row['sha256']);hex64(row['receipt_sha256']);integer(row['footer_rows'],1)
        independent[name]=row
    need(set(independent)==set(full_map),'E_ASSET_SHARD_FROZEN_ROSTER_COVERAGE')
    parts=spec['parts'];need(type(parts) is list and parts,'E_ASSET_SHARD_NO_PARTS')
    result=[];refs=[];status_hashes=[];database_budgets=[];covered=set();part_ids=set();directories=set()
    for part in parts:
        need(type(part) is dict and set(part)=={'id','directory','database_read_cap'},'E_ASSET_SHARD_PART_FIELDS')
        need(type(part['id']) is str and part['id'] and part['id'] not in part_ids,
             'E_ASSET_SHARD_DUPLICATE_PART_ID')
        part_ids.add(part['id']);relative_dir=relative(part['directory'])
        need(relative_dir not in directories,'E_ASSET_SHARD_DUPLICATE_PART_DIRECTORY');directories.add(relative_dir)
        directory=Path(root)/relative_dir
        status_raw,status=read_json(directory/'preparation_status.json')
        need(status.get('status')==SHARD_STATUS and status.get('source_selection')==entry['source_id']
             and status.get('tokenizer_sha256')==tokenizer_sha
             and status.get('source_lock_sha256')==spec['source_lock_sha256'],
             'E_ASSET_SHARD_STATUS_IDENTITY')
        validate_status(status,stage)  # genuine current source-lineage consumer
        need(status.get('family_fence_schema')==SOURCE_FAMILY_FENCE_SCHEMA,
             'E_ASSET_SHARD_FAMILY_FENCE_GENERATION_REQUIRED')
        info=status.get('asset_shard')
        need(type(info) is dict and set(info)=={'schema','scope','source_id','full_source_roster_sha256',
             'full_asset_count','selected_asset_files','assets'} and info['schema']==SCHEMA
             and info['scope']=='SHARD_NOT_FULL_SOURCE' and info['source_id']==entry['source_id']
             and type(info['full_asset_count']) is int and info['full_asset_count']==len(full) and info['full_source_roster_sha256']==digest(canonical(full)),
             'E_ASSET_SHARD_FULL_SOURCE_BINDING')
        names=info['selected_asset_files']
        need(type(names) is list and names and len(names)==len(set(names))
             and set(names)<=set(full_map),'E_ASSET_SHARD_SELECTED_MEMBERS')
        need(not covered.intersection(names),'E_ASSET_SHARD_DUPLICATE_ASSET_COVERAGE')
        need(names==[asset['file'] for asset in full if asset['file'] in set(names)],
             'E_ASSET_SHARD_ORIGINAL_LOCK_ORDER')
        need(type(info['assets']) is list and [row.get('file') for row in info['assets']]==names,
             'E_ASSET_SHARD_ASSET_EVIDENCE_ROSTER')
        seal=status.get('candidate_database')
        need(type(seal) is dict and any(row.get('name')=='candidate_database_sha256'
             and row.get('sha256')==seal.get('sha256') for row in status['lineage']['input_bindings']),
             'E_ASSET_DATABASE_SEAL_LINEAGE_BINDING')
        db_budget=DatabaseReadBudget(part['database_read_cap'])
        verify_candidate_database(directory/'candidate_index.sqlite',seal,db_budget)
        database_budgets.append(db_budget)
        completed=_completed(directory,len(names));observed_total=0
        for evidence in info['assets']:
            name=evidence['file'];asset=full_map[name];frozen=independent[name]
            path=acquisition/'raw'/entry['source_id']/asset['revision']/name
            receipt_raw,receipt=read_json(path.with_name(path.name+'.receipt.json'),1<<20)
            need(digest(receipt_raw)==frozen['receipt_sha256'] and receipt.get('status')=='VERIFIED_DOWNLOAD'
                 and receipt.get('revision')==asset['revision'] and receipt.get('actual_sha256')==frozen['sha256'],
                 'E_ASSET_SHARD_FROZEN_RECEIPT')
            before=exact_member(path);need(before.st_size==asset['bytes'],'E_ASSET_SHARD_ACTUAL_BYTES')
            actual_sha=sha_file(path)
            need(actual_sha==frozen['sha256'] and (not asset.get('sha256') or actual_sha==asset['sha256']),
                 'E_ASSET_SHARD_ACTUAL_RAW_SHA')
            footer=footer_reader(path);actual_rows=row_counter(path)  # actual whole-stream exhaustion again
            after=exact_member(path)
            need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)
                 ==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),
                 'E_ASSET_SHARD_RAW_CHANGED_DURING_AUDIT')
            need(type(footer) is int and type(actual_rows) is int
                 and footer==actual_rows==frozen['footer_rows'],'E_ASSET_SHARD_INDEPENDENT_ROWS')
            need(type(evidence.get('rows')) is int and type(evidence.get('footer_rows')) is int
                 and evidence.get('stream_exhausted') is True,'E_ASSET_SHARD_EVIDENCE_COUNTER_TYPES')
            expected=dict(file=name,repo=asset['repo'],revision=asset['revision'],bytes=asset['bytes'],
                sha256=actual_sha,rows=actual_rows,footer_rows=footer,stream_exhausted=True)
            need(evidence==expected,'E_ASSET_SHARD_RECOMPUTED_EVIDENCE')
            need(completed.pop(str(path),None)==(actual_sha,actual_rows),'E_ASSET_SHARD_ACTUAL_COMPLETED_ASSET')
            observed_total+=actual_rows
        need(not completed and type(status.get('counts',{}).get('source_rows')) is int
             and status['counts']['source_rows']==observed_total
             and type(status.get('sources',{}).get(entry['source_id'])) is int
             and status['sources']=={entry['source_id']:observed_total},'E_ASSET_SHARD_ACTUAL_TOTAL')
        covered.update(names)
        physical=dict(id=entry['id']+'::'+part['id'],directory=relative_dir,lineage_stage=stage,
                      logical_source_id=entry['source_id'])
        result.append((physical,directory,status))
        status_hashes.append(digest(status_raw))
        refs.append(upstream_ref(stage,physical['id'],str(Path(relative_dir)/'preparation_status.json'),status_raw,status))
    need(covered==set(full_map),'E_ASSET_SHARD_MISSING_ASSET_COVERAGE')
    return VerifiedShardSource(dict(entry),tuple(result),tuple(full),independent,tuple(status_hashes),tuple(database_budgets)),refs


@contextmanager
def source_wide_rows(source,output_root,*,sha_file):
    """Reconstruct original producer-local first-raw-row dedup WITHOUT payload copies.

    Only dialogue/sample/rank/group keys live in the temporary disk index. The
    actual record stays in its original shard DB. Entire groups (including drop
    rows) are unioned before winner records receive the same source-wide flags
    that the original one-source DB JOIN supplied. Winners emit by sample_id.
    """
    need(type(source) is VerifiedShardSource,'E_ASSET_SHARD_VERIFIED_SOURCE_REQUIRED')
    index_path=Path(output_root)/('asset-shard-selection-'+digest(source.entry['id'].encode())[:24]+'.sqlite')
    fd=os.open(index_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600);os.close(fd)
    index=None;connections=[];before_rows=[];metadata=[];primary=None;streams=[]
    full_map={asset['file']:(position,asset) for position,asset in enumerate(source.full)}
    try:
        index=sqlite3.connect(index_path)
        index.executescript('''PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL; PRAGMA cache_size=-16384;
            CREATE TABLE groups(id TEXT PRIMARY KEY,holdout INTEGER NOT NULL,rl INTEGER NOT NULL);
            CREATE TABLE family_fences(id TEXT PRIMARY KEY,split INTEGER NOT NULL,rl INTEGER NOT NULL);
            CREATE TABLE selected(dialogue TEXT PRIMARY KEY,id TEXT UNIQUE,part INTEGER NOT NULL,
              asset_order INTEGER NOT NULL,source_row INTEGER NOT NULL,group_id TEXT NOT NULL);
        ''')
        for number,(entry,directory,status) in enumerate(source.parts):
            need(sha_file(directory/'preparation_status.json')==source.status_hashes[number],
                 'E_ASSET_SHARD_STATUS_CHANGED_BEFORE_STREAM')
            path=directory/'candidate_index.sqlite'
            # Recheck generation-time seal immediately before ANY groups/records
            # scan. Same per-part budget carries the earlier completion audit.
            actual_seal=verify_candidate_database(path,status['candidate_database'],source.database_budgets[number])
            before=exact_member(path)
            database_sha=actual_seal['sha256']
            connection=sqlite3.connect('file:'+quote(str(path),safe='/')+'?mode=ro&immutable=1',uri=True,timeout=0.0)
            connections.append(connection);before_rows.append((path,before))
            for group,holdout,rl in connection.execute('SELECT id,holdout,rl FROM groups'):
                hex64(group)
                need(type(holdout) is int and holdout in (0,1) and type(rl) is int and rl in (0,1),
                     'E_ASSET_SHARD_GROUP_FLAG_TYPE')
                index.execute('INSERT INTO groups VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET holdout=max(holdout,excluded.holdout),rl=max(rl,excluded.rl)',
                              (group,holdout,rl))
            for family, split, family_rl in connection.execute('SELECT id,split,rl FROM family_fences'):
                hex64(family)
                need(type(split) is int and split in (0,1,2) and type(family_rl) is int and family_rl in (0,1),
                     'E_ASSET_SHARD_FAMILY_FLAG_TYPE')
                index.execute('INSERT INTO family_fences VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET split=max(split,excluded.split),rl=max(rl,excluded.rl)',
                              (family,split,family_rl))
            allowed=set(status['asset_shard']['selected_asset_files'])
            for sample,dialogue,group,serialized in connection.execute('SELECT id,dialogue,group_id,record FROM records ORDER BY id'):
                need(type(serialized) is str,'E_ASSET_SHARD_RECORD_TYPE')
                record=json.loads(serialized);meta=record['metadata'];name=meta['source_file']
                need(name in allowed,'E_ASSET_SHARD_RECORD_ASSET_MEMBERSHIP')
                rank,asset=full_map[name];row=integer(meta['source_row'])
                need(row<source.independent[name]['footer_rows'] and record['sample_id']==sample
                     and sample==digest(canonical([asset['repo'],asset['revision'],name,row]))
                     and record['source']==asset['repo'] and record['source_revision']==asset['revision']
                     and record['license']==asset['license'] and meta['source_id']==source.entry['source_id']
                     and meta['source_asset_sha256']==source.independent[name]['sha256']
                     and group==meta['prompt_group_id'] and dialogue==digest(canonical(record['messages'])),
                     'E_ASSET_SHARD_RECORD_RAW_ORIGIN')
                prior=index.execute('SELECT id,part,asset_order,source_row FROM selected WHERE dialogue=?',(dialogue,)).fetchone()
                need(index.execute('SELECT 1 FROM groups WHERE id=?',(group,)).fetchone() is not None,
                     'E_ASSET_SHARD_RECORD_GROUP_MISSING')
                conflict=index.execute('SELECT dialogue,part FROM selected WHERE id=?',(sample,)).fetchone()
                if conflict is not None:
                    previous=connections[conflict[1]].execute('SELECT record FROM records WHERE id=?',(sample,)).fetchone()
                    need(conflict[0]==dialogue and previous is not None and previous[0]==serialized,
                         'E_SOURCE_SAMPLE_ID_CONTENT_CONFLICT')
                if prior is not None:
                    old=connections[prior[1]].execute('SELECT record FROM records WHERE id=?',(prior[0],)).fetchone()
                    need(old is not None and json.loads(old[0])['messages']==record['messages'],
                         'E_SOURCE_DIALOGUE_HASH_COLLISION')
                    if (rank,row)>=(prior[2],prior[3]):continue
                index.execute('INSERT OR REPLACE INTO selected VALUES(?,?,?,?,?,?)',
                              (dialogue,sample,number,rank,row,group))
            index.commit()
            metadata.append(dict(id=entry['id'],status_sha256=source.status_hashes[number],
                source_lock_sha256=status['source_lock_sha256'],candidate_database_sha256=database_sha,
                rows=status['counts']['source_rows'],scope='WHOLE_ASSET_SHARD_NOT_FULL_SOURCE',
                database_generation_seal=status['candidate_database'],
                output_database_read_ledger=source.database_budgets[number].snapshot()))
        consumed={'groups':0,'families':0,'records':0}
        expected_groups=index.execute('SELECT count(*) FROM groups').fetchone()[0]
        expected_families=index.execute('SELECT count(*) FROM family_fences').fetchone()[0]
        expected_selected=index.execute('SELECT count(*) FROM selected').fetchone()[0]
        def groups():
            for row in index.execute('SELECT id,holdout,rl FROM groups ORDER BY id'):
                consumed['groups']+=1
                yield row
        def families():
            for row in index.execute('SELECT id,split,rl FROM family_fences ORDER BY id'):
                consumed['families']+=1
                yield row
        def records():
            query='SELECT s.id,s.part,g.holdout,g.rl FROM selected s JOIN groups g ON s.group_id=g.id ORDER BY s.id'
            for sample,number,holdout,rl in index.execute(query):
                row=connections[number].execute('SELECT record FROM records WHERE id=?',(sample,)).fetchone()
                need(row is not None,'E_ASSET_SHARD_SELECTED_ROW_DISAPPEARED')
                consumed['records']+=1
                yield row[0],holdout,rl,source.parts[number][1]
        streams=[groups(),families(),records()]
        yield streams[0],streams[1],streams[2],metadata
        need(consumed['groups']==expected_groups,'E_ASSET_SHARD_GROUP_STREAM_NOT_EXHAUSTED')
        need(consumed['families']==expected_families,'E_ASSET_SHARD_FAMILY_STREAM_NOT_EXHAUSTED')
        need(consumed['records']==expected_selected,'E_ASSET_SHARD_SELECTED_STREAM_NOT_EXHAUSTED')
        for path,before in before_rows:
            after=exact_member(path)
            need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)
                 ==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),
                 'E_ASSET_SHARD_DB_CHANGED_DURING_SELECTION')
    except BaseException as error:
        primary=error;raise
    finally:
        errors=[]
        for stream in reversed(streams):
            try:stream.close()
            except BaseException as error:errors.append(error)
        for connection in reversed(connections):
            try:connection.close()
            except BaseException as error:errors.append(error)
        if index is not None:
            try:index.close()
            except BaseException as error:errors.append(error)
        # This exclusive newly-created index is private ephemeral keys only;
        # no source/shard/candidate artifact is deleted or rewritten.
        for member in (index_path.with_name(index_path.name+'-journal'),index_path):
            try:member.unlink()
            except FileNotFoundError:pass
            except BaseException as error:errors.append(error)
        if errors:
            if primary is None:raise errors[0]
            for error in errors:primary.add_note('asset selection cleanup failed: '+type(error).__name__)

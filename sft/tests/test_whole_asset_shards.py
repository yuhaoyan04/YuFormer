"""Whole-asset preparation and merge contracts using synthetic assets only.

These tests exercise the repository's real producers, CLI entry points, source
lineage, global algorithms and bounded source I/O adapter. Observational spies
call the wrapped implementation; they do not replace its result or algorithm.
"""
from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import tokenizers
from tokenizers import Tokenizer as RustTokenizer, models, pre_tokenizers
# Work with direct unittest/pytest collection without relying on an external
# PYTHONPATH that happens to expose the scripts directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
for directory in (PROJECT_ROOT / 'sft' / 'src', PROJECT_ROOT / 'sft' / 'scripts'):
    value = str(directory)
    if value not in sys.path:
        sys.path.insert(0, value)

import prepare_posttrain_corpus as prepare
import merge_posttrain_corpus as merge
from yuformer_sft import asset_shards, packing, global_corpus
from yuformer_sft import source_prepare_io as bounded


class TestWholeAssetShards(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve();self.acq=self.root/'acquisition'
        self.raw=self.acq/'raw';self.revision='f'*40
        (self.raw/'opencoder'/self.revision).mkdir(parents=True)
        vocab={token:i for i,token in enumerate(packing.REQUIRED_SPECIAL_TOKENS)}
        vocab['[UNK]']=len(vocab)
        rust=RustTokenizer(models.WordLevel(vocab=vocab,unk_token='[UNK]'))
        rust.pre_tokenizer=pre_tokenizers.Whitespace();rust.add_special_tokens(list(packing.REQUIRED_SPECIAL_TOKENS))
        self.tokenizer=self.root/'tokenizer.json';rust.save(str(self.tokenizer))
        self.make_assets(edge=False)

    def make_assets(self,edge):
        self.paths=[];self.assets=[];self.receipts=[]
        rows=[]
        for i in range(4):
            rows.append([dict(instruction=f'Write Python function fixture_{i}_{j} that returns integer {j}.',
                              output=f'def fixture_{i}_{j}():\n    return {j}\n') for j in range(2)])
        if edge:
            rows[2][0]=dict(rows[0][0]) # same dialogue, different actual sample_id/file
            # Two different original prompt groups share the global NFKC/no-
            # whitespace family. Only the spaced prompt receives a dropped
            # test/RL marker, so family propagation is independently exercised.
            for suffix in range(100):
                prompt=f'Write Python function family_fixture_{suffix} that returns integer zero.'
                variant=prompt.replace(' ','')
                if all(int(global_corpus.stable_hash(text)[:12],16)%1000>=10 for text in (prompt,variant)):
                    break
            else:raise AssertionError('synthetic train-family fixture not found')
            answer=f'def family_fixture_{suffix}():\n    return 0\n'
            rows[1][0]=dict(instruction=prompt,output=answer)
            rows[1][1]=dict(instruction=variant,output=answer)
            rows[3][0]=dict(instruction=prompt,output='')
            rows[3][1]=dict(instruction='Write Python function unrelated_dropped_fixture that returns integer five.',output='')
        for i in range(4):
            name=('test-' if edge and i==3 else 'train-')+f'{i:05d}.parquet'
            path=self.raw/'opencoder'/self.revision/name
            pq.write_table(pa.Table.from_pylist(rows[i]),path)
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            asset=dict(source_id='opencoder',repo='SYNTHETIC/NOT_REAL_SOURCE',revision=self.revision,
                file=name,kind='data',bytes=path.stat().st_size,sha256=sha,
                license='UNKNOWN_SYNTHETIC_REVIEW' if edge and i==0 else 'apache-2.0',
                use='rl_code' if edge and i==3 else 'sft_code')
            receipt=path.with_name(path.name+'.receipt.json')
            receipt.write_text(json.dumps(dict(status='VERIFIED_DOWNLOAD',revision=self.revision,actual_sha256=sha)))
            self.paths.append(path);self.assets.append(asset);self.receipts.append(receipt)
        self.lock=self.acq/'source_assets.lock.json'
        self.lock.write_text(json.dumps(dict(assets=self.assets,fixture='SYNTHETIC_ONLY')))
        self.download=self.acq/'download_status.json';self.download.write_text('{"status":"VERIFIED_ALL_DOWNLOADS"}')

    def run_prepare(self,name,files):
        directory=self.root/name
        selected=[p for p in self.paths if files is None or p.name in files]
        controls=[p.with_name(p.name+'.receipt.json') for p in selected]+[self.lock,self.download]
        specs=[bounded.FileSpec(str(p),bounded.identity(p.stat()),'parquet',64<<20,16,16<<20,2) for p in selected]
        specs.append(bounded.FileSpec(str(self.tokenizer),bounded.identity(self.tokenizer.stat()),'tokenizer_json',64<<20,16,16<<20))
        specs.extend(bounded.FileSpec(str(p),bounded.identity(p.stat()),'control_json',64<<20,16,16<<20) for p in controls)
        adapter=bounded.SourcePrepareIO(producer_module=prepare,pyarrow_module=pa,parquet_module=pq,
            tokenizers_module=tokenizers,budget=bounded.ReadBudget(specs=specs,total_read_cap=512<<20),
            protected_raw_root=str(self.raw),tokenizer_path=str(self.tokenizer),source_id='opencoder',
            candidate_db_path=str(directory/'candidate_index.sqlite'),max_database_bytes=8<<20,
            metadata_field_cap=4096,expected_total_rows=2*len(selected))
        args=SimpleNamespace(acquisition=self.acq,out=directory,tokenizer=self.tokenizer,
                             source_id='opencoder',asset_file=[] if files is None else files,candidate_db_seal_read_cap=8<<20)
        with redirect_stdout(io.StringIO()):
            with adapter:adapter.run_prepare(args)
        self.assertTrue(adapter.closed);self.assertTrue(adapter.completion_verified)
        return json.loads((directory/'preparation_status.json').read_text())

    def prepare_two(self,noncontinuous=False):
        first=([self.paths[3].name,self.paths[0].name] if noncontinuous else [self.paths[1].name,self.paths[0].name])
        second=([self.paths[2].name,self.paths[1].name] if noncontinuous else [self.paths[3].name,self.paths[2].name])
        self.run_prepare('part-a',first);self.run_prepare('part-b',second)

    def configuration(self,reverse=False):
        roster=[dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                     receipt_sha256=hashlib.sha256(r.read_bytes()).hexdigest(),footer_rows=2)
                for p,r in zip(self.paths,self.receipts)]
        parts=[dict(id='a',directory='part-a',database_read_cap=16<<20),dict(id='b',directory='part-b',database_read_cap=16<<20)]
        if reverse:parts.reverse()
        return dict(tokenizer='tokenizer.json',benchmark_acquisitions=[],sources=[dict(
            id='source',source_id='opencoder',lineage_stage='source_prepare',asset_shards=dict(
                acquisition='acquisition',source_lock_sha256=hashlib.sha256(self.lock.read_bytes()).hexdigest(),
                roster=roster,parts=parts))])

    def run_merge(self,name,config):
        path=self.root/(name+'.json');path.write_text(json.dumps(config))
        with patch.dict(os.environ,{'YUFORMER_ROOT':str(self.root)}),redirect_stdout(io.StringIO()):
            merge.main(SimpleNamespace(config=path,out=self.root/name))
        return json.loads((self.root/name/'merge_status.json').read_text())

    def database(self,directory,query):
        db=sqlite3.connect('file:'+str(self.root/directory/'global_index.sqlite')+'?mode=ro',uri=True)
        try:return db.execute(query).fetchall()
        finally:db.close()

    def test_real_main_two_shards_full_coverage_and_legacy_branch(self):
        whole=self.run_prepare('whole',None)
        self.assertEqual(whole['status'],'STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE')
        self.assertNotIn('asset_shard',whole)
        self.assertNotIn('candidate_database',whole) # legacy path receives no new seal/qualification
        self.prepare_two()
        for name,expected in [('part-a',[p.name for p in self.paths[:2]]),('part-b',[p.name for p in self.paths[2:]])]:
            status=json.loads((self.root/name/'preparation_status.json').read_text())
            self.assertEqual(status['status'],asset_shards.SHARD_STATUS)
            self.assertEqual(status['asset_shard']['scope'],'SHARD_NOT_FULL_SOURCE')
            self.assertEqual(status['asset_shard']['selected_asset_files'],expected)
            self.assertEqual(status['counts']['source_rows'],4)
            self.assertEqual(status['counts'].get('adapter_review',0),0)
            seal=status['candidate_database']
            dbpath=self.root/name/'candidate_index.sqlite'
            self.assertEqual(seal['sha256'],hashlib.sha256(dbpath.read_bytes()).hexdigest())
            self.assertEqual(seal['bytes'],dbpath.stat().st_size)
            self.assertEqual(seal['read_ledger']['requested'],seal['bytes'])
            self.assertEqual(seal['read_ledger']['returned'],seal['bytes'])
            self.assertEqual(seal['sidecar_policy'],asset_shards.DATABASE_SIDECAR_POLICY)
        status=self.run_merge('global',self.configuration())
        self.assertEqual(status['status'],'GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE')
        self.assertEqual(status['counts']['input_unique_records'],8)
        self.assertEqual(sum(row['rows'] for row in status['outputs'].values()),8)
        self.assertEqual(list((self.root/'global').glob('asset-shard-selection-*')),[])

    def emitted_summary(self,directory):
        status=json.loads((self.root/directory/'merge_status.json').read_text())
        result=[]
        for description in status['outputs'].values():
            for line in (self.root/directory/description['file']).read_text().splitlines():
                record=json.loads(line);meta=record['metadata']
                result.append((record['sample_id'],record['split'],meta['quality']['decision'],
                               tuple(sorted(meta['quality']['reasons']))))
        return sorted(result)

    def test_noncontinuous_asset_partition_reverse_parts_matches_real_legacy_merge(self):
        self.make_assets(edge=True)
        self.run_prepare('whole',None);self.prepare_two(noncontinuous=True)
        status_a=json.loads((self.root/'part-a'/'preparation_status.json').read_text())
        status_b=json.loads((self.root/'part-b'/'preparation_status.json').read_text())
        self.assertEqual(status_a['asset_shard']['selected_asset_files'],[self.paths[0].name,self.paths[3].name])
        self.assertEqual(status_b['asset_shard']['selected_asset_files'],[self.paths[1].name,self.paths[2].name])
        baseline=dict(tokenizer='tokenizer.json',benchmark_acquisitions=[],sources=[dict(
            id='source',directory='whole',lineage_stage='source_prepare')])
        self.run_merge('nc-baseline',baseline)
        self.run_merge('nc-ordered',self.configuration())
        self.run_merge('nc-reversed',self.configuration(reverse=True))
        for query in (
            'SELECT dialogue,sample_id,decision FROM records ORDER BY dialogue',
            'SELECT dialogue,sample_id,source_file,source_row,license FROM provenance ORDER BY dialogue,sample_id',
            'SELECT id,holdout,rl FROM groups ORDER BY id',
            'SELECT id,split,rl,risk FROM families ORDER BY id'):
            expected=self.database('nc-baseline',query)
            self.assertEqual(self.database('nc-ordered',query),expected)
            self.assertEqual(self.database('nc-reversed',query),expected)
        self.assertEqual(self.emitted_summary('nc-ordered'),self.emitted_summary('nc-baseline'))
        self.assertEqual(self.emitted_summary('nc-reversed'),self.emitted_summary('nc-baseline'))

    def mutate_and_expect_generation_seal_rejection(self,kind):
        self.prepare_two();path=self.root/'part-a'/'candidate_index.sqlite'
        connection=sqlite3.connect(path)
        try:
            before=connection.execute('SELECT path,sha,rows FROM completed_assets ORDER BY path').fetchall()
            if kind=='groups':
                connection.execute('UPDATE groups SET holdout=1-holdout WHERE id=(SELECT id FROM groups ORDER BY id LIMIT 1)')
            else:
                sample,serialized=connection.execute('SELECT id,record FROM records ORDER BY id LIMIT 1').fetchone()
                record=json.loads(serialized)
                record['metadata']['quality']['reasons'].append('SYNTHETIC_MUTATION_AFTER_PRODUCER_SEAL')
                connection.execute('UPDATE records SET record=? WHERE id=?',
                    (json.dumps(record,ensure_ascii=False,sort_keys=True,separators=(',',':')),sample))
            connection.commit()
            after=connection.execute('SELECT path,sha,rows FROM completed_assets ORDER BY path').fetchall()
        finally:connection.close()
        self.assertEqual(before,after) # counter evidence deliberately unchanged
        # Observational spy wraps the REAL algorithm; it must never be reached.
        with patch.object(merge,'ingest',wraps=merge.ingest) as ingest_spy:
            with patch.object(asset_shards,'_completed',wraps=asset_shards._completed) as completed_spy:
                with self.assertRaisesRegex(asset_shards.AssetShardError,'E_ASSET_DATABASE_SEAL_'):
                    self.run_merge('tampered-'+kind,self.configuration())
                self.assertEqual(completed_spy.call_count,0) # seal first, even before SQLite completed audit
            self.assertEqual(ingest_spy.call_count,0)
        self.assertFalse((self.root/('tampered-'+kind)).exists())

    def test_actual_groups_mutation_with_completed_unchanged_rejected_before_ingest(self):
        self.mutate_and_expect_generation_seal_rejection('groups')

    def test_actual_records_mutation_with_completed_unchanged_rejected_before_ingest(self):
        self.mutate_and_expect_generation_seal_rejection('records')

    def test_missing_duplicate_and_false_footer_never_publish_merge(self):
        self.prepare_two()
        missing=self.configuration();missing['sources'][0]['asset_shards']['parts'].pop()
        with self.assertRaisesRegex(asset_shards.AssetShardError,'MISSING_ASSET_COVERAGE'):
            self.run_merge('missing',missing)
        self.assertFalse((self.root/'missing').exists())
        shutil.copytree(self.root/'part-a',self.root/'part-copy')
        duplicate=self.configuration();duplicate['sources'][0]['asset_shards']['parts'][1]=dict(id='copy',directory='part-copy',database_read_cap=16<<20)
        with self.assertRaisesRegex(asset_shards.AssetShardError,'DUPLICATE_ASSET_COVERAGE'):
            self.run_merge('duplicate',duplicate)
        footer=self.configuration();footer['sources'][0]['asset_shards']['roster'][0]['footer_rows']=3
        with self.assertRaisesRegex(asset_shards.AssetShardError,'INDEPENDENT_ROWS'):
            self.run_merge('footer',footer)

    def test_actual_raw_sha_change_and_shard_used_as_legacy_rejected(self):
        self.prepare_two()
        legacy=dict(tokenizer='tokenizer.json',benchmark_acquisitions=[],sources=[dict(
            id='source',directory='part-a',lineage_stage='source_prepare')])
        with self.assertRaisesRegex(ValueError,'selected source not complete'):
            self.run_merge('legacy-partial',legacy)
        config=self.configuration();raw=bytearray(self.paths[0].read_bytes());raw[20]^=1;self.paths[0].write_bytes(raw)
        with self.assertRaisesRegex(asset_shards.AssetShardError,'ACTUAL_RAW_SHA'):
            self.run_merge('changed',config)

    def test_actual_main_unknown_or_duplicate_file_is_not_prefix_completion(self):
        for name,files in [('unknown',['not-a-file.parquet']),('repeated',[self.paths[0].name]*2)]:
            args=SimpleNamespace(acquisition=self.acq,out=self.root/name,tokenizer=self.tokenizer,
                                 source_id='opencoder',asset_file=files)
            with self.assertRaises(asset_shards.AssetShardError),redirect_stdout(io.StringIO()):prepare.main(args)
            self.assertFalse((self.root/name/'preparation_status.json').exists())

    def test_cross_asset_review_candidate_representative_and_drop_flags_match_full_source(self):
        self.make_assets(edge=True)
        self.run_prepare('whole',None);self.prepare_two()
        full_config=dict(tokenizer='tokenizer.json',benchmark_acquisitions=[],sources=[dict(
            id='source',directory='whole',lineage_stage='source_prepare')])
        self.run_merge('baseline',full_config)
        self.run_merge('ordered',self.configuration())
        self.run_merge('reversed',self.configuration(reverse=True))
        columns='SELECT dialogue,sample_id,decision FROM records ORDER BY dialogue'
        baseline=self.database('baseline',columns)
        self.assertEqual(self.database('ordered',columns),baseline)
        self.assertEqual(self.database('reversed',columns),baseline)
        provenance='SELECT dialogue,sample_id,source_file,source_row,license FROM provenance ORDER BY dialogue,sample_id'
        self.assertEqual(self.database('ordered',provenance),self.database('baseline',provenance))
        self.assertEqual(self.database('reversed',provenance),self.database('baseline',provenance))
        flags='SELECT id,holdout,rl FROM groups ORDER BY id'
        self.assertEqual(self.database('ordered',flags),self.database('baseline',flags))
        self.assertEqual(self.database('reversed',flags),self.database('baseline',flags))
        self.assertTrue(any(holdout and rl for _,holdout,rl in self.database('baseline',flags)))
        families='SELECT id,split,rl,risk FROM families ORDER BY id'
        self.assertEqual(self.database('ordered',families),self.database('baseline',families))
        self.assertEqual(self.database('reversed',families),self.database('baseline',families))
        def emitted(directory):
            status=json.loads((self.root/directory/'merge_status.json').read_text())
            result=[]
            for description in status['outputs'].values():
                for line in (self.root/directory/description['file']).read_text().splitlines():
                    record=json.loads(line);meta=record['metadata']
                    result.append((record['sample_id'],record['split'],meta['quality']['decision'],
                                   tuple(sorted(meta['quality']['reasons']))))
            return sorted(result)
        self.assertEqual(emitted('ordered'),emitted('baseline'))
        self.assertEqual(emitted('reversed'),emitted('baseline'))
        # Explicitly expose why directly flattening shard DBs was unsafe: genuine
        # existing global ingest upgrades review→candidate and adds provenance.
        naive=sqlite3.connect(':memory:');global_corpus.initialize(naive)
        try:
            # Reuse real globally inspected copies from each actual source record;
            # BenchmarkIndex empty fixture still calls genuine inspect_record.
            from yuformer_sft.decontamination import BenchmarkIndex
            index=BenchmarkIndex([])
            for directory in ('part-a','part-b'):
                connection=sqlite3.connect(self.root/directory/'candidate_index.sqlite')
                try:
                    for group,h,rl in connection.execute('SELECT id,holdout,rl FROM groups'):
                        naive.execute('INSERT INTO groups VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET holdout=max(holdout,excluded.holdout),rl=max(rl,excluded.rl)',(group,h,rl))
                    for serialized,h,rl in connection.execute('SELECT r.record,g.holdout,g.rl FROM records r JOIN groups g ON r.group_id=g.id ORDER BY r.id'):
                        record=global_corpus.inspect_record(json.loads(serialized),index)
                        global_corpus.ingest(naive,record,holdout=bool(h),reserved_rl=bool(rl))
                finally:connection.close()
            naive_rows=naive.execute(columns).fetchall()
            self.assertNotEqual(naive_rows,baseline)
            self.assertGreater(naive.execute('SELECT count(*) FROM provenance').fetchone()[0],
                               len(self.database('baseline',provenance)))
        finally:naive.close()


    def make_drop_only_family_assets(self):
        for suffix in range(100):
            prompt=f'Write Python function reserved_family_{suffix} that returns integer zero.'
            variant=prompt.replace(' ','')
            if all(int(global_corpus.stable_hash(text)[:12],16)%1000>=10 for text in (prompt,variant)):
                break
        else:raise AssertionError('train-family fixture not found')
        self.family=global_corpus.family_id([{'role':'user','content':prompt}])
        assert self.family==global_corpus.family_id([{'role':'user','content':variant}])
        self.survivor_prompt=variant;self.drop_prompt=prompt
        rows=[[dict(instruction=variant,output='def reserved_family():\n    return 0\n'),
               dict(instruction='Write Python function unrelated_good_zero that returns zero.',output='def unrelated_good_zero():\n    return 0\n')]]
        for i in (1,2):
            rows.append([dict(instruction=f'Write Python function unrelated_good_{i}_{j} that returns integer {j}.',
                              output=f'def unrelated_good_{i}_{j}():\n    return {j}\n') for j in range(2)])
        rows.append([dict(instruction=prompt,output=''),
                     dict(instruction='Write Python function unrelated_dropped that returns zero.',output='')])
        for i in range(4):
            old=self.paths[i]
            path=old if i!=3 else old.with_name('test-00003.parquet')
            if old!=path:old.unlink();old.with_name(old.name+'.receipt.json').unlink()
            pq.write_table(pa.Table.from_pylist(rows[i]),path)
            sha=hashlib.sha256(path.read_bytes()).hexdigest();receipt=path.with_name(path.name+'.receipt.json')
            asset={**self.assets[i],'file':path.name,'bytes':path.stat().st_size,'sha256':sha,
                   'use':'rl_code' if i==3 else 'sft_code'}
            receipt.write_text(json.dumps(dict(status='VERIFIED_DOWNLOAD',revision=self.revision,actual_sha256=sha)))
            self.paths[i]=path;self.assets[i]=asset;self.receipts[i]=receipt
        self.lock.write_text(json.dumps(dict(assets=self.assets,fixture='SYNTHETIC_ONLY_DROP_ONLY_FAMILY')))

    def assert_reserved_family(self,directory):
        family_rows=self.database(directory,'SELECT id,split,rl FROM families')
        assert (self.family,2,1) in family_rows
        status=json.loads((self.root/directory/'merge_status.json').read_text())
        matched=[]
        for description in status['outputs'].values():
            for line in (self.root/directory/description['file']).read_text().splitlines():
                record=json.loads(line)
                if record['messages'][0]['content']==self.survivor_prompt:matched.append(record)
        assert len(matched)==1 and matched[0]['split']=='test'

    def test_drop_only_nfkc_family_fence_cross_shards_and_reversed_parts(self):
        self.make_drop_only_family_assets()
        self.run_prepare('whole',None);self.prepare_two(noncontinuous=True)
        full=dict(tokenizer='tokenizer.json',benchmark_acquisitions=[],sources=[dict(
            id='whole',directory='whole',lineage_stage='source_prepare')])
        self.run_merge('family-full',full)
        self.run_merge('family-shards',self.configuration())
        self.run_merge('family-reversed',self.configuration(reverse=True))
        for directory in ('family-full','family-shards','family-reversed'):self.assert_reserved_family(directory)
        db=sqlite3.connect(self.root/'whole'/'candidate_index.sqlite')
        try:
            # The held-out spaced family member has NO surviving record. Existing
            # tests kept both spellings and could not expose this failure.
            payloads=[json.loads(row[0]) for row in db.execute('SELECT record FROM records')]
            assert not any(r['messages'][0]['content']==self.drop_prompt for r in payloads)
            assert db.execute('SELECT split,rl FROM family_fences WHERE id=?',(self.family,)).fetchone()==(2,1)
            assert [row[1] for row in db.execute('PRAGMA table_info(family_fences)')]==['id','split','rl']
            assert all(len(row[0])==64 and type(row[1]) is int and type(row[2]) is int
                       for row in db.execute('SELECT id,split,rl FROM family_fences'))
            # Reproduce the OLD live global algorithm honestly: all groups but
            # no new family-fence import. Its real unchanged ingest/emit leaks.
            from yuformer_sft.decontamination import BenchmarkIndex
            old=sqlite3.connect(':memory:');global_corpus.initialize(old)
            try:
                for group,h,rl in db.execute('SELECT id,holdout,rl FROM groups'):
                    old.execute('INSERT INTO groups VALUES(?,?,?)',(group,h,rl))
                for serialized,h,rl in db.execute('SELECT r.record,g.holdout,g.rl FROM records r JOIN groups g ON r.group_id=g.id ORDER BY r.id'):
                    record=global_corpus.inspect_record(json.loads(serialized),BenchmarkIndex([]))
                    global_corpus.ingest(old,record,holdout=bool(h),reserved_rl=bool(rl))
                leaked=[r for r in global_corpus.emit(old) if r['messages'][0]['content']==self.survivor_prompt]
                assert len(leaked)==1 and leaked[0]['split']=='train' and leaked[0]['metadata']['quality']['decision']=='candidate'
            finally:old.close()
        finally:db.close()

    def test_same_source_bytes_declared_sft_and_rl_both_contribute_fences(self):
        self.run_prepare('role-sft',None)
        saved={key:getattr(self,key) for key in ('acq','raw','paths','assets','receipts','lock','download')}
        try:
            self.acq=self.root/'rl-declaration';self.raw=self.acq/'raw'
            self.paths=[];self.assets=[];self.receipts=[]
            for path,asset in zip(saved['paths'],saved['assets']):
                target=self.raw/'opencoder'/self.revision/path.name;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path,target);receipt=target.with_name(target.name+'.receipt.json')
                receipt.write_text(json.dumps(dict(status='VERIFIED_DOWNLOAD',revision=self.revision,actual_sha256=asset['sha256'])))
                self.paths.append(target);self.assets.append({**asset,'use':'rl_code'});self.receipts.append(receipt)
            self.lock=self.acq/'source_assets.lock.json';self.lock.write_text(json.dumps(dict(assets=self.assets)))
            self.download=self.acq/'download_status.json';self.download.write_text('{"status":"VERIFIED_ALL_DOWNLOADS"}')
            self.run_prepare('role-rl',None)
        finally:
            for key,value in saved.items():setattr(self,key,value)
        config=dict(tokenizer='tokenizer.json',benchmark_acquisitions=[],sources=[
            dict(id='sft',directory='role-sft',lineage_stage='source_prepare'),
            dict(id='rl',directory='role-rl',lineage_stage='source_prepare')])
        self.run_merge('both-roles',config)
        status=json.loads((self.root/'both-roles'/'merge_status.json').read_text())
        train=[]
        for description in status['outputs'].values():
            for line in (self.root/'both-roles'/description['file']).read_text().splitlines():
                record=json.loads(line)
                if record['split']=='train':train.append(record)
        assert train
        assert all(r['metadata']['quality']['decision']=='review' and
                   'prompt_reserved_for_rl_across_sources' in r['metadata']['quality']['reasons'] for r in train)

    def test_partial_shard_group_family_or_record_iterator_never_closes_as_complete(self):
        self.prepare_two()
        entry=self.configuration()['sources'][0]
        for missing in ('groups','families','records'):
            source,_=asset_shards.resolve_sharded_source(entry,self.root,prepare.sha(self.tokenizer),
                validate_status=lambda status,stage:merge.validate_embedded(merge.ROOT,status,expected_stage=stage),
                upstream_ref=merge.status_upstream,sha_file=merge.sha)
            target=self.root/('partial-'+missing);target.mkdir()
            with self.assertRaisesRegex(asset_shards.AssetShardError,'STREAM_NOT_EXHAUSTED'):
                with asset_shards.source_wide_rows(source,target,sha_file=merge.sha) as (groups,families,records,_metadata):
                    if missing!='groups':list(groups)
                    if missing!='families':list(families)
                    if missing=='records':next(records)
                    else:list(records)
            assert list(target.glob('asset-shard-selection-*'))==[]

    def test_real_infinity_cli_keeps_shard_generation_separate_from_full15(self):
        # Real wrapper argparse -> adapt_variant -> base.main -> generated seal.
        import prepare_infinity_addon as infinity
        acq=self.root/'infinity-acq';assets=[]
        for i in range(15):
            name=f'7M_core/train-{i:05d}-of-00015.parquet'
            path=acq/'raw'/'infinity_core'/infinity.REVISION/name;path.parent.mkdir(parents=True,exist_ok=True)
            conversation=[dict(from_='human',value=f'Explain a careful solution for synthetic item {i}.'),
                          dict(from_='gpt',value=f'A careful explanation for item {i} with a clear final answer.')]
            conversation=[{'from':m['from_'],'value':m['value']} for m in conversation]
            pq.write_table(pa.Table.from_pylist([{'conversations':conversation}]),path)
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            assets.append(dict(source_id='infinity_core',repo='BAAI/Infinity-Instruct',revision=infinity.REVISION,
                file=name,kind='data',bytes=path.stat().st_size,sha256=sha,license='cc-by-sa-4.0',use='sft_bilingual'))
            path.with_name(path.name+'.receipt.json').write_text(json.dumps(dict(status='VERIFIED_DOWNLOAD',revision=infinity.REVISION,source_id='infinity_core',actual_sha256=sha)))
        readme=acq/'raw'/'infinity_core'/infinity.REVISION/'README.md';readme.write_text('Synthetic attribution fixture only.')
        sha=hashlib.sha256(readme.read_bytes()).hexdigest()
        assets.append(dict(source_id='infinity_core',repo='BAAI/Infinity-Instruct',revision=infinity.REVISION,
            file='README.md',kind='provenance',bytes=readme.stat().st_size,sha256=sha,license='cc-by-sa-4.0',use='sft_bilingual'))
        readme.with_name(readme.name+'.receipt.json').write_text(json.dumps(dict(status='VERIFIED_DOWNLOAD',revision=infinity.REVISION,source_id='infinity_core',actual_sha256=sha)))
        (acq/'source_assets.lock.json').write_text(json.dumps(dict(assets=assets)))
        (acq/'download_status.json').write_text(json.dumps(dict(status='VERIFIED_ALL_DOWNLOADS',completed=16,total=16,errors=[])))
        command=[sys.executable,infinity.__file__,'--acquisition',str(acq),'--out',str(self.root/'infinity-shard'),
                 '--tokenizer',str(self.tokenizer),'--subset','7M_core','--asset-file',assets[14]['file'],
                 '--asset-file',assets[0]['file']]
        denied=subprocess.run(command,capture_output=True,text=True,timeout=60)
        assert denied.returncode!=0 and 'E_INFINITY_SHARD_EXPLICIT_DB_SEAL_CAP_REQUIRED' in denied.stderr
        assert not (self.root/'infinity-shard'/'preparation_status.json').exists()
        low=list(command);low[low.index('--out')+1]=str(self.root/'infinity-small-cap')
        too_small=subprocess.run(low+['--candidate-db-seal-read-cap','1'],capture_output=True,text=True,timeout=60)
        assert too_small.returncode!=0 and 'E_ASSET_DATABASE_SEAL_READ_CAP_BEFORE_ACCESS' in too_small.stderr
        assert not (self.root/'infinity-small-cap'/'preparation_status.json').exists()
        result=subprocess.run(command+['--candidate-db-seal-read-cap',str(8<<20)],capture_output=True,text=True,timeout=60)
        assert result.returncode==0,result.stderr[-4000:]
        status=json.loads((self.root/'infinity-shard'/'preparation_status.json').read_text())
        assert status['status']==asset_shards.SHARD_STATUS and status['processed_asset_scope']=='SHARD_NOT_FULL_SOURCE'
        assert status['expected_parquet_rows']==2 and status['counts']['source_rows']==2
        assert status['full_source_data_asset_count']==15 and status['selected_data_asset_count']==2
        assert status['asset_shard']['selected_asset_files']==[assets[0]['file'],assets[14]['file']]
        assert status['family_fence_schema']==global_corpus.SOURCE_FAMILY_FENCE_SCHEMA
        assert status['candidate_database']['sha256']
        for item in status['outputs'].values():
            for line in (self.root/'infinity-shard'/item['file']).read_text().splitlines():
                record=json.loads(line)
                assert record['metadata']['source_id']=='infinity_core' and record['metadata']['source_subset']=='7M_core'


    def test_real_code_reward_producer_also_emits_family_fence_generation(self):
        acq=self.root/'tiny-code-acq';path=acq/'raw'/'mbpp_train'/self.revision/'train-00000.jsonl'
        path.parent.mkdir(parents=True)
        row=dict(text='Write a Python function plus_one that adds one to an integer.',
                 code='def plus_one(x): return x+1',test_list=['assert plus_one(1)==2','assert plus_one(2)==3'])
        path.write_text(json.dumps(row)+'\n');sha=hashlib.sha256(path.read_bytes()).hexdigest()
        asset=dict(source_id='mbpp_train',repo='SYNTHETIC/NOT_REAL_CODE',revision=self.revision,
            file=path.name,kind='data',bytes=path.stat().st_size,sha256=sha,license='apache-2.0',use='rl_code')
        path.with_name(path.name+'.receipt.json').write_text(json.dumps(dict(status='VERIFIED_DOWNLOAD',actual_sha256=sha)))
        (acq/'source_assets.lock.json').write_text(json.dumps(dict(assets=[asset])))
        (acq/'download_status.json').write_text('{"status":"VERIFIED_ALL_DOWNLOADS"}')
        out=self.root/'real-code-producer'
        command=[sys.executable,str(prepare.ROOT/'rl/scripts/prepare_code_rewards.py'),
                 '--acquisition',str(acq),'--out',str(out),'--tokenizer',str(self.tokenizer)]
        result=subprocess.run(command,capture_output=True,text=True,timeout=180)
        assert result.returncode==0,result.stderr[-4000:]
        status=json.loads((out/'preparation_status.json').read_text())
        assert status['status']=='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE'
        assert status['family_fence_schema']==global_corpus.SOURCE_FAMILY_FENCE_SCHEMA
        db=sqlite3.connect(out/'candidate_index.sqlite')
        try:
            rows=db.execute('SELECT id,split,rl FROM family_fences').fetchall()
            assert len(rows)==1 and len(rows[0][0])==64 and rows[0][2]==1
        finally:db.close()
        # Real calibration may intentionally remain review/blocked. This test
        # proves producer/fence construction, never grader correctness or reward PASS.
        config=dict(tokenizer='tokenizer.json',benchmark_acquisitions=[],sources=[dict(
            id='code',directory=out.name,lineage_stage='rl_source_prepare')])
        self.run_merge('real-code-global',config)
        assert self.database('real-code-global','SELECT rl FROM families')==[(1,)]


if __name__=='__main__':unittest.main()

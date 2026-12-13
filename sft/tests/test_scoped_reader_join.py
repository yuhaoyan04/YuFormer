"""Actual existing curated_reader integration on synthetic new scoped outputs."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from test_scoped_sft_candidate import fixture, row, dump, run

READER=Path(__file__).resolve().parents[2] / "sft/src/yuformer_sft/curated_reader.py"
from yuformer_sft import curated_reader as reader

class RealReaderIntegrationTests(unittest.TestCase):
    def test_new_scoped_status_is_consumed_by_actual_reader(self):
        with tempfile.TemporaryDirectory() as td:
            args=fixture(td)
            run(args)
            records=list(reader.curated_records(args['output_dir'],branch='sft',stage='8k',split='train',expected_lineage_stage='scoped_candidate'))
            self.assertEqual(records,[row()])

    def test_two_source_global_merge_and_changed_shard_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            a=row();b=row(sample='row-b',family='d'*64,source_id='other',source='other/repo')
            args=fixture(td,[a,b]);scope=json.loads(args['scope_path'].read_text())
            scope['sources'].append({'source_id':'other','source':'other/repo','source_revision':'a'*40,'use':'sft_math','source_asset_sha256s':['f'*64]})
            args['scope_sha256']=dump(args['scope_path'],scope)
            status=run(args)
            records=list(reader.curated_records(args['output_dir'],branch='sft',stage='8k',split='train',expected_lineage_stage='scoped_candidate'))
            self.assertEqual([x['sample_id'] for x in records],[a['sample_id'],b['sample_id']])
            rel=next(iter(status['outputs']));p=args['output_dir']/rel;p.write_bytes(p.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'identity changed'):
                list(reader.curated_records(args['output_dir'],branch='sft',stage='8k',split='train',expected_lineage_stage='scoped_candidate'))

if __name__=='__main__':unittest.main()

import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC=importlib.util.spec_from_file_location('prepare_posttrain',Path(__file__).resolve().parents[1]/'scripts/prepare_posttrain_corpus.py')
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)


class StreamingSources(unittest.TestCase):
    def parse(self,text):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'source.json';p.write_text(text)
            return list(MODULE.json_records(p))

    def test_array_and_json_lines_preserve_record_order(self):
        self.assertEqual(self.parse('[{"a":1}, {"a":2}]'),[(0,{'a':1}),(1,{'a':2})])
        self.assertEqual(self.parse('{"a":1}\n{"a":2}\n'),[(0,{'a':1}),(1,{'a':2})])

    def test_truncated_array_and_missing_comma_rejected(self):
        for raw in ['[{"a":1}', '[{"a":1}{"a":2}]','[{"a":1},]','[{"a":1}] {"a":2}']:
            with self.assertRaises(ValueError):self.parse(raw)

"""Independent header exception, preallocation and end-to-end unsafe REDUCE negatives."""
import base64,io,json,pickle,pickletools,struct,unittest
from pathlib import Path
import rng_pickle_decoder as decoder
class ScopedHeaderAndAllocationTests(unittest.TestCase):
    def test_only_exact_magic_can_exceed_scalar_cap_and_only_in_header(self):
        raw=pickle.dumps(decoder.TORCH_LEGACY_MAGIC,protocol=2)
        with self.assertRaises(decoder.RngFormatError):decoder._scan(raw)
        self.assertEqual(decoder._scan(raw,allow_torch_magic=True),len(raw))
        with self.assertRaises(decoder.RngFormatError):decoder._scan(pickle.dumps(decoder.TORCH_LEGACY_MAGIC+1,protocol=2),allow_torch_magic=True)
    def test_huge_storage_tail_count_rejected_before_descriptor_allocation(self):
        p=Path(__file__).with_name('fixtures.json');assert p.lstat().st_size<131072
        doc=json.loads(p.read_text());row=next(r for r in doc['fixtures'] if r['name']=='standalone_torch_uint8')
        raw=base64.b64decode(row['pickle_base64'],validate=True)
        nested=next(arg for op,arg,pos in pickletools.genops(raw) if op.name in ('BINBYTES','SHORT_BINBYTES') and type(arg) is bytes and arg.startswith(b'\x80\x02'))
        self.assertEqual(decoder._parse_legacy_storage(nested,decoder._Budget()).data,bytes((7,11,19)))
        mutated=nested[:-11]+struct.pack('<Q',1<<40)+nested[-3:]
        with self.assertRaisesRegex(decoder.RngFormatError,'declared/actual lengths'):decoder._parse_legacy_storage(mutated,decoder._Budget())
    def test_builtin_huge_bytes_reduce_rejected_by_public_entry(self):
        raw=b'\x80\x04cbuiltins\nbytes\n\x8a\x06'+(1<<40).to_bytes(6,'little')+b'\x85R.'
        with self.assertRaisesRegex(decoder.RngFormatError,'unknown pickle global'):decoder.decode_rng_payload(raw,expected_world=1)

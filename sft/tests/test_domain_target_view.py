import unittest
import torch
from yuformer_sft.domain_target_view import DomainTargetView, build_pack_sources

class FrozenDataset:
    manifest={"split":"validation"};identity="synthetic-only"
    def __len__(self):return 2
    def item(self,index):
        if index==0:
            segments=torch.tensor([0,0,0,1,1,2,2,2])
            labels=torch.tensor([3,0,-100,7,-100,-100,-100,-100])
        else:
            segments=torch.tensor([0,0,1,1,1,2,2,2])
            labels=torch.tensor([8,-100,9,0,-100,-100,-100,-100])
        return {"input":torch.arange(8),"segment_ids":segments,"position_ids":torch.arange(8)},labels

class ViewTests(unittest.TestCase):
    def test_mixed_domains_partition_exact_targets_including_eos0(self):
        d=FrozenDataset();mapping=[["zh","math"],["code","zh"]]
        for i in range(2):
            original_values,original=d.item(i);seen=torch.zeros_like(original,dtype=torch.int)
            for source in ["zh","math","code","absent"]:
                values,labels=DomainTargetView(d,mapping,source).item(i)
                for key in values:self.assertTrue(torch.equal(values[key],original_values[key]))
                selected=labels!=-100;seen+=selected
                self.assertTrue(torch.equal(labels[selected],original[selected]))
                self.assertTrue(torch.equal(d.item(i)[1],original))
            self.assertTrue(torch.equal(seen,(original!=-100).int()))
    def test_source_on_padding_segment_is_rejected(self):
        with self.assertRaisesRegex(ValueError,"without source provenance"):
            DomainTargetView(FrozenDataset(),[["zh"],["code","zh"]],"zh").item(0)
    def test_mapping_pack_count_is_bound(self):
        with self.assertRaisesRegex(ValueError,"provenance count"):
            DomainTargetView(FrozenDataset(),[["zh"]],"zh")
    def test_unknown_domain_masks_all_without_context_change(self):
        d=FrozenDataset();v=DomainTargetView(d,[["zh","math"],["code","zh"]],"unknown")
        self.assertFalse(bool((v.item(0)[1]!=-100).any()))

class ProvenanceJoinTests(unittest.TestCase):
    def rows(self):return [{"sample_id":"v0","split":"validation","source_id":"zh"},{"sample_id":"v1","split":"validation","source_id":"math"},{"sample_id":"t0","split":"train","source_id":"zh"}]
    def test_complete_join_handles_padding_and_excludes_train(self):
        packs=[{"pack":0,"padding_only":False,"sample_ids":["v1","v0"]},{"pack":1,"padding_only":True,"sample_ids":[]}]
        self.assertEqual(build_pack_sources(self.rows(),packs,2,{"zh","math"}),[["math","zh"],[]])
    def test_crosssplit_unknown_and_duplicate_ids_rejected(self):
        for ids in [["v0","t0"],["v0","absent"],["v0","v0"]]:
            with self.assertRaises(ValueError):build_pack_sources(self.rows(),[{"pack":0,"padding_only":False,"sample_ids":ids}],1,{"zh","math"})
    def test_omitted_records_and_bad_pack_index_rejected(self):
        for pack in [{"pack":0,"padding_only":False,"sample_ids":["v0"]},{"pack":1,"padding_only":False,"sample_ids":["v0","v1"]}]:
            with self.assertRaises(ValueError):build_pack_sources(self.rows(),[pack],1,{"zh","math"})
    def test_conflicting_record_identity_and_false_padding_rejected(self):
        with self.assertRaises(ValueError):build_pack_sources(self.rows()+[self.rows()[0]],[{"pack":0,"padding_only":False,"sample_ids":["v0","v1"]}],1,{"zh","math"})
        with self.assertRaises(ValueError):build_pack_sources(self.rows(),[{"pack":0,"padding_only":True,"sample_ids":["v0","v1"]}],1,{"zh","math"})

if __name__=="__main__":unittest.main()

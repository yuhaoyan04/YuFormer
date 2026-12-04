import copy
from pathlib import Path
import tempfile
import unittest

import torch

from yuformer_sft.training import batch_from_pack,token_normalized_update,save_reference_checkpoint,restore_reference_checkpoint


PACK={'tokens':[1,2,3,4,5,6],'targets':[-100,2,3,-100,5,6],'cu_seqlens':[0,3,6]}


class SmallDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__();self.embedding=torch.nn.Embedding(16,8);self.head=torch.nn.Linear(8,16)
    def forward(self,x,attention_mask=None,position_ids=None):
        return self.head(self.embedding(x))


class TrainingTests(unittest.TestCase):
    def test_real_yuformer_packed_outputs_equal_independent_conversations(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'model/src'))
        from yuformer_model.config import ModelConfig
        from yuformer_model.model import YuFormerModel
        torch.manual_seed(11)
        model=YuFormerModel(ModelConfig(vocab_size=64,hidden_size=32,intermediate_size=64,
            num_layers=2,num_heads=4,num_kv_heads=2,max_seq_len=16,window_size=4,
            attention_every=2,rope_percent=.5,qk_norm=True,attention_output_gate=True)).eval()
        x,_,mask,pos=batch_from_pack(PACK)
        with torch.no_grad():
            packed=model(x,attention_mask=mask,position_ids=pos)
            first=model(torch.tensor([[1,2,3]]));second=model(torch.tensor([[4,5]]))
            torch.testing.assert_close(packed[:,:3],first,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(packed[:,3:],second,rtol=1e-5,atol=1e-6)
            changed=x.clone();changed[:,:3]=torch.tensor([[7,8,9]])
            altered=model(changed,attention_mask=mask,position_ids=pos)
            torch.testing.assert_close(altered[:,3:],packed[:,3:],rtol=0,atol=0)

    def test_conversation_boundaries_reset_positions_and_never_attend_cross(self):
        x,y,mask,pos=batch_from_pack(PACK)
        self.assertEqual(x.tolist(),[[1,2,3,4,5]])
        self.assertEqual(y.tolist(),[[2,3,-100,5,6]])
        self.assertEqual(pos.tolist(),[[0,1,2,0,1]])
        self.assertFalse(bool(mask[0,0,3,:3].any()))
        self.assertFalse(bool(mask[0,0,0,1:].any()))

    def test_variable_target_accumulation_matches_direct_token_average(self):
        torch.manual_seed(7);a=SmallDecoder();b=copy.deepcopy(a)
        pa=copy.deepcopy(PACK);pb=copy.deepcopy(PACK);pb['targets']=[-100,-100,3,-100,-100,-100]
        oa=torch.optim.SGD(a.parameters(),lr=.01);ob=torch.optim.SGD(b.parameters(),lr=.01)
        token_normalized_update(a,oa,[pa,pb],clip=100)
        total=0;loss=0
        for pack in [pa,pb]:
            x,y,mask,pos=batch_from_pack(pack);total+=int((y!=-100).sum())
            loss+=torch.nn.functional.cross_entropy(b(x).reshape(-1,16),y.reshape(-1),ignore_index=-100,reduction='sum')
        (loss/total).backward();ob.step()
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y)

    def test_saved_optimizer_and_rng_resume_matches_next_update(self):
        torch.manual_seed(9);a=SmallDecoder();oa=torch.optim.AdamW(a.parameters(),lr=.01)
        token_normalized_update(a,oa,[PACK])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.pt';identity={'data_sha':'d','model_sha':'m','order_sha':'o'}
            save_reference_checkpoint(path,a,oa,step=1,cursor=2,identity=identity)
            expected=torch.rand(3);token_normalized_update(a,oa,[PACK])
            b=SmallDecoder();ob=torch.optim.AdamW(b.parameters(),lr=.01)
            self.assertEqual(restore_reference_checkpoint(path,b,ob,identity=identity),(1,2))
            torch.testing.assert_close(torch.rand(3),expected)
            token_normalized_update(b,ob,[PACK])
            for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)
            with self.assertRaises(ValueError):restore_reference_checkpoint(path,b,ob,identity={'data_sha':'wrong'})

import copy
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'model/src'))
from yuformer_model.config import ModelConfig
from yuformer_model.model import YuFormerModel
from yuformer_sft.packed_attention import install_packed_attention, packed_layout


def test_packed_sdpa_gradients_and_flex_forward_match_original():
    torch.manual_seed(29)
    config=ModelConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_layers=2,num_heads=4,
        num_kv_heads=2,max_seq_len=17,window_size=4,attention_every=2,rope_percent=.5,
        qk_norm=True,attention_output_gate=True)
    original=YuFormerModel(config)
    a=install_packed_attention(copy.deepcopy(original));b=install_packed_attention(copy.deepcopy(original))
    inputs=torch.randint(0,64,(2,17));segments=torch.tensor([[0]*7+[1]*10,[0]*11+[1]*6])
    positions=torch.tensor([list(range(7))+list(range(10)),list(range(11))+list(range(6))])
    dense=packed_layout(segments,window_size=4,backend='sdpa')
    flex=packed_layout(segments,window_size=4,backend='flex')
    expected=original(inputs,attention_mask=dense.global_mask,position_ids=positions)
    # YuFormerModel's public API intentionally accepts bool masks only. The
    # TorchTitan SFT adapter invokes its blocks with the typed layout directly.
    def forward(model,layout):
        hidden=model.embed_tokens(inputs)
        for layer in model.layers:hidden=layer(hidden,model.rope_cos,model.rope_sin,layout,positions)
        weight=model.embed_tokens.weight if model.config.tie_word_embeddings else model.lm_head.weight
        return torch.nn.functional.linear(model.final_norm(hidden),weight).float()
    one=forward(a,dense)
    with torch.no_grad():two=forward(b,flex)
    torch.testing.assert_close(one,expected,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(two,one,rtol=2e-5,atol=2e-6)
    weights=torch.randn_like(one);(one*weights).sum().backward();(expected*weights).sum().backward()
    for pa,pb in zip(a.parameters(),original.parameters()):torch.testing.assert_close(pa.grad,pb.grad,rtol=5e-4,atol=2e-5)

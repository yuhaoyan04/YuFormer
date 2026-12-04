from dataclasses import dataclass

from yuformer_ext.model import YuFormerTitanModel
from yuformer_sft.packed_attention import install_packed_attention, packed_layout


class SFTTitanModel(YuFormerTitanModel):
    @dataclass(kw_only=True, slots=True)
    class Config(YuFormerTitanModel.Config):
        packed_backend: str = 'flex'

    def __init__(self,config):
        if config.sdpa_backend!='auto':raise ValueError('SFT uses its own segment-aware attention backend')
        super().__init__(config)
        install_packed_attention(self.core)

    def forward(self,input_ids,*,segment_ids,position_ids):
        if input_ids.shape!=segment_ids.shape or input_ids.shape!=position_ids.shape:
            raise ValueError('packed input/segment/position shapes differ')
        if input_ids.shape[1]>self.model_config.max_seq_len:raise ValueError('SFT input exceeds checkpoint RoPE capacity')
        layout=packed_layout(segment_ids,window_size=self.model_config.window_size,backend=self.titan_config.packed_backend)
        hidden=self.core.embed_tokens(input_ids)
        for layer in self.core.layers:
            hidden=layer(hidden,self.core.rope_cos,self.core.rope_sin,layout,position_ids)
        hidden=self.core.final_norm(hidden)
        return hidden if self._skip_lm_head else self.core.lm_head(hidden)

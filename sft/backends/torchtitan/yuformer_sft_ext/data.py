from dataclasses import dataclass
import json
from pathlib import Path

from torchtitan.components.dataloader import BaseDataLoader
from yuformer_sft.offline_dataset import PackedCursor, PackedDataset, file_sha


class PackedSFTDataLoader(BaseDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        manifest: str = ''
        manifest_sha256: str = ''
        qualification_only: bool = False
        release_manifest: str = ''
        infinite: bool = False

    def __init__(self,config,*,dp_world_size,dp_rank,tokenizer,seq_len,local_batch_size,**kwargs):
        del tokenizer,kwargs
        if file_sha(config.manifest)!=config.manifest_sha256:raise ValueError('packed manifest identity mismatch')
        if not config.qualification_only:
            release=json.loads(Path(config.release_manifest).read_text())
            if release.get('status')!='PASS' or release.get('packed_manifest_sha256')!=config.manifest_sha256:
                raise ValueError('SFT data release is missing/not PASS/different identity')
        dataset=PackedDataset(config.manifest)
        if dataset.manifest['seq_len']!=seq_len:raise ValueError('packed sequence length differs from trainer')
        if config.infinite:raise ValueError('SFT loader is explicitly finite; repeat epochs offline with a new identity')
        self.cursor=PackedCursor(dataset,rank=dp_rank,world_size=dp_world_size,local_batch_size=local_batch_size)

    def __iter__(self):return iter(self.cursor)
    def state_dict(self):return self.cursor.state_dict()
    def load_state_dict(self,state):self.cursor.load_state_dict(state)

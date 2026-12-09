from dataclasses import dataclass
from torchtitan.components.dataloader import BaseDataLoader
from yuformer_sft.offline_dataset import PackedCursor, PackedDataset, file_sha
from yuformer_sft.release_gate import verify_sft_release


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
            verify_sft_release(config.manifest, config.release_manifest,
                               expected_packed_sha256=config.manifest_sha256)
        dataset=PackedDataset(config.manifest)
        if dataset.identity!=config.manifest_sha256:raise ValueError('packed manifest changed after release validation')
        if dataset.manifest['seq_len']!=seq_len:raise ValueError('packed sequence length differs from trainer')
        if config.infinite:raise ValueError('SFT loader is explicitly finite; repeat epochs offline with a new identity')
        self.cursor=PackedCursor(dataset,rank=dp_rank,world_size=dp_world_size,local_batch_size=local_batch_size)

    def __iter__(self):return iter(self.cursor)
    def state_dict(self):return self.cursor.state_dict()
    def load_state_dict(self,state):self.cursor.load_state_dict(state)

"""Verify the SFT evaluation closure uses the current checkout and locked SFT vendor."""
from pathlib import Path

def test_sft_eval_and_producer_import_origins():
    import evaluate_sft_checkpoint as entry
    import yuformer_eval.native_inference as native
    import yuformer_eval.sft_native_inference as sft_native
    import yuformer_eval.sft_dcp_bridge as bridge
    import yuformer_eval.case_prompt_adapter as prompt
    import yuformer_sft_ext.config as config
    import yuformer_sft_ext.runtime as runtime
    import yuformer_sft_ext.sft_producer_binding as producer
    import yuformer_ext.model as backend_model
    import torchtitan.trainer as titan
    root=Path(__file__).resolve().parents[2]
    selected=[(entry,'eval/scripts/evaluate_sft_checkpoint.py'),
        (native,'eval/src/yuformer_eval/native_inference.py'),
        (sft_native,'eval/src/yuformer_eval/sft_native_inference.py'),
        (bridge,'eval/src/yuformer_eval/sft_dcp_bridge.py'),
        (prompt,'eval/src/yuformer_eval/case_prompt_adapter.py'),
        (config,'sft/backends/torchtitan/yuformer_sft_ext/config.py'),
        (runtime,'sft/backends/torchtitan/yuformer_sft_ext/runtime.py'),
        (producer,'sft/backends/torchtitan/yuformer_sft_ext/sft_producer_binding.py'),
        (backend_model,'pretrain/backends/torchtitan/yuformer_ext/model.py'),
        (titan,'data/posttrain-backends/torchtitan-v0.3.0-sft-padding-v1/torchtitan/trainer.py')]
    for module,relative in selected:
        assert Path(module.__file__).resolve()==(root/relative).resolve(), relative

"""Synthetic/source contracts for Infinity's isolated lineage variant. NOT_RUN."""
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
P = REPO / 'sft/src/yuformer_sft/source_lineage.py'
spec = importlib.util.spec_from_file_location('source_lineage_v2_candidate', P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_infinity_gets_wrapper_identity_without_changing_existing_stage_sets():
    baseline = set(m.PIPELINE_FILES)
    assert set(m.STAGE_FILES['source_prepare']) == baseline
    assert set(m.STAGE_FILES['global_merge']) == baseline
    assert m.STAGE_FILES['infinity_source_prepare'] == tuple(sorted(
        baseline | {'sft/scripts/prepare_infinity_addon.py'}))
    assert m.POLICY_IDS['infinity_source_prepare'] == 'yuformer-infinity-source-adaptation-v1'


def test_merge_allowlist_and_entrypoint_use_the_new_typed_stage():
    merge = REPO / 'sft/scripts/merge_posttrain_corpus.py'
    wrapper = REPO / 'sft/scripts/prepare_infinity_addon.py'
    base = REPO / 'sft/scripts/prepare_posttrain_corpus.py'
    assert "'infinity_source_prepare'" in merge.read_text()
    assert "lineage_stage='infinity_source_prepare'" in wrapper.read_text()
    assert 'getattr(args, "lineage_stage", "source_prepare")' in base.read_text()

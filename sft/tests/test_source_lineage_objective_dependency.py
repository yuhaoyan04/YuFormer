from pathlib import Path
import pytest
from yuformer_sft import source_lineage as lineage


@pytest.mark.parametrize('stage', sorted(lineage.STAGE_FILES))
def test_training_reward_classifier_change_stales_all_pipeline_artifacts(tmp_path, stage):
    root = tmp_path / 'known-synthetic-repo'
    paths = set(lineage.STAGE_FILES[stage]) | {lineage.SELF_PATH}
    for relative in paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Path(lineage.__file__).read_bytes() if relative == lineage.SELF_PATH
                         else ('known synthetic source:' + relative).encode())
    binding = lineage.make_binding(root, stage)
    dependency = root / 'rl/src/yuformer_rl/objectives.py'
    # This dependency is indirect: the data producer imports diagnostics,
    # which delegates eligibility to the exact training objective classifier.
    assert dependency.is_file()
    dependency.write_bytes(b'known synthetic changed classifier policy')
    with pytest.raises(lineage.LineageError):
        lineage.validate_binding_current(root, binding, expected_stage=stage)

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('science_benchmark_stage_candidate',ROOT/'tools/run_science_benchmark_stages.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


@pytest.mark.parametrize('fault',['none','nonzero','wrong_status','changed_source','changed_dependency'])
def test_real_cpu_audit_child_requires_complete_dependency_source_and_result(tmp_path,monkeypatch,fault):
    scripts=tmp_path/'sft/scripts';scripts.mkdir(parents=True)
    (scripts/'orchestrate_posttrain_cpu_pipeline.py').write_text('# bounded memory fixture\n')
    tools=tmp_path/'tools';tools.mkdir();(tools/'run_science_benchmark_stages.py').write_text('# bound wrapper fixture\n')
    (tmp_path/'memory.json').write_text('{}');(tmp_path/'guard.json').write_text('{}')
    (tmp_path/'dependency.json').write_text(json.dumps({'status':'READY'}))
    body="import json,os\nfrom pathlib import Path\nassert os.environ['CUDA_VISIBLE_DEVICES']==''\n"
    body+="Path('artifact.json').write_text(json.dumps({'status':'"+('WRONG' if fault=='wrong_status' else 'REVIEW_COMPUTED')+"'}))\n"
    if fault=='changed_source':body+="Path('guard.json').write_text('changed')\n"
    if fault=='changed_dependency':body+="Path('dependency.json').write_text('changed')\n"
    if fault=='nonzero':body+='raise SystemExit(7)\n'
    (tools/'audit_science_benchmark_overlaps.py').write_text(body)
    config={'status_scope':'CANDIDATES_ONLY_NO_PACK_OR_GPU_RELEASE','memory_policy_config':'memory.json',
        'bound_files':['guard.json','tools/run_science_benchmark_stages.py'],
        'stages':[{'name':'audit','script':'audit_science_benchmark_overlaps.py','args':[],
            'artifact':'artifact.json','expected':'REVIEW_COMPUTED','dependencies':[{'path':'dependency.json','expected':'READY'}]}]}
    path=tmp_path/'config.json';path.write_text(json.dumps(config))
    monkeypatch.setattr(m.controller.memory_policy,'headroom',lambda c:{'admitted':True})
    monkeypatch.setenv('YUFORMER_POSTTRAIN_DATA_DEPS',str(tmp_path));monkeypatch.setenv('YUFORMER_POSTTRAIN_SCRATCH',str(tmp_path/'local'))
    args=argparse.Namespace(config=path,state=tmp_path/'state')
    if fault=='none':
        m.run(args,root=tmp_path);value=json.loads((args.state/'controller_status.json').read_text())
        assert value['stages']['audit']['status']=='PASS_CANDIDATE_STAGE'
    else:
        with pytest.raises((ValueError,RuntimeError)):m.run(args,root=tmp_path)
        assert json.loads((args.state/'controller_status.json').read_text())['status']=='FAIL_CPU_CANDIDATE_CONTROLLER_NO_RELEASE'


def test_wrapper_does_not_mutate_original_controller_module_or_allow_training(tmp_path):
    spec=importlib.util.spec_from_file_location('untouched_original_stage_controller',ROOT/'tools/run_posttrain_candidate_stages.py')
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    assert original.TOOLS_ALLOWED=={'review_science_cross_source.py'}
    assert original.ALLOWED=={'merge_posttrain_corpus.py','curate_posttrain_dataset.py','audit_curated_candidates.py'}
    path=tmp_path/'bad.json';path.write_text(json.dumps({'bound_files':['tools/run_science_benchmark_stages.py'],
        'stages':[{'script':'launch_torchtitan_sft.py'}]}))
    with pytest.raises(ValueError,match='only source-bound'):
        m.run(argparse.Namespace(config=path,state=tmp_path/'state'),root=tmp_path)

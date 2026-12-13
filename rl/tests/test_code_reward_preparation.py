import importlib.util
import json
from pathlib import Path


spec=importlib.util.spec_from_file_location('code_prep',Path(__file__).resolve().parents[1]/'scripts/prepare_code_rewards.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_actual_code_calibration_checks_gold_negative_controls_and_upstream_holdout():
    asset={'source_id':'apps_train','repo':'codeparrot/apps','revision':'a'*40,
        'file':'train.jsonl','actual_sha256':'b'*64,'license':'MIT'}
    raw={'question':'Add the two input integers.', 'starter_code':'',
        'solutions':json.dumps(['a,b=map(int,input().split());print(a+b)']),
        'input_output':json.dumps({'inputs':['2 3','3 9','-2 9'],'outputs':['5','12','7']})}
    record,bundle=module.calibrate((asset,0,raw))
    assert record['metadata']['quality']['decision']=='candidate', record['metadata']
    assert record['metadata']['reward_contract']['calibration']['status']=='PASS_GOLD_AND_THREE_NEGATIVE_CONTROLS'
    assert 'print(a+b)' not in record['messages'][0]['content']
    asset['source_id']='taco_train'
    assert module.calibrate((asset,0,raw))[0]['metadata']['quality']['decision']=='candidate'
    asset['source_id']='apps_train'
    raw['solutions']=json.dumps(['print(5)'])
    assert module.calibrate((asset,1,raw))[0]['metadata']['quality']['decision']=='review'
    asset.update(source_id='mbpp_train',file='full/validation-000.parquet')
    raw={'text':'Add two Python integers.', 'code':'def add(a,b): return a+b',
        'test_list':['assert add(2,3)==5','assert add(3,9)==12','assert add(-2,9)==7']}
    record,_=module.calibrate((asset,0,raw))
    assert record['metadata']['quality']['decision']=='review', record['metadata']
    assert record['split']=='test'
    calibration=record['metadata']['reward_contract']['calibration']
    assert calibration['gold_trials'][0]['status']=='GRADER_BLOCKED'
    assert calibration['gold_trials'][0]['reward'] is None

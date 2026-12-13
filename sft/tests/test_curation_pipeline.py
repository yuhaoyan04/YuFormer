import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from test_global_corpus import record
from lineage_test_fixtures import write_bound_status
from test_materializer_cli import write_tokenizer


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def test_full_curation_keeps_rl_after_quarantining_sft_alias_and_protects_heldout(tmp_path):
    root=Path(__file__).resolve().parents[2]
    tokenizer=tmp_path/'tokenizer.json';write_tokenizer(tokenizer)
    body='A boat travels 34 kilometers upstream and 21 kilometers downstream. Determine its mean speed.'
    rl=record(body,source='rl_pool',use='rl_math');rl['metadata']['reward_contract']={'grader':'strict_integer_final_v1','ground_truth':'34'}
    alias=record(body,source='smoltalk')
    train=record('Explain how binary search locates an element in a sorted array.',source='smoltalk')
    holdout=record('Describe the steps of ordinary gradient descent for a convex function.',source='smoltalk',split='test')
    variant=record('Describe the steps  of ordinary gradient descent for a convex function.',source='smoltalk')
    for r in [alias,train,holdout,variant]:r['metadata']['assistant_target_tokens']=4
    pool=tmp_path/'global';pool.mkdir();data=pool/'records.jsonl'
    rows=[rl,alias,train,holdout,variant];data.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    merge_raw=data.read_bytes()
    write_bound_status(pool/'merge_status.json',root,
        {'status':'GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE',
         'tokenizer_sha256':digest(tokenizer),
         'outputs':{'all':{'file':data.name,'sha256':digest(data),'rows':len(rows)}}},
        'global_merge',inputs={'synthetic_merged_rows':merge_raw,
                               'tokenizer':tokenizer.read_bytes()})
    roster=tmp_path/'roster';roster.mkdir();path=roster/'refs.jsonl';path.write_text(json.dumps(rl)+'\n')
    roster_raw=path.read_bytes()
    write_bound_status(roster/'reservation_status.json',root,
        {'status':'PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE',
         'output':{'file':path.name,'sha256':digest(path)}},
        'question_reservation',inputs={'synthetic_roster':roster_raw})
    config={'seed':17,'global_pool':'global','reservation_roster':'roster','all_benchmarks':[],
        'code_reward_sources':[],'tokenizer':str(tokenizer),'source_priority':{'smoltalk':1},
        'sft_train_source_caps':{'smoltalk':10},'rl_prompt_token_cap':4096,
        'max_sft_context_tokens':32768,'short_sft_context_tokens':8192,
        'heldout_max_per_source_stage_split':10,'rows_per_shard':2,'scope':'Synthetic curation integration fixture only.'}
    config_path=tmp_path/'config.json';config_path.write_text(json.dumps(config))
    out=tmp_path/'out'
    result=subprocess.run([sys.executable,str(root/'sft/scripts/curate_posttrain_dataset.py'),
        '--config',str(config_path),'--out',str(out),'--scratch',str(tmp_path/'scratch')],
        env={**os.environ,'YUFORMER_ROOT':str(tmp_path),'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout[-2000:]+result.stderr[-3000:]
    status=json.loads((out/'curation_status.json').read_text())
    assert status['counts']['selected_rl_train']==1
    assert status['counts']['selected_sft_train']==1
    assert status['counts']['selected_sft_test']==1
    for path in out.glob('sft/8k/train/*/part-*.jsonl'):
        for line in path.read_text().splitlines():
            row=json.loads(line);assert row['messages'][0]['content']==train['messages'][0]['content']
            assert len(row['metadata']['curation']['shuffle_key'])==64

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from tokenizers import Tokenizer
from yuformer_sft.governance import adapt
from yuformer_sft.packing import encode_chat
from lineage_test_fixtures import write_bound_status


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def test_actual_v2_schema_full_candidate_audit_and_promotion_boundaries(tmp_path):
    root=Path(__file__).resolve().parents[2];token_path=root/'tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json'
    tokenizer=Tokenizer.from_file(str(token_path))
    asset={'source_id':'smoltalk','repo':'test/synthetic','revision':'a'*40,'file':'train-0.parquet',
        'license':'Apache-2.0','use':'sft','sha256':'b'*64}
    record=adapt({'messages':[{'role':'user','content':'Explain how a binary search locates an element in a sorted array.'},
        {'role':'assistant','content':'Repeatedly compare the middle element and keep the half that can contain the target.'}]},asset,0)
    record['split']='train';encoded=encode_chat(record['messages'],tokenizer)
    record['metadata'].update(token_count=len(encoded.input_ids),assistant_target_tokens=sum(t!=-100 for t in encoded.labels[1:]),length_bucket='le8k')
    pool=tmp_path/'global';pool.mkdir();data=pool/'records.jsonl';data.write_text(json.dumps(record)+'\n')
    merge_raw=data.read_bytes()
    write_bound_status(pool/'merge_status.json',root,
        {'status':'GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE',
         'tokenizer_sha256':sha(token_path),
         'outputs':{'all':{'file':data.name,'sha256':sha(data),'rows':1}}},
        'global_merge',inputs={'synthetic_merged_rows':merge_raw,'tokenizer':token_path.read_bytes()})
    roster=tmp_path/'roster';roster.mkdir();reference=roster/'refs.jsonl';reference.write_text('')
    roster_raw=reference.read_bytes()
    write_bound_status(roster/'reservation_status.json',root,
        {'status':'PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE',
         'output':{'file':reference.name,'sha256':sha(reference)}},
        'question_reservation',inputs={'synthetic_roster':roster_raw})
    config={'seed':17,'global_pool':'global','reservation_roster':'roster','all_benchmarks':[],
        'code_reward_sources':[],'tokenizer':str(token_path),'source_priority':{'smoltalk':1},'sft_train_source_caps':{'smoltalk':10},
        'rl_prompt_token_cap':4096,'max_sft_context_tokens':32768,'short_sft_context_tokens':8192,
        'heldout_max_per_source_stage_split':10,'rows_per_shard':2,'scope':'Synthetic schema/audit integration fixture only.'}
    path=tmp_path/'config.json';path.write_text(json.dumps(config));out=tmp_path/'curated'
    env={**os.environ,'YUFORMER_ROOT':str(tmp_path),'CUDA_VISIBLE_DEVICES':''}
    curate=subprocess.run([sys.executable,str(root/'sft/scripts/curate_posttrain_dataset.py'),'--config',str(path),
        '--out',str(out),'--scratch',str(tmp_path/'selection-scratch')],env=env,capture_output=True,text=True,timeout=60)
    assert curate.returncode==0,curate.stdout[-1000:]+curate.stderr[-2000:]
    command=[sys.executable,str(root/'sft/scripts/audit_curated_candidates.py'),'--corpus',str(out),'--roster',str(roster),
        '--schema',str(root/'sft/schemas/posttrain_curated.schema.json'),'--tokenizer',str(token_path),
        '--scratch',str(tmp_path/'audit-scratch'),'--out',str(tmp_path/'audit.json'),
        '--expected-lineage-stage','curation']
    result=subprocess.run(command,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout[-1000:]+result.stderr[-2000:]
    audit=json.loads((tmp_path/'audit.json').read_text())
    assert audit['status']=='PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
    assert audit['counts']['sft.train']==1
    assert audit['candidate_lineage_stage']=='curation'
    assert audit['curation_status_sha256']==sha(out/'curation_status.json')
    assert audit['reservation_roster_status_sha256']==sha(roster/'reservation_status.json')
    assert audit['lineage']['stage']=='candidate_audit'
    assert set(audit['remaining_gates']) >= {'semantic/content and broader near-duplicate review',
        'packed stream qualification','full-size GPU parity/throughput/native SIGKILL resume'}

    wrong_stage_out=tmp_path/'wrong-stage-audit.json'
    wrong_stage=subprocess.run([sys.executable,str(root/'sft/scripts/audit_curated_candidates.py'),
        '--corpus',str(out),'--roster',str(roster),
        '--schema',str(root/'sft/schemas/posttrain_curated.schema.json'),'--tokenizer',str(token_path),
        '--scratch',str(tmp_path/'wrong-stage-scratch'),'--out',str(wrong_stage_out),
        '--expected-lineage-stage','scoped_candidate'],env=env,capture_output=True,text=True,timeout=60)
    assert wrong_stage.returncode!=0,wrong_stage.stdout[-1000:]+wrong_stage.stderr[-2000:]
    assert not wrong_stage_out.exists()

from pathlib import Path
from types import SimpleNamespace
import sys,hashlib
RL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ROOT / "experiments" / "native_online_diagnostic"))
from yuformer_rl.online_training import NativeRolloutWorker,reward_callable_identity
from yuformer_rl.durable_rollouts import canonical
from yuformer_rl_ext.rl_online_gpu_rankzero_callbacks import reward_function,prompt_resolver,PROMPT

def test_actual_native_worker_calls_reward_with_leased_spec_mapping():
 w=object.__new__(NativeRolloutWorker)
 head=SimpleNamespace(digest='a'*64,policy_revision=0,actor_weight_sha256='b'*64,journal_epoch=0,sampler_contract_sha256='c'*64,model_config_sha256='e'*64,trainer_incarnation='i')
 members=[SimpleNamespace(member_index=i,response_ids=(v,0),behavior_logprobs=(-1.,-2.),action_mask=(True,True),terminated=True,truncated=False) for i,v in enumerate([4,5])]
 w.journal_head=head;w.journal_binding=object();w.journal_sampler=SimpleNamespace(generate_group=lambda **kwargs:SimpleNamespace(members=members));w.group_size=2;w.max_new_tokens=2;w.eos=0
 spec={'task_id':'t','prompt_id':'tiny-prompt-abi','prompt_token_sha256':hashlib.sha256(canonical(list(PROMPT))).hexdigest(),'policy_head_sha256':head.digest,'policy_version':0,'weight_sha256':head.actor_weight_sha256,'journal_epoch':0,'sampler_contract_sha256':head.sampler_contract_sha256,'dispatch_contract_sha256':'d'*64,'group_size':2,'max_new_tokens':2,'action_token_budget':4,'seed':7}
 journal=SimpleNamespace(schema_version=4,config={'dispatch_contract_sha256':'d'*64,'reward_contract_sha256':'f'*64})
 rows,state=w._sample_journal_lease(journal,{'spec':spec},prompt_resolver,reward_function)
 assert [x.reward for x in rows]==[0.,1.] and state['member_action_counts']==[2,2]
 assert reward_callable_identity(reward_function) is not None

def test_reward_rejects_legacy_string_and_malformed_task_or_response():
 import pytest
 for spec,ids,ended in [('tiny-prompt-old',(5,0),True),({'prompt_id':'wrong'},(5,0),True),({'prompt_id':'tiny-prompt-x'},(),True),({'prompt_id':'tiny-prompt-x'},(True,0),True),({'prompt_id':'tiny-prompt-x'},(5,0),1)]:
  with pytest.raises(ValueError):reward_function(spec,ids,ended)

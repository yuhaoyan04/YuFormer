"""Source-derived producer-interface regressions. Draft; author did not run it."""
import ast
import copy
import importlib.util
from pathlib import Path

import pytest

BASE=Path(__file__).resolve().parents[2]
CANDIDATE=BASE
ORIGINAL=BASE
spec=importlib.util.spec_from_file_location('candidate_dag_interface',CANDIDATE/'tools/posttrain_data_dag_controller.py')
controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)

# These are exact observed producer source shapes, not arbitrary mock-success
# payloads for child processes. Infinity's final marker delegates to base.main.
PRODUCERS={
 'source_prepare':('sft/scripts/prepare_posttrain_corpus.py',False),
 'infinity_source_prepare':('sft/scripts/prepare_posttrain_corpus.py',False),
 'question_reservation':('sft/scripts/build_question_reservations.py',False),
 'global_merge':('sft/scripts/merge_posttrain_corpus.py',False),
 'provisional_curation':('sft/scripts/curate_posttrain_dataset.py',False),
 'candidate_audit':('sft/scripts/audit_curated_candidates.py',False),
 'benchmark_audit':('tools/audit_curated_all_benchmarks.py',True),
 'component_review':('tools/review_posttrain_components.py',False),
 'family_ledger':('tools/build_posttrain_family_review_ledger.py',True),
 'family_curation':('tools/curate_posttrain_with_family_policy.py',False),
 'final_candidate_audit':('sft/scripts/audit_curated_candidates.py',False),
}


def constants(tree):
 return {target.id:node.value.value for node in tree.body if isinstance(node,ast.Assign)
         and isinstance(node.value,ast.Constant) for target in node.targets if isinstance(target,ast.Name)}


def final_shape(kind):
 relative,_=PRODUCERS[kind]
 path=(CANDIDATE/relative if (CANDIDATE/relative).exists() else ORIGINAL/relative)
 tree=ast.parse(path.read_bytes());names=constants(tree);expected=controller.STAGE_STATUS[kind]
 matches=[]
 for node in ast.walk(tree):
  fields=None
  if isinstance(node,ast.Dict):
   fields={key.value:value for key,value in zip(node.keys,node.values) if isinstance(key,ast.Constant)}
  elif isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='update':
   fields={item.arg:item.value for item in node.keywords}
  if fields is None or 'status'not in fields:continue
  status=fields['status']
  def scalar_choices(expression):
   if isinstance(expression,ast.Constant):return [expression.value]
   if isinstance(expression,ast.Name):return [names[expression.id]] if expression.id in names else []
   if isinstance(expression,ast.IfExp):return scalar_choices(expression.body)+scalar_choices(expression.orelse)
   return []
  if expected in scalar_choices(status):
   result={'status':expected}
   for key in ('final_data_release_issued','semantic_release'):
    if key in fields:
     assert isinstance(fields[key],ast.Constant)
     result[key]=fields[key].value
   matches.append(result)
 assert matches,('real producer final status literal not found',kind,path)
 return matches[-1]


@pytest.mark.parametrize('kind',sorted(PRODUCERS))
def test_exact_real_producer_final_status_shapes_are_accepted(kind):
 marker=final_shape(kind)
 assert controller._accept_candidate_marker(marker,kind)


@pytest.mark.parametrize('kind',['source_prepare','infinity_source_prepare'])
def test_actual_partial_shard_marker_is_not_full_source_completion(kind):
 tree=ast.parse((CANDIDATE/'sft/scripts/prepare_posttrain_corpus.py').read_bytes())
 shard_tree=ast.parse((CANDIDATE/'sft/src/yuformer_sft/asset_shards.py').read_bytes())
 shard_status=constants(shard_tree)['SHARD_STATUS']
 assert any(isinstance(node,ast.IfExp) and any(isinstance(branch,ast.Name) and branch.id=='SHARD_STATUS' for branch in (node.body,node.orelse)) for node in ast.walk(tree))
 assert shard_status!=controller.STAGE_STATUS[kind]
 assert controller._accept_candidate_marker({'status':shard_status},kind) is False


@pytest.mark.parametrize('key',['final_data_release_issued','semantic_release'])
@pytest.mark.parametrize('value',[None,True,0,1,'False',[],{}])
def test_present_release_claim_must_be_exact_false(key,value):
 marker=final_shape('source_prepare');marker[key]=value
 assert controller._accept_candidate_marker(marker,'source_prepare') is False


def test_absent_flags_do_not_make_unknown_or_other_stage_status_acceptable():
 assert not controller._accept_candidate_marker({'status':'PASS'},'source_prepare')
 assert not controller._accept_candidate_marker(final_shape('family_ledger'),'source_prepare')
 assert not controller._accept_candidate_marker({'status':'BUILDING_STRUCTURAL_CANDIDATE'},'source_prepare')


def stage(kind):
 names=['acquisition','tokenizer','config','catalog','corpus','contract','roster','schema',
        'audit','graph','memory_config','science','canonical','benchmark','selected_benchmark',
        'curated','components','previous_ledger','manual_overlay','manual_profile']
 inputs={key:{'path':'/synthetic/'+key,'kind':'source_directory'}for key in names}
 for key in ('audit','contract','selected_benchmark'):
  inputs[key]={'path':'/synthetic/'+key,'kind':'dependency_output','producer_stage':'unused'}
 return {'kind':kind,'inputs':inputs,'output_root':'/synthetic/out','scratch_root':'/synthetic/scratch',
         'source_id':'synthetic_source','subset':'7M_core',
         'lineage_stage':'family_curation' if kind=='final_candidate_audit'else 'curation',
         'previous_status_sha256':'a'*64,'previous_controller_sha256':'b'*64,'manual_profile_sha256':'c'*64}


def cli_flags(path):
 tree=ast.parse(path.read_bytes());result=set()
 def value(node,environment):
  if isinstance(node,ast.Constant):return node.value
  if isinstance(node,ast.Name):return environment.get(node.id)
  if isinstance(node,ast.BinOp)and isinstance(node.op,ast.Add):
   left,right=value(node.left,environment),value(node.right,environment)
   return left+right if isinstance(left,str)and isinstance(right,str)else None
  return None
 def walk(node,environment):
  if isinstance(node,ast.For)and isinstance(node.target,ast.Name)and isinstance(node.iter,(ast.Tuple,ast.List)):
   for item in node.iter.elts:
    child=dict(environment);child[node.target.id]=value(item,environment)
    for statement in node.body:walk(statement,child)
   return
  if isinstance(node,ast.Call)and isinstance(node.func,ast.Attribute)and node.func.attr=='add_argument':
   for argument in node.args:
    item=value(argument,environment)
    if isinstance(item,str)and item.startswith('--'):result.add(item)
  for child in ast.iter_child_nodes(node):walk(child,environment)
 walk(tree,{})
 return result


@pytest.mark.parametrize('kind',sorted(PRODUCERS))
def test_controller_argv_flags_exist_in_actual_current_producer_parser(kind):
 call=controller._argv(stage(kind),'/synthetic/root','/synthetic/python')
 relative=controller.SCRIPTS[kind][0]
 path=CANDIDATE/relative
 if not path.exists():path=ORIGINAL/relative
 allowed=cli_flags(path)
 assert set(token for token in call[2:]if token.startswith('--')).issubset(allowed)


@pytest.mark.parametrize('kind,key',[('component_review','--audit'),('family_ledger','--audit'),('benchmark_audit','--contract')])
def test_directory_dependency_is_converted_to_exact_audit_marker_for_file_arguments(kind,key):
 call=controller._argv(stage(kind),'/synthetic/root','/synthetic/python')
 assert call[call.index(key)+1].endswith('/audit_status.json')


def test_family_ledger_receives_science_and_selected_reviews_as_distinct_inputs():
 call=controller._argv(stage('family_ledger'),'/synthetic/root','/synthetic/python')
 assert call[call.index('--benchmark')+1]=='/synthetic/benchmark'
 assert call[call.index('--selected-benchmark')+1]=='/synthetic/selected_benchmark'
 assert '--candidate-lineage-parent' in controller._argv(stage('benchmark_audit'),'/synthetic/root','/synthetic/python')


def test_final_audit_invocation_names_actual_family_curation_stage():
 call=controller._argv(stage('final_candidate_audit'),'/synthetic/root','/synthetic/python')
 assert call[call.index('--expected-lineage-stage')+1]=='family_curation'


def test_infinity_reservation_keeps_actual_current_closure_validation():
 tree=ast.parse((CANDIDATE/'sft/scripts/build_question_reservations.py').read_bytes())
 allowed=[node for node in ast.walk(tree)if isinstance(node,ast.Tuple)
          and any(isinstance(v,ast.Constant)and v.value=='infinity_source_prepare'for v in node.elts)]
 assert any({v.value for v in node.elts if isinstance(v,ast.Constant)}==
            {'source_prepare','rl_source_prepare','infinity_source_prepare'}for node in allowed)
 assert any(isinstance(node,ast.Call)and isinstance(node.func,ast.Name)and node.func.id=='validate_embedded'
            and any(k.arg=='expected_stage'and isinstance(k.value,ast.Name)and k.value.id=='expected_stage'for k in node.keywords)
            for node in ast.walk(tree))


def selected_validator():
 tree=ast.parse((CANDIDATE/'tools/build_posttrain_family_review_ledger.py').read_bytes())
 node=next(item for item in tree.body if isinstance(item,ast.FunctionDef)and item.name=='validate_selected_benchmark_parent')
 sources={'gsm8k_eval','math500_eval','humaneval_eval','ifeval_eval','ceval_eval','cmmlu_eval','hellaswag_eval',
          'arc_eval','apps_eval','mbpp_eval','taco_eval','mmlu_eval','mmlu_pro_eval','gpqa_eval','hle_eval'}
 namespace={'BENCHMARK_SOURCES':sources}
 # This is the exact production pure function body, not a fake implementation.
 exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual-selected-parent-validator>','exec'),namespace)
 return namespace['validate_selected_benchmark_parent'],sources


def selected_fixture():
 validate,sources=selected_validator()
 curated={'tokenizer_sha256':'t'*64,'lineage':{'binding_sha256':'c'*64}}
 audit={'counts':{'rows':12},'lineage':{'binding_sha256':'a'*64}}
 selected={'status':'ALL_DECLARED_BENCHMARK_SELECTED_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE',
 'reference_counts':{source:1 for source in sources},'final_data_release_issued':False,'semantic_release':False,
 'counts':{'records':12,'review_required':0},'selected_pool_parent':{
 'schema':'yuformer-selected-benchmark-parent-v1','proof_kind':'CURRENT_CURATION_AND_CANDIDATE_AUDIT_LINEAGE',
 'curation_status_sha256':'csha','candidate_audit_sha256':'asha','tokenizer_sha256':'t'*64,'rows':12,
 'curation_lineage_sha256':'c'*64,'candidate_audit_lineage_sha256':'a'*64}}
 return validate,selected,curated,audit


def test_exact_bound_selected_review_is_accepted_by_real_pure_validator():
 validate,selected,curated,audit=selected_fixture()
 assert validate(selected,curated,audit,curated_sha='csha',audit_sha='asha')


@pytest.mark.parametrize('key,value',[('curation_status_sha256','other'),('candidate_audit_sha256','other'),
 ('tokenizer_sha256','other'),('rows',11),('curation_lineage_sha256','other'),('candidate_audit_lineage_sha256','other')])
def test_wrong_actual_selected_pool_identity_is_rejected(key,value):
 validate,selected,curated,audit=selected_fixture();selected['selected_pool_parent'][key]=value
 with pytest.raises(ValueError):validate(selected,curated,audit,curated_sha='csha',audit_sha='asha')


@pytest.mark.parametrize('reviews',[1,True,None])
def test_unmapped_selected_review_or_invalid_count_blocks_family_ledger(reviews):
 validate,selected,curated,audit=selected_fixture();selected['counts']['review_required']=reviews
 with pytest.raises(ValueError,match='explicit family overlay'):
  validate(selected,curated,audit,curated_sha='csha',audit_sha='asha')


def test_science_review_status_cannot_be_relabeled_as_selected_review():
 validate,selected,curated,audit=selected_fixture()
 selected['status']='ALL_DECLARED_BENCHMARK_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE'
 with pytest.raises(ValueError,match='actual selected-pool'):
  validate(selected,curated,audit,curated_sha='csha',audit_sha='asha')

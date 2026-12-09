"""Metadata-only current CPU/source binding; explicitly retained RL/data dates."""
import hashlib,importlib.util,json,os,sys
from pathlib import Path
from datetime import datetime,timezone
r=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');os.chdir(r);os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)));sys.path.insert(0,str(r))
from tools.export_parallel_posttrain_progress import verify_source_pins

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('guard',r/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
m=g.headroom(read(r/'sft/configs/posttrain_cpu_pipeline_v2.json'));assert m['admitted']and m['raw_headroom_bytes']>=17<<30
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('OMP_NUM_THREADS')=='1'
controller_path=r/'data/posttrain/qualifications/sft-target-guard-20261209-v41/controller_status.json';c=read(controller_path)
assert c['status']=='PASS_CURRENT_SFT_TARGET_GUARD_CPU_WITH_REUSED_RL_OWN_DEPENDENCIES_NOT_TRAINING_RELEASE'and c['returncode']==0
verify_source_pins(r,c['source_pins'],'current41 CPU/SFT/RL')
assert len(c['stages'])==2
for stage in c['stages'].values():assert stage['returncode']==0 and stage['lingering_owned_descendants']==[] and sha(stage['log'])==stage['log_sha256']
core_path=Path(c['core_qualification']);core=read(core_path);assert sha(core_path)==c['core_qualification_sha256'] and core['source_pins']==c['source_pins'] and core['passed']==479 and core['included_subtests']==7
retained=[]
for ref in c['reused_rl_measurements']:
 p=r/ref['path'];v=read(p);assert sha(p)==ref['sha256'] and v['checked_at']==ref['original_checked_at'];verify_source_pins(r,v['source_pins'],ref['path'])
 retained.append({'path':ref['path'],'sha256':sha(p),'status':v['status'],'original_checked_at':v['checked_at'],'execution_kind':ref['execution_kind']})
assert len(retained)==5
reuse=r/c['rl_dependency_recheck']['path'];assert sha(reuse)==c['rl_dependency_recheck']['sha256']
native=[]
for ref in c['native_current_reports']:
 p=r/ref['path'];v=read(p);assert sha(p)==ref['sha256'] and v['source_pins']==core['source_pins'] and v['qualifying_full_suite_sha256']==sha(core_path);assert sha(v['qualification_report_origin'])==v['actual_report_sha256'];native.append({'path':ref['path'],'sha256':sha(p),'status':v['status'],'checked_at':v['checked_at'],'collected_at':v['collected_at'],'actual_raw_sha256':v['actual_report_sha256']})
targeted=r/c['targeted_receipt']['path'];v=read(targeted);assert sha(targeted)==c['targeted_receipt']['sha256'] and v['passed']==8
report_control=r/'data/posttrain/qualifications/parallel-report-20261209-v11/controller_status.json';rc=read(report_control);assert rc['actual_tests_run']==32 and rc['returncode']==0;verify_source_pins(r,rc['source_pins'],'unchanged report-tool controls')
ultraif_receipt=r/'data/raw/posttrain_research_20261209/review/ultraif/attempt-20261209-v37/ultraif-v2.status.json';u=read(ultraif_receipt)
for field in ['adapter_source','data_contract_source','publication_source']:
 item=u[field];assert sha(item['path'])==item['sha256']
seek_receipt=Path('/opt/yuformer-build/posttrain_semantic_probe_20261209_v4.receipt.json');seek=read(seek_receipt)
assert seek['input']['sha256']==u['review_output']['sha256'] and seek['input']['rows']==u['counts']['review_rows']
p=Path(seek['input']['path']);s=p.stat();identity={'device':s.st_dev,'inode':s.st_ino,'size_bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'ctime_ns':s.st_ctime_ns};assert seek['input']['stat_after']['path']==identity==seek['input']['stat_after']['fd']
toolace_recheck=r/'data/posttrain/qualifications/parallel-data-qualified-20261209-v37/toolace-v2-existing-output-recheck.json';t=read(toolace_recheck);verify_source_pins(r,t['source_pins'],'retained ToolACE adapter')
p=Path(t['output']['path']);s=p.stat();assert {k:getattr(s,k)for k in ['st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns']}==t['output']['stat_after']
canary_controller=Path('/opt/yuformer-build/sft-trainer-method-canary-20261209-v6/controller_status.json');cc=read(canary_controller)
assert cc['returncode']==0 and cc['actual_child_returncode']==0 and not cc['lingering_owned_descendants']
assert sha(cc['log'])==cc['log_sha256'];verify_source_pins(r,cc['source_pins'],'actual inherited TT method CPU canary')
canary=Path(cc['receipt']);cv=read(canary);assert sha(canary)==cc['receipt_sha256'] and cv['script_sha256']==cc['script_sha256']
for group in ['repo_source_pins','installed_torchtitan_source_pins']:verify_source_pins(r,cv[group],group)
for rank in cv['nonempty_two_rank_receipts']:
 assert rank['actual_tt_denominators_per_microbatch']==[6,6] and rank['clip_calls']==1 and rank['adam_step_values']==[1]
for rank in range(2):
 z=read(canary.parent/f'all_empty_observation.rank{rank}.json');assert z['parameters_unchanged'] and z['scheduler_unchanged'] and z['observed_global_denominators']==[] and 'positive global assistant targets'in z['exception']
snapshot={'schema_version':4,'bundle_type':'component_status_snapshot','generated_at':datetime.now(timezone.utc).isoformat(),'status':c['status'],
 'core_cpu_suite':{'path':str(core_path.relative_to(r)),'sha256':sha(core_path),'passed':core['passed'],'included_subtests':core['included_subtests'],'duration_seconds':core['duration_seconds'],'checked_at':core['checked_at'],'scope':core['scope']},
 'controller':{'path':str(controller_path.relative_to(r)),'sha256':sha(controller_path),'source_pins':c['source_pins'],'stages':c['stages']},
 'fresh_native_current_source':native,'targeted_pack_gate':{'path':str(targeted.relative_to(r)),'sha256':sha(targeted),'passed':8,'included_in_full_suite':True},
 'retained_rl_experiments_and_driver':retained,'rl_dependency_recheck':{'path':str(reuse.relative_to(r)),'sha256':sha(reuse),'new_experiments_run':False},
 'unchanged_report_tool_controls':{'path':str(report_control.relative_to(r)),'sha256':sha(report_control),'passed':32,'original_real_export_scope':'v37 only; this separately generated component snapshot does not relabel that export as a fresh v41 schema3 bundle'},
 'retained_data_review':{'scope':'Original v37 conversion dates retained. Own adapter/contract/publisher source hashes match current; final output identity matches later full-stream seek-index receipt. No re-normalization or new train release.','ultraif_receipt':{'path':str(ultraif_receipt.relative_to(r)),'sha256':sha(ultraif_receipt),'original_checked_at':u['checked_at'],'counts':u['counts'],'output':u['review_output']},'ultraif_later_full_stream_receipt_sha256':sha(seek_receipt),'toolace_recheck':{'path':str(toolace_recheck.relative_to(r)),'sha256':sha(toolace_recheck),'original_checked_at':t['checked_at']}},
 'fresh_trainer_method_cpu_canary':{'controller_path':str(canary_controller),'controller_sha256':sha(canary_controller),'receipt_path':str(canary),'receipt_sha256':sha(canary),'actual_child_returncode':0,'scope':cv['scope'],'two_rank_measurements':cv['nonempty_two_rank_receipts'],'empty_update':cv['all_empty_observation']},
 'quality_findings':{'identity_shadow_summary':'report/metrics/posttrain_identity_shadow_summary_20261209.json','targeted_context_review':'sft/docs/ULTRAIF_TARGETED_CONTEXT_REVIEW_20261209.md','known_positive_supervision_blockers':'sft/configs/isolated_research_review_blockers_20261209_v1.json','model_error_rate_estimated':False,'independent_registry_gate_wired':False},
 'evaluation_reference':{'manifest':'eval/configs/multi_if_reference_20261209_v1.json','scope':'pinned public assets/schema/family-hash reference only; no evaluator/model run, no V5 contamination clearance'},
 'producer':{'path':str(Path(__file__).resolve()),'sha256':sha(__file__),'memory_admission':m},
 'remaining_gates':['final source/data recipe and semantic quality release; independent blocker registry release integration','full production Trainer constructor/FSDP2 GPU canary','complete PT/context/capability/resource handoff','GPU batching/weight transport/cache and bounded async qualification','frozen C0/C1/C2 capability protocol and actual paired results']}
metrics=r/'report/metrics/posttrain_parallel_integration_20261209_v41.json';report=r/'report/POSTTRAIN_PREPARATION_STATUS_20261209_v41.md';assert not metrics.exists() and not report.exists()
body=f'''# 后训练准备状态：SFT 全空目标更新修复与真实 TT 方法体资格

当前完整 SFT/RL CPU suite：**{core['passed']} passed、{core['included_subtests']} subtests，{core['duration_seconds']} 秒**，实际检查于 {core['checked_at']}。其中 SFT 全局目标守卫定向 8 项与 full 重叠，不相加；新双 CPU rank 的 native-v10 是该 full-suite 实际 artifact，保留原测量日期。完整套件还包含独立的真实 TT 方法体补测之外的常规 CPU controls；两种证据分别绑定，不能据此宣称生产构造/FSDP2/NCCL 或 GPU 资格。

新增真实 TT 方法体补测暴露并修复了全局0 targets边界：原 SFT adapter 委托的 stock TT step 在两rank都全ignore时仍无异常、改参数、scheduler0→1。canonical packer原本阻止整批全padding，但运行时也需独立拦截。SFT adapter现在每update重置守卫，在首个forward/backward前检查 TT 已SUM-reduce的全局assistant targets，只做一次scalar同步；实际GPU性能影响待canary测量，未改活跃PT源码。guard的8项unit控制与full有重叠，其中reset控制是生命周期fixture，不冒充数值训练资格。

单独的真实方法体CPU canary已actual0：调用SFT adapter→真正TT train_step/forward body、真实tiny模型/ChunkedCE/GuardedAdamW/scheduler；使用DDP no_sync本地累计并在真正TT clip边界显式SUM，仅建模FSDP的SUM算术，不验证实际FSDP collective。两个rank的全局分母均6，preclip对serial最大差2.98e-8、参数差7.45e-9，clip一次、Adam step1。全空批次在body前拒绝，两个rank参数和scheduler都不变。手工属性与no-op checkpoint wait明确不覆盖生产构造、dataloader/release、checkpoint恢复、FSDP2/NCCL或GPU。

初始canary的scheduler class/module误接、DDP对chunked/tied head重复ready，以及helper过宽v4→v5替换误改baseline v40→v50均保留失败；未通过放宽数值/结束条件掩盖问题。真实全空更新反例另有两个rank原始scalar回执；修复后使用新目录重新运行。

SFT packer 现在仅接受 canonical schema 的四种训练 use，并独立拒绝 review_only、未知用途、显式隔离审核 metadata 与 reference-only 标记，即使 quality.decision 被改成 candidate。四种正常用途及十一种拒绝反例均实际执行。当前 ToolACE/UltraIF 原本就为 review，未进入正式训练；新门禁加固误改标签边界。独立 sidecar blocker registry 仍未接入 release API，不能用此补丁宣称整池质量已过关。[生产静态审计](../sft/docs/PRODUCTION_TRAIN_STEP_STATIC_AUDIT_20261209.md)还明确区分实际 Trainer 接线与未执行的 GPU 路径。

RL streaming outcome/分布统计保持 v39 通过的实现；本轮完整 CPU suite 已在当前 SFT/RL source 下重新运行。v39 的 native/durable 各 8 updates/4 SIGKILL、zero-infra 另 2 SIGKILL、五个 prefill CPU case及 driver21 仅重新核各自依赖 pin，保留原日期，**没有在本轮重跑这些实验**。budget outcome 仍 reward0，eligibility/replacement/optimizer/journal schema 不变；raw 统计指完整可评分组，不等于全部失败尝试总成本。严格 lag0、ACK、journal、KV provenance 是当前 CPU correctness reference；[bounded async 设计](../rl/docs/BOUNDED_STALENESS_ASYNC_DESIGN_20261209.md)尚未实施，不能称 GPU continuous batching 已通过。

数据复用原 v37 转换日期及 own-source/file identity。192,438 条新候选 shadow identity 有38组完全相同会话、52 excess rows；同一 first-user family 的不同约束/context/target 变体保留。两条选定 UltraIF 完整上下文确认数学/代码问题并记录 positive-supervision blocker，选定反例不能估计全池错误率。当前 packer 监督所有 assistant 轮，历史 assistant mask 政策、teacher 真值、语义质量、最终配方仍待定；整个新源保持 review-only。

Multi-IF 参考资产已 pin：4,501 行、4,445 完整三轮、Chinese454 三轮均完整。对新两源 shadow index 的 first-user family hash 零命中仅是窄检查，不代表 V5 或语义去污染。32,070个kwargs已静态匹配25个checker签名；缺zh code的checker在Chinese实际出现0次，不能推断已发生中文失败。中文/异常执行语义仍待runtime qualification；未执行 grader、生成模型或能力评测，不将 schema 通过当能力分数。

**正式 SFT/RL 尚未启动。** 八卡继续留给 PT/context 链。完整交接后，才执行全尺寸真实 Trainer/FSDP2 及 rollout GPU canary；还需冻结 C0→C1→C2 paired 协议、预算、效应与保留门槛并实测。当前工程资格不能保证 STEM、指令遵循或 agentic 能力增益，也不声称复现未公开的前沿实验室配方。

机器证据：[当前组件快照](metrics/posttrain_parallel_integration_20261209_v41.json)。本快照区分 fresh v41 CPU、原日期 v39 RL 与 v37 数据/32报告工具控制，不将其伪装成重新转换整池数据的运行。
'''
metrics.open('x').write(json.dumps(snapshot,sort_keys=True,ensure_ascii=False,indent=2)+'\n');report.open('x').write(body)
print(json.dumps({'status':'PASS_CURRENT_COMPONENT_SNAPSHOT_SOURCE_AND_ARTIFACT_BINDINGS_NOT_RELEASE','metrics_sha256':sha(metrics),'report_sha256':sha(report)}))

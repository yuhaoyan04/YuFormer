#!/usr/bin/env python3
"""Export small, provenance-bound training reports without touching training.

Reads local receipts only. Does not load weights, initialize CUDA, launch jobs,
claim final capability, or modify frozen recipe inputs.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def posttrain_metric_links(root: Path) -> str:
    """Regenerate optional module links instead of losing manual additions."""
    metrics = root/'report/metrics'
    groups = [
        ('posttrain_preparation_*.json', '后训练完整准备快照'),
        ('posttrain_parallel_integration_*.json', '2026-12-09当前来源并行后训练集成（CPU/隔离候选，非能力PASS）'),
        ('posttrain_cpu_qualification_*.json', 'SFT/RL CPU机制资格（非GPU）'),
        ('posttrain_auxiliary_cpu_qualification_*.json', '独立辅助工具CPU资格（含DAG，避免重复计数）'),
        ('posttrain_global_merge_*.json', '扩展全局候选归并'),
        ('taco_reward_source_preparation_*.json', 'TACO gold/负对照源校准（非模型成绩）'),
        ('posttrain_additional_benchmark_audit_*.json', '新增基准全池匹配审计（规则命中需复核）'),
        ('posttrain_expanded_heldout_blocker_*.json', '原候选的扩展基准准入阻塞记录'),
        ('posttrain_packed_full_accounting_*.json', 'pack标签/边界/ID计数（非质量release）'),
        ('sft_native_distributed_cpu_*.json', '双CPU rank原生SFT恢复'),
        ('online_rl_durable_cpu_*.json', '在线RL静止边界CPU持久恢复'),
        ('rl_durable_delivery_cpu_*.json', '真实CPU任务投递与actor更新事务强杀恢复'),
        ('repaired_v3_code_reward_resolution_*.json', '修复版V3选中RL奖励冲突排除复核'),
        ('posttrain_supervision_profile_full_*.json', '真实全池记录条件监督权重盘点（非精确语言token）'),
        ('posttrain_lexical_near_full_*.json', '真实全池词面近邻审查（非语义准入）'),
        ('posttrain_component_review_cpu_*.json', '近邻组件隔离工具CPU反例（独立计数）'),
        ('posttrain_component_review_full_*.json', '真实全池词面组件审查清单（review-only）'),
        ('rl_durable_online_cpu_*.json', '多轮持久在线CPU更新与重启强杀控制'),
        ('rl_durable_online_unit_cpu_*.json', '持续CPU runner专项反例（独立计数）'),
        ('rl_durable_zero_infra_cpu_*.json', '真实零方差补采样恢复及verifier失败边界'),
        ('group_prefill_reuse_unit_cpu_*.json', '实验性重复prompt prefill计算复用CPU控制'),
        ('group_prefill_reuse_benchmark_cpu_*.json', '实验性prefill复用CPU耗时（非GPU）'),
        ('rl_task_seed_container_counterexample_*.json', 'P042采样seed容器耦合的真实反例（历史问题）'),
        ('rl_task_seed_container_resolution_*.json', 'P042显式seed/fresh容器轨迹修复证据'),
        ('rl_native_actor_cpu_*.json', '原生RL actor概率/梯度/边界CPU控制（计入主套件）'),
        ('rl_native_actor_two_rank_cpu_*.json', '原生RL actor双CPU rank全局目标与同步DCP恢复'),
        ('science_adapter_cpu_controls_*.json', '科学源适配/完整参考ledger控制（已计入主套件）'),
        ('science_real_prefix_controls_*.json', '真实科学源前缀tokenizer/schema校准（非整源质量）'),
        ('science_cross_source_cpu_controls_*.json', '跨来源参考/teacher审查工具控制（独立于主套件）'),
        ('science_cross_source_real_prefix_*.json', '真实8行跨来源匹配接口（非全池质量）'),
        ('science_benchmark_authorized_assets_*.json', 'GPQA/HLE用户授权及完整固定资产（仅参考）'),
        ('science_benchmark_catalog_cpu_controls_*.json', '科学基准引用目录CPU控制（独立计数）'),
        ('science_benchmark_catalog_full_*.json', '真实完整GPQA/HLE题面/修订/canary引用目录'),
        ('science_benchmark_audit_cpu_controls_*.json', '科学基准全池审查工具CPU控制（非实际全池）'),
        ('science_benchmark_stage_cpu_controls_*.json', '隔离科学基准阶段调度CPU控制'),
        ('science_benchmark_audit_curated_full_*.json', 'V3完整GPQA/HLE文本策略审计（非最终release）'),
        ('science_benchmark_audit_source_full_*.json', '科学源全部保留输出GPQA/HLE实际审计'),
        ('science_benchmark_source_admission_blocker_*.json', '科学源HLE匹配12记录准入阻塞（无题面/gold）'),
        ('posttrain_all_reference_audit_cpu_*.json', '全15类参考审查工具CPU控制（独立core，含新版science控制）'),
        ('all_reference_real_preflight_progress_*.json', '真实全参考预检/进程内存与扫描前缀（非终态）'),
        ('stream_json_reference_differential_*.json', '流式题面解析与stdlib JSON固定种子差分实验'),
        ('science_canonical_reference_cpu_*.json', '全原始参考canonical题族索引CPU控制（独立core）'),
        ('science_canonical_reference_full_*.json', '全原始参考canonical题族索引实际终态（非release）'),
        ('science_all_benchmark_source_full_*.json', '科学源完整15类基准审查/原决定及引用出处对账'),
        ('science_benchmark_reference_specificity_*.json', '基准题干长度与命中集中度审查（非污染率）'),
        ('posttrain_family_review_ledger_cpu_*.json', '完整题族待审ledger CPU控制（独立core）'),
        ('posttrain_family_review_ledger_full_*.json', '全量基准/原参考/组件题族待审ledger实际终态'),
        ('posttrain_family_policy_cpu_*.json', '题族政策消费/完整原始split控制（已包含新selector资格）'),
        ('posttrain_family_curation_cpu_*.json', '新全池selector联合CPU控制（含政策子集，非实际全量）'),
        ('posttrain_family_curation_full_*.json', '完整原池加科学源的实际筛选终态（非独立审计或release）'),
        ('posttrain_real_family_curation_prefix_*.json', '真实8条科学源新政策/全15类/schema/重编码接口canary'),
        ('posttrain_selected_family_audit_cpu_*.json', '新选中集来源哈希/全输入split/族隔离独立审计CPU控制'),
        ('posttrain_closed_sqlite_input_cpu_*.json', '关闭空WAL/完整SHA/FD映射/只读输入控制（独立来源审计项数）'),
        ('posttrain_actual_closed_code_inputs_*.json', '真实两代码源空WAL误拒复现与新只读接口'),
        ('posttrain_selected_contract_full_*.json', '新选中集实际完整契约审计（SFT计数分层重编码，非全量pack）'),
        ('posttrain_selected_all15_full_*.json', '新选中集完整15类参考审查终态及严格零review'),
        ('posttrain_selected_family_failure_*.json', '新来源审计实际失败前缀及空WAL拒绝证据（非PASS）'),
        ('posttrain_selected_family_full_*.json', '全部完整输入/原始参考/实际选中保真与split/family独立终态'),
        ('posttrain_v4_supervision_profile_full_*.json', 'V4实际完整监督目标元数据盘点（非再编码或最终配方）'),
        ('posttrain_v4_supervision_target_analysis_*.json', '剪除前行数/目标权重、语言标签及短回放供给诊断（非配方）'),
        ('posttrain_review_pruned_subset_cpu_*.json', '全review成员剪除与独立字节不变子集CPU控制'),
        ('posttrain_component_zero_edge_negative_*.json', '真实near零关系到component链路的预期失败反例'),
        ('posttrain_component_zero_edge_source_scope_*.json', '历史父数据原执行源码与当前未变IO函数的作用范围'),
        ('posttrain_v4_component_review_full_*.json', 'V4新近重图完整review组件及跨split/branch实测'),
        ('posttrain_v5_review_pruned_subset_full_*.json', 'V5实际完整字节不变子集与全review剪除（非release）'),
        ('posttrain_v5_complete_candidate_checks_*.json', 'V5完整字节子集/新契约/重盘点/真实零关系复扫终态'),
        ('posttrain_v5_fresh_contract_full_*.json', 'V5新鲜完整契约（SFT分层重编码，RL全部提示）'),
        ('posttrain_v5_supervision_profile_full_*.json', 'V5实际剪除后全部监督目标元数据盘点'),
        ('posttrain_v5_supervision_target_analysis_*.json', 'V5剪除后目标权重与供给情景（非冻结配方）'),
        ('posttrain_v5_full_reencoding_baselines_*.json', 'V5六个stage/split实际全量重新编码基线进度（非最终混合）'),
        ('posttrain_encoding_supervisor_cpu_*.json', '全量编码CPU监督器退出/RSS/源码/计数控制'),
        ('posttrain_token_supply_bounds_cpu_*.json', '联合监督供给连续上界CPU反例（非完整记录配方）'),
        ('posttrain_v5_joint_token_supply_bounds_*.json', 'V5跨阶段不重复、联合语言/任务/来源供给上界（假设情景）'),
        ('posttrain_pack_origin_cpu_*.json', '原始对话到完整pack的来源保真/自洽重绑反例CPU控制'),
        ('posttrain_v5_pack_origin_lane_*.json', 'V5六stage/split完整二进制及全部原始对话重编码审计进度'),
        ('posttrain_v5_pack_origin_results_*.json', 'V5已实际结束的完整来源/二进制审计（保留partial边界）'),
        ('posttrain_closed_audit_index_cache_advice_*.json', '真实完成审计后私有scratch索引缓存建议（保留字节与原内存准入）'),
        ('posttrain_p059_historical_pack_scope_negative_*.json', 'P059实际历史Git源码对自洽重绑pack的接受及新原始来源拒绝'),
        ('posttrain_p059_helper_alias_preflight_failure_*.json', 'P059辅助复现脚本误匹配pytest current软链的预检失败'),
        ('posttrain_report_export_syntax_failure_*.json', 'P060新增后训练导出段落括号错误及既有测试覆盖缺口'),
        ('posttrain_report_generation_controls_*.json', '当前双导出器编译及报告/发布维护控制（不累加旧版）'),
        ('posttrain_v5_all_sft_encoding_origin_full_*.json', 'V5全部SFT六阶段完整编码及原始来源到二进制审计'),
        ('posttrain_record_encoding_index_cpu_*.json', '完整SFT训练记录与原始已审计编码位置索引CPU控制'),
        ('posttrain_pilot_selection_cpu_*.json', '完整记录不重复选择与联合实际目标约束CPU控制'),
        ('posttrain_v5_whole_record_pilot_selection_*.json', '三套真实完整记录监督混合候选（非模型/最终配方）'),
        ('posttrain_pilot_packing_cpu_*.json', '混合原长度桶重新编码、全局shuffle与独立来源审计CPU控制'),
        ('posttrain_p063_packing_first_failed_controls_*.json', 'P063游标异常掩盖与无效变形fixture原失败证据'),
        ('posttrain_v5_whole_record_pilot_pack_lane_*.json', '实验候选128-pack对齐重编码与全部来源审计进度'),
        ('posttrain_closed_failed_family_index_cache_advice_*.json', '旧失败private索引闭合缓存维护（不升级失败为PASS）'),
        ('posttrain_cache_v18_status_preflight_failure_*.json', '缓存helper在建议前误假设PASS前缀的原预检失败'),
        ('posttrain_p064_invalid_report_control_count_*.json', 'P064原报告资格误填计数的无效回执（非10项真实资格）'),
        ('posttrain_p065_original_pack_queue_failure_*.json', 'P065原pack队列与两32K审计内存preflight失败保留'),
        ('posttrain_p065_parent_child_memory_refusal_*.json', '父子准入时差与额外导入余量串行恢复依据'),
        ('posttrain_consumed_record_registry_cache_advice_*.json', '最后SQL消费者结束后registry缓存资格重审与字节保留'),
        ('posttrain_cache_v19_path_preflight_failure_*.json', 'registry维护helper路径类型在建议前失败证据'),
        ('posttrain_v5_whole_record_pilot_packs_full_*.json', '全部三套实验pack及六phase独立来源审计完整实际证明'),
        ('posttrain_sft_geometry_lr_cpu_*.json', 'SFT padding/update整数、有限optimizer及真实LR/恢复定向控制（包含于主套件）'),
        ('posttrain_sft_padding_geometry_negative_*.json', 'P066真实已审计pack改global batch后全padding更新及原loss非有限反例'),
        ('posttrain_sft_stock_lr_endpoint_*.json', 'P067 stock虚拟末步与实际使用LR端点差异实测'),
        ('posttrain_sft_fixed_geometry_lr_replay_*.json', '真实候选新门禁、warmup预算与实际首末LR重放（非生产参数）'),
        ('rl_current_closure_after_sft_update_*.json', 'SFT独立更新后的当前actor主套件证据与其余五份未变依赖重验'),
        ('rl_verifier_failure_evidence_cpu_*.json', 'Grader与gold/negative校准失败证据传递（含主套件新11项）'),
        ('rl_verifier_evidence_historical_negative_*.json', 'P061真实历史Git模块的三条诊断丢失与新传递反例'),
        ('posttrain_cpu_result_contract_controls_*.json', '显式输出目录/文件/终态/退出码及来源合同CPU控制'),
        ('rl_current_closure_collection_recovery_*.json', '当前RL实际CPU证据恢复收集，保留原汇总器失败'),
        ('rl_closure_collector_failure_*.json', 'P062汇总器将prefill输出目录当文件的原始失败'),
        ('posttrain_v5_zero_component_full_*.json', 'V5真实1626453条零关系/零未决组件实测'),
        ('selected_family_fidelity_negative_*.json', '旧审计器回答/许可改写漏检的实际合成反例（预期失败）'),
        ('posttrain_curated_all15_wrapper_cpu_*.json', '新选中集全15类审计入口/严格零review控制（新版含历史子集）'),
        ('posttrain_selected_audit_stage_cpu_*.json', '两路独立CPU审计调度/源与owner/零计数控制'),
        ('posttrain_review_stage_cpu_*.json', '等待两路实际审计完成后的只读近重/组件/监督盘点调度'),
        ('posttrain_closed_published_science_cache_advice_*.json', '已结束真实SQL消费者后的科学源缓存建议（非生产缓存）'),
        ('posttrain_closed_v4_selection_cache_advice_*.json', '完成V4筛选私有索引缓存建议与原内存守卫'),
        ('posttrain_cache_helper_preflight_failure_*.json', '缓存维护辅助脚本的回执字段预检失败（未执行缓存建议）'),
        ('benchmark_known_match_budget_negative_*.json', '命中后预算漏计的真实合成反例（预期失败）'),
        ('benchmark_budget_counter_scope_*.json', '历史0budget结果的闭合overlay重算边界'),
        ('science_parquet_reader_cpu_controls_*.json', '有界科学Parquet读取CPU控制（包含主套件）'),
        ('science_durable_prefix_resume_cpu_controls_*.json', '持久提交前缀恢复CPU控制（包含主套件）'),
        ('science_reader_memory_resolution_*.json', '真实160万行读取及失败内存诊断'),
        ('science_durable_prefix_recovery_*.json', '实际已提交80万行恢复资格与新attempt'),
        ('science_resumed_source_progress_*.json', '科学源实际恢复前缀进展（非整源完成）'),
        ('science_source_full_reconciliation_*.json', '科学源真实完整重整/schema与最终输出计数'),
        ('science_cross_source_full_review_*.json', '真实V3全池跨来源参考/teacher审查'),
        ('posttrain_completed_science_clone_cache_advice_*.json', '已关闭本地科学副本缓存建议（非生产缓存）'),
        ('rl_native_online_bridge_cpu_*.json', '原生actor与在线rollout接口CPU控制（包含新主套件）'),
        ('rl_native_journaled_online_cpu_*.json', '原生权重键在线journal实际8更新/4次强杀'),
        ('posttrain_lexical_near_retrieval_control_*.json', '词面近邻检索控制（非语义或下游能力）'),
        ('posttrain_supervision_profile_cpu_*.json', '监督权重盘点工具CPU控制（非全池结果）'),
        ('taco_duplicate_reward_variants_*.json', 'TACO重复奖励定义与真实选中影响（准入阻塞）'),
        ('code_reward_variant_cpu_*.json', '代码奖励变体保留/隔离CPU控制'),
        ('reconciled_code_source_family_index_*.json', '完整代码源题族奖励定义隔离（非能力成绩）'),
        ('posttrain_short_prompt_review_recovery_*.json', '历史短提示重建（review-only）'),
    ]
    def timestamp(path):
        value = json.loads(path.read_text())
        stamp = value.get('sampled_at') or value.get('checked_at') or value.get('updated_at') or value.get('generated_at') or ''
        # Files named v9/v12 are ordered by actual receipt time, not name text.
        return stamp, path.name
    links = []
    for pattern, title in groups:
        files = list(metrics.glob(pattern))
        if files:
            path = max(files, key=timestamp)
            links.append(f'- [{title}]({path.name})。')
    if not links:
        return ''
    reports = sorted((root/'report').glob('POSTTRAIN_PREPARATION_STATUS_*.md'))
    intro = (f'[动态后训练报告](../{reports[-1].name})。' if reports else '')
    return ('\n## 后训练数据与CPU资格\n\n'+intro+
        '各回执保留其输入版本、时间和范围；历史候选系统PASS不能继承为新数据或GPU准入。\n\n'+
        '\n'.join(links)+'\n\n本索引由生成器维护，新增模块入口需修改生成规则，不向生成文件手工追加。\n')


def loss_values(receipt: dict) -> dict[str, float]:
    metrics = receipt['metrics']
    names = ['academic', 'books', 'chinese', 'code', 'encyclopedia',
             'math', 'multilingual', 'qa', 'web']
    expected = {f'validation_metrics/domain/{name}/loss' for name in names}
    if set(metrics) != expected | {'validation_metrics/loss'}:
        raise ValueError('validation domain roster changed')
    values = {name: metrics[f'validation_metrics/domain/{name}/loss']['value'] for name in names}
    values['aggregate'] = metrics['validation_metrics/loss']['value']
    if any(not math.isfinite(v) or v < 0 for v in values.values()):
        raise ValueError('validation has invalid loss')
    if abs(sum(values[n] for n in names)/len(names)-values['aggregate']) > 1e-6:
        raise ValueError('validation aggregate differs from equal-domain macro')
    if any(m['step'] != receipt['step'] for m in metrics.values()):
        raise ValueError('validation step mismatch')
    return values


def csv_text(rows: list[dict], fields: list[str]) -> str:
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def export(root: Path) -> dict:
    root = root.resolve()
    health = root/'data/health'
    dest = root/'report/metrics'
    sources: dict[str, dict] = {}

    def load(relative: str | Path) -> dict:
        path = root/relative
        raw = path.read_bytes()
        if len(raw) > 16*1024**2:
            raise ValueError('report input unexpectedly large: '+str(path))
        sources[str(path.relative_to(root))] = {'sha256': digest(raw), 'bytes': len(raw)}
        return json.loads(raw)

    reviews = sorted(health.glob('assistant-half-day-pretrain-review-*.json'))
    if not reviews:
        raise ValueError('no completed half-day review exists')
    review_path = reviews[-1]
    review = load(review_path)
    budget = load('experiments/e4_curriculum/results/effective_total_training_budget.json')
    identity = load('data/runs/pretrain-final-1t-8gpu/run_identity.json')
    attempt = load('data/runs/pretrain-final-1t-8gpu/current_attempt.json')
    if review['attempt_id'] != attempt['attempt_id'] or attempt['identity_sha256'] != identity['identity_sha256']:
        raise ValueError('report review is from another training attempt')
    census_text = ''
    censuses = sorted(dest.glob('live_domain_window_census_*.json'))
    if censuses:
        census_path = censuses[-1]
        census = load(census_path)
        if census['status'] == 'EXACT_READ_ONLY_CONSUMED_DOMAIN_CENSUS' and census['attempt_id'] == attempt['attempt_id']:
            intervals = ', '.join(f"{w['after_step']}–{w['through_step']}" for w in census['windows'])
            maximum = max(abs(x) for w in census['windows'] for x in w['difference_from_stage_reference_percentage_points'].values())
            books = [100*w['domain_weights']['books'] for w in census['windows']]
            census_text = (f"额外只读[已消费域计数](metrics/{census_path.name})绑定复核时点{census['reviewed_at']}，"
                f"覆盖{intervals}步；重哈希计数矩阵和实际runtime permutation，未重扫raw tokens或模型权重。"
                f"各域相对全stable参考最大绝对差{maximum:.6f}个百分点；books实际份额依次{books}%。"
                "绝对差小不等于小域相对供给变化可忽略；不设置事后PASS阈值，不解释域内语言/质量或验证回升根因，P018保持OPEN。")
    rows = []
    history = health/'all-production-nine-domain-validation-receipts-20261115'
    for path in history.glob(f'4096-{attempt["attempt_id"]}-step-*.json'):
        receipt = load(path)
        if receipt['step'] > max(map(int, review['validation_losses'])):
            continue
        if receipt['status'] != 'PASS_ACTUAL_NINE_DOMAIN_VALIDATION_AND_IMMUTABLE_EVENT_PREFIX':
            raise ValueError('unadmitted validation receipt')
        rows.append({'step': receipt['step'], 'training_labels': receipt['step']*4194304,
                     **loss_values(receipt), 'receipt_sha256': sources[str(path.relative_to(root))]['sha256']})
    rows.sort(key=lambda row: row['step'])
    if not rows or rows[-1]['step'] != max(map(int, review['validation_losses'])):
        raise ValueError('latest validation receipt missing')
    sweep = load('data/health/model-size-sweep.json')
    scaling = []
    for name, case in sweep['cases'].items():
        measurement = case.get('evaluation', {})
        scaling.append({'case': name, 'parameters': case.get('parameters'),
            'p10_tps_per_device': measurement.get('p10_tps_per_device'),
            'projected_1t_days_duty_09': measurement.get('projected_1t_days_duty_09'),
            'status': measurement.get('status', case.get('status', 'NOT_MEASURED')),
            'scope': 'HISTORICAL_INITIAL_BACKEND_24_STEP_SCREEN_NOT_PRODUCTION_QUALIFICATION'})
    canary = load('data/health/production-throughput-canary.json')
    qualifications = {}
    for name in ['production-recovery-qualification.json', 'midtrain-actual-eight-gpu-stage-qualification.json',
                 'long-production-window-release-v2.json', 'final-all-cpu-suites.json',
                 'final-changed-cpu-suites-20261115.json', 'live-pretrain-supervisor-recovery-admission-20261118.json']:
        path = health/name
        if path.exists():
            proof = load(path)
            qualifications[name] = {'status': proof['status'], 'source': str(path.relative_to(root)),
                                    'source_sha256': sources[str(path.relative_to(root))]['sha256']}
    snapshot = {key: review[key] for key in [
        'status', 'scope', 'reviewed_at', 'next_review_at', 'attempt_id', 'training_metrics',
        'labels_at_last_logged_step', 'phase', 'data_cursor_phase', 'regressed_domains',
        'projected_total_days', 'whole_chain_remaining_days', 'projected_completion_utc']}
    snapshot.update(schema_version=1, latest_validation_step=rows[-1]['step'],
        latest_validation_losses={key: value for key, value in rows[-1].items() if key not in ('step', 'training_labels', 'receipt_sha256')},
        checkpoint_receipt_count=len(review['checkpoint_receipts_rechecked']),
        actual_lr_observations=sum(row['observations_checked'] for row in review['lr_contracts']),
        original_review=str(review_path.relative_to(root)),
        original_review_sha256=sources[str(review_path.relative_to(root))]['sha256'],
        final_capability_completed=False, sft_rl_training_completed=False,
        total_training_labels=budget['actual_total_tokens'], qualifications=qualifications)
    payloads = {
        'latest_pretrain_status.json': json.dumps(snapshot, ensure_ascii=False, sort_keys=True, indent=2)+'\n',
        'pretrain_validation.csv': csv_text(rows, list(rows[0])),
        'model_size_initial_screen.csv': csv_text(scaling, list(scaling[0])),
        'qualified_stage_throughput.json': json.dumps({
            'scope': 'PRELAUNCH_SYSTEM_QUALIFICATION_NOT_FINAL_CAPABILITY',
            'source': 'data/health/production-throughput-canary.json',
            'evaluation': canary['evaluation']}, sort_keys=True, indent=2)+'\n',
    }
    dest.mkdir(parents=True, exist_ok=True)
    for name, value in payloads.items():
        (dest/name).write_text(value, encoding='utf-8')
    provenance = {'schema_version': 1, 'reviewed_at': review['reviewed_at'],
        'scope': 'LIGHTWEIGHT_EXPORT_OF_LOCAL_MACHINE_RECEIPTS_NOT_RAW_TRAINING_DATA',
        'sources': sources, 'exports': {name: {'sha256': digest(text.encode()), 'bytes': len(text.encode())} for name, text in payloads.items()},
        'external_assets': 'Paths under data/ refer to local external assets; not bundled or publicly downloadable by this export.',
        'receipt_verification': 'Domain roster, finite values, step and macro checked here. Original observer independently verified immutable TensorBoard prefixes; full native/finite proof remains external.'}
    (dest/'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, sort_keys=True, indent=2)+'\n', encoding='utf-8')
    write_docs(root, review, snapshot, rows, budget, scaling, canary, census_text=census_text)
    return {'status': 'EXPORTED_LOCAL_RECEIPTS_NO_TRAINING_MUTATION',
            'reviewed_at': review['reviewed_at'], 'step': review['training_metrics']['step'],
            'validation_rows': len(rows), 'screen_rows': len(scaling), 'output': str(dest)}


def write_docs(root, review, snapshot, rows, budget, scaling, canary, *, census_text=''):
    posttrain_reports = sorted((root/'report').glob('POSTTRAIN_PREPARATION_STATUS_*.md'))
    posttrain_report = posttrain_reports[-1].name if posttrain_reports else 'POSTTRAIN_PREPARATION_STATUS_20261204.md'
    m = review['training_metrics']
    date = review['reviewed_at'][:10]
    regression = json.dumps(review['regressed_domains'], ensure_ascii=False)
    window = rows[-3:]
    comparison = f"参考窗口为第 {window[0]['step']}–{window[-1]['step']} 步。"
    if len(window) > 1:
        previous = window[-2]
        delta = (window[-1]['aggregate']/previous['aggregate']-1)*100
        comparison += f"最新聚合 loss 相对前一次第 {previous['step']} 步变化 {delta:+.6f}%；短窗回退标记使用窗口首点作参照，两种口径不能混用。"
    recent_rows = '\n'.join(
        f"| {name} | "+' | '.join(f"{point[name]:.9f}" for point in window)+' |'
        for name in ['academic', 'books', 'chinese', 'code', 'encyclopedia', 'math', 'multilingual', 'qa', 'web', 'aggregate'])
    recent_table = ('| 域 | '+' | '.join(str(point['step']) for point in window)+' |\n'
        +'|---|'+'---:|'*len(window)+'\n'+recent_rows)
    banner = (f'**{date}：1.5166B 正式预训练正在八张 H800 上运行。** 最近半日复核为第 {m["step"]} 步，'
        f'已消费 {review["labels_at_last_logged_step"]/1e9:.3f}B training labels，处于 {review["phase"]} 阶段；'
        f'全链路预计 {review["projected_total_days"]:.2f} 天，剩余约 {review["whole_chain_remaining_days"]:.2f} 天。'
        f'这是运行时预测，最终能力尚未完成。最新验证聚合 loss {rows[-1]["aggregate"]:.6f}，逐域回升观察为 `{regression}`。')
    readme = f'''# YuFormer

从数据治理、自训 tokenizer、模型实现，到八卡预训练、长上下文和后训练的可审计 LLM 工程项目。

{banner}

| 入口 | 内容 |
|---|---|
| [技术报告](report/TECHNICAL_REPORT.md) | 当前架构、数据、选型、预算、结果与限制 |
| [实验数据](report/metrics/README.md) | 验证曲线、规模实测、机器快照与来源哈希 |
| [工程经验手册](docs/engineering/PLAYBOOK.md) | 数据、内存、训练、恢复、评测与后训练排障 |
| [异常案例库](docs/engineering/INCIDENTS.md) | 症状、根因、修复、验证及可迁移规则 |
| [维护规范](docs/engineering/REPOSITORY_MAINTENANCE.md) | 发布、清理、证据保留与训练冻结边界 |

## 当前训练

- 模型：1,516,600,064 参数，18L/H2560/FFN6912，40 Q / 10 KV heads，混合滑窗与全局注意力，自训 65536 词表 BBPE。
- 后端：锁定 TorchTitan v0.3.0、FSDP2、AdamW，确定性 Flash 全局 attention 与编译 Flex 滑窗。每次更新 4,194,304 labels。
- 总预算：**966,254,395,392 labels（约 0.966T），包含 4K WSD、16K 和 64K**；启动工期上限 33 天。
- 4K：218453 updates，warmup/stable/decay 为 11921/170770/35762，peak LR 1e-4、末端比例 0.1。
- 16K/64K：7152/4768 updates，各自 warmup 与 cosine decay，25% 短样本 replay。阶段间只加载权重，同阶段恢复完整状态。
- 长阶段系统与数据资格通过；正式长阶段和长短能力验收等待真实父阶段完成。

预算真源：[effective_total_training_budget.json](experiments/e4_curriculum/results/effective_total_training_budget.json)。其中启动标记属于冻结前快照，不能随运行状态修改；当前状态见带时间的 [metrics](report/metrics/README.md)。

## 目录与完成边界

| 目录 | 作用与状态 |
|---|---|
| `data-process/`、`tokenizer/` | 正式三阶段数据和 64K tokenizer 已准备并验收 |
| `model/`、`pretrain/` | 生产 1.5166B 已过八卡资格，正式 4K 运行中 |
| `midtrain/`、`eval/` | 长阶段数据和八卡系统/恢复已通过；最终能力待测 |
| `sft/` | 对话与 assistant-only packing 契约已实现，完整训练闭环待接入 |
| `rl/` | verl/SGLang、rollout 契约已实现，模型 adapter 和训练闭环待完成 |

E1 scaling NRMSE 3.663% 超过预注册 3% 门槛，保留 FAIL 和用户豁免。短时筛查、系统资格、训练期验证及最终能力分别报告。

## 环境与复现

生产依赖见 [backend.lock.json](pretrain/backends/torchtitan/backend.lock.json)，各目录 README 和 `docs/` 说明入口。RL 使用独立环境。源码、配置、测试、正式 tokenizer 和轻量指标进入 Git；大型语料、权重与运行归档通过外部资产和哈希管理。克隆源码不自动获得全部训练资产，也不构成启动重复正式训练的指令。

参考工程：[ZGCM-1](https://github.com/zgcagi/ZGCM-1)。历史材料的日期表示当时事实，当前状态以上述快照为准。
'''
    (root/'README.md').write_text(readme, encoding='utf-8')
    stage_rows = '\n'.join(f'| {p["name"]} | {p["tokens"]:,} | {p["updates"]:,} |' for p in budget['stages'])
    screen_rows = '\n'.join(f'| {r["case"]} | {r["parameters"] or "—"} | {r["p10_tps_per_device"] or "—"} | {r["projected_1t_days_duty_09"] or "—"} | {r["status"]} |' for r in scaling)
    technical = f'''# YuFormer 阶段性技术报告

更新依据：{review['reviewed_at']} 的完整半日复核。原始复核状态 **{review['status']}**。

{banner}

## 数据与架构

正式三阶段数据在完整流、实际消费前缀配比、重叠、顺序和 tokenizer 绑定审计后冻结。统计使用最终 tokenizer 的 training labels；参考 token 用于选取和容量估算，不能替代训练预算。当前独特源集合约 821.290B reference tokens，不能称为 966B 独特训练 tokens。

模型为 1,516,600,064 参数、18L/H2560/FFN6912、40Q/10KV、head dim 64，SwiGLU、RMSNorm、QK normalization、tied embedding，每六层设置全局 attention，其余滑窗。最终 64K BBPE tokenizer 固定 SHA `5dd6bb3f9f587c301e2bb6bb8c987b725fa04d5c49230849038c7d7ec8c5cf9e`，EOS=0。配置见 [生产模型](../model/configs/pretrain_final_model_configs.yaml)。

## 规模实验与选型

八卡初筛比较 1B–5B，并保留实际 OOM、分配器抖动和短时测量限制。下表来自初始后端、24 updates、16 个稳态点，预算为单独 1T；它不能与后来确定性 Flash/Flex 生产结果混成同一后端的加速比。

| case / batch | 参数量 | P10 tokens/s/卡 | 1T 天数，duty .9 | 观测状态 |
|---|---:|---:|---:|---|
{screen_rows}

4.010B microbatch4 虽完成，但预热后出现16301条分配器重试警告，不能作为可选生产结果；后续microbatch2对照约13386.6 tokens/s/卡、120.08天。详细失败与复测见 [规模实验流水账](GPU_MODEL_SIZE_SWEEP_20261114.md)。表内PASS_SCREENING只表示短测完成，不代表显存稳定、质量或生产准入。

宽深、LR、batch、attention backend 与显存策略继续独立优化。最终生产 200 步 canary P10 为 {canary['evaluation']['p10_tps_per_device']:.2f}/卡，4K/16K/64K 整套初始预测 {canary['evaluation']['projected_total_training_days']:.3f} 天。最终同后端、同实际 warmup 样本的 0.530B/1.5166B 对照及扩大开发验证通过逐域门禁；短学习曲线仍不能预测最终能力。证据见 [生产选型](../experiments/e2_architecture/results/model-scale-production-selection.json) 和 [选型分析](../experiments/e2_architecture/results/model-scale-scientific-assessment.json)，其中 preparation 标记属于发布时点。

1.5166B 是在用户优先较大模型、总工期不超过33天的约束下选取的生产候选；它不是最高tokens/s配置，也没有证明扩大模型不会延长训练。不能跨后端或数据口径对比来宣称算力收益。

E1 24 点 × 3 seeds 拟合 NRMSE 3.663% > 3%，保留 FAIL。用户显式豁免 E1 后采用独立系统、数据、数值和恢复门禁启动生产；不能说 E1 已证明最终模型最优。

## 冻结预算与课程

| 阶段 | labels | updates |
|---|---:|---:|
{stage_rows}

总计 **{budget['actual_total_tokens']:,} labels**，相对名义 1T 减少约 3.3746%，减少部分来自 stable，已明确预算口径。4K warmup/stable/decay 为 11921/170770/35762 updates，分别消费 50,000,297,984 / 716,261,294,080 / 149,996,699,648 labels。4K world=8、microbatch=8、grad_accum=16；global batch=4,194,304 labels。AdamW、clip=1，peak LR=1e-4，WSD 末端比例 0.1。

实际 warmup→stable 边界已检查；训练数据使用独立 B8 block permutation，按 global sample cursor 恢复。全阶段总配比通过并不能排除时间漂移，因此另行验证实际消费切片、独立校准和恢复后的下一样本。

16K 为 microbatch2/accum16，64K 为 microbatch1/accum8，均 HSDP 2×4、同一 global batch。peak LR=2e-5、warmup72/48、cosine 到 2e-6；25% 短样本 replay。64K 使用 MLP 重计算、32 路 loss chunk 和已资格验证的分配器/保存策略。跨阶段 weight-only，同阶段 full-state resume。

## 正式训练进展与可靠性

正式训练于 2026-11-15 启动。最近复核：第 {m['step']} 步，{review['labels_at_last_logged_step']:,} labels，phase={review['phase']}，训练 loss={m['loss']}，每卡 TPS={m['tps_per_device']}，CUDA 峰值 {m['memory_gib']} GiB。共 {snapshot['checkpoint_receipt_count']} 份周期检查点历史验收记录、{snapshot['actual_lr_observations']} 个实际 LR 标量重新核对。结构/控制状态检查不等于每次都重扫全部浮点；首250步完整有限性扫描及独立保存另有证据。

实际故障资格包含八卡 SIGKILL 后完整优化器、调度器、数据游标与全 rank RNG 恢复，已测路径逐步 loss 差为0。2026-11-18 外围进程遭 SIGKILL，发送来源未知，cgroup OOM kill=0；原八卡训练存活，通过显式原 generation/token 接管恢复守护，训练未重启。不能仅凭旧 RUNNING、PID 存在或显存高判断健康。

![训练期验证曲线](figures/pretrain_validation.svg)

最新固定九域验证第 {rows[-1]['step']} 步，聚合 loss={rows[-1]['aggregate']:.9f}；逐域短窗回升 `{regression}`。每域固定64样本、262144目标 tokens，聚合为等域宏平均。这是早期点估计，无此处置信区间，不代表公开 benchmark 或最终能力。2026-11-23 books +0.1208% 观察的跟进记录保留，未修改原复核状态或配方。

{comparison}

{recent_table}

{census_text}

## 长阶段与后训练边界

4K 完成后控制器必须核对真实 terminal、完整计数和 native checkpoint，再运行 16K。实际 baseline/candidate 的 RULER、长文 BPB、固定短能力与 RepoQA 四组规则重新计算通过后，才准入64K。系统 smoke 和 gold 自测不能充当最终质量；RepoQA 公共代码有污染风险，报告 no-context control，不能称为无污染公开成绩。

长数据与八卡 4K→16K→64K 系统切换、两阶段完整恢复已过资格；真实生产长阶段和最终能力尚未完成。SFT已有assistant-only packing、原生候选adapter及双CPU rank恢复控制；RL已有原生缓存生成、真实CPU GRPO及持久任务/actor事务恢复，并新增[原生actor双CPU rank全局目标与同步DCP候选验证](../rl/docs/NATIVE_ACTOR_20261205.md)。外部verl/SGLang组合仍BLOCKED，新增[原生actor与journaled rollout CPU整合](../rl/docs/NATIVE_ONLINE_20261205.md)已实际8更新/4次自有子进程强杀，仍是CPU reference容器、非GPU/DCP。持续runner、数据全池审查和最新实测见[动态后训练状态]({posttrain_report})。正式GPU后训练、长负载与能力验收仍未完成。

## 复用经验与证据

[工程经验手册](../docs/engineering/PLAYBOOK.md) 和 [异常案例库](../docs/engineering/INCIDENTS.md) 覆盖预处理内存、缓存失效、顺序/配比、LR 边界、CUDA context、保存、恢复、评测和运维。新项目复用规则和反例，重新绑定自身数据、模型、依赖和硬件，不继承旧 PASS。

公开轻量数据见 [metrics](metrics/README.md)：CSV、当前机器快照和来源 SHA。原始语料、权重、事件前缀和完整运行证据属于外部资产，未随 Git 打包。报告以实际测量为依据，未把预测工期、未执行的后训练或准备标记写成已完成结果。
'''
    (root/'report/TECHNICAL_REPORT.md').write_text(technical, encoding='utf-8')
    if posttrain_reports:
        with (root/'report/TECHNICAL_REPORT.md').open('a',encoding='utf-8') as handle:
            handle.write(f'\n## 并行后训练准备\n\n公开后训练数据治理、SFT/RL CPU实现及待完成资格见[动态后训练状态]({posttrain_report})。CPU机制通过不等于正式1.52B后训练或GPU吞吐通过；正式训练完成标记继续保留为false。\n')
    (root/'report/metrics/README.md').write_text('''# 轻量实验数据

- [当前运行快照](latest_pretrain_status.json)：最近完整半日复核的观测，保留逐域回升和未完成项。
- [逐域验证 CSV](pretrain_validation.csv)：每个实际验证 step 的九域 loss、宏平均、训练 labels 和原验收记录 SHA。
- [最初规模筛查](model_size_initial_screen.csv)：旧后端24步筛查，不能当作当前后端生产资格。
- [生产阶段吞吐](qualified_stage_throughput.json)：实际 canary 与长阶段系统资格的预算预测，不代表最终能力。
- [来源清单](provenance.json)：每份本地机器证据和导出文件的 SHA256、字节数。

在有完整本地证据的工作区运行 `python tools/export_pretrain_report.py` 更新；只读取证据并写 README、技术报告及本目录，不加载权重、不启动训练、不更改冻结输入。曲线由 `tools/plot_pretrain_metrics.py` 输出独立 SVG。

`data/` 路径指外部资产，Git 不包含语料、权重、DCP shard 或 TensorBoard 事件。当前快照并非远端服务，不随后台训练实时变化。冻结 JSON 的准备时点标记保留原样，当前运行状态看本目录的 `reviewed_at`。所有质量结论的范围遵循技术报告。
''', encoding='utf-8')
    with (root/'report/metrics/README.md').open('a', encoding='utf-8') as handle:
        handle.write(posttrain_metric_links(root))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(export(args.root), ensure_ascii=False))

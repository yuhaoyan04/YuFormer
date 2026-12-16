当前PT：[2026-12-14阶段诊断](pretrain_stage_gate_diagnosis_20261214.json)，16K7152完成，进入64K的长短能力门禁FAIL；RULER/BPB改善，RepoQA零分与短academic/chinese回退正在诊断。此前Dec13T12:46快照是历史结果，不能当作实时健康。

当前后训练：[V85完整1221／74](posttrain_cpu_qualification_20261215_v85.json)，A686／50、B535／24；459计划源码、462快照、461 CPU共同快照一致，396公开源码映射。新增[源绑定parent verifier资格](native_sft_parent_verifier_qualification_20261215.json)和[完整native SFT parent冷校验](native_sft_parent_integrity_20261215.json)及[RL同步逐item writer](native_rl_sync_writer_20261215.json)；[当前八卡中途完整恢复](native_online_rl_positive_resume_gpu_20261215.json)覆盖新写盘版本。已有[完整SFT恢复](sft_required_resume_gpu_20261215.json)、[完整actor桥接](sft_to_rl_actor_bridge_gpu_20261215.json)、[小DTensor摘要](actor_weight_digest_gpu_20261215.json)和[语义诊断](posttrain_retained_sample_quality_20261215.json)保留各自范围。新retained为2037train／507val且未重打包；正式质量、完整1.52B原生RL和高效GPU rollout仍未放行。历史计数不累加。

[V66长阶段CPU诊断](long_context_cpu_readiness_20261212_v66.json)：独立38项合成合同与production RoPE CPU测量，非Main组合回归/GPU/能力。

历史V65：[隔离工具及私有抽检汇总](posttrain_review_tools_qualification_20261212_v65.json)，28/14/11独立fixtures；运行时代码仍[V64 Main755/29](posttrain_cpu_qualification_20261210_v64.json)。三候选均review，质量和GPU未放行；长阶段观察器适配OPEN。

历史资格：[V63](posttrain_cpu_qualification_20261210_v63.json)、[V60独立controls](posttrain_controls_root_verification_20261210_v60.json)、[V59抽样](posttrain_pilot147_20261210_v59.json)、[V56数组核算](posttrain_pack_accounting_20261210_v56.json)。较早版本的“当前”均指当时时点，不代表最新资格。

# 轻量实验数据

- [当前运行快照](latest_pretrain_status.json)：最近完整半日复核的观测，保留逐域回升和未完成项。
- [逐域验证 CSV](pretrain_validation.csv)：每个实际验证 step 的九域 loss、宏平均、训练 labels 和原验收记录 SHA。
- [最初规模筛查](model_size_initial_screen.csv)：旧后端24步筛查，不能当作当前后端生产资格。
- [生产阶段吞吐](qualified_stage_throughput.json)：实际 canary 与长阶段系统资格的预算预测，不代表最终能力。
- [来源清单](provenance.json)：每份本地机器证据和导出文件的 SHA256、字节数。

旧 `tools/export_pretrain_report.py` 与 `ops/active_sources/review_pretrain_every12h_20261118_v3.py` 的4K合同不适用于当前16K复核；不要直接运行它们覆盖当前阶段状态。当前快照按阶段显式导出。历史4K导出器只读取证据并写 README、技术报告及本目录，不加载权重、不启动训练、不更改冻结输入。曲线由 `tools/plot_pretrain_metrics.py` 输出独立 SVG。

`data/` 路径指外部资产，Git 不包含语料、权重、DCP shard 或 TensorBoard 事件。当前快照并非远端服务，不随后台训练实时变化。冻结 JSON 的准备时点标记保留原样，当前运行状态看本目录的 `reviewed_at`。所有质量结论的范围遵循技术报告。

## 后训练数据与CPU资格

[V52 真实 source/roster 身份核对](posttrain_data_identity_20261210_v52.json)：90 源/6 roster/9 scope，一次读取约 14.67 GB，163.71 秒；[谱系和源码](posttrain_data_identity_lineage_20261210_v52.json)。非数据 release；该V52时点Main框架595/14；随后V53已完成Main651/14。

[动态后训练报告](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PREPARATION_STATUS_20261209.md)。V53当时CPU suite为651项及14个subtests；该资格不构成数据 release 或 GPU 准入。各回执保留其输入版本、时间和范围；历史候选系统 PASS 不能继承为新数据或 GPU 准入。

- [V51 历史组件证据](posttrain_parallel_integration_20261210_v51.json)。
- [V51 主分支完整CPU资格](posttrain_cpu_qualification_20261210_v51.json)。
- [V51 失败谱系](async_k1_failure_lineage_20261210_v51.json)。
- [V50 历史组件证据](posttrain_parallel_integration_20261210_v50.json)。
- [V50 历史完整CPU资格](posttrain_cpu_qualification_20261210_v50.json)。
- [V50 原始失败谱系](recovery_dispatch_failure_lineage_20261210_v50.json)。
- [V50 数据准备](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/DATA_PREPARATION_20261210_v50.md)。
- [V49 历史组件证据](posttrain_parallel_integration_20261209_v49.json)。
- [V49 历史完整CPU资格](posttrain_cpu_qualification_20261209_v49.json)。
- [后训练完整准备快照](posttrain_preparation_20261204.json)。
- [2026-12-09当前后训练集成（CPU主代码+隔离候选，非能力PASS）](posttrain_parallel_integration_20261209_v47.json)。
- [SFT/RL CPU机制资格（非GPU）](posttrain_cpu_qualification_20261209_v47.json)。
- [V47 SFT release gate / 当前 CPU suite receipt（非数据 release 或 GPU 资格）](posttrain_cpu_qualification_20261209_v47.json)。
- [V47 SFT 双 rank native DCP CPU receipt](sft_native_distributed_current_20261209_v47.json)。
- [V47 native RL actor 双 rank CPU receipt](native_rl_actor_current_20261209_v47.json)。
- [独立辅助工具CPU资格（含DAG，避免重复计数）](posttrain_auxiliary_cpu_qualification_20261206_v3.json)。
- [扩展全局候选归并](posttrain_global_merge_20261204_v2.json)。
- [TACO gold/负对照源校准（非模型成绩）](taco_reward_source_preparation_20261205_v1.json)。
- [新增基准全池匹配审计（规则命中需复核）](posttrain_additional_benchmark_audit_20261204_v1.json)。
- [原候选的扩展基准准入阻塞记录](posttrain_expanded_heldout_blocker_20261204_v1.json)。
- [pack标签/边界/ID计数（非质量release）](posttrain_packed_full_accounting_20261204_v1.json)。
- [双CPU rank原生SFT恢复](sft_native_distributed_cpu_20261209_v7.json)。
- [在线RL静止边界CPU持久恢复](online_rl_durable_cpu_20261204_v2.json)。
- [真实CPU任务投递与actor更新事务强杀恢复](rl_durable_delivery_cpu_20261205_v2.json)。
- [修复版V3选中RL奖励冲突排除复核](repaired_v3_code_reward_resolution_20261205_v1.json)。
- [真实全池记录条件监督权重盘点（非精确语言token）](posttrain_supervision_profile_full_20261205_v1.json)。
- [真实全池词面近邻审查（非语义准入）](posttrain_lexical_near_full_20261205_v1.json)。
- [近邻组件隔离工具CPU反例（独立计数）](posttrain_component_review_cpu_20261206_v2.json)。
- [真实全池词面组件审查清单（review-only）](posttrain_component_review_full_20261205_v1.json)。
- [多轮持久在线CPU更新与重启强杀控制](rl_durable_online_cpu_20261209_v1.json)。
- [持续CPU runner专项反例（独立计数）](rl_durable_online_unit_cpu_20261209_v5.json)。
- [真实零方差补采样恢复及verifier失败边界](rl_durable_zero_infra_cpu_20261209_v1.json)。
- [实验性重复prompt prefill计算复用CPU控制](group_prefill_reuse_unit_cpu_20261205_v1.json)。
- [实验性prefill复用CPU耗时（非GPU）](group_prefill_reuse_benchmark_cpu_20261209_v1.json)。
- [P042采样seed容器耦合的真实反例（历史问题）](rl_task_seed_container_counterexample_20261205_v1.json)。
- [P042显式seed/fresh容器轨迹修复证据](rl_task_seed_container_resolution_20261205_v1.json)。
- [原生RL actor概率/梯度/边界CPU控制（计入主套件）](rl_native_actor_cpu_20261205_v3.json)。
- [原生RL actor双CPU rank全局目标与同步DCP恢复](rl_native_actor_two_rank_cpu_20261209_v7.json)。
- [科学源适配/完整参考ledger控制（已计入主套件）](science_adapter_cpu_controls_20261205_v4.json)。
- [真实科学源前缀tokenizer/schema校准（非整源质量）](science_real_prefix_controls_20261205_v3.json)。
- [跨来源参考/teacher审查工具控制（独立于主套件）](science_cross_source_cpu_controls_20261205_v3.json)。
- [真实8行跨来源匹配接口（非全池质量）](science_cross_source_real_prefix_20261205_v2.json)。
- [GPQA/HLE用户授权及完整固定资产（仅参考）](science_benchmark_authorized_assets_20261205_v1.json)。
- [科学基准引用目录CPU控制（独立计数）](science_benchmark_catalog_cpu_controls_20261205_v1.json)。
- [真实完整GPQA/HLE题面/修订/canary引用目录](science_benchmark_catalog_full_20261205_v1.json)。
- [科学基准全池审查工具CPU控制（非实际全池）](science_benchmark_audit_cpu_controls_20261205_v1.json)。
- [隔离科学基准阶段调度CPU控制](science_benchmark_stage_cpu_controls_20261205_v1.json)。
- [V3完整GPQA/HLE文本策略审计（非最终release）](science_benchmark_audit_curated_full_20261205_v1.json)。
- [科学源全部保留输出GPQA/HLE实际审计](science_benchmark_audit_source_full_20261205_v2.json)。
- [科学源HLE匹配12记录准入阻塞（无题面/gold）](science_benchmark_source_admission_blocker_20261205_v2.json)。
- [全15类参考审查工具CPU控制（独立core，含新版science控制）](posttrain_all_reference_audit_cpu_20261206_v5.json)。
- [真实全参考预检/进程内存与扫描前缀（非终态）](all_reference_real_preflight_progress_20261206_v3.json)。
- [流式题面解析与stdlib JSON固定种子差分实验](stream_json_reference_differential_20261206_v1.json)。
- [全原始参考canonical题族索引CPU控制（独立core）](science_canonical_reference_cpu_20261206_v1.json)。
- [全原始参考canonical题族索引实际终态（非release）](science_canonical_reference_full_20261206_v1.json)。
- [科学源完整15类基准审查/原决定及引用出处对账](science_all_benchmark_source_full_20261206_v3.json)。
- [基准题干长度与命中集中度审查（非污染率）](science_benchmark_reference_specificity_20261206_v1.json)。
- [完整题族待审ledger CPU控制（独立core）](posttrain_family_review_ledger_cpu_20261206_v1.json)。
- [全量基准/原参考/组件题族待审ledger实际终态](posttrain_family_review_ledger_full_20261206_v1.json)。
- [题族政策消费/完整原始split控制（已包含新selector资格）](posttrain_family_policy_cpu_20261206_v1.json)。
- [新全池selector联合CPU控制（含政策子集，非实际全量）](posttrain_family_curation_cpu_20261206_v4.json)。
- [完整原池加科学源的实际筛选终态（非独立审计或release）](posttrain_family_curation_full_20261206_v4.json)。
- [真实8条科学源新政策/全15类/schema/重编码接口canary](posttrain_real_family_curation_prefix_20261206_v1.json)。
- [新选中集来源哈希/全输入split/族隔离独立审计CPU控制](posttrain_selected_family_audit_cpu_20261206_v4.json)。
- [关闭空WAL/完整SHA/FD映射/只读输入控制（独立来源审计项数）](posttrain_closed_sqlite_input_cpu_20261206_v1.json)。
- [真实两代码源空WAL误拒复现与新只读接口](posttrain_actual_closed_code_inputs_20261206_v1.json)。
- [新选中集实际完整契约审计（SFT计数分层重编码，非全量pack）](posttrain_selected_contract_full_20261206_v4.json)。
- [新选中集完整15类参考审查终态及严格零review](posttrain_selected_all15_full_20261206_v1.json)。
- [新来源审计实际失败前缀及空WAL拒绝证据（非PASS）](posttrain_selected_family_failure_20261206_v1.json)。
- [全部完整输入/原始参考/实际选中保真与split/family独立终态](posttrain_selected_family_full_20261206_v2.json)。
- [V4实际完整监督目标元数据盘点（非再编码或最终配方）](posttrain_v4_supervision_profile_full_20261206_v2.json)。
- [剪除前行数/目标权重、语言标签及短回放供给诊断（非配方）](posttrain_v4_supervision_target_analysis_20261206_v1.json)。
- [全review成员剪除与独立字节不变子集CPU控制](posttrain_review_pruned_subset_cpu_20261206_v1.json)。
- [真实near零关系到component链路的预期失败反例](posttrain_component_zero_edge_negative_20261206_v2.json)。
- [历史父数据原执行源码与当前未变IO函数的作用范围](posttrain_component_zero_edge_source_scope_20261206_v1.json)。
- [V4新近重图完整review组件及跨split/branch实测](posttrain_v4_component_review_full_20261206_v2.json)。
- [V5实际完整字节不变子集与全review剪除（非release）](posttrain_v5_review_pruned_subset_full_20261206_v1.json)。
- [V5完整字节子集/新契约/重盘点/真实零关系复扫终态](posttrain_v5_complete_candidate_checks_20261206_v1.json)。
- [V5新鲜完整契约（SFT分层重编码，RL全部提示）](posttrain_v5_fresh_contract_full_20261206_v1.json)。
- [V5实际剪除后全部监督目标元数据盘点](posttrain_v5_supervision_profile_full_20261206_v1.json)。
- [V5剪除后目标权重与供给情景（非冻结配方）](posttrain_v5_supervision_target_analysis_20261206_v1.json)。
- [V5六个stage/split实际全量重新编码基线进度（非最终混合）](posttrain_v5_full_reencoding_baselines_20261206_v1.json)。
- [全量编码CPU监督器退出/RSS/源码/计数控制](posttrain_encoding_supervisor_cpu_20261206_v1.json)。
- [联合监督供给连续上界CPU反例（非完整记录配方）](posttrain_token_supply_bounds_cpu_20261206_v1.json)。
- [V5跨阶段不重复、联合语言/任务/来源供给上界（假设情景）](posttrain_v5_joint_token_supply_bounds_20261206_v1.json)。
- [原始对话到完整pack的来源保真/自洽重绑反例CPU控制](posttrain_pack_origin_cpu_20261206_v2.json)。
- [V5六stage/split完整二进制及全部原始对话重编码审计进度](posttrain_v5_pack_origin_lane_20261206_v1.json)。
- [V5已实际结束的完整来源/二进制审计（保留partial边界）](posttrain_v5_pack_origin_results_20261206_v1.json)。
- [真实完成审计后私有scratch索引缓存建议（保留字节与原内存准入）](posttrain_closed_audit_index_cache_advice_20261206_v17.json)。
- [P059实际历史Git源码对自洽重绑pack的接受及新原始来源拒绝](posttrain_p059_historical_pack_scope_negative_20261206_v2.json)。
- [P059辅助复现脚本误匹配pytest current软链的预检失败](posttrain_p059_helper_alias_preflight_failure_20261206_v1.json)。
- [P060新增后训练导出段落括号错误及既有测试覆盖缺口](posttrain_report_export_syntax_failure_20261206_v1.json)。
- [当前双导出器编译及报告/发布维护控制（不累加旧版）](posttrain_report_generation_controls_20261209_v7.json)。
- [V5全部SFT六阶段完整编码及原始来源到二进制审计](posttrain_v5_all_sft_encoding_origin_full_20261206_v1.json)。
- [完整SFT训练记录与原始已审计编码位置索引CPU控制](posttrain_record_encoding_index_cpu_20261206_v1.json)。
- [完整记录不重复选择与联合实际目标约束CPU控制](posttrain_pilot_selection_cpu_20261206_v3.json)。
- [三套真实完整记录监督混合候选（非模型/最终配方）](posttrain_v5_whole_record_pilot_selection_20261206_v1.json)。
- [混合原长度桶重新编码、全局shuffle与独立来源审计CPU控制](posttrain_pilot_packing_cpu_20261206_v2.json)。
- [P063游标异常掩盖与无效变形fixture原失败证据](posttrain_p063_packing_first_failed_controls_20261206_v1.json)。
- [实验候选128-pack对齐重编码与全部来源审计进度](posttrain_v5_whole_record_pilot_pack_lane_20261206_v1.json)。
- [旧失败private索引闭合缓存维护（不升级失败为PASS）](posttrain_closed_failed_family_index_cache_advice_20261206_v18.json)。
- [缓存helper在建议前误假设PASS前缀的原预检失败](posttrain_cache_v18_status_preflight_failure_20261206_v1.json)。
- [P064原报告资格误填计数的无效回执（非10项真实资格）](posttrain_p064_invalid_report_control_count_20261206_v1.json)。
- [P065原pack队列与两32K审计内存preflight失败保留](posttrain_p065_original_pack_queue_failure_20261206_v1.json)。
- [父子准入时差与额外导入余量串行恢复依据](posttrain_p065_parent_child_memory_refusal_20261206_v1.json)。
- [最后SQL消费者结束后registry缓存资格重审与字节保留](posttrain_consumed_record_registry_cache_advice_20261206_v19.json)。
- [registry维护helper路径类型在建议前失败证据](posttrain_cache_v19_path_preflight_failure_20261206_v1.json)。
- [全部三套实验pack及六phase独立来源审计完整实际证明](posttrain_v5_whole_record_pilot_packs_full_20261206_v1.json)。
- [SFT padding/update整数、有限optimizer及真实LR/恢复定向控制（包含于主套件）](posttrain_sft_geometry_lr_cpu_20261207_v2.json)。
- [P066真实已审计pack改global batch后全padding更新及原loss非有限反例](posttrain_sft_padding_geometry_negative_20261207_v1.json)。
- [P067 stock虚拟末步与实际使用LR端点差异实测](posttrain_sft_stock_lr_endpoint_20261207_v1.json)。
- [真实候选新门禁、warmup预算与实际首末LR重放（非生产参数）](posttrain_sft_fixed_geometry_lr_replay_20261207_v1.json)。
- [SFT独立更新后的当前actor主套件证据与其余五份未变依赖重验](rl_current_closure_after_sft_update_20261207_v3.json)。
- [Grader与gold/negative校准失败证据传递（含主套件新11项）](rl_verifier_failure_evidence_cpu_20261206_v2.json)。
- [P061真实历史Git模块的三条诊断丢失与新传递反例](rl_verifier_evidence_historical_negative_20261206_v1.json)。
- [显式输出目录/文件/终态/退出码及来源合同CPU控制](posttrain_cpu_result_contract_controls_20261206_v1.json)。
- [当前RL实际CPU证据恢复收集，保留原汇总器失败](rl_current_closure_collection_recovery_20261206_v2.json)。
- [P062汇总器将prefill输出目录当文件的原始失败](rl_closure_collector_failure_20261206_v1.json)。
- [V5真实1626453条零关系/零未决组件实测](posttrain_v5_zero_component_full_20261206_v1.json)。
- [旧审计器回答/许可改写漏检的实际合成反例（预期失败）](selected_family_fidelity_negative_20261206_v1.json)。
- [新选中集全15类审计入口/严格零review控制（新版含历史子集）](posttrain_curated_all15_wrapper_cpu_20261206_v5.json)。
- [两路独立CPU审计调度/源与owner/零计数控制](posttrain_selected_audit_stage_cpu_20261206_v4.json)。
- [等待两路实际审计完成后的只读近重/组件/监督盘点调度](posttrain_review_stage_cpu_20261206_v2.json)。
- [已结束真实SQL消费者后的科学源缓存建议（非生产缓存）](posttrain_closed_published_science_cache_advice_20261206_v13.json)。
- [完成V4筛选私有索引缓存建议与原内存守卫](posttrain_closed_v4_selection_cache_advice_20261206_v15.json)。
- [缓存维护辅助脚本的回执字段预检失败（未执行缓存建议）](posttrain_cache_helper_preflight_failure_20261206_v14.json)。
- [命中后预算漏计的真实合成反例（预期失败）](benchmark_known_match_budget_negative_20261206_v1.json)。
- [历史0budget结果的闭合overlay重算边界](benchmark_budget_counter_scope_20261206_v1.json)。
- [有界科学Parquet读取CPU控制（包含主套件）](science_parquet_reader_cpu_controls_20261205_v1.json)。
- [持久提交前缀恢复CPU控制（包含主套件）](science_durable_prefix_resume_cpu_controls_20261205_v2.json)。
- [真实160万行读取及失败内存诊断](science_reader_memory_resolution_20261205_v1.json)。
- [实际已提交80万行恢复资格与新attempt](science_durable_prefix_recovery_20261205_v2.json)。
- [科学源实际恢复前缀进展（非整源完成）](science_resumed_source_progress_20261205_v1.json)。
- [科学源真实完整重整/schema与最终输出计数](science_source_full_reconciliation_20261205_v3.json)。
- [真实V3全池跨来源参考/teacher审查](science_cross_source_full_review_20261205_v2.json)。
- [已关闭本地科学副本缓存建议（非生产缓存）](posttrain_completed_science_clone_cache_advice_20261205_v12.json)。
- [原生actor与在线rollout接口CPU控制（包含新主套件）](rl_native_online_bridge_cpu_20261205_v2.json)。
- [原生权重键在线journal实际8更新/4次强杀](rl_native_journaled_online_cpu_20261209_v1.json)。
- [词面近邻检索控制（非语义或下游能力）](posttrain_lexical_near_retrieval_control_20261205_v3.json)。
- [监督权重盘点工具CPU控制（非全池结果）](posttrain_supervision_profile_cpu_20261205_v1.json)。
- [TACO重复奖励定义与真实选中影响（准入阻塞）](taco_duplicate_reward_variants_20261205_v2.json)。
- [代码奖励变体保留/隔离CPU控制](code_reward_variant_cpu_20261205_v4.json)。
- [完整代码源题族奖励定义隔离（非能力成绩）](reconciled_code_source_family_index_20261205_v1.json)。
- [历史短提示重建（review-only）](posttrain_short_prompt_review_recovery_20261204_v1.json)。

本索引由生成器维护，新增模块入口需修改生成规则，不向生成文件手工追加。

[V53主目录651/14回归](posttrain_cpu_qualification_20261210_v53.json)与[五项fresh controls](posttrain_parallel_integration_20261210_v53.json)：真实tiny GRPO/nonconstantLR/nativeDCP恢复已耦合；不构成GPU/数据或模型能力release。

[V54全量SFT机械审核](posttrain_selected_scope_audit_20261210_v54.json)及[运行谱系](posttrain_selected_scope_lineage_20261210_v54.json)：78源/6roster/1.608M records；原始数组与390MiB索引不上传。本回执不签发数据release。


[V61 selected mask](posttrain_selected_mask_20261210_v61.json)：19条真实源→pack匹配、两组17项合成回归及源码SHA；无样本ID/定位或原文。


[V62 Main709/21](posttrain_cpu_qualification_20261210_v62.json) 与[候选范围](posttrain_candidate_boundaries_20261210_v62.json)：隔离RL85/14、工具候选10项均不代替正式GPU或来源资格。

- [2026-12-16预训练/后训练诊断](pretrain_posttrain_diagnostics_20261216_v89.json)：合并候选CPU1490/74、完整八卡RL接力及未放行条件，保留各项实测范围。

- [当前合并候选CPU资格与公开源码映射](posttrain_cpu_qualification_20261216_v90.json)：1490／74，同499计划pins；不转移最终Main路径的native GPU身份资格。
